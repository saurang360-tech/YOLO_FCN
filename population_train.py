"""Memory-bounded population training above the unchanged CPU/CUDA trainer.

    python population_train.py
    python population_train.py path/to/initial_weights.npz
    python population_train.py runs/population_voc0712/population.sqlite

Members train in bounded concurrent processes, with one network per worker.
The serial fallback shares one network. Only the coordinator writes SQLite.
SQLite commits reference immutable checkpoints: an interrupted replacement either
commits the entire new population or leaves the previous population recoverable.
No background population starts merely by importing or installing this module.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
import hashlib
import math
import os
import shutil
from pathlib import Path
import sqlite3
import time
import uuid

import numpy as np
from detectionLoss import DetectionLoss
from experiment_config import ExperimentConfig
from population_config import PopulationConfig
from trainer import (CachedDataset, IndexedDataset, make_network, read_checkpoint,
                     filter_objects, load_checkpoint, save_checkpoint, split_indices, train_epoch,
                     validate_epoch, make_detection_metrics)
from vocDataset import VOCDataset


def settings_snapshot(settings):
    result = {}
    for cls in reversed(settings.__mro__):
        for key, value in vars(cls).items():
            if key.isupper():
                result[key] = str(value) if isinstance(value, Path) else copy.deepcopy(value)
    return result


def validate_settings(options):
    for key in ('POPULATION_SIZE', 'SELECT_EVERY_VALIDATIONS', 'TOTAL_EPOCHS',
                'BATCH_SIZE', 'VALIDATE_EVERY_EPOCHS', 'MAX_ACTIVE_MEMBERS',
                'GPU_MEMORY_PER_WORKER_MIB', 'GPU_MEMORY_RESERVE_MIB', 'GPU_CONTEXT_OVERHEAD_MIB'):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if options['MAX_ACTIVE_MEMBERS'] > options['POPULATION_SIZE']:
        raise ValueError('MAX_ACTIVE_MEMBERS cannot exceed POPULATION_SIZE')
    for key in ('TARGET_GPU_UTILIZATION','GPU_RESUME_TEMPERATURE','GPU_PAUSE_TEMPERATURE',
                'GPU_WORK_SECONDS','GPU_COOL_SECONDS','GPU_EMERGENCY_TEMPERATURE',
                'GPU_EMERGENCY_RESUME_TEMPERATURE'):
        if not isinstance(options[key],(int,float)) or not math.isfinite(options[key]):
            raise ValueError(f'{key} must be finite')
    if not 0 < options['TARGET_GPU_UTILIZATION'] <= 100:
        raise ValueError('TARGET_GPU_UTILIZATION must be in (0, 100]')
    if not 0 < options['GPU_RESUME_TEMPERATURE'] < options['GPU_PAUSE_TEMPERATURE']:
        raise ValueError('GPU resume temperature must be lower than pause temperature')
    if not (0 < options['GPU_EMERGENCY_RESUME_TEMPERATURE'] < options['GPU_RESUME_TEMPERATURE']
            < options['GPU_PAUSE_TEMPERATURE'] < options['GPU_EMERGENCY_TEMPERATURE']):
        raise ValueError('GPU temperature thresholds must increase from emergency resume to emergency pause')
    if min(options['GPU_WORK_SECONDS'], options['GPU_COOL_SECONDS']) <= 0:
        raise ValueError('GPU work/cool seconds must be positive')
    if options['POPULATION_SIZE'] < 3:
        raise ValueError('POPULATION_SIZE must be at least 3')
    strengths = options.get('MEMBER_RANDOMNESS_STRENGTHS', (0.0,) * options['POPULATION_SIZE'])
    if (not isinstance(strengths, (tuple, list)) or len(strengths) != options['POPULATION_SIZE']
            or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value > .25
                   for value in strengths)):
        raise ValueError('MEMBER_RANDOMNESS_STRENGTHS must give each member a finite strength in [0, 0.25]')
    fraction = options['REPLACE_FRACTION']
    if not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 < fraction <= 1/3:
        raise ValueError('REPLACE_FRACTION must be in (0, 1/3]')
    if int(options['POPULATION_SIZE'] * fraction) < 1:
        raise ValueError('Population/fraction must replace at least one member')
    if options['RANK_BY'] not in ('loss', 'map50', 'weighted', 'delta_weighted'):
        raise ValueError("RANK_BY must be 'loss', 'map50', 'weighted', or 'delta_weighted'")
    if not options['ENABLE_VALIDATION']:
        raise ValueError('Population selection requires validation')
    if options['RANK_BY'] in ('map50', 'weighted', 'delta_weighted') and not options['ENABLE_DETECTION_METRICS']:
        raise ValueError('mAP selection requires ENABLE_DETECTION_METRICS')
    if options['RANK_BY'] in ('weighted', 'delta_weighted'):
        for key in ('LOSS_SELECTION_WEIGHT', 'MAP_SELECTION_WEIGHT'):
            if not isinstance(options.get(key), (int, float)) or not math.isfinite(options[key]) or options[key] < 0:
                raise ValueError(f'{key} must be a finite nonnegative number')
        if options['LOSS_SELECTION_WEIGHT'] + options['MAP_SELECTION_WEIGHT'] <= 0:
            raise ValueError('Weighted selection needs a positive combined weight')
    if options['INITIAL_WEIGHTS'] and options['RESUME_WEIGHTS']:
        raise ValueError('Choose initial weights or a population resume database')


def replacement_pairs(scores, fraction=1/3, metric='loss'):
    """Return recipient/donor slot pairs, using simultaneous pre-copy ranking.

    Exact ties do not destroy an independent member. Lower loss is better;
    higher mAP is better. Stable IDs break other ties reproducibly.
    """
    if metric not in ('loss', 'map50'):
        raise ValueError('Unknown population ranking metric')
    if len(scores) < 3 or not math.isfinite(fraction) or not 0 < fraction <= 1/3:
        raise ValueError('Need >=3 scores and a fraction in (0, 1/3]')
    if any(not math.isfinite(float(score)) for score in scores.values()):
        raise FloatingPointError('Population validation scores must be finite')
    direction = 1 if metric == 'loss' else -1
    ranked = sorted(scores, key=lambda slot: (direction * scores[slot], slot))
    count = int(len(ranked) * fraction)
    pairs = []
    for recipient, donor in zip(reversed(ranked[-count:]), ranked[:count]):
        if direction * scores[donor] < direction * scores[recipient]:
            pairs.append((recipient, donor))
    return pairs


def weighted_validation_scores(metrics_by_member, loss_weight=40, map_weight=60):
    """Blend normalized loss quality and mAP quality at one validation barrier.

    Loss is inverted (lower is better), while mAP stays higher-is-better. Each
    is min-max scaled across the swarm because their raw units differ greatly.
    A metric with no spread contributes a neutral 0.5 to every member.
    """
    if not metrics_by_member or loss_weight < 0 or map_weight < 0 or loss_weight + map_weight <= 0:
        raise ValueError('Need validation metrics and positive nonnegative weights')
    losses = {slot: float(values['total']) for slot, values in metrics_by_member.items()}
    maps = {slot: float(values['map50']) for slot, values in metrics_by_member.items()}
    if any(not math.isfinite(value) for value in (*losses.values(), *maps.values())):
        raise FloatingPointError('Weighted validation metrics must be finite')
    lo_loss, hi_loss = min(losses.values()), max(losses.values())
    lo_map, hi_map = min(maps.values()), max(maps.values())
    loss_span, map_span = hi_loss - lo_loss, hi_map - lo_map
    denom = float(loss_weight + map_weight)
    return {
        slot: (loss_weight * ((hi_loss - loss) / loss_span if loss_span else .5)
               + map_weight * ((value - lo_map) / map_span if map_span else .5)) / denom
        for slot, (loss, value) in ((slot, (losses[slot], maps[slot])) for slot in losses)
    }


def weighted_delta_scores(current_by_member, previous_by_member, loss_weight=40, map_weight=60):
    """Rank members by normalized improvement since their previous validation."""
    deltas = {}
    for slot, current in current_by_member.items():
        previous = previous_by_member.get(slot)
        if previous is None:
            deltas[slot] = {'loss': 0.0, 'map50': 0.0}
        else:
            deltas[slot] = {
                'loss': float(current['total']) - float(previous['total']),
                'map50': float(current['map50']) - float(previous['map50']),
            }
    scores = weighted_validation_scores(
        {slot: {'total': value['loss'], 'map50': value['map50']}
         for slot, value in deltas.items()}, loss_weight, map_weight)
    return scores, deltas


def perturb_model(model, strength, seed, generation):
    """Apply reproducible relative Gaussian weight and bias noise to one swarm lane."""
    if strength <= 0:
        return
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(generation), 0x5A17]))
    for layer in filter_objects(model):
        weights = layer.weights
        scale = rng.normal(0.0, strength, size=weights.shape).astype(np.float32)
        weights += layer.xp.asarray(scale) * weights
        # Biases initialized at zero still need a meaningful perturbation scale.
        rms = float(layer.xp.sqrt(layer.xp.mean(weights * weights)))
        layer.bias = layer.bias + layer.xp.asarray(rng.normal(0.0, strength * rms), dtype=layer.bias.dtype)


class PopulationStore:
    """Small durable manifest/metric transactions; weights live in bounded NPZs."""
    def __init__(self, path):
        self.path = Path(path)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS metrics (
                member INTEGER, epoch INTEGER, phase TEXT, payload TEXT NOT NULL,
                PRIMARY KEY(member, epoch, phase));
            CREATE TABLE IF NOT EXISTS replacements (
                cycle INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        ''')

    def read(self):
        row = self.connection.execute('SELECT payload FROM manifest WHERE id=1').fetchone()
        return json.loads(row[0]) if row else None

    def commit(self, state, *, metrics=(), replacement=None):
        with self.connection:
            for member, epoch, phase, values in metrics:
                self.connection.execute('INSERT OR REPLACE INTO metrics VALUES (?,?,?,?)',
                                        (member, epoch, phase, json.dumps(values, allow_nan=False)))
            if replacement is not None:
                self.connection.execute('INSERT INTO replacements VALUES (?,?)',
                                        (replacement['cycle'], json.dumps(replacement, allow_nan=False)))
            self.connection.execute('INSERT OR REPLACE INTO manifest VALUES (1,?)',
                                    (json.dumps(state, allow_nan=False),))

    def export(self):
        """Existing plotter-compatible per-member CSVs, only at validation barriers."""
        for member, in self.connection.execute('SELECT DISTINCT member FROM metrics'):
            rows = list(self.connection.execute(
                'SELECT epoch,phase,payload FROM metrics WHERE member=? ORDER BY epoch,phase DESC', (member,)))
            values = [dict(epoch=epoch, phase=phase, **json.loads(data)) for epoch, phase, data in rows]
            columns = list(dict.fromkeys(key for row in values for key in row))
            folder = self.path.parent / f'member_{member:02d}'
            folder.mkdir(exist_ok=True)
            target = folder/'metrics.csv'; temporary = folder/'metrics.csv.tmp'
            with temporary.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader(); writer.writerows(values)
            temporary.replace(target)
        state = self.read()
        if state:
            for member in state['members']:
                folder = self.path.parent/f"member_{member['id']:02d}"
                folder.mkdir(exist_ok=True)
                (folder/'config.json').write_text(json.dumps(state['config'], indent=2)+'\n')
                self._publish_weights(member['checkpoint'], folder/'latest.npz')
            if state.get('best'):
                self._publish_weights(state['best']['checkpoint'], self.path.parent/'best.npz')
        events = [json.loads(row[0]) for row in self.connection.execute('SELECT payload FROM replacements ORDER BY cycle')]
        target = self.path.parent/'population_events.json'
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(events, indent=2)+'\n'); temporary.replace(target)

    def _publish_weights(self, relative, destination):
        # Hard-link aliases cost no extra weight copy on normal local filesystems.
        # They are convenience exports, never the authoritative resume state.
        source = self.path.parent/relative
        temporary = destination.with_name(destination.name+'.export.tmp')
        temporary.unlink(missing_ok=True)
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(destination)

    def prune(self, state):
        keep = {member['checkpoint'] for member in state['members']}
        if state.get('best'): keep.add(state['best']['checkpoint'])
        # Only this runner's private checkpoint directory is eligible.
        for path in (self.path.parent/'weights').glob('*.npz'):
            if str(path.relative_to(self.path.parent)) not in keep: path.unlink()
        for path in (self.path.parent/'weights').glob('*.npz.tmp'): path.unlink()

    def close(self):
        self.connection.close()


class PopulationRunner:
    def __init__(self, settings=PopulationConfig, *, resume=None, initial_weights=None,
                 dataset=None, loss_factory=None):
        options = settings_snapshot(settings)
        if resume:
            database = Path(resume).resolve()
            if not database.is_file(): raise FileNotFoundError(database)
            self.store = PopulationStore(database)
            self.state = self.store.read()
            if not self.state or self.state.get('version') != 1:
                self.store.close(); raise ValueError('Not a supported population database')
            self.output = database.parent
            options = self.state['options']
            # Apply current resource-duty settings on resume while preserving
            # the saved model, optimizer progress, dataset, and training plan.
            current = settings_snapshot(settings)
            for key in ('TOTAL_EPOCHS', 'GPU_WORK_SECONDS', 'GPU_COOL_SECONDS',
                        'GPU_EMERGENCY_TEMPERATURE', 'GPU_EMERGENCY_RESUME_TEMPERATURE',
                        'SELECT_EVERY_VALIDATIONS', 'REPLACE_FRACTION', 'RANK_BY',
                        'LOSS_SELECTION_WEIGHT', 'MAP_SELECTION_WEIGHT',
                        'MEMBER_RANDOMNESS_STRENGTHS'):
                options[key] = current[key]
            self.state['options'] = options
            if options['RANK_BY'] == 'delta_weighted' and not self.state.get('delta_selection_version'):
                # Resume the prior absolute-score run. For the lane replaced at
                # its last validation, use the donor's metrics as the new model's
                # comparison anchor rather than the retired model's old metrics.
                for member in self.state['members']:
                    member['delta_reference'] = copy.deepcopy(member.get('validation_metrics'))
                row = self.store.connection.execute(
                    'SELECT payload FROM replacements ORDER BY cycle DESC LIMIT 1').fetchone()
                if row:
                    last_event = json.loads(row[0])
                    by_id = {member['id']: member for member in self.state['members']}
                    for change in last_event.get('replacements', []):
                        recipient = by_id.get(change['recipient'])
                        donor = by_id.get(change['donor'])
                        if recipient is not None and donor is not None:
                            recipient['delta_reference'] = copy.deepcopy(donor.get('validation_metrics'))
                self.state['delta_selection_version'] = 1
            self.store.commit(self.state)
            if initial_weights: raise ValueError('Resume cannot also initialize new weights')
        else:
            validate_settings(options)
            self.output = Path(options['OUTPUT']).resolve()
            if self.output.exists() and any(self.output.iterdir()):
                raise ValueError(f'Population output is not empty: {self.output}')
            self.output.mkdir(parents=True, exist_ok=True)
            self.store = PopulationStore(self.output/'population.sqlite')
            self.state = None
        # Older population databases predate explicit member exploration strengths.
        for key, value in settings_snapshot(PopulationConfig).items():
            if key not in options:
                options[key] = 1 if key == 'MAX_ACTIVE_MEMBERS' else value
        for member in (self.state or {}).get('members', []):
            member.setdefault('randomness_strength', options['MEMBER_RANDOMNESS_STRENGTHS'][member['id']])
        validate_settings(options)
        self.options = options
        self.device = 'cuda' if options['ENABLE_CUDA'] else 'cpu'
        self.initial_weights = Path(initial_weights or options['INITIAL_WEIGHTS']) if initial_weights or options['INITIAL_WEIGHTS'] else None
        config = (self.state['config'] if self.state else
                  read_checkpoint(self.initial_weights)['config'] if self.initial_weights else
                  json.loads(Path(options['MODEL_CONFIG']).read_text()))
        config = copy.deepcopy(config)
        config['augmentation'] = options['AUGMENTATION'] if options['ENABLE_AUGMENTATION'] else {}
        self.parallel = options['MAX_ACTIVE_MEMBERS'] > 1
        self.model = make_network(config, options['SEED'], device='cpu' if self.parallel else self.device)
        if self.initial_weights and not self.state: load_checkpoint(self.initial_weights, self.model)
        self.worker_dataset = dataset
        factory = loss_factory or DetectionLoss
        self.loss_factory = factory
        self.loss_name = f'{factory.__module__}.{factory.__qualname__}'
        if self.state and self.state.get('loss_factory') != self.loss_name:
            raise ValueError('Resume requires the same loss factory as the saved population')
        self.loss = factory(num_classes=config['num_classes'], **options['LOSS'])
        if dataset is None:
            dataset = VOCDataset(options['DATASET'], split='trainval',
                                 image_size=tuple(config['input_shape'][1:]), normalize=True,
                                 cache_dir=self.output/'sample_cache' if options['ENABLE_DISK_CACHE'] else None)
        identifiers = getattr(dataset, 'image_ids', list(range(len(dataset))))
        self.data_signature = hashlib.sha256(json.dumps(list(identifiers)).encode()).hexdigest()
        if self.state and self.state.get('data_signature') != self.data_signature:
            raise ValueError('Dataset image list/order differs from the saved population')
        train, val = split_indices(len(dataset), options['TRAIN_FRACTION'], options['SEED'])
        self.training = CachedDataset(IndexedDataset(dataset, train), options['CACHE_IMAGES'])
        self.validation = CachedDataset(IndexedDataset(dataset, val), options['CACHE_IMAGES'])
        schedule_type = type('PopulationSchedule', (ExperimentConfig,), options)
        self.schedule = schedule_type(options['TRAIN_LIMIT'] or len(self.training),
                                      batch_size=options['BATCH_SIZE'], total_epochs=options['TOTAL_EPOCHS'])
        self.config = config
        self.started = time.monotonic()
        (self.output/'weights').mkdir(exist_ok=True)
        if self.state:
            (self.output/'population_config.json').write_text(json.dumps(options, indent=2)+'\n')
            for member in self.state['members']:
                if not (self.output/member['checkpoint']).is_file():
                    raise FileNotFoundError(f"Missing population checkpoint: {member['checkpoint']}")
            self.store.prune(self.state)
        else:
            self.state = dict(version=1, options=options, config=config, round=1,
                              validation_cycle=0, generation=0, members=[], best=None,
                              loss_factory=self.loss_name, data_signature=self.data_signature)
            base_parameters = [(layer.weights.copy(), layer.bias.copy()) for layer in filter_objects(self.model)]
            for slot in range(options['POPULATION_SIZE']):
                seed = options['SEED'] + slot*1_000_003
                for layer, (weights, bias) in zip(filter_objects(self.model), base_parameters, strict=True):
                    layer.weights[...] = weights
                    layer.bias = bias.copy()
                strength = options['MEMBER_RANDOMNESS_STRENGTHS'][slot]
                perturb_model(self.model, strength, seed, 0)
                member = dict(id=slot, seed=seed, completed=0, progress=None,
                              validated_epoch=0, score=None, lineage=0,
                              randomness_strength=strength)
                member['checkpoint'] = self._checkpoint(member, 0)
                self.state['members'].append(member)
            self._commit()
            (self.output/'population_config.json').write_text(json.dumps(options, indent=2)+'\n')
        print(f"[POPULATION] {options['POPULATION_SIZE']} independent members; up to {options['MAX_ACTIVE_MEMBERS']} concurrent {self.device} workers; "
              f"rank={options['RANK_BY']}; select each validation; "
              f"member noise={options['MEMBER_RANDOMNESS_STRENGTHS']}", flush=True)

    def _checkpoint(self, member, completed, progress=None):
        relative = f"weights/m{member['id']:02d}_{uuid.uuid4().hex}.npz"
        save_checkpoint(self.output/relative, self.model, self.config, self.options['LOSS'],
                        completed, member['seed'], progress=progress,
                        training_options={'population_member': member['id'], 'lineage': member['lineage']})
        return relative

    def _commit(self, **kwargs):
        self.store.commit(self.state, **kwargs)
        if not getattr(self, '_workers_running', False):
            self.store.prune(self.state)

    def _validate_member(self, member, epoch):
        # Identical fixed held-out subset/order for every member and generation.
        values = validate_epoch(self.model, self.validation, self.loss, epoch=0,
             seed=self.options['SEED'], limit=self.options['VALIDATION_LIMIT'],
             log_every=self.options['LOG_EVERY_IMAGES'], batch_size=self.options['BATCH_SIZE'],
             prefetch_batches=self.options['PREFETCH_BATCHES'] if self.options['ENABLE_PREFETCH'] else 0,
             display_epoch=epoch,
             detection_metrics=make_detection_metrics(self.device) if self.options['ENABLE_DETECTION_METRICS'] else None)
        self._record_validation(member, epoch, values)

    def _record_validation(self, member, epoch, values):
        if not values or any(not math.isfinite(float(v)) for v in values.values()):
            raise FloatingPointError('Nonfinite population validation metrics')
        if self.options['RANK_BY'] == 'weighted':
            score = None  # Needs all members' metrics at the validation barrier.
            member['validation_metrics'] = {'total': values['total'], 'map50': values['map50']}
        elif self.options['RANK_BY'] == 'delta_weighted':
            score = None  # Deltas are ranked only once all members reach the barrier.
            member['current_validation_metrics'] = {'total': values['total'], 'map50': values['map50']}
        else:
            score = values['total' if self.options['RANK_BY']=='loss' else 'map50']
        member.update(validated_epoch=epoch, score=score)
        best = self.state['best']
        direction = 1 if self.options['RANK_BY']=='loss' else -1
        if self.options['RANK_BY'] not in ('weighted', 'delta_weighted') and (
                best is None or direction*score < direction*best['score']):
            self.state['best'] = dict(checkpoint=member['checkpoint'], score=score,
                                      member=member['id'], epoch=epoch)
        self._commit(metrics=[(member['id'],epoch,'val',values)])
        suffix = (f" weighted_pending=loss{self.options['LOSS_SELECTION_WEIGHT']}/map{self.options['MAP_SELECTION_WEIGHT']}"
                  if self.options['RANK_BY'] in ('weighted', 'delta_weighted') else '')
        print(f"[POPULATION VAL] member={member['id']} epoch={epoch} loss={values['total']:.5f} "
              f"mAP={values.get('map50',float('nan')):.6f}{suffix}", flush=True)

    def _selection(self, epoch):
        members = self.state['members']
        if any(m['completed'] != epoch or m['validated_epoch'] != epoch for m in members):
            raise RuntimeError('Selection requires every member at the same validation barrier')
        cycle = self.state['validation_cycle'] + 1
        event = None
        if cycle % self.options['SELECT_EVERY_VALIDATIONS'] == 0:
            before = copy.deepcopy(members)
            delta_values = None
            if self.options['RANK_BY'] == 'delta_weighted':
                current = {m['id']: m['current_validation_metrics'] for m in before}
                previous = {m['id']: m.get('delta_reference') for m in before}
                scores, delta_values = weighted_delta_scores(
                    current, previous, self.options['LOSS_SELECTION_WEIGHT'],
                    self.options['MAP_SELECTION_WEIGHT'])
                for member in members:
                    member['score'] = scores[member['id']]
                for member in before:
                    member['score'] = scores[member['id']]
                direction = -1
            elif self.options['RANK_BY'] == 'weighted':
                scores = weighted_validation_scores(
                    {m['id']: m['validation_metrics'] for m in before},
                    self.options['LOSS_SELECTION_WEIGHT'], self.options['MAP_SELECTION_WEIGHT'])
                for member in members:
                    member['score'] = scores[member['id']]
                for member in before:
                    member['score'] = scores[member['id']]
                direction = -1
            else:
                scores = {m['id']: m['score'] for m in before}
                direction = 1 if self.options['RANK_BY'] == 'loss' else -1
            best = min(before, key=lambda member: (direction * member['score'], member['id']))
            # Member 0 is always the untouched control. Refresh only the worse of
            # the two exploration lanes from this validation's winner.
            explorers = [member for member in before if member['id'] != 0]
            target_snapshot = max(explorers, key=lambda member: (direction * member['score'], member['id']))
            changes = []
            if target_snapshot['id'] != best['id'] and direction * best['score'] < direction * target_snapshot['score']:
                target = next(member for member in members if member['id'] == target_snapshot['id'])
                source = next(member for member in members if member['id'] == best['id'])
                load_checkpoint(self.output / source['checkpoint'], self.model)
                target['lineage'] += 1
                strength = self.options['MEMBER_RANDOMNESS_STRENGTHS'][target['id']]
                perturb_model(self.model, strength, target['seed'], self.state['generation'] + 1)
                target.update(checkpoint=self._checkpoint(target, epoch), progress=None, score=best['score'])
                if self.options['RANK_BY'] == 'delta_weighted':
                    target['delta_reference'] = copy.deepcopy(best['current_validation_metrics'])
                changes.append(dict(recipient=target['id'], donor=best['id'],
                                    recipient_score=target_snapshot['score'], donor_score=best['score'],
                                    lineage=target['lineage'], randomness_strength=strength))
            if self.options['RANK_BY'] == 'delta_weighted':
                for member in members:
                    member['delta_reference'] = copy.deepcopy(member['current_validation_metrics'])
                if changes:
                    recipient = next(m for m in members if m['id'] == changes[0]['recipient'])
                    donor = next(m for m in before if m['id'] == changes[0]['donor'])
                    recipient['delta_reference'] = copy.deepcopy(donor['current_validation_metrics'])
                self.state['best'] = dict(checkpoint=best['checkpoint'], score=best['score'],
                    member=best['id'], epoch=epoch, metric='delta_weighted',
                    loss=best['current_validation_metrics']['total'],
                    map50=best['current_validation_metrics']['map50'])
            elif self.options['RANK_BY'] == 'weighted':
                self.state['best'] = dict(checkpoint=best['checkpoint'], score=best['score'],
                    member=best['id'], epoch=epoch, metric='weighted',
                    loss=best['validation_metrics']['total'], map50=best['validation_metrics']['map50'])
            self.state['generation'] += 1
            event = dict(cycle=cycle, epoch=epoch, metric=self.options['RANK_BY'],
                         best_member=best['id'], best_score=best['score'], scores=scores,
                         deltas=delta_values,
                         loss_weight=self.options['LOSS_SELECTION_WEIGHT'] if self.options['RANK_BY'] in ('weighted','delta_weighted') else None,
                         map_weight=self.options['MAP_SELECTION_WEIGHT'] if self.options['RANK_BY'] in ('weighted','delta_weighted') else None,
                         replacements=changes)
            print(f'[POPULATION SELECT] {json.dumps(event)}', flush=True)
        else:
            event = None
        self.state['validation_cycle'] = cycle
        self.state['round'] = epoch + 1
        self._commit(replacement=event)
        self.store.export()

    def run(self):
        try:
            if self.parallel:
                from population_parallel import ParallelPopulation
                return ParallelPopulation(self).run()
            while self.state['round'] <= self.options['TOTAL_EPOCHS']:
                epoch = self.state['round']
                validate = epoch % self.options['VALIDATE_EVERY_EPOCHS']==0 or epoch==self.options['TOTAL_EPOCHS']
                for member in self.state['members']:
                    if member['completed']==epoch and (not validate or member['validated_epoch']==epoch): continue
                    load_checkpoint(self.output/member['checkpoint'], self.model)
                    if member['completed'] < epoch:
                        print(f"[POPULATION TRAIN] member={member['id']} seed={member['seed']} epoch={epoch} "
                              f"lineage={member['lineage']}", flush=True)
                        def periodic(completed, progress):
                            member.update(checkpoint=self._checkpoint(member, completed, progress), progress=progress)
                            self._commit()
                        metrics = train_epoch(self.model, self.training, self.loss, epoch=epoch,
                            seed=member['seed'], limit=self.options['TRAIN_LIMIT'],
                            fixed_subset=self.options['FIXED_SUBSET'],
                            learning_rate=self.schedule.learning_rate_at_epoch(epoch,self.options['LEARNING_RATE']),
                            batch_size=self.options['BATCH_SIZE'], started=self.started,
                            planned_last_epoch=self.options['TOTAL_EPOCHS'], log_every=self.options['LOG_EVERY_IMAGES'],
                            checkpoint_every=self.options['CHECKPOINT_EVERY_BATCHES']*self.options['BATCH_SIZE'] if self.options['ENABLE_CHECKPOINTS'] else 0,
                            checkpoint_seconds=self.options['CHECKPOINT_SECONDS'] if self.options['ENABLE_CHECKPOINTS'] else 0,
                            checkpoint_callback=periodic, resume_progress=member['progress'],
                            prefetch_batches=self.options['PREFETCH_BATCHES'] if self.options['ENABLE_PREFETCH'] else 0,
                            augmentation=self.config['augmentation'],
                            weight_decay=self.schedule.weight_decay_at_epoch(epoch,self.options['WEIGHT_DECAY']))
                        member.update(checkpoint=self._checkpoint(member,epoch),completed=epoch,progress=None)
                        self._commit(metrics=[(member['id'],epoch,'train',metrics)])
                    if validate: self._validate_member(member,epoch)
                if validate: self._selection(epoch)
                else:
                    self.state['round'] = epoch + 1
                    self._commit()
            print(f"[POPULATION DONE] resume/state: {self.store.path}", flush=True)
        finally:
            self.store.export()
            self.store.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',nargs='?',type=Path,help='Initial NPZ weights or population.sqlite to resume')
    parser.add_argument('--dry-run',action='store_true',help='Validate settings and model only; no training/output')
    args=parser.parse_args(argv)
    options=settings_snapshot(PopulationConfig)
    resume=args.checkpoint if args.checkpoint and args.checkpoint.suffix=='.sqlite' else None
    if args.dry_run:
        if resume:
            with sqlite3.connect(resume.resolve().as_uri()+'?mode=ro',uri=True) as connection:
                row=connection.execute('SELECT payload FROM manifest WHERE id=1').fetchone()
                if not row:raise ValueError('Population has no committed state')
                saved=json.loads(row[0]);options=saved['options'];config=saved['config']
                for key,value in settings_snapshot(PopulationConfig).items():
                    if key not in options:options[key]=1 if key=='MAX_ACTIVE_MEMBERS' else value
        else:
            config=read_checkpoint(args.checkpoint)['config'] if args.checkpoint else json.loads(Path(options['MODEL_CONFIG']).read_text())
        validate_settings(options)
        model=make_network(config,options['SEED'],device='cuda' if options['ENABLE_CUDA'] else 'cpu')
        print(f"Population: {options['POPULATION_SIZE']}, up to {options['MAX_ACTIVE_MEMBERS']} concurrent workers, output={model.output_shape}, rank={options['RANK_BY']}")
        return
    initial=None if resume else args.checkpoint
    PopulationRunner(resume=resume,initial_weights=initial).run()


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('[POPULATION PAUSED] Resume using population.sqlite; last committed batch is safe.')
