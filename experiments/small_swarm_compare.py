"""Compare baseline vs. mAP-aligned adaptive swarm on the fast 6-layer model.

This experiment never edits production configs or the live population. Run it
after the main swarm finishes, because it still uses the same GPU:
    python -m experiments.small_swarm_compare [--smoke]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from detectionLoss import DetectionLoss
from experiment_config import ExperimentConfig as E
from experiments.adaptive_swarm import AdaptiveSwarm, perturb_arrays
from experiments.hypothesis_sweep import Hypotheses, load_data
from experiments.map_aligned_loss import MapAlignedLoss
from trainer import (CachedDataset, filter_objects, make_detection_metrics,
                     make_network, save_checkpoint, train_epoch, validate_epoch)


class Slice:
    def __init__(self, source, indices):
        self.source, self.indices = source, np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[int(self.indices[index])]


class NormalizedSamples:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = dict(self.samples[index])
        sample['image'] = np.asarray(sample['image'], np.float32) / 255.
        return sample


class Trial:
    MODEL = E.ROOT / 'model_config_6layer.json'
    OUTPUT = E.ROOT / 'runs' / 'small_swarm_map_adaptive_compare'
    SEED = 42
    TRAIN_IMAGES = 512
    VALIDATION_IMAGES = 256
    EPOCHS = 40
    VALIDATE_EVERY = 5
    POPULATION = 3
    BATCH = 8
    BASELINE_LR = .001
    TREATMENT_LR = .03
    LOSS = dict(box_weight=5., class_weight=1., positive_weight=1.,
                negative_weight=.25, collision='largest')
    # Keep the GPU duty cycle conservative when this trial is run by itself.
    GPU_MEMORY_MIB = 512


def snapshot(model):
    from array_backend import to_numpy
    return [(to_numpy(f.weights).copy(), to_numpy(f.bias).copy())
            for f in filter_objects(model)]


def restore(model, state):
    for f, (weights, bias) in zip(filter_objects(model), state, strict=True):
        f.weights[...] = f.xp.asarray(weights)
        f.bias = f.xp.asarray(bias)[()]


def run(smoke=False):
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=Trial.GPU_MEMORY_MIB * 1024**2)
    config = json.loads(Trial.MODEL.read_text())
    augmentation = config.pop('augmentation', {})
    _, prepared = load_data()
    source = NormalizedSamples(prepared)
    training = CachedDataset(Slice(source, np.arange(Trial.TRAIN_IMAGES)), 16)
    validation = CachedDataset(Slice(source, np.arange(1024, 1024 + Trial.VALIDATION_IMAGES)), 16)
    epochs = 2 if smoke else Trial.EPOCHS
    train_count = min(Trial.TRAIN_IMAGES, 16) if smoke else Trial.TRAIN_IMAGES
    val_count = min(Trial.VALIDATION_IMAGES, 8) if smoke else Trial.VALIDATION_IMAGES
    if smoke:
        training = CachedDataset(Slice(source, np.arange(train_count)), 16)
        validation = CachedDataset(Slice(source, np.arange(1024, 1024 + val_count)), 16)
    batch = 4 if smoke else Trial.BATCH
    out = Trial.OUTPUT / ('smoke' if smoke else 'comparison')
    out.mkdir(parents=True, exist_ok=True)
    results = dict(model_config=config, dataset='VOC0712 prepared 6-layer comparison slice',
                   train_images=train_count, validation_images=val_count,
                   population=Trial.POPULATION, epochs=epochs, batch=batch,
                   data_seed=Trial.SEED, results={}, finished=False)

    for case in ('baseline', 'map_adaptive_swarm'):
        treatment = case != 'baseline'
        loss = (MapAlignedLoss(iou_weight=1., **Trial.LOSS) if treatment
                else DetectionLoss(**Trial.LOSS))
        learning_rate = Trial.TREATMENT_LR if treatment else Trial.BASELINE_LR
        controller = AdaptiveSwarm(learning_rate=learning_rate) if treatment else None
        states = []
        model = make_network(config, Trial.SEED, device='cuda')
        for slot in range(Trial.POPULATION):
            fresh = make_network(config, Trial.SEED + slot, device='cpu')
            restore(model, snapshot(fresh))
            states.append(snapshot(model))
        records, events = [], []
        started = time.monotonic()
        last_validation = [None] * Trial.POPULATION
        for epoch in range(1, epochs + 1):
            for slot in range(Trial.POPULATION):
                restore(model, states[slot])
                train_epoch(model, training, loss, epoch=epoch,
                    seed=Trial.SEED + slot, limit=0, fixed_subset=False,
                    learning_rate=(controller.learning_rate if treatment else learning_rate),
                    batch_size=batch, started=started, planned_last_epoch=epochs,
                    log_every=0, checkpoint_every=0, checkpoint_seconds=0,
                    checkpoint_callback=lambda *_: None, augmentation=augmentation)
                states[slot] = snapshot(model)
                if epoch % Trial.VALIDATE_EVERY == 0 or epoch == epochs:
                    restore(model, states[slot])
                    values = validate_epoch(model, validation, loss, epoch=epoch,
                        limit=0, seed=Trial.SEED, log_every=0, batch_size=batch,
                        detection_metrics=make_detection_metrics('cuda'))
                    record = dict(epoch=epoch, member=slot, loss=values['total'],
                                  map50=values['map50'])
                    records.append(record)
                    last_validation[slot] = values
                    print(case, json.dumps(record), flush=True)
            if treatment and epoch % Trial.VALIDATE_EVERY == 0:
                top_map = max(v['map50'] for v in last_validation)
                top_loss = min(v['total'] for v in last_validation)
                control = controller.observe(top_map, top_loss)
                if epoch % (2 * Trial.VALIDATE_EVERY) == 0:
                    ranked = sorted(range(Trial.POPULATION),
                                    key=lambda i: (last_validation[i]['map50'],
                                                   -last_validation[i]['total']), reverse=True)
                    donor, recipient = ranked[0], ranked[-1]
                    if donor != recipient and last_validation[donor]['map50'] > last_validation[recipient]['map50']:
                        states[recipient] = [(w.copy(), b.copy()) for w, b in states[donor]]
                        perturb_arrays(states[recipient], controller.noise_strength,
                                       np.random.default_rng(Trial.SEED + epoch))
                        events.append(dict(epoch=epoch, donor=donor, recipient=recipient,
                                           donor_map=last_validation[donor]['map50'],
                                           recipient_map=last_validation[recipient]['map50'],
                                           **control))
            if treatment and epoch % Trial.VALIDATE_EVERY == 0:
                print('ADAPT', json.dumps(dict(epoch=epoch, **controller.__dict__)), flush=True)
        # Export the best validation-mAP checkpoint for this case.
        best = max(records, key=lambda item: (item['map50'], -item['loss']))
        restore(model, states[best['member']])
        save_checkpoint(out / f'{case}_best.npz', model, config, Trial.LOSS,
                        best['epoch'], Trial.SEED + best['member'],
                        training_options={'small_swarm_case': case, 'best_map50': best['map50']})
        results['results'][case] = dict(records=records, replacements=events,
            best=best, elapsed_seconds=time.monotonic()-started,
            initial_learning_rate=Trial.TREATMENT_LR if treatment else Trial.BASELINE_LR,
            adaptive_controller=controller.__dict__ if treatment else None)
        (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    results['finished'] = True
    (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('DONE', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Tiny run for plumbing checks')
    run(parser.parse_args().smoke)
