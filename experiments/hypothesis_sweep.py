"""Second controlled screen: cached CUDA targets, fused loss, graph replay.

All experimental files stay separate from trainer.py and its CPU reference.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from detectionLoss import DetectionLoss
from experiment_config import ExperimentConfig as E
from experiments.focal_objectness import BalancedObjectnessLoss, FocalObjectnessLoss
from experiments.loss_sweep import evaluate, write_json
from trainer import make_network, save_checkpoint, split_indices
from vocDataset import VOCDataset


class Hypotheses:
    OUTPUT = E.OUTPUT / 'hypothesis_sweep'
    CACHE = OUTPUT / 'shared_data'
    MODEL = E.ROOT / 'model_config_6layer.json'
    DATA_SEED = 42
    TRAIN_IMAGES, VAL_IMAGES = 1024, 512
    MEM_IMAGES, MEM_EPOCHS, MEM_BATCH = 32, 1000, 8
    TRAIN_EPOCHS, TRAIN_BATCH = 150, 16
    LOSS = dict(box_weight=5., class_weight=1., positive_weight=1.,
                negative_weight=.25, collision='largest')
    CASES = {
        **{f'baseline_s{s}': dict(mode=0, alpha=.5, gamma=0, seed=s, lr=.001)
           for s in (42, 43, 44)},
        **{f'focal50_s{s}': dict(mode=1, alpha=.5, gamma=2, seed=s, lr=.001)
           for s in (42, 43, 44)},
        'balanced_bce': dict(mode=2, alpha=.5, gamma=0, seed=42, lr=.001),
        'positive_norm_bce': dict(mode=1, alpha=.5, gamma=0, seed=42, lr=.001),
        'focal50_lr3e4': dict(mode=1, alpha=.5, gamma=2, seed=42, lr=.0003),
        'focal50_lr1e4': dict(mode=1, alpha=.5, gamma=2, seed=42, lr=.0001),
        'focal25': dict(mode=1, alpha=.25, gamma=2, seed=42, lr=.001),
        'focal_gamma1': dict(mode=1, alpha=.5, gamma=1, seed=42, lr=.001),
        'focal75': dict(mode=1, alpha=.75, gamma=2, seed=42, lr=.001),
        'balanced_lr3e4': dict(mode=2, alpha=.5, gamma=0, seed=42, lr=.0003),
    }


def prepare():
    root = Hypotheses.CACHE
    root.mkdir(parents=True, exist_ok=True)
    ds = VOCDataset(E.DATASET, split='trainval', image_size=(128, 128), normalize=False)
    train, val = split_indices(len(ds), E.TRAIN_FRACTION, Hypotheses.DATA_SEED)
    selected = np.r_[train[:Hypotheses.TRAIN_IMAGES], val[:Hypotheses.VAL_IMAGES]]
    annotations = []
    images = np.lib.format.open_memmap(root/'images.npy', mode='w+', dtype=np.uint8,
                                      shape=(len(selected), 3, 128, 128))
    for i, index in enumerate(selected):
        sample = ds[int(index)]
        images[i] = sample['image']
        annotations.append(dict(dataset_index=int(index), image_id=sample['image_id'],
                                boxes=sample['boxes'].tolist(), labels=sample['labels'].tolist(),
                                difficult=sample['difficult'].tolist()))
    images.flush()
    write_json(root/'annotations.json', annotations)
    print('PREPARED', len(selected), 'images', flush=True)


def load_data():
    images = np.load(Hypotheses.CACHE/'images.npy', mmap_mode='r')
    annotations = json.loads((Hypotheses.CACHE/'annotations.json').read_text())
    samples = [dict(image=images[i], image_id=a['image_id'],
                    boxes=np.asarray(a['boxes'], np.float32).reshape(-1, 4),
                    labels=np.asarray(a['labels'], np.int64),
                    difficult=np.asarray(a['difficult'], bool))
               for i, a in enumerate(annotations)]
    return images, samples


class NormalizedInput:
    """Evaluation samples are shared uint8 arrays, normalized on the GPU."""
    def __init__(self, model):
        self.model, self.xp = model, model.xp

    def forward(self, images, *, cache=False):
        return self.model.forward(images.astype(self.xp.float32)/255., cache=cache)


def run(case, smoke=False):
    import cupy as cp
    from experiments.cuda_sweep import GraphTrainer, encode
    from gpu_detection_metrics import CUDAVOCDetectionMetrics
    settings = Hypotheses.CASES[case]
    cp.get_default_memory_pool().set_limit(size=320*1024**2)
    config = json.loads(Hypotheses.MODEL.read_text())
    config.pop('augmentation', None)
    images, samples = load_data()
    output = Hypotheses.OUTPUT/case
    output.mkdir(parents=True, exist_ok=True)
    loss = (DetectionLoss(**Hypotheses.LOSS) if settings['mode'] == 0 else
            BalancedObjectnessLoss(alpha=settings['alpha'], **Hypotheses.LOSS)
            if settings['mode'] == 2 else
            FocalObjectnessLoss(alpha=settings['alpha'], gamma=settings['gamma'], **Hypotheses.LOSS))
    report = dict(case=case, settings=settings, data_seed=Hypotheses.DATA_SEED,
                  model_config=config, augmentation=False, regularization=False,
                  engine='GPU-resident uint8 inputs and targets; fused gradient; CUDA graph',
                  smoke=smoke, stages={}, timings={})
    started = time.monotonic()
    for stage in ('memorization', 'holdout'):
        n = Hypotheses.MEM_IMAGES if stage == 'memorization' else Hypotheses.TRAIN_IMAGES
        batch = Hypotheses.MEM_BATCH if stage == 'memorization' else Hypotheses.TRAIN_BATCH
        epochs = Hypotheses.MEM_EPOCHS if stage == 'memorization' else Hypotheses.TRAIN_EPOCHS
        if smoke:
            n, epochs = batch, 2
        training = samples[:n]
        validation = training if stage == 'memorization' else samples[Hypotheses.TRAIN_IMAGES:]
        if smoke:
            validation = validation[:8]
        model = make_network(config, settings['seed'], device='cuda')
        targets, counts = encode(training, config['grid_size'])
        trainer = GraphTrainer(model, images[:n], targets, counts, batch,
                               mode=settings['mode'], alpha=settings['alpha'],
                               gamma=settings['gamma'], learning_rate=settings['lr'])
        trainer.pool.set_limit(size=320*1024**2)
        trainer.capture()
        # Reserve room for the measured larger second stage when scheduler
        # budgets workers. Memory here is tracked, not treated as a GPU peak.
        records = []
        report['stages'][stage] = records
        best = -1.
        training_seconds = evaluation_seconds = 0.
        rng = np.random.default_rng(settings['seed'])
        for epoch in range(epochs+1):
            if epoch == 0 or epoch == epochs or epoch % (100 if stage == 'memorization' else 10) == 0:
                trainer.synchronize()
                t = time.monotonic()
                result = dict(epoch=epoch, elapsed_seconds=time.monotonic()-started,
                              **evaluate(NormalizedInput(model), validation, loss,
                                         detection_evaluator=CUDAVOCDetectionMetrics()))
                evaluation_seconds += time.monotonic()-t
                records.append(result)
                report['pool_reserved_mib'] = dict(default=cp.get_default_memory_pool().total_bytes()/1024**2,
                                                   graph=trainer.pool.total_bytes()/1024**2)
                report['timings'][stage] = dict(training_seconds=training_seconds,
                                               evaluation_seconds=evaluation_seconds)
                write_json(output/('smoke.json' if smoke else 'results.json'), report)
                print(case, stage, json.dumps(result), flush=True)
                if stage == 'holdout' and not smoke and result['map50'] > best:
                    best = result['map50']
                    save_checkpoint(output/'best_map.npz', model, config, Hypotheses.LOSS,
                                    epoch, settings['seed'],
                                    training_options={'experimental_case': case, **settings})
            if epoch == epochs:
                break
            t = time.monotonic()
            trainer.epoch(rng.permutation(n))
            # One wait per epoch, never per batch. This also bounds submission
            # queues when many models share the device and records actual work.
            trainer.stream.synchronize()
            training_seconds += time.monotonic()-t
        trainer.synchronize()
        # cuDNN plans keep their workspaces; captured temporary pools are freed
        # only after graphs, forward caches and model are no longer referenced.
        del trainer, model
        import gc
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    report['finished'] = True
    report['wall_seconds'] = time.monotonic()-started
    write_json(output/('smoke.json' if smoke else 'results.json'), report)
    print('DONE', case, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--case', choices=Hypotheses.CASES)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.case:
        run(args.case, args.smoke)
    else:
        parser.error('Choose --prepare or --case')
