"""Sequential cumulative ablation; isolated from production training.

Equal attempted-update budgets. Rollbacks rewind model/logical epoch, not the
compute budget or decay clock. No random weight perturbation in this screen.
"""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
from augmentation import augment_sample
from experiments.hypothesis_sweep import Hypotheses, load_data, NormalizedInput
from experiments.focal_objectness import FocalObjectnessLoss
from experiments.loss_sweep import evaluate, write_json
from trainer import make_network, save_checkpoint


class Cascade:
    OUTPUT = Hypotheses.OUTPUT.parent / 'cascade_sweep'
    EPOCHS = 150
    BATCH = 16
    VALIDATE_EVERY = 10
    SEED = 42
    LR = .001
    DECAY_START_FRACTION = .5
    FINAL_LR_FRACTION = .25
    PATIENCE = 5
    MAX_ROLLBACKS = 5
    CASES = {
        '01_normalized': dict(augmentation=False, decay=False, rollback=False),
        '02_augmentation': dict(augmentation=True, decay=False, rollback=False),
        '03_late_decay': dict(augmentation=True, decay=True, rollback=False),
        '04_map_rollback': dict(augmentation=True, decay=True, rollback=True),
    }


def learning_rate(attempt, total, enabled):
    progress = max(0., min(1., (attempt / total - Cascade.DECAY_START_FRACTION)
                                / (1 - Cascade.DECAY_START_FRACTION)))
    return Cascade.LR * (Cascade.FINAL_LR_FRACTION ** progress if enabled else 1.)


def rollback_choice(window):
    """Use validation mAP only; ties favor the earlier point."""
    return max(window, key=lambda item: item['map50'])


def run(case, smoke=False):
    import cupy as cp
    from experiments.cuda_sweep import GraphTrainer, encode
    from gpu_detection_metrics import CUDAVOCDetectionMetrics
    options = Cascade.CASES[case]
    # Separate process per case avoids retaining previous cuDNN workspaces.
    cp.get_default_memory_pool().set_limit(size=512 * 1024**2)
    images, samples = load_data()
    n = Cascade.BATCH if smoke else Hypotheses.TRAIN_IMAGES
    training = samples[:n]
    validation = samples[Hypotheses.TRAIN_IMAGES:][:8 if smoke else 512]
    config = json.loads(Hypotheses.MODEL.read_text())
    augmentation = config.pop('augmentation')
    model = make_network(config, Cascade.SEED, device='cuda')
    targets, counts = encode(training, config['grid_size'])
    trainer = GraphTrainer(model, images[:n], targets, counts, Cascade.BATCH,
                           mode=1, alpha=.5, gamma=0, learning_rate=Cascade.LR)
    trainer.pool.set_limit(size=512 * 1024**2)
    # Device scalar lets the captured SGD use a new LR without recapturing.
    rate = cp.asarray([Cascade.LR], dtype=cp.float32)
    arrays = [(layer.weights, layer.biases) for layer in model.layers if hasattr(layer, 'weights')]
    def scheduled_step(_):
        for layer in model.layers:
            if hasattr(layer, 'weights'):
                layer.weights -= rate * layer.grad_weights
                layer.biases -= rate * layer.grad_biases
    model.step = scheduled_step
    trainer.capture()
    loss = FocalObjectnessLoss(alpha=.5, gamma=0, **Hypotheses.LOSS)
    output = Cascade.OUTPUT / case
    output.mkdir(parents=True, exist_ok=True)
    epochs = 2 if smoke else Cascade.EPOCHS
    interval = 1 if smoke else Cascade.VALIDATE_EVERY
    rng_order = np.random.default_rng(Cascade.SEED)
    rng_aug = np.random.default_rng(Cascade.SEED + 1000)
    report = dict(case=case, options=options, seed=Cascade.SEED, data_seed=42,
                  train_images=n, validation_images=len(validation), epochs_budget=epochs,
                  model_config=config, augmentation_config=augmentation,
                  loss=dict(alpha=.5, gamma=0, **Hypotheses.LOSS),
                  schedule=dict(initial_lr=Cascade.LR, start_fraction=.5, final_fraction=.25,
                                clock='attempted epochs; never reset by rollback'),
                  rollback=dict(patience=Cascade.PATIENCE, maximum=Cascade.MAX_ROLLBACKS,
                                selection='max validation mAP among five non-improving checks',
                                perturbation=False),
                  records=[], events=[], finished=False)
    started = time.monotonic()
    best_map = -1.; window = []; logical_epoch = 0; rollback_count = 0
    def snapshot():
        # Store CPU copies only: five windows cost <5 MiB, no GPU snapshots.
        return [(cp.asnumpy(w), cp.asnumpy(b)) for w,b in arrays]
    def restore(state):
        for (w,b),(saved_w,saved_b) in zip(arrays,state):
            w.set(saved_w); b.set(saved_b)
        cp.cuda.Device().synchronize()
    for attempt in range(epochs + 1):
        if attempt % interval == 0 or attempt == epochs:
            trainer.synchronize()
            metrics = evaluate(NormalizedInput(model), validation, loss,
                               detection_evaluator=CUDAVOCDetectionMetrics())
            record = dict(attempt=attempt, logical_epoch=logical_epoch,
                          elapsed_seconds=time.monotonic()-started,
                          learning_rate=learning_rate(max(attempt-1,0), epochs, options['decay']), **metrics)
            report['records'].append(record)
            if metrics['map50'] > best_map:
                best_map = metrics['map50']; window.clear()
                if not smoke:
                    save_checkpoint(output/'best_map.npz', model, config, Hypotheses.LOSS,
                                    logical_epoch, Cascade.SEED,
                                    training_options={'cascade_case':case,'attempt':attempt})
            elif options['rollback'] and rollback_count < Cascade.MAX_ROLLBACKS:
                window.append(dict(map50=metrics['map50'], epoch=logical_epoch,
                                   attempt=attempt, weights=snapshot()))
                if len(window) == Cascade.PATIENCE:
                    chosen = rollback_choice(window)
                    restore(chosen['weights']); logical_epoch = chosen['epoch']; rollback_count += 1
                    report['events'].append(dict(type='rollback',attempt=attempt,
                        selected_attempt=chosen['attempt'],logical_epoch=logical_epoch,
                        selected_map50=chosen['map50'],count=rollback_count))
                    window.clear()
            write_json(output/('smoke.json' if smoke else 'results.json'),report)
            print(case, json.dumps(record),flush=True)
        if attempt == epochs: break
        if options['augmentation']:
            augmented = []
            for sample in training:
                normalized = dict(sample,image=np.asarray(sample['image'],np.float32)/255.)
                changed = augment_sample(normalized,augmentation,rng_aug)
                augmented.append(dict(changed,image=np.rint(changed['image']*255).astype(np.uint8)))
            target, count = encode(augmented, config['grid_size'])
            trainer.images.set(np.stack([s['image'] for s in augmented]))
            trainer.targets.set(target); trainer.counts.set(count)
        rate.set(np.asarray([learning_rate(attempt,epochs,options['decay'])],np.float32))
        # Default-stream uploads must finish before graph's nonblocking stream.
        cp.cuda.get_current_stream().synchronize()
        trainer.epoch(rng_order.permutation(n)); trainer.synchronize()
        logical_epoch += 1
    report.update(finished=True,wall_seconds=time.monotonic()-started,best_map50=best_map)
    write_json(output/('smoke.json' if smoke else 'results.json'),report)
    print('DONE',case,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=Cascade.CASES,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();run(args.case,args.smoke)
