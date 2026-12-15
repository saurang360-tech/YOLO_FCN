"""Longer controlled follow-ups; no changes to the production trainer/config.

Sequential orchestration lives in followup_controller.py. Full-dataset cases
stream decoded batches rather than placing the dataset on the GPU.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from augmentation import augment_sample
from detectionLoss import DetectionLoss
from experiment_config import ExperimentConfig as E
from experiments.hypothesis_sweep import Hypotheses, load_data, NormalizedInput
from experiments.focal_objectness import FocalObjectnessLoss
from experiments.loss_sweep import evaluate, write_json, SweepConfig
from trainer import make_network, save_checkpoint, split_indices
from vocDataset import VOCDataset


class Followup:
    OUTPUT = E.OUTPUT / 'followup_sweep'
    SMALL_EPOCHS = 300
    SMALL_BATCH = 16
    SMALL_VALIDATE_EVERY = 10
    MAIN_EPOCHS = 40
    MAIN_LEARNING_RATE = .0001
    MAIN_BATCH = 8
    MAIN_VALIDATE_EVERY = 5
    SEEDS = (42, 43, 44)
    LEARNING_RATE = .001
    ROLLBACK_PATIENCE = 2
    MAX_ROLLBACKS = 5
    AUGMENTATION = dict(horizontal_flip_prob=.5,rotation_prob=.5,
                        brightness=.15,contrast=.15,saturation=.10)
    MAX_TEMPERATURE = 74
    RESUME_TEMPERATURE = 65
    MEMORY_HEADROOM_MIB = 2200
    COOL_SECONDS = 30
    WORK_SECONDS = 120


def parameters(model):
    """Include every mixed-kernel branch; preserve captured array addresses."""
    def walk(layer):
        if hasattr(layer,'branches'):
            for branch in layer.branches:yield from walk(branch)
        elif hasattr(layer,'weights'):yield layer
    return [layer for top in model.layers for layer in walk(top)]


def save_state(model):
    import cupy as cp
    return [(cp.asnumpy(layer.weights),cp.asnumpy(layer.biases)) for layer in parameters(model)]


def restore_state(model,state):
    import cupy as cp
    for layer,(w,b) in zip(parameters(model),state,strict=True):
        layer.weights.set(w);layer.biases.set(b)
    cp.cuda.get_current_stream().synchronize()


def make_graph(model,images,targets,counts,batch,mode,gamma,learning_rate=None):
    lr = Followup.LEARNING_RATE if learning_rate is None else learning_rate
    import cupy as cp
    from experiments.cuda_sweep import GraphTrainer
    trainer=GraphTrainer(model,images,targets,counts,batch,mode=mode,alpha=.5,
                         gamma=gamma,learning_rate=lr)
    trainer.pool.set_limit(size=1024*1024**2)
    rate=cp.asarray([lr],dtype=cp.float32)
    def step(_):
        for layer in parameters(model):
            layer.weights -= rate*layer.grad_weights
            layer.biases -= rate*layer.grad_biases
    model.step=step
    original=save_state(model)
    trainer.capture()
    # GraphTrainer's original single-convolution backup misses mixed branches.
    # Restore all branch arrays after warmup, without replacing GPU pointers.
    restore_state(model,original)
    return trainer,rate


class DatasetSelection:
    def __init__(self,dataset,indices):self.dataset,self.indices=dataset,np.asarray(indices)
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        if isinstance(index,slice):return [self.dataset[int(i)] for i in self.indices[index]]
        return self.dataset[int(self.indices[index])]


def transformed(samples,kind,rng):
    if kind=='none':return samples
    cfg=dict(Followup.AUGMENTATION)
    if kind=='flip_color':cfg['rotation_prob']=0.
    elif kind!='full':raise ValueError(kind)
    result=[]
    for sample in samples:
        source=dict(sample,image=np.asarray(sample['image'],np.float32)/255.)
        changed=augment_sample(source,cfg,rng)
        result.append(dict(changed,image=np.rint(changed['image']*255).astype(np.uint8)))
    return result


def run(spec,smoke=False):
    import cupy as cp
    from experiments.cuda_sweep import encode
    from gpu_detection_metrics import CUDAVOCDetectionMetrics
    cp.get_default_memory_pool().set_limit(size=768*1024**2)
    full=spec.get('main',False)
    config=json.loads((E.ROOT/('model_config_8layer_224.json' if full else 'model_config_6layer.json')).read_text())
    config.pop('augmentation',None)
    batch=Followup.MAIN_BATCH if full else Followup.SMALL_BATCH
    epochs=4 if smoke else Followup.MAIN_EPOCHS if full else Followup.SMALL_EPOCHS
    interval=1 if smoke else spec.get('validate_every', Followup.MAIN_VALIDATE_EVERY if full else Followup.SMALL_VALIDATE_EVERY)
    mode=0 if spec['loss']=='baseline' else 1
    gamma=2 if spec['loss']=='focal' else 0
    if full:
        ds=VOCDataset(E.DATASET,split='trainval',image_size=(224,224),normalize=False)
        ti,vi=split_indices(len(ds),E.TRAIN_FRACTION,42)
        training=DatasetSelection(ds,ti[:batch] if smoke else ti)
        validation=DatasetSelection(ds,vi[:8] if smoke else vi)
    else:
        images,samples=load_data()
        training=samples[:batch if smoke else 1024]
        validation=samples[1024:][:8 if smoke else 512]
    first=training[:batch]
    targets,counts=encode(first if full else training,config['grid_size'])
    model=make_network(config,spec['seed'],device='cuda')
    trainer,rate=make_graph(model,np.stack([s['image'] for s in (first if full else training)]),
                            targets,counts,batch,mode,gamma,
                            Followup.MAIN_LEARNING_RATE if full else Followup.LEARNING_RATE)
    loss=(DetectionLoss(**Hypotheses.LOSS) if mode==0 else
          FocalObjectnessLoss(alpha=.5,gamma=gamma,**Hypotheses.LOSS))
    folder=Followup.OUTPUT/spec['name'];folder.mkdir(parents=True,exist_ok=True)
    report=dict(spec=spec,smoke=smoke,train_images=len(training),validation_images=len(validation),
                model_config=config,epochs_budget=epochs,data_seed=42,batch=batch,
                learning_rate=Followup.MAIN_LEARNING_RATE if full else Followup.LEARNING_RATE,decay=False,regularization=False,
                validation_every=interval,rollback_patience=spec.get('patience',Followup.ROLLBACK_PATIENCE),
                max_rollbacks=Followup.MAX_ROLLBACKS,records=[],events=[],finished=False,
                budget='attempted epochs; rollback rewinds logical epoch, not compute budget',
                full_data_tail='repeat last image to fill final batch; same padding in both controls' if full else None)
    best=-1.;window=[];rollbacks=0;logical=0;started=time.monotonic()
    rng=np.random.default_rng(spec['seed']);aug_rng=np.random.default_rng(spec['seed']+1000)
    # Limit evaluator's working batch for the larger architecture as well.
    SweepConfig.TRAIN_BATCH=batch
    for attempt in range(epochs+1):
        if attempt%interval==0 or attempt==epochs:
            trainer.synchronize()
            metrics=evaluate(NormalizedInput(model),validation,loss,detection_evaluator=CUDAVOCDetectionMetrics())
            if not all(np.isfinite(v) for v in metrics.values() if isinstance(v,(float,int))):
                raise FloatingPointError('Nonfinite validation metrics')
            record=dict(attempt=attempt,logical_epoch=logical,elapsed_seconds=time.monotonic()-started,**metrics)
            report['records'].append(record)
            if metrics['map50']>best:
                best=metrics['map50'];window.clear()
                if not smoke:
                    save_checkpoint(folder/'best_map.npz',model,config,Hypotheses.LOSS,logical,spec['seed'],
                                    training_options=dict(followup_spec=spec,attempt=attempt))
            elif spec.get('rollback') and rollbacks<Followup.MAX_ROLLBACKS:
                window.append(dict(map50=metrics['map50'],epoch=logical,attempt=attempt,weights=save_state(model)))
                if len(window)>=report['rollback_patience']:
                    chosen=max(window,key=lambda row:row['map50'])
                    restore_state(model,chosen['weights']);logical=chosen['epoch'];rollbacks+=1
                    report['events'].append(dict(type='rollback',attempt=attempt,selected_attempt=chosen['attempt'],
                       logical_epoch=logical,rewound_epochs=record['logical_epoch']-logical,map50=chosen['map50'],count=rollbacks))
                    window.clear()
            write_json(folder/('smoke.json' if smoke else 'results.json'),report)
            print(spec['name'],json.dumps(record),flush=True)
        if attempt==epochs:break
        order=rng.permutation(len(training))
        if full:
            # Stream one batch: bounded RAM/GPU use, no multi-GB decoded cache.
            for start in range(0,len(order),batch):
                indices=order[start:start+batch]
                current=[training[int(i)] for i in indices]
                current=transformed(current,spec.get('augmentation','none'),aug_rng)
                current += [current[-1]]*(batch-len(current))
                target,count=encode(current,config['grid_size'])
                trainer.images.set(np.stack([s['image'] for s in current]))
                trainer.targets.set(target);trainer.counts.set(count)
                cp.cuda.get_current_stream().synchronize()
                trainer.epoch(np.arange(batch));trainer.synchronize()
        else:
            if spec.get('augmentation','none')!='none':
                current=transformed(training,spec['augmentation'],aug_rng)
                target,count=encode(current,config['grid_size'])
                trainer.images.set(np.stack([s['image'] for s in current]))
                trainer.targets.set(target);trainer.counts.set(count)
                cp.cuda.get_current_stream().synchronize()
            trainer.epoch(order);trainer.synchronize()
        logical+=1
    report.update(finished=True,best_map50=best,wall_seconds=time.monotonic()-started)
    write_json(folder/('smoke.json' if smoke else 'results.json'),report)
    print('DONE',spec['name'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();run(json.loads(a.spec.read_text()),a.smoke)
