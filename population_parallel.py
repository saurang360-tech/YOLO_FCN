"""Process-isolated concurrent population workers and resource-aware coordinator.

Only the coordinator owns SQLite. Workers acknowledge each checkpoint before
continuing, so a crash cannot advance the population past durable weights.
Separate processes isolate cuDNN handles/workspaces and Python data loading.
"""
from __future__ import annotations
import collections
import copy
import csv
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
import uuid



def worker_main(connection, options, config, output, loss_factory, dataset=None, gate=None):
    """Persistent worker: cascade assigned members through its own CUDA network."""
    # Keep several workers from multiplying BLAS CPU thread counts.
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    from trainer import (make_network, load_checkpoint, save_checkpoint, train_epoch,
                         validate_epoch, make_detection_metrics, CachedDataset,
                         IndexedDataset, split_indices)
    from experiment_config import ExperimentConfig
    from vocDataset import VOCDataset
    output = Path(output)
    device = 'cuda' if options['ENABLE_CUDA'] else 'cpu'
    try:
        if device == 'cuda':
            import cupy as cp
            cp.get_default_memory_pool().set_limit(size=options['GPU_MEMORY_PER_WORKER_MIB']*1024**2)
        model = make_network(config, options['SEED'], device=device)
        if gate is not None:
            base_forward = model.forward
            def guarded_forward(*args, **kwargs):
                gate.wait()
                return base_forward(*args, **kwargs)
            model.forward = guarded_forward
        if dataset is None:
            dataset = VOCDataset(options['DATASET'], split='trainval',
                image_size=tuple(config['input_shape'][1:]), normalize=True,
                cache_dir=output/'sample_cache' if options['ENABLE_DISK_CACHE'] else None)
        ti, vi = split_indices(len(dataset), options['TRAIN_FRACTION'], options['SEED'])
        training = CachedDataset(IndexedDataset(dataset, ti), options['CACHE_IMAGES'])
        validation = CachedDataset(IndexedDataset(dataset, vi), options['CACHE_IMAGES'])
        schedule = type('WorkerSchedule', (ExperimentConfig,), options)(
            options['TRAIN_LIMIT'] or len(training), batch_size=options['BATCH_SIZE'],
            total_epochs=options['TOTAL_EPOCHS'])
        loss = loss_factory(num_classes=config['num_classes'], **options['LOSS'])
        if device == 'cuda':
            # Warm actual batch shape before admitting another worker. No SGD.
            raw = model.forward(model.xp.zeros((options['BATCH_SIZE'],*model.input_shape),dtype=model.xp.float32))
            model.backward(model.xp.zeros_like(raw), input_gradient=False)
            model.zero_grad();model.xp.cuda.get_current_stream().synchronize()
        connection.send(dict(kind='ready',pid=os.getpid()))
        def send(message):
            connection.send(message)
            if connection.recv() != 'ack':raise RuntimeError('Coordinator cancelled job')
        while True:
            job = connection.recv()
            if job is None:break
            member = job['member'];epoch = job['epoch'];started = time.monotonic()
            print(f"[POPULATION TRAIN] worker={os.getpid()} member={member['id']} epoch={epoch}",flush=True)
            load_checkpoint(output/member['checkpoint'],model)
            def checkpoint(completed,progress=None):
                relative=f"weights/m{member['id']:02d}_{uuid.uuid4().hex}.npz"
                save_checkpoint(output/relative,model,config,options['LOSS'],completed,member['seed'],
                    progress=progress,training_options={'population_member':member['id'],'lineage':member['lineage']})
                return relative
            if member['completed'] < epoch:
                def periodic(completed,progress):
                    send(dict(kind='checkpoint',checkpoint=checkpoint(completed,progress),progress=progress))
                metrics=train_epoch(model,training,loss,epoch=epoch,seed=member['seed'],
                    limit=options['TRAIN_LIMIT'],fixed_subset=options['FIXED_SUBSET'],
                    learning_rate=schedule.learning_rate_at_epoch(epoch,options['LEARNING_RATE']),
                    batch_size=options['BATCH_SIZE'],started=started,planned_last_epoch=options['TOTAL_EPOCHS'],
                    log_every=options['LOG_EVERY_IMAGES'],
                    checkpoint_every=options['CHECKPOINT_EVERY_BATCHES']*options['BATCH_SIZE'] if options['ENABLE_CHECKPOINTS'] else 0,
                    checkpoint_seconds=options['CHECKPOINT_SECONDS'] if options['ENABLE_CHECKPOINTS'] else 0,
                    checkpoint_callback=periodic,resume_progress=member['progress'],
                    prefetch_batches=options['PREFETCH_BATCHES'] if options['ENABLE_PREFETCH'] else 0,
                    augmentation=config['augmentation'],
                    weight_decay=schedule.weight_decay_at_epoch(epoch,options['WEIGHT_DECAY']))
                send(dict(kind='trained',checkpoint=checkpoint(epoch),metrics=metrics))
            if job['validate']:
                metrics=validate_epoch(model,validation,loss,epoch=0,seed=options['SEED'],
                    limit=options['VALIDATION_LIMIT'],log_every=options['LOG_EVERY_IMAGES'],
                    batch_size=options['BATCH_SIZE'],display_epoch=epoch,
                    prefetch_batches=options['PREFETCH_BATCHES'] if options['ENABLE_PREFETCH'] else 0,
                    detection_metrics=make_detection_metrics(device) if options['ENABLE_DETECTION_METRICS'] else None)
                send(dict(kind='validated',metrics=metrics))
            send(dict(kind='done'))
    except BaseException:
        try:connection.send(dict(kind='error',traceback=traceback.format_exc()))
        except (OSError,EOFError):pass
        raise
    finally:
        connection.close()


class GPUResources:
    def __init__(self,options):self.options=options
    def sample(self):
        if not self.options['ENABLE_CUDA']:return None
        try:
            raw=subprocess.check_output(['nvidia-smi',
                '--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()[0]
            t,used,total,util=map(float,raw.split(','))
            return dict(temperature=t,used=used,total=total,utilization=util)
        except (OSError,subprocess.SubprocessError,ValueError,IndexError) as exc:
            raise RuntimeError('Cannot monitor CUDA temperature/memory; population stopped safely') from exc
    def admits(self,sample):
        return sample is None or sample['total']-sample['used'] >= (
            self.options['GPU_MEMORY_PER_WORKER_MIB']+self.options['GPU_CONTEXT_OVERHEAD_MIB']+
            self.options['GPU_MEMORY_RESERVE_MIB'])


class ParallelPopulation:
    def __init__(self,runner,*,resources=None):
        self.runner=runner;self.options=runner.options;self.output=runner.output
        self.context=mp.get_context('spawn')
        self.resources=resources or GPUResources(self.options)
        self.workers=[];self.retired=set()
        self.cool_until=None;self.emergency_cooling=False
        self.work_started=time.monotonic();self.last_sample=0.
        self.latest=None;self.utilization=collections.deque(maxlen=8);self.pause_seconds=0.
        self.started=time.monotonic();self.max_busy=0
        self.trace=(self.output/'population_workers.jsonl').open('a',buffering=1)
        self.resource_file=(self.output/'population_resources.csv').open('a',newline='',buffering=1)
        self.resource_writer=csv.writer(self.resource_file)
        if self.resource_file.tell()==0:
            self.resource_writer.writerow(['elapsed_seconds','temperature_c','memory_used_mib','utilization_pct','workers','busy','phase'])

    def event(self,kind,**values):
        self.trace.write(json.dumps(dict(time=time.time(),kind=kind,**values))+'\n')

    def _references(self):
        state=self.runner.state
        keep={m['checkpoint'] for m in state['members']}
        if state['best']:keep.add(state['best']['checkpoint'])
        return keep

    def _prune_retired(self):
        protected=self._references() | {w['source'] for w in self.workers if w.get('source')}
        for relative in list(self.retired-protected):
            (self.output/relative).unlink(missing_ok=True);self.retired.remove(relative)

    def _start(self):
        parent,child=self.context.Pipe()
        gate=self.context.Event();gate.set()
        process=self.context.Process(target=worker_main,args=(child,self.options,self.runner.config,
            str(self.output),self.runner.loss_factory,self.runner.worker_dataset,gate))
        saved_env = {key:os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')}
        try:
            os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            process.start()
        finally:
            for key,value in saved_env.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
        child.close()
        self.workers.append(dict(process=process,connection=parent,gate=gate,ready=False,member=None,source=None))
        self.event('worker_started',pid=process.pid)

    def _pause(self,paused):
        for worker in self.workers:
            worker['gate'].clear() if paused else worker['gate'].set()
            sig=getattr(signal,'SIGSTOP' if paused else 'SIGCONT',None)
            if sig is not None and worker['process'].is_alive():
                try:os.kill(worker['process'].pid,sig)
                except ProcessLookupError:pass

    def _monitor(self):
        now=time.monotonic()
        if now-self.last_sample<1:return
        self.last_sample=now;self.latest=self.resources.sample()
        sample=self.latest
        if sample is None:return
        if sample['temperature']>self.options['GPU_EMERGENCY_TEMPERATURE']:
            if not self.emergency_cooling:
                self.emergency_cooling=True
                if self.cool_until is None:
                    self.cool_until=now+self.options['GPU_COOL_SECONDS']
                self._pause(True)
                self.event('emergency_cooling_started',temperature=sample['temperature'],
                           resume_temperature=self.options['GPU_EMERGENCY_RESUME_TEMPERATURE'])
        if self.cool_until is None and (sample['temperature']>=self.options['GPU_PAUSE_TEMPERATURE'] or
                                       now-self.work_started>=self.options['GPU_WORK_SECONDS']):
            self.cool_until=now+self.options['GPU_COOL_SECONDS']
            self._pause(True);self.event('cooling_started',temperature=sample['temperature'])
        if self.cool_until is not None:
            resume_at=(self.options['GPU_EMERGENCY_RESUME_TEMPERATURE'] if self.emergency_cooling
                       else self.options['GPU_RESUME_TEMPERATURE'])
            if now>=self.cool_until and sample['temperature']<=resume_at:
                if self.emergency_cooling:
                    self.event('emergency_cooling_finished',temperature=sample['temperature'])
                    self.emergency_cooling=False
                self._pause(False);self.cool_until=None;self.work_started=now
                self.utilization.clear();self.event('cooling_finished',temperature=sample['temperature'])
        else:
            self.utilization.append(sample['utilization'])
            if len(self.utilization)==self.utilization.maxlen:
                mean=sum(self.utilization)/len(self.utilization)
                target=self.options['TARGET_GPU_UTILIZATION']
                if mean>target+3:self.pause_seconds=min(.8,self.pause_seconds+.05)
                elif mean<target-8:self.pause_seconds=max(0.,self.pause_seconds-.05)
        self.resource_writer.writerow([round(now-self.started,2),sample['temperature'],sample['used'],
            sample['utilization'],len(self.workers),sum(w['member'] is not None for w in self.workers),
            'cooling' if self.cool_until is not None else 'work'])

    def _receive(self,worker,epoch):
        connection=worker['connection']
        try:message=connection.recv()
        except EOFError:raise RuntimeError(f"Population worker {worker['process'].pid} disconnected")
        kind=message['kind']
        if kind=='error':raise RuntimeError(message['traceback'])
        if kind=='ready':worker['ready']=True;self.event('worker_ready',pid=message['pid']);return
        member=next(m for m in self.runner.state['members'] if m['id']==worker['member'])
        before=self._references()
        if kind=='checkpoint':
            member.update(checkpoint=message['checkpoint'],progress=message['progress'])
            self.runner._commit()
        elif kind=='trained':
            member.update(checkpoint=message['checkpoint'],completed=epoch,progress=None)
            self.runner._commit(metrics=[(member['id'],epoch,'train',message['metrics'])])
        elif kind=='validated':
            self.runner._record_validation(member,epoch,message['metrics'])
        elif kind=='done':
            self.event('job_done',pid=worker['process'].pid,member=member['id'],epoch=epoch)
            worker.update(member=None,source=None)
        else:raise RuntimeError(f'Unexpected worker message: {kind}')
        self.retired |= before-self._references()
        self._prune_retired()
        connection.send('ack')

    def _barrier(self,epoch,validate):
        pending=[m['id'] for m in self.runner.state['members'] if
                 m['completed']<epoch or (validate and m['validated_epoch']<epoch)]
        while pending or any(w['member'] is not None for w in self.workers):
            self._monitor()
            for worker in self.workers:
                if worker['process'].exitcode is not None:
                    raise RuntimeError(f"Population worker exited {worker['process'].exitcode}")
            if self.cool_until is not None:
                time.sleep(.1);continue
            # Warm only one newly admitted worker at a time. Its real allocations
            # are visible before the next admission decision.
            if (pending and len(self.workers)<self.options['MAX_ACTIVE_MEMBERS'] and
                    all(w['ready'] for w in self.workers) and self.resources.admits(self.resources.sample())):
                self._start()
            for worker in self.workers:
                if pending and worker['ready'] and worker['member'] is None:
                    slot=pending.pop(0)
                    member=next(m for m in self.runner.state['members'] if m['id']==slot)
                    worker.update(member=slot,source=member['checkpoint'])
                    worker['connection'].send(dict(member=copy.deepcopy(member),epoch=epoch,validate=validate))
                    self.event('job_started',pid=worker['process'].pid,member=slot,epoch=epoch)
            self.max_busy=max(self.max_busy,sum(w['member'] is not None for w in self.workers))
            if not self.workers and pending:
                if time.monotonic()-self.started>300:
                    raise RuntimeError('Insufficient free GPU memory to admit the first worker after five minutes')
                time.sleep(.2);continue
            connections=wait([w['connection'] for w in self.workers],timeout=.05)
            for connection in connections:
                worker=next(w for w in self.workers if w['connection'] is connection)
                self._receive(worker,epoch)
            # Feedback limits average utilization, not instantaneous GPU bursts.
            if self.pause_seconds and self.cool_until is None:
                self._pause(True)
                try:time.sleep(self.pause_seconds)
                finally:self._pause(False)

    def run(self):
        runner=self.runner;runner._workers_running=True
        try:
            while runner.state['round']<=self.options['TOTAL_EPOCHS']:
                epoch=runner.state['round']
                validate=epoch%self.options['VALIDATE_EVERY_EPOCHS']==0 or epoch==self.options['TOTAL_EPOCHS']
                self._barrier(epoch,validate)
                if validate:runner._selection(epoch)
                else:
                    runner.state['round']=epoch+1;runner._commit()
                # All worker files have been acknowledged at this barrier.
                runner.store.prune(runner.state);self.retired.clear()
            self.event('finished',maximum_overlapping_jobs=self.max_busy)
            print(f'[POPULATION DONE] maximum overlapping member jobs={self.max_busy}',flush=True)
        finally:
            self._pause(False)
            for worker in self.workers:
                process=worker['process']
                if process.is_alive():process.terminate()
            for worker in self.workers:
                process=worker['process'];process.join(timeout=5)
                if process.is_alive():process.kill();process.join()
                worker['connection'].close()
            runner._workers_running=False
            # Canonical state wins if a transaction or callback failed.
            runner.state=runner.store.read()
            runner.store.prune(runner.state)
            self.trace.close();self.resource_file.close()
