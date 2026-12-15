"""One-worker, temperature/memory guarded follow-up experiment plan.

Run: python -u -m experiments.followup_controller
Writes scheduler.json, specs, per-case results and resources.csv locally.
"""
import collections
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import csv
import numpy as np
from experiments.followup_sweep import Followup as F
from experiments.loss_sweep import write_json
from experiment_config import ExperimentConfig as E


def choose_loss(results):
    means={loss:float(np.mean([max(r['map50'] for r in d['records'])
           for d in results if d['spec']['loss']==loss])) for loss in ('normalized','focal')}
    return max(means,key=means.get),means


def main():
    root=E.ROOT;output=F.OUTPUT;output.mkdir(exist_ok=True)
    # Cooling may pause the existing run; its progress/logs are never read.
    main_pid=2384088
    try:
        if b'trainer.py' not in Path(f'/proc/{main_pid}/cmdline').read_bytes():main_pid=None
    except OSError:main_pid=None
    active=None;current=None;done=[];started=time.monotonic();duty=.5
    history=collections.deque(maxlen=12)
    decisions={};phase='initializing'
    def sig(pid,s):
        if pid:
            try:os.kill(pid,s)
            except ProcessLookupError:pass
    def gpu():
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        return list(map(float,raw.strip().split(',')))
    def state():
        write_json(output/'scheduler.json',dict(phase=phase,current=current,active_pid=active.pid if active else None,
            done=done,decisions=decisions,elapsed_seconds=time.monotonic()-started,duty_fraction=duty,
            limits=dict(one_worker=True,pause_c=F.MAX_TEMPERATURE,resume_c=F.RESUME_TEMPERATURE,
                        headroom_mib=F.MEMORY_HEADROOM_MIB,work_seconds=F.WORK_SECONDS,cool_seconds=F.COOL_SECONDS)))
    resource=(output/'resources.csv').open('w',buffering=1)
    writer=csv.writer(resource);writer.writerow(['elapsed_seconds','case','phase','temperature_c','memory_used_mib','gpu_util_pct','duty_fraction'])
    def sample():
        values=gpu();writer.writerow([time.monotonic()-started,current,phase,values[0],values[1],values[3],duty]);return values
    def cool():
        nonlocal phase
        phase='cooling';sig(active.pid if active else None,signal.SIGSTOP);sig(main_pid,signal.SIGSTOP);state()
        begin=time.monotonic()
        while True:
            temp,used,total,util=sample()
            if time.monotonic()-begin>=F.COOL_SECONDS and temp<=F.RESUME_TEMPERATURE:break
            time.sleep(1)
        sig(main_pid,signal.SIGCONT);history.clear()
        print('COOLED',current,temp,flush=True)
    def launch(spec,smoke=False):
        nonlocal active,current,phase,duty
        current=spec['name'];folder=output/current;folder.mkdir(exist_ok=True)
        spec_path=folder/'spec.json';write_json(spec_path,spec)
        result_path=folder/('smoke.json' if smoke else 'results.json')
        if result_path.exists():
            previous=json.loads(result_path.read_text())
            if previous.get('finished'):
                print('ALREADY_COMPLETE',current,'smoke' if smoke else 'full',flush=True);return previous
            raise RuntimeError(f'Incomplete prior result exists: {result_path}; do not silently overwrite it')
        phase='waiting_for_memory';state()
        while True:
            t,used,total,u=sample()
            if t>=F.MAX_TEMPERATURE:cool();phase='waiting_for_memory'
            elif total-used>=F.MEMORY_HEADROOM_MIB:break
            else:time.sleep(5)
        log=(folder/('smoke_console.log' if smoke else 'console.log')).open('w')
        cmd=[str(root/'.venv/bin/python'),'-u','-m','experiments.followup_sweep','--spec',str(spec_path)]
        if smoke:cmd.append('--smoke')
        active=subprocess.Popen(cmd,cwd=root,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT);log.close()
        phase='smoke' if smoke else 'training';state();work=time.monotonic();last_state=work
        while active.poll() is None:
            t,used,total,u=sample();history.append(u)
            try:finished=json.loads(result_path.read_text()).get('finished',False)
            except (OSError,ValueError):finished=False
            if finished:
                # Never leave completed workers stopped and retaining GPU RAM.
                sig(active.pid,signal.SIGCONT);active.wait(timeout=30);break
            if t>=F.MAX_TEMPERATURE or time.monotonic()-work>=F.WORK_SECONDS:
                cool();phase='smoke' if smoke else 'training';work=time.monotonic();state()
            if len(history)==history.maxlen:
                mean=sum(history)/len(history)
                if mean>78:duty=max(.1,duty-.025)
                elif mean<65:duty=min(.5,duty+.015)
            sig(active.pid,signal.SIGCONT);time.sleep(duty)
            if active.poll() is None:sig(active.pid,signal.SIGSTOP);time.sleep(1-duty)
            if time.monotonic()-last_state>=10:state();last_state=time.monotonic()
        rc=active.wait();active=None
        if rc:raise RuntimeError(f'{current} exited {rc}: {folder}')
        result=json.loads(result_path.read_text());assert result['finished']
        if not smoke:done.append(current)
        state();print('SMOKE_OK' if smoke else 'DONE',current,flush=True)
        return result
    def run(spec):
        launch(spec,True);result=launch(spec);cool();return result
    def terminate(signum,frame):raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    try:
        # Exercise mixed-branch capture at main size before any long run.
        launch(dict(name='main_graph_smoke_lr1e4',loss='normalized',seed=42,main=True,augmentation='none'),True)
        results=[]
        for seed in F.SEEDS:
            for loss in ('normalized','focal'):
                results.append(run(dict(name=f'{loss}_s{seed}',loss=loss,seed=seed,augmentation='none')))
        loss,means=choose_loss(results);decisions['loss']=dict(winner=loss,mean_best_validation_map50=means)
        # Single-seed augmentation screen; shares the no-augmentation control.
        control=next(d for d in results if d['spec']['seed']==42 and d['spec']['loss']==loss)
        augmented=[control]
        for kind in ('flip_color','full'):
            augmented.append(run(dict(name=f'{loss}_{kind}',loss=loss,seed=42,augmentation=kind)))
        winner=max(augmented,key=lambda d:max(r['map50'] for r in d['records']))
        aug=winner['spec'].get('augmentation','none')
        decisions['augmentation']=dict(winner=aug,selection='best sampled validation mAP; single seed, exploratory')
        # A new matched pair has identical evaluation cadence and update budget.
        for enabled in (False,True):
            result=run(dict(name='rollback_on' if enabled else 'rollback_off',loss=loss,seed=42,
                            augmentation=aug,rollback=enabled,patience=2,validate_every=5))
            if enabled:
                decisions['rollback']=dict(events=result['events'],exercised=any(e['rewound_epochs']>0 for e in result['events']))
                if not decisions['rollback']['exercised']:
                    print('ROLLBACK NOT EXERCISED: do not claim efficacy',flush=True)
        # Equal settings apart from objectness definition; full dataset & 8-layer model.
        for objective in ('baseline',loss):
            run(dict(name=f'main_full_{objective}',loss=objective,seed=42,main=True,augmentation=aug))
        phase='finished';current=None;state();print('ALL FOLLOWUPS COMPLETE',flush=True)
    except BaseException as exc:
        phase='failed';decisions['failure']=repr(exc);state();print('FAILED',repr(exc),flush=True)
        if active:
            sig(active.pid,signal.SIGTERM);sig(active.pid,signal.SIGCONT)
            try:active.wait(timeout=10)
            except subprocess.TimeoutExpired:active.kill()
        raise
    finally:
        sig(main_pid,signal.SIGCONT);resource.close()


if __name__=='__main__':main()
