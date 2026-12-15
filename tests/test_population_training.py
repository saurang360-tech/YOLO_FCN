import copy
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest
import population_train as p
from population_config import PopulationConfig


def test_loss_and_map_replace_worst_third_simultaneously():
    scores={0:4.,1:1.,2:6.,3:3.,4:2.,5:5.}
    assert p.replacement_pairs(scores)==[(2,1),(5,4)]
    assert p.replacement_pairs(scores,metric='map50')==[(1,2),(4,5)]
    assert p.replacement_pairs({0:1.,1:1.,2:1.})==[]
    with pytest.raises(FloatingPointError):p.replacement_pairs({0:1.,1:float('nan'),2:2.})


def test_weighted_validation_score_normalizes_loss_and_map_before_blending():
    metrics = {
        0: {'total': 1., 'map50': .1},
        1: {'total': 2., 'map50': .9},
        2: {'total': 3., 'map50': .5},
    }
    scores = p.weighted_validation_scores(metrics, 40, 60)
    assert scores[1] == pytest.approx(.8)  # Best mAP outweighs, but does not erase, loss.
    assert scores[0] == pytest.approx(.4)  # Best loss, weakest mAP.
    assert scores[2] == pytest.approx(.3)
    with pytest.raises(FloatingPointError):
        p.weighted_validation_scores({0: {'total': 1, 'map50': float('nan')}})


def test_weighted_delta_score_rewards_loss_drop_and_map_gain():
    current = {
        0: {'total': .8, 'map50': .3},
        1: {'total': 1.1, 'map50': .6},
    }
    previous = {
        0: {'total': 1., 'map50': .2},
        1: {'total': 1., 'map50': .2},
    }
    scores, deltas = p.weighted_delta_scores(current, previous, 40, 60)
    assert deltas[0] == {'loss': pytest.approx(-.2), 'map50': pytest.approx(.1)}
    assert deltas[1] == {'loss': pytest.approx(.1), 'map50': pytest.approx(.4)}
    assert scores[1] == pytest.approx(.6)  # 60% mAP gain outweighs 40% loss regression.
    assert scores[0] == pytest.approx(.4)


def test_scratch_swarm_uses_requested_randomness_lanes():
    assert PopulationConfig.MODEL_CONFIG.name == 'model_config_8layer_224.json'
    assert PopulationConfig.LEARNING_RATE == .005
    assert PopulationConfig.LEARNING_RATE_DECAY_POWER == .5
    assert PopulationConfig.MEMBER_RANDOMNESS_STRENGTHS == (.01, .025, .05)
    assert PopulationConfig.INITIAL_WEIGHTS is None
    assert PopulationConfig.RANK_BY == 'delta_weighted'
    assert PopulationConfig.LOSS_SELECTION_WEIGHT == 40
    assert PopulationConfig.MAP_SELECTION_WEIGHT == 60


@pytest.mark.parametrize('key,value', [('POPULATION_SIZE',2),('SELECT_EVERY_VALIDATIONS',0),
    ('REPLACE_FRACTION',.5),('RANK_BY','accuracy'),('ENABLE_VALIDATION',False)])
def test_invalid_settings_rejected(key,value):
    options=p.settings_snapshot(PopulationConfig);options[key]=value
    with pytest.raises(ValueError):p.validate_settings(options)


def test_sql_transaction_failure_leaves_manifest_and_metrics_unchanged(tmp_path):
    store=p.PopulationStore(tmp_path/'population.sqlite');state=dict(round=1)
    store.commit(state,replacement=dict(cycle=1))
    with pytest.raises(sqlite3.IntegrityError):
        store.commit(dict(round=2),metrics=[(0,1,'val',dict(total=1.))],replacement=dict(cycle=1))
    assert store.read()==state
    assert store.connection.execute('SELECT COUNT(*) FROM metrics').fetchone()[0]==0
    store.close()


class TinyDataset:
    def __len__(self):return 8
    def __getitem__(self,index):
        return dict(image=np.random.default_rng(index).random((3,8,8),dtype=np.float32),
            boxes=np.array([[0,0,4,4]],np.float32),labels=np.array([index%2]),
            difficult=np.array([False]),image_id=str(index))


def settings(tmp_path,epochs=2,cadence=1):
    config=dict(input_shape=[3,8,8],grid_size=8,num_classes=2,architecture=[
        dict(filter_groups=[dict(count=7,kernel=1)],activation='linear')])
    path=tmp_path/'model.json';path.write_text(json.dumps(config))
    class Tiny(PopulationConfig):
        ENABLE_CUDA=False
        MAX_ACTIVE_MEMBERS=1
        MODEL_CONFIG=path
        INITIAL_WEIGHTS=None
        OUTPUT=tmp_path/'run'
        POPULATION_SIZE=3
        RANK_BY='loss'
        TOTAL_EPOCHS=epochs
        BATCH_SIZE=2
        TRAIN_FRACTION=.75
        VALIDATE_EVERY_EPOCHS=1
        SELECT_EVERY_VALIDATIONS=cadence
        ENABLE_DETECTION_METRICS=False
        ENABLE_DISK_CACHE=False
        ENABLE_PREFETCH=False
        ENABLE_AUGMENTATION=False
        ENABLE_WEIGHT_DECAY=False
        ENABLE_LEARNING_RATE_DECAY=False
        LEARNING_RATE=.001
        LOG_EVERY_IMAGES=0
        ENABLE_CHECKPOINTS=True
        CHECKPOINT_EVERY_BATCHES=1
        CHECKPOINT_SECONDS=0
    return Tiny


def test_actual_cpu_training_preserves_seeds_history_and_bounds_storage(tmp_path):
    cls=settings(tmp_path);runner=p.PopulationRunner(cls,dataset=TinyDataset())
    seeds=[m['seed'] for m in runner.state['members']]
    runner.run()
    store=p.PopulationStore(cls.OUTPUT/'population.sqlite');state=store.read()
    assert state['round']==3 and state['validation_cycle']==2
    assert [m['seed'] for m in state['members']]==seeds
    assert len(set(seeds))==3
    assert store.connection.execute('SELECT COUNT(*) FROM metrics').fetchone()[0]==12
    assert store.connection.execute('SELECT COUNT(*) FROM replacements').fetchone()[0]==2
    assert all(m['progress'] is None and m['completed']==2 for m in state['members'])
    assert len(list((cls.OUTPUT/'weights').glob('*.npz')))<=4
    assert all((cls.OUTPUT/f'member_{i:02d}/metrics.csv').exists() for i in range(3))
    store.close()
    # Resume a completed population is a no-op, even if new class defaults differ.
    p.PopulationRunner(cls,resume=cls.OUTPUT/'population.sqlite',dataset=TinyDataset()).run()


def test_selection_cadence_and_recipient_stream_survive_replacement(tmp_path):
    cls=settings(tmp_path,epochs=3,cadence=3);runner=p.PopulationRunner(cls,dataset=TinyDataset())
    # Force a known ranking while exercising the real trained checkpoints.
    def validate(member,epoch):
        member.update(validated_epoch=epoch,score=float(member['id']+1))
        runner._commit(metrics=[(member['id'],epoch,'val',dict(total=member['score']))])
    runner._validate_member=validate
    runner.run()
    store=p.PopulationStore(cls.OUTPUT/'population.sqlite');state=store.read()
    assert store.connection.execute('SELECT COUNT(*) FROM replacements').fetchone()[0]==1
    event=json.loads(store.connection.execute('SELECT payload FROM replacements').fetchone()[0])
    assert event['cycle']==3 and event['replacements'][0]['recipient']==2
    assert event['replacements'][0]['donor']==0
    assert state['members'][2]['checkpoint']!=state['members'][0]['checkpoint']
    assert state['members'][2]['seed']!=state['members'][0]['seed']
    assert state['members'][2]['completed']==3 and state['members'][2]['lineage']==1
    assert state['members'][2]['randomness_strength']==.05
    assert state['members'][0]['lineage']==0  # control lane is never replaced
    store.close()


def test_interrupted_batch_resume_matches_uninterrupted_training(tmp_path,monkeypatch):
    uninterrupted=tmp_path/'reference';uninterrupted.mkdir()
    cls=settings(uninterrupted);p.PopulationRunner(cls,dataset=TinyDataset()).run()
    interrupted=tmp_path/'interrupted';interrupted.mkdir()
    other=settings(interrupted);runner=p.PopulationRunner(other,dataset=TinyDataset())
    original_commit=runner._commit
    def interrupt(**kwargs):
        original_commit(**kwargs)
        member=runner.state['members'][0]
        if member['progress'] and member['progress']['seen']==2:raise KeyboardInterrupt
    runner._commit=interrupt
    with pytest.raises(KeyboardInterrupt):runner.run()
    resumed=p.PopulationRunner(other,resume=other.OUTPUT/'population.sqlite',dataset=TinyDataset());resumed.run()
    a=p.PopulationStore(cls.OUTPUT/'population.sqlite');b=p.PopulationStore(other.OUTPUT/'population.sqlite')
    for ma,mb in zip(a.read()['members'],b.read()['members']):
        with np.load(cls.OUTPUT/ma['checkpoint']) as wa,np.load(other.OUTPUT/mb['checkpoint']) as wb:
            for key in wa.files:
                if key!='metadata':np.testing.assert_array_equal(wa[key],wb[key])
    assert a.connection.execute('SELECT member,epoch,phase,payload FROM metrics ORDER BY member,epoch,phase').fetchall()==b.connection.execute('SELECT member,epoch,phase,payload FROM metrics ORDER BY member,epoch,phase').fetchall()
    a.close();b.close()


def test_resume_rejects_changed_dataset(tmp_path):
    cls=settings(tmp_path);runner=p.PopulationRunner(cls,dataset=TinyDataset());runner.store.close()
    class Changed(TinyDataset):
        image_ids=['changed']*8
    with pytest.raises(ValueError,match='Dataset image list'):
        p.PopulationRunner(cls,resume=cls.OUTPUT/'population.sqlite',dataset=Changed())


def test_map_selection_and_fixed_validation_subset(tmp_path,monkeypatch):
    cls=settings(tmp_path,epochs=1)
    class Map(cls):
        RANK_BY='map50'
        ENABLE_DETECTION_METRICS=True
    calls=[]
    def validate(model,dataset,loss,**kwargs):
        calls.append((kwargs['epoch'],kwargs['seed'],kwargs['limit']))
        return dict(total=10.-len(calls),map50=len(calls)/10.)
    monkeypatch.setattr(p,'validate_epoch',validate)
    runner=p.PopulationRunner(Map,dataset=TinyDataset());runner.run()
    store=p.PopulationStore(cls.OUTPUT/'population.sqlite');state=store.read()
    event=json.loads(store.connection.execute('SELECT payload FROM replacements').fetchone()[0])
    assert event['metric']=='map50'
    assert event['replacements'][0]['recipient']==1 and event['replacements'][0]['donor']==2
    assert event['replacements'][0]['randomness_strength']==.025
    assert state['members'][0]['lineage']==0
    assert state['best']['member']==2
    assert len(set(calls))==1
    store.close()


def test_failed_selection_transaction_recovers_old_population(tmp_path,monkeypatch):
    cls=settings(tmp_path,epochs=1);runner=p.PopulationRunner(cls,dataset=TinyDataset())
    def validate(member,epoch):
        member.update(validated_epoch=epoch,score=float(member['id']+1))
        runner._commit(metrics=[(member['id'],epoch,'val',dict(total=member['score']))])
    runner._validate_member=validate
    real=runner.store.commit
    def fail_selection(state,**kwargs):
        if kwargs.get('replacement') is not None:raise OSError('simulated interrupted selection')
        return real(state,**kwargs)
    runner.store.commit=fail_selection
    with pytest.raises(OSError):runner.run()
    store=p.PopulationStore(cls.OUTPUT/'population.sqlite');state=store.read()
    assert state['round']==1 and state['validation_cycle']==0
    assert len({m['checkpoint'] for m in state['members']})==3
    assert all((cls.OUTPUT/m['checkpoint']).exists() for m in state['members'])
    store.close()
    resumed=p.PopulationRunner(cls,resume=cls.OUTPUT/'population.sqlite',dataset=TinyDataset());resumed.run()
    store=p.PopulationStore(cls.OUTPUT/'population.sqlite')
    assert store.read()['round']==2 and store.read()['validation_cycle']==1
    store.close()


def test_cuda_population_switch_and_resume(tmp_path):
    cp=pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():pytest.skip('CUDA unavailable')
    except cp.cuda.runtime.CUDARuntimeError:pytest.skip('CUDA unavailable')
    cls=settings(tmp_path,epochs=1)
    class CUDA(cls):ENABLE_CUDA=True
    runner=p.PopulationRunner(CUDA,dataset=TinyDataset());runner.run()
    p.PopulationRunner(CUDA,resume=cls.OUTPUT/'population.sqlite',dataset=TinyDataset()).run()
    store=p.PopulationStore(cls.OUTPUT/'population.sqlite')
    assert store.read()['round']==2
    assert store.connection.execute('SELECT COUNT(*) FROM metrics').fetchone()[0]==6
    store.close()


def test_dry_run_creates_no_output_and_resume_uses_saved_settings(tmp_path,monkeypatch):
    cls=settings(tmp_path)
    monkeypatch.setattr(p,'PopulationConfig',cls)
    p.main(['--dry-run'])
    assert not cls.OUTPUT.exists()
    runner=p.PopulationRunner(cls,dataset=TinyDataset());runner.store.close()
    database=cls.OUTPUT/'population.sqlite'
    class InvalidDefaults(cls):POPULATION_SIZE=2
    monkeypatch.setattr(p,'PopulationConfig',InvalidDefaults)
    p.main([str(database),'--dry-run'])
    store=p.PopulationStore(database)
    assert store.read()['round']==1
    assert store.connection.execute('SELECT COUNT(*) FROM metrics').fetchone()[0]==0
    store.close()


class SlowTinyDataset(TinyDataset):
    def __getitem__(self,index):
        import time
        time.sleep(.05)
        return super().__getitem__(index)


def test_parallel_jobs_overlap_and_match_serial_weights(tmp_path):
    serial=tmp_path/'serial';serial.mkdir()
    config=settings(serial,epochs=2);p.PopulationRunner(config,dataset=SlowTinyDataset()).run()
    parallel=tmp_path/'parallel';parallel.mkdir()
    base=settings(parallel,epochs=2)
    class Parallel(base):MAX_ACTIVE_MEMBERS=2
    runner=p.PopulationRunner(Parallel,dataset=SlowTinyDataset());runner.run()
    events=[json.loads(line) for line in (Parallel.OUTPUT/'population_workers.jsonl').read_text().splitlines()]
    assert len({e['pid'] for e in events if e['kind']=='worker_started'})==2
    assert next(e for e in events if e['kind']=='finished')['maximum_overlapping_jobs']==2
    a=p.PopulationStore(config.OUTPUT/'population.sqlite');b=p.PopulationStore(Parallel.OUTPUT/'population.sqlite')
    for ma,mb in zip(a.read()['members'],b.read()['members']):
        with np.load(config.OUTPUT/ma['checkpoint']) as wa,np.load(Parallel.OUTPUT/mb['checkpoint']) as wb:
            for key in wa.files:
                if key!='metadata':np.testing.assert_array_equal(wa[key],wb[key])
    assert a.connection.execute('SELECT member,epoch,phase,payload FROM metrics ORDER BY member,epoch,phase').fetchall()==b.connection.execute('SELECT member,epoch,phase,payload FROM metrics ORDER BY member,epoch,phase').fetchall()
    assert len(list((Parallel.OUTPUT/'weights').glob('*.npz')))<=4
    a.close();b.close()


def test_resource_admission_and_invalid_parallel_settings(tmp_path):
    from population_parallel import GPUResources
    options=p.settings_snapshot(PopulationConfig);resources=GPUResources(options)
    assert resources.admits(dict(total=8192,used=1000))
    assert not resources.admits(dict(total=8192,used=7000))
    for key,value in [('MAX_ACTIVE_MEMBERS',0),('MAX_ACTIVE_MEMBERS',7),
                      ('GPU_RESUME_TEMPERATURE',80),('TARGET_GPU_UTILIZATION',101)]:
        changed=copy.deepcopy(options);changed[key]=value
        with pytest.raises(ValueError):p.validate_settings(changed)


def test_parallel_interruption_preserves_committed_batches(tmp_path):
    base=settings(tmp_path,epochs=1)
    class Parallel(base):MAX_ACTIVE_MEMBERS=2
    runner=p.PopulationRunner(Parallel,dataset=SlowTinyDataset())
    commit=runner._commit
    def interrupt(**kwargs):
        commit(**kwargs)
        if any(m['progress'] for m in runner.state['members']):raise KeyboardInterrupt
    runner._commit=interrupt
    with pytest.raises(KeyboardInterrupt):runner.run()
    store=p.PopulationStore(Parallel.OUTPUT/'population.sqlite')
    state=store.read();assert any(m['progress'] for m in state['members'])
    assert all((Parallel.OUTPUT/m['checkpoint']).exists() for m in state['members']);store.close()
    p.PopulationRunner(Parallel,resume=Parallel.OUTPUT/'population.sqlite',dataset=SlowTinyDataset()).run()
    store=p.PopulationStore(Parallel.OUTPUT/'population.sqlite')
    assert store.read()['round']==2
    assert store.connection.execute('SELECT COUNT(*) FROM metrics').fetchone()[0]==6
    store.close()


def test_two_cuda_workers_overlap(tmp_path):
    cp=pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():pytest.skip('CUDA unavailable')
    except cp.cuda.runtime.CUDARuntimeError:pytest.skip('CUDA unavailable')
    base=settings(tmp_path,epochs=3)
    class ParallelCUDA(base):
        ENABLE_CUDA=True
        MAX_ACTIVE_MEMBERS=2
        CACHE_IMAGES=0
    runner=p.PopulationRunner(ParallelCUDA,dataset=SlowTinyDataset());runner.run()
    events=[json.loads(line) for line in (ParallelCUDA.OUTPUT/'population_workers.jsonl').read_text().splitlines()]
    assert next(e for e in events if e['kind']=='finished')['maximum_overlapping_jobs']==2
    store=p.PopulationStore(ParallelCUDA.OUTPUT/'population.sqlite')
    assert store.read()['round']==4
    assert store.connection.execute('SELECT COUNT(*) FROM metrics').fetchone()[0]==18
    store.close()


def test_shared_decoded_cache_concurrent_writers(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from PIL import Image
    import vocDataset
    root=tmp_path/'VOC'
    for name in ['ImageSets/Main','JPEGImages','Annotations']:(root/name).mkdir(parents=True)
    (root/'ImageSets/Main/trainval.txt').write_text('one\n')
    Image.fromarray(np.zeros((8,8,3),np.uint8)).save(root/'JPEGImages/one.jpg')
    (root/'Annotations/one.xml').write_text('<annotation><object><name>cat</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>6</xmax><ymax>6</ymax></bndbox></object></annotation>')
    dataset=vocDataset.VOCDataset(root,split='trainval',cache_dir=tmp_path/'cache')
    save=vocDataset.np.savez;barrier=threading.Barrier(8)
    def simultaneous(*args,**kwargs):barrier.wait(timeout=10);return save(*args,**kwargs)
    monkeypatch.setattr(vocDataset.np,'savez',simultaneous)
    with ThreadPoolExecutor(max_workers=8) as executor:
        results=list(executor.map(lambda _:dataset[0],range(8)))
    for result in results:np.testing.assert_array_equal(result['boxes'],results[0]['boxes'])
    np.testing.assert_array_equal(dataset[0]['image'],results[0]['image'])
    assert not list((tmp_path/'cache').rglob('*.tmp'))


def test_temperature_guard_pauses_and_resumes_after_minimum_break(tmp_path,monkeypatch):
    import population_parallel as parallel
    options=p.settings_snapshot(PopulationConfig)
    class Runner:
        output=tmp_path
    runner=Runner();runner.options=options
    readings=iter([dict(temperature=74,used=100,total=8192,utilization=80),
                   dict(temperature=65,used=100,total=8192,utilization=0)])
    class Resources:
        def sample(self):return next(readings)
    now=[100.]
    monkeypatch.setattr(parallel.time,'monotonic',lambda:now[0])
    manager=parallel.ParallelPopulation(runner,resources=Resources())
    signals=[];monkeypatch.setattr(manager,'_pause',signals.append)
    manager._monitor()
    assert manager.cool_until==100.+options['GPU_COOL_SECONDS'] and signals==[True]
    now[0]=101.+options['GPU_COOL_SECONDS'];manager._monitor()
    assert manager.cool_until is None and signals==[True,False]
    manager.trace.close();manager.resource_file.close()
