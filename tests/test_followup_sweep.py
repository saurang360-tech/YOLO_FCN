import numpy as np
import pytest
from experiments.followup_sweep import transformed,parameters


def test_no_rotation_mode_overrides_rotation_probability(monkeypatch):
    import experiments.followup_sweep as f
    seen=[]
    def augment(sample,config,rng):seen.append(config.copy());return sample
    monkeypatch.setattr(f,'augment_sample',augment)
    sample=dict(image=np.zeros((3,4,4),np.uint8),boxes=np.array([[0,0,2,2]],np.float32))
    transformed([sample],'flip_color',np.random.default_rng(1))
    transformed([sample],'full',np.random.default_rng(1))
    assert seen[0]['rotation_prob']==0
    assert seen[1]['rotation_prob']==.5
    assert seen[0]['horizontal_flip_prob']==seen[1]['horizontal_flip_prob']==.5


def test_mixed_capture_preserves_initial_weights_and_dynamic_lr_matches_eager():
    cp=pytest.importorskip('cupy')
    from layerStack import LayerStack
    from experiments.followup_sweep import make_graph,save_state
    from experiments.cuda_sweep import GraphTrainer,encode
    arch=[dict(filter_groups=[dict(count=3,kernel=2),dict(count=4,kernel=3)],padding='same',activation='linear')]
    models=[LayerStack((3,8,8),arch,grid_size=8,rng_seed=2,device='cuda') for _ in range(2)]
    sample=dict(image=np.zeros((3,8,8),np.uint8),boxes=np.array([[0,0,4,4]],np.float32),labels=np.array([0]),difficult=np.array([False]))
    targets,counts=encode([sample],8);images=np.random.default_rng(3).integers(0,256,(1,3,8,8),dtype=np.uint8)
    before=save_state(models[0]);graph,rate=make_graph(models[0],images,targets,counts,1,1,0)
    for (w,b),(original_w,original_b) in zip(save_state(models[0]),before):
        np.testing.assert_array_equal(w,original_w);np.testing.assert_array_equal(b,original_b)
    eager=GraphTrainer(models[1],images,targets,counts,1,mode=1,alpha=.5,gamma=0,learning_rate=.001)
    for value in [.001,.0007,.00025]:
        rate.set(np.array([value],np.float32));cp.cuda.get_current_stream().synchronize()
        eager.learning_rate=value
        graph.epoch([0]);graph.synchronize();eager.epoch([0],captured=False);eager.synchronize()
    for (w,b),(expected_w,expected_b) in zip(save_state(models[0]),save_state(models[1])):
        np.testing.assert_allclose(w,expected_w,atol=1e-6);np.testing.assert_allclose(b,expected_b,atol=1e-6)
