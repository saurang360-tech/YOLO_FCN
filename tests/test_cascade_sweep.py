import numpy as np
from experiments.cascade_sweep import learning_rate, rollback_choice, Cascade


def test_decay_preserves_early_learning_then_reaches_floor():
    rates=[learning_rate(i,150,True) for i in range(151)]
    assert rates[:76] == [Cascade.LR]*76
    assert all(a>=b for a,b in zip(rates,rates[1:]))
    assert np.isclose(rates[-1],Cascade.LR*.25)
    assert learning_rate(149,150,False)==Cascade.LR


def test_rollback_uses_map_and_favors_earlier_tie():
    window=[dict(map50=m,loss=l,epoch=i) for i,(m,l) in enumerate([(0.1,1),(0.3,9),(0.2,.1),(0.3,2),(0.1,0)])]
    assert rollback_choice(window)['epoch']==1
