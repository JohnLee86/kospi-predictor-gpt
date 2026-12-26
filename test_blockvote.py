from blockvote import blocks
import numpy as np

def test_circular_runs():
    a=np.array(list(blocks(713)))
    assert a.shape==(100,713)
    assert np.all(np.diff(a[:,:700].reshape(-1,20),axis=1)%713==1)
    assert np.array_equal(a,np.array(list(blocks(713))))
