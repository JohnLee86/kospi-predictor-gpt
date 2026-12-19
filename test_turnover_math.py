import pytest
from turnover_math import choose,step
def test_buffer_capacity_and_exit():
    assert choose(list('ABCDE'),{'C','D'},1,2)==['C','A']
    assert choose(list('ABCDE'),{'C','D'},0,2)==['A','B']
def test_two_sides_and_drift():
    h,g,f=step({},['A','B'],dict(A=.1,B=-.1))
    assert g==0 and f==pytest.approx(.0015)
    _,_,f=step(h,['A','B'],dict(A=0,B=0),True)
    assert f==pytest.approx(.00165)
    _,_,f=step(h,['C'],dict(C=0))
    assert f==pytest.approx(.003)
