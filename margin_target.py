import numpy as np
def margin(train):
    close_return=(1+train.gap)*(1+train.y+.003)-1
    return np.minimum(close_return,train.y).clip(-.03,.03)
