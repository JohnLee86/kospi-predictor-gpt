import numpy as np
def softcash(train, wins):
    return wins/(1+np.exp(-(train.y/.003).clip(-30,30)))
