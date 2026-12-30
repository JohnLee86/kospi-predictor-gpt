import numpy as np
from margin_target import margin
def scaled(train):
    return np.tanh(margin(train)/train.vol.clip(lower=.005))
