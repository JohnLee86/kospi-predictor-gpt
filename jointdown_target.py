def joint(train):
    return train.up*(train.y>0).astype(float).where(train.y.notna())
