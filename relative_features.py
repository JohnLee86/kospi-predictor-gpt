def relative(frame,features):
    # Only same-day inputs. Center within the frozen eligible pool.
    values=frame[features]
    return values-values.groupby(frame.date).transform('mean')

def centered_target(train):
    y=train.y.clip(-.3,.3)
    return y-y.groupby(train.date).transform('mean')
