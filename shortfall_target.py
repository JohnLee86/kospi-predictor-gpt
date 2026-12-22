def shortfall(net):
    return (net+.03).clip(lower=-.27,upper=0)
