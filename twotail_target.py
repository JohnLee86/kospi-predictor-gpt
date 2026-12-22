from shortfall_target import shortfall

def signed_tail(net):
    return shortfall(net)-shortfall(-net)
