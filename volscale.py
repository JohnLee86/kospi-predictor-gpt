def scale(alpha,volatility):
    return alpha/volatility.clip(lower=.005)
