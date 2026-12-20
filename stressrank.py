from volscale import scale

def rank_score(alpha,volatility,breadth):
    return alpha.where(breadth>=.35,scale(alpha,volatility))
