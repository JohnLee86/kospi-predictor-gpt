def cashdom(train, wins):
    # A peer win counts only when the position also beats cash after costs.
    return wins.where(train.y>0,0.).where(train.y.notna() & wins.notna())
