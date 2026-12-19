def choose(order,held,buffer=20,size=100):
    keep=[s for s in order[:size+buffer] if s in held][:size]
    locked=set(keep)
    return keep+[s for s in order if s not in locked][:size-len(keep)]

def step(previous,selected,returns,last=False):
    target={s:1/len(selected) for s in selected}
    traded=sum(abs(previous.get(s,0)-target.get(s,0)) for s in previous.keys()|target.keys())
    post={s:w*(1+returns[s]) for s,w in target.items()}
    total=sum(post.values())
    fee=.0015*(traded+(total if last else 0))
    return {s:v/total for s,v in post.items()},total-1,fee
