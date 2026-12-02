from collections import Counter
import numpy as np
from .common import tokens,normalize

def retrieval_metrics(ranked,gold,ks=(1,3,5,10)):
    gold=set(gold)
    if not gold: return {} # Undefined for unanswerable; report separately.
    rank=list(dict.fromkeys(ranked)); out={'MRR':next((1/(i+1) for i,x in enumerate(rank) if x in gold),0.)}
    for k in ks:
        h=len(gold.intersection(rank[:k])); out.update({f'Recall@{k}':h/len(gold),f'Precision@{k}':h/k,f'Hit@{k}':float(h>0)})
    return out

def qa_metrics(pred,ref):
    p,r=tokens(pred),tokens(ref); common=sum((Counter(p)&Counter(r)).values()); f1=2*common/(len(p)+len(r)) if p or r else 1.
    return {'EM':float(p==r),'Token_F1':f1}

def grouped_ci(rows,value,group='group_id',n=1000,seed=42):
    rng=np.random.default_rng(seed); groups={}
    for r in rows:
        if r.get(value) is not None: groups.setdefault(r[group],[]).append(float(r[value]))
    if not groups: return (float('nan'),float('nan'))
    vals=list(groups.values()); estimates=[]
    for _ in range(n):
        sample=rng.integers(0,len(vals),len(vals)); estimates.append(np.mean([v for i in sample for v in vals[i]]))
    return tuple(np.quantile(estimates,[.025,.975]))
