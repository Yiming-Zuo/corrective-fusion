from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
import math
import os
from pathlib import Path
import time
import resource
import sys
import numpy as np
from mpmath import iv

iv.dps=50

def down(x):
    return float(np.nextafter(float(x),-np.inf)) if np.isfinite(x) else float(x)

def up(x):
    return float(np.nextafter(float(x),np.inf)) if np.isfinite(x) else float(x)


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __post_init__(self):
        if math.isnan(self.lo) or math.isnan(self.hi) or self.lo>self.hi:
            raise ValueError(f'无效区间 [{self.lo}, {self.hi}]')

    @property
    def width(self): return self.hi-self.lo
    @property
    def mid(self): return self.lo+(self.hi-self.lo)/2
    def contains(self,value): return self.lo<=value<=self.hi
    def subset(self,other):
        other=as_interval(other);return self.lo>=other.lo and self.hi<=other.hi
    def intersect(self,other):
        other=as_interval(other);lo,hi=max(self.lo,other.lo),min(self.hi,other.hi)
        return Interval(lo,hi) if lo<=hi else None
    def __add__(self,other):
        if isinstance(other,np.ndarray):return np.vectorize(lambda x:self+x,otypes=[object])(other)
        other=as_interval(other)
        return Interval(down(self.lo+other.lo),up(self.hi+other.hi))
    __radd__=__add__
    def __neg__(self): return Interval(-self.hi,-self.lo)
    def __sub__(self,other):
        if isinstance(other,np.ndarray):return np.vectorize(lambda x:self-x,otypes=[object])(other)
        return self+-as_interval(other)
    def __rsub__(self,other): return as_interval(other)+-self
    def __mul__(self,other):
        if isinstance(other,np.ndarray):return np.vectorize(lambda x:self*x,otypes=[object])(other)
        other=as_interval(other)
        if self.lo==self.hi==0 or other.lo==other.hi==0:return Interval(0.,0.)
        values=[self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi]
        if any(math.isnan(x) for x in values):return Interval(-np.inf,np.inf)
        return Interval(down(min(values)),up(max(values)))
    __rmul__=__mul__
    def __truediv__(self,other):
        if isinstance(other,np.ndarray):return np.vectorize(lambda x:self/x,otypes=[object])(other)
        other=as_interval(other)
        if other.contains(0):return Interval(-np.inf,np.inf)
        return self*Interval(down(1/other.hi),up(1/other.lo))
    def __rtruediv__(self,other):return as_interval(other)/self
    def square(self):
        lower=0. if self.contains(0) else down(min(self.lo*self.lo,self.hi*self.hi))
        return Interval(max(0.,lower),up(max(self.lo*self.lo,self.hi*self.hi)))
    def sqrt(self):
        if self.hi<0:raise ValueError('负区间无实平方根')
        return from_iv(iv.sqrt(iv.mpf([max(0.,self.lo),max(0.,self.hi)])))
    def exp(self):return from_iv(iv.exp(to_iv(self)))
    def log(self):
        if self.lo<=0:raise ValueError('log 的区间须严格为正')
        return from_iv(iv.ln(to_iv(self)))
    def pow(self,p):
        p=as_interval(p)
        if self.lo<=0:raise ValueError('实区间幂底数须正')
        return (self.log()*p).exp()
    def to_list(self):return [self.lo,self.hi]


def as_interval(x):return x if isinstance(x,Interval) else Interval(float(x),float(x))
def to_iv(x):return iv.mpf([x.lo,x.hi])
def from_iv(x):return Interval(down(float(x.a)),up(float(x.b)))
def hull(items):
    items=list(items)
    return Interval(min(v.lo for v in items),max(v.hi for v in items))
def isum(items):
    result=Interval(0.,0.)
    for item in items:result=result+item
    return result

def dot(a,b):return isum(x*y for x,y in zip(a,b))
def matmul(a,b):
    a,b=np.asarray(a,dtype=object),np.asarray(b,dtype=object)
    return np.array([[dot(a[i],b[:,j]) for j in range(b.shape[1])] for i in range(a.shape[0])],dtype=object)
def outer(a,b):return np.array([[x*y for y in b] for x in a],dtype=object)
def matrix_add(a,b):return np.array([[a[i,j]+b[i,j] for j in range(a.shape[1])] for i in range(a.shape[0])],dtype=object)

def exprel_interval(x):

    def endpoint(t):
        if t==0:return Interval(1.,1.)
        v=iv.mpf(t)
        return from_iv(iv.expm1(v)/v)
    a,b=endpoint(x.lo),endpoint(x.hi)
    return Interval(a.lo,b.hi)

def sinc_interval(x):

    if x.lo<=-1 or x.hi>=1:raise ValueError('谱 sinc 区间超出正式参数域')
    a=0. if x.contains(0) else min(abs(x.lo),abs(x.hi))
    b=max(abs(x.lo),abs(x.hi))
    def endpoint(t):
        if t==0:return Interval(1.,1.)
        z=iv.pi*iv.mpf(t);return from_iv(iv.sin(z)/z)
    return Interval(endpoint(b).lo,endpoint(a).hi)


def psd_possible(matrix):

    a=np.asarray(matrix,dtype=object);n=len(a)
    if any(a[i,i].hi<0 for i in range(n)):return False
    for i in range(n):
        for j in range(i):
            if (a[i,i]*a[j,j]-a[i,j].square()).hi<0:return False
    mid=np.array([[v.mid for v in row] for row in a],dtype=float)
    if np.isfinite(mid).all():
        _,vectors=np.linalg.eigh((mid+mid.T)/2)
        for vector in vectors.T:
            if dot(vector,matmul(a,np.asarray(vector,dtype=object)[:,None])[:,0]).hi<0:return False
    return True


def psd_proven(matrix):

    a=np.asarray(matrix,dtype=object).copy();n=len(a)
    for i in range(n):
        pivot=a[i,i]
        if pivot.lo<=0:
            if pivot.lo==pivot.hi==0 and all(a[i,j].lo==a[i,j].hi==0 for j in range(i+1,n)):continue
            return False
        for j in range(i+1,n):
            for k in range(j,n):
                value=a[j,k]-a[j,i]*a[k,i]/pivot
                a[j,k]=value;a[k,j]=value
    return True


@dataclass
class Evaluation:
    possible: bool
    outputs: dict
    feasible: bool=False
    reason: str=''


@dataclass(frozen=True)
class SearchBudget:
    max_boxes: int=2**20
    max_seconds: float=48*3600
    max_memory_bytes: int=8*1024**3
    inflation: float=.002


def branch_and_bound(domain, evaluate, tolerances, budget=None, checkpoint=None, witnesses=(), identity=None, contract=None):


    budget=budget or SearchBudget();names=sorted(domain)
    original={n:as_interval(domain[n]) for n in names}
    started=time.process_time()
    queue=[];finished=[];counter=0;processed=0;inner={};spent=0.
    path=Path(checkpoint) if checkpoint else None
    signature=json.loads(json.dumps({'identity':identity,'domain':{n:original[n].to_list() for n in names},'tolerances':tolerances}))
    def encode_box(box):return {n:v.to_list() for n,v in box.items()}
    def decode_box(box):return {n:Interval(*v) for n,v in box.items()}
    def priority(outputs):
        return max((outputs[n].width/t for n,t in tolerances.items() if n in outputs),default=np.inf)
    def add(box):
        nonlocal counter
        if contract is not None:
            box=contract(box)
            if box is None:return
        evaluation=evaluate(box)
        if not evaluation.possible:return
        heapq.heappush(queue,(-priority(evaluation.outputs),counter,box,evaluation.outputs));counter+=1
    if path and path.exists():
        saved=json.loads(path.read_text())
        if saved['signature']!=signature:raise ValueError('分支定界恢复输入或算法身份不符')
        for row in saved['queue']:
            heapq.heappush(queue,(row[0],row[1],decode_box(row[2]),{k:Interval(*v) for k,v in row[3].items()}))
        finished=[(decode_box(b),{k:Interval(*v) for k,v in o.items()}) for b,o in saved['finished']]
        counter=saved['counter'];processed=saved['processed'];spent=saved['cpu_seconds']
        inner={k:list(v) for k,v in saved['inner'].items()}
    else:
        add(original)
        for witness in witnesses:
            candidate={k:as_interval(witness[k]) for k in names}
            if any(not candidate[n].subset(original[n]) for n in names):continue
            result=evaluate(candidate)
            if result.feasible:
                for name,value in result.outputs.items():
                    if name in inner:inner[name]=[min(inner[name][0],value.hi),max(inner[name][1],value.lo)]
                    else:inner[name]=[value.hi,value.lo]
    reason='exhausted'
    def bounds():
        collections=[o for _,_,_,o in queue]+[o for _,o in finished]
        keys=set().union(*(x.keys() for x in collections)) if collections else set()
        return {k:hull(x[k] for x in collections if k in x) for k in keys}
    def save():
        if not path:return
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
        value={'signature':signature,'queue':[[p,c,encode_box(b),{k:v.to_list() for k,v in o.items()}] for p,c,b,o in queue],
               'finished':[[encode_box(b),{k:v.to_list() for k,v in o.items()}] for b,o in finished],
               'counter':counter,'processed':processed,'cpu_seconds':spent+time.process_time()-started,
               'inner':inner}
        tmp.write_text(json.dumps(value,allow_nan=True),encoding='utf-8');os.replace(tmp,path)
    def peak_bytes():
        usage=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage if sys.platform=='darwin' else usage*1024)
    while queue:
        if processed>=budget.max_boxes:reason='box_limit';break
        if spent+time.process_time()-started>=budget.max_seconds:reason='cpu_limit';break
        if peak_bytes()>=budget.max_memory_bytes or (len(queue)+len(finished))*max(1,len(names))*256>=budget.max_memory_bytes:reason='memory_limit';break
        _,_,box,outputs=heapq.heappop(queue);processed+=1
        candidates=[n for n in names if box[n].width>0 and original[n].width>0 and box[n].lo<box[n].mid<box[n].hi]
        if not candidates:
            finished.append((box,outputs));continue
        split=max(candidates,key=lambda n:(box[n].width/original[n].width,-names.index(n)))
        middle=box[split].mid
        for replacement in (Interval(box[split].lo,middle),Interval(middle,box[split].hi)):
            child=box.copy();child[split]=replacement;add(child)
        if processed%128==0:
            outer_bounds=bounds()
            if inner and all(k in inner and k in outer_bounds and
                max(inner[k][0]-outer_bounds[k].lo,outer_bounds[k].hi-inner[k][1])<=t for k,t in tolerances.items()):
                reason='certified_gap';break
            save()
    outer_bounds=bounds();save()
    if not outer_bounds:
        status='model_incompatible'
    elif reason=='certified_gap':status='complete'
    elif not queue and inner and all(k in inner and k in outer_bounds and max(inner[k][0]-outer_bounds[k].lo,outer_bounds[k].hi-inner[k][1])<=t for k,t in tolerances.items()):status='complete'
    elif reason in ('cpu_limit','box_limit','memory_limit'):status='resource_limit'
    else:status='numerically_unresolved'
    return {'status':status,'reason':reason,'processed_boxes':processed,'remaining_boxes':len(queue)+len(finished),
            'outer':{k:v.to_list() for k,v in outer_bounds.items()},'inner':inner,
            'cpu_seconds':spent+time.process_time()-started,'peak_memory_bytes':peak_bytes(),'checkpoint':str(path) if path else None,
            'coverage':'outward_union_of_all_unexcluded_boxes','inner_semantics':'upper_bound_on_infimum, lower_bound_on_supremum','certified_inner':bool(inner)}
