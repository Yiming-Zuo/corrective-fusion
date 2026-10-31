from __future__ import annotations

import json
import os
from pathlib import Path
import time
import numpy as np

TEST_SEED = 269515903594579420014367678006218222418
TEST_CRITICAL_UPPER = 4.542692798967


def coordinate_moments(m, k, dimension=512, directions=1):
    if m<2 or dimension<2 or directions not in (1,2):
        raise ValueError("枢轴维度无效")
    a, d = .04, dimension
    beta4 = (1+a*a/3)*d/(d+2)
    names, mean, variance = [], [], []
    for group in ('P','S','T'):
        for i in range(k):
            for j in range(i,k):
                diagonal = i==j
                if group=='P':
                    mu=1/m if diagonal else 0
                    var=a*a/(3*m**3)+2*(m-1)/(m**3*d) if diagonal else 1/(m*m*d)
                elif group=='S':
                    mu=1 if diagonal else 0
                    var=a*a/(3*m)+2/(m*(m-1)*d) if diagonal else 1/((m-1)*d)
                else:
                    mu=1/d if diagonal else 0
                    var=(3*beta4-1+2/(m-1))/(m*d*d) if diagonal else 1/((m-1)*d*d)
                names.append(f'{group}_{i}_{j}');mean.append(mu);variance.append(var)
    for direction in range(directions):
        for i in range(k):
            names.append(f'q{direction+1}_{i}');mean.append(0);variance.append(1/(m*d))
    return names,np.asarray(mean),np.sqrt(variance)


def innovation_statistics(eta, directions=1):

    x=np.asarray(eta,dtype=np.float64)
    if x.ndim!=4 or not np.isfinite(x).all():
        raise ValueError("创新数组无效")
    _,m,k,_=x.shape
    avg=x.mean(axis=1)
    P=np.einsum('bkd,bld->bkl',avg,avg,optimize=True)
    S=(np.einsum('brkd,brld->bkl',x,x,optimize=True)-m*P)/(m-1)
    first=x[:,:,:,0]
    T=(np.einsum('brk,brl->bkl',first,first,optimize=True)-m*np.einsum('bk,bl->bkl',avg[:,:,0],avg[:,:,0]))/(m-1)
    tri=np.triu_indices(k)
    return np.concatenate([P[:,tri[0],tri[1]],S[:,tri[0],tri[1]],T[:,tri[0],tri[1]],
                           *[avg[:,:,direction] for direction in range(directions)]],axis=1)


def roundoff_bound(m, k, dimension=512, directions=1):

    u=2.**-53
    def gamma(n):
        return n*u/(1-n*u)
    d=dimension;a=np.sqrt(1.04)
    eeta=4*a*gamma(2*d+16)
    emu=eeta+(a+eeta)*gamma(2*m+4)
    ep=2*a*emu+emu*emu+gamma(2*d)*(a+emu)**2
    raw=m*(2*a*eeta+eeta**2)+gamma(2*m*d)*m*(a+eeta)**2
    raw_t=m*(2*a*eeta+eeta**2)+gamma(2*m)*m*(a+eeta)**2
    eq=2*a*emu+emu*emu+u*(a+emu)**2
    es=(raw+m*ep+gamma(8)*(2*m*a*a+raw+m*ep))/(m-1)
    et=(raw_t+m*eq+gamma(8)*(2*m*a*a+raw_t+m*eq))/(m-1)
    _,_,sd=coordinate_moments(m,k,d,directions)
    absolute=max(ep,es,et,emu)
    limit=2*m*1.04/(m-1)
    return float(np.nextafter((absolute+1e-14*limit+1e-295)/sd.min()*1.001,np.inf))


def registered_test_pivot():
    return {'status':'complete','kind':'test','m':32,'innovations':[4,5],'dimension':512,
            'directions':2,'replicates':19999,'order':19945,'seed':str(TEST_SEED),
            'critical_upper':float(np.nextafter(TEST_CRITICAL_UPPER,np.inf)),
            'critical_fp64':4.5426927789661935,'roundoff_bound':2e-8,
            'rank_tail':55/20000,'source':'radial-spherical test pivot calibration',
            'calibration_rng':'NumPy 1.26.4 / PCG64DXSM','reused_existing_validation':True}


def calibrate_pivot(seed, *, kind='fit', count=19999, order=19945,
                    dimension=512, batch_size=32, checkpoint=None, max_seconds=None):


    if kind not in ('fit','test') or not 1<=order<=count:
        raise ValueError("枢轴配置无效")
    m,ks,directions=(12,[6,6],1) if kind=='fit' else (32,[4,5],2)
    specification={'seed':str(seed),'kind':kind,'count':count,'order':order,'dimension':dimension,'batch_size':batch_size}
    rng=np.random.Generator(np.random.PCG64DXSM(int(seed)))
    values=[];elapsed_before=0.;audit={'min_norm2':float('inf'),'max_norm2':0.}
    path=Path(checkpoint) if checkpoint else None
    if path and path.exists():
        saved=json.loads(path.read_text())
        if saved['specification']!=specification:
            raise ValueError("枢轴恢复配置不一致，禁止重抽随机流")
        values=saved['values'];rng.bit_generator.state=saved['rng_state']
        elapsed_before=saved['elapsed_seconds'];audit=saved['audit']
    start=time.perf_counter()
    def save():
        if path:
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix(path.suffix+'.tmp')
            temp.write_text(json.dumps({'specification':specification,'values':values,'rng_state':rng.bit_generator.state,
                                       'elapsed_seconds':elapsed_before+time.perf_counter()-start,'audit':audit}),encoding='utf-8')
            os.replace(temp,path)
    while len(values)<count:
        if max_seconds is not None and time.perf_counter()-start>=max_seconds:
            save()
            return {'status':'resource_limit','completed':len(values),'requested':count,'checkpoint':str(path) if path else None}
        b=min(batch_size,count-len(values));maximum=np.zeros(b)
        for k in ks:
            x=rng.standard_normal((b,m,k,dimension))
            norm2=np.sum(x*x,axis=-1)
            radii=rng.uniform(.96,1.04,(b,m,k))
            if not np.isfinite(norm2).all() or np.min(norm2)<np.finfo(float).tiny*dimension:
                save();raise FloatingPointError('枢轴正规化超出算术证书范围；不得重抽')
            audit['min_norm2']=min(audit['min_norm2'],float(norm2.min()))
            audit['max_norm2']=max(audit['max_norm2'],float(norm2.max()))
            eta=x*np.sqrt(radii/norm2)[...,None]
            z=innovation_statistics(eta,directions)
            _,mean,sd=coordinate_moments(m,k,dimension,directions)
            maximum=np.maximum(maximum,np.max(np.abs((z-mean)/sd),axis=1))
        values.extend(maximum.tolist());save()
    critical=float(np.partition(np.asarray(values),order-1)[order-1])
    bound=max(roundoff_bound(m,k,dimension,directions) for k in ks)
    return {**specification,'status':'complete','m':m,'innovations':ks,'directions':directions,
            'critical_fp64':critical,'roundoff_bound':bound,'critical_upper':float(np.nextafter(critical+bound,np.inf)),
            'rank_tail':(count+1-order)/(count+1),'calibration_rng':f'NumPy {np.__version__} / PCG64DXSM',
            'elapsed_seconds':elapsed_before+time.perf_counter()-start,'audit':audit,
            'demonstration':count!=19999 or order!=19945 or dimension!=512}
