from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from .intervals import (Interval as I, Evaluation, SearchBudget, as_interval, down, up,
    dot, isum, matmul, outer, matrix_add, psd_possible, psd_proven,
    exprel_interval, sinc_interval, branch_and_bound)
from .moments import centered, project
from .pivot import coordinate_moments

WIDTHS=(32,48,64,96,128)
PARAMETERS={'aspirin':(93520,158448,241296,460752,751888),
            '3bpa':(102320,175488,269136,517872,848528)}
WINDOWS={
    'aspirin':np.array([[3.79e-9,2.34e-9,1.60e-9,8.77e-10,5.55e-10],
        [2.34e-9,1.48e-9,1.03e-9,5.83e-10,3.78e-10],
        [1.60e-9,1.03e-9,7.26e-10,4.26e-10,2.82e-10],
        [8.77e-10,5.83e-10,4.26e-10,2.64e-10,1.83e-10],
        [5.55e-10,3.78e-10,2.82e-10,1.83e-10,1.32e-10]]),
    '3bpa':np.array([[2.25e-8,1.33e-8,8.74e-9,4.60e-9,2.83e-9],
        [1.33e-8,7.88e-9,5.22e-9,2.78e-9,1.72e-9],
        [8.74e-9,5.22e-9,3.48e-9,1.87e-9,1.17e-9],
        [4.60e-9,2.78e-9,1.87e-9,1.03e-9,6.56e-10],
        [2.83e-9,1.72e-9,1.17e-9,6.56e-10,4.27e-10]])}


def certified_dot(a,b,ae=0.,be=0.):

    a,b=np.asarray(a,float),np.asarray(b,float)
    n=len(a);u=2.**-53
    products=[float(x)*float(y) for x,y in zip(a,b)]
    total=math.fsum(products)
    magnitude=math.fsum(abs(z) for z in products)
    arithmetic=(u/(1-u)*magnitude+u/(1-u)*abs(total))/n+u/(1-u)*abs(total/n)+1e-295
    input_error=ae*math.fsum(abs(float(x)) for x in b)/n+be*math.fsum(abs(float(x)) for x in a)/n+ae*be
    error=up(arithmetic+input_error)
    value=total/n
    return I(down(value-error),up(value+error))


def certified_observations(obs):
    m,c,n=obs.values.shape;u=2.**-53
    mean=np.array([[math.fsum(obs.values[:,j,k].tolist())/m for k in range(n)] for j in range(c)])
    mean_error=obs.input_center_error+4*u*float(np.max(np.abs(obs.values)))+1e-295
    dev=obs.values-mean
    dev_error=obs.input_center_error+mean_error+u*float(np.max(np.abs(dev)))+1e-295
    v=obs.reference;ve=obs.reference_center_error
    U=certified_dot(v,v,ve,ve)
    A=np.array([[certified_dot(mean[i],mean[j],mean_error,mean_error) for j in range(c)] for i in range(c)],dtype=object)
    ell=np.array([certified_dot(mean[i],v,mean_error,ve) for i in range(c)],dtype=object)
    S=np.array([[isum(certified_dot(dev[r,i],dev[r,j],dev_error,dev_error) for r in range(m))/(m-1) for j in range(c)] for i in range(c)],dtype=object)
    projection=np.empty_like(dev)
    projection_error=0.
    for r in range(m):
        for j in range(c):
            coefficient=certified_dot(dev[r,j],v,dev_error,ve)/U
            point=coefficient.mid
            projection[r,j]=dev[r,j]-point*v
            error=dev_error+max(point-coefficient.lo,coefficient.hi-point)*np.max(np.abs(v))+max(abs(coefficient.lo),abs(coefficient.hi))*ve
            error+=4*u*float(np.max(np.abs(projection[r,j])))+1e-295
            projection_error=max(projection_error,error)
    SQ=np.array([[isum(certified_dot(projection[r,i],projection[r,j],projection_error,projection_error) for r in range(m))/(m-1) for j in range(c)] for i in range(c)],dtype=object)
    all_values=list(A.flat)+list(S.flat)+list(SQ.flat)+list(ell)+[U]
    for value in all_values:
        if not np.isfinite([value.lo,value.hi]).all() or value.width>2e-12*max(obs.training_variance,abs(value.mid)):
            raise ArithmeticError('input_roundoff_unresolved: 矩累积误差超过 1e-12 相对尺度')
    gmax=[min(certified_dot(obs.values[r,j],obs.values[r,j],obs.input_center_error,obs.input_center_error).hi for r in range(m)) for j in range(c)]
    return {'A':A,'S':S,'SQ':SQ,'ell':ell,'U':U,'Gmax':gmax,'mean':mean,'mean_error':mean_error}


def symmetric_from_box(box,prefix,k):
    return np.array([[box[f'{prefix}_{min(i,j)}_{max(i,j)}'] for j in range(k)] for i in range(k)],dtype=object)


def pivot_domain(m,k,critical,dimension=512,directions=1):
    names,means,sd=coordinate_moments(m,k,dimension,directions)
    return {name:I(down(mu-critical*s),up(mu+critical*s)) for name,mu,s in zip(names,means,sd)}


def mixing(widths,parameters,gamma,energy):
    widths=tuple(widths);p=np.asarray(parameters,float)
    tau=[(I(float(max(p)),float(max(p)))/I(float(x),float(x))).pow(gamma) for x in p]
    rows=[]
    for i,c in enumerate(widths):
        scale=(3*energy/tau[i]).sqrt()
        row=[I(0.,0.) for _ in range(len(widths)+1)]
        row[0]=scale*(1-I(1.,1.)/c).sqrt()
        row[i+1]=scale/I(float(c),float(c)).sqrt()
        rows.append(row)
    return np.array(rows,dtype=object),tau


def error_kernel(tau,nu):
    result=np.empty((len(tau),len(tau)),dtype=object)
    sinc=sinc_interval(nu-1)
    for i in range(len(tau)):
        for j in range(i,len(tau)):
            h=(tau[j]/tau[i]).log()
            value=tau[i].pow(nu)*h.exp()*exprel_interval((nu-1)*h)/exprel_interval(h)/sinc
            result[i,j]=value;result[j,i]=value
    return result


def covariance_projection(L,tau,U,dimension=512):
    return matmul(L,L.T)*(1-tau/(dimension*U))


def endpoint_intervals(E,A,D,gamma_cov,strong,weak,replicas,weight=None,prediction=None,pair_noise=None):
    vs,vw,c=gamma_cov[strong,strong],gamma_cov[weak,weak],gamma_cov[strong,weak]
    if pair_noise is None:nb,nh=vs-c,vs+vw-2*c
    else:vs,nb,nh=pair_noise
    B=A+nb/replicas;H=D+nh/replicas;L0=E+vs/replicas
    if D.lo>=0 and E.lo>=0:
        limit=(D*E).sqrt().hi
        A=A.intersect(I(-limit,limit)) or A
    if H.lo>=0 and L0.lo>=0:
        limit=(H*L0).sqrt().hi
        B=B.intersect(I(-limit,limit)) or B
    result={'E':E,'A':A,'D':D,'B':B,'H':H,'L0':L0,'B_minus_H':B-H}
    result['fraction_mean']=A.square()/(D*E) if D.lo>0 and E.lo>0 else I(-np.inf,np.inf)
    result['fraction_train']=(B.square()/(H*L0)).intersect(I(0.,1.)) if H.lo>0 and L0.lo>0 else I(-np.inf,np.inf)
    if result['fraction_train'] is None:result['fraction_train']=I(-np.inf,np.inf)
    result['weight']=-B/H if H.lo>0 else I(-np.inf,np.inf)
    result['oracle_gain']=B.square()/H if H.lo>0 else I(-np.inf,np.inf)
    if weight is not None:
        gain=-2*B*weight-H*weight*weight
        result['gain']=gain
        result['normalized_gain']=gain/L0 if L0.lo>0 else I(-np.inf,np.inf)
        result['regret']=(H*weight+B).square()/(H*L0) if H.lo>0 and L0.lo>0 else I(-np.inf,np.inf)
        if prediction is not None:
            if prediction.get('fraction_train') is not None:
                result['fraction_error']=result['fraction_train']-prediction['fraction_train']
            delta=(prediction['gain']-gain)/L0 if L0.lo>0 and prediction.get('gain') is not None else I(-np.inf,np.inf)
            absolute=I(0. if delta.contains(0) else min(abs(delta.lo),abs(delta.hi)),max(abs(delta.lo),abs(delta.hi)))
            normalized=result['normalized_gain']
            threshold=I(max(.01,.2*normalized.lo),max(.01,.2*normalized.hi))
            result['gain_gate']=absolute-threshold
    return result


class ConstraintSet:
    def __init__(self,numeric=False,scale=1.):
        self.possible=True;self.feasible=True;self.reason='';self.numeric=numeric;self.scale=scale;self.residuals=[]
    def equal(self,value,target,label):
        if not self.possible:return
        value,target=as_interval(value),as_interval(target)
        distance=value.mid-min(max(value.mid,target.lo),target.hi)
        coordinate_scale=max(abs(target.lo),abs(target.hi),self.scale*1e-12)
        self.residuals.append(distance/coordinate_scale)
        if value.intersect(target) is None and not self.numeric:self.possible=False;self.reason=label
        if not value.subset(target):self.feasible=False
    def le(self,value,bound,label):
        if not self.possible:return
        difference=as_interval(value)-bound
        self.residuals.append(max(0.,difference.mid)/self.scale)
        if difference.lo>0 and not self.numeric:self.possible=False;self.reason=label
        if difference.hi>0:self.feasible=False
    def psd(self,matrix,label):
        if not self.possible:return
        midpoint=np.array([[x.mid for x in row] for row in matrix])
        self.residuals.extend((np.minimum(np.linalg.eigvalsh((midpoint+midpoint.T)/2),0)/self.scale).tolist())
        if not psd_possible(matrix) and not self.numeric:self.possible=False;self.reason=label
        if not psd_proven(matrix):self.feasible=False


def _matrix_constraints(check,computed,observed,label):
    for i in range(len(computed)):
        for j in range(i,len(computed)):
            check.equal(computed[i,j],observed[i,j],f'{label}_{i}_{j}')


def interval_design(obs, hf, strong, weak_indices, sample_size, certified=None):

    N,n=obs.pool_size,sample_size
    certified=certified or certified_observations(obs)
    mean=certified['mean'];me=certified['mean_error']
    e=[I(down(float(x)-me),up(float(x)+me))-h for x,h in zip(mean[strong],hf)]
    v=[I(down(float(x)-obs.reference_center_error),up(float(x)+obs.reference_center_error)) for x in obs.reference]
    U=certified['U']
    z=np.array([[I(down(float(mean[strong,i]-mean[w,i])-2*me),up(float(mean[strong,i]-mean[w,i])+2*me))-(certified['ell'][strong]-certified['ell'][w])/U*v[i] for w in weak_indices] for i in range(N)],dtype=object)
    dimension=len(weak_indices)+1;last=dimension-1

    t=[];b=[]
    for i in range(N):
        kii=1+v[i]*v[i]/U
        t.append([.5*e[i]*z[i,j] for j in range(last)]+[.5*e[i].square()*(1-kii/N)])
        b.append(e[i]*v[i])
    t=np.array(t,dtype=object);e=np.array(e,dtype=object);b=np.array(b,dtype=object)
    st=[isum(t[:,j]) for j in range(dimension)];se=isum(e);sb=isum(b);c=-(N-1)/N
    rows=[]
    for i in range(N):
        row=[(N-2)*t[i,j]+st[j] for j in range(dimension)]
        row[-1]=row[-1]+c*(e[i]*(se-e[i])+b[i]*(sb-b[i])/U)
        rows.append(row)
    rows=np.array(rows,dtype=object)
    target=np.array([isum(rows[:,j])/(N*(N-1)) for j in range(dimension)],dtype=object)
    g=np.array([[(N-1)/(N-2)*(rows[i,j]/(N-1)-target[j]) for j in range(dimension)] for i in range(N)],dtype=object)
    gg=matmul(g.T,g)
    hh=(N-2)*matmul(t.T,t)+outer(st,st)
    cross=[c*(isum(t[i,j]*e[i]*(se-e[i]) for i in range(N))+isum(t[i,j]*b[i]*(sb-b[i]) for i in range(N))/U) for j in range(dimension)]
    for j in range(dimension):
        hh[j,last]=hh[j,last]+cross[j];hh[last,j]=hh[last,j]+cross[j]
    se2=isum(x.square() for x in e);sb2=isum(x.square() for x in b);seb=dot(e,b)
    q2=c*c/2*(se2.square()-isum(x.square().square() for x in e)+2/U*(seb.square()-isum(e[i].square()*b[i].square() for i in range(N)))+(sb2.square()-isum(x.square().square() for x in b))/U.square())
    hh[last,last]=hh[last,last]+q2
    pairs=N*(N-1)/2
    residual=hh-pairs*outer(target,target)-(N-2)*gg
    covariance=4*(N-n)/(n*N*(N-1))*gg+4*(N-n)*(N-n-1)/(n*(n-1)*N*(N-1)*(N-2)*(N-3))*residual
    return target,covariance


class FitJointModel:
    def __init__(self,obs,parameters,widths,system,pivot,*,weak_widths=(96,32),weights=None,
                 calibration=None,design_dimension=None,window=None,dimension=512):
        self.obs=obs;self.p=np.asarray(parameters,float);self.widths=tuple(map(int,widths));self.system=system
        if self.widths!=WIDTHS:raise ValueError('正式 fit 联合集合须包括五档容量')
        self.s=self.widths.index(128);self.weak=[self.widths.index(w) for w in weak_widths]
        self.c=len(widths);self.k=self.c+1;self.dimension=dimension
        if pivot.get('kind')!='fit' or pivot.get('status')!='complete':raise ValueError('须提供完成的独立 fit 枢轴')
        if obs.replica_count!=pivot.get('m'):raise ValueError('fit 副本数与枢轴不符')
        if pivot.get('dimension')!=dimension:raise ValueError('fit 枢轴维度与联合模型不符')
        self.pivot=pivot;self.observed=certified_observations(obs)
        self.window=np.asarray(WINDOWS[system] if window is None else window,float)
        if not np.isfinite(self.window).all() or np.any(self.window<0) or not np.array_equal(self.window,self.window.T):raise ValueError('有限窗包围必须有限、非负且对称')
        self.window=np.nextafter(self.window,np.inf)
        self.weights=weights or {};self.calibration=calibration;self.design_dimension=design_dimension or (len(self.weak)+1)*2
        if self.window.shape!=(5,5):raise ValueError('有限窗余项矩阵维度错误')
        self.domain=self._domain()
        if calibration is not None:self.calibration_observed=calibration_intervals(obs,calibration['positions'],calibration['labels'],self.s,self.weak,self.observed)

    def _domain(self):
        obs=self.observed;s=self.s;w=0
        tmin=(I(float(self.p[s]),float(self.p[s]))/I(float(self.p[w]),float(self.p[w]))).pow(I(down(.1),up(.1)))
        kmin=(tmin-1).square()/(9*(2+tmin).square())
        epsilon=up(self.window[s,s]+self.window[w,w]+2*self.window[s,w])
        norms=[certified_dot(x[s]-x[w],x[s]-x[w],2*self.obs.input_center_error,2*self.obs.input_center_error).hi for x in self.obs.values]
        Kmax=((I(min(norms),min(norms))+epsilon)/kmin).hi
        Bmax=1/sinc_interval(I(down(.9),up(.9)))
        Emax=(I(Kmax,Kmax)*Bmax+self.window[s,s]).hi
        piv=pivot_domain(self.obs.replica_count,self.k,self.pivot['critical_upper'],self.dimension,1)
        bounds={'E':I(0.,Emax),'gamma':I(down(.1),4.)}
        bounds.update(piv)
        self.initial_contraction_certificate=[]
        contracted=noise_contract(bounds,obs,self.widths,self.p,self.dimension,proof=self.initial_contraction_certificate)
        self.initial_incompatible=contracted is None
        if contracted is not None:bounds=contracted
        Ebound=bounds['E'];Emax=Ebound.hi
        Kbound=I(0.,Kmax).intersect((Ebound+I(-self.window[s,s],self.window[s,s]))/I(1.,Bmax.hi))
        if Kbound is None:self.initial_incompatible=True;Kbound=I(0.,Kmax)
        gmax=obs['Gmax'];pmax=(I(Emax,Emax)*I(gmax[s],gmax[s])).sqrt().hi
        rfactor=reference_factor(self.dimension)
        taumax=min(obs['U'].hi,(rfactor*Ebound).hi)
        smax=(constant('.0025')*constant('.99')*Ebound*I(0.,max(0.,taumax))).sqrt().hi
        d={'nu':I(down(.1),up(1.9)),'gamma':bounds['gamma'],'K0':Kbound,'E':Ebound,
           'p':I(-pmax,pmax),'tau':I(0.,max(0.,taumax)),'s':I(-smax,smax)}
        d.update(piv)
        if self.calibration is not None:
            positions=np.asarray(self.calibration['positions'],int);labels=np.asarray(self.calibration['labels'],float)
            if len(positions)<2 or len(np.unique(positions))!=len(positions) or len(labels)!=len(positions):raise ValueError('HF 校准格式无效')
            fmax=(I(max(gmax[s],0),max(gmax[s],0)).sqrt()+I(max(Emax,0),max(Emax,0)).sqrt()).square().hi
            hnorm=(constant('1.005')*I(fmax,fmax).sqrt()+constant('.005')*I(gmax[s],gmax[s]).sqrt()+(constant('.0025')*constant('.99')*I(Emax,Emax)).sqrt()).square().hi
            radius=(I(float(self.obs.pool_size),float(self.obs.pool_size))*I(hnorm,hnorm)).sqrt().hi


            lower,upper=down(float(max(labels-radius))),up(float(min(labels+radius)))
            if lower>upper:
                self.initial_incompatible=True
                self.initial_contraction_certificate.append({'constraint':'HF anchor and shared centered norm','required_offset':[lower,upper]})
                offset=I(0.,0.)
            else:offset=I(lower,upper)
            self.h_offset_bound=offset;self.h_norm_bound=hnorm
            self.p_bound=d.pop('p')
            self.cg_bounds={}
            known=dict(zip(positions.tolist(),labels.tolist()));self.known_labels=known
            for i in range(self.obs.pool_size):
                if i not in known:d[f'h_{i}']=I(down(offset.lo-radius),up(offset.hi+radius))
            for i in range(self.k):
                pbound=max(abs(d[f'P_{i}_{i}'].lo),abs(d[f'P_{i}_{i}'].hi))
                cgmax=(constant('.0025')*constant('.99')*I(Emax,Emax)*I(pbound,pbound)).sqrt().hi
                self.cg_bounds[i]=I(-cgmax,cgmax)
                if i not in {j+1 for j in [s,*self.weak]}:d[f'cg_{i}']=self.cg_bounds[i]
        return d

    def evaluate(self,box,numeric=False):
        if self.initial_incompatible:return Evaluation(False,{},reason='noise_scale_contract_incompatible')
        check=ConstraintSet(numeric,self.obs.training_variance);obs=self.observed;c,k,s=self.c,self.k,self.s;U=obs['U']
        E,tau,residual=box['E'],box['tau'],box['s']
        p=box.get('p')
        if E.hi<0 or tau.hi<0 or box['K0'].hi<=0:return Evaluation(False,{},reason='negative_energy_or_scale')
        L,kappa=mixing(self.widths,self.p,box['gamma'],E)
        P=symmetric_from_box(box,'P',k);S=symmetric_from_box(box,'S',k);T=symmetric_from_box(box,'T',k)
        q=np.array([box[f'q1_{i}'] for i in range(k)],dtype=object)
        LP=matmul(L,P);noise=matmul(LP,L.T)
        G=obs['A']-noise
        hf=None
        if self.calibration is not None:
            hf=[I(self.known_labels[i],self.known_labels[i]) if i in self.known_labels else box[f'h_{i}'] for i in range(self.obs.pool_size)]
            offset=isum(hf)/self.obs.pool_size

            hnorm=isum((value-offset).square() for value in hf)/self.obs.pool_size
            p=(G[s,s]+constant('1.0125')*E-hnorm)/constant('2.01')
            check.equal(offset,self.h_offset_bound,'hf_offset_domain')
            check.equal(p,self.p_bound,'derived_p_domain')
            narrowed=p.intersect(self.p_bound)
            if not numeric:
                if narrowed is None:return Evaluation(False,{},reason='derived_p_outside_domain')
                p=narrowed
        raw=matmul(matmul(L,S),L.T)
        rawt=matmul(matmul(L,T),L.T)
        Lq=matmul(L,q[:,None])[:,0]
        _matrix_constraints(check,raw,obs['S'],'sample_covariance')
        _matrix_constraints(check,raw-tau/U*rawt,obs['SQ'],'projected_covariance')
        for j in range(c):check.equal(G[s,j]+tau.sqrt()*Lq[j],obs['ell'][j],f'reference_mean_{j}')
        check.equal(G[s,s]+tau,U,'reference_norm')
        if not check.possible:return Evaluation(False,{},reason=check.reason)

        H=np.empty((c+1,c+1),dtype=object);H[1:,1:]=G
        H[0,0]=E+G[s,s]-2*p;H[0,s+1]=H[s+1,0]=G[s,s]-p
        alignments={};directions=[L[s]-L[j] for j in range(c)];moments={}
        for j in range(c):
            t=kappa[j]/kappa[s]
            M=obs['A'][s,s]-obs['A'][s,j]-dot(L[s],matmul(P,directions[j][:,None])[:,0])
            moments[j]=M
            A=((t-1)*p+M)/t
            alignments[j]=A
            H[0,j+1]=H[j+1,0]=A-M+G[s,s]-p
        kernel=error_kernel(kappa,box['nu'])*box['K0']
        for i in range(c):
            check.le(G[i,i],obs['Gmax'][i],f'signal_norm_{i}')
            for j in range(i,c):
                direction_gram=obs['A'][s,s]-obs['A'][s,i]-obs['A'][s,j]+obs['A'][i,j]-dot(directions[i],matmul(P,directions[j][:,None])[:,0])
                error=E-alignments[i]-alignments[j]+direction_gram
                check.equal(error-kernel[i,j],I(-self.window[i,j],self.window[i,j]),f'finite_window_{i}_{j}')
        factor=reference_factor(self.dimension)
        Gperp=constant('.0025')*constant('.99')*E
        check.le(tau,factor*E,'reference_ball');check.le(residual.square(),Gperp*tau,'common_residual')
        check.psd(P-outer(q,q),'innovation_mean_psd');check.psd(S-T,'innovation_sample_psd');check.psd(T,'coordinate_sample_psd');check.psd(H,'signal_psd')
        if not check.possible:return Evaluation(False,{},reason=check.reason)
        gamma=matmul(L,L.T)*(1-tau/(self.dimension*U))
        mult=constant('1.005')
        EH=mult.square()*(E-p.square()/U)+Gperp-residual.square()/U-2*mult*p*residual/U
        outputs={};pair_data={}
        for w in self.weak:
            M=moments[w];A=alignments[w]
            AH=mult*(A-p*M/U)-residual*M/U
            ld=directions[w]
            D=obs['A'][s,s]+obs['A'][w,w]-2*obs['A'][s,w]-dot(ld,matmul(P,ld[:,None])[:,0])-M.square()/U
            check.le(0,D,'direction_nonnegative');check.le(0,EH,'target_error_nonnegative')
            if D.hi<0 or EH.hi<0:
                if not numeric:return Evaluation(False,{},reason='negative_population_risk')
                pair_data[w]=(AH,D,M)
                continue
            D=I(max(0.,D.lo),D.hi);EH=I(max(0.,EH.lo),EH.hi)
            noise_factor=1-tau/(self.dimension*U)
            pair_noise=(isum(x.square() for x in L[s])*noise_factor,dot(L[s],ld)*noise_factor,isum(x.square() for x in ld)*noise_factor)
            pair_data[w]=(AH,D,M)
            for r in (1,4):
                key=f'{self.widths[w]}_r{r}'
                row=endpoint_intervals(EH,AH,D,gamma,s,w,r,self.weights.get(key),pair_noise=pair_noise)
                outputs.update({f'{key}.{name}':value for name,value in row.items()})
        if self.calibration is not None and check.possible:
            self._hf_constraints(box,check,H,G,L,P,q,Lq,tau,residual,Gperp,p,EH,pair_data,hf)
        self.last_residuals=check.residuals
        return Evaluation(check.possible,outputs,check.feasible,check.reason)

    def _hf_constraints(self,box,check,H,G,L,P,q,Lq,tau,residual,Gperp,p,EH,pair_data,hf):
        U=self.observed['U'];s=self.s;k=self.k
        target,covariance=interval_design(self.obs,hf,s,self.weak,len(self.known_labels),self.observed)
        delta=np.array([value-t for value,t in zip(self.calibration_observed,target)],dtype=object)
        ellipsoid=np.empty((len(delta)+1,len(delta)+1),dtype=object)
        ellipsoid[0,0]=I(float(36000*self.design_dimension),float(36000*self.design_dimension));ellipsoid[1:,1:]=covariance
        ellipsoid[0,1:]=delta;ellipsoid[1:,0]=delta
        self.last_design=(delta,covariance)
        check.psd(ellipsoid,'design_covariance_set')
        if not check.possible:return


        if any(L[j,j+1].lo<=0 for j in [s,*self.weak]):
            check.feasible=False;check.reason='hf_bridge_noise_scale_unidentified';return
        kappaH=constant('1.005')*p+residual
        Nss=dot(L[s],matmul(P,L[s][:,None])[:,0])-tau*Lq[s].square()/U
        ys=(target[-1]-EH-Nss)/2+kappaH*tau.sqrt()*Lq[s]/U
        cg=np.array([box.get(f'cg_{i}',I(0.,0.)) for i in range(k)],dtype=object)
        cg[s+1]=(ys-L[s,0]*cg[0])/L[s,s+1]
        check.equal(cg[s+1],self.cg_bounds[s+1],'derived_strong_cg_domain')
        for index,w in enumerate(self.weak):
            AH,D,M=pair_data[w];ld=L[s]-L[w];qd=Lq[s]-Lq[w]
            Nsd=dot(L[s],matmul(P,ld[:,None])[:,0])-tau*Lq[s]*qd/U
            ydelta=target[index]-AH+tau.sqrt()*Lq[s]*M/U-Nsd+kappaH*tau.sqrt()*qd/U
            yw=ys-ydelta
            cg[w+1]=(yw-L[w,0]*cg[0])/L[w,w+1]
            check.equal(cg[w+1],self.cg_bounds[w+1],f'derived_weak_cg_domain_{w}')
        block=np.empty((k+2,k+2),dtype=object);block[0,0]=Gperp;block[1,1]=tau;block[0,1]=block[1,0]=residual
        block[2:,2:]=P
        for i in range(k):block[0,i+2]=block[i+2,0]=cg[i];block[1,i+2]=block[i+2,1]=tau.sqrt()*q[i]
        check.psd(block,'shared_hf_noise_gram')


class TestJointModel:

    def __init__(self,obs,hf,parameters,widths,system,pivot,*,frozen=None,frozen_branches=None,weak_widths=(96,32),dimension=512):
        self.obs=obs;self.hf=centered(hf);self.p=np.asarray(parameters,float);self.widths=tuple(map(int,widths));self.system=system
        self.s=self.widths.index(128);self.weak=[self.widths.index(w) for w in weak_widths];self.c=len(widths);self.k=self.c+1
        self.dimension=dimension;self.frozen=frozen or {};self.frozen_branches=frozen_branches or {};self.pivot=pivot
        if pivot.get('kind')!='test' or pivot.get('status')!='complete' or pivot.get('m')!=obs.replica_count:raise ValueError('独立 test 枢轴不匹配')
        if pivot.get('dimension')!=dimension:raise ValueError('test 枢轴维度与联合模型不符')
        expected_k=4 if system=='aspirin' else 5
        if self.k!=expected_k:raise ValueError('test 私有创新数与独立枢轴的容量集合不符')
        self.observed=certified_observations(obs)
        self.h2=certified_dot(self.hf,self.hf);self.hv=certified_dot(self.hf,obs.reference,0.,obs.reference_center_error)
        self.hmean=[certified_dot(self.hf,row,0.,self.observed['mean_error']) for row in self.observed['mean']]
        self.domain=self._domain()

    def _domain(self):
        obs=self.observed


        piv=pivot_domain(self.obs.replica_count,self.k,self.pivot['critical_upper'],self.dimension,2)
        s=self.s;c=self.widths[s]
        coeff=[I(0.,0.) for _ in range(self.k)];coeff[0]=(1-I(1.,1.)/c).sqrt();coeff[s+1]=(I(1.,1.)/c).sqrt()
        S=symmetric_from_box(piv,'S',self.k)
        variance=dot(coeff,matmul(S,np.asarray(coeff,dtype=object)[:,None])[:,0])
        if variance.lo<=0:raise ArithmeticError('test_noise_scale_unbounded: pivot 不提供正强端噪声因子')
        Emax=(obs['S'][s,s]/(3*variance)).hi
        U=obs['U'];hmax=self.h2.sqrt().hi
        domain={'gamma':I(down(.1),4.),'E':I(0.,max(Emax,0.)),'rho':I(0.,U.sqrt().hi),
                'th':I(-hmax,hmax),'bh':I(0.,hmax)}
        domain.update(piv)
        contracted=noise_contract(domain,obs,self.widths,self.p,self.dimension)
        self.initial_incompatible=contracted is None
        if contracted is not None:domain=contracted

        for j,gmax in enumerate(obs['Gmax']):
            bound=(I(max(gmax,0),max(gmax,0))*self.h2).sqrt().hi;domain[f'a_{j}']=I(-bound,bound)
        return domain

    def evaluate(self,box,numeric=False):
        if self.initial_incompatible:return Evaluation(False,{},reason='test_noise_scale_contract_incompatible')
        check=ConstraintSet(numeric,self.obs.training_variance);obs=self.observed;s,c,k=self.s,self.c,self.k;U=obs['U']
        L,kappa=mixing(self.widths,self.p,box['gamma'],box['E'])
        P=symmetric_from_box(box,'P',k);S=symmetric_from_box(box,'S',k);T=symmetric_from_box(box,'T',k)
        q1=np.array([box[f'q1_{i}'] for i in range(k)],dtype=object);q2=np.array([box[f'q2_{i}'] for i in range(k)],dtype=object)
        rho,th,bh=box['rho'],box['th'],box['bh'];a=np.array([box[f'a_{i}'] for i in range(c)],dtype=object)
        G=obs['A']-matmul(matmul(L,P),L.T)
        raw=matmul(matmul(L,S),L.T);rawt=matmul(matmul(L,T),L.T)
        lq=matmul(L,q1[:,None])[:,0];lh=matmul(L,(th*q1+bh*q2)[:,None])[:,0]
        _matrix_constraints(check,raw,obs['S'],'test_raw_covariance')
        _matrix_constraints(check,raw-rho.square()/U*rawt,obs['SQ'],'test_projected_covariance')
        for j in range(c):
            check.equal(G[s,j]+rho*lq[j],obs['ell'][j],f'test_reference_mean_{j}')
            check.equal(a[j]+lh[j],self.hmean[j],f'test_hf_mean_{j}')
            check.le(G[j,j],obs['Gmax'][j],f'test_signal_norm_{j}')
        check.equal(G[s,s]+rho.square(),U,'test_reference_norm')
        check.equal(a[s]+rho*th,self.hv,'test_hf_reference')
        ref_factor=reference_factor(self.dimension)
        check.le(rho.square(),ref_factor*box['E'],'test_reference_ball')
        if not check.possible:return Evaluation(False,{},reason=check.reason)
        signal=np.empty((c+1,c+1),dtype=object);signal[:c,:c]=G;signal[c,:c]=a;signal[:c,c]=a
        signal[c,c]=self.h2-th.square()-bh.square()
        check.psd(signal,'test_signal_hf_psd');check.psd(P-outer(q1,q1)-outer(q2,q2),'test_innovation_psd');check.psd(S-T,'test_sample_psd');check.psd(T,'test_coordinate_psd')
        gamma=matmul(L,L.T)*(1-rho.square()/(self.dimension*U))
        cH=G[s,s]-self.hv;EH=G[s,s]-2*a[s]+self.h2-cH.square()/U
        outputs={}
        for w in self.weak:
            ld=L[s]-L[w]
            M=obs['A'][s,s]-obs['A'][s,w]-dot(L[s],matmul(P,ld[:,None])[:,0])
            AH=M-a[s]+a[w]-cH*M/U
            D=obs['A'][s,s]+obs['A'][w,w]-2*obs['A'][s,w]-dot(ld,matmul(P,ld[:,None])[:,0])-M.square()/U
            check.le(0,EH,'test_error_nonnegative');check.le(0,D,'test_direction_nonnegative')
            if D.hi<0 or EH.hi<0:
                if not numeric:return Evaluation(False,{},reason='negative_test_population_risk')
                continue
            D=I(max(0.,D.lo),D.hi);EH=I(max(0.,EH.lo),EH.hi)
            factor=1-rho.square()/(self.dimension*U)
            pair_noise=(isum(x.square() for x in L[s])*factor,dot(L[s],ld)*factor,isum(x.square() for x in ld)*factor)
            for r in (1,4):
                key=f'{self.widths[w]}_r{r}';prediction=self.frozen.get(key)
                weight=prediction.get('weight') if prediction else None
                row=endpoint_intervals(EH,AH,D,gamma,s,w,r,weight,prediction,pair_noise)
                outputs.update({f'{key}.{name}':value for name,value in row.items()})
                for branch,decisions in self.frozen_branches.items():
                    decision=decisions.get(key);fixed=decision.get('weight') if decision else None
                    branch_row=endpoint_intervals(EH,AH,D,gamma,s,w,r,fixed,decision,pair_noise)
                    outputs.update({f'{branch}|{key}.{name}':value for name,value in branch_row.items()})
        self.last_residuals=check.residuals
        return Evaluation(check.possible,outputs,check.feasible,check.reason)


def solve_joint(model,budget=None,checkpoint=None,identity=None,witnesses=()):
    tolerances={}
    for w in model.weak:
        for r in (1,4):
            key=f'{model.widths[w]}_r{r}'
            tolerances[f'{key}.fraction_train']=.0005
            if key in getattr(model,'weights',{}) or key in getattr(model,'frozen',{}):
                tolerances[f'{key}.regret']=.0002;tolerances[f'{key}.normalized_gain']=.0001
    contractor=(lambda box:fit_contract(model,box)) if isinstance(model,FitJointModel) else None
    result=branch_and_bound(model.domain,model.evaluate,tolerances,budget,checkpoint,witnesses,identity,contractor)
    result['initial_contraction_certificate']=getattr(model,'initial_contraction_certificate',[])
    return result


class JointSystems:

    def __init__(self,models):
        self.models=dict(models)
        if set(self.models)!={'aspirin','3bpa'}:raise ValueError('正式联合确认须同时包括 aspirin 和 3bpa')
        self.domain={f'{system}:{name}':value for system,model in self.models.items() for name,value in model.domain.items()}

    def contract(self,box):
        result=dict(box)
        for system,model in self.models.items():
            if isinstance(model,FitJointModel):
                sub=fit_contract(model,{name:box[f'{system}:{name}'] for name in model.domain})
                if sub is None:return None
                result.update({f'{system}:{name}':value for name,value in sub.items()})
        return result

    def evaluate(self,box):
        results={};outputs={};check=ConstraintSet();design=[]
        for system,model in self.models.items():
            sub={name:box[f'{system}:{name}'] for name in model.domain}
            model.last_design=None
            result=model.evaluate(sub);results[system]=result
            if not result.possible:return Evaluation(False,{},reason=f'{system}:{result.reason}')
            outputs.update({f'{system}:{name}':value for name,value in result.outputs.items()})
            check.feasible &= result.feasible
            if getattr(model,'last_design',None) is not None:design.append(model.last_design)
        if design:
            size=sum(len(delta) for delta,_ in design)
            matrix=np.array([[I(0.,0.) for _ in range(size+1)] for _ in range(size+1)],dtype=object)
            matrix[0,0]=I(float(36000*size),float(36000*size));start=1
            for delta,covariance in design:
                end=start+len(delta);matrix[0,start:end]=delta;matrix[start:end,0]=delta;matrix[start:end,start:end]=covariance;start=end
            check.psd(matrix,'joint_HF_design_ellipsoid')
        return Evaluation(check.possible,outputs,check.feasible,check.reason)

    def solve(self,budget=None,checkpoint=None,identity=None,witnesses=(),point_fits=None,witness_seconds=0.):
        budget=budget or SearchBudget()
        witness_report={};used_seconds=0.;generated=[]
        from pathlib import Path
        import json,os
        witness_path=Path(str(checkpoint)+'.witness.json') if checkpoint else None
        witness_identity=json.loads(json.dumps(identity))
        if witness_path and witness_path.exists():
            saved=json.loads(witness_path.read_text())
            if saved['identity']!=witness_identity:raise ValueError('恢复的可行内点/费用身份不符')
            witness_report=saved['report'];used_seconds=saved['cpu_seconds'];generated=saved['points']
        elif checkpoint and Path(checkpoint).exists() and witness_seconds>0:
            raise ValueError('恢复缺少既有 witness 搜索费用，不能补回计算预算')
        elif witness_seconds>0:
            found_by={}
            for system,model in self.models.items():
                candidate_points=(point_fits or {}).get(system,{}).get('candidates',[])
                candidate_points=[p for p in candidate_points if p.get('valid',False)]
                found,report=feasible_witnesses(model,candidate_points,max_seconds=min(witness_seconds,budget.max_seconds/4))
                witness_report[system]=report;used_seconds+=report['cpu_seconds'];found_by[system]=found
            if all(found_by.values()):
                from itertools import product
                for points in product(*(found_by[s] for s in self.models)):
                    generated.append({f'{system}:{key}':value for system,point in zip(self.models,points) for key,value in point.items()})
            if witness_path:
                witness_path.parent.mkdir(parents=True,exist_ok=True);temp=witness_path.with_suffix(witness_path.suffix+'.tmp')
                temp.write_text(json.dumps({'identity':witness_identity,'report':witness_report,'cpu_seconds':used_seconds,'points':generated}))
                os.replace(temp,witness_path)
        tolerances={}
        for system,model in self.models.items():
            for w in model.weak:
                for r in (1,4):
                    key=f'{model.widths[w]}_r{r}';prefix=f'{system}:{key}'
                    tolerances[f'{prefix}.fraction_train']=.0005
                    if key in getattr(model,'weights',{}) or key in getattr(model,'frozen',{}):
                        tolerances[f'{prefix}.regret']=.0002;tolerances[f'{prefix}.normalized_gain']=.0001
                    for branch,decisions in getattr(model,'frozen_branches',{}).items():
                        if key in decisions:
                            tolerances[f'{system}:{branch}|{key}.regret']=.0002
                            tolerances[f'{system}:{branch}|{key}.normalized_gain']=.0001
        from dataclasses import replace
        remaining=replace(budget,max_seconds=max(0.,budget.max_seconds-used_seconds))
        result=branch_and_bound(self.domain,self.evaluate,tolerances,remaining,checkpoint,[*witnesses,*generated],identity,self.contract)
        result['initial_contraction_certificates']={system:getattr(model,'initial_contraction_certificate',[]) for system,model in self.models.items()}
        result['witness_search']=witness_report
        result['cpu_seconds']+=used_seconds
        return result


def feasible_witnesses(model, spectral_candidates=(), *, max_seconds=60., max_nfev=1000):


    import time
    from scipy.optimize import least_squares
    if getattr(model,'initial_incompatible',False):return [],{'cpu_seconds':0.,'attempts':[{'reason':'certified_initial_incompatibility'}],'accepted':0}
    names=sorted(model.domain)
    lo=np.array([model.domain[n].lo for n in names]);hi=np.array([model.domain[n].hi for n in names]);width=hi-lo
    active=width>0;start=time.process_time();found=[];diagnostics=[]
    candidates=list(spectral_candidates) or [{}]
    def point(z):
        values=lo.copy();values[active]=lo[active]+z*width[active]
        return {name:I(float(value),float(value)) for name,value in zip(names,values)}
    for candidate in candidates:
        initial={name:value.mid for name,value in model.domain.items()}

        for name,mean in zip(*coordinate_moments(model.obs.replica_count,model.k,model.dimension,2 if isinstance(model,TestJointModel) else 1)[:2]):
            initial[name]=float(mean)
        initial['gamma']=float(candidate.get('gamma',1.))
        if isinstance(model,FitJointModel):
            initial['nu']=float(candidate.get('nu',1.));initial['K0']=float(candidate.get('K0',max(1e-12,model.obs.training_variance*.001)))
            from .spectral import error_gram
            egram=initial['K0']*error_gram(model.p,initial['nu'],initial['gamma'])
            initial['E']=float(egram[model.s,model.s]);w=0
            t=(model.p[model.s]/model.p[w])**initial['gamma']
            A=float(egram[model.s,model.s]-egram[model.s,w]);M=model.obs.pair(model.s,w)['M']
            initial['p']=(t*A-M)/(t-1)
            initial['tau']=max(0.,model.obs.u-model.obs.deducted_gram[model.s,model.s]);initial['s']=0.
        else:
            initial['E']=float(model.obs.covariance[model.s,model.s]/3)
            initial['rho']=math.sqrt(max(0.,model.obs.u-model.obs.deducted_gram[model.s,model.s]))
            for j in range(model.c):initial[f'a_{j}']=float(np.mean(model.obs.mean[j]*model.hf))
            initial['th']=0.;initial['bh']=math.sqrt(max(0.,model.h2.mid))*.01
        x=np.array([initial[n] for n in names]);z=np.clip((x[active]-lo[active])/width[active],1e-10,1-1e-10)
        def residual(z):
            if time.process_time()-start>max_seconds:raise TimeoutError('witness_cpu_limit')
            model.evaluate(point(z),numeric=True)
            return np.asarray(model.last_residuals,dtype=float)
        try:
            result=least_squares(residual,z,bounds=(np.zeros_like(z),np.ones_like(z)),
                                 max_nfev=max_nfev,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            witness=point(result.x);certificate=model.evaluate(witness)
            diagnostics.append({'success':bool(result.success),'nfev':int(result.nfev),'residual_norm':float(np.linalg.norm(result.fun)),
                                'certified_feasible':certificate.feasible,'reason':certificate.reason})
            if certificate.feasible:found.append({n:v.mid for n,v in witness.items()})
        except TimeoutError:
            diagnostics.append({'reason':'witness_cpu_limit'});break
        except (ValueError,FloatingPointError,ArithmeticError) as error:
            diagnostics.append({'reason':str(error),'certified_feasible':False})
    return found,{'cpu_seconds':time.process_time()-start,'attempts':diagnostics,'accepted':len(found)}


def calibration_intervals(obs,positions,labels,strong,weak_indices,certified=None):

    cert=certified or certified_observations(obs);positions=np.asarray(positions,int);labels=np.asarray(labels,float)
    N,n=obs.pool_size,len(positions);me=cert['mean_error'];U=cert['U']
    e=[I(down(cert['mean'][strong,i]-me),up(cert['mean'][strong,i]+me))-float(h) for i,h in zip(positions,labels)]
    v=[I(down(obs.reference[i]-obs.reference_center_error),up(obs.reference[i]+obs.reference_center_error)) for i in positions]
    result=[]
    for w in weak_indices:
        coefficient=(cert['ell'][strong]-cert['ell'][w])/U
        z=[I(down(cert['mean'][strong,i]-cert['mean'][w,i]-2*me),up(cert['mean'][strong,i]-cert['mean'][w,i]+2*me))-coefficient*vi for i,vi in zip(positions,v)]
        result.append(dot(e,z)/n)
    diag=isum(ei.square()*(1+vi.square()/U) for ei,vi in zip(e,v))
    all_pairs=isum(e).square()+dot(e,v).square()/U
    pi1=n/N;pi2=n*(n-1)/(N*(N-1))
    result.append(isum(x.square() for x in e)/n-(diag/pi1+(all_pairs-diag)/pi2)/(N*N))
    return result


def constant(text):
    from mpmath import iv
    from .intervals import from_iv
    return from_iv(iv.mpf(text))


def reference_factor(dimension):
    logarithm=I(720.,720.).log()
    return constant('1.04')*3/4*(1+2*(logarithm/dimension).sqrt()+2*logarithm/dimension)


def noise_contract(box,observed,widths,parameters,dimension=512,iterations=4,proof=None):

    box=dict(box);k=len(widths)+1;s=list(widths).index(128);S=symmetric_from_box(box,'S',k)
    factors=[]
    for j,c in enumerate(widths):
        row=[I(0.,0.) for _ in range(k)];row[0]=(1-I(1.,1.)/c).sqrt();row[j+1]=(I(1.,1.)/c).sqrt()
        factors.append(dot(row,matmul(S,np.asarray(row,dtype=object)[:,None])[:,0]))
    for _ in range(iterations):
        if factors[s].lo>0:
            candidate=observed['S'][s,s]/(3*factors[s]);new=box['E'].intersect(candidate)
            if new is None:
                if proof is not None:proof.append({'constraint':'S_ss=3E*a_s^T*S*a_s','variable':'E','domain':box['E'].to_list(),'required':candidate.to_list()})
                return None
            box['E']=new
        for j,p in enumerate(parameters):
            if j==s or factors[j].lo<=0 or observed['S'][j,j].lo<=0:continue
            ratio=I(float(parameters[s]),float(parameters[s]))/I(float(p),float(p))
            kappa=3*box['E']*factors[j]/observed['S'][j,j]
            if kappa.lo>0:
                candidate=kappa.log()/ratio.log();new=box['gamma'].intersect(candidate)
                if new is None:
                    if proof is not None:proof.append({'constraint':'S_cc=3E/kappa_c*a_c^T*S*a_c','width':int(widths[j]),'variable':'gamma','domain':box['gamma'].to_list(),'required':candidate.to_list()})
                    return None
                box['gamma']=new
            candidate=observed['S'][j,j]*ratio.pow(box['gamma'])/(3*factors[j]);new=box['E'].intersect(candidate)
            if new is None:return None
            box['E']=new
    return box


def linear_contract(box,coefficients,target):
    names=[name for name,value in coefficients.items() if not (value.lo==value.hi==0)]
    for name in names:
        a=coefficients[name]
        if a.contains(0):continue
        rest=isum(coefficients[j]*box[j] for j in names if j!=name)
        new=box[name].intersect((target-rest)/a)
        if new is None:return None
        box[name]=new
    return box


def bilinear_coefficients(left,right,prefix):
    return {f'{prefix}_{i}_{j}':left[i]*right[j] if i==j else left[i]*right[j]+left[j]*right[i]
            for i in range(len(left)) for j in range(i,len(left))}


def fit_contract(model,input_box,iterations=2):

    if model.initial_incompatible:return None
    box=dict(input_box);obs=model.observed;s=model.s;U=obs['U']
    def narrow(name,value):
        new=box[name].intersect(value)
        if new is None:return False
        box[name]=new;return True
    for _ in range(iterations):
        box=noise_contract(box,obs,model.widths,model.p,model.dimension,2)
        if box is None:return None
        L,kappa=mixing(model.widths,model.p,box['gamma'],box['E'])
        kernel=error_kernel(kappa,box['nu'])
        win=model.window[s,s]
        if not narrow('K0',(box['E']+I(-win,win))/kernel[s,s]):return None
        if not narrow('E',box['K0']*kernel[s,s]+I(-win,win)):return None
        P=symmetric_from_box(box,'P',model.k)
        if not narrow('tau',U-obs['A'][s,s]+dot(L[s],matmul(P,L[s][:,None])[:,0])):return None
        if not narrow('tau',I(0.,(reference_factor(model.dimension)*box['E']).hi)):return None
        sbound=(constant('.0025')*constant('.99')*box['E']*box['tau']).sqrt().hi
        if not narrow('s',I(-sbound,sbound)):return None

        for w in range(model.c):
            if w==s:continue
            t=kappa[w]/kappa[s];ld=L[s]-L[w]
            M=obs['A'][s,s]-obs['A'][s,w]-dot(L[s],matmul(P,ld[:,None])[:,0])
            D=obs['A'][s,s]+obs['A'][w,w]-2*obs['A'][s,w]-dot(ld,matmul(P,ld[:,None])[:,0])
            if D.hi<0:return None
            ab=(box['E']*I(0.,D.hi)).sqrt().hi
            A=(box['E']-box['K0']*kernel[s,w]+I(-model.window[s,w],model.window[s,w])).intersect(I(-ab,ab))
            if A is None:return None
            if 'p' in box and (t-1).lo>0 and not narrow('p',(t*A-M)/(t-1)):return None

        for i in range(model.c):
            for j in range(i,model.c):
                if linear_contract(box,bilinear_coefficients(L[i],L[j],'S'),obs['S'][i,j]) is None:return None
                if box['tau'].lo>0:
                    target=(obs['S'][i,j]-obs['SQ'][i,j])*U/box['tau']
                    if linear_contract(box,bilinear_coefficients(L[i],L[j],'T'),target) is None:return None
        if linear_contract(box,bilinear_coefficients(L[s],L[s],'P'),obs['A'][s,s]+box['tau']-U) is None:return None
        P=symmetric_from_box(box,'P',model.k)
        for j in range(model.c):
            target=obs['ell'][j]-obs['A'][s,j]+dot(L[s],matmul(P,L[j][:,None])[:,0])
            coefficients={f'q1_{i}':box['tau'].sqrt()*L[j,i] for i in range(model.k)}
            if linear_contract(box,coefficients,target) is None:return None
    return box
