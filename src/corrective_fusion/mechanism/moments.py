from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import math


@dataclass
class Observations:
    values: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    mean_gram: np.ndarray
    reference: np.ndarray
    u: float
    ell: np.ndarray
    projected_covariance: np.ndarray
    projected_gram: np.ndarray
    replica_count: int
    pool_size: int
    training_variance: float
    input_center_error: float = 0.
    reference_center_error: float = 0.

    @property
    def deducted_gram(self):
        return self.mean_gram - self.covariance / self.replica_count

    def pair(self, strong: int, weak: int) -> dict:
        g, q, s = self.deducted_gram, self.projected_gram, self.projected_covariance
        return {
            "U": self.u, "M": float(g[strong, strong] - g[strong, weak]),
            "b": float(self.ell[strong] - self.ell[weak]),
            "D": float(q[strong, strong] + q[weak, weak] - 2*q[strong, weak]),
            "Vs": float(s[strong, strong]), "Vw": float(s[weak, weak]),
            "C": float(s[strong, weak]),
        }


def centered(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("非有限的机制能量")
    means = np.array([math.fsum(row.tolist())/len(row) for row in values.reshape(-1,values.shape[-1])]).reshape(values.shape[:-1]+(1,))
    return values - means


def project(values, reference):
    x, v = centered(values), centered(reference)
    u = np.mean(v*v)
    if u <= 0:
        raise ValueError("独立参考退化，实际 Q 不可定义")
    return x - np.mean(x*v, axis=-1, keepdims=True)*v/u


def observations(values, reference, training_variance: float) -> Observations:
    raw = np.asarray(values, dtype=np.float64)
    x = centered(raw)
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[-1] < 4:
        raise ValueError("机制输入须为至少两副本的 [replica,width,pool] 完整池")
    original_ref = np.asarray(reference, dtype=float)
    ref = original_ref
    if ref.ndim == 3:
        if ref.shape[1] != 1:
            raise ValueError("独立参考只允许强端宽度")
        ref = ref[:, 0]
    if ref.ndim == 2:
        ref = ref.mean(axis=0)
    v = centered(ref)
    if v.shape != x.shape[-1:]:
        raise ValueError("参考与输出的池不一致")
    u = float(np.mean(v*v))
    if not np.isfinite(training_variance) or training_variance <= 0:
        raise ValueError("须提供固定训练集能量方差")
    if u <= 1e-12 * training_variance:
        raise ValueError("reference_unresolved: U 未通过训练能量方差相对门")
    m, _, n = x.shape
    mean = x.mean(axis=0)
    dev = x - mean
    cov = np.einsum('rci,rdi->cd', dev, dev, optimize=True)/((m-1)*n)
    pdev = project(dev, v)
    pcov = np.einsum('rci,rdi->cd', pdev, pdev, optimize=True)/((m-1)*n)
    gram = mean @ mean.T / n
    ell = mean @ v / n
    qgram = gram - np.outer(ell, ell)/u - pcov/m
    epsilon = np.finfo(float).eps
    x_error = 4*epsilon*float(np.max(np.abs(raw))) + 1e-300
    ref_error = 8*epsilon*float(np.max(np.abs(original_ref))) + 1e-300
    return Observations(x, mean, cov, gram, v, u, ell, pcov, qgram, m, n, training_variance, x_error, ref_error)


def hf_calibration(obs: Observations, positions, labels, strong: int, weak: int) -> dict:

    positions = np.asarray(positions, dtype=int)
    h = np.asarray(labels, dtype=float)
    n, N = len(positions), obs.pool_size
    if n < 2 or n > N or h.shape != (n,) or len(np.unique(positions)) != n:
        raise ValueError("校准索引/标签不满足简单随机无放回格式")
    if (positions < 0).any() or (positions >= N).any() or not np.isfinite(h).all():
        raise ValueError("校准索引或标签非法")


    e = obs.mean[strong, positions] - h
    z = project(obs.mean[strong] - obs.mean[weak], obs.reference)[positions]
    v = obs.reference[positions]
    kernel = 1 + np.outer(v, v)/obs.u
    ee = np.outer(e, e)*kernel
    pi1, pi2 = n/N, n*(n-1)/(N*(N-1))
    sample_e = float(np.mean(e*e) - (np.trace(ee)/pi1 + (ee.sum()-np.trace(ee))/pi2)/(N*N))
    sample_a = float(np.mean(e*z))
    p = obs.pair(strong, weak)
    return {**p, "A": sample_a-(p['Vs']-p['C'])/obs.replica_count,
            "E": sample_e-p['Vs']/obs.replica_count,
            "sample_A": sample_a, "sample_E": sample_e, "pi1": pi1, "pi2": pi2,
            "calibration_size": n, "status": "point_estimate"}


def hf_calibration_uncentered(values, obs: Observations, positions, labels, strong, weak):

    shift = np.asarray(values, dtype=float)[:, strong].mean()
    return hf_calibration(obs, positions, np.asarray(labels)-shift, strong, weak)


def test_moments(obs: Observations, hf, strong: int, weak: int) -> dict:
    h = centered(hf)
    if h.shape != (obs.pool_size,):
        raise ValueError("独立确认须完整主池标签")
    e = project(obs.mean[strong]-h, obs.reference)
    d = project(obs.mean[strong]-obs.mean[weak], obs.reference)
    p = obs.pair(strong, weak)
    return {**p, "A": float(np.mean(e*d))-(p['Vs']-p['C'])/obs.replica_count,
            "E": float(np.mean(e*e))-p['Vs']/obs.replica_count}


def endpoints(moment, r: int, weight=None):
    if r < 1:
        raise ValueError("部署平均数须为正整数")
    E, A, D, vs, vw, c = (float(moment[k]) for k in ('E', 'A', 'D', 'Vs', 'Vw', 'C'))
    b, h, l0 = A+(vs-c)/r, D+(vs+vw-2*c)/r, E+vs/r
    w = -b/h if h > 0 else None
    used = w if weight is None else float(weight)
    result = {"E": E, "A": A, "D": D, "B": b, "H": h, "L0": l0, "weight": used, "oracle_weight": w,
              "fraction_mean": A*A/(D*E) if D>0 and E>0 else None,
              "fraction_train": b*b/(h*l0) if h>0 and l0>0 else None,
              "gain": -2*b*used-h*used*used if used is not None else None,
              "regret": (h*used+b)**2/(h*l0) if used is not None and h>0 and l0>0 else None,
              "regime": regime(b, h)}
    result['status'] = 'point_estimate' if h>0 and l0>0 else 'unidentified_denominator'
    return result


def regime(b, h):
    if h <= 0:
        return 'unidentified'
    if b < 0:
        return 'forward'
    if b == 0:
        return 'zero'
    if b < h:
        return 'shrinkage'
    if b == h:
        return 'weak_endpoint'
    return 'reverse_extrapolation'


def design_statistics(obs, hf, strong, weak_indices, sample_size, block_size=256):


    h = np.asarray(hf, dtype=float)
    N, n = obs.pool_size, int(sample_size)
    if N < 4 or not 2 <= n <= N or h.shape != (N,) or not np.isfinite(h).all():
        raise ValueError("HT 设计协方差输入无效")
    e = obs.mean[strong]-h
    z = np.stack([project(obs.mean[strong]-obs.mean[w], obs.reference) for w in weak_indices], axis=1)
    a = np.column_stack([e[:, None]*z/N, e*e/N-e*e*(1+obs.reference**2/obs.u)/(N*N)])
    dimension = a.shape[1]
    row_sum = np.zeros((N, dimension))
    total = np.zeros(dimension)
    pairs = N*(N-1)/2
    def blocks():
        for start in range(0, N, block_size):
            stop = min(N, start+block_size)
            ii, jj = np.meshgrid(np.arange(start, stop), np.arange(N), indexing='ij')
            keep = ii < jj
            i, j = ii[keep], jj[keep]
            if not len(i):
                continue
            kernel = .5*N*(a[i]+a[j])
            kernel[:, -1] -= pairs*2*e[i]*e[j]*(1+obs.reference[i]*obs.reference[j]/obs.u)/(N*N)
            yield i, j, kernel
    for i, j, kernel in blocks():
        np.add.at(row_sum, i, kernel)
        np.add.at(row_sum, j, kernel)
        total += kernel.sum(axis=0)
    target = total/pairs
    g = (N-1)/(N-2)*(row_sum/(N-1)-target)
    remainder_gram = np.zeros((dimension, dimension))
    for i, j, kernel in blocks():
        remainder = kernel-target-g[i]-g[j]
        remainder_gram += remainder.T @ remainder
    covariance = 4*(N-n)/(n*N*(N-1))*(g.T@g)
    covariance += 4*(N-n)*(N-n-1)/(n*(n-1)*N*(N-1)*(N-2)*(N-3))*remainder_gram
    return target, covariance


def frozen_projection_outer(main_values,outer_values,main_reference,outer_reference,main_hf,outer_hf,
                            strong,weak,weight,replicas=1):

    main=np.asarray(main_values,float);other=np.asarray(outer_values,float)
    v_main=np.asarray(main_reference,float);v_outer=np.asarray(outer_reference,float)
    if v_main.ndim==3:v_main=v_main[:,0]
    if v_outer.ndim==3:v_outer=v_outer[:,0]
    v_main=v_main.mean(0) if v_main.ndim==2 else v_main
    v_outer=v_outer.mean(0) if v_outer.ndim==2 else v_outer
    center=v_main.mean();v_main=v_main-center;v_outer=v_outer-center
    U=float(np.mean(v_main*v_main))
    if U<=0:raise ValueError('主池冻结投影退化')
    if main.shape[:2]!=other.shape[:2] or main.shape[0]<2:raise ValueError('外池副本身份不匹配')
    error_main=main[:,strong]-np.asarray(main_hf)
    error_outer=other[:,strong]-np.asarray(outer_hf)
    direction_main=main[:,strong]-main[:,weak]
    direction_outer=other[:,strong]-other[:,weak]
    def apply(f_main,f_outer):
        intercept=f_main.mean(-1,keepdims=True)
        coefficient=np.mean((f_main-intercept)*v_main,axis=-1,keepdims=True)/U
        return f_outer-intercept-coefficient*v_outer
    base=apply(error_main,error_outer);delta=apply(direction_main,direction_outer)
    combined=base+float(weight)*delta
    def risk(values):
        mean=values.mean(0);variance=np.sum((values-mean)**2)/((len(values)-1)*values.shape[1])
        return float(np.mean(mean*mean)+(1/replicas-1/len(values))*variance)
    L0,Lw=risk(base),risk(combined)
    return {'base_risk':L0,'frozen_risk':Lw,'gain':L0-Lw,'normalized_gain':(L0-Lw)/L0 if L0>0 else None,
            'weight':float(weight),'r':int(replicas),'status':'outer_pool_point_diagnostic',
            'projection_refitted':False,'training_random_units':len(main),'geometry_count':other.shape[-1],
            'formal_confidence':False}
