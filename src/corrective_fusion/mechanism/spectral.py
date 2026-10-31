from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_jacobi, exprel


@dataclass(frozen=True)
class SpectralConfig:
    nu_bounds: tuple = (.1, 1.9)
    gamma_bounds: tuple = (.1, 4.)
    starts: tuple = tuple((nu, gamma) for nu in (.3, .9, 1.5) for gamma in (.3, 1., 2.5))
    max_nfev: int = 1000
    tolerance: float = 1e-11
    quadrature_tolerance: float = 1e-7


def error_gram(parameters, nu, gamma):
    p = np.asarray(parameters, dtype=float)
    if np.any(p <= 0) or not 0 < nu < 2 or gamma <= 0:
        raise ValueError("谱参数域无效")
    tau = (p.max()/p)**gamma
    h = np.log(tau[None, :]/tau[:, None])
    return tau[:, None]**nu*np.exp(h)*exprel((nu-1)*h)/exprel(h)/np.sinc(nu-1)


def contrast_matrix(count):
    return np.eye(count-1, count)-np.eye(count-1, count, k=1)


def difference_kernel(parameters, nu, gamma, order=128):
    tau = (np.max(parameters)/np.asarray(parameters, dtype=float))**gamma
    nodes, weights = roots_jacobi(order, 1-nu, nu-1)
    x, weights = (nodes+1)/2, weights/2
    den = x[None, :]+tau[:, None]*(1-x)
    diff = x*(tau[1:]-tau[:-1])[:, None]/(den[:-1]*den[1:])
    return (diff*weights) @ diff.T


def fit_spectral(gram, parameters, config: SpectralConfig | None = None):
    config = config or SpectralConfig()
    g = np.asarray(gram, dtype=float)
    p = np.asarray(parameters, dtype=float)
    if g.shape != (len(p), len(p)) or not np.isfinite(g).all():
        raise ValueError("谱拟合需要完整扣噪容量 Gram")
    contrast = contrast_matrix(len(p))
    observed = contrast @ g @ contrast.T
    scale = np.linalg.norm(observed)
    if scale == 0:
        return {'status':'point_fit_unidentified', 'reason':'zero_difference_gram', 'candidates':[]}
    def evaluate(point, order=128):
        kernel = difference_kernel(p, *point, order)
        amplitude = max(0., float(np.sum(observed*kernel)/np.sum(kernel*kernel)))
        return amplitude, amplitude*kernel
    records = []
    for start in config.starts:
        try:
            result = least_squares(lambda z: ((evaluate(z)[1]-observed)/scale).ravel(), start,
                bounds=([config.nu_bounds[0], config.gamma_bounds[0]], [config.nu_bounds[1], config.gamma_bounds[1]]),
                max_nfev=config.max_nfev, ftol=config.tolerance, xtol=config.tolerance, gtol=config.tolerance)
            amplitude, fitted = evaluate(result.x)
            error = np.linalg.norm(amplitude*difference_kernel(p,*result.x,512)-fitted)/scale
            row = dict(nu=float(result.x[0]), gamma=float(result.x[1]), K0=amplitude,
                       residual=float(np.linalg.norm(fitted-observed)/scale),
                       quadrature_error=float(error), start=list(start), solver_success=bool(result.success), nfev=result.nfev)
            row['valid'] = bool(result.success and amplitude>0 and np.isfinite(list(result.x)+[amplitude,error,row['residual']]).all() and error<=config.quadrature_tolerance)
        except (ValueError, FloatingPointError) as exc:
            row = {'valid':False,'start':list(start),'reason':str(exc)}
        records.append(row)
    valid = [x for x in records if x['valid']]
    if not valid:
        return {'status':'point_fit_unidentified','reason':'all_starts_failed','candidates':records}
    minimum = min(x['residual'] for x in valid)
    tied = [x for x in valid if x['residual']<=minimum+1e-12*max(minimum,2.**-1022)]
    best = min(tied,key=lambda x:(x['nu'],x['gamma'],x['K0'],x['start']))
    return {'status':'point_fit_complete',**best,'candidates':records,'parameter_bounds':{'nu':config.nu_bounds,'gamma':config.gamma_bounds}}


def point_moments(fit, parameters, pair, strong, weak):
    if fit['status'] != 'point_fit_complete':
        return {'status':'point_fit_unidentified'}
    g = fit['K0']*error_gram(parameters, fit['nu'], fit['gamma'])
    t = (parameters[strong]/parameters[weak])**fit['gamma']
    E, A = float(g[strong,strong]), float(g[strong,strong]-g[strong,weak])
    a0 = (t*A-pair['M'])/(t-1)
    return {**pair,'A':1.005*(A-a0*pair['b']/pair['U']),
            'E':1.005**2*(E-a0*a0/pair['U'])+.0025*.99*E,
            'capacity_E':E,'capacity_A':A,'a0':a0,'t':t,'status':'conditional_point'}


def finite_spectrum(eigenvalues, target_coefficients, kappas):

    lam, f, kappas = (np.asarray(x,dtype=float) for x in (eigenvalues,target_coefficients,kappas))
    if lam.ndim!=1 or f.shape!=lam.shape or np.any(lam<=0) or np.any(kappas<=0):
        raise ValueError("有限谱配置无效")
    responses = lam[None,:]/(lam[None,:]+kappas[:,None])*f
    errors = responses-f
    return {'responses':responses,'errors':errors,'error_gram':errors@errors.T,
            'target':f,'response_gram':responses@responses.T}


def controlled_pair(eigenvalues,target_coefficients,strong_kappa,weak_kappa,*,remove_scale=True):
    model=finite_spectrum(eigenvalues,target_coefficients,[strong_kappa,weak_kappa])
    strong,weak=model['responses'];error=strong-model['target'];direction=strong-weak
    raw={'E':float(error@error),'A':float(error@direction),'D':float(direction@direction)}
    if remove_scale:
        U=float(strong@strong)
        if U==0:raise ValueError('受控强端尺度投影退化')
        error=error-(error@strong)/U*strong
        direction=direction-(direction@strong)/U*strong
    projected={'E':float(error@error),'A':float(error@direction),'D':float(direction@direction)}
    def quantities(row):
        E,A,D=(row[k] for k in ('E','A','D'))
        return {**row,'weight':-A/D if D>0 else None,'removable_fraction':A*A/(D*E) if D>0 and E>0 else None}
    return {'raw':quantities(raw),'projected':quantities(projected),'strong':strong,'weak':weak,
            'error':error,'direction':direction,'target':model['target'],'kind':'known_finite_spectrum'}


def controlled_window(eigenvalues,target_coefficients,strong_kappa,weak_kappa,nu):
    pair=controlled_pair(eigenvalues,target_coefficients,strong_kappa,weak_kappa,remove_scale=False)
    lam=np.asarray(eigenvalues,float);t=weak_kappa/strong_kappa
    if t<=1:raise ValueError('弱端 kappa 必须大于强端')
    nodes,weights=roots_jacobi(512,1-nu,nu-1);x=(nodes+1)/2;weights=weights/2
    i0=float(weights.sum());i1=float(np.sum(weights*x/(x+t*(1-x))))
    i2=float(np.sum(weights*(x/(x+t*(1-x)))**2));asymptotic=i1*i1/(i0*i2)
    e2=pair['error']**2;d2=pair['direction']**2
    participation_e=e2.sum()**2/np.sum(e2*e2) if np.sum(e2*e2)>0 else 0.
    participation_d=d2.sum()**2/np.sum(d2*d2) if np.sum(d2*d2)>0 else 0.
    exact=pair['raw']['removable_fraction']
    gates={'at_least_64_modes':len(lam)>=64,'two_decades':lam.max()/lam.min()>=100,
           'error_participation':participation_e>=30,'direction_participation':participation_d>=30,
           'finite_infinite_agreement':exact is not None and abs(exact-asymptotic)<=.02}
    return {'status':'applicable' if all(gates.values()) else 'not_applicable','gates':gates,
            'finite_fraction':exact,'asymptotic_fraction':asymptotic,'participation_error':float(participation_e),
            'participation_direction':float(participation_d),'scope':'known_spectrum_only'}
