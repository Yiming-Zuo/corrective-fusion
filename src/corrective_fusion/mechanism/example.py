from __future__ import annotations
import numpy as np
from scipy.fft import idct
from .moments import observations,endpoints,hf_calibration_uncentered,test_moments
from .spectral import fit_spectral,point_moments
from .joint import FitJointModel,TestJointModel,PARAMETERS,WIDTHS
from .intervals import Interval as I,SearchBudget
from .workflow import write_result


def finite_model_fixture(system='aspirin',seed=17,pool_size=544):


    rng=np.random.Generator(np.random.PCG64DXSM(seed));params=np.array(PARAMETERS[system],float)
    hi={'aspirin':39286.09488811413,'3bpa':9182.438838209215}[system]
    scale={'aspirin':.07443050303485843,'3bpa':.02645478154193072}[system]
    edges=np.linspace(np.log(1e-7),np.log(hi),513);lam=np.exp((edges[:-1]+edges[1:])/2)
    f0=np.sqrt(scale*lam/lam.sum());kappa=params[-1]/params;mu0=lam/(lam+kappa[:,None])*f0
    _,_,basis=np.linalg.svd(np.vstack([f0,mu0]),full_matrices=False)
    f_signal=f0@basis.T;mu_signal=mu0@basis.T;signal=6;noise=512;dimension=signal+noise
    if pool_size<=dimension:raise ValueError('固定池须容纳中心化信号及512维噪声')
    f=np.pad(f_signal,(0,noise));mu=np.pad(mu_signal,((0,0),(0,noise)))
    E=float(np.sum((mu[4]-f)**2));p=float((mu[4]-f)@mu[4]);K0=scale/(lam.sum()*(edges[1]-edges[0]))
    L=np.zeros((5,6));amp=np.sqrt(3*E/kappa)
    L[:,0]=amp*np.sqrt(1-1/np.array(WIDTHS));L[np.arange(5),np.arange(5)+1]=amp/np.sqrt(WIDTHS)
    g=.005*(mu[4]-f);g[signal]=.05*np.sqrt(.99*E);hf=f-g
    def draw(count):
        z=rng.normal(size=(count,6,noise));z/=np.linalg.norm(z,axis=-1)[...,None]
        z*=np.sqrt(rng.uniform(.96,1.04,(count,6)))[...,None]
        return z
    fit_eta=draw(12);ref_eta=draw(4);test_eta=draw(32)
    def functions(eta):
        result=np.broadcast_to(mu,(len(eta),*mu.shape)).copy();result[:,:,signal:]+=np.einsum('cl,rld->rcd',L,eta)

        coeff=np.zeros((*result.shape[:-1],pool_size));coeff[...,1:dimension+1]=result
        return idct(coeff,type=2,norm='ortho',axis=-1)*np.sqrt(pool_size)
    fit,reference,test=functions(fit_eta),functions(ref_eta)[:,4:5],functions(test_eta)
    coeff=np.zeros(pool_size);coeff[1:dimension+1]=hf
    labels=idct(coeff,type=2,norm='ortho')*np.sqrt(pool_size)
    reference_noise=np.einsum('l,rld->rd',L[4],ref_eta).mean(0);tau=float(reference_noise@reference_noise)
    qdirection=reference_noise/np.sqrt(tau);mean_eta=fit_eta.mean(0)
    P=mean_eta@mean_eta.T;dev=fit_eta-mean_eta
    S=np.einsum('rkd,rld->kl',dev,dev)/11
    coordinates=fit_eta@qdirection;coordinate_mean=coordinates.mean(0)
    T=(coordinates-coordinate_mean).T@(coordinates-coordinate_mean)/11
    witness={'nu':1.,'gamma':1.,'K0':float(K0),'E':E,'p':p,'tau':tau,'s':float(reference_noise@g[signal:])}
    for prefix,matrix in (('P',P),('S',S),('T',T)):
        for i in range(6):
            for j in range(i,6):witness[f'{prefix}_{i}_{j}']=float(matrix[i,j])
    for i in range(6):witness[f'q1_{i}']=float(coordinate_mean[i])
    positions=np.sort(rng.choice(pool_size,256,replace=False))
    test_widths=(32,96,128) if system=='aspirin' else (32,64,96,128)
    indices=[WIDTHS.index(w) for w in test_widths];innovation_indices=[0]+[i+1 for i in indices]
    innovations=test_eta[:,innovation_indices];avg=innovations.mean(0);deviations=innovations-avg
    pt=avg@avg.T;st=np.einsum('rkd,rld->kl',deviations,deviations)/31
    coordinates=innovations@qdirection;av=coordinates.mean(0);tt=(coordinates-av).T@(coordinates-av)/31
    hnoise=hf[signal:];th=float(hnoise@qdirection);remaining=hnoise-th*qdirection;bh=float(np.linalg.norm(remaining))
    second=remaining/bh if bh>0 else np.zeros_like(remaining)
    known_test={'gamma':1.,'E':E,'rho':float(np.sqrt(tau)),'th':th,'bh':bh}
    for prefix,matrix in (('P',pt),('S',st),('T',tt)):
        for i in range(len(innovation_indices)):
            for j in range(i,len(innovation_indices)):known_test[f'{prefix}_{i}_{j}']=float(matrix[i,j])
    for i in range(len(innovation_indices)):
        known_test[f'q1_{i}']=float(avg[i]@qdirection);known_test[f'q2_{i}']=float(avg[i]@second)
    for j,i in enumerate(indices):known_test[f'a_{j}']=float(mu[i]@hf)
    return {'fit':fit,'reference':reference,'test':test,'labels':labels,'positions':positions,
            'parameters':params,'training_variance':scale,'known_witness':witness,'known_energy':E,
            'seed':seed,'kind':'controlled_known_spectrum','system':system,
            'known_cg':mean_eta@g[signal:],'known_test_witness':known_test,'test_width_indices':indices,'test_widths':test_widths}


def run_controlled_example(output_dir,seed=17):
    from pathlib import Path
    from .pivot import calibrate_pivot,registered_test_pivot
    from .intervals import branch_and_bound
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    pivot_demo=calibrate_pivot(1,count=99,order=95,dimension=512,checkpoint=out/'demo_pivot_state.json')
    rows={};checks=[]
    for system in ('aspirin','3bpa'):
        fixture=finite_model_fixture(system,seed+(system=='3bpa'))
        obs=observations(fixture['fit'],fixture['reference'],fixture['training_variance'])
        fit=fit_spectral(obs.deducted_gram,fixture['parameters'])
        test=observations(fixture['test'],fixture['reference'],fixture['training_variance'])
        pairs={}
        for weak in (96,32):
            w=WIDTHS.index(weak);moment=point_moments(fit,fixture['parameters'],obs.pair(4,w),4,w)
            c=fixture['positions'];calibrated=hf_calibration_uncentered(fixture['fit'],obs,c,fixture['labels'][c],4,w)
            independent=test_moments(test,fixture['labels'],4,w)
            for r in (1,4):
                pred=endpoints(moment,r);cal=endpoints(calibrated,r)
                pairs[f'{weak}_r{r}']={'zero_hf_point':pred,'hf_calibrated_point':cal,
                    'independent_frozen_risk':endpoints(independent,r,pred['weight'])}

        pivot=pivot_demo
        model=FitJointModel(obs,fixture['parameters'],WIDTHS,system,pivot)
        point={k:I(v,v) for k,v in fixture['known_witness'].items()}
        evaluation=model.evaluate(point)
        checks.append({'system':system,'known_parameter_not_excluded':evaluation.possible,
                       'known_parameter_feasible_certificate':evaluation.feasible,'reason':evaluation.reason})
        from .joint import solve_joint
        exact=branch_and_bound(point,model.evaluate,{'32_r4.fraction_train':.0005},SearchBudget(max_boxes=4),witnesses=[fixture['known_witness']])
        resource=solve_joint(model,SearchBudget(max_boxes=2,max_seconds=5),checkpoint=out/f'{system}-full-enclosure.json',identity={'kind':'controlled', 'seed':fixture['seed']})
        repeated=np.repeat(fixture['fit'][:,4:5],5,axis=1)
        invalid_obs=observations(repeated,fixture['reference'],fixture['training_variance'])
        invalid_model=FitJointModel(invalid_obs,fixture['parameters'],WIDTHS,system,pivot)
        incompatible=solve_joint(invalid_model,SearchBudget(max_boxes=8,max_seconds=5),identity={'kind':'equal_width_nonzero_noise_negative_control'})
        checks[-1]['full_unknown_domain_incompatible_control']=incompatible['status']=='model_incompatible'
        checks[-1]['known_parameter_search_complete']=exact['status']=='complete'
        c=fixture['positions'];shift=fixture['fit'][:,4].mean();hf_values=fixture['labels']-shift
        weak=(96,32,64) if system=='3bpa' else (96,32)
        calibrated_model=FitJointModel(obs,fixture['parameters'],WIDTHS,system,pivot,
            weak_widths=weak,calibration={'positions':c,'labels':hf_values[c]},design_dimension=7)
        known_hf=dict(fixture['known_witness'])
        for i in range(len(hf_values)):
            if i not in set(c):known_hf[f'h_{i}']=float(hf_values[i])
        for i,value in enumerate(fixture['known_cg']):known_hf[f'cg_{i}']=float(value)
        hf_point={k:I(known_hf[k],known_hf[k]) for k in calibrated_model.domain}
        hf_certificate=calibrated_model.evaluate(hf_point)
        exact_hf=branch_and_bound(hf_point,calibrated_model.evaluate,{'32_r4.fraction_train':.0005},
            SearchBudget(max_boxes=4),witnesses=[{k:v.mid for k,v in hf_point.items()}])
        checks[-1]['hf_known_parameter_feasible_certificate']=hf_certificate.feasible
        checks[-1]['hf_known_parameter_search_complete']=exact_hf['status']=='complete'
        hf_resource=solve_joint(calibrated_model,SearchBudget(max_boxes=0,max_seconds=5),
            checkpoint=out/f'{system}-hf-full-enclosure.json',identity={'kind':'controlled_hf','seed':fixture['seed']})
        idx=fixture['test_width_indices']
        actual_test=observations(fixture['test'][:,idx],fixture['reference'],fixture['training_variance'])
        test_model=TestJointModel(actual_test,fixture['labels'],fixture['parameters'][idx],fixture['test_widths'],system,registered_test_pivot())
        test_point={k:I(v,v) for k,v in fixture['known_test_witness'].items()}
        test_cert=test_model.evaluate(test_point)
        checks[-1]['test_known_parameter_not_excluded']=test_cert.possible
        exact_test=branch_and_bound(test_point,test_model.evaluate,{'32_r4.fraction_train':.0005},SearchBudget(max_boxes=4),witnesses=[fixture['known_test_witness']])
        checks[-1]['test_known_parameter_search_complete']=exact_test['status']=='complete'
        rows[system]={'spectral_fit':fit,'pairs':pairs,'bounded_search':resource,'known_parameter_certification':exact,
                      'independent_test_known_parameter_certification':exact_test,'full_domain_negative_control':incompatible,
                      'hf_known_parameter_certification':exact_hf,'hf_full_domain_search':hf_resource}
    result={'status':'complete' if all(x['known_parameter_not_excluded'] for x in checks) else 'failed',
            'kind':'controlled_engineering_fixture','checks':checks,'systems':rows,'demonstration_pivot':pivot_demo,
            'molecular_evidence':False,'formal_confidence_confirmed':False}
    result['path']=str((out/'mechanism_example.json').resolve())
    result['errors']=[x for x in checks if not x['known_parameter_not_excluded'] or not x['known_parameter_search_complete'] or not x['test_known_parameter_search_complete'] or not x['full_unknown_domain_incompatible_control'] or not x['hf_known_parameter_search_complete'] or not x['hf_known_parameter_feasible_certificate']]
    result['status']='complete' if not result['errors'] else 'failed'
    write_result(out/'mechanism_example.json',result)
    return result


run_example=run_controlled_example
