from itertools import combinations, product
import json
import numpy as np
import pytest

from corrective_fusion.mechanism.moments import (observations,project,hf_calibration_uncentered,
    test_moments as compute_test_moments,endpoints,design_statistics)
from corrective_fusion.mechanism.spectral import error_gram,difference_kernel,contrast_matrix,fit_spectral,finite_spectrum
from corrective_fusion.mechanism.pivot import coordinate_moments,innovation_statistics,calibrate_pivot,registered_test_pivot
from corrective_fusion.mechanism.intervals import Interval as I,Evaluation,SearchBudget,branch_and_bound,psd_possible
from corrective_fusion.mechanism.joint import (certified_observations,interval_design,FitJointModel,TestJointModel as IndependentJointModel,PARAMETERS,WIDTHS,JointSystems)
from corrective_fusion.mechanism.workflow import check_independence,regimes_from_bounds


def test_finite_mean_deduction_by_complete_enumeration():
    reference=np.array([-3.,-1.,1.,3.]);direction=np.array([1.,-1.,-1.,1.])
    strong=reference+.4*direction;weak=reference-.5*direction;target=reference+.1*direction
    rows=[]

    for signs in product((-1.,1.),repeat=2):
        values=np.array([[strong+sign*.2*direction,weak+sign*.3*direction] for sign in signs])
        obs=observations(values,reference,1.)
        rows.append(compute_test_moments(obs,target,0,1))
    np.testing.assert_allclose([np.mean([r[k] for r in rows]) for k in ('E','A','D','Vs','Vw','C')],
                               [.09,.27,.81,.04,.09,.06],atol=2e-15)


def test_ht_and_design_covariance_all_subsets():
    rng=np.random.default_rng(4);values=rng.normal(size=(12,5,7))+20
    ref=rng.normal(size=(4,7))+7;hf=rng.normal(size=7)+10
    obs=observations(values,ref,1.);s=4;weak=[0,3];n=4;rows=[]
    shift=values[:,s].mean();target,cov=design_statistics(obs,hf-shift,s,weak,n)
    for indices in combinations(range(7),n):
        p=np.array(indices);r=[hf_calibration_uncentered(values,obs,p,hf[p],s,w) for w in weak]
        rows.append([r[0]['sample_A'],r[1]['sample_A'],r[0]['sample_E']])
    rows=np.array(rows)
    np.testing.assert_allclose(rows.mean(0),target,atol=2e-13)
    np.testing.assert_allclose(np.cov(rows,rowvar=False,bias=True),cov,atol=5e-12)
    ti,ci=interval_design(obs,[I(float(x),float(x)) for x in hf-shift],s,weak,n)
    assert all(y.contains(float(x)) for x,y in zip(target,ti))
    assert all(y.contains(float(x)) for x,y in zip(cov.flat,ci.flat))


def test_spectral_closed_form_matches_quadrature_and_fit():
    p=np.array(PARAMETERS['aspirin']);nu,gamma=.9,1.2;C=contrast_matrix(5)
    gram=error_gram(p,nu,gamma);expected=C@gram@C.T
    np.testing.assert_allclose(difference_kernel(p,nu,gamma),expected,rtol=1e-9,atol=1e-12)
    fit=fit_spectral(gram,p)
    assert fit['status']=='point_fit_complete'
    assert abs(fit['nu']-nu)<1e-6 and abs(fit['gamma']-gamma)<1e-6
    assert fit['parameter_bounds']=={'nu':(.1,1.9),'gamma':(.1,4.)}
    assert fit_spectral(np.zeros((5,5)),p)['status']=='point_fit_unidentified'


def test_regimes_and_nonpositive_moments_are_kept():
    base={'E':10.,'D':1.,'Vs':0.,'Vw':0.,'C':0.}
    assert [endpoints({**base,'A':x},1)['regime'] for x in (-1,0,.5,1,2)]==[
        'forward','zero','shrinkage','weak_endpoint','reverse_extrapolation']
    bad=endpoints({**base,'D':-.2,'A':1},4)
    assert bad['D']==-.2 and bad['weight'] is None
    assert regimes_from_bounds([-1,1],[-2,-.1],[1,2])==['forward','zero','shrinkage']


def test_actual_projection_does_not_use_tiny_guard():
    with pytest.raises(ValueError,match='reference_unresolved'):
        observations(np.zeros((12,5,8)),np.arange(8)*1e-8,1.)


def test_pivot_maintains_joint_coordinates_and_resume(tmp_path):
    assert len(coordinate_moments(12,6)[0])*2==138
    assert len(coordinate_moments(32,4,directions=2)[0])+len(coordinate_moments(32,5,directions=2)[0])==93
    rng=np.random.default_rng(1);eta=rng.normal(size=(3,12,6,8));eta/=np.linalg.norm(eta,axis=-1)[...,None]
    assert innovation_statistics(eta).shape==(3,69)
    a=calibrate_pivot(5,count=9,order=8,dimension=8,batch_size=3,checkpoint=tmp_path/'pivot.json')
    b=calibrate_pivot(5,count=9,order=8,dimension=8,batch_size=3,checkpoint=tmp_path/'pivot.json')
    assert a['critical_upper']==b['critical_upper'] and a['demonstration']
    with pytest.raises(ValueError,match='恢复配置'):
        calibrate_pivot(6,count=9,order=8,dimension=8,batch_size=3,checkpoint=tmp_path/'pivot.json')
    assert registered_test_pivot()['critical_upper']>=4.542692798967


def test_interval_search_proves_impossible_and_preserves_unresolved(tmp_path):
    def objective(box):
        x=box['x'];return Evaluation(x.hi>=.2,{'fraction':x.square()},feasible=x.lo>=.2)
    result=branch_and_bound({'x':I(-2,-1)},objective,{'fraction':.001},SearchBudget(max_boxes=5))
    assert result['status']=='model_incompatible'
    result=branch_and_bound({'x':I(0,1)},objective,{'fraction':.001},SearchBudget(max_boxes=5),tmp_path/'bb.json',identity='fixture')
    assert result['status']=='resource_limit' and result['outer']['fraction'][0]<=.04<=result['outer']['fraction'][1]
    continued=branch_and_bound({'x':I(0,1)},objective,{'fraction':.001},SearchBudget(max_boxes=10),tmp_path/'bb.json',identity='fixture')
    assert continued['processed_boxes']==10
    assert psd_possible(np.array([[I(1,1),I(2,2)],[I(2,2),I(1,1)]],object)) is False


def test_joint_models_execute_constraints_without_table_inputs():
    rng=np.random.default_rng(8);models={}
    pivot=calibrate_pivot(3,count=5,order=4,dimension=8,batch_size=2)
    for system in ('aspirin','3bpa'):
        values=rng.normal(size=(12,5,16));reference=rng.normal(size=(4,16))
        obs=observations(values,reference,1.)
        cert=certified_observations(obs)
        assert cert['U'].contains(obs.u)
        model=FitJointModel(obs,PARAMETERS[system],WIDTHS,system,pivot,dimension=8)
        assert set(model.domain)>={'nu','gamma','K0','E','tau','s','P_0_0','S_0_0','T_0_0','q1_0'}
        result=model.evaluate(model.domain)
        assert isinstance(result.possible,bool)
        models[system]=model
    joint=JointSystems(models).solve(SearchBudget(max_boxes=1,max_seconds=20))
    assert joint['status'] in ('resource_limit','model_incompatible')

    widths=(32,96,128);values=rng.normal(size=(32,3,16));reference=rng.normal(size=(4,16))
    obs=observations(values,reference,1.)
    test=IndependentJointModel(obs,rng.normal(size=16),[PARAMETERS['aspirin'][WIDTHS.index(w)] for w in widths],widths,'aspirin',registered_test_pivot())
    assert 'nu' not in test.domain and 'K0' not in test.domain
    assert isinstance(test.evaluate(test.domain).possible,bool)


def test_role_and_pool_independence_checked():
    a={'molecule':np.array('aspirin'),'seeds':np.array([[1,2]]),'main_frame_ids':np.arange(4),'outer_frame_ids':np.arange(5)}
    with pytest.raises(ValueError,match='重叠'):
        check_independence(a,a)


def test_joint_set_contains_known_finite_spectrum():
    from corrective_fusion.mechanism.example import finite_model_fixture
    fixture=finite_model_fixture(pool_size=544)
    obs=observations(fixture['fit'],fixture['reference'],fixture['training_variance'])
    pivot={'kind':'fit','status':'complete','m':12,'dimension':512,'critical_upper':100.,'demonstration':True}
    model=FitJointModel(obs,fixture['parameters'],WIDTHS,'aspirin',pivot)
    witness={k:I(v,v) for k,v in fixture['known_witness'].items()}
    certificate=model.evaluate(witness)
    assert certificate.possible and certificate.feasible

    solved=branch_and_bound(witness,model.evaluate,{'32_r4.fraction_train':.0005},
                            SearchBudget(max_boxes=4),witnesses=[fixture['known_witness']])
    assert solved['status']=='complete' and solved['certified_inner']
    assert solved['inner_semantics']=='upper_bound_on_infimum, lower_bound_on_supremum'
    incompatible=witness.copy();incompatible['K0']=I(100.,100.)
    assert not model.evaluate(incompatible).possible


def test_hf_joint_design_inversion_contains_known_full_target():
    from corrective_fusion.mechanism.example import finite_model_fixture
    fixture=finite_model_fixture(pool_size=544)
    obs=observations(fixture['fit'],fixture['reference'],fixture['training_variance'])
    p=fixture['positions'];shift=fixture['fit'][:,4].mean();labels=fixture['labels']-shift
    pivot={'kind':'fit','status':'complete','m':12,'dimension':512,'critical_upper':100.,'demonstration':True}
    model=FitJointModel(obs,fixture['parameters'],WIDTHS,'aspirin',pivot,
                        calibration={'positions':p,'labels':labels[p]},design_dimension=6)
    known=dict(fixture['known_witness']);known['h_offset']=float(labels.mean())
    for i in range(544):
        if i not in set(p):known[f'h_{i}']=float(labels[i])
    for i,value in enumerate(fixture['known_cg']):known[f'cg_{i}']=float(value)
    point={k:I(known[k],known[k]) for k in model.domain}
    evaluated=model.evaluate(point)
    assert evaluated.possible and evaluated.feasible, evaluated.reason
    assert 'p' not in model.domain and 'h_offset' not in model.domain
    assert model.last_design is not None
    result=branch_and_bound(point,model.evaluate,{'32_r4.fraction_train':.0005},SearchBudget(max_boxes=4),witnesses=[{k:v.mid for k,v in point.items()}])
    assert result['status']=='complete'


def test_independent_test_set_contains_actual_radial_spherical_draw():
    from corrective_fusion.mechanism.example import finite_model_fixture
    fixture=finite_model_fixture();idx=fixture['test_width_indices']
    obs=observations(fixture['test'][:,idx],fixture['reference'],fixture['training_variance'])
    model=IndependentJointModel(obs,fixture['labels'],fixture['parameters'][idx],fixture['test_widths'],'aspirin',registered_test_pivot())
    point={k:I(v,v) for k,v in fixture['known_test_witness'].items()}
    result=model.evaluate(point)
    assert result.possible and result.feasible
    assert not {'nu','K0'}&model.domain.keys()


def test_outer_pool_keeps_main_projection():
    from corrective_fusion.mechanism.moments import frozen_projection_outer
    main_ref=np.array([-3.,-1.,1.,3.]);outer_ref=np.array([1.,2.,4.,8.])
    d=np.array([1.,-1.,-1.,1.]);do=np.array([3.,2.,1.,0.])
    main=np.array([[main_ref+.2*d,main_ref-.5*d]]*3)
    other=np.array([[outer_ref+.2*do,outer_ref-.5*do]]*3)
    result=frozen_projection_outer(main,other,main_ref,outer_ref,main_ref,outer_ref,0,1,-2/7,1)
    assert result['frozen_risk']<1e-28
    np.testing.assert_allclose(result['base_risk'],.04*np.mean(do*do))
    assert not result['projection_refitted']


def test_formal_pivot_guard_and_refutation_are_not_undecided():
    from corrective_fusion.mechanism.workflow import validate_pivot,confirmation_gates,original_zero_identity
    validate_pivot(registered_test_pivot(),'test')
    bad={**registered_test_pivot(),'count':99,'order':95,'demonstration':True}
    with pytest.raises(ValueError,match='正式推断'):
        validate_pivot(bad,'test')
    point={'weight':1.,'fraction_train':.5,'fraction_train_interval':[.4,.6]}
    result=confirmation_gates({'aspirin':{'96_r1':point}}, {'status':'complete','outer':{
        'aspirin:96_r1.fraction_error':[.2,.3],'aspirin:96_r1.regret':[.1,.2],
        'aspirin:96_r1.gain_gate':[.03,.04],'aspirin:96_r1.H':[1,2],
        'aspirin:96_r1.B':[-2,-1],'aspirin:96_r1.B_minus_H':[-4,-2]}})
    assert result['aspirin']['96_r1']['status']=='refuted'
    assert set(result['aspirin']['96_r1']['certified_refuted_gates'])=={'fraction_error','regret','gain_prediction'}
    zero={'inputs':{'aspirin':{'reference':{'path':'frozen.npz'}}},'pivot':{}}
    assert original_zero_identity({'stage':'hf_calibrated_frozen','identity':{'zero_identity':zero}})==zero


def test_full_unknown_domain_data_contraction_and_certified_refutation():
    from corrective_fusion.mechanism.example import finite_model_fixture
    from corrective_fusion.mechanism.joint import fit_contract,solve_joint
    f=finite_model_fixture();obs=observations(f['fit'],f['reference'],f['training_variance'])
    pivot={'kind':'fit','status':'complete','m':12,'dimension':512,'critical_upper':4.8,'demonstration':True}
    model=FitJointModel(obs,f['parameters'],WIDTHS,'aspirin',pivot)
    assert model.domain['E'].contains(f['known_energy'])
    assert model.domain['E'].hi/model.domain['E'].lo<1.2
    box=fit_contract(model,model.domain)
    assert all(box[k].contains(v) for k,v in f['known_witness'].items())
    assert model.evaluate(box).outputs['32_r4.H'].lo>0

    invalid=observations(np.repeat(f['fit'][:,4:5],5,axis=1),f['reference'],f['training_variance'])
    control=FitJointModel(invalid,f['parameters'],WIDTHS,'aspirin',pivot)
    result=solve_joint(control,SearchBudget(max_boxes=8,max_seconds=5))
    assert result['status']=='model_incompatible'
    proof=result['initial_contraction_certificate'][0]
    assert proof['required'][1]<proof['domain'][0]


def test_branch_resume_canonicalizes_real_spectral_identity(tmp_path):
    from dataclasses import asdict
    from corrective_fusion.mechanism.spectral import SpectralConfig
    identity={'spectral_config':asdict(SpectralConfig())}
    def evaluate(box):return Evaluation(True,{'fraction':box['x'].square()})
    path=tmp_path/'resume.json'
    first=branch_and_bound({'x':I(0,1)},evaluate,{'fraction':.0005},SearchBudget(max_boxes=1),path,identity=identity)
    second=branch_and_bound({'x':I(0,1)},evaluate,{'fraction':.0005},SearchBudget(max_boxes=2),path,identity=identity)
    assert first['processed_boxes']==1 and second['processed_boxes']==2


def test_shared_test_set_propagates_both_frozen_coefficients():
    from corrective_fusion.mechanism.example import finite_model_fixture
    f=finite_model_fixture();idx=f['test_width_indices']
    obs=observations(f['test'][:,idx],f['reference'],f['training_variance'])
    decisions={'zero_hf':{'32_r4':{'weight':.25,'fraction_train':.1,'gain':1e-7}},
               'hf_calibrated':{'32_r4':{'weight':-.5,'fraction_train':.2,'gain':2e-7}}}
    model=IndependentJointModel(obs,f['labels'],f['parameters'][idx],f['test_widths'],'aspirin',registered_test_pivot(),frozen_branches=decisions)
    result=model.evaluate({k:I(v,v) for k,v in f['known_test_witness'].items()})
    assert result.feasible
    assert result.outputs['zero_hf|32_r4.gain']!=result.outputs['hf_calibrated|32_r4.gain']
    assert result.outputs['zero_hf|32_r4.H']==result.outputs['hf_calibrated|32_r4.H']


def test_witness_cpu_and_real_memory_budget_persist(tmp_path,monkeypatch):
    from corrective_fusion.mechanism import joint as module
    class Fake:
        domain={'x':I(0,1)};weak=[0];widths=[32];weights={}
        def evaluate(self,box):
            return Evaluation(True,{'32_r1.fraction_train':box['x'],'32_r4.fraction_train':box['x']})
    calls=[]
    def witness(*args,**kwargs):
        calls.append(1);return [],{'cpu_seconds':.125,'attempts':[],'accepted':0}
    monkeypatch.setattr(module,'feasible_witnesses',witness)
    joint=module.JointSystems({'aspirin':Fake(),'3bpa':Fake()});path=tmp_path/'joint.json'
    first=joint.solve(SearchBudget(max_boxes=1,max_seconds=5),path,{'config':(1,2)},witness_seconds=1)
    second=joint.solve(SearchBudget(max_boxes=2,max_seconds=5),path,{'config':(1,2)},witness_seconds=1)
    assert len(calls)==2
    assert sum(x['cpu_seconds'] for x in second['witness_search'].values())==.25
    assert second['cpu_seconds']>=.25 and second['processed_boxes']==2
    result=branch_and_bound({'x':I(0,1)},lambda b:Evaluation(True,{'f':b['x']}),{'f':.1},SearchBudget(max_memory_bytes=1))
    assert result['reason']=='memory_limit' and result['peak_memory_bytes']>1


def test_label_bundles_bind_geometry_origin_and_calibration_role(tmp_path):
    from corrective_fusion.mechanism.workflow import validate_label_identity
    bundle={'molecule':np.array('aspirin'),'training_energy_origin_ev':np.array(7.),
            'main_frame_ids':np.array([10,20,30,40]),'outer_frame_ids':np.array([50,60]),'split_seed':np.array(0)}
    values={'molecule':'aspirin','energy_origin_ev':7.,'main_frame_ids':bundle['main_frame_ids'],
            'sampling_design':'srswor','calibration_seed':0,
            'main_positions':np.array([1,3]),'calibration_frame_ids':np.array([20,40])}
    path=tmp_path/'labels.npz';np.savez(path,**values)
    with np.load(path,allow_pickle=False) as labels:validate_label_identity(labels,bundle,calibration=True)
    np.savez(path,**{**values,'main_frame_ids':np.array([20,10,30,40])})
    with np.load(path,allow_pickle=False) as labels:
        with pytest.raises(ValueError,match='主池几何顺序'):
            validate_label_identity(labels,bundle,calibration=True)
    np.savez(path,**{**values,'energy_origin_ev':8.})
    with np.load(path,allow_pickle=False) as labels:
        with pytest.raises(ValueError,match='能量原点'):
            validate_label_identity(labels,bundle,calibration=True)
