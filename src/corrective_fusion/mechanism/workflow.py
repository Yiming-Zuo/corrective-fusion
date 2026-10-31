from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import numpy as np
from .data import ROOT_SEED

from .moments import observations, hf_calibration_uncentered, test_moments, endpoints, frozen_projection_outer
from .spectral import fit_spectral, point_moments, SpectralConfig
from .joint import FitJointModel, TestJointModel, JointSystems, PARAMETERS, WIDTHS
from .intervals import SearchBudget
from .pivot import registered_test_pivot


def json_value(value):
    if isinstance(value,dict):return {str(k):json_value(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_value(v) for v in value]
    if isinstance(value,np.ndarray):return json_value(value.tolist())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,float) and not np.isfinite(value):return 'Infinity' if value>0 else '-Infinity' if value<0 else 'NaN'
    return value


def write_result(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(json_value(value),ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)


def load_bundle(path,role,*,formal=True):
    path=Path(path)
    with np.load(path,allow_pickle=False) as data:bundle={k:data[k].copy() for k in data.files}
    required={'main_energies','outer_energies','widths','replica_ids','param_counts','seeds','role','molecule','training_energy_variance_ev2','main_frame_ids','outer_frame_ids','energy_unit','mature_replicas'}
    if not required<=set(bundle):raise ValueError(f'训练张量缺字段: {sorted(required-set(bundle))}')
    if str(bundle['role'])!=role or str(bundle['energy_unit'])!='eV':raise ValueError('训练角色或能量单位不一致')
    if formal and not bool(bundle['mature_replicas']):raise ValueError('正式机制输入禁止 smoke/profile 未收敛副本')
    values=bundle['main_energies'];m,c,n=values.shape
    if len(bundle['widths'])!=c or len(bundle['replica_ids'])!=m or bundle['seeds'].shape!=(m,2):raise ValueError('副本/宽度身份不匹配')
    if len(set(map(int,bundle['seeds'].ravel())))!=2*m:raise ValueError('角色内随机流碰撞')
    for part in ('main','outer'):
        ids=bundle[f'{part}_frame_ids']
        if len(np.unique(ids))!=len(ids) or len(ids)!=bundle[f'{part}_energies'].shape[-1]:raise ValueError('固定池几何ID重复或长度不符')
    if np.intersect1d(bundle['main_frame_ids'],bundle['outer_frame_ids']).size:raise ValueError('主池与外池几何ID交叉')
    system=str(bundle['molecule'])
    if system not in PARAMETERS:raise ValueError('正式机制仅 aspirin 与 3bpa')
    if formal:
        expected={'ref':(4,(128,)), 'fit':(12,WIDTHS), 'test':(32,(32,96,128) if system=='aspirin' else (32,64,96,128))}[role]
        if (m,tuple(map(int,bundle['widths'])))!=expected:raise ValueError(f'副本/容量配置与方法设置不一致: {expected}')
        expected_counts=[PARAMETERS[system][WIDTHS.index(int(w))] for w in bundle['widths']]
        if not np.array_equal(bundle['param_counts'],expected_counts):raise ValueError('实际 MACE 参数量与固定配置不一致')
        if n!={'aspirin':8192,'3bpa':1000}[system]:raise ValueError('固定主池规模不符')
    stat=path.stat();bundle['input_identity']={'path':str(path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'role':role}
    return bundle


def check_independence(*bundles):
    first=bundles[0];all_seeds=[]
    for bundle in bundles:
        for name in ('molecule','training_energy_origin_ev','training_energy_variance_ev2','main_frame_ids','outer_frame_ids'):
            if name in first and not np.array_equal(bundle[name],first[name]):raise ValueError(f'角色间 {name} 不一致')
        all_seeds.extend(map(int,bundle['seeds'].ravel()))
    if len(all_seeds)!=len(set(all_seeds)):raise ValueError('reference/fit/test 训练随机流重叠')


def fit_prediction(fit,reference,*,spectral_config=None):
    check_independence(fit,reference)
    obs=observations(fit['main_energies'],reference['main_energies'],float(fit['training_energy_variance_ev2']))
    spectral=fit_spectral(obs.deducted_gram,fit['param_counts'],spectral_config)
    widths=list(map(int,fit['widths']));s=widths.index(128);weak=(96,32,64) if str(fit['molecule'])=='3bpa' else (96,32)
    predictions={}
    for width in weak:
        w=widths.index(width);moment=point_moments(spectral,fit['param_counts'],obs.pair(s,w),s,w)
        if moment.get('status')!='conditional_point':continue
        for r in (1,4):
            key=f'{width}_r{r}';predictions[key]=endpoints(moment,r)
            predictions[key]['noise_ignored_weight']=-moment['A']/moment['D'] if moment['D']>0 else None
    return obs,spectral,predictions


def _restrict_frozen(predictions,outer,system):
    result={}
    for key,row in predictions.items():
        prefix=f'{system}:{key}';h=outer.get(f'{prefix}.H',[-np.inf,np.inf])
        updated=dict(row);updated['point_weight_before_certification']=row['weight']
        if h[0]<=0:
            updated['weight']=None;updated['gain']=None;updated['status']='unidentified_joint_denominator'
        for name in ('fraction_train','fraction_mean'):
            value=outer.get(f'{prefix}.{name}',[-np.inf,np.inf])
            updated[f'{name}_interval']=value
            if not np.isfinite(value).all():updated[name]=None
        result[key]=updated
    return result


def run_fit_stage(inputs,output_dir,pivot,*,budget=None,spectral_config=None,formal=True):

    validate_pivot(pivot,'fit',formal=formal)
    started=time.perf_counter();out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    target=out/'zero_hf_predictions.json'
    identities={};models={};points={};fits={};bundles={};obs_by={}
    for system,paths in inputs.items():
        fit=load_bundle(paths['fit'],'fit',formal=formal);ref=load_bundle(paths['reference'],'ref',formal=formal)
        if str(fit['molecule'])!=system:raise ValueError('输入体系标签不一致')
        obs,spectral,pred=fit_prediction(fit,ref,spectral_config=spectral_config)
        identities[system]={'fit':fit['input_identity'],'reference':ref['input_identity']}
        points[system]=pred;fits[system]=spectral;bundles[system]=(fit,ref);obs_by[system]=obs
        weak=(96,32,64) if system=='3bpa' else (96,32)
        models[system]=FitJointModel(obs,fit['param_counts'],fit['widths'],system,pivot,weak_widths=weak)
    _check_cross_system_seed_ids({system:[fit['seeds'],ref['seeds']] for system,(fit,ref) in bundles.items()})
    identity={'inputs':identities,'pivot':pivot,'spectral_config':asdict(spectral_config or SpectralConfig()),'stage':'zero_hf'}
    if target.exists():
        previous=json.loads(target.read_text())
        if previous['identity']!=json_value(identity):raise ValueError('已冻结预测输入冲突，禁止覆盖')
        if previous['status']=='complete':return previous
    joint=JointSystems(models).solve(budget,out/'fit_enclosure.json',identity,point_fits=fits,witness_seconds=60.)
    frozen={system:_restrict_frozen(points[system],joint['outer'],system) for system in models}
    result={'stage':'zero_hf_frozen','status':joint['status'],'identity':identity,'spectral_fits':fits,
            'predictions':frozen,'enclosure':joint,'fit_seed_ids':{s:b[0]['seeds'].tolist() for s,b in bundles.items()},
            'reference_seed_ids':{s:b[1]['seeds'].tolist() for s,b in bundles.items()},
            'elapsed_seconds':time.perf_counter()-started,'conditional_assumptions':'finite spectral window, radial-spherical noise, nonzero common residual',
            'demonstration':not formal}
    write_result(target,result);return json_value(result)


def run_calibration_stage(inputs,calibration_paths,zero_predictions,output_dir,pivot,*,budget=None,formal=True):

    started=time.perf_counter()
    prior=json.loads(Path(zero_predictions).read_text())
    if prior.get('stage')!='zero_hf_frozen':raise ValueError('必须先冻结零 HF 预测')
    validate_pivot(pivot,'fit',formal=formal)
    if formal and prior.get('demonstration',False):raise ValueError('正式校准不能使用演示预测')
    if pivot_identity(pivot)!=pivot_identity(prior['identity']['pivot']):raise ValueError('校准必须沿用冻结预测的同一 fit 枢轴')
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);target=out/'hf_calibrated_predictions.json'
    models={};points={};identities={}
    for system,paths in inputs.items():
        fit=load_bundle(paths['fit'],'fit',formal=formal);ref=load_bundle(paths['reference'],'ref',formal=formal);check_independence(fit,ref)
        if prior['identity']['inputs'][system]!={'fit':fit['input_identity'],'reference':ref['input_identity']}:raise ValueError('冻结后输入发生变化')
        obs=observations(fit['main_energies'],ref['main_energies'],float(fit['training_energy_variance_ev2']))
        calibration_path=Path(calibration_paths[system])
        with np.load(calibration_path,allow_pickle=False) as data:
            positions=data['main_positions'];labels=data['energy_ev']
            if formal:
                validate_label_identity(data,fit,calibration=True)
                required={'population_size','pi1','pi2'}
                if not required<=set(data.files):raise ValueError('正式 C 缺少有限总体抽样概率身份')
                N=obs.pool_size;n=len(positions)
                if int(data['population_size'])!=N or float(data['pi1'])!=n/N or float(data['pi2'])!=n*(n-1)/(N*(N-1)):
                    raise ValueError('C 的总体规模或包含概率与冻结池不一致')
        if formal and len(positions)!=256:raise ValueError('正式 C 必须为256')
        widths=list(map(int,fit['widths']));s=widths.index(128);weak=(96,32,64) if system=='3bpa' else (96,32)
        points[system]={}
        for width in weak:
            moment=hf_calibration_uncentered(fit['main_energies'],obs,positions,labels,s,widths.index(width))
            for r in (1,4):points[system][f'{width}_r{r}']=endpoints(moment,r)
        shift=fit['main_energies'][:,s].mean()
        models[system]=FitJointModel(obs,fit['param_counts'],widths,system,pivot,weak_widths=weak,
                                    calibration={'positions':positions,'labels':labels-shift},design_dimension=7)
        stat=calibration_path.stat();identities[system]={'path':str(calibration_path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    identity={'zero_predictions':str(Path(zero_predictions).resolve()),'zero_artifact':file_identity(zero_predictions),'zero_identity':prior['identity'],'calibration':identities,'stage':'hf_calibrated','pivot':pivot}
    if target.exists():
        previous=json.loads(target.read_text())
        if previous['identity']!=json_value(identity):raise ValueError('已有校准冻结输入冲突')
        if previous['status']=='complete':return previous
    remaining=_remaining_budget(budget,prior)
    joint=JointSystems(models).solve(remaining,out/'calibration_enclosure.json',identity,point_fits=prior.get('spectral_fits'),witness_seconds=60.)
    _cumulative_budget(joint,prior)
    frozen={system:_restrict_frozen(points[system],joint['outer'],system) for system in models}
    result={'stage':'hf_calibrated_frozen','status':joint['status'],'identity':identity,'predictions':frozen,'enclosure':joint,
            'fit_seed_ids':prior['fit_seed_ids'],'reference_seed_ids':prior['reference_seed_ids'],'demonstration':not formal,
            'elapsed_seconds':time.perf_counter()-started}
    write_result(target,result);return json_value(result)


def confirmation_gates(predictions,enclosure):
    outer=enclosure['outer'];results={};enclosure_status=enclosure['status']
    def interval(prefix,name):return list(map(float,outer.get(f'{prefix}.{name}',[-np.inf,np.inf])))
    def inequality(bounds,threshold):
        if bounds[1]<=threshold:return 'confirmed'
        if bounds[0]>threshold:return 'refuted'
        return 'undecided'
    for system,rows in predictions.items():
        results[system]={}
        for key,point in rows.items():
            prefix=f'{system}:{key}';fraction=interval(prefix,'fraction_error');regret=interval(prefix,'regret')
            gain=interval(prefix,'gain_gate');predicted_interval=list(map(float,point.get('fraction_train_interval',[-np.inf,np.inf])))
            absolute=[0. if fraction[0]<=0<=fraction[1] else min(abs(x) for x in fraction),max(abs(x) for x in fraction)]
            width=predicted_interval[1]-predicted_interval[0]
            evidence={'fraction_error':{'range':absolute,'threshold':.05,'status':inequality(absolute,.05)},
                      'regret':{'range':regret,'threshold':.02,'status':inequality(regret,.02)},
                      'gain_prediction':{'range':gain,'threshold':0.,'status':inequality(gain,0.)}}
            if system=='aspirin' and key=='32_r4':
                normalized=interval(prefix,'normalized_gain')
                evidence['nontrivial']={'range':normalized,'threshold':.05,
                    'status':'confirmed' if normalized[0]>=.05 else 'refuted' if normalized[1]<.05 else 'undecided'}
            available=point.get('weight') is not None and point.get('fraction_train') is not None
            gates={name:value['status']=='confirmed' for name,value in evidence.items()}
            gates['prediction_width']=width<=.20
            refuted=[name for name,value in evidence.items() if value['status']=='refuted']
            if enclosure_status=='model_incompatible':status='model_incompatible'
            elif enclosure_status!='complete':status=enclosure_status
            elif refuted:status='refuted'
            elif not available:status='unidentified'
            elif width>.20:status='precision_not_met'
            elif all(gates.values()):status='confirmed'
            else:status='undecided'
            results[system][key]={'status':status,'gates':gates,'evidence':evidence,
                'certified_refuted_gates':refuted,'bounds':{'fraction_error':absolute[1],'regret':regret[1],
                    'gain_gate':gain[1],'prediction_width':width},
                'role':'primary' if key.split('_')[0] in ('96','32') else 'boundary_auxiliary',
                'regime_set':regimes_from_bounds(interval(prefix,'B'),interval(prefix,'B_minus_H'),interval(prefix,'H'))}
    bh64=interval('3bpa:64_r1','B_minus_H');bh96=interval('3bpa:96_r1','B_minus_H')
    passes=bh64[1]<0 and bh96[0]>0
    refuted=bh64[0]>=0 or bh96[1]<=0
    status=('confirmed' if passes else 'refuted' if refuted else 'undecided') if enclosure_status=='complete' else enclosure_status
    results['prespecified_boundary']={'confirmed':status=='confirmed','status':status,'ranges':{'64':bh64,'96':bh96},
         'condition':'3bpa r=1: B64-H64<0 and B96-H96>0','continuous_root_located':False}
    return results


def regimes_from_bounds(b,bminus,h):
    b=list(map(float,b));bminus=list(map(float,bminus));h=list(map(float,h))
    if h[0]<=0:return ['unidentified']
    result=[]
    if b[0]<0:result.append('forward')
    if b[0]<=0<=b[1]:result.append('zero')
    if b[1]>0 and bminus[0]<0:result.append('shrinkage')
    if bminus[0]<=0<=bminus[1]:result.append('weak_endpoint')
    if bminus[1]>0:result.append('reverse_extrapolation')
    return result


def run_confirmation_stage(inputs,frozen_path,output_dir,*,budget=None,formal=True,pivot=None):

    started=time.perf_counter()
    prior=json.loads(Path(frozen_path).read_text())
    if prior.get('stage') not in ('zero_hf_frozen','hf_calibrated_frozen'):raise ValueError('确认前必须有冻结预测')
    pivot=pivot or registered_test_pivot()
    validate_pivot(pivot,'test',formal=formal)
    if formal and prior.get('demonstration',False):raise ValueError('正式确认不能使用演示预测')
    zero_identity=original_zero_identity(prior)
    validate_pivot(zero_identity['pivot'],'fit',formal=formal)
    models={};point_checks={};identities={};outer_diagnostics={};seed_groups={}
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    for system,paths in inputs.items():
        test=load_bundle(paths['test'],'test',formal=formal);ref=load_bundle(paths['reference'],'ref',formal=formal);check_independence(test,ref)
        if any(int(x) in {int(y) for pair in prior['fit_seed_ids'][system] for y in pair} for x in test['seeds'].ravel()):raise ValueError('test 副本与已冻结fit重叠')
        if ref['seeds'].tolist()!=prior['reference_seed_ids'][system]:raise ValueError('确认时参考组发生变化')
        if ref['input_identity']!=zero_identity['inputs'][system]['reference']:raise ValueError('确认时独立参考文件身份/冻结 Q 发生变化')
        seed_groups[system]=[test['seeds'],ref['seeds'],np.asarray(prior['fit_seed_ids'][system])]
        with np.load(paths['labels'],allow_pickle=False) as labels:
            if formal:validate_label_identity(labels,test,calibration=False)
            hf=labels['main_energy_ev'].copy();outer_hf=labels['outer_energy_ev'].copy()
        obs=observations(test['main_energies'],ref['main_energies'],float(test['training_energy_variance_ev2']))
        widths=list(map(int,test['widths']));s=widths.index(128);weak=(96,32,64) if system=='3bpa' else (96,32)
        frozen={key:row for key,row in prior['predictions'][system].items() if row['weight'] is not None}
        models[system]=TestJointModel(obs,hf,test['param_counts'],widths,system,pivot,frozen=frozen,weak_widths=weak)
        point_checks[system]={};outer_diagnostics[system]={}
        for width in weak:
            moment=test_moments(obs,hf,s,widths.index(width))
            for r in (1,4):
                key=f'{width}_r{r}';weight=frozen[key]['weight'] if key in frozen else None
                point_checks[system][key]=endpoints(moment,r,weight)
                if weight is None:
                    point_checks[system][key]['gain']=None;point_checks[system][key]['regret']=None;point_checks[system][key]['weight']=None
                    point_checks[system][key]['status']='no_frozen_coefficient'
                else:
                    outer_diagnostics[system][key]=frozen_projection_outer(test['main_energies'],test['outer_energies'],ref['main_energies'],ref['outer_energies'],hf,outer_hf,s,widths.index(width),weight,r)
        label_path=Path(paths['labels']);stat=label_path.stat()
        identities[system]={'test':test['input_identity'],'reference':ref['input_identity'],
                            'labels':{'path':str(label_path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}}
    _check_cross_system_seed_ids(seed_groups)
    identity={'frozen':str(Path(frozen_path).resolve()),'frozen_artifact':file_identity(frozen_path),'frozen_identity':prior['identity'],'inputs':identities,'pivot':pivot,'stage':'independent_confirmation'}
    remaining=_remaining_budget(budget,prior)
    joint=JointSystems(models).solve(remaining,out/'test_enclosure.json',identity,witness_seconds=60.)
    _cumulative_budget(joint,prior)
    result={'stage':'independent_confirmation','status':joint['status'],'identity':identity,'point_diagnostics':point_checks,'outer_pool_diagnostics':outer_diagnostics,
            'gates':confirmation_gates(prior['predictions'],joint),'enclosure':joint,'demonstration':not formal,
            'oracle_weights_deployable':False,'test_spectral_equation_imposed':False,'elapsed_seconds':time.perf_counter()-started}
    write_result(out/'confirmation.json',result);return json_value(result)


def _remaining_budget(budget,prior):
    from dataclasses import replace
    budget=budget or SearchBudget();previous=prior.get('enclosure',{})
    boxes=previous.get('cumulative_processed_boxes',previous.get('processed_boxes',0))
    seconds=previous.get('cumulative_cpu_seconds',previous.get('cpu_seconds',0.))
    return replace(budget,max_boxes=max(0,budget.max_boxes-boxes),max_seconds=max(0.,budget.max_seconds-seconds))


def _cumulative_budget(joint,prior):
    old=prior.get('enclosure',{})
    joint['cumulative_processed_boxes']=joint['processed_boxes']+old.get('cumulative_processed_boxes',old.get('processed_boxes',0))
    joint['cumulative_cpu_seconds']=joint['cpu_seconds']+old.get('cumulative_cpu_seconds',old.get('cpu_seconds',0.))


def _check_cross_system_seed_ids(groups):
    used=set()
    for system,arrays in groups.items():
        current={int(x) for a in arrays for x in np.asarray(a).ravel()}
        if used&current:raise ValueError('两体系训练随机流重叠，不适用独立联合枢轴')
        used.update(current)


def validate_pivot(pivot,kind,*,formal=True):
    if pivot.get('kind')!=kind or pivot.get('status')!='complete':raise ValueError(f'需要完成的 {kind} 枢轴')
    if not formal:return
    count=pivot.get('count',pivot.get('replicates'))
    expected_m,expected_k,expected_directions=(12,[6,6],1) if kind=='fit' else (32,[4,5],2)
    if (pivot.get('demonstration',False) or count!=19999 or pivot.get('order')!=19945 or
        pivot.get('m')!=expected_m or pivot.get('dimension')!=512 or pivot.get('innovations')!=expected_k or
        pivot.get('directions')!=expected_directions or not 0<pivot.get('rank_tail',1)<=55/20000):
        raise ValueError('正式推断不能使用演示/不同计数或维度的枢轴')
    critical=float(pivot.get('critical_upper',float('nan')));raw=float(pivot.get('critical_fp64',float('nan')))
    error=float(pivot.get('roundoff_bound',float('nan')))
    if not np.isfinite([critical,raw,error]).all() or raw<=0 or error<0 or critical<raw+error:
        raise ValueError('枢轴临界值缺少有效向上舍入界')


def pivot_identity(pivot):
    return {key:pivot.get(key) for key in ('kind','seed','m','dimension','innovations','directions',
        'critical_upper','critical_fp64','roundoff_bound','rank_tail','calibration_rng')} | {
        'count':pivot.get('count',pivot.get('replicates')),'order':pivot.get('order')}


def original_zero_identity(frozen):
    identity=frozen['identity']
    return identity['zero_identity'] if frozen['stage']=='hf_calibrated_frozen' else identity


def validate_label_identity(labels,bundle,*,calibration):
    required={'molecule','energy_origin_ev','main_frame_ids','sampling_design','calibration_seed'}
    required |= {'calibration_frame_ids','main_positions'} if calibration else {'outer_frame_ids','calibration_positions'}
    if not required<=set(labels.files):raise ValueError(f'标签包缺少冻结身份: {sorted(required-set(labels.files))}')
    if str(labels['molecule'])!=str(bundle['molecule']) or float(labels['energy_origin_ev'])!=float(bundle['training_energy_origin_ev']):
        raise ValueError('标签分子或能量原点与训练张量不一致')
    if not np.array_equal(labels['main_frame_ids'],bundle['main_frame_ids']):raise ValueError('标签主池几何顺序与冻结池不符')
    if str(labels['sampling_design'])!='srswor' or int(labels['calibration_seed'])!=int(bundle.get('split_seed',ROOT_SEED)):raise ValueError('C 的冻结抽样设计或种子不符')
    if calibration:
        positions=labels['main_positions']
        if np.any(positions<0) or np.any(positions>=len(bundle['main_frame_ids'])) or len(np.unique(positions))!=len(positions):raise ValueError('C 索引无效')
        if not np.array_equal(labels['calibration_frame_ids'],bundle['main_frame_ids'][positions]):raise ValueError('C 标签几何身份与位置不符')
    elif not np.array_equal(labels['outer_frame_ids'],bundle['outer_frame_ids']):raise ValueError('标签外池几何顺序与冻结池不符')


def file_identity(path):
    path=Path(path);stat=path.stat()
    return {'path':str(path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}


def run_confirmation_branches(inputs,frozen_paths,output_dir,*,budget=None,formal=True,pivot=None):

    started=time.perf_counter()
    if set(frozen_paths)!={'zero_hf','hf_calibrated'}:raise ValueError('必须同时指定两个冻结预测分支')
    priors={name:json.loads(Path(path).read_text()) for name,path in frozen_paths.items()}
    zero,cal=priors['zero_hf'],priors['hf_calibrated']
    if zero.get('stage')!='zero_hf_frozen' or cal.get('stage')!='hf_calibrated_frozen':raise ValueError('冻结预测阶段不匹配')
    if cal['identity']['zero_identity']!=zero['identity']:raise ValueError('两个预测分支不共享同一次零 HF 冻结')
    if cal['identity'].get('zero_artifact')!=file_identity(frozen_paths['zero_hf']):raise ValueError('C 揭示后零 HF 冻结文件发生变化')
    pivot=pivot or registered_test_pivot();validate_pivot(pivot,'test',formal=formal)
    validate_pivot(zero['identity']['pivot'],'fit',formal=formal)
    if pivot_identity(cal['identity']['pivot'])!=pivot_identity(zero['identity']['pivot']):raise ValueError('两个分支的 fit 枢轴不同')
    if formal and any(prior.get('demonstration',False) for prior in priors.values()):raise ValueError('演示预测不能进入正式确认')
    for field in ('fit_seed_ids','reference_seed_ids'):
        if zero[field]!=cal[field]:raise ValueError('分支间训练副本身份不一致')
    models={};identities={};seed_groups={};point_checks={b:{} for b in priors};outer_checks={b:{} for b in priors}
    for system,paths in inputs.items():
        test=load_bundle(paths['test'],'test',formal=formal);ref=load_bundle(paths['reference'],'ref',formal=formal)
        check_independence(test,ref)
        if ref['input_identity']!=zero['identity']['inputs'][system]['reference']:raise ValueError('确认参考文件不是冻结 Q 的原输入')
        if ref['seeds'].tolist()!=zero['reference_seed_ids'][system]:raise ValueError('确认参考随机流已变化')
        fit_seeds=np.asarray(zero['fit_seed_ids'][system]);seed_groups[system]=[test['seeds'],ref['seeds'],fit_seeds]
        if set(map(int,test['seeds'].ravel()))&set(map(int,fit_seeds.ravel())):raise ValueError('test 与 fit 副本重叠')
        with np.load(paths['labels'],allow_pickle=False) as labels:
            if formal:validate_label_identity(labels,test,calibration=False)
            hf=labels['main_energy_ev'].copy();hf_outer=labels['outer_energy_ev'].copy()
        obs=observations(test['main_energies'],ref['main_energies'],float(test['training_energy_variance_ev2']))
        widths=list(map(int,test['widths']));strong=widths.index(128);weak=(96,32,64) if system=='3bpa' else (96,32)
        decisions={branch:{key:row for key,row in prior['predictions'][system].items() if row.get('weight') is not None} for branch,prior in priors.items()}
        models[system]=TestJointModel(obs,hf,test['param_counts'],widths,system,pivot,frozen_branches=decisions,weak_widths=weak)
        for branch in priors:
            point_checks[branch][system]={};outer_checks[branch][system]={}
            for width in weak:
                moment=test_moments(obs,hf,strong,widths.index(width))
                for r in (1,4):
                    key=f'{width}_r{r}';weight=decisions[branch].get(key,{}).get('weight')
                    row=endpoints(moment,r,weight)
                    if weight is None:row.update(weight=None,gain=None,regret=None,status='no_frozen_coefficient')
                    else:outer_checks[branch][system][key]=frozen_projection_outer(test['main_energies'],test['outer_energies'],ref['main_energies'],ref['outer_energies'],hf,hf_outer,strong,widths.index(width),weight,r)
                    point_checks[branch][system][key]=row
        identities[system]={'test':test['input_identity'],'reference':ref['input_identity'],'labels':file_identity(paths['labels'])}
    _check_cross_system_seed_ids(seed_groups)
    identity={'stage':'joint_independent_confirmation','inputs':identities,'pivot':pivot,
              'frozen':{branch:{'artifact':file_identity(path),'identity':priors[branch]['identity']} for branch,path in frozen_paths.items()}}
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    joint=JointSystems(models).solve(_remaining_budget(budget,cal),out/'test_enclosure.json',identity,witness_seconds=60.)
    _cumulative_budget(joint,cal)
    branches={}
    for branch,prior in priors.items():
        outer={}
        for key,value in joint['outer'].items():
            system,field=key.split(':',1)
            if field.startswith(branch+'|'):outer[f'{system}:{field[len(branch)+1:]}']=value
        branches[branch]={'status':joint['status'],'gates':confirmation_gates(prior['predictions'],{'status':joint['status'],'outer':outer}),
                          'point_diagnostics':point_checks[branch],'outer_pool_diagnostics':outer_checks[branch]}
    result={'stage':'joint_independent_confirmation','status':joint['status'],'identity':identity,'branches':branches,
            'enclosure':joint,'shared_test_event':True,'test_spectral_equation_imposed':False,'demonstration':not formal,
            'elapsed_seconds':time.perf_counter()-started}
    write_result(out/'confirmation.json',result);return json_value(result)
