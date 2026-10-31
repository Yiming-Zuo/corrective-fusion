from __future__ import annotations

import math
from collections.abc import Mapping

from .data import WIDTHS,ROOT_SEED
from .joint import PARAMETERS
from .pivot import TEST_SEED,TEST_CRITICAL_UPPER
from .spectral import SpectralConfig

SPECTRAL={
    'nu':[.1,1.9],'gamma':[.1,4.],'starts_nu':[.3,.9,1.5],
    'starts_gamma':[.3,1.,2.5],'max_nfev':1000,'tolerance':1e-11,
}
CONDITIONS={
    'noise_dimension':512,'radial_squared_range':[.96,1.04],
    'common_error_coefficient':.005,'perpendicular_error_squared_factor':.002475,
}
INFERENCE={
    'fit_pivot_replicates':19999,'fit_pivot_order':19945,
    'test_pivot_threshold':TEST_CRITICAL_UPPER,'test_pivot_seed':TEST_SEED,
    'fraction_tolerance':.0005,'regret_tolerance':.0002,'gain_tolerance':.0001,
    'width_inflation':.002,
}
COMMON_FIELDS={'schema','mode','root','molecule','data_dir','training_dir','data','widths',
               'train','root_seed','project_root','config_file'}
FORMAL_FIELDS={'parameter_counts','fit_replicas','reference_replicas','test_replicas','test_widths',
               'deployment_averages','main_pool','external_pool','calibration_size','conditions',
               'spectral','inference','conditional_aspirin'}


def mismatch(message):
    raise ValueError(f'config_mismatch: {message}')


def exact(mapping,key,value,scope):
    if key not in mapping or mapping[key]!=value:mismatch(f'{scope}.{key} 必须为 {value!r}')


def exact_mapping(mapping,expected,scope,extra=()):
    if not isinstance(mapping,Mapping):mismatch(f'{scope} 必须为对象')
    unknown=set(mapping)-set(expected)-set(extra)
    if unknown:mismatch(f'{scope} 包含未支持字段 {sorted(unknown)}')
    for key,value in expected.items():exact(mapping,key,value,scope)


def spectral_config_from_dict(spec):

    exact_mapping(spec,SPECTRAL,'spectral')
    return SpectralConfig(nu_bounds=tuple(spec['nu']),gamma_bounds=tuple(spec['gamma']),
        starts=tuple((nu,gamma) for nu in spec['starts_nu'] for gamma in spec['starts_gamma']),
        max_nfev=spec['max_nfev'],tolerance=spec['tolerance'],quadrature_tolerance=1e-7)


def validate_mechanism_config(config,*,for_inference=False):
    if not isinstance(config,Mapping):mismatch('机制配置必须为对象')
    molecule=config.get('molecule')
    if molecule not in ('ethanol','aspirin','3bpa'):mismatch('未知机制体系')
    formal=molecule!='ethanol'
    unknown=set(config)-COMMON_FIELDS-(FORMAL_FIELDS if formal else set())
    if unknown:mismatch(f'未支持的机制字段 {sorted(unknown)}')
    exact(config,'schema',1,'mechanism')
    seed=config.get('root_seed')
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
        mismatch('root_seed 须为非负32位整数')
    exact(config,'mode','paper' if formal else 'development','mechanism')
    exact(config,'widths',list(WIDTHS),'mechanism')
    for name in ('data_dir','training_dir'):
        if not isinstance(config.get(name),str) or not config[name]:mismatch(f'{name} 必须为显式路径')
    data=config.get('data');expected={'train','test'} if molecule=='3bpa' else {'rmd17'}
    if not isinstance(data,Mapping) or set(data)!=expected or any(not isinstance(v,str) or not v for v in data.values()):
        mismatch(f'{molecule}.data 需要显式路径字段 {sorted(expected)}')
    train=config.get('train',{})
    required={'dtype':'float64','epochs':3000}
    if formal:required['extend_epochs']=6000
    exact_mapping(train,required,'train',extra={'device','num_threads'})
    if train.get('device') not in ('cpu','cuda'):mismatch('train.device 只支持 cpu/cuda；多卡使用 CUDA_VISIBLE_DEVICES')
    threads=train.get('num_threads')
    if isinstance(threads,bool) or not isinstance(threads,int) or not 1<=threads<=2:mismatch('每训练进程CPU线程须在1至2之间')
    if not formal:
        if for_inference:mismatch('ethanol 开发副本不进入两体系正式确认')
        return config
    expected_fields={
        'parameter_counts':list(PARAMETERS[molecule]),'fit_replicas':12,'reference_replicas':4,
        'test_replicas':32,'test_widths':[32,96,128] if molecule=='aspirin' else [32,64,96,128],
        'deployment_averages':[1,4],'main_pool':8192 if molecule=='aspirin' else 1000,
        'external_pool':8192 if molecule=='aspirin' else 'all_remaining','calibration_size':256,
    }
    for key,value in expected_fields.items():exact(config,key,value,'mechanism')
    condition=config.get('conditional_aspirin')
    if not isinstance(condition,bool):mismatch('conditional_aspirin 必须明确为布尔值')
    if condition and (for_inference or molecule!='aspirin'):
        mismatch('aspirin 48/64 补组不适用于当前联合推断配置')
    exact_mapping(config.get('conditions'),CONDITIONS,'conditions')
    spectral_config_from_dict(config.get('spectral'))
    inference=config.get('inference')
    exact_mapping(inference,INFERENCE,'inference',extra={'fit_pivot_seed','max_boxes','max_memory_bytes','max_core_hours'})
    seed=inference.get('fit_pivot_seed')
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**128:mismatch('fit_pivot_seed 必须为一次固定的128位整数种子')
    for key,upper in (('max_boxes',2**20),('max_memory_bytes',8*1024**3)):
        value=inference.get(key)
        lower=0 if key=='max_boxes' else 1
        if isinstance(value,bool) or not isinstance(value,int) or not lower<=value<=upper:mismatch(f'inference.{key} 超出资源上限')
    hours=inference.get('max_core_hours')
    if isinstance(hours,bool) or not isinstance(hours,(int,float)) or not math.isfinite(hours) or not 0<=hours<=48:
        mismatch('inference.max_core_hours 须在0至48之间')
    return config


def validate_joint_mechanism_configs(configs):
    if not isinstance(configs,Mapping) or set(configs)!={'aspirin','3bpa'}:mismatch('联合推断需要 aspirin 与 3bpa 两个配置')
    for name,config in configs.items():
        if config.get('molecule')!=name:mismatch('配置体系键与 molecule 不一致')
        validate_mechanism_config(config,for_inference=True)
    first,second=configs['aspirin'],configs['3bpa']
    for field in ('inference','spectral','conditions','root_seed','deployment_averages'):
        if first[field]!=second[field]:mismatch(f'两体系的 {field} 必须一致并消费同一推断合同')
    return configs
