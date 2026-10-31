import json
from pathlib import Path

import pytest

from corrective_fusion import cli
from corrective_fusion.config import load_config

PROJECT=Path(__file__).resolve().parents[1]


def test_doctor_reports_missing_inputs_without_running_jobs(tmp_path,capsys):
    config=tmp_path/'mechanism.json'
    payload=load_config(PROJECT/'configs/aspirin.json')
    payload.update(root='.',data={'rmd17':'missing.npz'})
    config.write_text(json.dumps(payload))
    cli.main(['doctor',str(config)])
    result=json.loads(capsys.readouterr().out)
    assert result['status']=='inputs_missing'
    assert result['missing'][0]['path']==str(tmp_path/'missing.npz')
    assert not (tmp_path/'runs').exists()


def test_prepare_fails_on_missing_raw_file_not_a_success(tmp_path,capsys):
    config=load_config(PROJECT/'configs/aspirin.json')
    config.update(root='.',data_dir='prepared',data={'rmd17':'missing.npz'})
    path=tmp_path/'mechanism.json';path.write_text(json.dumps(config))
    with pytest.raises(SystemExit) as error:
        cli.main(['prepare-mechanism',str(path)])
    assert error.value.code==1
    result=json.loads(capsys.readouterr().out)
    assert result['status']=='failed' and result['error']=='FileNotFoundError'
    assert not (tmp_path/'prepared/sealed_labels.npz').exists()


def test_default_jobs_preserve_pairing_and_untriggered_aspirin_reserve(capsys):
    cli.main(['training-jobs',str(PROJECT/'configs/aspirin.json')])
    result=json.loads(capsys.readouterr().out)
    assert result['count']==160
    test_jobs=[row for row in result['jobs'] if row['role']=='test']
    assert {row['width'] for row in test_jobs}=={32,96,128}
    assert len({row['replica'] for row in test_jobs})==32
    assert not any(row['conditional'] for row in result['jobs'])
    for replica in range(32):
        paired=[row for row in test_jobs if row['replica']==replica]
        assert len({(row['init_seed'],row['data_seed']) for row in paired})==1


@pytest.mark.parametrize('molecule', ['ethanol', 'aspirin', '3bpa'])
@pytest.mark.parametrize('boundary', ['negative', 'negative_count', 'upper'])
def test_train_rejects_invalid_job_index_before_training(molecule,boundary,monkeypatch,capsys):
    import corrective_fusion.mechanism.training as training

    config = str(PROJECT / f'configs/{molecule}.json')
    cli.main(['training-jobs', config])
    count = json.loads(capsys.readouterr().out)['count']
    index = {'negative': -1, 'negative_count': -count, 'upper': count}[boundary]
    calls = []
    monkeypatch.setattr(training, 'train', lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(SystemExit) as error:
        cli.main(['train-mechanism', config, '--job-index', str(index)])

    result = json.loads(capsys.readouterr().out)
    assert error.value.code == 1
    assert result['status'] == 'failed' and result['error'] == 'ValueError'
    assert '--job-index' in result['message']
    assert f'0 至 {count - 1}' in result['message']
    assert str(index) in result['message']
    assert calls == []


@pytest.mark.parametrize('molecule', ['ethanol', 'aspirin', '3bpa'])
@pytest.mark.parametrize('selection', ['first', 'last', 'all'])
def test_train_preserves_valid_job_selection(molecule,selection,monkeypatch,capsys):
    import corrective_fusion.mechanism.training as training

    config = str(PROJECT / f'configs/{molecule}.json')
    cli.main(['training-jobs', config])
    jobs = json.loads(capsys.readouterr().out)['jobs']
    if selection == 'all':
        arguments, expected = ['--all'], jobs
    else:
        index = 0 if selection == 'first' else len(jobs) - 1
        arguments, expected = ['--job-index', str(index)], [jobs[index]]
    calls = []
    fields = ('molecule', 'role', 'replica', 'width')

    def train(settings,path,*,resume):
        calls.append({key: settings[key] for key in fields})
        return {'status': 'selected'}

    monkeypatch.setattr(training, 'train', train)
    cli.main(['train-mechanism', config, *arguments])

    assert calls == [{key: job[key] for key in fields} for job in expected]
    assert json.loads(capsys.readouterr().out) == [{'status': 'selected'}] * len(expected)


def test_confirm_uses_one_test_event_for_two_frozen_branches(tmp_path,monkeypatch,capsys):
    import corrective_fusion.mechanism as mechanism
    root=tmp_path/'joint';root.mkdir();(root/'fit-pivot.json').write_text('{}')
    calls=[]
    def confirm(inputs,frozen_paths,output_dir,*,budget):
        calls.append((inputs,frozen_paths,output_dir,budget))
        return {'status':'resource_limit','shared_test_event':True,'branches':{'zero_hf':{},'hf_calibrated':{}}}
    monkeypatch.setattr(mechanism,'run_confirmation_branches',confirm)
    argv=['mechanism-confirm','--config',str(PROJECT/'configs/aspirin.json'),
          str(PROJECT/'configs/3bpa.json'),'--output',str(root)]
    cli.main(argv)
    result=json.loads(capsys.readouterr().out)
    assert result['status']=='resource_limit' and result['shared_test_event']
    assert len(calls)==1
    inputs,frozen,out,budget=calls[0]
    assert set(frozen)=={'zero_hf','hf_calibrated'} and out==root/'confirmation'
    assert all(set(value)=={'test','reference','labels'} for value in inputs.values())
    assert frozen['zero_hf']==root/'fit/zero_hf_predictions.json'
    assert frozen['hf_calibrated']==root/'calibration/hf_calibrated_predictions.json'
    assert budget.max_boxes==2**20 and budget.max_seconds==48*3600


@pytest.mark.parametrize('field,value',[
    ('root_seed',-1),('calibration_size',128),('fit_replicas',16),
    ('widths',[32,48,64,96,256]),('conditions.noise_dimension',256),
    ('spectral.nu',[.05,1.95]),('train.learning_rate',.02),
])
def test_unsupported_mechanism_config_changes_are_not_silently_ignored(field,value):
    from corrective_fusion.mechanism.config import validate_mechanism_config
    config=load_config(PROJECT/'configs/aspirin.json')
    pieces=field.split('.');target=config
    for part in pieces[:-1]:target=target[part]
    target[pieces[-1]]=value
    with pytest.raises(ValueError,match='config_mismatch'):
        validate_mechanism_config(config)


def test_joint_config_requires_one_pivot_and_explicit_spectral_contract():
    from corrective_fusion.mechanism.config import validate_joint_mechanism_configs,spectral_config_from_dict
    configs={name:load_config(PROJECT/f'configs/{name}.json') for name in ('aspirin','3bpa')}
    validate_joint_mechanism_configs(configs)
    spectral=spectral_config_from_dict(configs['aspirin']['spectral'])
    assert spectral.nu_bounds==(.1,1.9) and spectral.gamma_bounds==(.1,4)
    assert len(spectral.starts)==9 and spectral.max_nfev==1000 and spectral.quadrature_tolerance==1e-7
    configs['3bpa']['inference']['fit_pivot_seed'] ^= 1
    with pytest.raises(ValueError,match='两体系的 inference'):
        validate_joint_mechanism_configs(configs)


def test_conditional_aspirin_jobs_do_not_claim_expanded_confirmation():
    from corrective_fusion.mechanism.config import validate_mechanism_config
    config=load_config(PROJECT/'configs/aspirin.json');config['conditional_aspirin']=True
    validate_mechanism_config(config,for_inference=False)
    with pytest.raises(ValueError,match='不适用于当前联合推断配置'):
        validate_mechanism_config(config,for_inference=True)


def test_certify_constants_then_summarize_public_commands(tmp_path):

    import subprocess
    import sys
    from copy import deepcopy
    from test_constant_panel_integration import raw_constant_result_fixture
    from test_panel_workflow import panel_fixture

    _, _, molecular, _ = raw_constant_result_fixture(tmp_path)
    config = load_config(PROJECT / 'configs/physical.json')
    config['root'] = str(tmp_path)
    manifest_path = tmp_path / 'interface-run/run.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['config']['config']['physical']['n_star_menu'] = config['physical']['n_star_menu']
    manifest_path.write_text(json.dumps(manifest))

    result_path = tmp_path / 'cli-constant-result.json'
    command = [sys.executable, '-m', 'corrective_fusion', 'certify-constants',
               '--run-dir', str(tmp_path / 'interface-run'),
               '--partition', str(tmp_path / 'primitive.json'), '--method', 'mv',
               '--output', str(result_path)]
    computed = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, check=True)
    assert json.loads(computed.stdout)['schema'] == 'corrective_fusion.constant-effect.result.v2'

    results, _, certificates = panel_fixture()
    results['F1']['reference']['input_identity'] = molecular['reference']['input_identity']
    certificates['input_bindings']['F1'] = molecular['reference']['input_identity']
    for group, actual in zip(results['F1']['groups'], molecular['groups']):
        group['candidates'] = deepcopy(actual['candidates'])
        group['decision'] = deepcopy(actual['decision'])
        group['production_constants'] = deepcopy(actual['production_constants'])
        for batch in group['production']:
            for method, decision in (('ss', 'baseline'), ('mv', 'multiview')):
                chosen = group['decision'][decision]
                candidate = group['candidates'][chosen]
                row = batch['methods'][method]
                row.update(candidate=chosen, quota_k=candidate['k'], n_star=candidate['n_star'])
                row['endpoints']['equal_precision']['n'] = candidate['n_star']
    certificates['constant_effect'] = {'F1': {'mv': {'equal_budget': result_path.name}}}
    for name, value in (('config.json', config), ('panel.json', results), ('certificates.json', certificates)):
        (tmp_path / name).write_text(json.dumps(value))
    output = tmp_path / 'panel-inference.json'
    summarized = subprocess.run([sys.executable, '-m', 'corrective_fusion', 'summarize', str(tmp_path / 'config.json'),
        '--input', str(tmp_path / 'panel.json'), '--certificates', str(tmp_path / 'certificates.json'),
        '--output', str(output)], cwd=PROJECT, capture_output=True, text=True, check=True)
    panel = json.loads(summarized.stdout)
    assert panel == json.loads(output.read_text())
    gate = panel['gates']['constant_variance_by_endpoint']['equal_budget']['F1']['mv']
    assert gate['raw_input_binding_verified'] and not gate['kernel_recomputed']
    assert gate['reason'] == 'primitive_partition_does_not_separate_positive_V0'
    assert panel['gates']['constant_variance']['F1']['mv']['status'] == 'undecided'
    assert panel['gates']['equal_precision_cost']['status'] == 'undecided'
