from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from corrective_fusion.cli import parser
from corrective_fusion.config import load_config, validate_physical_config
from corrective_fusion.molecules import MOLECULE_LABELS, molecule_id, molecule_label
from corrective_fusion.backends.prepare import MOLECULES, validate_frozen_identity
from corrective_fusion.physical.calibration import CalibrationData, Candidate
from corrective_fusion.physical.estimation import plan_sample_size
from corrective_fusion.physical.statistics import Interval
from corrective_fusion.physical_workflow import PhysicalWorkflow
from corrective_fusion.runtime import random_stream


@pytest.mark.parametrize("identity,label", list(MOLECULE_LABELS.items()))
def test_aliases_preserve_identity_and_cli_selection(identity, label):
    assert molecule_id(label) == molecule_id(identity.lower()) == identity
    assert molecule_label(identity) == label
    assert parser().parse_args(["prepare-physical", label, "--output", "unused", "--xtb", "unused"]).molecule == identity
    assert parser().parse_args(["physical", "configs/physical.json", "--molecule", label]).molecule == identity
    assert parser().parse_args(["train-flow", "configs/physical.json", "--molecule", label, "--output", "unused"]).molecule == identity
    _, key, rotor = MOLECULES[identity]
    domain = SimpleNamespace(record={"molecule": identity, "inchikey": key,
        "main_torsion_indices": rotor, "status": "frozen", "HF_permitted": True})
    validate_frozen_identity(label, domain)


def test_labels_match_current_SM_without_changing_stable_seed_numbers(monkeypatch, tmp_path):
    assert MOLECULE_LABELS == {"D0":"MDEA", "F1":"1,2-BDO", "F2":"MMEA", "F3":"MMP", "F4":"DEG"}
    import corrective_fusion.physical_workflow as module
    config = load_config(Path(__file__).resolve().parents[1] / "configs/example.json")
    class Store:
        costs = None
        def __init__(self, *args): pass
        def close(self): pass
    monkeypatch.setattr(module, "RunStore", Store)
    monkeypatch.setattr(module, "FrozenBase", lambda *args: None)
    monkeypatch.setattr(module, "QueryRunner", lambda *args, **kw: SimpleNamespace())
    flow = SimpleNamespace(artifact_identity=lambda: {})
    for identity,label in MOLECULE_LABELS.items():
        old = PhysicalWorkflow(config,tmp_path,identity,SimpleNamespace(),flow,[],None,None)
        new = PhysicalWorkflow(config,tmp_path,label,SimpleNamespace(),flow,[],None,None)
        assert old.molecule == new.molecule == identity
        assert old.code == new.code == (901 if identity == "D0" else int(identity[1]))
        np.testing.assert_array_equal(random_stream(0,old.code,0,"production").random(8),
                                      random_stream(0,new.code,0,"production").random(8))


def test_new_names_use_same_registered_planning_parameters():
    region=np.repeat([0,1],128)
    data=CalibrationData(np.zeros((256,1)),region,np.zeros(256),np.zeros(256),
        np.zeros(256),np.zeros((256,4)),np.arange(256))
    base=Candidate("base",np.empty(0),variant="base")
    for identity in ("F1","F2","F3","F4"):
        def plan(name):
            return plan_sample_size(base,data,None,[Interval(.5,.5)]*2,[Interval(.5,.5)]*2,
                molecule=name,calibration_log_ratio_radius=0.)
        assert plan(identity) == plan(molecule_label(identity))


def test_config_label_drift_rejected_and_panel_exports_labels():
    from test_panel_workflow import panel_fixture
    from corrective_fusion.panel_workflow import evaluate_panel
    config=load_config(Path(__file__).resolve().parents[1] / "configs/physical.json")
    validate_physical_config(config)
    for row in config["molecules"]: assert row["label"] == molecule_label(row["id"])
    bad=deepcopy(config);bad["molecules"][0]["label"]="MDEA"
    with pytest.raises(ValueError,match="简称"):
        validate_physical_config(bad)
    results,fixture,_=panel_fixture()
    output=evaluate_panel(results,fixture)
    assert output["molecule_labels"] == {key:MOLECULE_LABELS[key] for key in ("F1","F2","F3","F4")}
    assert output["point_summary"]["methods"]["ss"]["molecules"]["F2"]["molecule_label"] == "MMEA"
