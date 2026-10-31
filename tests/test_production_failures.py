import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from corrective_fusion.backends.psi4 import HFCalculationError
from corrective_fusion.config import load_config
from corrective_fusion.examples import AnalyticSystem
from corrective_fusion.physical.calibration import Candidate
from corrective_fusion.physical_workflow import PhysicalWorkflow
from corrective_fusion.runtime import atomic_json


class UniformBase:
    def __init__(self, flow, domain):
        self.domain, self.dimension = domain, domain.dimension
        self.lower, self.upper = domain.lower, domain.upper
        self.log_volume = float(np.log(self.upper - self.lower).sum())

    def sample_pre(self, n, rng):
        return self.lower + (self.upper - self.lower) * rng.random((n, self.dimension))

    def log_pre(self, y):
        return np.full(len(y), -self.log_volume)


class PointFailureOracle:
    def __init__(self, system, failure_index=None):
        self.system, self.failure_index = system, failure_index
        self.config = SimpleNamespace(workers=1)

    def evaluate_with_cost(self, xyz, query_ids):
        values = self.system.hf.evaluate(xyz)
        rows = []
        for i, (identifier, value) in enumerate(zip(query_ids, values)):
            failed = i == self.failure_index
            rows.append({"query_id": identifier, "status": "failed" if failed else "completed",
                         "energy_kcal_mol": None if failed else float(value), "wall_seconds": 0.001,
                         "attempts": [{"attempt": 0, "status": "failed" if failed else "completed", "wall_seconds": 0.001}]})
        report = {"queries": rows, "batch_wall_seconds": 0.001 * len(rows),
                  "purpose": "controlled_failure_fixture"}
        if self.failure_index is not None and self.failure_index < len(rows):
            raise HFCalculationError(report)
        return values, report


def workflow(tmp_path, monkeypatch, failure_index=None, cap=100000):
    import corrective_fusion.physical_workflow as module
    monkeypatch.setattr(module, "FrozenBase", UniformBase)
    system = AnalyticSystem()
    config = load_config(Path(__file__).parents[1] / "configs" / "example.json")
    config["rt_kcal_mol"] = system.rt
    config["limits"]["max_rejection_proposals"] = cap
    flow = SimpleNamespace(artifact_identity=lambda: {"fixture": "uniform"})
    run = PhysicalWorkflow(config, tmp_path, "analytic", system.domain, flow, system.source_adapters,
                           PointFailureOracle(system, failure_index), system.source_adapters[3])
    run.queries.anchor = {"hf_kcal_mol": float(system.energy(system.domain.reference_y[None])[0]),
                          "y": system.domain.reference_y.tolist()}
    atomic_json(tmp_path / "stages" / "g0-deployment-anchors.json", {
        method: {"seconds": 0, "interval": {"status": "fixture_anchor"}} for method in ("ss", "mv")})
    certificate = {"estimates": [.5, .5], "log_ratio_interval": {"low": 0, "high": 0}}
    constants = {"certificates": {"base": certificate, "other": certificate}, "method_stops": {"ss": None, "mv": None}}
    return run, constants


def test_failure_in_extra_study_point_preserves_both_nstar_results(tmp_path, monkeypatch):
    run, constants = workflow(tmp_path, monkeypatch, failure_index=200)
    candidate = Candidate("base", np.zeros(0), k=4, n_star=128)
    try:
        result = run._production(0, 0, None, {"base": candidate}, {"baseline": "base", "multiview": "base"}, constants)
    finally:
        run.close()
    assert result["status"] == "partially_failed"
    for method in ("ss", "mv"):
        endpoints = result["methods"][method]["endpoints"]
        assert endpoints["equal_precision"]["status"] == "complete"
        assert endpoints["equal_precision"]["n"] == 128
        assert endpoints["equal_budget"]["status"] == "failed"
        assert endpoints["equal_budget"]["reason"] == "hf_failure_in_frozen_prefix"
        with np.load(result["methods"][method]["data"]) as raw:
            assert np.isnan(raw["log_f"]).sum() == 1
            assert not raw["hf_success"][200]


def test_coupled_sampling_shortage_preserves_finished_method_and_512_prefix(tmp_path, monkeypatch):
    run, constants = workflow(tmp_path, monkeypatch, cap=800)
    candidates = {"base": Candidate("base", np.zeros(0), k=4, n_star=128),
                  "other": Candidate("other", np.zeros(0), k=4, n_star=1024)}
    try:
        result = run._production(0, 0, None, candidates, {"baseline": "base", "multiview": "other"}, constants)
    finally:
        run.close()
    assert result["sampling_failures"]
    ss, mv = result["methods"]["ss"]["endpoints"], result["methods"]["mv"]["endpoints"]
    assert ss["equal_budget"]["status"] == ss["equal_precision"]["status"] == "complete"
    assert mv["equal_budget"]["status"] == "complete"
    assert mv["equal_precision"]["status"] == "failed"
    assert mv["equal_precision"]["reason"] == "sampling_prefix_incomplete"
