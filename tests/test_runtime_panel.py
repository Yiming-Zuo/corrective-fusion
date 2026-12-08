import itertools
import math

import numpy as np
import pytest

from corrective_fusion.panel import (
    RunCertificate, betting_upper, bias_gate, constant_variance_gate,
    graph_time_upper, halfwidth_gate, paired_cost_gate, rejection_moments,
    summarize_panel,
)
from corrective_fusion.runtime import CostLedger, RunError, RunStore, critical_path, random_stream


def test_resume_keeps_frozen_results_and_failed_stage(tmp_path):
    with RunStore(tmp_path, {"seed": 3}) as run:
        assert run.stage("first", lambda: {"point": 1}) == {"point": 1}
        with pytest.raises(ValueError):
            run.stage("second", lambda: (_ for _ in ()).throw(ValueError("solver failed")), dependencies=("first",))
        failed = run.manifest["stages"]["second"]
        assert failed["status"] == "failed" and failed["error"] == "solver failed"
        assert not (tmp_path / "logs").exists()
    with RunStore(tmp_path, {"seed": 3}) as run:
        assert run.stage("first", lambda: pytest.fail("已完成的阶段不应重算"))["point"] == 1
        assert run.stage("second", lambda: {"point": 2}, dependencies=("first",))["point"] == 2
        assert run.manifest["stages"]["second"]["attempts"] == 2
    with pytest.raises(RunError, match="配置"):
        RunStore(tmp_path, {"seed": 4})


def test_independent_role_random_streams():
    a = random_stream(1, 2, 3, "calibration").normal(size=32)
    assert np.array_equal(a, random_stream(1, 2, 3, "calibration").normal(size=32))
    assert not np.array_equal(a, random_stream(1, 2, 3, "validation").normal(size=32))


def test_shared_cost_is_paid_by_each_deployment_and_failures_count(tmp_path):
    ledger = CostLedger(tmp_path / "events.sqlite")
    setup = ledger.record("setup", "flow", 10)
    retry = ledger.record("production", "dft", 2, success=False)
    success = ledger.record("production", "dft", 3)
    for method in ("ss", "mv"):
        ledger.charge("F1/g0/b0", method, setup)
        ledger.charge("F1/g0/b0", method, retry, (setup,))
        ledger.charge("F1/g0/b0", method, success, (retry,))
    ledger.save_energy("reference", "geometry0", -100, success)
    assert ledger.cached_energy("reference", "geometry0") == (-100, success)
    summary = ledger.summary()
    assert summary["research_unique_events"]["dft"]["events"] == 2
    assert summary["research_unique_events"]["dft"]["failures"] == 1
    assert all(v["cold_start_wall_seconds"] == 15 for v in summary["deployments"].values())
    ledger.close()
    assert critical_path({"setup": (10, []), "a": (2, ["setup"]), "b": (3, ["setup"])}) == 13


def test_betting_upper_exact_discrete_coverage():
    probability_failure = 0
    for rows in itertools.product((0, 1), repeat=6):
        probability = np.prod([0.3 if x else 0.7 for x in rows])
        upper = betting_upper(rows, np.ones(6), delta=0.1)
        probability_failure += probability * (upper < 0.3)
    assert probability_failure <= 0.1
    with pytest.raises(ValueError):
        betting_upper([2], [1])


def test_bias_sign_mixture_and_failure_not_removed():
    bias = np.zeros((4, 5, 2))
    outcome = bias_gate(bias, np.full((16, 4), 0.01))
    assert outcome["vertex_containment_verified"]
    assert outcome["status"] == "pass"
    assert halfwidth_gate([0.1] * 5, 0.1)["status"] == "pass"
    assert halfwidth_gate([0.1, math.inf], 1)["status"] == "undecided"
    assert summarize_panel([], {})["status"] == "undecided"


def test_paired_cost_test_and_rejection_two_levels():
    certificate = RunCertificate(10, (10,) * 4, (0,) * 4, "解析固定时长运行图")
    result = paired_cost_gate(np.full((4, 5), -5.0), certificate, precision_confirmed=True)
    assert result["status"] == "pass" and result["upper_ratio"] < 1
    assert result["test_scales"][-1] == 2048
    assert paired_cost_gate(np.zeros((4, 5)), certificate)["status"] == "undecided"
    moments = rejection_moments(20, 0.2, 0.5)
    assert moments["mean_pre"] == 200
    assert moments["mean_source"] == 40
    assert moments["covariance_pre_source"] == 200
    assert graph_time_upper([(2, 4), (3, 9)]) == pytest.approx((5, 25))
    assert constant_variance_gate([0] * 5, [1] * 5, 0.01)["status"] == "pass"


def test_time_moment_upper_bounds_compose_without_jensen_on_bounds():
    from corrective_fusion.panel import exponential_time_moments
    first, second = graph_time_upper([exponential_time_moments(1, 0)])
    assert first >= 1 and second >= 1
    mean_upper, second_upper = graph_time_upper([(10, 2)])
    assert mean_upper >= np.sqrt(2)
    assert mean_upper < 2 and second_upper >= 2


def test_panel_uses_ratio_of_means_and_mean_times_before_log():
    rows = []
    references = {}
    for mi, m in enumerate(("F1", "F2", "F3", "F4")):
        references[m] = {"p": 0.5, "free_energy": 0}
        for g in range(5):
            for b in range(4):
                for method in ("ss", "mv"):
                    rows.append(dict(molecule=m, group=g, batch=b, method=method, status="complete",
                        p512=0.6 if method == "ss" else 0.55, f512=0.1,
                        pstar=0.51, fstar=(-1) ** b * 0.01,
                        halfwidth=0.1, wall_hours=2 + g if method == "ss" else 1 + g,
                        risk=(mi + 1) * (2 if method == "ss" else 1)))
    result = summarize_panel(rows, references)
    assert result["ratios"]["risk"] == 0.5
    assert result["ratios"]["mse512"] == pytest.approx(0.25)
    assert result["ratios"]["equal_precision_cost"] == pytest.approx(3 / 4)
    assert result["methods"]["ss"]["mean_absolute_bias_star"] == 0
    rows[0]["status"] = "failed"
    assert summarize_panel(rows, references)["status"] == "undecided"


def test_interrupted_stage_requires_explicit_resume_and_keeps_dependencies(tmp_path):
    from corrective_fusion.runtime import atomic_json
    with RunStore(tmp_path, {"seed": 7}) as store:
        store.stage("first", lambda: {"value": 1})
        store.manifest["stages"]["second"] = {"status": "running", "attempts": 1, "dependencies": ["first"]}
        atomic_json(tmp_path / "run.json", store.manifest)
    with RunStore(tmp_path, {"seed": 7}) as store:
        with pytest.raises(RunError, match="状态不明"):
            store.stage("second", lambda: pytest.fail("不应自动重发未知状态的外部作业"), dependencies=("first",))
        assert store.stage("second", lambda: {"resumed": True}, dependencies=("first",), resume_running=True)["resumed"]
        with pytest.raises(RunError, match="冻结依赖"):
            store.stage("second", lambda: {}, dependencies=())


def test_energy_cache_requires_success_and_cost_dependencies_cannot_change(tmp_path):
    ledger = CostLedger(tmp_path / "events.sqlite")
    failed = ledger.record("hf", "dft", 1., success=False)
    good = ledger.record("hf", "dft", 2., success=True)
    for event in ("missing", failed):
        with pytest.raises(RunError, match="成功事件"):
            ledger.save_energy("hf", "geometry", -1., event)
    ledger.save_energy("hf", "geometry", -1., good)
    ledger.save_energy("hf", "geometry", -1., good)
    with pytest.raises(RunError, match="不能替换"):
        ledger.save_energy("hf", "geometry", -2., good)
    ledger.charge("F1/g1", "ss", failed)
    ledger.charge("F1/g1", "ss", good, (failed,))
    ledger.charge("F1/g1", "ss", good, (failed,))
    with pytest.raises(RunError, match="依赖不能改变"):
        ledger.charge("F1/g1", "ss", good, ())
    ledger.close()


def test_invalid_cost_graph_is_never_counted_as_a_short_deployment():
    for graph in ({"a": (-1., [])}, {"a": (math.nan, [])}, {"a": (1., ["missing"])},
                  {"a": (1., ["b"]), "b": (1., ["a"])}):
        with pytest.raises(RunError):
            critical_path(graph)
    assert critical_path({"a": (3., []), "b": (10., []), "c": (4., ["a"]), "d": (1., ["b"])}) == 11
    with pytest.raises(ValueError):
        graph_time_upper([(1., math.nan)])


def test_formal_gates_require_complete_groups_and_valid_nonnegative_quantities():
    assert halfwidth_gate([0.] * 4, .1)["status"] == "undecided"
    assert halfwidth_gate([-.01] * 5, .1)["status"] == "incompatible"
    assert halfwidth_gate([.2] * 5, .1)["status"] == "incompatible"
    assert constant_variance_gate([0.] * 4, [1.] * 4, .1)["status"] == "undecided"
    assert constant_variance_gate([0.] * 5, [math.nan] * 5, .1)["status"] == "undecided"
    assert constant_variance_gate([.05] * 5, [1.] * 5, .1)["status"] == "undecided"
    assert bias_gate(np.zeros((4, 4, 2)), np.ones((16, 4)))["status"] == "undecided"
    reversed_intervals = np.zeros((4, 5, 2))
    reversed_intervals[..., 0] = 1.
    with pytest.raises(ValueError, match="颠倒"):
        bias_gate(reversed_intervals, np.ones((16, 4)))


def test_cost_evidence_alone_cannot_pass_equal_precision_gate():
    certificate = RunCertificate(10, (10,) * 4, (0,) * 4, "解析固定时长运行图")
    result = paired_cost_gate(np.full((4, 5), -5.), certificate)
    assert result["statistical_status"] == "pass" and result["status"] == "undecided"
    assert paired_cost_gate(np.full((4, 5), -5.), None, precision_confirmed=True)["status"] == "undecided"
    intervals = np.stack([np.full((4, 5), -5.), np.full((4, 5), 0.)], axis=-1)
    assert paired_cost_gate(intervals, certificate, precision_confirmed=True)["status"] == "undecided"
    with pytest.raises(ValueError, match="布尔"):
        paired_cost_gate(np.full((4, 5), -5.), certificate, precision_confirmed="false")


def test_bias_outer_ellipsoid_keeps_known_constant_bias():
    intervals = np.full((4, 5, 2), .06)
    result = bias_gate(intervals, np.full((16, 4), .07))
    assert result["vertex_containment_verified"]
    assert result["upper_mean_absolute_bias"] >= .06
    assert result["status"] == "undecided"


def test_unidentified_nstar_keeps_complete_equal_budget_endpoint():
    rows = []
    references = {m: {"p": .5, "free_energy": 0.} for m in ("F1", "F2", "F3", "F4")}
    for m in references:
        for group in range(5):
            for batch in range(4):
                for method in ("ss", "mv"):
                    rows.append({"molecule":m, "group":group, "batch":batch, "method":method,
                                 "status":"complete", "p512":.52, "f512":.01, "risk":1.,
                                 "pstar":.51, "fstar":.01, "halfwidth":.1, "wall_hours":1.})
    rows[0]["pstar"] = None
    result = summarize_panel(rows, references)
    assert result["status"] == "equal_budget_point_estimates_complete"
    assert result["methods"]["ss"]["mse512"] == pytest.approx(.0004)
    assert result["methods"]["ss"]["mse_star"] is None
    assert result["ratios"]["equal_precision_cost"] is None
    references["F2"]["p"] = math.nan
    assert summarize_panel(rows, references)["status"] == "undecided"
