from dataclasses import replace
import json
import numpy as np

from corrective_fusion.constant_effect import (
    ProposalPartition, DeploymentState, DecisionGraph, BankNode,
    ProgramFailureCertificate, UniformProgramEnvelope,
    group_from_raw_banks, certify_constant_effect,
)
from corrective_fusion.mechanism.intervals import Interval as I


def continuous_partition():

    log_values = np.asarray([I(v, v).log().to_list() for v in (1., 3., 1., 3.)])
    return ProposalPartition(np.tile([.25, .25], (4, 1)), np.array([0, 0, 1, 1]), log_values,
                             {"constant_feature": np.zeros((4, 1, 2))}, "piecewise_constant_continuous_measure")


def test_zero_hf_count_cannot_erase_certain_oracle_failure():
    partition = continuous_partition()
    failure = ProgramFailureCertificate("certain-query-failure", 0, 1., 0.)
    envelope = UniformProgramEnvelope.paper(partition, failure_certificate=failure)
    result = envelope.compile()
    assert result["status"] == "unresolved"


def test_explicit_oracle_failure_is_not_ignored_for_controlled_measure():
    partition = replace(continuous_partition(), scope="exact_controlled_measure")
    failure = ProgramFailureCertificate("injected-query-failure", 10000, 1., 0.)
    result = UniformProgramEnvelope.paper(partition, failure_certificate=failure).compile()
    assert result["status"] == "unresolved"


def test_continuous_measure_does_not_upgrade_controlled_program_to_paper():
    partition = continuous_partition()
    state = DeploymentState("leaf", "constant_feature", (0.,), 4, 8)
    graph = DecisionGraph({}, {"leaf": state}, "leaf", "complete_controlled_program",
                          ("optimization", "solver", "selection", "quota", "planning", "validation", "production", "failure"),
                          "controlled-constant-branch")
    banks = tuple(BankNode(name, np.full(4, .5), I(.5, .5), I(.5, .5), (2, 4),
                           "known-constant-pair-law") for name in ("leaf.C", "leaf.O"))
    keys = {"leaf": ("leaf.C", "leaf.O")}
    groups = [group_from_raw_banks(partition, graph, banks, keys, group_id=f"g{i}",
                                  random_stream_ids=(f"g{i}/constant-bank",)) for i in range(5)]
    failure = ProgramFailureCertificate("total-analytic-oracle", 10000, 0., 0.)
    envelope = UniformProgramEnvelope(partition, graph, banks, keys, thresholds=(.001,), failure_certificate=failure)
    result = certify_constant_effect(groups, uniform_program=envelope)
    assert result["scope"] == "controlled_verification"


def test_raw_runtime_adapter_rejects_a_partition_for_another_target(tmp_path):
    from test_constant_effect import write_runtime_interface_fixture
    from corrective_fusion.constant_effect import prepare_constant_effect_request
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path)
    payload = json.loads(primitive.read_text())
    payload["input_identity"] = {"domain": {"molecule": "wrong"},
                                 "flow_artifact": {"weights": "wrong"},
                                 "target_identity": {"rt_kcal_mol": 1.0}}
    primitive.write_text(json.dumps(payload))
    try:
        result = prepare_constant_effect_request(run, primitive, "mv")
    except (ValueError, RuntimeError):
        return
    assert result["status"] != "prepared"
