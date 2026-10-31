from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

from ..config import resolve_path, validate_physical_config
from ..mechanism.intervals import Interval as I, down, up, isum
from ..runtime import atomic_json, json_value
from .banks import JointPairCell, JointPairPartition, PositiveBankRecipe, replay_positive_bank
from .planning import CandidateBox, PlanningLook, planning_box
from .sampler import (UniformBox, classify_physical_box, enclose_antithetic_pair,
                      uniform_partition_from_tree, validate_uniform_partition)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fraction_bounds(value):
    point = float(value)
    represented = Fraction.from_float(point)
    return I(down(point) if represented > value else point,
             up(point) if represented < value else point)


def _volume(bounds):
    return math.prod((Fraction.from_float(float(hi)) - Fraction.from_float(float(lo))
                      for lo, hi in np.asarray(bounds)), start=Fraction(1))


def _unresolved(reason, **details):
    return {"status": "unresolved", "reason": reason, **details}


def _load_domain(record):
    from ..backends.coordinates import MolecularDomain
    from ..examples import AnalyticDomain
    if record == AnalyticDomain().record:
        return AnalyticDomain()
    return MolecularDomain(record)


def _load_base(run, context, flow_path=None):
    from ..sampling import BoxSplineFlow, FrozenBase
    domain = _load_domain(context["domain"])
    configuration = context["config"]
    if flow_path is None:
        entry = next((row for row in configuration.get("molecules", [])
                      if row["id"] == context["molecule"] and row.get("flow")), None)
        if entry is not None:
            flow_path = resolve_path(configuration, entry["flow"])
        elif context["domain"].get("kind") == "controlled_engineering_fixture":
            flow_path = run.parent / "flow" / "flow.pt"
        else:
            raise ValueError("运行配置没有可读取的冻结flow路径")
    flow_path = Path(flow_path).resolve()
    flow = BoxSplineFlow.load(flow_path, "cpu")
    if flow.artifact_identity() != context["flow"]:
        raise ValueError("可达性检查的flow实际参数与运行身份不一致")
    return FrozenBase(flow, domain), flow_path


def _native_pair_partition(base, tree=None):
    root = UniformBox.unit(base.uniform_dimension)
    boxes = uniform_partition_from_tree(root, tree)
    enclosing = [enclose_antithetic_pair(base, box) for box in boxes]
    cells = tuple(cell for result in enclosing for cell in result.cells)
    coverage = validate_uniform_partition([cell.box for cell in cells], dimension=base.uniform_dimension)
    return cells, {**coverage, "root_dimension": base.uniform_dimension,
                   "tree": tree, "pair_dependence": "G(U),G(1-U) from one exact Uniform box",
                   "map_binding": enclosing[0].binding,
                   "continuous_uniform_only": True,
                   "leaf_proofs": [cell.to_dict() for cell in cells]}


def _read_inner_boxes(run, group, domain):
    source = run / f"g{group}" / "interior_boxes.json"
    value = _read(source)
    if "bounds" in value and value["bounds"] is not None:
        bounds = np.asarray(value["bounds"], float)
    elif "boxes" in value:
        entries = sorted(value["boxes"], key=lambda item: item["region"])
        if [item["region"] for item in entries] != [0, 1]:
            raise ValueError("内盒没有同时覆盖C/O身份")
        bounds = np.array([np.column_stack((item["lower"], item["upper"])) for item in entries])
    else:
        raise ValueError("原始运行没有两个正体积内盒")
    if bounds.shape != (2, domain.dimension, 2):
        raise ValueError("内盒坐标维数与当前domain不一致")
    for region, box in enumerate(bounds):
        if _volume(box) <= 0 or classify_physical_box(domain, box)["possible_regions"] != [region]:
            raise ValueError("当前domain的区间几何不能重新证成内盒；不信任历史status标签")
    return bounds, source


def finite_geometry_probe_witness(domain, inner_bounds, cap, *, wide_weight=.02):

    if cap is None:
        return {"status": "no_finite_cap_witness", "reason": "unbounded_positive_mass_rejection"}
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1 or wide_weight != .02:
        raise ValueError("须使用原程序实际的正整数探测上限及2%宽覆盖")
    opposite = np.asarray(inner_bounds, float)[1]
    if classify_physical_box(domain, opposite)["possible_regions"] != [1]:
        raise ValueError("反例需要由原生几何证明严格属于O的内盒")
    volume = _volume(np.column_stack((domain.lower, domain.upper)))
    probability = Fraction.from_float(wide_weight) * _volume(opposite) / volume
    if not 0 < probability < 1:
        raise ValueError("反例事件质量必须严格位于(0,1)")
    logarithm = _fraction_bounds(probability).log() * cap
    return {"status": "positive_probability_failure_proved",
            "scope": "native_run_group_execution", "stage": "geometry_initialization",
            "failure": "SamplingExhausted", "classification": "before_valid_X_setup_failure",
            "event": "every proposal of the finite first C seed probe falls in the certified O interior box",
            "single_proposal_probability_lower": str(probability), "independent_proposals": cap,
            "probability_lower_symbolic": {"base": str(probability), "exponent": cap, "strictly_positive": True},
            "log_probability_lower": logarithm.lo,
            "estimator_domain_effect": "not_resolved_by_this_witness",
            "no_nstar_reachability": "not_established"}


def _prefix_infrastructure(cells, configuration):
    settings = configuration["physical"]
    first_pairs = settings["bank_prefixes"][0] // 2
    dictionary_size = settings["dictionary_points"]
    legal_min = min(sum(-1 not in possible for possible in cell.regions) for cell in cells)
    legal_max = max(sum(any(r >= 0 for r in possible) for possible in cell.regions) for cell in cells)
    region_min = [min(sum(possible == frozenset((r,)) for possible in cell.regions)
                      for cell in cells) for r in (0, 1)]
    last_dictionary_pair = math.ceil(dictionary_size / legal_min) if legal_min else None
    enough = last_dictionary_pair is not None and last_dictionary_pair <= first_pairs
    optimization_pairs = ((first_pairs - last_dictionary_pair) // 2 if enough else 0)
    certificate_pairs = first_pairs - last_dictionary_pair - optimization_pairs if enough else 0
    counts = [optimization_pairs * minimum for minimum in region_min]
    dictionary = {"status": "real_arithmetic_enclosed" if enough else "unresolved",
                  "first_pairs": first_pairs, "legal_points_per_pair": [legal_min, legal_max],
                  "required_dictionary_points": dictionary_size,
                  "latest_dictionary_pair": last_dictionary_pair,
                  "distinct_centers": {"required": 128,
                    "real_arithmetic": "non_atomic_native_transport_and_independent_pairs" if enough else "unresolved",
                    "finite_precision": "separate_obligation"},
                  "reason": None if enough else "native_joint_boxes_allow_insufficient_legal_prefix",
                  "failure_reachability": "not_established_by_outer_bounds"}
    optimization = {"status": "real_arithmetic_enclosed" if enough and min(counts) >= 2 and certificate_pairs >= 2 else "unresolved",
                    "minimum_points_by_region": counts, "minimum_optimization_pairs": optimization_pairs,
                    "minimum_certificate_pairs": certificate_pairs,
                    "reason": "all region, prefix and split alternatives retained"}
    return dictionary, optimization


def finite_bank_region_witness(cells, first_pairs):

    candidates = [cell for cell in cells if cell.regions[0] == cell.regions[1]
                  and len(cell.regions[0]) == 1 and -1 not in cell.regions[0]]
    if not candidates:
        return None
    cell = max(candidates, key=lambda value: value.box.volume)
    probability = cell.box.volume
    if not 0 < probability <= 1 or first_pairs < 1:
        raise ValueError("原生首bank反例的概率或前缀无效")
    log_probability = _fraction_bounds(probability).log() * first_pairs
    return {"status": "positive_probability_failure_proved",
            "scope": "native_run_group_execution", "stage": "calibration_bank_partition",
            "classification": "dictionary_or_optimization_bank_failure",
            "event": "every first-prefix antithetic input belongs to the same certified one-region cell",
            "region": next(iter(cell.regions[0])), "uniform_box": cell.box.to_dict(),
            "independent_pairs": first_pairs,
            "probability_lower_symbolic": {"base": str(probability), "exponent": first_pairs, "strictly_positive": True},
            "log_probability_lower": log_probability.lo,
            "proof": "if dictionary formation succeeds, every remaining optimization point is in one region; otherwise the earlier dictionary exit remains",
            "no_nstar_reachability": "not_established; failure precedes sample-size planning",
            "estimator_domain_effect": "failure_output_domain_requires_the_same_declared_H_scope"}


def conditional_optimization_witness(cells, optimization_pairs):
    witness = finite_bank_region_witness(cells, optimization_pairs)
    if witness is None:
        return None
    return {**witness, "scope": "conditional_on_verified_dictionary_X",
            "stage": "optimization_half_bank", "failure": "optimization_bank_unresolved",
            "event": "all unobserved optimization Uniform pairs belong to the native one-region cell",
            "classification": "positive_mass_bank_randomness_failure",
            "proof": "the dictionary stopping prefix is fixed by X; subsequent independent Uniform pairs retain the full unit-cube law",
            "estimator_domain_effect": "no declared scalar output on this bank-side failure; conditional B totality is not established",
            "depends_on_observed_optimization_points": False}


def _point_box_member(bounds, box):
    if np.all(bounds[:, 0] >= box[:, 0]) and np.all(bounds[:, 1] <= box[:, 1]):
        return I(1., 1.)
    if np.any(bounds[:, 1] < box[:, 0]) or np.any(bounds[:, 0] > box[:, 1]):
        return I(0., 0.)
    return I(0., 1.)


def _bank_partition(cells, inner_bounds, radius, binding):
    entries = []
    for index, cell in enumerate(cells):
        raw_box = tuple(I(_fraction_bounds(lo).lo, _fraction_bounds(hi).hi)
                        for lo, hi in cell.box.bounds)
        inside = tuple(tuple(_point_box_member(cell.physical_bounds[point], box)
                             if r in cell.regions[point] else I(0., 0.)
                             for r, box in enumerate(inner_bounds)) for point in (0, 1))
        entries.append(JointPairCell(raw_box, cell.regions, cell.log_pre_bounds,
            (I(-radius, radius),) * 2, inside, f"native-{index}", exact_box=cell.box.bounds))
    return JointPairPartition(tuple(entries), "native_antithetic_map_interval_replay", binding)


def calibration_certificate_delta(settings, candidate_records):

    names = [row["name"] for row in candidate_records]
    if len(names) != len(set(names)) or set(names) != {"base", "ss", "mv"}:
        raise ValueError("主校准bank必须保留base/ss/mv三个原生候选，不能按抽象包络数量分账")
    if not settings.get("looks") or not 0 < settings["delta"] < 1:
        raise ValueError("校准bank缺少原生全部查看或错误率")
    return settings["delta"] / (len(names) * len(settings["looks"]))


def _raw_calibration(run, group):
    from ..physical_workflow import load_data
    path = run / f"g{group}" / "calibration.npz"
    data = load_data(path).validate()
    if data.role != "calibration":
        raise ValueError("可达性规划不能用V/production替代C")
    return data, path


def _raw_dictionary(run, group):
    from ..physical.dictionary import Dictionary
    path = run / f"g{group}" / "dictionary.json"
    dictionary = Dictionary.from_dict(_read(path))
    if (len(dictionary.center_ids) != 128 or len(np.unique(dictionary.center_ids)) != 128
            or not math.isfinite(dictionary.h0) or dictionary.h0 <= 0
            or len(np.unique(dictionary.center_embedding, axis=0)) != 128):
        raise ValueError("观测X中的128中心或正带宽无效")
    return dictionary, path


def _all_family_features(dictionary, data):
    from ..physical.dictionary import Dictionary
    blocks = dictionary.blocks(data.y, data.source_u, data.log_pre, data.log_jac, data.region)
    families = [Dictionary.assemble(blocks, s, beta, width, "mv")
                for s in range(4) for beta in range(3) for width in range(3)]
    if any(not np.isfinite(phi).all() or np.max(np.abs(phi)) > 1 for phi in families):
        raise ValueError("实际全部字典家族有无效特征")
    amplitude = np.max([np.max(np.abs(phi), axis=1) for phi in families], axis=0)

    dimension = families[0].shape[1]
    return np.stack((-np.tile(amplitude[:, None], (1, dimension)),
                     np.tile(amplitude[:, None], (1, dimension))), axis=-1)


def _exact_bank_record(region_mass, radius):
    bounds = [mass * I(-radius, radius).exp() for mass in region_mass]
    return {"mean_bounds": bounds, "ci_lower_bounds": bounds, "ci_upper_bounds": bounds,
            "possible_status": ["ok"],
            "meaning": "exact-integral state outer enclosure; shared-eta dependence is conservatively decorrelated here"}


def _region_masses_from_cells(cells):
    masses = []
    for region in (0, 1):
        pieces = []
        for cell in cells:
            a = sum(possible == frozenset((region,)) for possible in cell.regions) / 2
            b = sum(region in possible for possible in cell.regions) / 2
            pieces.append(_fraction_bounds(cell.box.volume) * I(a, b))
        masses.append(isum(pieces).intersect(I(0., 1.)))
    return masses


def _conditional_analysis(run, context, base, cells, group):

    data, data_path = _raw_calibration(run, group)
    dictionary, dictionary_path = _raw_dictionary(run, group)
    inner, box_path = _read_inner_boxes(run, group, base.domain)
    partition = _read(run / f"g{group}" / "banks" / "calibration-partition.json")
    bank_context = _read(run / f"g{group}" / "banks" / "context.json")
    candidate_records = _read(run / f"g{group}" / "banks" / "calibration_bank-0" / "candidates.json")
    item_delta = calibration_certificate_delta(bank_context["settings"], candidate_records)
    start, stop = partition["optimization_pair_slice"]
    cert_start, cert_stop = partition["certificate_pair_slice"]
    first = context["config"]["physical"]["bank_prefixes"][0] // 2
    if (partition["dictionary_pair_stop"] != start or stop != cert_start or cert_stop != first
            or stop <= start or cert_stop - cert_start < 2):
        raise ValueError("字典/优化/证书原始pair分区没有按原程序闭合")
    looks = context["config"]["physical"]["bank_prefixes"]
    prefixes = [count // 2 - cert_start for count in looks]
    volume = _volume(np.column_stack((base.lower, base.upper)))
    volumes = tuple(_volume(box) for box in inner)
    binding = {"domain": context["domain"], "flow": context["flow"],
               "group": group, "fixed_inner_boxes": inner.tolist(),
               "scope": "conditional_X", "native_map": "FrozenBase.map_uniform"}
    banks = {}
    for name, radius in (("base", 0.), ("full_l1", 2.)):
        native_partition = _bank_partition(cells, inner, radius, binding)
        recipe = PositiveBankRecipe(volume, volumes, I(radius, radius) if radius == 0 else I(0., radius))
        banks[name] = replay_positive_bank(native_partition, recipe, prefixes=prefixes, delta=item_delta)
    candidate_box = CandidateBox.full_l1(_all_family_features(dictionary, data))
    base_box = CandidateBox.base(len(data.y))
    logs = data.log_f - data.log_pre
    log_bounds = np.column_stack((logs, logs))
    molecule = context["molecule"] if context["molecule"] in ("F1", "F2", "F3", "F4") else "F1"
    actual = {}
    for name, box in (("base", base_box), ("all_successful_grid_outputs", candidate_box)):
        selected = banks["base" if name == "base" else "full_l1"]
        steps = [PlanningLook(i, base_record, selected["looks"][i])
                 for i, base_record in enumerate(banks["base"]["looks"])]
        actual[name] = planning_box(log_bounds, data.region, data.sample_ids, box, steps,
            molecule=molecule, rt=context["config"]["rt_kcal_mol"])
    masses = _region_masses_from_cells(cells)
    exact = {}
    if all(value.lo > 0 for value in masses):
        base_exact, candidate_exact = _exact_bank_record(masses, 0.), _exact_bank_record(masses, 2.)
        for name, box in (("base", base_box), ("all_successful_grid_outputs", candidate_box)):
            chosen = base_exact if name == "base" else candidate_exact
            exact[name] = planning_box(log_bounds, data.region, data.sample_ids, box,
                [PlanningLook(i, base_exact, chosen) for i in range(5)],
                molecule=molecule, rt=context["config"]["rt_kcal_mol"])
    else:
        exact = _unresolved("native_joint_boxes_do_not_separate_regional_integrals", ranges=masses)
    return {"scope": "conditional_X", "group": group,
            "fixed_inputs": [str(data_path), str(dictionary_path), str(box_path)],
            "quantified": "all unobserved optimization/control/certificate Uniform inputs, all successful L1 outputs, seven quotas, five looks",
            "candidate_formation": _unresolved("successful_output_enclosure_does_not_delete_failed_grid_or_numeric_branches"),
            "bank_replay": banks, "actual_algorithm_planning": actual, "exact_integral_planning": exact,
            "optimization_failure_witness": conditional_optimization_witness(cells, stop-start),
            "exact_integral_enclosure_semantics": "admissible-state outer enclosure; not a replay of all finite solver branches; shared integral dependencies may widen bounds",
            "certificate_allocation": {"bank_delta": bank_context["settings"]["delta"],
                "native_candidates": [row["name"] for row in candidate_records],
                "scheduled_looks": len(looks), "per_candidate_per_look_delta": item_delta},
            "inference_eligible": False,
            "numerical_obligations": "bank capital comparisons, finite solver and planning rounding remain separate branches"}


def _observed_states(run, groups):
    states = []
    for group in range(groups):
        try:
            frozen = _read(run / "stages" / f"g{group}-freeze.json")
            decision = _read(run / "stages" / f"g{group}-adoption.json")
            states.append({"group": group, "nstar": {method: frozen["candidates"][decision[key]].get("n_star")
                for method, key in (("ss", "baseline"), ("mv", "multiview"))},
                "scope": "observed_path_only"})
        except (OSError, KeyError, ValueError) as error:
            states.append({"group": group, "status": "missing", "reason": str(error), "scope": "observed_path_only"})
    return states


def verify_run_reachability(run_dir, *, uniform_tree=None, flow_path=None, output=None,
                            include_conditional=True, max_groups=None):


    run = Path(run_dir).resolve()
    manifest = _read(run / "run.json")
    context = manifest["config"]
    configuration = context["config"]
    validate_physical_config(configuration)
    groups = configuration["physical"]["groups"]
    if max_groups is not None and (not isinstance(max_groups, int) or isinstance(max_groups, bool) or max_groups < 0):
        raise ValueError("组预算须为非负整数；未处理组不会自动通过")
    result = {"schema": "corrective_fusion.reachability.result.v2", "status": "unresolved",
        "producer": "corrective_fusion.reachability.workflow.verify_run_reachability",
        "scope": "execution_and_estimator_domain",
        "run_dir": str(run), "input_identity": {key: context.get(key) for key in ("domain", "flow", "target_identity", "molecule")},
        "observed_states": _observed_states(run, groups), "inference_eligible": False,
        "sampling_assumption": "continuous independent Uniform roles; antithetic pairs share U",
        "estimator_domain": _unresolved("domain_unresolved"),
        "execution_totality": _unresolved("domain_unresolved"),
        "stage_results": {}, "conditional_X": [], "failure_witnesses": []}
    try:
        base, actual_flow = _load_base(run, context, flow_path)
        result["flow_path"] = str(actual_flow)
        cells, coverage = _native_pair_partition(base, uniform_tree)
        result["uniform_input_cover"] = coverage
        result["stage_results"]["antithetic_input_map"] = {"status": "real_arithmetic_enclosed",
            "full_mass": "1", "cells": len(cells), "unprocessed_mass_dropped": False}
        dictionary, optimization = _prefix_infrastructure(cells, configuration)
        result["stage_results"].update(dictionary=dictionary, optimization_bank=optimization)
        bank_failure = finite_bank_region_witness(cells, configuration["physical"]["bank_prefixes"][0] // 2)
        if bank_failure is not None:
            result["failure_witnesses"].append(bank_failure)
        result["stage_results"]["source_queries_and_search"] = {
            "status": "unresolved", "successful_output_invariant": "all actual project_l1 outputs in L1 ball radius2",
            "covered_successful_outputs": "all 36 source/temperature/bandwidth families, rho choices, 12/8 steps, ties, refit, seven quotas",
            "unresolved_branches": ["nonfinite_source_or_density", "empty_optimization_region", "all_grid_failed", "refit_failed", "native_float_operations"],
            "reason": "value_enclosure_preserves_but_does_not_remove_candidate_formation_failures"}
        result["stage_results"]["validation_adoption"] = {"status": "enclosed_conditional_on_valid_candidates",
            "possible_outputs": ["base", "ss", "mv"], "nstar_reselected": False,
            "unresolved_branches": ["invalid_joint_components", "native_numeric_failure"]}
        result["stage_results"]["random_interior_boxes"] = _unresolved(
            "seed_dependent_inner_box_volume_has_no_uniform_positive_lower_bound",
            algorithm="radius=min(seed-lower,upper-seed)/4 then at most52 bisections")
        limit = groups if max_groups is None else min(groups, max_groups)
        for group in range(limit):
            try:
                inner, _ = _read_inner_boxes(run, group, base.domain)
                witness = finite_geometry_probe_witness(base.domain, inner,
                    configuration["limits"].get("geometry_probe_proposals", 1_000_000))
                if witness["status"] == "positive_probability_failure_proved":
                    result["failure_witnesses"].append({**witness, "witness_inner_box_group": group})
                if include_conditional:
                    result["conditional_X"].append(_conditional_analysis(run, context, base, cells, group))
            except (OSError, ValueError, ArithmeticError, KeyError, TypeError) as error:
                result["conditional_X"].append({"scope": "conditional_X", "group": group,
                    "status": "unresolved", "reason": "raw_input_or_interval_enclosure_unresolved", "detail": str(error),
                    "inference_eligible": False})
        result["unprocessed_groups"] = list(range(limit, groups))
        if result["failure_witnesses"]:
            result["status"] = "counterexample_verified"
            result["execution_totality"] = {"status": "refuted", "reason": "positive_mass_native_execution_failure",
                "domain_effect": "no automatic inclusion or exclusion of this setup event in H"}
        actual_count = sum(isinstance(row.get("actual_algorithm_planning"), dict)
            and "base" in row["actual_algorithm_planning"] for row in result["conditional_X"])
        exact_count = sum(isinstance(row.get("exact_integral_planning"), dict)
            and "base" in row["exact_integral_planning"] for row in result["conditional_X"])
        result["stage_results"]["calibration_and_exact_integral_planning"] = _unresolved(
            "conditional_X_enclosures_are_not_all_X_totality",
            actual_planning_enclosures_completed=actual_count,
            exact_integral_planning_enclosures_completed=exact_count,
            exact_integral_enclosure_scope="admissible_state_outer_bound_not_full_finite_algorithm_replay",
            raw_uniform_mass_covered="1", all_failed_or_ambiguous_branches_retained=True)
        result["stage_results"]["production"] = _unresolved("requires_valid_nstar_and_defined_HF_numeric_outputs",
            positive_quota_invariant=True, proposal_rule="same native rejection; finite caps retain failure")
        conditional_failures = [row["optimization_failure_witness"] for row in result["conditional_X"]
                                if row.get("optimization_failure_witness") is not None]
        if conditional_failures:
            result["estimator_domain"] = {"status": "refuted_on_verified_conditional_X",
                "reason": "positive_mass_optimization_bank_failure_on_verified_conditional_X",
                "conditional_failure_witnesses":conditional_failures,
                "no_nstar_reachability":"not_established; this is an earlier B-side failure",
                "meaning":"观测成功不能排除未观测优化bank缺区；不能新增失败点输出"}
        result["estimator_domain"]["unresolved_stages"] = [key for key, row in result["stage_results"].items()
            if row["status"] not in ("certified",)]
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, RuntimeError) as error:
        result["stage_results"]["native_input_binding"] = _unresolved("native_program_inputs_unavailable_or_changed", detail=str(error))
    if _read(run / "run.json")["config"] != context:
        raise ValueError("可达性验证期间运行定义改变，不能发布旧输入结论")
    result = json_value(result)
    if output is not None:
        atomic_json(output, result)
    return result
