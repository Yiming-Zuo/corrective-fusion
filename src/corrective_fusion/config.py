from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from importlib.resources import files
from .molecules import MOLECULE_LABELS


def load_preset(name):
    if name not in {"physical", "development", "example", "aspirin", "3bpa", "ethanol"}:
        raise ValueError(f"未知预设：{name}")
    config = json.loads(files("corrective_fusion").joinpath("defaults", name + ".json").read_text(encoding="utf-8"))
    config.update(project_root=str(Path.cwd()), config_file="preset:" + name)
    return config


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    path = Path(path).resolve()
    overrides = json.loads(path.read_text(encoding="utf-8"))
    preset = overrides.pop("preset", None)
    config = load_preset(preset) if preset else {}
    if "seed" in overrides and "root_seed" in config:
        overrides["root_seed"] = overrides.pop("seed")
    config = _merge(config, overrides)
    if preset and "seed" in overrides and "physical" in config:
        for section in ("flow", "fab"):
            if "seed" not in overrides.get(section, {}):
                config[section]["seed"] = config["seed"]
    root = config.get("root", "..")
    if not isinstance(root, str):
        raise ValueError("配置 root 必须是路径字符串")
    config["project_root"] = str(resolve_path({"project_root": path.parent}, root))
    config["config_file"] = str(path)
    return config


def resolve_path(config, value):
    if value is None:
        return None
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if re.search(r"\$\{?[A-Za-z_][A-Za-z_0-9]*", expanded):
        raise ValueError(f"缺少运行输入环境变量：{value}")
    path = Path(expanded)
    return path.resolve() if path.is_absolute() else (Path(config["project_root"]) / path).resolve()


def effective_hf_config(config, molecule=None):
    base = dict(config.get("hf") or {})
    if molecule is not None:
        for entry in config.get("molecules", []):
            if isinstance(entry, dict) and entry.get("id") == molecule and isinstance(entry.get("hf"), dict):
                base.update(entry["hf"])
                break
    base.setdefault("backend", "psi4")
    return base


def _validate_hf_config(hf_cfg, *, require_fields=True):
    backend = hf_cfg.get("backend", "psi4")
    if backend not in {"psi4", "gpu4pyscf"}:
        raise ValueError(f"未知 DFT 后端：{backend}")
    if not require_fields:
        return
    if not isinstance(hf_cfg.get("python"), str) or not hf_cfg["python"].strip():
        raise ValueError("DFT 后端配置缺少有效 python 解释器路径")
    if not isinstance(hf_cfg.get("version"), str) or not hf_cfg["version"].strip():
        raise ValueError("DFT 后端配置缺少锁定版本号")
    for field in ("workers", "threads", "memory_gib", "timeout_seconds"):
        value = hf_cfg.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"DFT 后端配置 {field} 必须为正数")
    if not isinstance(hf_cfg.get("tight", False), bool):
        raise ValueError("DFT 后端配置 tight 必须为布尔值")


def validate_physical_config(config):
    p = config["physical"]
    for entry in config.get("molecules", []):
        if "label" in entry and entry["label"] != MOLECULE_LABELS.get(entry["id"], entry["id"]):
            raise ValueError("分子简称与当前SM身份表不一致")
    if config.get("mode") not in {"paper", "development", "controlled_engineering_fixture"}:
        raise ValueError("须显式声明paper、development或controlled_engineering_fixture运行模式")
    for field in ("groups", "production_batches", "calibration", "validation", "production", "dictionary_points", "reference_hf", "reference_cheap"):
        if not isinstance(p.get(field), int) or isinstance(p[field], bool) or p[field] < 1:
            raise ValueError(f"配置 {field} 必须为正整数")
    if p["calibration"] < 16 or p["calibration"] % 8 or p["validation"] < 8 or p["validation"] % 8 or p["production"] % 8:
        raise ValueError("C/V须支持两区四折，生产点数须支持每八点的冻结配额")
    if p["dictionary_points"] < 128 or p["reference_hf"] > p["reference_cheap"]:
        raise ValueError("字典至少128点且嵌套参考必须M≥n")
    if p.get("reference_hf_prefixes") is not None:
        prefixes = p["reference_hf_prefixes"]
        if (not isinstance(prefixes, list) or not prefixes
                or any(not isinstance(v, int) or isinstance(v, bool) or v < 2 for v in prefixes)
                or any(b <= a for a, b in zip(prefixes, prefixes[1:]))
                or prefixes[0] != p["reference_hf"] or prefixes[-1] > p["reference_cheap"]):
            raise ValueError("reference_hf_prefixes须为以reference_hf起始、严格递增且不超过reference_cheap的整数序列")
    if config.get("mode") != "controlled_engineering_fixture" or "hf" in config:
        _validate_hf_config(effective_hf_config(config),
                            require_fields=config.get("mode") != "controlled_engineering_fixture")
        for entry in config.get("molecules", []):
            if isinstance(entry, dict) and "hf" in entry:
                _validate_hf_config(effective_hf_config(config, entry["id"]),
                                    require_fields=config.get("mode") != "controlled_engineering_fixture")
    if p["rbf_centers"] != 128:
        raise ValueError("活动稿要求全部128 RBF；工程示例也不降维")
    exact = {
        "temperature_versions": [0.8, 1.0, 1.2], "bandwidth_multipliers": [0.5, 1.0, 2.0],
        "penalties": [0.1, 1, 10], "quota_numerators": list(range(1, 8)),
        "folds": 4, "newton_steps": 12, "backtracking_trials": 8, "l1_radius": 2,
        "n_star_menu": [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096],
        "cost_test_points": [128, 192, 256, 384, 512, 768, 1024, 1536, 2048],
        "source_order": ["off23_large", "off23_medium", "aimnet2_mean", "off24_medium"],
        "minimum_gain": 0.05, "constant_point_tolerance": 0.002,
        "reference_control": "gfn2-xtb",
        "energy_measure": "hf_target",
    }
    for field, expected in exact.items():
        if p.get(field) != expected:
            raise ValueError(f"配置 {field} 与方法配置不一致")
    if p.get("reference_mode") not in {"nested_control_variate", "importance"}:
        raise ValueError("reference_mode只能选择稿件的nested_control_variate或importance后备")
    for field, expected in {"population_mse": 0.0004, "mean_absolute_free_energy_bias": 0.05,
                            "expected_halfwidth_per_molecule": 0.15}.items():
        if p.get("precision", {}).get(field) != expected:
            raise ValueError(f"配置 precision.{field} 与物理精度设置不一致")
    for field, expected in {"constant_delta": 1/360, "reference_delta": 1/360, "final_delta": 1/360,
                            "display_constant_delta": 0.005, "display_hf_delta": 0.045}.items():
        if p.get("inference", {}).get(field) != expected:
            raise ValueError(f"配置 inference.{field} 与错误率分配不一致")
    for field, expected in {"layers": 12, "bins": 8, "hidden": 256}.items():
        if config.get("flow", {}).get(field) != expected:
            raise ValueError(f"配置 flow.{field} 与公共采样器设置不一致")
    for field, expected in {"alpha": 2.0, "learning_rate": 0.0005, "intermediate_distributions": 8,
                            "leapfrog_steps": 4, "replay_updates": 8}.items():
        if config.get("fab", {}).get(field) != expected:
            raise ValueError(f"配置 fab.{field} 与FAB设置不一致")
    if not isinstance(config.get("rt_kcal_mol"), (int, float)) or not math.isfinite(config["rt_kcal_mol"]) or config["rt_kcal_mol"] <= 0:
        raise ValueError("RT 必须是正有限数")
    if config.get("mode") in ("paper", "development"):
        if config.get("temperature_kelvin") != 300 or config["rt_kcal_mol"] != 0.59616:
            raise ValueError("论文与分子开发流程固定300 K、RT=0.59616 kcal/mol")
        if config.get("fab", {}).get("batch_size") != 1024 or config.get("fab", {}).get("warmup") != 1000:
            raise ValueError("正式FAB固定batch1024与warmup1000；缩样本须明确标为工程示例")
        if config.get("mode") == "paper":
            if (not isinstance(config.get("fab", {}).get("iterations"), int)
                    or isinstance(config.get("fab", {}).get("iterations"), bool)
                    or config["fab"]["iterations"] != 6250):
                raise ValueError("正式FAB外层采样迭代数固定为6250（对应50000次重放优化更新），符合已冻结的训练配置")
        else:
            if (not isinstance(config.get("fab", {}).get("iterations"), int)
                    or isinstance(config.get("fab", {}).get("iterations"), bool)
                    or not 1 <= config["fab"]["iterations"] <= 50000):
                raise ValueError("开发FAB外层采样迭代数须在1至50000之间")
    variants = p.get("ablation_variants", [])
    expected_variants = {"difference_zero", "same_family", "cross_family", "energy", "equal_energy", "stacking"}
    if variants and (len(variants) != len(expected_variants) or set(variants) != expected_variants):
        raise ValueError("辅助诊断须完整声明六个已实现变体；不能用被忽略的子集配置")
    if config.get("mode") == "paper":
        sizes = {"groups": 5, "production_batches": 4, "calibration": 256, "validation": 512,
                 "production": 512, "dictionary_points": 4096, "reference_hf": 512,
                 "reference_hf_prefixes": [512, 1024, 1536, 2048],
                 "reference_pilot": 256, "reference_cheap": 2 ** 18,
                 "bank_prefixes": [2 ** i for i in range(18, 23)]}
        for field, expected in sizes.items():
            if p.get(field) != expected:
                raise ValueError(f"正式配置 {field} 与活动稿不一致；缩样本只能使用明确工程示例")
        if [x["id"] for x in config["molecules"]] != ["F1", "F2", "F3", "F4"]:
            raise ValueError("正式固定面板须完整保留F1–F4")
    if p["interval_branch"] not in {"general", "regional_law"}:
        raise ValueError("未知部署区间分支")
    if p["interval_branch"] == "regional_law" and not p.get("regional_law_certificate"):
        raise ValueError("regional-law需要实际区域条件律的事前证书，振幅表本身不构成证书")


def preflight(config, *, include_flows=True):
    issues, found = [], []

    def check(label, value):
        try:
            path = resolve_path(config, value)
            if path is None or not path.is_file():
                issues.append({"input": label, "path": str(path), "reason": "missing"})
            else:
                found.append({"input": label, "path": str(path), "bytes": path.stat().st_size})
        except ValueError as exc:
            issues.append({"input": label, "reason": str(exc)})

    if "physical" in config:
        validate_physical_config(config)
        if config.get("mode") != "controlled_engineering_fixture":
            for molecule in config["molecules"]:
                check(f"{molecule['id']}.domain", molecule["domain"])
                if include_flows:
                    check(f"{molecule['id']}.flow", molecule["flow"])
                    check(f"{molecule['id']}.flow_report", molecule["flow_report"])
            for name, entry in config["sources"].items():
                for i, path in enumerate(entry.get("paths", [entry.get("path")])):
                    check(f"source.{name}.{i}", path)
            seen_hf = set()
            for mol_id in [None, *(m["id"] for m in config.get("molecules", []) if isinstance(m, dict) and "hf" in m)]:
                hf_cfg = effective_hf_config(config, mol_id)
                backend = hf_cfg.get("backend", "psi4")
                key = (backend, hf_cfg.get("python"))
                if key in seen_hf:
                    continue
                seen_hf.add(key)
                label = "GPU4PySCF Python" if backend == "gpu4pyscf" else "Psi4 Python"
                if mol_id is not None:
                    label = f"{mol_id} {label}"
                check(label, hf_cfg.get("python"))
            if config["physical"]["reference_mode"] == "nested_control_variate":
                check("xTB executable", config["xtb"]["executable"])
        for name in ("range_certificate", "regional_law_certificate", "reference_ranges", "runtime_certificate", "constant_contribution_certificate"):
            value = config["physical"].get(name)
            if value is not None and not isinstance(value, dict):
                check(name, value)
    else:
        for name, path in config.get("data", {}).items():
            check(f"data.{name}", path)
    return {"status": "ready" if not issues else "inputs_missing", "found": found, "missing": issues,
            "molecule_labels": {row["id"]: MOLECULE_LABELS.get(row["id"], row["id"]) for row in config.get("molecules", [])},
            "meaning": "只读输入检查；未启动训练、模型下载或DFT"}
