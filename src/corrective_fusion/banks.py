from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import time

import mpmath as mp
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from .physical.calibration import CalibrationData, Candidate
from .physical.constants import PositiveControls, fit_positive_controls, positive_constant_samples
from .physical.dictionary import Dictionary, TEMPERATURES, embedding
from .physical.statistics import GAMMAS, Interval, _IV_LOCK, _iv_float
from .runtime import ROLE_CODES, atomic_json, atomic_npz, json_value, random_stream
from .sampling.rejection import antithetic_pre_bank


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _exact_volume(bounds):
    volume = Fraction(1)
    for low, high in np.asarray(bounds, dtype=float):
        volume *= Fraction.from_float(float(high)) - Fraction.from_float(float(low))
    return volume


def _boxes(certificate, base):
    if not certificate:
        return None
    if certificate.get("status") == "certified":
        bounds = np.asarray(certificate["bounds"], dtype=float)
    elif certificate.get("purpose") == "controlled_engineering_fixture" and certificate.get("boxes"):
        boxes = sorted(certificate["boxes"], key=lambda box: box["region"])
        if [box["region"] for box in boxes] != [0, 1]:
            raise ValueError("解析内盒必须逐一对应 C/O")
        bounds = np.array([np.column_stack((box["lower"], box["upper"])) for box in boxes])
    else:
        return None
    if bounds.shape != (2, base.dimension, 2) or not np.isfinite(bounds).all() or np.any(bounds[..., 0] >= bounds[..., 1]):
        raise ValueError("合法内盒证书格式不符")
    if np.any(bounds[..., 0] < base.lower) or np.any(bounds[..., 1] > base.upper):
        raise ValueError("内盒超出公共坐标盒")
    exact = tuple(_exact_volume(box) for box in bounds)
    global_exact = _exact_volume(np.column_stack((base.lower, base.upper)))
    if min(exact) <= 0 or global_exact <= 0:
        raise ValueError("内盒或总体积非正")
    return dict(bounds=bounds, volumes=np.array([np.nextafter(float(v), 0.0) for v in exact]),
                exact_volumes=tuple(map(str, exact)), global_volume=float(np.nextafter(float(global_exact), np.inf)))


def _inside(y, bounds):
    return np.stack([np.all((y >= box[:, 0]) & (y <= box[:, 1]), axis=-1) for box in bounds], axis=-1)


class BankManager:
    def __init__(self, base, output_dir, seed, molecule_code, group, settings,
                 domain_certificate, source_query):
        self.base, self.domain = base, base.domain
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.seed, self.molecule, self.group = int(seed), int(molecule_code), int(group)
        self.settings = dict(looks=[2**j for j in range(18, 23)], dictionary_size=4096,
                             chunk_pairs=8192, delta=1 / 360, point_tolerance=0.002)
        self.settings.update(settings or {})
        self.looks = tuple(int(n) for n in self.settings["looks"])
        if not self.looks or any(n < 8 or n % 2 for n in self.looks) or any(a >= b for a, b in zip(self.looks, self.looks[1:])):
            raise ValueError("bank 查看数须是严格递增的正偶数 proposals")
        if len(self.looks) > 5 or self.settings["chunk_pairs"] < 1 or self.settings["chunk_pairs"] > 8192:
            raise ValueError("最多五次查看，每块最多8192对")
        if self.settings["dictionary_size"] < 128 or not 0 < self.settings["delta"] < 1:
            raise ValueError("至少保留128个字典点及有效错误率")
        if not math.isclose(base.wide_weight, 0.02, rel_tol=0, abs_tol=1e-15):
            raise ValueError("正值控制固定使用筛选前2%均匀分量")
        self.source_query = source_query
        self.box = _boxes(domain_certificate, base)
        self.dictionary = None
        context = json_value(dict(seed=self.seed, molecule=self.molecule, group=self.group,
                                  settings=self.settings, domain=getattr(self.domain, "record", None),
                                  lower=base.lower, upper=base.upper, box=self.box))
        path = self.directory / "context.json"
        if path.exists() and _read_json(path) != context:
            raise ValueError("bank 输入或设置改变，不能接续已冻结随机流")
        if not path.exists():
            atomic_json(path, context)
        if (self.directory / "dictionary.json").exists():
            self.dictionary = Dictionary.from_dict(_read_json(self.directory / "dictionary.json"))

    def _role_directory(self, role, batch):
        if role not in ("calibration_bank", "validation_bank", "production_bank") or not 0 <= batch < 8:
            raise ValueError("未知 bank 角色或 batch 超出冻结独立流命名空间")
        if role == "calibration_bank" and batch != 0:
            raise ValueError("每个组仅有一个校准 bank")
        return self.directory / f"{role}-{batch}"

    def _identity_base(self, role, batch):

        return 2**50 + self.molecule * 2**36 + self.group * 2**31 + ROLE_CODES[role] * 2**25 + batch * 2**22

    def _ensure_pairs(self, role, batch, total):
        phase_started, recorded_seconds = time.perf_counter(), 0.0
        folder = self._role_directory(role, batch)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "pairs").mkdir(exist_ok=True)
        path = folder / "state.json"
        rng = random_stream(self.seed, self.molecule, self.group, role, batch=batch)
        state = _read_json(path) if path.exists() else dict(pairs=0, rng=rng.bit_generator.state, chunks=[])
        rng.bit_generator.state = state["rng"]
        while state["pairs"] < total:
            start = state["pairs"]
            count = min(int(self.settings["chunk_pairs"]), total - start)
            destination = folder / "pairs" / f"{start:012d}-{start + count:012d}.npz"
            if destination.exists():
                with np.load(destination, allow_pickle=False) as saved:
                    before, after = json.loads(str(saved["rng_before"])), json.loads(str(saved["rng_after"]))
                    if before != json_value(state["rng"]):
                        raise ValueError("中断遗留 bank 块不属于当前 RNG 状态")
                    counters = json.loads(str(saved["counters"]))
                rng.bit_generator.state = after
            else:
                before = json_value(rng.bit_generator.state)
                bank = antithetic_pre_bank(self.base, count, rng,
                                           self._identity_base(role, batch) + 2 * start)
                started = time.perf_counter()
                flat = bank.y.reshape(-1, self.base.dimension)
                log_pre = self.base.log_pre(flat).reshape(count, 2)
                log_jac = np.asarray(self.domain.log_jacobian(flat)).reshape(count, 2)
                if not np.isfinite(log_pre).all() or not np.isfinite(log_jac).all():
                    raise FloatingPointError("bank 的实际密度或物理 Jacobian 非有限")
                counters = dict(bank.counters)
                counters["density_jacobian_seconds"] = time.perf_counter() - started
                counters["generation_seconds"] = counters.pop("wall_seconds")
                write_started = time.perf_counter()
                atomic_npz(destination, uniform=bank.uniform, y=bank.y, valid=bank.valid,
                           region=bank.region, ids=bank.ids, log_pre=log_pre, log_jac=log_jac,
                           rng_before=np.array(json.dumps(before)),
                           rng_after=np.array(json.dumps(json_value(rng.bit_generator.state))),
                           counters=np.array(json.dumps(counters)))
                counters["artifact_write_seconds"] = time.perf_counter() - write_started
                recorded_seconds += (counters["generation_seconds"] + counters["density_jacobian_seconds"]
                                     + counters["artifact_write_seconds"])
            state["chunks"].append(dict(start=start, stop=start + count, path=str(destination.relative_to(folder)), counters=counters))
            state.update(pairs=start + count, rng=json_value(rng.bit_generator.state))
            atomic_json(path, state)
        self._last_generation_overhead = max(0.0, time.perf_counter() - phase_started - recorded_seconds)
        return state

    def _slices(self, role, batch, start, stop):
        folder = self._role_directory(role, batch)
        state = _read_json(folder / "state.json")
        if stop > state["pairs"]:
            raise ValueError("请求 bank 超出已保存前缀")
        for chunk in state["chunks"]:
            left, right = max(start, chunk["start"]), min(stop, chunk["stop"])
            if left >= right:
                continue
            read_started = time.perf_counter()
            with np.load(folder / chunk["path"], allow_pickle=False) as raw:
                selected = slice(left - chunk["start"], right - chunk["start"])
                data = {key: raw[key][selected] for key in ("uniform", "y", "valid", "region", "ids", "log_pre", "log_jac")}
            data.update(start=left, stop=right, chunk_start=chunk["start"], chunk_stop=chunk["stop"])
            data["read_seconds"] = time.perf_counter() - read_started
            yield data

    def _source_values(self, role, batch, data, required, phase):
        required = tuple(sorted(set(required)))
        self._last_source_actual_seconds = 0.0
        if not required:
            return {}
        folder = self._role_directory(role, batch) / "sources"
        folder.mkdir(exist_ok=True)

        path = folder / f"{data['chunk_start']:012d}-{data['chunk_stop']:012d}.npz"
        event_path = path.with_suffix(".json")
        size = 2 * (data["chunk_stop"] - data["chunk_start"])
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                values, known = saved["values"].copy(), saved["known"].copy()
                events = json.loads(str(saved["events"]))
            if event_path.exists():
                events = _read_json(event_path)
        else:
            values, known, events = np.zeros((size, 4)), np.zeros((size, 4), dtype=bool), []
        offset = 2 * (data["start"] - data["chunk_start"])
        rows = np.arange(offset, offset + 2 * (data["stop"] - data["start"]))
        flat_y, flat_ids = data["y"].reshape(-1, self.base.dimension), data["ids"].ravel()
        legal = data["valid"].ravel()
        for source in required:
            missing = legal & ~known[rows, source]
            if missing.any():
                begin = time.perf_counter()
                result = self.source_query(flat_y[missing], flat_ids[missing], role, (source,))
                if isinstance(result, dict):
                    output = np.asarray(result[source] if source in result else result[str(source)], dtype=float)
                else:
                    result = np.asarray(result, dtype=float)
                    output = result[:, source] if result.ndim == 2 and result.shape[1] == 4 else result.reshape(-1)
                duration = time.perf_counter() - begin
                if output.shape != (int(missing.sum()),) or not np.isfinite(output).all():
                    raise ValueError("bank 来源查询失败或维数/单位接口不符")
                values[rows[missing], source] = output
                known[rows[missing], source] = True
                owner = getattr(self.source_query, "__self__", self.source_query)
                cost = getattr(owner, "last_source_request", None)
                charged, requested, executed = duration, None, None
                if cost is not None:
                    requested = float(cost["requested_source_seconds"])
                    executed = float(cost["executed_source_seconds"])
                    charged = duration - executed + requested
                    if min(requested, executed) < 0 or charged < -1e-9 * max(1.0, duration, requested, executed):
                        raise ValueError("来源缓存成本不能形成非负独立部署时间")
                    charged = max(0.0, charged)
                events.append(dict(source=source, count=int(missing.sum()), seconds=duration,
                                   actual_seconds=duration, charged_seconds=charged,
                                   requested_source_seconds=requested, executed_source_seconds=executed,
                                   cache_accounting="measured_cached_requests" if cost is not None else "direct_callback_without_cache_report",
                                   pair_start=data["start"], pair_stop=data["stop"], phase=phase))
                atomic_npz(path, values=values, known=known, events=np.array(json.dumps(events)))
                full_seconds = time.perf_counter() - begin
                events[-1].update(seconds=full_seconds, actual_seconds=full_seconds,
                                  charged_seconds=full_seconds - (executed or 0.0) + (requested or 0.0),
                                  cache_write_and_binding_seconds=full_seconds - duration)
                self._last_source_actual_seconds += full_seconds
                atomic_json(event_path, events)
        return {source: values[rows, source].copy() for source in required}

    def _data(self, role, batch, start, stop, *, required=(0, 1, 2, 3), phase="optimization"):
        chunks = {key: [] for key in ("y", "region", "log_pre", "log_jac", "source_u", "ids")}
        for data in self._slices(role, batch, start, stop):
            sources = self._source_values(role, batch, data, required, phase)
            n = 2 * (data["stop"] - data["start"])
            chunks["y"].append(data["y"].reshape(n, -1))
            for key in ("region", "log_pre", "log_jac", "ids"):
                chunks[key].append(data[key].ravel())
            chunks["source_u"].append(np.column_stack([sources.get(i, np.zeros(n)) for i in range(4)]))
        values = {key: np.concatenate(value, axis=0) for key, value in chunks.items()}
        return CalibrationData(values["y"], values["region"], np.zeros(len(values["y"])),
                               values["log_pre"], values["log_jac"], values["source_u"], values["ids"],
                               role="optimization_bank")

    def prepare_calibration_bank(self):
        total = self.looks[0] // 2
        self._ensure_pairs("calibration_bank", 0, total)
        partition_path = self.directory / "calibration-partition.json"
        if partition_path.exists():
            partition = _read_json(partition_path)
        else:
            count, end = 0, None
            for data in self._slices("calibration_bank", 0, 0, total):
                hits = np.cumsum(data["valid"].sum(axis=1)) + count
                reached = np.flatnonzero(hits >= self.settings["dictionary_size"])
                if len(reached):
                    end = data["start"] + int(reached[0]) + 1
                    break
                count = int(hits[-1])
            if end is None:
                raise ValueError("dictionary_unresolved：首 bank 合法点不足，不借后续角色补齐")
            middle = end + (total - end) // 2
            if total - middle < 2 or middle == end:
                raise ValueError("首 bank 无法保留独立优化和至少两个证书 pairs")
            partition = dict(dictionary_pair_stop=end, optimization_pair_slice=[end, middle],
                             certificate_pair_slice=[middle, total], dictionary_size=self.settings["dictionary_size"],
                             first_proposals=self.looks[0])
            atomic_json(partition_path, partition)
        if self.dictionary is None:
            data = self._data("calibration_bank", 0, 0, partition["dictionary_pair_stop"], phase="dictionary")
            rows = np.flatnonzero(np.isin(data.region, (0, 1)))[:self.settings["dictionary_size"]]
            self.dictionary = Dictionary.fit(data.y[rows], data.source_u[rows], data.log_pre[rows], data.log_jac[rows],
                                             np.column_stack((self.base.lower, self.base.upper)), self.base.periodic,
                                             data.sample_ids[rows])
            atomic_json(self.directory / "dictionary.json", self.dictionary.to_dict())
        start, stop = partition["optimization_pair_slice"]
        optimization = self._data("calibration_bank", 0, start, stop, phase="optimization")
        masses = np.array([(optimization.region == region).mean() for region in (0, 1)])
        if np.any(masses <= 0):
            raise ValueError("optimization_bank_unresolved：优化半 bank 缺少区域")
        return dict(dictionary=self.dictionary, optimization=optimization, base_mass_point=masses,
                    initial_bank=partition, counters=self._costs("calibration_bank", 0, total))

    calibration_infrastructure = prepare_calibration_bank

    def _features(self, candidates, data, sources):

        y = data["y"].reshape(-1, self.base.dimension)
        n = len(y)
        region, lp, lj = data["region"].ravel(), data["log_pre"].ravel(), data["log_jac"].ravel()
        nonbase = [c for c in candidates if len(c.alpha)]
        events, geometry, source_features, differences = [], {}, {}, {}
        if nonbase:
            begin = time.perf_counter()
            d2 = cdist(embedding(y, self.dictionary.bounds, self.dictionary.periodic),
                       self.dictionary.center_embedding, "sqeuclidean")
            events.append(dict(component="geometry_distance", candidates=[c.name for c in nonbase], seconds=time.perf_counter() - begin))
        for bandwidth in sorted({c.bandwidth_index for c in nonbase}):
            begin = time.perf_counter()
            h = self.dictionary.h0 * (0.5, 1.0, 2.0)[bandwidth]
            geometry[bandwidth] = np.exp(-d2 / (2 * h * h)) - self.dictionary.rbf_means[bandwidth]
            events.append(dict(component=f"geometry_bandwidth_{bandwidth}", candidates=[c.name for c in nonbase if c.bandwidth_index == bandwidth], seconds=time.perf_counter() - begin))
        result = {}
        for c in candidates:
            begin = time.perf_counter()
            if not len(c.alpha):
                result[c.name] = np.empty((len(data["y"]), 2, 0))
                continue
            key = (c.source, c.beta_index)
            if key not in source_features:
                energy = (np.mean([sources[j] - self.dictionary.source_anchor[j] for j in range(4)], axis=0)
                          if c.source == 4 else sources[c.source] - self.dictionary.source_anchor[c.source])
                raw = TEMPERATURES[c.beta_index] * energy
                raw = raw - (lj - self.dictionary.anchor_log_jac) + (lp - self.dictionary.anchor_log_pre)
                scale = self.dictionary.equal_source_scale if c.source == 4 else self.dictionary.source_scales[c.source]
                source_features[key] = np.tanh(raw / scale) if scale else np.zeros(n)
                owners = [other.name for other in nonbase if (other.source, other.beta_index) == key]
                events.append(dict(component=f"source_{key[0]}_beta_{key[1]}", candidates=owners, seconds=time.perf_counter() - begin))
            indices = ((0, 1) if c.variant in ("mv", "energy", "stacking") else
                       (0,) if c.variant == "same_family" else (1,) if c.variant == "cross_family" else ())
            assembly_started, difference_seconds = time.perf_counter(), 0.0
            columns = [source_features[key][:, None], geometry[c.bandwidth_index], (region == 0)[:, None].astype(float)]
            for index in indices:
                if index not in differences:
                    begin = time.perf_counter()
                    raw = sources[0] - sources[index + 1] - self.dictionary.difference_anchor[index]
                    scale = self.dictionary.difference_scales[index]
                    differences[index] = np.tanh(raw / scale) if scale else np.zeros(n)
                    owners = [other.name for other in nonbase if other.variant in ("mv", "energy", "stacking") or other.variant == ("same_family" if index == 0 else "cross_family")]
                    duration = time.perf_counter() - begin
                    difference_seconds += duration
                    events.append(dict(component=f"difference_{index}", candidates=owners, seconds=duration))
                columns.append(differences[index][:, None])
            phi = np.concatenate(columns, axis=1)
            if phi.shape[1] != len(c.alpha) or np.max(np.abs(phi), initial=0) > 1 + 1e-12:
                raise ValueError("候选参数与冻结有界特征不一致")
            result[c.name] = phi.reshape(len(data["y"]), 2, -1)
            events.append(dict(component="candidate_assembly", candidates=[c.name],
                               seconds=max(0.0, time.perf_counter() - assembly_started - difference_seconds)))
        return result, events

    def _costs(self, role, batch, stop):
        folder = self._role_directory(role, batch)
        state = _read_json(folder / "state.json")
        chunks = [c for c in state["chunks"] if c["stop"] <= stop]
        source_events = []
        source_folder = folder / "sources"
        if source_folder.exists():
            for path in sorted(source_folder.glob("*.npz")):
                if path.with_suffix(".json").exists():
                    values = _read_json(path.with_suffix(".json"))
                else:
                    with np.load(path, allow_pickle=False) as saved:
                        values = json.loads(str(saved["events"]))
                source_events.extend(e for e in values if e["pair_stop"] <= stop)
        return dict(proposals=2 * stop, generation=[dict(pair_start=c["start"], pair_stop=c["stop"], **c["counters"]) for c in chunks],
                    source_events=source_events)

    def evaluate(self, candidates, role, batch=0, *, method_requirements=None, force_all_looks=False,
                 stop_callback=None, stop_identity=None):
        if role in ("calibration", "validation", "production"):
            role += "_bank"
        candidate_list = list(candidates.values()) if isinstance(candidates, dict) else list(candidates)
        candidate_list = [c if isinstance(c, Candidate) else Candidate.from_dict(c) for c in candidate_list]
        if not candidate_list or len({c.name for c in candidate_list}) != len(candidate_list):
            raise ValueError("常数候选必须非空且名称唯一")
        for candidate in candidate_list:
            if (not re.fullmatch(r"[A-Za-z0-9_-]+", candidate.name) or
                    np.asarray(candidate.alpha).ndim != 1 or not np.isfinite(candidate.alpha).all() or
                    np.linalg.norm(candidate.alpha, 1) > 2 + 1e-12 or
                    candidate.source not in range(5) or candidate.beta_index not in range(3) or
                    candidate.bandwidth_index not in range(3)):
                raise ValueError("候选名称、有限系数、L1约束或冻结网格索引不合法")
        if stop_callback is not None and (not callable(stop_callback) or not isinstance(stop_identity, dict)):
            raise ValueError("规划停止回调必须同时提供可序列化的固定输入身份字典")
        if stop_callback is None and stop_identity is not None:
            raise ValueError("没有停止回调时不能登记回调输入身份")
        requirements = {"ss": {"base", "ss"}, "mv": {"base", "ss", "mv"}} if method_requirements is None else {
            method: set(names) for method, names in method_requirements.items()}
        if method_requirements is not None and (set(requirements) != {"ss", "mv"} or
                any(not names or not names.issubset({c.name for c in candidate_list}) for names in requirements.values())):
            raise ValueError("正式方法的常数依赖须为实际候选的非空子集")
        if self.dictionary is None and any(len(c.alpha) for c in candidate_list):
            raise ValueError("先冻结校准字典，再评价有界候选")
        if self.box is None:
            return dict(status="uncertified_missing_interior_boxes", point_gate=False, certificates={},
                        five_percent_gate="unresolved_missing_full_algorithm_bound", looks=[], counters={})
        folder = self._role_directory(role, batch)
        folder.mkdir(parents=True, exist_ok=True)
        frozen = json_value([{key: getattr(c, key) for key in ("name", "alpha", "source", "beta_index", "bandwidth_index", "variant")} for c in candidate_list])
        if (folder / "candidates.json").exists() and _read_json(folder / "candidates.json") != frozen:
            raise ValueError("候选在证书 bank 开始后发生改变")
        if not (folder / "candidates.json").exists():
            atomic_json(folder / "candidates.json", frozen)
        evaluation = dict(method_requirements={method: sorted(names) for method, names in requirements.items()},
                          force_all_looks=bool(force_all_looks), callback=stop_callback is not None,
                          stop_identity=json_value(stop_identity))
        evaluation_path = folder / "evaluation.json"
        changed = False
        if evaluation_path.exists():
            previous = _read_json(evaluation_path)
            previous.setdefault("callback", False)
            previous.setdefault("stop_identity", None)
            changed = previous != evaluation

            if changed and not all((folder / f"look-{look}.json").is_file() for look in range(len(self.looks))):
                raise ValueError("常数 bank 的停止权限或方法依赖改变，且既有输出没有覆盖全部预定查看")
        if not evaluation_path.exists() or changed:
            atomic_json(folder / "evaluation.json", evaluation)
        if (folder / "result.json").exists() and stop_callback is None and not changed:
            return _read_json(folder / "result.json")
        self._ensure_pairs(role, batch, self.looks[0] // 2)
        initial_generation_overhead = self._last_generation_overhead
        if role == "calibration_bank":
            if not (self.directory / "calibration-partition.json").exists():
                raise ValueError("校准 bank 必须先做字典/优化/证书分区")
            partition = _read_json(self.directory / "calibration-partition.json")
            opt_start, opt_stop = partition["optimization_pair_slice"]
            cert_start = partition["certificate_pair_slice"][0]
        else:
            opt_start, opt_stop = 0, self.looks[0] // 4
            cert_start = opt_stop
        controls, timing = self._controls(candidate_list, role, batch, opt_start, opt_stop)
        looks, first_pass = [], {c.name: None for c in candidate_list}
        method_stops = {"ss": None, "mv": None}
        callback_stopped_at = None
        for look, proposals in enumerate(self.looks):
            stop = proposals // 2
            self._ensure_pairs(role, batch, stop)
            generation_overhead = self._last_generation_overhead + (initial_generation_overhead if look == 0 else 0.0)
            paths, feature_events, stream_overhead = self._certificate_rows(candidate_list, controls, role, batch, cert_start, stop)
            certs, cert_seconds = {}, {}
            look_path = folder / f"look-{look}.json"
            if look_path.exists():
                result = _read_json(look_path)
                certs, cert_seconds = result["certificates"], result["certificate_seconds"]
            else:
                delta = self.settings["delta"] / (len(candidate_list) * len(self.looks))
                for candidate in candidate_list:
                    begin = time.perf_counter()
                    certs[candidate.name] = certify_streaming_constants(paths[candidate.name], controls[candidate.name],
                                                                       delta, self.settings["point_tolerance"])
                    cert_seconds[candidate.name] = time.perf_counter() - begin
                collection_started = time.perf_counter()
                counters = self._costs(role, batch, stop)
                collection_seconds = time.perf_counter() - collection_started
                result = dict(proposals=proposals, certificate_pairs=stop - cert_start, certificates=certs,
                              certificate_seconds=cert_seconds, feature_events=feature_events,
                              overhead_events=[dict(component="generation_state_io", seconds=generation_overhead),
                                               dict(component="certificate_stream_management", seconds=stream_overhead),
                                               dict(component="cost_trace_collection", seconds=collection_seconds)],
                              counters=counters, delta_this_bank_family=self.settings["delta"])
                atomic_json(look_path, result)
            looks.append(result)
            for name, certificate in certs.items():
                if certificate["point_gate"] and first_pass[name] is None:
                    first_pass[name] = look
            names = set(certs)
            for method, required in requirements.items():
                if required.issubset(names) and method_stops[method] is None and all(certs[name]["point_gate"] for name in required):
                    method_stops[method] = look
            callback_satisfied = bool(stop_callback(certs, look)) if stop_callback is not None else False
            if callback_satisfied and callback_stopped_at is None:
                callback_stopped_at = look
            should_stop = callback_satisfied if stop_callback is not None else all(certificate["point_gate"] for certificate in certs.values())
            if not force_all_looks and should_stop:
                break
        passed = all(certificate["point_gate"] for certificate in certs.values())
        complete_timing = ("common_overhead_seconds" in timing
            and all("overhead_events" in record for record in looks)
            and all("artifact_write_seconds" in event for event in looks[-1]["counters"]["generation"])
            and all("cache_write_and_binding_seconds" in event for event in looks[-1]["counters"]["source_events"]))
        result = dict(status="ok" if passed else "constant_precision_unresolved", point_gate=passed,
                      certificates=certs, looks=looks, candidate_first_pass=first_pass, method_stops=method_stops,
                      controls_seconds=timing, counters=looks[-1]["counters"],
                      evaluation=evaluation,
                      timing_scope="algorithm_components_and_block_overheads" if complete_timing else "legacy_partial_timing",
                      callback_stopped_at=callback_stopped_at,
                      replayed_completed_look_set=bool(changed),
                      five_percent_gate="unresolved_missing_full_algorithm_bound",
                      delta_semantics="本次 bank 中全部候选、区域、五次查看的总错误率；跨 bank 额度由调用者分配")
        atomic_json(folder / "result.json", result)
        return json_value(result)

    def _controls(self, candidates, role, batch, start, stop):
        phase_started = time.perf_counter()
        folder = self._role_directory(role, batch)
        path = folder / "controls.json"
        if path.exists():
            saved = _read_json(path)
            result = {}
            for name, values in saved["controls"].items():
                for field in ("coefficients", "shrinkage", "exact_floor", "floor_error"):
                    values[field] = np.asarray(values[field])
                if values["exact_volumes"] is not None:
                    values["exact_volumes"] = tuple(values["exact_volumes"])
                result[name] = PositiveControls(**values)
            return result, saved["timing"]
        totals, controls, count = {}, {}, 0
        timings = {c.name: 0.0 for c in candidates}
        source_actual = 0.0
        feature_events = []
        required = sorted(set(source for c in candidates for source in c.required_sources()))
        for data in self._slices(role, batch, start, stop):
            sources = self._source_values(role, batch, data, required, "controls")
            source_actual += self._last_source_actual_seconds
            features, events = self._features(candidates, data, sources)
            feature_events.extend([dict(pair_start=data["start"], pair_stop=data["stop"], **event) for event in events])
            inside = _inside(data["y"], self.box["bounds"])
            pairs = data["stop"] - data["start"]
            for c in candidates:
                begin = time.perf_counter()
                fitted = fit_positive_controls(features[c.name], data["region"], data["log_pre"], data["uniform"],
                                                inside, self.box["volumes"], self.box["global_volume"], c.alpha,
                                                exact_volumes=self.box["exact_volumes"])
                totals[c.name] = totals.get(c.name, np.zeros_like(fitted.coefficients)) + pairs * fitted.coefficients
                controls[c.name] = fitted
                timings[c.name] += time.perf_counter() - begin
            count += pairs
        for name, control in controls.items():
            begin = time.perf_counter()
            control.coefficients = totals[name] / count
            maximum = np.maximum(-control.coefficients / 12, control.coefficients / 6).sum(axis=0)
            control.shrinkage = np.minimum(1, np.divide(control.exact_floor - control.floor_error, 2 * maximum,
                                                       out=np.ones(2), where=maximum > 0))
            timings[name] += time.perf_counter() - begin
        timings["shared_feature_events"] = feature_events
        child_seconds = source_actual + sum(timings[c.name] for c in candidates) + sum(event["seconds"] for event in feature_events)
        timings["common_overhead_seconds"] = max(0.0, time.perf_counter() - phase_started - child_seconds)
        atomic_json(path, dict(controls={name: c.to_dict() for name, c in controls.items()}, timing=timings,
                              optimization_pair_slice=[start, stop], pairs=count))
        return controls, timings

    def _certificate_rows(self, candidates, controls, role, batch, start, stop):
        phase_started, recorded_seconds = time.perf_counter(), 0.0
        folder = self._role_directory(role, batch) / "certificate"
        folder.mkdir(exist_ok=True)
        paths, events = {c.name: [] for c in candidates}, []
        for data in self._slices(role, batch, start, stop):
            prefix = f"{data['start']:012d}-{data['stop']:012d}"
            metadata_path = folder / f"{prefix}.json"
            destinations = {c.name: folder / f"{c.name}-{prefix}.npy" for c in candidates}
            if metadata_path.exists() and all(path.exists() for path in destinations.values()):
                events.extend(_read_json(metadata_path)["events"])
            else:
                required = sorted(set(source for c in candidates for source in c.required_sources()))
                sources = self._source_values(role, batch, data, required, "certificate")
                recorded_seconds += self._last_source_actual_seconds
                features, component_events = self._features(candidates, data, sources)
                inside = _inside(data["y"], self.box["bounds"])
                for c in candidates:
                    begin = time.perf_counter()
                    values, _, _ = positive_constant_samples(features[c.name], data["region"], data["log_pre"],
                                                              data["uniform"], inside, self.box["volumes"],
                                                              self.box["global_volume"], c.alpha, controls[c.name])
                    _save_npy(destinations[c.name], values)
                    component_events.append(dict(component="positive_T", candidates=[c.name], seconds=time.perf_counter() - begin))
                component_events = [dict(pair_start=data["start"], pair_stop=data["stop"], **event) for event in component_events]
                recorded_seconds += sum(event["seconds"] for event in component_events)
                atomic_json(metadata_path, dict(events=component_events))
                events.extend(component_events)
            for name, path in destinations.items():
                paths[name].append(path)
        return paths, events, max(0.0, time.perf_counter() - phase_started - recorded_seconds)


def _iter_values(paths, region=None, negate=False):
    for path in paths:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("证书 T 文件形状错误")
        for start in range(0, len(values), 8192):
            block = np.asarray(values[start:start + 8192])
            if region is not None:
                block = block[:, region]
            yield -block if negate else block


def _capital(paths, region, lower, upper, mu, positive):
    if not positive:
        lower, upper, mu = -upper, -lower, -mu
    logs = np.zeros(16)
    for block in _iter_values(paths, region, negate=not positive):
        if mu == lower:
            if np.any(block > lower):
                return np.inf
            ratio = np.zeros_like(block)
        else:
            ratio = (block - lower) / (mu - lower)
        logs += np.array([np.log1p(gamma * (ratio - 1)).sum() for gamma in GAMMAS])
    return float(logsumexp(logs) - np.log(16))


def _capital_compare(paths, region, lower, upper, mu, positive, threshold):
    if not positive:
        lower, upper, mu = -upper, -lower, -mu
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            for bits in (128, 256, 512):
                mp.iv.prec = bits
                capital = mp.iv.mpf(0)
                denominator = mp.iv.mpf(float(mu)) - mp.iv.mpf(float(lower))
                for gamma in GAMMAS:
                    total = mp.iv.mpf(0)
                    for block in _iter_values(paths, region, negate=not positive):
                        for value in block:
                            if mu == lower and value > lower:
                                return 1
                            ratio = mp.iv.mpf(0) if mu == lower else (mp.iv.mpf(float(value)) - mp.iv.mpf(float(lower))) / denominator
                            total += mp.iv.log(1 - mp.iv.mpf(float(gamma)) + mp.iv.mpf(float(gamma)) * ratio)
                    capital += mp.iv.exp(total) / 16
                boundary = mp.iv.mpf(float(threshold))
                if capital.a > boundary.b:
                    return 1
                if capital.b < boundary.a:
                    return -1
            return 0
        finally:
            mp.iv.prec = previous


def _stream_interval(paths, region, lower, upper, delta):
    if not 0 < delta < 1 or lower >= upper:
        raise ValueError("流式常数区间需要有效错误率与正宽范围")
    count = 0
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            total, squares = mp.iv.mpf(0), mp.iv.mpf(0)
            for block in _iter_values(paths, region):
                if not np.isfinite(block).all() or np.any(block < lower) or np.any(block > upper):
                    raise ValueError("T 超出正值结构证书")
                for value in block:
                    value = mp.iv.mpf(float(value))
                    total += value
                    squares += value * value
                count += len(block)
            if count < 2:
                raise ValueError("证书至少两个独立 pairs")
            mean = total / count
            variance = (squares - total * total / count) / (count - 1)
            variance = mp.iv.mpf([max(0.0, _iv_float(variance, False)), max(0.0, _iv_float(variance, True))])
            logterm = mp.iv.log(8 / mp.iv.mpf(float(delta)))
            radius = mp.iv.sqrt(2 * variance * logterm / count) + 7 * (mp.iv.mpf(upper) - mp.iv.mpf(lower)) * logterm / (3 * (count - 1))
            eb = Interval(max(lower, _iv_float(mean - radius, False)), min(upper, _iv_float(mean + radius, True)))
        finally:
            mp.iv.prec = previous
    threshold = 4 / delta
    output, status = [lower, upper], "ok"
    for endpoint, positive in ((0, True), (1, False)):
        outside = lower if positive else upper
        if _capital(paths, region, lower, upper, outside, positive) < np.log(threshold):
            output[endpoint] = outside
            continue
        lo, hi = lower, upper
        for _ in range(60):
            midpoint = lo + (hi - lo) / 2
            above = _capital(paths, region, lower, upper, midpoint, positive) >= np.log(threshold)
            if above == positive:
                lo = midpoint
            else:
                hi = midpoint
            if hi - lo <= (upper - lower) * 2**-52:
                break
        candidate = lo if positive else hi
        displacement = max((upper - lower) * 2**-52, abs(candidate) * 2**-52, np.finfo(float).tiny)
        for _ in range(32):
            candidate = max(lower, candidate - displacement) if positive else min(upper, candidate + displacement)
            if _capital_compare(paths, region, lower, upper, candidate, positive, threshold) == 1:
                break
            if candidate == outside:
                status = "numerically_unresolved_outer_bound"
                break
            displacement *= 2
        else:
            candidate, status = outside, "numerically_unresolved_outer_bound"
        output[endpoint] = candidate
    low, high = max(eb.low, output[0]), min(eb.high, output[1])
    if low > high:
        return Interval(eb.low, eb.high, "incompatible_certificate")
    return Interval(float(np.nextafter(low, -np.inf)), float(np.nextafter(high, np.inf)), status)


def certify_streaming_constants(paths, controls, delta, point_tolerance=0.002):

    lower, upper = controls.exact_floor / 2, np.exp(controls.r) + 2 * controls.exact_floor
    raw = [_stream_interval(paths, region, float(np.nextafter(lower[region], 0.0)),
                            float(np.nextafter(upper[region], np.inf)), delta / 2) for region in (0, 1)]
    intervals = [Interval(float(np.nextafter(value.low - controls.floor_error[region], 0.0)),
                          float(np.nextafter(value.high + controls.floor_error[region], np.inf)), value.status)
                 for region, value in enumerate(raw)]
    count, mean, centered_sum = 0, np.zeros(2), np.zeros((2, 2))
    adjacent_sum, adjacent_count, pending = np.zeros(2), 0, None
    for values in _iter_values(paths):
        n = len(values)
        block_mean = values.mean(axis=0)
        centered = values - block_mean
        delta_mean = block_mean - mean
        centered_sum += centered.T @ centered + np.outer(delta_mean, delta_mean) * (count * n / (count + n))
        mean += delta_mean * n / (count + n)
        count += n
        pairs = values if pending is None else np.concatenate((pending[None], values))
        even = len(pairs) - len(pairs) % 2
        adjacent_sum += np.sum((pairs[1:even:2] - pairs[:even:2]) ** 2 / 2, axis=0)
        adjacent_count += even // 2
        pending = pairs[-1].copy() if len(pairs) % 2 else None
    log_point = float(np.log(mean[0] / mean[1]))
    log_interval = Interval(float(np.nextafter(np.log(intervals[0].low / intervals[1].high), -np.inf)),
                            float(np.nextafter(np.log(intervals[0].high / intervals[1].low), np.inf)))
    error = max(log_point - log_interval.low, log_interval.high - log_point)
    status = "ok" if all(interval.status == "ok" for interval in intervals) else "incompatible_certificate"
    return dict(estimates=mean.tolist(), intervals=[interval.to_dict() for interval in intervals],
                covariance=(centered_sum / (count - 1) / count).tolist(), log_ratio=log_point,
                log_ratio_interval=log_interval.to_dict(), point_error=error,
                point_gate=bool(error <= point_tolerance and status == "ok"), status=status,
                pair_count=count, controls=controls.to_dict(), structural_support=[lower.tolist(), upper.tolist()],
                adjacent_variance_estimate=(adjacent_sum / adjacent_count).tolist() if adjacent_count else None,
                adjacent_variance_pairs=adjacent_count,
                five_percent_gate="unresolved_missing_full_algorithm_bound")
