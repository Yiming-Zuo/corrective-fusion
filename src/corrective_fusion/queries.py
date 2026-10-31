from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .runtime import RunError, atomic_json


class QueryRunner:
    def __init__(self, domain, sources, hf, control, output_dir, ledger, *, rt=0.59616, chunk_size=64):
        self.domain, self.sources = domain, sources
        self.hf, self.control = hf, control
        self.directory, self.ledger = Path(output_dir), ledger
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rt, self.chunk_size = rt, chunk_size
        identity_path = self.directory / "sources.json"
        previous_identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else None
        previous_files = {row["path"]: row for source in previous_identity or [] for row in source["files"]}
        source_identity = []
        for source in sources:
            paths = getattr(source, "paths", [getattr(source, "path", None)])
            files = []
            for path in paths:
                if path is None:
                    continue
                path = Path(path)
                record = {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                previous = previous_files.get(str(path), {})
                if all(previous.get(key) == record[key] for key in ("path", "bytes", "mtime_ns")) and previous.get("sha256"):
                    record["sha256"] = previous["sha256"]
                else:
                    with path.open("rb") as stream:
                        record["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                files.append(record)
            item = {"class": type(source).__name__, "files": files}
            if files:
                from importlib.metadata import PackageNotFoundError, distribution, version
                import torch
                packages = ("mace-torch", "e3nn", "ase", "matscipy") if hasattr(source, "path") else ("aimnet", "numba")
                item["runtime"] = {"numpy": np.__version__, "torch": torch.__version__}
                item["atomic_numbers"] = np.asarray(source.atomic_numbers, dtype=int).tolist()
                for package in packages:
                    try:
                        item["runtime"][package] = version(package)
                        direct = distribution(package).read_text("direct_url.json")
                        if direct:
                            item["runtime"][f"{package}_origin"] = json.loads(direct)
                    except PackageNotFoundError:
                        item["runtime"][package] = "unavailable"
            if hasattr(source, "system"):
                item["analytic_source"] = source.source
                item["coefficients"] = source.system.source_coefficients.tolist()
            source_identity.append(item)
        def scientific_identity(items):
            return [{**item, "files": [{key: value for key, value in file.items() if key not in ("bytes", "mtime_ns")}
                                        for file in item["files"]]} for item in items]
        if previous_identity is not None and scientific_identity(previous_identity) != scientific_identity(source_identity):
            raise RunError("source_identity_changed", "来源文件或解析源定义变化，不能复用已缓存预测")
        if previous_identity != source_identity:
            atomic_json(identity_path, source_identity)
        anchor = self.directory / "energy_anchor.json"
        self.anchor = json.loads(anchor.read_text(encoding="utf-8")) if anchor.exists() else None
        self.usage = {"source_points": [0, 0, 0, 0], "hf_requests": 0, "control_requests": 0}
        self.hf_reports = []
        self.ledger.connection.execute("""CREATE TABLE IF NOT EXISTS source_geometry (
            geometry TEXT PRIMARY KEY, xyz BLOB NOT NULL)""")
        self.ledger.connection.execute("""CREATE TABLE IF NOT EXISTS source_cache (
            geometry TEXT NOT NULL, source INTEGER NOT NULL, energy REAL NOT NULL,
            wall_seconds REAL NOT NULL, cpu_seconds REAL NOT NULL, event_id TEXT NOT NULL,
            PRIMARY KEY(geometry,source))""")
        self.ledger.connection.commit()
        self.last_source_request = {}

    def source_query(self, y, ids=None, role="source", required=(0, 1, 2, 3)):
        y = np.asarray(y, dtype=float)
        if not self.domain.valid(y).all():
            raise RunError("illegal_source_query", "仅合法几何可交给来源势；mask外点在采样层处理")
        xyz = self.domain.to_cartesian(y)
        geometry_ids = self.geometry_ids(xyz)
        for key, row in zip(geometry_ids, xyz):
            payload = np.ascontiguousarray(row, dtype="<f8").tobytes()
            old = self.ledger.connection.execute("SELECT xyz FROM source_geometry WHERE geometry=?", (key,)).fetchone()
            if old is not None and old[0] != payload:
                raise RunError("geometry_identity_collision", "同一几何标识对应不同坐标")
            self.ledger.connection.execute("INSERT OR IGNORE INTO source_geometry VALUES (?,?)", (key, payload))
        self.ledger.connection.commit()
        result = {}
        requested_seconds = executed_seconds = 0.0
        geometry_costs = np.zeros(len(y))
        for source_index in required:
            known = {}
            for key in set(geometry_ids):
                old = self.ledger.connection.execute("SELECT energy,wall_seconds,cpu_seconds FROM source_cache WHERE geometry=? AND source=?", (key, source_index)).fetchone()
                if old is not None:
                    known[key] = old
            missing = list(dict.fromkeys(key for key in geometry_ids if key not in known))
            index = {key: i for i, key in enumerate(geometry_ids)}
            for start in range(0, len(missing), self.chunk_size):
                keys = missing[start:start + self.chunk_size]
                block = xyz[[index[key] for key in keys]]
                tic, cpu = time.perf_counter(), time.process_time()
                success = False
                try:
                    backend = self.sources[source_index]
                    if hasattr(backend, "evaluate_with_cost"):
                        value, costs = backend.evaluate_with_cost(block)
                    else:
                        value, costs = [], []
                        for row in block:
                            point_start, point_cpu = time.perf_counter(), time.process_time()
                            value.append(float(np.asarray(backend.evaluate(row[None]))[0]))
                            costs.append({"wall_seconds": time.perf_counter() - point_start,
                                          "cpu_seconds": time.process_time() - point_cpu})
                    value = np.asarray(value, dtype=float)
                    if value.shape != (len(block),) or not np.isfinite(value).all():
                        raise RunError("source_failed", f"来源 {source_index} 非有限或输出形状异常")
                    success = True
                finally:
                    self.usage["source_points"][source_index] += len(block)
                    elapsed = time.perf_counter() - tic
                    executed_seconds += elapsed
                    event_id = self.ledger.record(role, "source_inference", elapsed,
                        cpu_seconds=time.process_time() - cpu, success=success,
                        details={"source": source_index, "points": len(block),
                                 "members_per_point": getattr(self.sources[source_index], "member_count", 1)})
                for key, energy, cost in zip(keys, value, costs):
                    known[key] = (float(energy), float(cost["wall_seconds"]), float(cost["cpu_seconds"]))
                    self.ledger.connection.execute("INSERT INTO source_cache VALUES (?,?,?,?,?,?)", (
                        key, source_index, float(energy), float(cost["wall_seconds"]), float(cost["cpu_seconds"]), event_id))
                self.ledger.connection.commit()
            result[source_index] = np.asarray([known[key][0] for key in geometry_ids]) / self.rt
            seen = set()
            for i, key in enumerate(geometry_ids):
                if key not in seen:
                    geometry_costs[i] += known[key][1]
                    seen.add(key)
        requested_seconds = float(geometry_costs.sum())
        self.last_source_request = {"requested_source_seconds": requested_seconds,
            "executed_source_seconds": executed_seconds, "per_geometry_source_seconds": geometry_costs,
            "points": len(y), "required_sources": list(required)}
        self.ledger.record(role, "source_cache_request", 0.0, details=self.last_source_request)
        return result

    @staticmethod
    def geometry_ids(xyz):

        return ["g-" + hashlib.sha256(np.ascontiguousarray(row, dtype="<f8").tobytes()).hexdigest()
                for row in xyz]

    def _evaluate(self, backend, xyz, role, kind, *, allow_partial=False):
        ids = self.geometry_ids(xyz)
        unique, positions = {}, []
        for i, key in enumerate(ids):
            if key not in unique:
                unique[key] = len(positions)
                positions.append(i)
        coordinates = np.asarray(xyz)[positions]
        keys = [ids[i] for i in positions]
        report = None
        if hasattr(backend, "evaluate_with_cost"):
            try:
                values, report = backend.evaluate_with_cost(coordinates, query_ids=keys)
            except Exception as exc:
                report = getattr(exc, "report", getattr(backend, "last_report", None))
                if report:
                    self._record_backend_report(report, role, kind)
                if not allow_partial or not report:
                    raise
                rows = {row["query_id"]: row for row in report.get("queries", [])}
                values = np.asarray([float(rows[key]["energy_kcal_mol"])
                    if key in rows and rows[key].get("status") == "completed" and rows[key].get("energy_kcal_mol") is not None
                    else np.nan for key in keys])
                report = {**report, "partial_failure_retained": True, "error": str(exc)}
            else:
                self._record_backend_report(report, role, kind)
        else:
            started = time.perf_counter()
            values, rows = [], []
            for key, coordinate in zip(keys, coordinates):
                prior = self.ledger.cached_energy(f"analytic_{kind}", key)
                if prior is not None:
                    energy, event_id = prior
                    wall = self.ledger.connection.execute("SELECT wall_seconds FROM events WHERE id=?", (event_id,)).fetchone()[0]
                    rows.append({"query_id": key, "status": "completed", "wall_seconds": wall,
                                 "attempts": [], "event_id": event_id, "reused": True,
                                 "per_query_time_status": "measured_individually"})
                    values.append(energy)
                    continue
                tic, cpu = time.perf_counter(), time.process_time()
                success = False
                failure = None
                try:
                    energy = float(np.asarray(backend.evaluate(coordinate[None]))[0])
                    success = bool(np.isfinite(energy))
                    if not success:
                        raise RunError("nonfinite_energy", "解析工程目标也不允许非有限能量")
                except Exception as error:
                    failure = error
                finally:
                    wall = time.perf_counter() - tic
                    event_id = self.ledger.record(role, f"analytic_{kind}", wall,
                        cpu_seconds=time.process_time() - cpu, success=success,
                        details={"geometry": key, "purpose": "controlled_engineering_fixture"})
                if failure is not None:
                    if not allow_partial:
                        raise failure
                    values.append(np.nan)
                    rows.append({"query_id": key, "status": "failed", "wall_seconds": wall,
                                 "attempts": [], "event_id": event_id, "reused": False,
                                 "error": str(failure), "per_query_time_status": "measured_individually"})
                    continue
                self.ledger.save_energy(f"analytic_{kind}", key, energy, event_id)
                values.append(energy)
                rows.append({"query_id": key, "status": "completed", "wall_seconds": wall,
                             "attempts": [], "event_id": event_id, "reused": False,
                             "per_query_time_status": "measured_individually"})
            values = np.asarray(values)
            report = {"queries": rows, "batch_wall_seconds": time.perf_counter() - started,
                      "executed_calls": sum(not row["reused"] for row in rows),
                      "per_query_time_status": "measured_individually",
                      "purpose": "controlled_engineering_fixture"}
        lookup = {key: float(value) for key, value in zip(keys, values)}
        return np.asarray([lookup[key] for key in ids]), report

    def _record_backend_report(self, report, role, kind):
        for row in report.get("queries", []):
            for attempt in row.get("attempts", []):
                identifier = f"{kind}-{row['query_id']}-{attempt.get('attempt', 0)}"
                if self.ledger.connection.execute("SELECT 1 FROM events WHERE id=?", (identifier,)).fetchone():
                    continue
                self.ledger.record(role, kind, float(attempt["wall_seconds"]),
                    cpu_seconds=float(attempt.get("cpu_seconds", 0.0)),
                    success=attempt["status"] == "completed", event_id=identifier,
                    details=attempt)

    def hf_values(self, y, *, role, establish_anchor=False, allow_partial=False):
        y = np.asarray(y, float)
        if not self.domain.valid(y).all():
            raise RunError("illegal_hf_query", "域外点不可交给HF，也不可替换成新合法点")
        if establish_anchor and allow_partial:
            raise ValueError("首批HF校准不能用缺失标签建立锚点")
        self.usage["hf_requests"] += len(y)
        values, report = self._evaluate(self.hf, self.domain.to_cartesian(y), role, "hf", allow_partial=allow_partial)
        self.hf_reports.append(report)
        if self.anchor is None:
            if not establish_anchor:
                raise RunError("anchor_missing", "共同能量零点应由首个校准批冻结")
            self.anchor = {"hf_kcal_mol": float(values[0]), "y": y[0].tolist(),
                           "source": "first_calibration_query", "role": role}
            atomic_json(self.directory / "energy_anchor.json", self.anchor)
        log_f = -(values - self.anchor["hf_kcal_mol"]) / self.rt + self.domain.log_jacobian(y)
        if not allow_partial and not np.isfinite(log_f).all():
            raise RunError("nonfinite_log_target", "HF目标含非有限值，保留失败而不裁权重")
        return values, log_f, report

    def control_values(self, y, *, role):
        if self.control is None:
            raise RunError("control_missing", "嵌套控制变量参考需要实际廉价势接口")
        if self.anchor is None:
            raise RunError("anchor_missing", "控制变量不能先于公共能量锚点")
        if "control_kcal_mol" not in self.anchor:
            a = np.asarray([self.anchor["y"]])
            values, _ = self._evaluate(self.control, self.domain.to_cartesian(a), "control_anchor", "control")
            self.anchor["control_kcal_mol"] = float(values[0])
            atomic_json(self.directory / "energy_anchor.json", self.anchor)
        values, report = self._evaluate(self.control, self.domain.to_cartesian(y), role, "control")
        self.usage["control_requests"] += len(y)
        log_f = -(values - self.anchor["control_kcal_mol"]) / self.rt + self.domain.log_jacobian(y)
        return values, log_f, report


class CandidateFeatures:


    def __init__(self, candidate, dictionary, base, queries, role):
        self.candidate, self.dictionary, self.base, self.queries, self.role = candidate, dictionary, base, queries, role
        self.cache = {}
        self.last_cost = {"requested_source_seconds": 0.0, "executed_source_seconds": 0.0}

    def __call__(self, y):
        y = np.asarray(y, float)
        if len(y) == 0:
            self.last_cost = {"requested_source_seconds": 0.0, "executed_source_seconds": 0.0}
            return np.empty((0, len(self.candidate.alpha)))
        if len(self.candidate.alpha) == 0:
            self.last_cost = {"requested_source_seconds": 0.0, "executed_source_seconds": 0.0}
            return np.empty((len(y), 0))
        keys = [np.ascontiguousarray(row).tobytes() for row in y]
        missing = [i for i, key in enumerate(keys) if key not in self.cache]
        self.last_cost = {"requested_source_seconds": 0.0, "executed_source_seconds": 0.0}
        if missing:
            selected = y[missing]
            values = self.queries.source_query(selected, role=self.role, required=self.candidate.required_sources())
            self.last_cost = dict(self.queries.last_source_request)
            features = self.candidate.features_partial(self.dictionary, selected, values,
                self.base.log_pre(selected), self.base.domain.log_jacobian(selected), self.base.domain.region(selected))
            for row, feature in zip(missing, features):
                self.cache[keys[row]] = feature
        return np.stack([self.cache[key] for key in keys])
