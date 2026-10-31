from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import fcntl
import json
import math
import os
import resource
import sqlite3
import time
import traceback
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import numpy as np


class RunError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(json_value(value), stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_npz(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


ROLE_CODES = {
    "dictionary": 10, "calibration_bank": 11, "validation_bank": 12,
    "production_bank": 13, "calibration": 20, "validation": 21,
    "production": 22, "reference_pilot": 30, "reference": 31,
    "reference_cheap": 32, "flow": 40, "controlled": 50,
}


def random_stream(seed: int, molecule: int, group: int, role: str,
                  batch: int = 0, method: int = 0, region: int | None = None) -> np.random.Generator:
    if role not in ROLE_CODES:
        raise ValueError(f"未登记的独立随机流角色：{role}")
    entropy = [seed, molecule, group, ROLE_CODES[role], batch, method]
    if region is not None:
        if region not in (0, 1):
            raise ValueError("区域随机流仅允许 C=0、O=1")
        entropy += [100, region]
    sequence = np.random.SeedSequence(entropy)
    return np.random.Generator(np.random.PCG64DXSM(sequence))


class RunStore:


    def __init__(self, directory: str | Path, config: dict):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / ".run.lock").open("a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock.close()
            raise RunError("run_busy", "相同运行目录正在使用，不能并发重算同一批次") from exc
        try:
            manifest = self.directory / "run.json"
            if manifest.exists():
                self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
                if self.manifest["config"] != json_value(config):
                    raise RunError("config_changed", "配置与已冻结运行不同，请为不同实验指定新目录")
            else:
                self.manifest = {"schema": 1, "created_at": utc_now(), "config": json_value(config), "stages": {}}
                atomic_json(manifest, self.manifest)
            self.costs = CostLedger(self.directory / "events.sqlite")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if hasattr(self, "costs"):
            self.costs.close()
        if not self._lock.closed:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def stage(self, name: str, operation, *, dependencies: tuple[str, ...] = (), resume_running: bool = False):
        if not name or Path(name).is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
            raise ValueError("阶段名必须是运行目录内的相对名称")
        if len(set(dependencies)) != len(dependencies) or name in dependencies:
            raise ValueError("阶段依赖不能重复或包含自身")
        stages = self.manifest["stages"]
        previous = stages.get(name, {})
        if previous and set(previous.get("dependencies", ())) != set(dependencies):
            raise RunError("dependencies_changed", f"阶段 {name} 的冻结依赖发生变化")
        if previous.get("status") == "running" and not resume_running:
            raise RunError("stage_interrupted", f"阶段 {name} 状态不明；需显式恢复，并先核对外部计算记录")
        for dependency in dependencies:
            if stages.get(dependency, {}).get("status") != "complete":
                raise RunError("dependency_missing", f"{name} 需要已完成的 {dependency}")
        output = self.directory / "stages" / f"{name}.json"
        if stages.get(name, {}).get("status") == "complete":
            if not output.is_file():
                raise RunError("artifact_missing", f"阶段 {name} 的输出缺失，禁止静默重建已冻结结果")
            return json.loads(output.read_text(encoding="utf-8"))
        attempts = stages.get(name, {}).get("attempts", 0) + 1
        stages[name] = {"status": "running", "attempts": attempts, "started_at": utc_now(),
                        "dependencies": list(dependencies)}
        atomic_json(self.directory / "run.json", self.manifest)
        try:
            result = operation()
            atomic_json(output, result)
        except BaseException as error:
            stages[name].update(status="failed", finished_at=utc_now(),
                                error_code=getattr(error, "code", type(error).__name__), error=str(error))
            log = self.directory / "logs" / f"{name}-{attempts}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(traceback.format_exc(), encoding="utf-8")
            atomic_json(self.directory / "run.json", self.manifest)
            raise
        stages[name].update(status="complete", finished_at=utc_now(), output=str(output.relative_to(self.directory)))
        atomic_json(self.directory / "run.json", self.manifest)
        return json_value(result)


class CostLedger:


    def __init__(self, path: str | Path):
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY, stage TEXT NOT NULL, kind TEXT NOT NULL,
            started_at TEXT NOT NULL, wall_seconds REAL NOT NULL, cpu_seconds REAL NOT NULL,
            gpu_seconds REAL NOT NULL, success INTEGER NOT NULL, details TEXT NOT NULL)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS deployments (
            deployment TEXT NOT NULL, method TEXT NOT NULL, event_id TEXT NOT NULL,
            predecessors TEXT NOT NULL, PRIMARY KEY(deployment, method, event_id))""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS energy_cache (
            oracle TEXT NOT NULL, geometry TEXT NOT NULL, value REAL NOT NULL,
            event_id TEXT NOT NULL, PRIMARY KEY(oracle, geometry))""")
        self.connection.commit()

    def close(self):
        self.connection.close()

    def record(self, stage: str, kind: str, wall_seconds: float, *, cpu_seconds: float = 0.0,
               gpu_seconds: float = 0.0, success: bool = True, details: dict | None = None,
               event_id: str | None = None, started_at: str | None = None) -> str:
        values = [wall_seconds, cpu_seconds, gpu_seconds]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("成本必须是有限非负的实际计量")
        identifier = event_id or uuid.uuid4().hex
        self.connection.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", (
            identifier, stage, kind, started_at or utc_now(), wall_seconds, cpu_seconds,
            gpu_seconds, int(success), json.dumps(json_value(details or {}), ensure_ascii=False)))
        self.connection.commit()
        return identifier

    @contextlib.contextmanager
    def measure(self, stage: str, kind: str, *, details: dict | None = None,
                gpu_devices: int = 0) -> Iterator[dict]:
        start, cpu, stamp = time.perf_counter(), time.process_time(), utc_now()
        result = {}
        success = False
        try:
            yield result
            success = True
        finally:
            duration = time.perf_counter() - start
            result["event_id"] = self.record(stage, kind, duration,
                cpu_seconds=time.process_time() - cpu, gpu_seconds=duration * gpu_devices,
                success=success, details=details, started_at=stamp)

    def charge(self, deployment: str, method: str, event_id: str,
               predecessors: tuple[str, ...] = ()):
        if method not in {"ss", "mv"}:
            raise ValueError("正式生产方法仅为 ss 与 mv")
        if self.connection.execute("SELECT 1 FROM events WHERE id=?", (event_id,)).fetchone() is None:
            raise ValueError("计费事件不存在")
        if len(set(predecessors)) != len(predecessors) or event_id in predecessors:
            raise ValueError("成本图前驱不能重复或包含自身")
        previous = self.connection.execute("SELECT predecessors FROM deployments WHERE deployment=? AND method=? AND event_id=?",
                                           (deployment, method, event_id)).fetchone()
        parents = sorted(predecessors)
        if previous is not None:
            if sorted(json.loads(previous[0])) != parents:
                raise RunError("cost_dependencies_changed", "已计费事件的执行图依赖不能改变")
            return
        self.connection.execute("INSERT INTO deployments VALUES (?,?,?,?)",
                                (deployment, method, event_id, json.dumps(parents)))
        self.connection.commit()

    def cached_energy(self, oracle: str, geometry: str):
        return self.connection.execute("SELECT value,event_id FROM energy_cache WHERE oracle=? AND geometry=?",
                                       (oracle, geometry)).fetchone()

    def save_energy(self, oracle: str, geometry: str, value: float, event_id: str):
        if not math.isfinite(value):
            raise RunError("nonfinite_energy", "失败或非有限能量不能进入成功缓存")
        event = self.connection.execute("SELECT success FROM events WHERE id=?", (event_id,)).fetchone()
        if event is None or event[0] != 1:
            raise RunError("invalid_energy_event", "成功能量缓存必须关联已保存的成功事件")
        previous = self.cached_energy(oracle, geometry)
        if previous is not None:
            if previous != (value, event_id):
                raise RunError("energy_cache_changed", "同一查询的成功缓存不能替换")
            return
        self.connection.execute("INSERT INTO energy_cache VALUES (?,?,?,?)", (oracle, geometry, value, event_id))
        self.connection.commit()

    def summary(self) -> dict:
        rows = self.connection.execute("SELECT kind,COUNT(*),SUM(wall_seconds),SUM(cpu_seconds),SUM(gpu_seconds),SUM(1-success) FROM events GROUP BY kind").fetchall()
        research = {k: {"events": n, "wall_seconds_sum": w, "cpu_seconds": c,
                        "gpu_device_seconds": g, "failures": f} for k, n, w, c, g, f in rows}
        deployments = {}
        keys = self.connection.execute("SELECT DISTINCT deployment,method FROM deployments ORDER BY deployment,method").fetchall()
        for deployment, method in keys:
            entries = self.connection.execute("""SELECT e.id,e.wall_seconds,e.cpu_seconds,e.gpu_seconds,d.predecessors
                 FROM deployments d JOIN events e ON d.event_id=e.id WHERE d.deployment=? AND d.method=?""", (deployment, method)).fetchall()
            graph = {identifier: (wall, json.loads(parents)) for identifier, wall, _, _, parents in entries}
            duration = critical_path(graph)
            deployments[f"{deployment}/{method}"] = {"cold_start_wall_seconds": duration,
                "cpu_seconds": sum(e[2] for e in entries), "gpu_device_seconds": sum(e[3] for e in entries),
                "charged_events": len(entries)}
        return {"research_unique_events": research, "deployments": deployments,
                "interpretation": "研究事件时长之和不是重叠作业的总墙钟；部署墙钟按登记执行图的最长路径计算"}


def critical_path(graph: dict[str, tuple[float, list[str]]]) -> float:
    values, visiting = {}, set()

    def visit(key):
        if key in values:
            return values[key]
        if key in visiting:
            raise RunError("cost_graph_cycle", "部署成本图存在环")
        if key not in graph:
            raise RunError("cost_graph_missing", f"部署成本图缺少前驱事件 {key}")
        visiting.add(key)
        duration, parents = graph[key]
        if not math.isfinite(duration) or duration < 0:
            raise RunError("cost_graph_duration", "成本图节点时长必须有限且非负")
        values[key] = Fraction.from_float(float(duration)) + max((visit(parent) for parent in parents), default=Fraction(0))
        visiting.remove(key)
        return values[key]

    exact = max((visit(key) for key in graph), default=Fraction(0))
    rounded = float(exact)
    return float(np.nextafter(rounded, math.inf)) if Fraction.from_float(rounded) < exact else rounded
