from dataclasses import dataclass, field
from itertools import product
from contextlib import nullcontext
import json
import os
import time
import math
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp

from .dictionary import Dictionary, TEMPERATURES


@dataclass
class CalibrationData:
    y: np.ndarray
    region: np.ndarray
    log_f: np.ndarray
    log_pre: np.ndarray
    log_jac: np.ndarray
    source_u: np.ndarray
    sample_ids: np.ndarray
    role: str = "calibration"

    def validate(self, require_hf=True):
        n = len(self.y)
        for name in ("region", "log_pre", "log_jac", "source_u", "sample_ids"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} 行数不匹配")
        if len(np.unique(self.sample_ids)) != n:
            raise ValueError("重复 sample_id 不能视为独立点")
        if require_hf and (len(self.log_f) != n or not np.isfinite(self.log_f).all()):
            raise ValueError("HF 失败或非有限值必须保留为失败，不能继续校准")
        if require_hf and not np.isin(self.region, (0, 1)).all():
            raise ValueError("HF 查询只能位于合法的 C/O 区域")
        return self


@dataclass(frozen=True)
class SearchGrid:
    sources: tuple = (0, 1, 2, 3)
    beta_indices: tuple = (0, 1, 2)
    bandwidth_indices: tuple = (0, 1, 2)
    penalties: tuple = (0.1, 1.0, 10.0)
    quota_numerators: tuple = (1, 2, 3, 4, 5, 6, 7)

    def items(self):
        return list(product(self.sources, self.beta_indices, self.bandwidth_indices, self.penalties, self.quota_numerators))

    @property
    def is_paper_grid(self):
        return self == SearchGrid()


@dataclass
class Candidate:
    name: str
    alpha: np.ndarray
    source: int = 0
    beta_index: int = 1
    bandwidth_index: int = 1
    rho: float = 0.0
    k: int = 4
    variant: str = "ss"
    score: float = float("nan")
    status: str = "ok"
    fold_alpha: list = field(default_factory=list)
    n_star: int | None = None
    solver: dict = field(default_factory=dict)

    def required_sources(self):
        if self.name == "base":
            return ()
        required = set() if self.source == 4 else {self.source}
        if self.variant in ("mv", "energy", "stacking"):
            required |= {0, 1, 2}
        elif self.variant == "same_family":
            required |= {0, 1}
        elif self.variant == "cross_family":
            required |= {0, 2}
        elif self.variant == "equal_energy":
            required |= {0, 1, 2, 3}
        return tuple(sorted(required))

    def features_partial(self, dictionary, y, source_u, log_pre, log_jac, region):
        if self.name == "base":
            return np.zeros((len(y), 0))
        return dictionary.transform_partial(y, source_u, log_pre, log_jac, region, source=self.source,
                                            beta_index=self.beta_index, bandwidth_index=self.bandwidth_index,
                                            variant=self.variant)

    def features(self, dictionary, data):
        if self.name == "base":
            return np.zeros((len(data.y), 0))
        return dictionary.transform(data.y, data.source_u, data.log_pre, data.log_jac, data.region,
                                    source=self.source, beta_index=self.beta_index,
                                    bandwidth_index=self.bandwidth_index, variant=self.variant)

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else [x.tolist() for x in v] if k == "fold_alpha" else v for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value["alpha"] = np.asarray(value["alpha"], dtype=float)
        value["fold_alpha"] = [np.asarray(x) for x in value.get("fold_alpha", [])]
        return cls(**value)


def project_l1(x, radius=2.0):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or radius < 0:
        raise ValueError("L1 投影输入非法")
    if radius == 0:
        return np.zeros_like(x)
    if math.fsum(np.abs(x)) <= radius:
        result = x.copy()
    else:
        u = np.sort(np.abs(x))[::-1]
        css = np.cumsum(u)
        active = np.flatnonzero(u > (css-radius)/np.arange(1, len(u)+1))
        threshold = (css[active[-1]]-radius)/(active[-1]+1)
        result = np.sign(x)*np.maximum(np.abs(x)-threshold, 0)

    safe_radius = float(np.nextafter(float(radius), 0.0))
    total = math.fsum(np.abs(result))
    while total > safe_radius:
        index = int(np.argmax(np.abs(result)))
        magnitude = max(0.0, abs(result[index])-(total-safe_radius))
        result[index] = math.copysign(float(np.nextafter(magnitude, 0.0)), result[index])
        total = math.fsum(np.abs(result))
    return result


def _weighted_moments(phi, logs):
    log_total = logsumexp(logs)
    probability = np.exp(logs-log_total)
    if np.any(probability == 0):
        raise FloatingPointError("归一化矩权重下溢；不删除该点或裁剪HF权重")
    mean = probability @ phi
    centered = phi-mean
    covariance = (centered.T * probability) @ centered
    return log_total, mean, covariance


class RiskObjective:
    def __init__(self, phi, region, log_weights, bank_phi, bank_region, quota, rho):
        self.phi, self.bank_phi = np.asarray(phi), np.asarray(bank_phi)
        self.region, self.bank_region = np.asarray(region), np.asarray(bank_region)
        self.log_weights = np.asarray(log_weights)
        self.quota, self.rho = quota, rho
        self.regional = []
        for r in (0, 1):
            x, b = self.phi[self.region == r], self.bank_phi[self.bank_region == r]
            w = self.log_weights[self.region == r]
            if len(x) < 2 or len(b) < 2:
                raise ValueError("每个训练区域及优化 bank 至少需要两个点")
            w = w-np.max(w)
            self.regional.append((x, b, w, logsumexp(w)-np.log(len(w))))

    def evaluate(self, alpha, derivatives=True):
        log_k, grads, hessians = [], [], []
        for phi, bank, log_w, log_I in self.regional:
            la = -bank @ alpha
            lb = 2*log_w+phi @ alpha
            if derivatives:
                norm_a, ma, ca = _weighted_moments(bank, la)
                norm_b, mb, cb = _weighted_moments(phi, lb)
                grads.append(mb-ma)
                hessians.append(ca+cb)
            else:
                norm_a, norm_b = logsumexp(la), logsumexp(lb)
            log_k.append(norm_a-np.log(len(bank))+norm_b-np.log(len(phi))-2*log_I)
        logs = np.asarray(log_k)+np.log([1-self.quota, self.quota])
        log_d = logsumexp(logs)
        value = float(log_d+self.rho*np.dot(alpha[1:129], alpha[1:129]))
        if not derivatives:
            return value
        pi = np.exp(logs-log_d)
        gradient = pi @ np.asarray(grads)
        hessian = sum(p*(h+np.outer(g-gradient, g-gradient)) for p, h, g in zip(pi, hessians, grads))
        gradient[1:129] += 2*self.rho*alpha[1:129]
        hessian[np.arange(1, 129), np.arange(1, 129)] += 2*self.rho
        return value, gradient, hessian


class EnergyObjective:

    def __init__(self, phi, residual, log_importance, rho):
        weights = np.exp(np.asarray(log_importance)-logsumexp(log_importance))
        if np.any(weights == 0) or not np.isfinite(weights).all():
            raise FloatingPointError("HF目标校准权重下溢或非有限")
        phi, residual = np.asarray(phi), np.asarray(residual)
        self.phi = phi-weights @ phi
        self.residual = residual-weights @ residual
        self.weights, self.rho = weights, rho
        self.hessian = 2*(self.phi.T*weights) @ self.phi
        self.hessian[np.arange(1, 129), np.arange(1, 129)] += 2*rho

    def evaluate(self, alpha, derivatives=True):
        error = self.phi @ alpha-self.residual
        value = float(self.weights @ (error*error)+self.rho*np.dot(alpha[1:129], alpha[1:129]))
        if not derivatives:
            return value
        gradient = 2*self.phi.T @ (self.weights*error)
        gradient[1:129] += 2*self.rho*alpha[1:129]
        return value, gradient, self.hessian


def fit_newton(objective, size, *, max_steps=12):
    alpha = np.zeros(size)
    record = {"steps": 0, "backtracks": 0, "status": "iteration_limit"}
    for step in range(max_steps):
        value, gradient, hessian = objective.evaluate(alpha)
        direction = solve(hessian+1e-10*np.eye(size), gradient, assume_a="pos", check_finite=True)
        delta = project_l1(alpha-direction)-alpha
        record["steps"] = step+1
        if np.linalg.norm(delta) <= 1e-8:
            record["status"] = "converged"
            break
        accepted = False
        for j in range(8):
            trial = project_l1(alpha+2.0**(-j)*delta)
            record["backtracks"] += 1
            if objective.evaluate(trial, derivatives=False) <= value+1e-12:
                alpha, accepted = trial, True
                break
        if not accepted:
            record["status"] = "stalled"
            break
    record["objective"] = objective.evaluate(alpha, derivatives=False)
    return alpha, record


def stratified_empirical_risk(phi, region, log_weights, bank_phi, bank_region, alpha, k):
    log_I, ratios = [], []
    for r in (0, 1):
        rows, banks = np.asarray(region) == r, np.asarray(bank_region) == r
        if not rows.any() or not banks.any():
            raise ValueError("风险所需区域为空")
        w = log_weights[rows]
        shift = float(np.max(w))
        centered = w-shift
        li_centered = logsumexp(centered)-np.log(len(w))
        li = shift+li_centered
        lz = logsumexp(-bank_phi[banks] @ alpha)-np.log(banks.sum())
        lk_centered = lz+logsumexp(2*centered+phi[rows] @ alpha)-np.log(len(w))
        log_I.append(li)
        ratios.append(float(np.exp(lk_centered-2*li_centered)))
    p = float(np.exp(log_I[0]-logsumexp(log_I)))
    quota = k/8
    return p*p*(1-p)**2*((ratios[0]-1)/quota+(ratios[1]-1)/(1-quota))


def folds_by_region(region, sample_ids):
    folds = np.empty(len(region), dtype=int)
    for r in (0, 1):
        indices = np.flatnonzero(np.asarray(region) == r)
        order = indices[np.argsort(np.asarray(sample_ids)[indices], kind="stable")]
        if len(order) < 8 or len(order) % 4:
            raise ValueError("每区校准数必须为四的倍数且至少八个")
        folds[order] = np.arange(len(order)) % 4
    return folds


class _SearchCheckpoint:

    def __init__(self, path, data, bank, dictionary, masses, grid, variants, energy_measure):
        self.path = None if path is None else Path(path)
        self.records = {}
        if self.path is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        meta = json.loads(json.dumps({"algorithm": "projected_newton_12x8_v1", "dictionary": dictionary.to_dict(),
                                    "grid": vars(grid), "variants": variants, "energy_measure": energy_measure,
                                    "data_role": data.role, "bank_role": bank.role}))
        arrays = {prefix+key: np.asarray(getattr(obj, key)) for prefix, obj in (("cal_", data), ("bank_", bank))
                  for key in ("y", "region", "log_f", "log_pre", "log_jac", "source_u", "sample_ids")}
        arrays["base_mass"] = np.asarray(masses)
        input_path, metadata = self.path/"inputs.npz", self.path/"configuration.json"
        if metadata.exists():
            if json.loads(metadata.read_text()) != meta:
                raise ValueError("搜索恢复配置或字典变化，不能复用既有折结果")
            with np.load(input_path, allow_pickle=False) as old:
                if set(old.files) != set(arrays) or any(not np.array_equal(old[k], value, equal_nan=True) if value.dtype.kind in "fc" else not np.array_equal(old[k], value) for k, value in arrays.items()):
                    raise ValueError("搜索恢复输入变化，不能复用既有折结果")
        else:
            np.savez_compressed(input_path, **arrays)
            temporary = self.path/"configuration.pending"
            temporary.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            temporary.replace(metadata)
        log = self.path/"folds.jsonl"
        if log.exists():
            raw = log.read_bytes()
            complete_length = raw.rfind(b"\n")+1
            if complete_length != len(raw):

                with log.open("r+b") as handle:
                    handle.truncate(complete_length)
            for line in raw[:complete_length].splitlines():
                record = json.loads(line)
                self.records[record["key"]] = record

    def get(self, key):
        return self.records.get(key)

    def put(self, key, **record):
        record = {"key": key, **record}
        self.records[key] = record
        if self.path is not None:
            with (self.path/"folds.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
                handle.flush()
                os.fsync(handle.fileno())


def fit_candidates(data, dictionary, opt_bank, base_mass, *, grid=None, variants=("ss", "mv"), progress=None, checkpoint_path=None, energy_measure=None):

    function_start, function_cpu = time.perf_counter(), time.process_time()
    data.validate()
    if data.role != "calibration" or opt_bank.role != "optimization_bank":
        raise ValueError("拟合仅可消费 calibration 和 optimization_bank")
    if np.intersect1d(data.sample_ids, opt_bank.sample_ids).size:
        raise ValueError("HF 校准与优化 bank 的随机点角色重叠")
    base_mass = np.asarray(base_mass)
    if base_mass.shape != (2,) or np.any(base_mass <= 0) or np.sum(base_mass) > 1+1e-12:
        raise ValueError("A_R(0) 必须是 q_pre 下的正区域质量")
    grid = SearchGrid() if grid is None else grid
    if "energy" in variants and energy_measure != "hf_target":
        raise ValueError("energy-fitting 的测度须显式指定 hf_target")
    checkpoint = _SearchCheckpoint(checkpoint_path, data, opt_bank, dictionary, base_mass, grid, variants, energy_measure)
    folds = folds_by_region(data.region, data.sample_ids)
    log_w = data.log_f-data.log_pre+np.log(base_mass[data.region])
    query_fractions = np.bincount(data.region, minlength=2)/len(data.region)
    log_energy_weights = log_w-np.log(query_fractions[data.region])
    blocks = dictionary.blocks(data.y, data.source_u, data.log_pre, data.log_jac, data.region)
    bank_blocks = dictionary.blocks(opt_bank.y, opt_bank.source_u, opt_bank.log_pre, opt_bank.log_jac, opt_bank.region)
    empty, bank_empty = np.zeros((len(data.y), 0)), np.zeros((len(opt_bank.y), 0))
    base_scores = []
    for k in grid.quota_numerators:
        scores = [stratified_empirical_risk(empty[folds == f], data.region[folds == f], log_w[folds == f], bank_empty, opt_bank.region, np.zeros(0), k) for f in range(4)]
        base_scores.append((float(np.mean(scores)), k))
    score0, k0 = min(base_scores)
    output = {"base": Candidate("base", np.zeros(0), k=k0, score=score0)}
    audit = {"paper_grid": grid.is_paper_grid, "grid_size": len(grid.items()), "attempted_fits": 0, "executed_fits": 0, "reused_fits": 0, "failures": [], "solver_status_counts": {},
             "timing_seconds": {}, "cpu_seconds": {}, "executed_timing_seconds": {}, "executed_cpu_seconds": {}, "reused_fit_seconds": {}}
    try:
        from threadpoolctl import threadpool_limits
        thread_context = threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        thread_context = nullcontext()
    with thread_context:
        for variant in variants:
            variant_start, variant_cpu = time.perf_counter(), time.process_time()
            reused_wall, reused_cpu = 0.0, 0.0
            best = None
            cache_key = None
            phi = bp = None
            for item_index, (source, beta, bw, rho, k) in enumerate(grid.items()):
                key = source, beta, bw
                if key != cache_key:
                    phi = Dictionary.assemble(blocks, source, beta, bw, variant)
                    bp = Dictionary.assemble(bank_blocks, source, beta, bw, variant)
                    cache_key = key
                fits, scores, reports = [], [], []
                for f in range(4):
                    train, test = folds != f, folds == f
                    audit["attempted_fits"] += 1
                    checkpoint_key = f"{variant}/{source}/{beta}/{bw}/{rho}/{k}/fold{f}"
                    saved = checkpoint.get(checkpoint_key)
                    fit_start, fit_cpu = time.perf_counter(), time.process_time()
                    try:
                        if saved is not None:
                            audit["reused_fits"] += 1
                            reused_wall += saved.get("wall_seconds", 0.0)
                            reused_cpu += saved.get("cpu_seconds", 0.0)
                            if saved["status"] == "failed":
                                raise ValueError(saved["error"])
                            alpha, record, score = np.asarray(saved["alpha"]), saved["solver"], saved["score"]
                        else:
                            audit["executed_fits"] += 1
                            objective = (EnergyObjective(phi[train], (data.log_pre-data.log_f)[train], log_energy_weights[train], rho)
                                         if variant == "energy" else RiskObjective(phi[train], data.region[train], log_w[train], bp, opt_bank.region, k/8, rho))
                            alpha, record = fit_newton(objective, phi.shape[1])
                            score = stratified_empirical_risk(phi[test], data.region[test], log_w[test], bp, opt_bank.region, alpha, k)
                        if not np.isfinite(score):
                            raise ValueError("非有限校准风险")
                        if saved is None:
                            checkpoint.put(checkpoint_key, status="completed", alpha=alpha.tolist(), solver=record, score=score,
                                           wall_seconds=time.perf_counter()-fit_start, cpu_seconds=time.process_time()-fit_cpu)
                        fits.append(alpha)
                        reports.append(record)
                        scores.append(score)
                        audit["solver_status_counts"][record["status"]] = audit["solver_status_counts"].get(record["status"], 0)+1
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                        audit["failures"].append({"variant": variant, "item": [source, beta, bw, rho, k], "fold": f, "error": str(error)})
                        if saved is None:
                            checkpoint.put(checkpoint_key, status="failed", error=str(error), wall_seconds=time.perf_counter()-fit_start, cpu_seconds=time.process_time()-fit_cpu)
                if len(scores) == 4:
                    ordering = (float(np.mean(scores)), source, beta, bw, rho, k)
                    if best is None or ordering < best[0]:
                        best = ordering, fits, reports
                if progress is not None:
                    progress(variant, item_index+1, len(grid.items()))
            if best is None:
                size = 132 if variant in ("mv", "energy", "stacking") else 131 if variant in ("same_family", "cross_family") else 130
                output[variant] = Candidate(variant, np.zeros(size), source=4 if variant == "equal_energy" else 0,
                                            variant=variant, status="undecided_all_grid_items_failed")
                audit["executed_timing_seconds"][variant] = time.perf_counter()-variant_start
                audit["timing_seconds"][variant] = audit["executed_timing_seconds"][variant]+reused_wall
                audit["executed_cpu_seconds"][variant] = time.process_time()-variant_cpu
                audit["cpu_seconds"][variant] = audit["executed_cpu_seconds"][variant]+reused_cpu
                audit["reused_fit_seconds"][variant] = reused_wall
                continue
            (score, source, beta, bw, rho, k), fits, reports = best
            phi = Dictionary.assemble(blocks, source, beta, bw, variant)
            bp = Dictionary.assemble(bank_blocks, source, beta, bw, variant)
            audit["attempted_fits"] += 1
            checkpoint_key = f"{variant}/{source}/{beta}/{bw}/{rho}/{k}/refit"
            saved = checkpoint.get(checkpoint_key)
            fit_start, fit_cpu = time.perf_counter(), time.process_time()
            try:
                if saved is not None:
                    audit["reused_fits"] += 1
                    reused_wall += saved.get("wall_seconds", 0.0)
                    reused_cpu += saved.get("cpu_seconds", 0.0)
                    if saved["status"] == "failed":
                        raise ValueError(saved["error"])
                    alpha, record = np.asarray(saved["alpha"]), saved["solver"]
                else:
                    audit["executed_fits"] += 1
                    objective = (EnergyObjective(phi, data.log_pre-data.log_f, log_energy_weights, rho)
                                 if variant == "energy" else RiskObjective(phi, data.region, log_w, bp, opt_bank.region, k/8, rho))
                    alpha, record = fit_newton(objective, phi.shape[1])
                    checkpoint.put(checkpoint_key, status="completed", alpha=alpha.tolist(), solver=record, score=score,
                                   wall_seconds=time.perf_counter()-fit_start, cpu_seconds=time.process_time()-fit_cpu)
                output[variant] = Candidate(variant, alpha, source, beta, bw, rho, k, variant, score, fold_alpha=fits, solver={"refit": record, "folds": reports})
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                if saved is None:
                    checkpoint.put(checkpoint_key, status="failed", error=str(error), wall_seconds=time.perf_counter()-fit_start, cpu_seconds=time.process_time()-fit_cpu)
                output[variant] = Candidate(variant, np.zeros(phi.shape[1]), source, beta, bw, rho, k, variant, score, status="undecided_refit_failed", solver={"error": str(error)})
            audit["executed_timing_seconds"][variant] = time.perf_counter()-variant_start
            audit["timing_seconds"][variant] = audit["executed_timing_seconds"][variant]+reused_wall
            audit["executed_cpu_seconds"][variant] = time.process_time()-variant_cpu
            audit["cpu_seconds"][variant] = audit["executed_cpu_seconds"][variant]+reused_cpu
            audit["reused_fit_seconds"][variant] = reused_wall
    audit["executed_timing_seconds"]["common"] = max(0.0, time.perf_counter()-function_start-sum(audit["executed_timing_seconds"].values()))
    audit["timing_seconds"]["common"] = audit["executed_timing_seconds"]["common"]
    audit["executed_cpu_seconds"]["common"] = max(0.0, time.process_time()-function_cpu-sum(audit["executed_cpu_seconds"].values()))
    audit["cpu_seconds"]["common"] = audit["executed_cpu_seconds"]["common"]
    return output, audit
