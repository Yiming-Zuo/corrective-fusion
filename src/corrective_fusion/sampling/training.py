from dataclasses import asdict, dataclass
from pathlib import Path
import math
import os
import time

import numpy as np
import torch


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@dataclass(frozen=True)
class FABConfig:
    batch_size: int = 1024
    iterations: int = 6250
    learning_rate: float = 5e-4
    warmup: int = 1000
    intermediate_distributions: int = 8
    leapfrog_steps: int = 4
    alpha: float = 2.0
    step_size: float = 0.05
    target_acceptance: float = 0.65
    adapt_step_size: bool = True
    replay_updates: int = 8
    buffer_min_batches: int = 64
    buffer_max_batches: int = 512
    replay_adjust_clip: float | None = 10.0
    gradient_clip: float = 1000.0
    weight_decay: float = 1e-5
    checkpoint_interval: int = 1000
    seed: int = 1024


class ReplayBuffer:
    def __init__(self, capacity, minimum, dimension, device):
        if not 0 < minimum <= capacity:
            raise ValueError("重放缓冲区长度非法")
        self.capacity, self.minimum = capacity, minimum
        self.z = torch.empty((capacity, dimension), dtype=torch.float64, device=device)
        self.log_weight = torch.empty(capacity, dtype=torch.float64, device=device)
        self.log_q = torch.empty(capacity, dtype=torch.float64, device=device)
        self.size = 0
        self.cursor = 0

    def add(self, z, log_weight, log_q):
        if not torch.isfinite(z).all() or not torch.isfinite(log_weight).all() or not torch.isfinite(log_q).all():
            raise FloatingPointError("非有限 AIS 样本不得进入重放缓冲区")
        if len(z) > self.capacity:
            raise ValueError("AIS batch 超出缓冲区容量")
        index = (torch.arange(len(z), device=z.device) + self.cursor) % self.capacity
        self.z[index] = z.detach()
        self.log_weight[index] = log_weight.detach()
        self.log_q[index] = log_q.detach()
        self.cursor = (self.cursor + len(z)) % self.capacity
        self.size = min(self.capacity, self.size + len(z))

    def sample_indices(self, n, generator):
        if self.size < self.minimum or n > self.size:
            raise ValueError("缓冲区尚不足以提供完整重放批次")

        u = torch.rand(self.size, dtype=torch.float64, device=self.z.device, generator=generator)
        u = u.clamp(torch.finfo(torch.float64).eps / 2, 1 - torch.finfo(torch.float64).eps / 2)
        keys = self.log_weight[:self.size] - torch.log(-torch.log(u))
        indices = torch.topk(keys, n, sorted=False).indices
        return indices[torch.randperm(n, device=self.z.device, generator=generator)]

    def state_dict(self):
        return {"z": self.z[:self.size].clone(), "log_weight": self.log_weight[:self.size].clone(),
                "log_q": self.log_q[:self.size].clone(), "size": self.size, "cursor": self.cursor,
                "capacity": self.capacity, "minimum": self.minimum}

    def load_state_dict(self, state):
        if (self.capacity, self.minimum) != (state["capacity"], state["minimum"]):
            raise ValueError("恢复时缓冲区配置发生改变")
        self.size, self.cursor = state["size"], state["cursor"]
        for key in ("z", "log_weight", "log_q"):
            getattr(self, key)[:self.size].copy_(state[key])


class FABTrainer:
    def __init__(self, flow, log_target_fn, config=None, *, target_identity=None):
        self.flow = flow
        self.log_target_fn = log_target_fn
        self.target_identity = target_identity
        self.config = config if isinstance(config, FABConfig) else FABConfig(**(config or {}))
        c = self.config
        if c.alpha != 2 or min(c.intermediate_distributions, c.leapfrog_steps, c.batch_size,
                               c.replay_updates, c.checkpoint_interval) < 1:
            raise ValueError("正式 FAB 路径要求 alpha=2 及正的 batch/transition/replay 配置")
        if c.buffer_min_batches < c.replay_updates or c.buffer_max_batches < c.buffer_min_batches:
            raise ValueError("最小缓冲区须覆盖所有无放回重放更新")
        self.generator = torch.Generator(device=flow.device).manual_seed(c.seed)
        self.optimizer = torch.optim.Adam(flow.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
        self.buffer = ReplayBuffer(c.buffer_max_batches * c.batch_size, c.buffer_min_batches * c.batch_size,
                                   flow.dimension, flow.device)
        self.epsilon = torch.full((c.intermediate_distributions,), c.step_size, dtype=torch.float64, device=flow.device)
        self.iteration = 0
        self.counters = {"target_evaluations": 0, "flow_density_evaluations": 0,
                         "hmc_gradient_evaluations": 0, "hmc_trials": 0, "hmc_accepts": 0,
                         "ais_batches": 0, "illegal_initial_points": 0,
                         "replay_updates": 0, "wall_seconds": 0.0}

    def _density(self, z):
        self.counters["flow_density_evaluations"] += len(z)
        logq = self.flow.latent_log_prob(z)
        y, boundary_logdet = self.flow.to_physical(z)
        self.counters["target_evaluations"] += len(z)
        logp = self.log_target_fn(y) + boundary_logdet
        if not torch.isfinite(logq).all() or torch.isnan(logp).any() or torch.isposinf(logp).any():
            raise FloatingPointError("流密度或廉价目标产生非有限数值；不删除合法失败样本")
        return logq, logp

    def _density_and_grads(self, z):
        z_req = z.detach().requires_grad_(True)
        logq, logp = self._density(z_req)
        finite = torch.isfinite(logp)
        grad_logq = torch.autograd.grad(logq.sum(), z_req, allow_unused=True)[0]
        if grad_logq is None:
            grad_logq = torch.zeros_like(z_req)
        if bool(finite.any()):
            safe_logp = torch.where(finite, logp, torch.zeros_like(logp))
            grad_logp = torch.autograd.grad(safe_logp.sum(), z_req, allow_unused=True)[0]
            if grad_logp is None:
                grad_logp = torch.zeros_like(z_req)
        else:
            grad_logp = torch.zeros_like(z_req)
        self.counters["hmc_gradient_evaluations"] += len(z_req)
        return {
            "z": z_req.detach(),
            "logq": logq.detach(),
            "logp": logp.detach(),
            "grad_logq": grad_logq.detach(),
            "grad_logp": grad_logp.detach(),
        }

    def _combine_state(self, state, beta):
        w = self.config.alpha * beta
        if w == 0.0:
            value = state["logq"]
            raw_grad = state["grad_logq"]
        else:
            value = (1.0 - w) * state["logq"] + w * state["logp"]
            raw_grad = (1.0 - w) * state["grad_logq"] + w * state["grad_logp"]
        finite = torch.isfinite(value)
        if not torch.isfinite(raw_grad[finite]).all():
            raise FloatingPointError("合法目标的 HMC 梯度非有限")
        gradient = torch.where(finite[:, None], raw_grad, torch.zeros_like(raw_grad))
        gradient = gradient.clamp(-self.config.gradient_clip, self.config.gradient_clip)
        return value, gradient

    def _value_gradient(self, z, beta):
        state = self._density_and_grads(z)
        value, gradient = self._combine_state(state, beta)
        return value, gradient, state["logq"], state["logp"]

    def _hmc_state(self, initial_state, beta, epsilon):
        initial = initial_state["z"].detach()
        value0, gradient = self._combine_state(initial_state, beta)
        momentum0 = torch.randn(initial.shape, dtype=initial.dtype, device=initial.device, generator=self.generator)
        momentum = momentum0.clone()
        position = initial.clone()
        proposed_state = initial_state
        value = value0
        for _ in range(self.config.leapfrog_steps):
            momentum = momentum + 0.5 * epsilon * gradient
            position = self.flow.wrap(position + epsilon * momentum).detach()
            proposed_state = self._density_and_grads(position)
            value, gradient = self._combine_state(proposed_state, beta)
            momentum = momentum + 0.5 * epsilon * gradient
        log_accept = value - value0 + 0.5 * (momentum0.square().sum(-1) - momentum.square().sum(-1))
        if torch.isnan(log_accept).any():
            raise FloatingPointError("HMC 接受率 NaN")
        acceptance = torch.exp(torch.minimum(log_accept, torch.zeros_like(log_accept)))
        u = torch.rand(len(initial), dtype=initial.dtype, device=initial.device, generator=self.generator)
        accepted = u < acceptance
        mask2d = accepted[:, None]
        next_state = {
            "z": torch.where(mask2d, proposed_state["z"], initial_state["z"]).detach(),
            "logq": torch.where(accepted, proposed_state["logq"], initial_state["logq"]).detach(),
            "logp": torch.where(accepted, proposed_state["logp"], initial_state["logp"]).detach(),
            "grad_logq": torch.where(mask2d, proposed_state["grad_logq"], initial_state["grad_logq"]).detach(),
            "grad_logp": torch.where(mask2d, proposed_state["grad_logp"], initial_state["grad_logp"]).detach(),
        }
        self.counters["hmc_trials"] += len(initial)
        self.counters["hmc_accepts"] += int(accepted.sum())
        return next_state, float(acceptance.mean())

    def _hmc(self, z, beta, epsilon):
        initial_state = self._density_and_grads(z)
        next_state, rate = self._hmc_state(initial_state, beta, epsilon)
        return next_state["z"], rate

    def ais(self):
        c = self.config
        uniform = torch.rand((c.batch_size, self.flow.dimension), dtype=torch.float64,
                             device=self.flow.device, generator=self.generator)
        uniform = uniform.clamp(torch.finfo(torch.float64).eps / 2, 1 - torch.finfo(torch.float64).eps / 2)
        with torch.no_grad():
            z, _ = self.flow.latent_from_uniform(uniform)
        state = self._density_and_grads(z)
        legal = torch.isfinite(state["logp"])
        self.counters["illegal_initial_points"] += int((~legal).sum())
        self.counters["ais_batches"] += 1

        if not bool(legal.any()):
            raise RuntimeError("AIS 初始批次无合法构象；保留失败，检查已冻结域及采样器覆盖")
        state = {key: value[legal].detach() for key, value in state.items()}
        betas = np.linspace(0.0, 1.0, c.intermediate_distributions + 2)
        log_weight = c.alpha * betas[1] * (state["logp"] - state["logq"])
        acceptance = []
        for j in range(c.intermediate_distributions):
            state, rate = self._hmc_state(state, float(betas[j + 1]), self.epsilon[j])
            acceptance.append(rate)
            log_weight = log_weight + c.alpha * (betas[j + 2] - betas[j + 1]) * (state["logp"] - state["logq"])
        if not torch.isfinite(log_weight).all():
            raise FloatingPointError("AIS 权重非有限")

        if c.adapt_step_size:
            factor = torch.tensor([1.05 if p > c.target_acceptance else 1 / 1.05 for p in acceptance],
                                  dtype=torch.float64, device=self.flow.device)
            self.epsilon *= factor
        weights = torch.softmax(log_weight, dim=0)
        return state["z"], log_weight.detach(), state["logq"].detach(), {
            "ais_ess": float(1 / weights.square().sum()),
            "ais_log_normalizer": float(torch.logsumexp(log_weight, 0) - math.log(c.batch_size)),
            "hmc_acceptance": acceptance,
        }

    def _lr(self):
        c = self.config
        updates = self.counters["replay_updates"]
        if updates < c.warmup:
            return c.learning_rate * (updates + 1) / max(c.warmup, 1)
        progress = (updates - c.warmup) / max(c.iterations * c.replay_updates - c.warmup, 1)
        return c.learning_rate * 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    def _step(self):
        if self.iteration >= self.config.iterations:
            raise ValueError("已到预定训练迭代上限")

        while self.buffer.size < self.buffer.minimum:
            z, lw, lq, _ = self.ais()
            self.buffer.add(z, lw, lq)
        z, lw, lq, info = self.ais()
        self.buffer.add(z, lw, lq)
        c = self.config
        indices = self.buffer.sample_indices(c.batch_size * c.replay_updates, self.generator)
        for index in indices.reshape(c.replay_updates, c.batch_size):
            lr = self._lr()
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            x = self.buffer.z[index]
            self.optimizer.zero_grad(set_to_none=True)
            logq = self.flow.latent_log_prob(x)
            self.counters["flow_density_evaluations"] += len(x)
            adjustment = (1 - c.alpha) * (logq.detach() - self.buffer.log_q[index])
            if not torch.isfinite(adjustment).all():
                raise FloatingPointError("重放密度校正非有限")

            stabilized = adjustment if c.replay_adjust_clip is None else adjustment.clamp(max=math.log(c.replay_adjust_clip))
            loss = -(stabilized.exp() * logq).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("FAB 重放损失非有限")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.flow.parameters(), c.gradient_clip)
            if not torch.isfinite(norm):
                raise FloatingPointError("FAB 参数梯度非有限")
            self.optimizer.step()
            self.buffer.log_weight[index] += adjustment
            self.buffer.log_q[index] = logq.detach()
            self.counters["replay_updates"] += 1
        self.iteration += 1
        return {"iteration": self.iteration, "loss": float(loss.detach()), "learning_rate": lr,
                "buffer_size": self.buffer.size, **info, "counters": dict(self.counters)}

    def step(self):
        start = time.perf_counter()
        try:
            result = self._step()
        except Exception:
            self.counters["failed_steps"] = self.counters.get("failed_steps", 0) + 1
            raise
        finally:
            self.counters["wall_seconds"] += time.perf_counter() - start
        result["counters"] = dict(self.counters)
        return result

    def checkpoint(self, path, status="running", error=None):
        atomic_torch_save({"format": 1, "flow_specification": self.flow.specification(),
                           "flow": self.flow.state_dict(), "config": asdict(self.config),
                           "target_identity": self.target_identity,
                           "optimizer": self.optimizer.state_dict(), "buffer": self.buffer.state_dict(),
                           "epsilon": self.epsilon, "generator": self.generator.get_state(),
                           "iteration": self.iteration, "counters": self.counters,
                           "status": status, "error": error}, path)

    def resume(self, path):
        state = torch.load(path, map_location=self.flow.device, weights_only=False)
        if (state["config"] != asdict(self.config) or state["flow_specification"] != self.flow.specification()
                or state.get("target_identity") != self.target_identity):
            raise ValueError("断点的输入/结构/训练设置与当前运行不一致")
        self.flow.load_state_dict(state["flow"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.buffer.load_state_dict(state["buffer"])
        self.epsilon.copy_(state["epsilon"])
        self.generator.set_state(state["generator"].cpu())
        self.iteration, self.counters = state["iteration"], state["counters"]
        return self

    def train(self, checkpoint, steps=None, callback=None):
        stop = self.config.iterations if steps is None else min(self.config.iterations, self.iteration + steps)
        history = []
        try:
            while self.iteration < stop:
                info = self.step()
                history.append(info)
                if self.iteration % self.config.checkpoint_interval == 0:
                    self.checkpoint(checkpoint)
                if callback is not None:
                    callback(info)
        except Exception as exc:
            self.checkpoint(checkpoint, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        self.checkpoint(checkpoint, status="complete" if stop == self.config.iterations else "paused")
        return history


def molecular_log_target(domain, potential, rt=0.59616):

    def target(y):
        result = torch.full((len(y),), -torch.inf, dtype=y.dtype, device=y.device)
        if len(y) == 0:
            return result
        if hasattr(domain, "valid_cartesian_torch") and hasattr(domain, "_validation_tensors"):
            c = domain._validation_tensors(y.device, y.dtype)
            finite = torch.isfinite(y).all(dim=1)
            within = ((y[:, c["non_periodic"]] >= c["lower_np"]) & (y[:, c["non_periodic"]] <= c["upper_np"])).all(dim=1)
            rows = finite & within
            if bool(rows.any()):
                row_idx = torch.nonzero(rows, as_tuple=True)[0]
                cartesian_rows = domain.to_cartesian_torch(y[row_idx])
                valid_sub = domain.valid_cartesian_torch(cartesian_rows.detach())
                if bool(valid_sub.any()):
                    valid_idx = row_idx[valid_sub]
                    energy = potential.energy_torch(cartesian_rows[valid_sub])
                    result[valid_idx] = -energy / rt + domain.log_jacobian_torch(y[valid_idx])
            return result

        valid = torch.as_tensor(domain.valid(y.detach().cpu().numpy()), dtype=torch.bool, device=y.device)
        if bool(valid.any()):
            cartesian = domain.to_cartesian_torch(y[valid])
            energy = potential.energy_torch(cartesian)
            result[valid] = -energy / rt + domain.log_jacobian_torch(y[valid])
        return result
    return target


def warmstart_flow_on_domain(
    flow,
    domain,
    *,
    seed_conformers_xyz=None,
    steps=240,
    batch_size=256,
    lr=4e-3,
    jitter_bond=0.015,
    jitter_angle=0.02,
    jitter_dihedral=0.05,
    max_seeds_per_region=1,
    seed=None,
    target_legal_rate=0.50,
    min_region_rate=0.10,
    probe_samples=1024,
):
    """Deterministic dual-region MLE warm-start inside the frozen domain box.

    Selects up to `max_seeds_per_region` legal seed conformers per region (C and O,
    ordered by input priority such as ascending xTB energy) so the initial flow covers
    both folded and open basins without diluting capacity across incompatible Z-matrix
    dihedral branches. Does not modify domain bounds, masks, periodic flags, or box volume.
    """
    started = time.perf_counter()
    ws_seed = int(flow.config.seed if seed is None else seed)
    rng = np.random.default_rng(ws_seed)
    device = flow.device
    gen = torch.Generator(device=device).manual_seed(ws_seed)

    def _probe():
        was_training = flow.training
        flow.eval()
        try:
            with torch.no_grad():
                y_sample, _ = flow.sample(probe_samples, generator=gen)
            y_np = y_sample.detach().cpu().numpy()
            valid_mask = np.asarray(domain.valid(y_np), dtype=bool)
            if valid_mask.any():
                regions = np.asarray(domain.region(y_np[valid_mask]), dtype=int)
                counts = [int((regions == 0).sum()), int((regions == 1).sum())]
            else:
                counts = [0, 0]
            return float(valid_mask.mean()), counts
        finally:
            if was_training:
                flow.train()

    pre_legal, pre_regions = _probe()

    # Collect legal physical seed conformers (priority-ordered conformers first, then reference_y)
    seed_ys = [np.asarray(domain.reference_y, dtype=np.float64).reshape(1, -1)]
    if seed_conformers_xyz is not None:
        xyz_arr = np.asarray(seed_conformers_xyz, dtype=np.float64)
        if xyz_arr.ndim == 2:
            xyz_arr = xyz_arr[None]
        if len(xyz_arr):
            cand_y = domain.from_cartesian(xyz_arr)
            cand_valid = np.asarray(domain.valid(cand_y), dtype=bool)
            if cand_valid.any():
                seed_ys = [cand_y[cand_valid], seed_ys[0]]
    all_seeds = np.concatenate(seed_ys, axis=0)
    all_regions = np.asarray(domain.region(all_seeds), dtype=int)

    if max_seeds_per_region is not None and int(max_seeds_per_region) >= 1:
        cap = int(max_seeds_per_region)
        selected_indices = []
        for reg in (0, 1):
            reg_idx = np.flatnonzero(all_regions == reg)[:cap]
            selected_indices.extend(reg_idx.tolist())
        seeds = all_seeds[selected_indices] if selected_indices else all_seeds[:1]
    else:
        seeds = all_seeds
    seed_regions = np.asarray(domain.region(seeds), dtype=int)
    seed_region_counts = [int((seed_regions == 0).sum()), int((seed_regions == 1).sum())]
    idx_c = np.flatnonzero(seed_regions == 0)
    idx_o = np.flatnonzero(seed_regions == 1)

    width = domain.upper - domain.lower
    sigma = np.empty(domain.dimension, dtype=np.float64)
    sigma[domain.bond_indices] = jitter_bond * width[domain.bond_indices]
    sigma[domain.angle_indices] = jitter_angle * width[domain.angle_indices]
    sigma[domain.dihedral_indices] = jitter_dihedral
    eps_margin = 1e-6 * width
    lo_safe = domain.lower + eps_margin
    hi_safe = domain.upper - eps_margin

    pool_target = max(4096, int(batch_size) * 16)
    valid_chunks = []
    collected = 0
    scale = 1.0
    for _ in range(40):
        if collected >= pool_target:
            break
        draw_n = max(1024, pool_target - collected)
        if len(idx_c) and len(idx_o):
            half = draw_n // 2
            chosen = np.concatenate([
                rng.choice(idx_c, size=half, replace=True),
                rng.choice(idx_o, size=draw_n - half, replace=True),
            ])
            rng.shuffle(chosen)
        else:
            chosen = rng.integers(0, len(seeds), size=draw_n)
        y_cand = seeds[chosen] + rng.normal(0.0, scale * sigma, size=(draw_n, domain.dimension))
        y_cand[:, domain.dihedral_indices] = (y_cand[:, domain.dihedral_indices] + np.pi) % (2 * np.pi) - np.pi
        non_per = ~domain.periodic
        y_cand[:, non_per] = np.clip(y_cand[:, non_per], lo_safe[non_per], hi_safe[non_per])
        mask = np.asarray(domain.valid(y_cand), dtype=bool)
        if mask.any():
            valid_chunks.append(y_cand[mask])
            collected += int(mask.sum())
        if float(mask.mean()) < 0.25:
            scale *= 0.5
    if not valid_chunks:
        valid_chunks.append(np.repeat(seeds, max(1, batch_size // len(seeds) + 1), axis=0))
    y_pool = np.concatenate(valid_chunks, axis=0)[:pool_target]

    with torch.no_grad():
        z_pool, _, inside = flow.from_physical(torch.as_tensor(y_pool, dtype=torch.float64, device=device))
        z_pool = z_pool[inside].detach()
    if len(z_pool) == 0:
        raise RuntimeError("暖启动种子构象无法映射到流隐空间")

    optimizer = torch.optim.Adam(flow.parameters(), lr=float(lr))
    was_training = flow.training
    flow.train()
    total_steps = 0
    final_nll = float("nan")
    post_legal, post_regions = pre_legal, pre_regions
    post_region_fractions = [c / max(int(probe_samples), 1) for c in post_regions]
    meets_gate = False
    try:
        max_rounds = 2
        for _round in range(max_rounds):
            for _ in range(int(steps)):
                idx = torch.randint(0, len(z_pool), (int(batch_size),), device=device, generator=gen)
                z_batch = z_pool[idx]
                optimizer.zero_grad(set_to_none=True)
                loss = -flow.latent_log_prob(z_batch).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("暖启动 MLE 损失非有限")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 100.0)
                optimizer.step()
                total_steps += 1
                final_nll = float(loss.detach())
            post_legal, post_regions = _probe()
            post_region_fractions = [c / max(int(probe_samples), 1) for c in post_regions]
            meets_gate = (
                post_legal >= float(target_legal_rate)
                and (
                    not (len(idx_c) and len(idx_o))
                    or min(post_region_fractions) >= float(min_region_rate)
                )
            )
            if meets_gate:
                break
    finally:
        if not was_training:
            flow.eval()

    return {
        "status": "completed",
        "seed": ws_seed,
        "steps": total_steps,
        "seed_conformers": int(len(seeds)),
        "seed_region_counts": seed_region_counts,
        "pool_size": int(len(z_pool)),
        "jitter_scale_used": float(scale),
        "pre_legal_fraction": pre_legal,
        "pre_region_counts": pre_regions,
        "post_legal_fraction": post_legal,
        "post_region_counts": post_regions,
        "post_region_fractions": post_region_fractions,
        "meets_gate": bool(meets_gate),
        "final_nll": final_nll,
        "wall_seconds": time.perf_counter() - started,
    }
