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
    iterations: int = 50000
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

    def _value_gradient(self, z, beta):
        z = z.detach().requires_grad_(True)
        logq, logp = self._density(z)
        value = (1 - self.config.alpha * beta) * logq + self.config.alpha * beta * logp
        finite = torch.isfinite(value)
        safe_value = torch.where(finite, value, torch.zeros_like(value))
        gradient = torch.autograd.grad(safe_value.sum(), z)[0]
        self.counters["hmc_gradient_evaluations"] += len(z)
        if not torch.isfinite(gradient[finite]).all():
            raise FloatingPointError("合法目标的 HMC 梯度非有限")
        gradient = torch.where(finite[:, None], gradient, torch.zeros_like(gradient))
        gradient = gradient.clamp(-self.config.gradient_clip, self.config.gradient_clip)
        return value.detach(), gradient.detach(), logq.detach(), logp.detach()

    def _hmc(self, z, beta, epsilon):
        initial = z.detach()
        value0, gradient, _, _ = self._value_gradient(initial, beta)
        momentum0 = torch.randn(initial.shape, dtype=initial.dtype, device=initial.device, generator=self.generator)
        momentum = momentum0.clone()
        position = initial.clone()
        for _ in range(self.config.leapfrog_steps):
            momentum = momentum + 0.5 * epsilon * gradient
            position = self.flow.wrap(position + epsilon * momentum).detach()
            value, gradient, logq, logp = self._value_gradient(position, beta)
            momentum = momentum + 0.5 * epsilon * gradient
        log_accept = value - value0 + 0.5 * (momentum0.square().sum(-1) - momentum.square().sum(-1))
        if torch.isnan(log_accept).any():
            raise FloatingPointError("HMC 接受率 NaN")
        acceptance = torch.exp(torch.minimum(log_accept, torch.zeros_like(log_accept)))
        u = torch.rand(len(initial), dtype=initial.dtype, device=initial.device, generator=self.generator)
        accepted = u < acceptance
        result = torch.where(accepted[:, None], position, initial)
        self.counters["hmc_trials"] += len(initial)
        self.counters["hmc_accepts"] += int(accepted.sum())
        return result.detach(), float(acceptance.mean())

    def ais(self):
        c = self.config
        uniform = torch.rand((c.batch_size, self.flow.dimension), dtype=torch.float64,
                             device=self.flow.device, generator=self.generator)
        uniform = uniform.clamp(torch.finfo(torch.float64).eps / 2, 1 - torch.finfo(torch.float64).eps / 2)
        with torch.no_grad():
            z, logq = self.flow.latent_from_uniform(uniform)
            _, logp = self._density(z)
        legal = torch.isfinite(logp)
        self.counters["illegal_initial_points"] += int((~legal).sum())
        self.counters["ais_batches"] += 1

        if not bool(legal.any()):
            raise RuntimeError("AIS 初始批次无合法构象；保留失败，检查已冻结域及采样器覆盖")
        z, logq, logp = z[legal].detach(), logq[legal], logp[legal]
        betas = np.linspace(0.0, 1.0, c.intermediate_distributions + 2)
        log_weight = c.alpha * betas[1] * (logp - logq)
        acceptance = []
        for j in range(c.intermediate_distributions):
            z, rate = self._hmc(z, float(betas[j + 1]), self.epsilon[j])
            acceptance.append(rate)
            with torch.no_grad():
                logq, logp = self._density(z)
                log_weight = log_weight + c.alpha * (betas[j + 2] - betas[j + 1]) * (logp - logq)
        if not torch.isfinite(log_weight).all():
            raise FloatingPointError("AIS 权重非有限")

        if c.adapt_step_size:
            factor = torch.tensor([1.05 if p > c.target_acceptance else 1 / 1.05 for p in acceptance],
                                  dtype=torch.float64, device=self.flow.device)
            self.epsilon *= factor
        weights = torch.softmax(log_weight, dim=0)
        return z, log_weight.detach(), logq.detach(), {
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
        valid = torch.as_tensor(domain.valid(y.detach().cpu().numpy()), dtype=torch.bool, device=y.device)
        result = torch.full((len(y),), -torch.inf, dtype=y.dtype, device=y.device)
        if bool(valid.any()):
            cartesian = domain.to_cartesian_torch(y[valid])
            energy = potential.energy_torch(cartesian)
            result[valid] = -energy / rt + domain.log_jacobian_torch(y[valid])
        return result
    return target
