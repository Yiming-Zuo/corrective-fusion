from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import math

import numpy as np
import torch
from torch import nn


class _LinearTailSafeSpline(nn.Module):


    def __init__(self, spline, bound):
        super().__init__()
        self.spline = spline
        self.bound = bound

    def _unconditional(self, x, inverse):
        transform = self.spline.prqct.unconditional_transform
        if transform is None:
            return x, torch.zeros(len(x), dtype=x.dtype, device=x.device)
        y, ld = transform.inverse(x) if inverse else transform(x)
        return torch.where(torch.abs(x) > self.bound, x, y), ld

    def _transform(self, x, inverse):
        coupling = self.spline.prqct
        identity = x[:, coupling.identity_features]
        transformed = x[:, coupling.transform_features]
        if inverse:
            identity, ld_identity = self._unconditional(identity, True)
        params = coupling.transform_net(identity)
        y, ld = coupling._coupling_transform(transformed, params, inverse=inverse)
        y = torch.where(torch.abs(transformed) > self.bound, transformed, y)
        if not inverse:
            identity, ld_identity = self._unconditional(identity, False)
        output = torch.empty_like(x)
        output[:, coupling.identity_features] = identity
        output[:, coupling.transform_features] = y
        return output, ld + ld_identity

    def forward(self, z):
        return self._transform(z, True)

    def inverse(self, z):
        return self._transform(z, False)


@dataclass(frozen=True)
class FlowConfig:
    layers: int = 12
    bins: int = 8
    hidden: int = 256
    blocks: int = 1
    tail_bound: float = 3.0
    seed: int = 1024


class BoxSplineFlow(nn.Module):


    def __init__(self, lower, upper, periodic, config=None):
        super().__init__()
        try:
            import normflows as nf
        except ImportError as exc:
            raise ImportError("安装项目 flow 依赖 normflows==1.7.3 后再构造采样器") from exc
        self.config = config if isinstance(config, FlowConfig) else FlowConfig(**(config or {}))
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        periodic = np.asarray(periodic, bool)
        if lower.ndim != 1 or lower.shape != upper.shape or lower.shape != periodic.shape:
            raise ValueError("坐标上下界及周期标记必须是同形向量")
        if len(lower) < 2 or not np.all(np.isfinite([lower, upper])) or np.any(upper <= lower):
            raise ValueError("样条需要至少两个坐标和有限正区间")
        if self.config.layers < 1 or self.config.bins < 2 or self.config.hidden < 1:
            raise ValueError("非法样条结构")
        self.dimension = len(lower)
        self.uniform_dimension = self.dimension
        self.register_buffer("lower", torch.tensor(lower, dtype=torch.float64))
        self.register_buffer("upper", torch.tensor(upper, dtype=torch.float64))
        self.register_buffer("periodic", torch.tensor(periodic, dtype=torch.bool))
        circles = np.flatnonzero(periodic).tolist()
        bound = self.config.tail_bound
        layers = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            for i in range(self.config.layers):
                if i % 2 == 0:
                    mask = nf.utils.masks.create_random_binary_mask(self.dimension, seed=self.config.seed + i)
                else:
                    mask = 1 - mask
                spline = nf.flows.CircularCoupledRationalQuadraticSpline(
                    self.dimension, self.config.blocks, self.config.hidden, circles,
                    num_bins=self.config.bins, tail_bound=bound, mask=mask,
                    init_identity=True, dropout_probability=0.0,
                )
                layers.append(_LinearTailSafeSpline(spline, bound))
                if circles and i % 2 == 1 and i != self.config.layers - 1:
                    generator = torch.Generator().manual_seed(self.config.seed + i)
                    shift = (torch.rand((), generator=generator) + 0.5) * bound
                    layers.append(nf.flows.PeriodicShift(circles, bound=bound, shift=shift))
        self.layers = nn.ModuleList(layers).double()

    @property
    def device(self):
        return self.lower.device

    def wrap(self, z):
        b = self.config.tail_bound
        return torch.where(self.periodic, torch.remainder(z + b, 2 * b) - b, z)

    def base_log_prob(self, base):
        b = self.config.tail_bound
        terms = torch.where(self.periodic, -math.log(2 * b), -0.5 * base.square() - 0.5 * math.log(2 * math.pi))
        return terms.sum(-1)

    def latent_from_uniform(self, u):
        u = torch.as_tensor(u, dtype=torch.float64, device=self.device)
        if u.ndim != 2 or u.shape[1] != self.dimension or torch.any((u <= 0) | (u >= 1)):
            raise ValueError("uniform 输入须为 (n,D) 且严格位于 (0,1)")
        base = torch.where(self.periodic, (2 * u - 1) * self.config.tail_bound,
                           torch.special.ndtri(u))
        log_prob = self.base_log_prob(base)
        z = base
        for layer in self.layers:
            z, logdet = layer(z)
            log_prob = log_prob - logdet
        return self.wrap(z), log_prob

    def latent_log_prob(self, z):
        base = self.wrap(z)
        logdet = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
        for layer in reversed(self.layers):
            base, ld = layer.inverse(base)
            logdet = logdet + ld
        return self.base_log_prob(base) + logdet

    def to_physical(self, z):
        width = self.upper - self.lower
        fraction = torch.where(self.periodic, (self.wrap(z) / self.config.tail_bound + 1) / 2,
                               torch.sigmoid(z))
        y = self.lower + width * fraction
        logdet = torch.where(self.periodic, torch.log(width / (2 * self.config.tail_bound)),
                            torch.log(width) + torch.nn.functional.logsigmoid(z)
                            + torch.nn.functional.logsigmoid(-z)).sum(-1)
        return y, logdet

    def from_physical(self, y):
        y = torch.as_tensor(y, dtype=torch.float64, device=self.device)
        fraction = (y - self.lower) / (self.upper - self.lower)

        inside = torch.isfinite(y).all(-1) & torch.where(
            self.periodic, (fraction >= 0) & (fraction <= 1),
            (fraction > 0) & (fraction < 1)).all(-1)
        safe = torch.where(inside[:, None], fraction, torch.full_like(fraction, 0.5))
        z = torch.where(self.periodic, (2 * safe - 1) * self.config.tail_bound,
                        torch.log(safe) - torch.log1p(-safe))
        _, logdet = self.to_physical(z)
        return self.wrap(z), logdet, inside

    def log_prob(self, y):
        z, logdet, inside = self.from_physical(y)
        value = self.latent_log_prob(z) - logdet
        return torch.where(inside, value, torch.full_like(value, -torch.inf))

    def map_uniform(self, u):
        z, log_qz = self.latent_from_uniform(u)
        y, logdet = self.to_physical(z)
        return y, log_qz - logdet

    def sample(self, n, generator=None):
        u = torch.rand((n, self.dimension), dtype=torch.float64, device=self.device, generator=generator)
        u = u.clamp(torch.finfo(torch.float64).eps / 2, 1 - torch.finfo(torch.float64).eps / 2)
        return self.map_uniform(u)

    def specification(self):
        return {"config": asdict(self.config), "lower": self.lower.cpu().tolist(),
                "upper": self.upper.cpu().tolist(), "periodic": self.periodic.cpu().tolist()}

    def artifact_identity(self):

        named = list(self.named_parameters()) + list(self.named_buffers())
        versions = tuple((name, id(value), value._version, str(value.dtype), tuple(value.shape))
                         for name, value in named)
        cached = getattr(self, "_artifact_identity_cache", None)
        if cached is not None and cached[0] == versions:
            return {"specification": self.specification(), "state_sha256": cached[1]}
        digest = hashlib.sha256()
        for name, value in sorted(named, key=lambda item: item[0]):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(name.encode("utf-8"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))
        result = digest.hexdigest()
        self._artifact_identity_cache = (versions, result)
        return {"specification": self.specification(), "state_sha256": result}

    def save(self, path):
        from .training import atomic_torch_save
        atomic_torch_save({"format": 1, **self.specification(), "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        flow = cls(payload["lower"], payload["upper"], payload["periodic"], payload["config"])
        flow.load_state_dict(payload["state_dict"])
        return flow.to(device).eval()
