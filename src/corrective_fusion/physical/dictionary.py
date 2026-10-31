from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist, pdist

SOURCE_NAMES = ("off23_large", "off23_medium", "aimnet2_mean", "off24_medium")
TEMPERATURES = (0.8, 1.0, 1.2)


def _array(x, ndim=None):
    x = np.asarray(x, dtype=np.float64)
    if (ndim is not None and x.ndim != ndim) or not np.isfinite(x).all():
        raise ValueError("字典输入维数错误或包含非有限值")
    return x


def embedding(y, bounds, periodic):
    y, bounds = _array(y, 2), _array(bounds, 2)
    periodic = np.asarray(periodic, dtype=bool)
    if bounds.shape != (y.shape[1], 2) or periodic.shape != (y.shape[1],):
        raise ValueError("内部坐标维度与边界不一致")
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("内部坐标区间必须有正宽度")
    linear = (y[:, ~periodic] - bounds[~periodic, 0]) / np.diff(bounds[~periodic], axis=1).ravel()
    angle = y[:, periodic]
    return np.concatenate((linear, 0.5 * np.cos(angle), 0.5 * np.sin(angle)), axis=1) / np.sqrt(y.shape[1])


def farthest_centers(z, ids, count):

    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("字典提议 ID 重复")
    order = np.argsort(ids, kind="stable")
    z = z[order]
    first = int(np.argmin(np.sum((z - z.mean(axis=0)) ** 2, axis=1)))
    chosen, distance = [first], np.sum((z - z[first]) ** 2, axis=1)
    for _ in range(1, count):
        nxt = int(np.argmax(distance))
        if distance[nxt] <= 0:
            raise ValueError(f"合法字典不足 {count} 个不同中心")
        chosen.append(nxt)
        distance = np.minimum(distance, np.sum((z - z[nxt]) ** 2, axis=1))
    return order[np.asarray(chosen)]


def _scale(values):
    scale = float(np.sqrt(np.mean(values * values)))
    threshold = 1e-12 * max(1.0, float(np.max(np.abs(values))))
    return scale if scale >= threshold else 0.0


@dataclass
class Dictionary:
    bounds: np.ndarray
    periodic: np.ndarray
    center_y: np.ndarray
    center_embedding: np.ndarray
    h0: float
    rbf_means: np.ndarray
    source_anchor: np.ndarray
    anchor_log_pre: float
    anchor_log_jac: float
    source_scales: np.ndarray
    equal_source_scale: float
    difference_anchor: np.ndarray
    difference_scales: np.ndarray
    dictionary_ids: np.ndarray
    center_ids: np.ndarray

    @classmethod
    def fit(cls, y, source_u, log_pre, log_jac, bounds, periodic, sample_ids=None, *, centers=128):

        y, source_u = _array(y, 2), _array(source_u, 2)
        log_pre, log_jac = _array(log_pre, 1), _array(log_jac, 1)
        if source_u.shape != (len(y), 4) or len(log_pre) != len(y) or len(log_jac) != len(y):
            raise ValueError("四来源及密度数组与字典坐标不匹配")
        if centers != 128:
            raise ValueError("正式算法和最小示例均保留全部 128 RBF")
        sample_ids = np.arange(len(y)) if sample_ids is None else np.asarray(sample_ids)
        z = embedding(y, bounds, periodic)
        indices = farthest_centers(z, sample_ids, centers)
        cz = z[indices]
        distances = pdist(cz)
        positive = distances[distances > 0]
        if not len(positive):
            raise ValueError("RBF 基础带宽为零")
        h0 = float(np.median(positive))
        d2 = cdist(z, cz, metric="sqeuclidean")
        means = np.asarray([np.exp(-d2 / (2 * (h0 * factor) ** 2)).mean(axis=0) for factor in (0.5, 1.0, 2.0)])
        ref = indices[0]
        anchors = source_u[ref].copy()
        residuals = np.asarray([beta * (source_u - anchors) - (log_jac-log_jac[ref])[:, None] + (log_pre-log_pre[ref])[:, None] for beta in TEMPERATURES])
        scales = np.asarray([_scale(residuals[:, :, s]) for s in range(4)])
        equal_scale = _scale(residuals.mean(axis=2))
        differences = np.column_stack((source_u[:, 0]-source_u[:, 1], source_u[:, 0]-source_u[:, 2]))
        d_anchor = differences[ref].copy()
        d_scales = np.asarray([_scale(differences[:, i]-d_anchor[i]) for i in range(2)])
        return cls(np.asarray(bounds), np.asarray(periodic), y[indices], cz, h0, means,
                   anchors, float(log_pre[ref]), float(log_jac[ref]), scales, equal_scale, d_anchor,
                   d_scales, sample_ids.copy(), sample_ids[indices].copy())

    def blocks(self, y, source_u, log_pre, log_jac, region):

        y, source_u = _array(y, 2), _array(source_u, 2)
        log_pre, log_jac = _array(log_pre, 1), _array(log_jac, 1)
        if source_u.shape != (len(y), 4):
            raise ValueError("须提供四来源的无量纲能量")
        residuals = np.asarray([beta * (source_u-self.source_anchor) - (log_jac-self.anchor_log_jac)[:, None] + (log_pre-self.anchor_log_pre)[:, None] for beta in TEMPERATURES])
        source = np.zeros_like(residuals)
        np.divide(residuals, self.source_scales, out=source, where=self.source_scales > 0)
        source = np.tanh(source)
        d2 = cdist(embedding(y, self.bounds, self.periodic), self.center_embedding, "sqeuclidean")
        geometry = np.asarray([np.exp(-d2 / (2*(self.h0*factor)**2))-self.rbf_means[j] for j, factor in enumerate((0.5, 1.0, 2.0))])
        raw_diff = np.column_stack((source_u[:, 0]-source_u[:, 1], source_u[:, 0]-source_u[:, 2]))-self.difference_anchor
        diff = np.zeros_like(raw_diff)
        np.divide(raw_diff, self.difference_scales, out=diff, where=self.difference_scales > 0)
        equal_source = np.tanh(residuals.mean(axis=2)/self.equal_source_scale) if self.equal_source_scale else np.zeros(residuals.shape[:2])
        return {"source": source, "equal_source": equal_source, "geometry": geometry, "indicator": (np.asarray(region) == 0).astype(float), "difference": np.tanh(diff)}

    @staticmethod
    def assemble(blocks, source=0, beta_index=1, bandwidth_index=1, variant="mv"):
        source_column = blocks["equal_source"][beta_index, :, None] if source == 4 else blocks["source"][beta_index, :, source, None]
        columns = [source_column, blocks["geometry"][bandwidth_index], blocks["indicator"][:, None]]
        if variant in ("mv", "energy", "stacking"):
            columns.append(blocks["difference"])
        elif variant == "same_family":
            columns.append(blocks["difference"][:, :1])
        elif variant == "cross_family":
            columns.append(blocks["difference"][:, 1:])
        elif variant not in ("ss", "equal_energy"):
            raise ValueError(f"未知特征变体 {variant}")
        result = np.concatenate(columns, axis=1)
        if np.max(np.abs(result), initial=0) > 1 + 1e-12:
            raise ValueError("有界特征不满足 |phi|≤1")
        return result

    def transform(self, y, source_u, log_pre, log_jac, region, *, source=0, beta_index=1, bandwidth_index=1, variant="mv"):
        return self.assemble(self.blocks(y, source_u, log_pre, log_jac, region), source, beta_index, bandwidth_index, variant)

    def transform_partial(self, y, source_u, log_pre, log_jac, region, *, source=0, beta_index=1, bandwidth_index=1, variant="mv"):

        y, log_pre, log_jac = _array(y, 2), _array(log_pre, 1), _array(log_jac, 1)
        source_u = {int(key): _array(value, 1) for key, value in source_u.items()}
        needed = {0, 1, 2, 3} if source == 4 else {source}
        if variant in ("mv", "energy", "stacking"):
            needed |= {0, 1, 2}
        elif variant == "same_family":
            needed |= {0, 1}
        elif variant == "cross_family":
            needed |= {0, 2}
        elif variant not in ("ss", "equal_energy"):
            raise ValueError("partial 变体必须有明确定义的实际字典")
        if not needed.issubset(source_u) or any(len(v) != len(y) for v in source_u.values()):
            raise ValueError("部署缺少候选实际需要的来源")
        energy = np.mean([source_u[j]-self.source_anchor[j] for j in range(4)], axis=0) if source == 4 else source_u[source]-self.source_anchor[source]
        scale = self.equal_source_scale if source == 4 else self.source_scales[source]
        raw = TEMPERATURES[beta_index]*energy-(log_jac-self.anchor_log_jac)+(log_pre-self.anchor_log_pre)
        source_feature = np.tanh(raw/scale) if scale else np.zeros(len(y))
        d2 = cdist(embedding(y, self.bounds, self.periodic), self.center_embedding, "sqeuclidean")
        h = self.h0*(0.5, 1.0, 2.0)[bandwidth_index]
        geometry = np.exp(-d2/(2*h*h))-self.rbf_means[bandwidth_index]
        columns = [source_feature[:, None], geometry, (np.asarray(region) == 0)[:, None].astype(float)]
        difference_indices = (0, 1) if variant in ("mv", "energy", "stacking") else (0,) if variant == "same_family" else (1,) if variant == "cross_family" else ()
        for j in difference_indices:
            difference = source_u[0]-source_u[j+1]-self.difference_anchor[j]
            columns.append((np.tanh(difference/self.difference_scales[j]) if self.difference_scales[j] else np.zeros(len(y)))[:, None])
        return np.concatenate(columns, axis=1)

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, value):
        scalars = {"h0", "anchor_log_pre", "anchor_log_jac", "equal_source_scale"}
        return cls(**{k: v if k in scalars else np.asarray(v) for k, v in value.items()})
