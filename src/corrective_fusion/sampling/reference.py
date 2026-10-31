from dataclasses import dataclass
import math
import time

import numpy as np

from .rejection import (SampleBatch, SamplerFailed, SamplingExhausted, open_uniform, regional_sample,
                        validate_alpha, _check_rejection_request)


@dataclass
class ReferenceState:
    features_fn: object
    alpha: np.ndarray
    quota: int
    log_constants: np.ndarray
    identifier: str = ""

    def __post_init__(self):
        self.alpha = validate_alpha(self.alpha)
        self.log_constants = np.asarray(self.log_constants, dtype=float)
        if not 1 <= self.quota <= 7 or self.log_constants.shape != (2,) or not np.isfinite(self.log_constants).all():
            raise ValueError("参考混合的状态需要有效配额及两区域log常数")


class DefensiveReference:
    def __init__(self, base, states, log_base_legal_mass, log_wide_legal_mass):
        if not states:
            raise ValueError("防御参考需所有已冻结采用状态")
        if not np.all(np.isfinite([log_base_legal_mass, log_wide_legal_mass])):
            raise ValueError("参考密度需要base与wide合法质量，不能假定为1")
        self.base, self.states = base, tuple(states)
        self.log_base_legal_mass = float(log_base_legal_mass)
        self.log_wide_legal_mass = float(log_wide_legal_mass)

    def with_masses(self, base_mass, wide_mass, state_masses):

        if len(state_masses) != len(self.states):
            raise ValueError("联合常数向量与冻结候选数不同")
        states = [ReferenceState(s.features_fn, s.alpha, s.quota, np.log(a), s.identifier)
                  for s, a in zip(self.states, state_masses)]
        return DefensiveReference(self.base, states, np.log(base_mass), np.log(wide_mass))

    def log_prob_joint(self, y, *, base_mass, wide_mass, state_masses):
        return self.with_masses(base_mass, wide_mass, state_masses).log_prob(y)

    def log_prob(self, y):
        y = np.asarray(y, dtype=float)
        valid = np.asarray(self.base.domain.valid(y), bool)
        answer = np.full(len(y), -np.inf)
        if not valid.any():
            return answer
        points = y[valid]
        components = [math.log(.5) + self.base.log_pre(points) - self.log_base_legal_mass,
                      np.full(len(points), math.log(.25) - self.base.log_volume - self.log_wide_legal_mass)]
        for state in self.states:
            for region, proportion in ((0, state.quota / 8), (1, 1 - state.quota / 8)):
                components.append(math.log(.25 / len(self.states) * proportion)
                                  + self.base.log_regional(points, state.features_fn, state.alpha, region,
                                                           state.log_constants[region]))
        answer[valid] = np.logaddexp.reduce(np.stack(components), axis=0)
        return answer

    def _legal_sample(self, count, rng, wide, max_proposals, chunk_size, start_id):
        points, identifiers, accepted, drawn = [], [], 0, 0
        while accepted < count and (max_proposals is None or drawn < max_proposals):
            size = chunk_size if max_proposals is None else min(chunk_size, max_proposals - drawn)
            if wide:
                y = self.base.lower + (self.base.upper - self.base.lower) * open_uniform(rng, (size, self.base.dimension))
            else:
                y = self.base.sample_pre(size, rng)
            mask = np.asarray(self.base.domain.valid(y), bool)
            idx = np.flatnonzero(mask)[:count - accepted]
            points.append(y[idx])
            identifiers.append(start_id + drawn + idx)
            drawn += size
            accepted += len(idx)
        counters = {"pre_proposals": drawn, "mask_evaluations": drawn, "accepted": accepted,
                    "wide_proposals": drawn if wide else 0}
        complete = accepted == count
        failure = None if complete else {"kind": "proposal_cap", "limit": max_proposals}
        batch = SampleBatch(np.concatenate(points) if points else np.empty((0, self.base.dimension)),
                            np.concatenate(identifiers) if identifiers else np.empty(0, int), counters, -1,
                            status="complete" if complete else "exhausted", requested=count, failure=failure)
        if accepted < count:
            raise SamplingExhausted("防御参考合法筛选耗尽预算", batch)
        return batch

    def sample(self, n, rng, *, max_proposals=None, chunk_size=1024, stream_id="reference"):
        _check_rejection_request([n], 0, chunk_size, max_proposals)
        start = time.perf_counter()
        weights = [.5, .25]
        for state in self.states:
            weights.extend([.25 / len(self.states) * state.quota / 8,
                            .25 / len(self.states) * (1 - state.quota / 8)])
        choice = rng.choice(len(weights), size=n, p=weights)
        output = np.empty((n, self.base.dimension))
        ids = np.empty(n, dtype=np.int64)
        completed = np.zeros(n, dtype=bool)
        total_draws, source_evaluations = 0, 0
        component_costs = []
        for component in range(len(weights)):
            where = np.flatnonzero(choice == component)
            if not len(where):
                continue
            remaining = None if max_proposals is None else max_proposals - total_draws
            if remaining is not None and remaining < 1:
                raise SamplingExhausted("防御参考所有分量共用的 proposal 预算耗尽", {
                    "completed_components": component_costs, "completed_positions": np.flatnonzero(completed),
                    "completed_y": output[completed].copy(), "completed_ids": ids[completed].copy(),
                    "failure_kind": "proposal_cap"})
            try:
                if component < 2:
                    batch = self._legal_sample(len(where), rng, component == 1, remaining, chunk_size, total_draws)
                else:
                    state = self.states[(component - 2) // 2]
                    region = (component - 2) % 2
                    batch = regional_sample(self.base, state.features_fn, state.alpha, region, len(where), rng,
                                            max_proposals=remaining, chunk_size=chunk_size, start_id=total_draws)
            except SamplerFailed as exc:
                exception = SamplingExhausted if isinstance(exc, SamplingExhausted) else SamplerFailed
                raise exception(str(exc), {"completed_components": component_costs,
                    "completed_positions": np.flatnonzero(completed), "completed_y": output[completed].copy(),
                    "completed_ids": ids[completed].copy(), "failed_component": component, "partial": exc.partial}) from exc
            output[where], ids[where] = batch.y, batch.ids
            completed[where] = True
            total_draws += batch.counters["pre_proposals"]
            source_evaluations += batch.counters.get("feature_evaluations", 0)
            component_costs.append({"component": component, **batch.counters})
        return SampleBatch(output, ids, {"pre_proposals": total_draws, "mask_evaluations": total_draws,
                                        "feature_evaluations": source_evaluations, "accepted": n,
                                        "components": component_costs, "wall_seconds": time.perf_counter() - start},
                           -1, stream_id, requested=n)


def _mass_info(value):
    if hasattr(value, "estimates"):
        estimates = np.asarray(value.estimates)
        bounds = np.asarray([[v.low, v.high] for v in value.intervals])
    elif isinstance(value, dict):
        estimates = np.asarray(value.get("estimate", value.get("estimates")), dtype=float)
        if "intervals" in value:
            bounds = np.asarray([[v["low"], v["high"]] for v in value["intervals"]], dtype=float)
        else:
            bounds = np.asarray(value.get("bounds", np.stack((estimates, estimates), axis=-1)), dtype=float)
    else:
        estimates = np.asarray(value, dtype=float)
        bounds = np.stack((estimates, estimates), axis=-1)
    if not np.isfinite(estimates).all() or np.any(estimates <= 0):
        raise ValueError("参考密度的点常数必须严格正且有限")
    if bounds.shape != estimates.shape + (2,) or np.any(bounds[..., 0] > bounds[..., 1]):
        raise ValueError("参考常数范围的形状或顺序错误")
    return estimates, bounds


class ReferenceMixture(DefensiveReference):


    def __init__(self, base, states, wide_mass, base_mass):
        converted, intervals = [], []
        for state in states:
            if isinstance(state, ReferenceState):
                converted.append(state)
                mass = np.exp(state.log_constants)
                intervals.append(np.stack((mass, mass), axis=-1))
            else:
                candidate, features_fn, constants = state
                mass, bounds = _mass_info(constants)
                if mass.shape != (2,) or bounds.shape != (2, 2):
                    raise ValueError("每个候选需要两个区域常数及其界")
                converted.append(ReferenceState(features_fn, candidate.alpha, candidate.k,
                                                 np.log(mass), candidate.name))
                intervals.append(bounds)
        bm, bb = _mass_info(base_mass)
        if bm.shape == (2,):
            bm, bb = bm.sum(), bb.sum(axis=0)
            bb = np.asarray([np.nextafter(bb[0], -np.inf), np.nextafter(bb[1], np.inf)])
        wm, wb = _mass_info(wide_mass)
        if np.ndim(bm) != 0 or np.ndim(wm) != 0:
            raise ValueError("base与wide的合法质量应为标量")
        self.base_bounds, self.wide_bounds = np.asarray(bb), np.asarray(wb)
        self.state_bounds = np.asarray(intervals)
        super().__init__(base, converted, float(np.log(bm)), float(np.log(wm)))

    def log_prob_interval(self, y):

        upper_mass = self.state_bounds[:, :, 1]
        lower_mass = self.state_bounds[:, :, 0]
        low = self.log_prob_joint(y, base_mass=self.base_bounds[1], wide_mass=self.wide_bounds[1],
                                  state_masses=upper_mass)
        if min(self.base_bounds[0], self.wide_bounds[0], float(lower_mass.min())) <= 0:
            high = np.full(len(y), np.inf)
        else:
            high = self.log_prob_joint(y, base_mass=self.base_bounds[0], wide_mass=self.wide_bounds[0],
                                       state_masses=lower_mass)
        return np.nextafter(low, -np.inf), np.nextafter(high, np.inf)
