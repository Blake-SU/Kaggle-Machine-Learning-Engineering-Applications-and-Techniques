import numpy as np
import pandas as pd

LOAD_BASE = [
    "log_v",
    "dev_med25",
    "dev_med169",
    "diff_prev",
    "diff_next",
    "s_logmed",
    "v_rel_s",
    "run_prev_v",
    "run_next_v",
]


def base_values(v, run_pos, run_len):
    v = np.asarray(v, dtype=float)
    pos = np.asarray(run_pos, dtype=np.int64)
    length = np.asarray(run_len, dtype=np.int64)
    assert len(v) == len(pos) == len(length) and np.isfinite(v).all() and (v >= 0).all()
    positive = v[v > 0]
    scale = float(np.median(positive)) if len(positive) else 1.0
    relative = v / scale
    z = np.log1p(relative)
    n = len(v)
    start = np.arange(n) - pos
    end = start + length - 1
    assert ((start >= 0) & (end < n)).all() and (length > 0).all()
    assert np.array_equal(pos, np.arange(n) - start)
    assert np.array_equal(v, v[start]) and np.array_equal(v, v[end])
    out = {"log_v": z, "s_logmed": np.full(n, np.median(z)), "v_rel_s": z - np.median(z)}
    for w in (25, 169):
        out[f"dev_med{w}"] = (
            z - pd.Series(z).rolling(w, center=True, min_periods=3).median().to_numpy()
        )
    out["diff_prev"] = np.r_[np.nan, np.diff(z)]
    out["diff_next"] = np.r_[np.diff(z), np.nan]
    before = np.full(n, np.nan)
    after = before.copy()
    valid = start > 0
    before[valid] = z[start[valid] - 1] - z[start[valid]]
    valid = end < n - 1
    after[valid] = z[end[valid] + 1] - z[start[valid]]
    out["run_prev_v"] = before
    out["run_next_v"] = after
    return relative, np.column_stack([out[c] for c in LOAD_BASE]).astype(np.float32)


TAIL_FEATURES = [
    f"residual_{w}_{kind}" for w in (25, 169) for kind in ("ref_log_n", "midrank", "abs_midrank")
]


def tail_arrays(values, reference_base, segment, positive):
    values = np.asarray(values, dtype=np.float64)
    segment = np.asarray(segment)
    query = np.asarray(positive) & np.isfinite(values)
    ref = np.flatnonzero(np.asarray(reference_base) & np.isfinite(values))
    n = np.full(len(values), len(ref), dtype=np.int64)
    if len(ref):
        _, inv, count = np.unique(segment[ref], return_inverse=True, return_counts=True)
        assert (count <= 2).all()
        n[ref] -= count[inv]
        first = np.full(len(count), len(ref), dtype=np.int64)
        last = np.zeros(len(count), dtype=np.int64)
        np.minimum.at(first, inv, np.arange(len(ref)))
        np.maximum.at(last, inv, np.arange(len(ref)))
        other = np.where(np.arange(len(ref)) == first[inv], last[inv], first[inv])
        paired = count[inv] > 1
    result = [np.where(query, np.log1p(n), np.nan)]
    for metric in (values, np.abs(values)):
        rv = metric[ref]
        sorted_values = np.sort(rv)
        lo = np.searchsorted(sorted_values, metric, side="left")
        hi = np.searchsorted(sorted_values, metric, side="right")
        numerator = lo + 0.5 * (hi - lo)
        if len(ref):
            numerator[ref] -= 0.5 + paired * ((rv[other] < rv) + 0.5 * (rv[other] == rv))
        rank = np.divide(numerator, n, out=np.full(len(values), np.nan), where=query & (n >= 24))
        assert ((rank[np.isfinite(rank)] >= 0) & (rank[np.isfinite(rank)] <= 1)).all()
        result.append(rank)
    return np.column_stack(result).astype(np.float32)


LOCAL_FEATURES = [
    f"local_{w}_{c}"
    for w in (25, 169, 673)
    for c in ("median_residual", "tail_position", "log_iqr", "zero_share", "positive_residual")
]
LOCAL_FEATURES += ["low_spell_log_len", "low_spell_position", "low_spell_depth"]


def sequence_features(hours, values):
    hours = np.asarray(hours, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    assert len(np.unique(hours)) == len(hours)
    grid = pd.Series(np.nan, index=np.arange(hours.min(), hours.max() + 1))
    grid.loc[hours] = np.log1p(values)
    zero = grid.where(grid.isna(), (grid == 0).astype(float))
    positive = grid.where(grid > 0)
    out = {}
    for w in (25, 169, 673):
        roll = grid.rolling(w, center=True, min_periods=12)
        q10, med, q90 = (roll.quantile(q) for q in (0.1, 0.5, 0.9))
        iqr = q90 - q10
        out[f"local_{w}_median_residual"] = grid - med
        out[f"local_{w}_tail_position"] = (grid - q10) / (iqr + 0.05)
        out[f"local_{w}_log_iqr"] = np.log1p(iqr)
        out[f"local_{w}_zero_share"] = zero.rolling(w, center=True, min_periods=12).mean()
        pmed = positive.rolling(w, center=True, min_periods=12).median()
        out[f"local_{w}_positive_residual"] = grid - pmed
    ref = np.expm1(pmed.to_numpy())
    observed = np.expm1(grid.to_numpy())
    low = np.isfinite(observed) & np.isfinite(ref) & (observed < 0.1 * ref)
    starts = np.flatnonzero(low & ~np.r_[False, low[:-1]])
    ends = np.flatnonzero(low & ~np.r_[low[1:], False]) + 1
    length = np.zeros(len(grid))
    position = np.zeros(len(grid))
    depth = np.full(len(grid), np.nan)
    for a, b in zip(starts, ends):
        length[a:b] = np.log1p(b - a)
        position[a:b] = np.arange(b - a) / max(b - a - 1, 1)
        depth[a:b] = np.mean((observed[a:b] + 1) / (ref[a:b] + 1))
    for name, arr in zip(LOCAL_FEATURES[-3:], (length, position, depth)):
        out[name] = pd.Series(arr, index=grid.index)
    return pd.DataFrame(out).loc[hours, LOCAL_FEATURES].to_numpy(dtype=np.float32)


NEARFLAT_FIELDS = ["log_len", "position", "range", "entry", "exit", "change_share", "level"]
NEARFLAT_FEATURES = [f"nearflat_{j}_{field}" for j in range(2) for field in NEARFLAT_FIELDS]


def nearflat_sequence(hours, values):
    hours = np.asarray(hours)
    values = np.asarray(values, dtype=np.float64)
    assert np.all(np.diff(hours) > 0) and np.isfinite(values).all()
    positive = values[values > 0]
    if not len(positive):
        return np.full((len(values), len(NEARFLAT_FEATURES)), np.nan, dtype=np.float32)
    scale = np.median(positive)
    v = values / scale
    delta = np.diff(v)
    adjacent = np.diff(hours) == 1
    output = []
    for tolerance in (0.001, 0.01):
        starts = np.r_[0, np.flatnonzero(~adjacent | (np.abs(delta) > tolerance)) + 1]
        ends = np.r_[starts[1:], len(v)]
        length = ends - starts
        group = np.repeat(np.arange(len(starts)), length)
        spread = np.maximum.reduceat(v, starts) - np.minimum.reduceat(v, starts)
        level = np.add.reduceat(v, starts) / length
        entry, exit = np.full(len(starts), np.nan), np.full(len(starts), np.nan)
        good = np.flatnonzero(
            (starts > 0) & (hours[starts] - hours[np.maximum(starts - 1, 0)] == 1)
        )
        entry[good] = v[starts[good]] - v[starts[good] - 1]
        good = np.flatnonzero(
            (ends < len(v)) & (hours[np.minimum(ends, len(v) - 1)] - hours[ends - 1] == 1)
        )
        exit[good] = v[ends[good]] - v[ends[good] - 1]
        changed = np.r_[False, delta != 0]
        changed[starts] = False
        share = np.add.reduceat(changed.astype(float), starts) / np.maximum(length - 1, 1)
        position = (np.arange(len(v)) - starts[group]) / np.maximum(length[group] - 1, 1)
        output.extend(
            [
                np.log1p(length[group]),
                position,
                spread[group],
                entry[group],
                exit[group],
                share[group],
                level[group],
            ]
        )
    return np.column_stack(output).astype(np.float32)


EPISODE_FIELDS = ["log_len", "position", "low_fraction", "bridge_log_n", "pulse_residual_max"]
EPISODE_FEATURES = [
    f"episode_{kind}_{field}" for kind in ("zero", "relative") for field in EPISODE_FIELDS
]


def episode_sequence(hours, low, valid, pulse_score, max_pulse=6):
    hours = np.asarray(hours, dtype=np.int64)
    assert len(np.unique(hours)) == len(hours) and ((hours >= 0) & (hours < 8784)).all()
    state = np.full(8784, -1, dtype=np.int8)
    valid = np.asarray(valid, bool)
    state[hours[valid]] = np.asarray(low, bool)[valid].astype(np.int8)
    high = state == 0
    starts = np.flatnonzero(high & ~np.r_[False, high[:-1]])
    ends = np.flatnonzero(high & ~np.r_[high[1:], False]) + 1
    closed = state == 1
    bridges = np.zeros(8784, dtype=bool)
    for a, b in zip(starts, ends):
        if b - a <= max_pulse and a > 0 and b < 8784 and state[a - 1] == 1 and state[b] == 1:
            closed[a:b] = True
            bridges[a] = True
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    ends = np.flatnonzero(closed & ~np.r_[closed[1:], False]) + 1
    score = np.full(8784, np.nan)
    score[hours] = pulse_score
    out = np.full((8784, 5), np.nan, dtype=np.float32)
    out[hours[valid], :4] = 0
    for a, b in zip(starts, ends):
        out[a:b, 0] = np.log1p(b - a)
        out[a:b, 1] = np.arange(b - a) / max(b - a - 1, 1)
        out[a:b, 2] = np.mean(state[a:b] == 1)
        out[a:b, 3] = np.log1p(bridges[a:b].sum())
        pulses = score[a:b][(state[a:b] == 0) & np.isfinite(score[a:b])]
        if len(pulses):
            out[a:b, 4] = pulses.max()
    return out[hours]
