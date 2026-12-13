import numpy as np
import pandas as pd

REGIME_FEATURES = [
    "long_daily_level",
    "long_daily_coverage",
    "long_year_log_positive_days",
    "long_regime_log_days",
    "long_regime_log_positive_days",
    "long_regime_position",
    "long_regime_level",
    "long_regime_spread",
    "long_regime_prev_shift",
    "long_regime_next_shift",
    "long_regime_prev_separation",
    "long_regime_next_separation",
    "long_regime_vs_other_min",
    "long_regime_vs_other_max",
    "long_regime_year_range",
    "long_regime_count",
    "long_point_regime_residual",
]
WINDOW_FEATURES = [
    f"long_{side}56_{stat}"
    for side in ("before", "after")
    for stat in ("log_days", "level", "spread", "active")
] + [
    "long_change56_level",
    "long_change56_active",
    "long_change56_separation",
    "long_point_before56_residual",
    "long_point_after56_residual",
]
LONG_FEATURES = REGIME_FEATURES + WINDOW_FEATURES


def quantile_segments(log_positive_daily, max_segments=4, min_days=45):
    z = np.asarray(log_positive_daily, dtype=float)
    assert z.shape == (366,)
    segments = [(0, 366)]
    while len(segments) < max_segments:
        winner = None
        for j, (a, b) in enumerate(segments):
            for cut in range(((a // 7) + 1) * 7, b, 7):
                left, right = z[a:cut], z[cut:b]
                left, right = left[np.isfinite(left)], right[np.isfinite(right)]
                if min(len(left), len(right)) < min_days:
                    continue
                contrast = abs(np.median(left) - np.median(right))
                score = contrast * min(len(left), len(right)) ** 0.25
                if score > 1e-12 and (winner is None or score > winner[0]):
                    winner = (score, j, cut)
        if winner is None:
            break
        _, j, cut = winner
        a, b = segments[j]
        segments[j : j + 1] = [(a, cut), (cut, b)]
    return segments


def signed_separation(left, right):
    l10, l50, l90 = left
    r10, r50, r90 = right
    return np.where(r50 >= l50, np.maximum(r10 - l90, 0), -np.maximum(l10 - r90, 0))


def daily_context(median, coverage, active):
    median, coverage, active = [np.asarray(v, dtype=float) for v in (median, coverage, active)]
    assert median.shape == coverage.shape == active.shape == (366,)
    valid = (coverage >= 0.5) & np.isfinite(median)
    positive = valid & (median > 0)
    reference = float(np.median(median[positive])) if positive.any() else np.nan
    z = np.full(366, np.nan)
    z[positive] = np.log(median[positive] / reference)
    level = np.where(valid, np.log1p(median / reference), np.nan)
    activity = np.where(valid, active, np.nan)
    parts = quantile_segments(z)
    q = []
    counts = []
    for a, b in parts:
        values = z[a:b][np.isfinite(z[a:b])]
        counts.append(len(values))
        q.append(np.quantile(values, [0.1, 0.5, 0.9]) if len(values) else np.full(3, np.nan))
    q = np.asarray(q)
    result = {c: np.full(366, np.nan) for c in LONG_FEATURES}
    result["long_daily_level"] = level
    result["long_daily_coverage"] = coverage
    result["long_year_log_positive_days"][:] = np.log1p(positive.sum())
    result["long_regime_count"][:] = len(parts)
    if np.isfinite(q[:, 1]).any():
        result["long_regime_year_range"][:] = np.nanmax(q[:, 1]) - np.nanmin(q[:, 1])
    for j, (a, b) in enumerate(parts):
        result["long_regime_log_days"][a:b] = np.log1p(b - a)
        result["long_regime_log_positive_days"][a:b] = np.log1p(counts[j])
        result["long_regime_position"][a:b] = np.arange(b - a) / max(b - a - 1, 1)
        result["long_regime_level"][a:b] = q[j, 1]
        result["long_regime_spread"][a:b] = q[j, 2] - q[j, 0]
        if j:
            result["long_regime_prev_shift"][a:b] = q[j, 1] - q[j - 1, 1]
            result["long_regime_prev_separation"][a:b] = signed_separation(q[j - 1], q[j])
        if j + 1 < len(parts):
            result["long_regime_next_shift"][a:b] = q[j + 1, 1] - q[j, 1]
            result["long_regime_next_separation"][a:b] = signed_separation(q[j], q[j + 1])
        others = np.delete(q[:, 1], j)
        if np.isfinite(others).any():
            result["long_regime_vs_other_min"][a:b] = q[j, 1] - np.nanmin(others)
            result["long_regime_vs_other_max"][a:b] = q[j, 1] - np.nanmax(others)
    quantiles = []
    for side, reverse in [("before", False), ("after", True)]:
        source = pd.Series(level[::-1] if reverse else level)
        roll = source.shift(1).rolling(56, min_periods=28)
        qq = [roll.quantile(p).to_numpy() for p in (0.1, 0.5, 0.9)]
        n = source.notna().astype(float).shift(1).rolling(56, min_periods=1).sum().to_numpy()
        a = (
            pd.Series(activity[::-1] if reverse else activity)
            .shift(1)
            .rolling(56, min_periods=28)
            .mean()
            .to_numpy()
        )
        if reverse:
            qq = [v[::-1] for v in qq]
            n, a = n[::-1], a[::-1]
        quantiles.append(qq)
        result[f"long_{side}56_log_days"] = np.log1p(np.nan_to_num(n))
        result[f"long_{side}56_level"] = qq[1]
        result[f"long_{side}56_spread"] = qq[2] - qq[0]
        result[f"long_{side}56_active"] = a
    result["long_change56_level"] = quantiles[1][1] - quantiles[0][1]
    result["long_change56_separation"] = signed_separation(quantiles[0], quantiles[1])
    result["long_change56_active"] = result["long_after56_active"] - result["long_before56_active"]
    return result, reference


def sequence_long_context(hours, values):
    h, v = np.asarray(hours, dtype=np.int64), np.asarray(values, dtype=float)
    assert len(np.unique(h)) == len(h) and np.all((h >= 0) & (h < 8784))
    assert np.isfinite(v).all() and np.all(v >= 0)
    day = h // 24
    t = pd.DataFrame({"day": day, "v": v, "active": (v > 0).astype(float)})
    d = (
        t.groupby("day", sort=True)
        .agg(median=("v", "median"), count=("v", "size"), active=("active", "mean"))
        .reindex(np.arange(366))
    )
    result, reference = daily_context(d["median"], d["count"].fillna(0) / 24, d["active"])
    out = np.column_stack([result[c][day] for c in LONG_FEATURES])
    point = np.log1p(v / reference)
    regime = result["long_regime_level"][day]
    expected = np.full(len(day), np.nan)
    known = np.isfinite(regime)
    expected[known] = np.logaddexp(0, regime[known])
    out[:, LONG_FEATURES.index("long_point_regime_residual")] = point - expected
    for side in ("before", "after"):
        out[:, LONG_FEATURES.index(f"long_point_{side}56_residual")] = (
            point - result[f"long_{side}56_level"][day]
        )
    return out.astype(np.float32)
