import numpy as np
import pandas as pd

STATS = [
    "log_count",
    "active_fraction",
    "q10_residual",
    "q50_residual",
    "q90_residual",
    "spread",
    "change_fraction",
    "std",
]
EXTERIOR_FEATURES = [f"exterior_{side}_{s}" for side in ("before", "after") for s in STATS]


def trailing_context(grid):
    s = pd.Series(grid)
    r = s.rolling(168, min_periods=24)
    n = s.notna().astype(float).rolling(168, min_periods=1).sum().to_numpy()
    active = (
        pd.Series(np.where(np.isfinite(grid), (grid > 0).astype(float), np.nan))
        .rolling(168, min_periods=24)
        .mean()
        .to_numpy()
    )
    q = [r.quantile(p).to_numpy() for p in (0.1, 0.5, 0.9)]
    edge = np.full(len(grid), np.nan)
    valid = np.isfinite(grid[1:]) & np.isfinite(grid[:-1])
    edge[1:] = np.where(valid, grid[1:] != grid[:-1], np.nan)
    change = pd.Series(edge).rolling(167, min_periods=24).mean().to_numpy()
    return np.column_stack([np.log1p(n), active, *q, q[2] - q[0], change, r.std(ddof=0).to_numpy()])


def event_exterior(hours, values, starts, ends):
    grid = np.full(8784, np.nan)
    logs = np.log1p(values)
    grid[hours] = logs
    out = np.full((len(hours), 16), np.nan, dtype=np.float32)
    for side, context, query in (
        (0, trailing_context(grid), starts - 1),
        (1, trailing_context(grid[::-1])[::-1], ends + 1),
    ):
        valid = (query >= 0) & (query < 8784)
        block = np.full((len(hours), 8), np.nan)
        block[valid] = context[query[valid]]
        block[:, 2:5] = logs[:, None] - block[:, 2:5]
        out[:, side * 8 : (side + 1) * 8] = block
    return out


RECOVERY_FEATURES = (
    ["recovery_ref_log_n", "recovery_ref_log_median"]
    + [
        f"recovery_{side}_{s}"
        for side in ("before", "after")
        for s in ("log_n", "active_fraction", "effective_fraction", "relative_energy")
    ]
    + ["recovery_effective_balance", "recovery_energy_balance"]
)


def sequence_recovery(h, v, length, rs, re):
    h = np.asarray(h, dtype=np.int64)
    v = np.asarray(v, dtype=np.float64)
    assert np.all(np.diff(h) > 0) and np.isfinite(v).all() and np.all(v >= 0)
    assert np.all((rs <= h) & (h <= re))
    ref = v[(v > 0) & (length < 24)]
    out = np.full((len(h), 12), np.nan, dtype=np.float32)
    out[:, 0] = np.log1p(len(ref))
    supported = len(ref) >= 24
    if supported:
        median, cap = np.quantile(ref, [0.5, 0.95])
        out[:, 1] = np.log1p(median)
        effective = (v > 0.1 * median).astype(np.float64)
        energy = np.minimum(v, cap) / median
    active_prefix = np.r_[0.0, np.cumsum(v > 0)]
    if supported:
        effective_prefix = np.r_[0.0, np.cumsum(effective)]
        energy_prefix = np.r_[0.0, np.cumsum(energy)]
    before = np.searchsorted(h, rs, side="left")
    after = np.searchsorted(h, re, side="right")
    for side, (lo, hi) in enumerate(
        (
            (np.zeros(len(h), dtype=np.int64), before),
            (after, np.full(len(h), len(h), dtype=np.int64)),
        )
    ):
        n = hi - lo
        good = n >= 24
        out[:, 2 + side * 4] = np.log1p(n)
        out[:, 3 + side * 4] = np.divide(
            active_prefix[hi] - active_prefix[lo], n, out=np.full(len(h), np.nan), where=good
        )
        if supported:
            out[:, 4 + side * 4] = np.divide(
                effective_prefix[hi] - effective_prefix[lo],
                n,
                out=np.full(len(h), np.nan),
                where=good,
            )
            out[:, 5 + side * 4] = np.log1p(
                np.divide(
                    energy_prefix[hi] - energy_prefix[lo],
                    n,
                    out=np.full(len(h), np.nan),
                    where=good,
                )
            )
    out[:, 10] = out[:, 8] - out[:, 4]
    out[:, 11] = out[:, 9] - out[:, 5]
    return out


PERIODS = (24, 168)
HARMONIC_FEATURES = ["harmonic_ref_log_n"] + [
    f"harmonic_{period}_{phase}_{signal}"
    for period in PERIODS
    for phase in ("cos", "sin")
    for signal in ("log_reading", "active")
]


def harmonic_sequence(h, v, segments, length):
    h = np.asarray(h, dtype=np.int64)
    v = np.asarray(v, dtype=np.float64)
    _, g, count = np.unique(segments, return_inverse=True, return_counts=True)
    assert len(np.unique(h)) == len(h) and np.array_equal(count[g], length)
    assert np.isfinite(v).all() and np.all(v >= 0)
    ref = np.asarray(length) < 24

    def remaining(values):
        w = np.where(ref, values, 0.0)
        return w.sum() - np.bincount(g, weights=w, minlength=len(count))

    n = remaining(np.ones(len(h)))
    d = np.maximum(n, 1.0)
    out = np.full((len(count), len(HARMONIC_FEATURES)), np.nan, dtype=np.float64)
    out[:, 0] = np.log1p(n)
    signals = [np.log1p(v), (v > 0).astype(np.float64)]
    sums = [(remaining(y), remaining(y * y)) for y in signals]
    j = 1
    for period in PERIODS:
        angle = 2 * np.pi * (h % period) / period
        for basis in (np.cos(angle), np.sin(angle)):
            sx, sxx = remaining(basis), remaining(basis * basis)
            vx = sxx - sx * sx / d
            tx = (
                64
                * np.finfo(float).eps
                * np.maximum.reduce([np.abs(sxx), np.abs(sx * sx / d), np.ones(len(count))])
            )
            for y, (sy, syy) in zip(signals, sums):
                vy = syy - sy * sy / d
                ty = (
                    64
                    * np.finfo(float).eps
                    * np.maximum.reduce([np.abs(syy), np.abs(sy * sy / d), np.ones(len(count))])
                )
                good = (n >= 168) & (vx > tx) & (vy > ty)
                cov = remaining(basis * y) - sx * sy / d
                r = np.divide(
                    cov,
                    np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0)),
                    out=np.full(len(count), np.nan),
                    where=good,
                )
                assert np.all(np.abs(r[np.isfinite(r)]) <= 1 + 1e-6)
                out[:, j] = np.clip(r, -1, 1)
                j += 1
    return out[g].astype(np.float32)
