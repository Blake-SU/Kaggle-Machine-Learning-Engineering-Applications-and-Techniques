import numpy as np
import pandas as pd


def quarter_median(survival, thresholds, cap, empirical_values=None):
    thresholds = np.asarray(thresholds, dtype=float)
    assert thresholds[0] == 0 and thresholds[-1] == cap - 0.25
    assert np.all(np.diff(thresholds) > 0)
    assert survival.ndim == 2 and survival.shape[1] == len(thresholds)
    assert np.isfinite(survival).all()
    s = np.minimum.accumulate(np.clip(survival, 0, 1), axis=1)
    empirical_cdf = None
    if empirical_values is not None:
        assert np.isfinite(empirical_values).all()
        assert np.allclose(
            np.asarray(empirical_values) * 4,
            np.rint(np.asarray(empirical_values) * 4),
            atol=1e-6,
            rtol=0,
        )
        bins = np.rint(np.asarray(empirical_values) * 4).astype(int)
        assert bins.min() >= 0 and bins.max() <= int(cap * 4)
        empirical_cdf = np.cumsum(np.bincount(bins, minlength=int(cap * 4) + 1))
    result = np.zeros(len(s), dtype=np.float64)
    for value in np.arange(0, cap, 0.25):
        right = min(int(np.searchsorted(thresholds, value, side="left")), len(thresholds) - 1)
        left = max(right - 1, 0)
        if thresholds[right] == value or left == right:
            p = s[:, right]
        else:
            w = (value - thresholds[left]) / (thresholds[right] - thresholds[left])
            if empirical_cdf is not None:
                a = empirical_cdf[int(round(thresholds[left] * 4))]
                b = empirical_cdf[int(round(thresholds[right] * 4))]
                if b > a:
                    w = (empirical_cdf[int(round(value * 4))] - a) / (b - a)
            p = s[:, left] + w * (s[:, right] - s[:, left])
        result += 0.25 * (p > 0.5)
    return result


def decreasing_projection(values, chunk=32768):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 2 and values.shape[1] > 0 and np.isfinite(values).all()
    result = np.empty_like(values)
    for start in range(0, len(values), chunk):
        block = np.clip(values[start : start + chunk], 0, 1)
        n, width = block.shape
        rows = np.arange(n)
        means = np.zeros_like(block)
        weights = np.zeros(block.shape, dtype=np.int32)
        sizes = np.zeros(n, dtype=np.int32)
        for j in range(width):
            means[rows, sizes] = block[:, j]
            weights[rows, sizes] = 1
            sizes += 1
            while True:
                tail = sizes - 1
                merge = (tail > 0) & (means[rows, np.maximum(tail - 1, 0)] < means[rows, tail])
                rr = rows[merge]
                if not len(rr):
                    break
                right = tail[merge]
                left = right - 1
                total = weights[rr, left] + weights[rr, right]
                means[rr, left] = (
                    means[rr, left] * weights[rr, left] + means[rr, right] * weights[rr, right]
                ) / total
                weights[rr, left] = total
                sizes[rr] -= 1
        index = np.zeros(n, dtype=np.int32)
        end = weights[:, 0].copy()
        for j in range(width):
            move = j >= end
            index[move] += 1
            end[move] += weights[rows[move], index[move]]
            result[start : start + n, j] = means[rows, index]
    assert np.all(np.diff(result, axis=1) <= 0)
    return result


def summarize(survival, thresholds, cap, train_values):
    thresholds = np.asarray(thresholds, dtype=float)
    assert thresholds[0] == 0 and thresholds[-1] == cap - 0.25
    assert survival.shape[1] == len(thresholds) and np.isfinite(survival).all()
    s = np.minimum.accumulate(np.clip(survival, 0, 1), axis=1)
    bins = np.rint(np.asarray(train_values) * 4).astype(int)
    assert bins.min() >= 0 and bins.max() <= int(cap * 4)
    cdf = np.cumsum(np.bincount(bins, minlength=int(cap * 4) + 1))
    mean = np.zeros(len(s), dtype=np.float64)
    second = np.zeros(len(s), dtype=np.float64)
    qs = {q: np.zeros(len(s), dtype=np.float64) for q in [0.25, 0.5, 0.75]}
    for value in np.arange(0, cap, 0.25):
        right = min(int(np.searchsorted(thresholds, value, side="left")), len(thresholds) - 1)
        left = max(right - 1, 0)
        if thresholds[right] == value or left == right:
            p = s[:, right]
        else:
            w = (value - thresholds[left]) / (thresholds[right] - thresholds[left])
            a = cdf[int(round(thresholds[left] * 4))]
            b = cdf[int(round(thresholds[right] * 4))]
            if b > a:
                w = (cdf[int(round(value * 4))] - a) / (b - a)
            p = s[:, left] + w * (s[:, right] - s[:, left])
        mean += 0.25 * p
        second += 0.25 * (2 * value + 0.25) * p
        for q in qs:
            qs[q] += 0.25 * (p > 1 - q)
    out = dict(
        mean=mean,
        std=np.sqrt(np.maximum(second - mean**2, 0)),
        q25=qs[0.25],
        q50=qs[0.5],
        q75=qs[0.75],
        p_on=s[:, 0],
        p_cap=s[:, -1],
    )
    for threshold in [5, 15]:
        where = np.flatnonzero(thresholds == threshold)
        assert len(where) == 1
        out[f"p_over{threshold}"] = s[:, where[0]]
    return pd.DataFrame(out, dtype=np.float32)


def assigned_quantiles(ids):
    ids = np.asarray(ids)
    assert ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer) and (ids >= 0).all()
    with np.errstate(over="ignore"):
        z = ids.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    q = ((z >> np.uint64(11)).astype(np.float64) + 0.5) / 2**53
    q = np.minimum(q, np.nextafter(1.0, 0.0))
    assert ((q > 0) & (q < 1)).all()
    return q


def with_memory(summary, train, test, target):
    frame = summary.add_prefix(f"cdf_{target}_")
    raw = pd.concat(
        [train[["household_id", "timestamp"]], test[["household_id", "timestamp"]]], ignore_index=True
    )
    for stat in ["mean", "p_on"]:
        column = f"cdf_{target}_{stat}"
        for span in [4, 12, 48]:
            frame[f"{column}_ewmdiff{span}"] = np.float32(0)
        for _, d in raw.groupby("household_id", sort=False):
            d = d.sort_values("timestamp")
            series = (
                pd.Series(frame.loc[d.index, column].to_numpy(), index=d.timestamp)
                .asfreq("30min")
                .ffill()
            )
            for span in [4, 12, 48]:
                frame.loc[d.index, f"{column}_ewmdiff{span}"] = (
                    (series.ewm(span=span, adjust=False).mean() - series)
                    .loc[d.timestamp]
                    .to_numpy(dtype=np.float32)
                )
    return frame
