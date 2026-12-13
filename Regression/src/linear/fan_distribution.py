import numpy as np
import pandas as pd

from .equipment import aligned_clock
from .ordinal import median_link

GRID = np.arange(0, 30, 0.25)


def histogram_cdf(values, weights):
    values = np.asarray(values)
    index = np.rint(values * 4).astype(int)
    assert np.allclose(values, index / 4) and np.all((index >= 0) & (index <= 120))
    masses = np.bincount(index, weights=weights, minlength=121)
    assert masses.sum() > 0
    return (np.cumsum(masses) / masses.sum())[:120]


def background_cdf(train, raw, model, cutoff):
    off = train.loc[(train.cooling_energy == 0) & (train.heating_energy == 0)].copy()
    if len(off):
        age = (cutoff - off.timestamp).dt.total_seconds().to_numpy() / 86400
        off["_w"] = np.exp(-np.log(2) * age / 30.0)
        base = histogram_cdf(off.fan_energy.to_numpy(), off["_w"].to_numpy())
    else:
        base = (GRID >= model["background"]).astype(float)
    result = np.broadcast_to(base, (len(raw), 120)).copy()
    smooth = result.copy()
    if len(off) == 0:
        return result, smooth
    off["Schedule"] = off.Schedule.fillna("__MISSING__")
    off["_clock"] = [aligned_clock(t, model)[0] for t in off.timestamp]
    off["_phase"] = [aligned_clock(t, model)[1] for t in off.timestamp]
    query = pd.DataFrame(
        {
            "Schedule": raw.Schedule.fillna("__MISSING__").to_numpy(),
            "_clock": [aligned_clock(t, model)[0] for t in raw.timestamp],
            "_phase": [aligned_clock(t, model)[1] for t in raw.timestamp],
        }
    )
    for columns, stored in [
        (["Schedule"], "schedule"),
        (["Schedule", "_clock"], "clock"),
        (["Schedule", "_clock", "_phase"], "phase"),
    ]:
        if model.get(stored) is None:
            continue

        key_columns = columns[0] if len(columns) == 1 else columns
        positions = query.groupby(key_columns, sort=False).indices
        for key, g in off.groupby(key_columns, sort=False):
            if key not in positions:
                continue
            rows = positions[key]
            w = g["_w"].to_numpy()
            child = histogram_cdf(g.fan_energy.to_numpy(), w)
            if len(g) >= 20:
                result[rows] = child
            effective = w.sum() ** 2 / np.dot(w, w)
            weight = effective / (effective + 20.0)
            parent = smooth[rows]
            smooth[rows] = parent + weight * (child - parent)
    return result, np.clip(smooth, 0, 1)


def scaled_cdf(survival, ratio, grid=GRID):
    assert ratio >= 0 and survival.shape[1] == 240
    if ratio == 0:
        return np.ones((len(survival), len(grid)))
    index = np.floor(np.asarray(grid) / ratio * 4 + 1e-10).astype(int)
    cdf = np.column_stack([1 - survival, np.ones(len(survival))])
    return cdf[:, np.minimum(index, 240)]


def negative_dependence_cdf(background, cooling, heating):
    assert background.shape == cooling.shape == heating.shape
    for value in [background, cooling, heating]:
        assert np.isfinite(value).all() and np.all((value >= -1e-12) & (value <= 1 + 1e-12))
        assert np.all(np.diff(value, axis=1) >= -1e-12)
    joint = np.maximum(np.minimum(cooling, heating) - (1 - np.maximum(cooling, heating)), 0)
    return np.clip(background * joint, 0, 1)


def quantile(cdf, q):
    return (cdf < q).sum(axis=1) * 0.25


def distribution_features(cdf, prefix):
    survival = 1 - cdf
    mean = survival.sum(axis=1) * 0.25
    second = (survival * (2 * GRID + 0.25)[None, :]).sum(axis=1) * 0.25
    sd = np.sqrt(np.maximum(second - mean**2, 0))
    values = [quantile(cdf, q) / 30 for q in [0.25, 0.5, 0.75, 0.9]]
    values += [mean / 30, sd / 30, *[survival[:, int(t * 4)] for t in [0, 5, 15, 29.75]]]
    names = [
        prefix + n
        for n in ["q25", "q50", "q75", "q90", "mean", "sd", "positive", "above5", "above15", "at30"]
    ]
    return np.column_stack(values), names


def fan_distribution(train, raw, gear, cutoff, cooling, heating):
    bg, smoothed = background_cdf(train, raw, gear, cutoff)
    cold = scaled_cdf(cooling, gear["cool_ratio"])
    hot = scaled_cdf(heating, gear["heat_ratio"])
    first, fn = distribution_features(bg * cold * hot, "fan_distribution_")
    second, sn = distribution_features(bg, "background_distribution_")
    contrast, cn = distribution_features(
        negative_dependence_cdf(bg, cold, hot), "fan_negative_dependence_"
    )
    bgs, bn = distribution_features(smoothed, "background_smoothed_")
    fans, pn = distribution_features(smoothed * cold * hot, "fan_smoothed_background_")
    values = np.column_stack(
        [
            first,
            second,
            median_link(cooling) / 30,
            median_link(heating) / 30,
            contrast - first,
            bgs - second,
            fans - first,
        ]
    )
    names = fn + sn + ["cool_cdf_median", "heat_cdf_median"] + [n + "_delta" for n in cn + bn + pn]
    return values, names
