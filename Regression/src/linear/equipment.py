import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .design import households


def monthly_shifts(train, test):
    reference = train.loc[train.timestamp >= train.timestamp.max() - pd.Timedelta(days=30)].copy()
    both = pd.concat([train, test], ignore_index=True)
    categories = sorted(both.Schedule.fillna("__MISSING__").unique())

    def profile(frame):
        slot = frame.timestamp.dt.hour * 2 + frame.timestamp.dt.minute // 30
        cat = frame.Schedule.fillna("__MISSING__")
        values = (
            pd.crosstab(slot, cat, normalize="index")
            .reindex(index=range(48), columns=categories, fill_value=0)
            .to_numpy()
        )
        return values - values.mean(axis=0, keepdims=True)

    ref = profile(reference)
    result = {}
    for month, group in both.groupby(both.timestamp.dt.month):
        current = profile(group)
        shifts = np.array([-2, 0, 2])
        losses = np.array([np.mean((current - np.roll(ref, int(s), axis=0)) ** 2) for s in shifts])
        best = int(np.argmin(losses))
        use = int(shifts[best]) if np.mean(ref**2) > 0.002 and losses[best] < 0.8 * losses[1] else 0
        result[int(month)] = use

    return result


def aligned_clock(ts, model):
    shift = (model.get("clock_shifts") or {}).get(ts.month, 0)
    slot = (ts.hour * 2 + ts.minute // 30 - shift) % 48
    return slot // (2 * model["clock_width"]), (slot % 2) * 30


def weighted_median(values, weights):
    idx = np.argsort(values)
    return float(values[idx[np.searchsorted(np.cumsum(weights[idx]), weights.sum() / 2)]])


def ratio(g, target, bg, fallback):
    valid = (g[target] > 1) & (g.fan_energy > bg + 0.25) & (g.fan_energy < 29.75)
    v = g.loc[valid]
    if len(v) < 20:
        return fallback
    x = v[target].to_numpy()
    return np.clip(weighted_median(v.fan_energy.to_numpy() / x, x), 0.1, 3)


def linked_ratio(g, target, bg, fallback):
    other = "heating_energy" if target == "cooling_energy" else "cooling_energy"
    v = g.loc[(g[target] > 0.25) & (g[other] == 0)]
    if len(v) < 20:
        return fallback
    x = v[target].to_numpy()
    y = v.fan_energy.to_numpy()

    def objective(s):
        return np.mean(np.abs(y - np.clip(s * x, bg, 30)))

    grid = np.unique(np.r_[np.arange(0, 1.51, 0.25), 2, 3, fallback])
    losses = np.array([objective(s) for s in grid])
    best = int(losses.argmin())
    lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    fit = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return float(fit.x) if fit.fun < losses[best] else float(grid[best])


def regularized_ratio(g, target, bg, prior, strength):
    other = "heating_energy" if target == "cooling_energy" else "cooling_energy"
    v = g.loc[(g[target] > 0.25) & (g[other] == 0)]
    if len(v) == 0:
        return prior
    x = v[target].to_numpy()
    y = v.fan_energy.to_numpy()

    def objective(s):
        return np.abs(y - np.clip(s * x, bg, 30)).sum() + strength * abs(s - prior)

    grid = np.unique(np.r_[np.arange(0, 1.51, 0.25), 2, 3, prior])
    values = np.array([objective(s) for s in grid])
    best = int(values.argmin())
    lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    result = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return float(result.x) if result.fun < values[best] else float(grid[best])


def lookup_background(schedule, timestamp, model):
    clockbin, phase = aligned_clock(timestamp, model)
    value = (model["schedule"] or {}).get(schedule, model["background"])
    value = (model.get("clock") or {}).get((schedule, clockbin), value)
    value = (model.get("phase") or {}).get((schedule, clockbin, phase), value)
    return value


def fit_equipment(train, test):
    cutoff = train.timestamp.max()

    def background(frame):
        age = (cutoff - frame.timestamp).dt.total_seconds().to_numpy() / 86400
        return weighted_median(frame.fan_energy.to_numpy(), np.exp(-np.log(2) * age / 30.0))

    def grouped_background(frame, keys):
        return {key: background(g) for key, g in frame.groupby(keys) if len(g) >= 20}

    cooling = ratio(train, "cooling_energy", 0, 1)
    heating = ratio(train, "heating_energy", 0, 1)
    profiles = []
    fitted_ratios = []
    heating_counts = []
    models = {}
    for hh, g, data in households(train, test):
        off = g[(g.cooling_energy == 0) & (g.heating_energy == 0)].copy()
        bg = background(off) if len(off) else float(g.fan_energy.min())
        cn = int((g.cooling_energy > 1).sum())
        profiles.append(
            [
                float(cn > 0),
                float((g.fan_energy > 0).any()),
                bg / 30,
                float((g.fan_energy > 0).mean()),
                float((g.cooling_energy > 0).mean()),
                float(g.fan_energy.max() / 30),
            ]
        )
        fitted_ratios.append(linked_ratio(g, "heating_energy", bg, heating))
        heating_counts.append(int((g.heating_energy > 1).sum()))
        initial = ratio(g, "cooling_energy", bg, cooling)
        model = {
            "background": bg,
            "cool_ratio": linked_ratio(g, "cooling_energy", bg, initial),
            "clock_width": 1,
            "clock_shifts": monthly_shifts(g, data),
        }
        off["Schedule"] = off.Schedule.fillna("__MISSING__")
        clock = [aligned_clock(ts, model) for ts in off.timestamp]
        off["clockbin"] = [hour for hour, minute in clock]
        off["phase"] = [minute for hour, minute in clock]
        model["schedule"] = grouped_background(off, "Schedule")
        model["clock"] = grouped_background(off, ["Schedule", "clockbin"])
        model["phase"] = grouped_background(off, ["Schedule", "clockbin", "phase"])
        models[hh] = model
    profiles = np.asarray(profiles)
    fitted_ratios = np.asarray(fitted_ratios)
    counts = np.asarray(heating_counts)
    known = counts >= 20
    scaler = StandardScaler().fit(profiles[known])
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=20261013)
    classifier.fit(
        scaler.transform(profiles[known]),
        (fitted_ratios[known] > 0.1).astype(int),
        sample_weight=np.minimum(5, np.sqrt(counts[known] / 20)),
    )
    probability = classifier.predict_proba(scaler.transform(profiles))[:, 1]
    positive_ratio = float(np.median(fitted_ratios[known & (fitted_ratios > 0.1)]))
    for i, (hh, g) in enumerate(train.groupby("household_id")):
        prior = positive_ratio * float(probability[i] >= 0.5)
        model = models[hh]
        model["heat_ratio"] = regularized_ratio(g, "heating_energy", model["background"], prior, 30)
    return models
