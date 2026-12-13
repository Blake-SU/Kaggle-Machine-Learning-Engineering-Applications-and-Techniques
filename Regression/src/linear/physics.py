import numpy as np
import pandas as pd
import scipy.linalg as la
from numba import njit
from scipy.optimize import lsq_linear

LOW = np.array([0.001, -2.0, -1.0, -1.0, 0.002, 0.002])
HIGH = np.array([0.3, 2.0, 1.0, 1.0, 1.0, 1.0])


def fit_system(a, q, prior, penalty, bounds=None):
    gram = a + np.diag(penalty)
    factor = la.cholesky(gram, lower=False)
    rhs = la.solve_triangular(factor.T, q + penalty * prior, lower=True)
    return lsq_linear(factor, rhs, bounds=(LOW, HIGH) if bounds is None else bounds, tol=1e-10).x


def heating_weather_weight(temperature):
    return np.clip((temperature - 20.0) / 40.0, 0, 1)


def _thermal_observations(train, window, schedule_gains, weather_heating):

    def integral(s):
        return s.rolling(window + 1, min_periods=window + 1).sum() - 0.5 * (s + s.shift(window))

    groups = {}
    for hh, source in train.groupby("household_id", sort=True):
        d = source.sort_values("timestamp").set_index("timestamp").asfreq("30min")
        weather = d.Outdoor_Temperature.ffill().bfill()
        clock = 2 * np.pi * (d.index.hour.to_numpy() + d.index.minute.to_numpy() / 60) / 24
        x = np.column_stack(
            [
                integral(weather - d.indoor_temperature),
                np.full(len(d), window),
                integral(pd.Series(np.sin(clock), index=d.index)),
                integral(pd.Series(np.cos(clock), index=d.index)),
                -integral(d.cooling_energy),
                integral(d.heating_energy),
            ]
        )
        if schedule_gains:
            schedule = d.Schedule.ffill().bfill().fillna("__MISSING__")
            x = np.column_stack(
                [
                    x,
                    integral((schedule == "Sleep").astype(float)),
                    integral((schedule == "Away").astype(float)),
                ]
            )
        if weather_heating:
            x = np.column_stack([x, integral(d.heating_energy * heating_weather_weight(weather))])
        y = (d.indoor_temperature - d.indoor_temperature.shift(window)).to_numpy()
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        groups[int(hh)] = (x[valid], y[valid])
    return groups


def _device_limits(train, params, schedule_gains, weather_heating):
    offsets = {}
    for target, sp in [
        ("cooling_energy", "Indoor_CoolSetpoint"),
        ("heating_energy", "Indoor_HeatSetpoint"),
    ]:
        active = train.loc[train[target] > 1]
        offsets[target] = float((active.indoor_temperature - active[sp]).median())
    houses = {}
    for hh, d in train.groupby("household_id", sort=True):
        row = {
            "coefficients": params[int(hh)],
            "schedule_gains": schedule_gains,
            "weather_heating": weather_heating,
        }
        for tag, target, sp in [
            ("cool", "cooling_energy", "Indoor_CoolSetpoint"),
            ("heat", "heating_energy", "Indoor_HeatSetpoint"),
        ]:
            active = d.loc[d[target] > 1]
            residual = (active.indoor_temperature - active[sp]).dropna()
            weight = len(residual) / (len(residual) + 100)
            row[tag + "_offset"] = (
                float(weight * residual.median() + (1 - weight) * offsets[target])
                if len(residual)
                else offsets[target]
            )
            maximum = float(d[target].max())
            row[tag + "_cap"] = 60.0 if maximum > 30 or (tag == "heat" and maximum == 0) else 30.0
        houses[int(hh)] = row
    return houses, offsets


def identify(train, window=6, iterations=8, schedule_gains=False, weather_heating=False):
    assert not (schedule_gains and weather_heating)

    groups = _thermal_observations(train, window, schedule_gains, weather_heating)
    x = np.vstack([g[0] for g in groups.values()])
    y = np.concatenate([g[1] for g in groups.values()])
    prior = np.array([0.03, 0.5, 0, 0, 0.05, 0.05])
    bounds = None
    if schedule_gains:
        prior = np.r_[prior, 0.0, 0.0]
        bounds = (np.r_[LOW, -1.0, -1.0], np.r_[HIGH, 1.0, 1.0])
    if weather_heating:
        prior = np.r_[prior, 0.0]
        bounds = (np.r_[LOW, 0.0], np.r_[HIGH, 1.0])

    def fit(xx, yy, center, penalty):
        beta = fit_system(xx.T @ xx, xx.T @ yy, center, penalty, bounds=bounds)
        for _ in range(iterations):
            weight = np.minimum(1, 0.5 / np.maximum(np.abs(yy - xx @ beta), 1e-8))
            beta = fit_system(
                xx.T @ (xx * weight[:, None]), xx.T @ (yy * weight), center, penalty, bounds=bounds
            )
        return beta

    glob = fit(x, y, prior, np.ones(len(prior)) * 10)
    penalty = np.array([1000, 100, 100, 100, 1000, 1000])
    if schedule_gains:
        penalty = np.r_[penalty, 100.0, 100.0]
    if weather_heating:
        penalty = np.r_[penalty, 1000.0]
    params = {hh: fit(xx, yy, glob, penalty) for hh, (xx, yy) in groups.items()}
    del x, y
    houses, offsets = _device_limits(train, params, schedule_gains, weather_heating)
    return {
        "houses": houses,
        "global_coefficients": glob,
        "identification_rows": sum(len(g[0]) for g in groups.values()),
        "window": window,
        "iterations": iterations,
        "global_offsets": offsets,
        "schedule_gains": schedule_gains,
        "weather_heating": weather_heating,
    }


@njit(cache=False)
def simulate(
    weather, cooling, heating, gain, coefficients, cool_cap, heat_cap, steps=6, weather_heating=False
):
    n = len(weather)
    result = np.empty((n, 5))
    conductance = coefficients[0]
    decay = np.exp(-conductance / steps)
    flow = (1 - decay) / (conductance / steps)
    qc = coefficients[4] * flow
    qh = coefficients[5] * flow
    state = min(cooling[0], max(heating[0], weather[0] + gain[0] / conductance))
    for i in range(n):
        if weather_heating:
            qh = (
                coefficients[5] + coefficients[6] * min(1.0, max(0.0, (weather[i] - 20.0) / 40.0))
            ) * flow
        room_total = 0.0
        free_total = 0.0
        cool_total = 0.0
        heat_total = 0.0
        lo = min(heating[i], cooling[i])
        hi = cooling[i]
        for _ in range(steps):
            free = decay * state + (1 - decay) * (weather[i] + gain[i] / conductance)
            cool = min(max((free - hi) / qc, 0), cool_cap / steps)
            heat = min(max((lo - free) / qh, 0), heat_cap / steps)
            state = min(120.0, max(20.0, free - qc * cool + qh * heat))
            room_total += state
            free_total += free
            cool_total += cool
            heat_total += heat
        result[i, 0] = room_total / steps
        result[i, 1] = state
        result[i, 2] = cool_total
        result[i, 3] = heat_total
        result[i, 4] = free_total / steps
    return result


def thermal_features(raw, model):
    columns = ["Outdoor_Temperature", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]
    b = model["coefficients"]
    weather_heating = model.get("weather_heating", False)
    if weather_heating:
        assert len(b) == 7 and not model.get("schedule_gains", False)
    if model.get("schedule_gains", False):
        columns += ["Schedule"]
    d = raw.set_index("timestamp")[columns].asfreq("30min").ffill().bfill()
    clock = 2 * np.pi * (d.index.hour.to_numpy() + d.index.minute.to_numpy() / 60) / 24
    gain = b[1] + b[2] * np.sin(clock) + b[3] * np.cos(clock)
    if model.get("schedule_gains", False):
        assert len(b) == 8
        gain = (
            gain + b[6] * (d.Schedule == "Sleep").to_numpy() + b[7] * (d.Schedule == "Away").to_numpy()
        )
    result = simulate(
        d[columns[0]].to_numpy(),
        d[columns[1]].to_numpy() + model["cool_offset"],
        d[columns[2]].to_numpy() + model["heat_offset"],
        gain,
        b,
        model["cool_cap"],
        model["heat_cap"],
        weather_heating=weather_heating,
    )
    position = d.index.get_indexer(raw.timestamp)
    assert np.all(position >= 0) and np.isfinite(result).all()
    return result[position]


def runtime_features(raw, model, heat):
    values = thermal_features(raw, model)
    extra = np.column_stack(
        [
            values[:, 3] / 30,
            values[:, 2] / 30,
            (values[:, 0] - heat) / 10,
            (values[:, 1] - heat) / 10,
            (values[:, 4] - heat) / 10,
        ]
    )
    names = [
        "thermal_balance_heating",
        "thermal_balance_cooling",
        "thermal_balance_roomgap",
        "thermal_balance_endpointgap",
        "thermal_balance_freegap",
    ]
    return extra, names


def estimate_gains(train):
    stats = {}
    for hh, source in train.groupby("household_id"):
        d = source.sort_values("timestamp").set_index("timestamp").asfreq("30min")
        off = ((d.cooling_energy == 0) & (d.heating_energy == 0)).astype(float)
        steady = off.rolling(12, min_periods=12).sum() == 12
        for col in ["Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]:
            steady &= d[col].diff().abs().rolling(12, min_periods=12).max() < 0.1
        weather = d.Outdoor_Temperature.ffill().bfill().ewm(span=96, adjust=False).mean()
        values = (d.indoor_temperature - weather)[steady].dropna()
        stats[int(hh)] = {
            "count": len(values),
            "raw_median": float(values.median()) if len(values) else None,
        }
    prior = float(np.median([s["raw_median"] for s in stats.values() if s["count"] >= 20]))
    for s in stats.values():
        weight = s["count"] / (s["count"] + 100)
        s["gain"] = weight * s["raw_median"] + (1 - weight) * prior if s["count"] else prior
    return {h: values["gain"] for h, values in stats.items()}


def passive_design(x, names, gain):
    t = x[:, names.index("temperature")] * 30 + 60
    heat = x[:, names.index("heat")] * 10 + 65
    cool = x[:, names.index("cool")] * 10 + 75
    f = {"passive_gain": np.full(len(x), gain / 20)}
    for span in [0, 4, 12, 48, 144]:
        tt = t if span == 0 else t + x[:, names.index(f"temp_ewm_{span}")] * 10
        gap = heat - tt - gain
        f[f"passive_gap_{span}"] = gap / 30
        for knot in [-10, 0, 10, 20, 30, 40]:
            f[f"passive_gap_{span}_{knot}"] = np.clip((gap - knot) / 10, 0, 1)
        for shift in [-5, 0, 5]:
            f[f"passive_room_{span}_{shift}"] = (
                np.minimum(cool, np.maximum(heat, tt + gain + shift)) - 70
            ) / 10
        for feature in ["sin1", "cos1", "heat_lag1", "heat_lead1"]:
            f[f"passive_load_{span}_{feature}"] = np.maximum(gap / 30, 0) * x[:, names.index(feature)]
    return np.column_stack([x, *f.values()]), names + list(f)
