import numpy as np
import pandas as pd
from numba import njit

from .data import RAW, TARGETS

SINGLE = [
    (tau, gain, rate) for tau in [12.0, 48.0, 192.0] for gain in [0.0, 10.0, 20.0] for rate in [0.5, 2.0]
]


DOUBLE = [
    (air, wall, gain, rate)
    for air in [4.0, 12.0]
    for wall in [48.0, 192.0]
    for gain in [0.0, 10.0, 20.0]
    for rate in [0.5, 2.0]
]
INPUTS = ["Outdoor_Temperature", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]
DOUBLE_NAMES = ["air", "wall", "cool_correction", "heat_correction"]


@njit(cache=False)
def _single(weather, cooling, heating, settings):
    output = np.empty((len(weather), len(settings) * 3), dtype=np.float32)
    for j in range(len(settings)):
        tau, gain, rate = settings[j]
        decay = np.exp(-1 / tau)
        state = min(cooling[0], max(heating[0], weather[0] + gain))
        for i in range(len(weather)):
            free = decay * state + (1 - decay) * (weather[i] + gain)
            heat = min(max(heating[i] - free, 0.0), rate)
            cool = min(max(free - cooling[i], 0.0), rate)
            state = free + heat - cool
            output[i, 3 * j] = state
            output[i, 3 * j + 1] = cool
            output[i, 3 * j + 2] = heat
    return output


@njit(cache=False)
def _double(weather, cooling, heating, settings):
    output = np.empty((len(weather), len(settings) * 4), dtype=np.float32)
    for j in range(len(settings)):
        tau_air, tau_wall, gain, rate = settings[j]
        a = np.exp(-1 / tau_air)
        b = np.exp(-1 / tau_wall)
        wall = weather[0] + gain
        air = min(cooling[0], max(heating[0], wall))
        for i in range(len(weather)):
            forcing = weather[i] + gain
            wall = b * wall + (1 - b) * (0.5 * forcing + 0.5 * air)
            free = a * air + (1 - a) * (0.5 * forcing + 0.5 * wall)
            heat = min(max(heating[i] - free, 0.0), rate)
            cool = min(max(free - cooling[i], 0.0), rate)
            air = free + heat - cool
            output[i, 4 * j] = air
            output[i, 4 * j + 1] = wall
            output[i, 4 * j + 2] = cool
            output[i, 4 * j + 3] = heat
    return output


def simulate_homes(train, test, *, two_state=False):
    if two_state:
        settings, stats, prefix, simulate = DOUBLE, DOUBLE_NAMES, "two_state", _double
    else:
        settings, stats, prefix, simulate = (
            SINGLE,
            ["room", "cool_demand", "heat_demand"],
            "thermal",
            _single,
        )
    parameters = np.array(settings, dtype=float)
    names = [f"{prefix}_{j:02d}_{stat}" for j in range(len(settings)) for stat in stats]
    cols = ["household_id", "timestamp", *INPUTS]
    raw = pd.concat([train[cols], test[cols]], ignore_index=True)
    fallback = train[INPUTS].median()
    output = np.empty((len(raw), len(names)), dtype=np.float32)
    for _, rows in raw.groupby("household_id", sort=False):
        rows = rows.sort_values("timestamp")
        grid = rows.set_index("timestamp")[INPUTS].asfreq("30min").ffill().bfill().fillna(fallback)
        indices = grid.index.get_indexer(rows.timestamp)
        if (indices < 0).any():
            raise ValueError("熱模板缺少半小時格點。")
        weather, cool, heat = [grid[c].to_numpy(dtype=float) for c in INPUTS]
        output[rows.index] = simulate(weather, cool, heat, parameters)[indices]
    if not np.isfinite(output).all():
        raise ValueError("熱模板出現非有限值。")
    return pd.DataFrame(output, columns=names)


def observe_gain(labelled, raw, fallback):
    assert labelled.timestamp.is_unique and raw.timestamp.is_unique
    v = raw.sort_values("timestamp").set_index("timestamp")[RAW[4:]].asfreq("30min").ffill().bfill()
    v = v.fillna(fallback)
    y = labelled.set_index("timestamp")[TARGETS].reindex(v.index)
    complete = y.notna().all(axis=1)
    off = complete & (y.cooling_energy == 0) & (y.heating_energy == 0)
    eligible = off.rolling(12, min_periods=12).sum().eq(12)
    for c in ["Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]:
        eligible &= (v[c].rolling(12).max() - v[c].rolling(12).min()) < 0.1
    outdoor = v.Outdoor_Temperature.ewm(span=96, adjust=False).mean()
    gains = (y.indoor_temperature - outdoor).loc[eligible]
    return dict(n=int(len(gains)), raw_gain=float(gains.median()) if len(gains) else None)


def add_passive(x, train, test):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    estimates = {}
    byhouse = {h: g for h, g in train.groupby("household_id", sort=False)}
    fallback = train[RAW[4:]].median()
    for h, d in raw.groupby("household_id", sort=False):
        estimates[str(h)] = observe_gain(byhouse[h], d, fallback)
    pooled = float(np.median([s["raw_gain"] for s in estimates.values() if s["n"] > 0]))
    for s in estimates.values():
        confidence = s["n"] / (s["n"] + 100)
        s["confidence"] = confidence
        s["gain"] = pooled if s["raw_gain"] is None else pooled + confidence * (s["raw_gain"] - pooled)
    house = raw.household_id.astype(str)
    table = estimates
    gain = house.map({h: s["gain"] for h, s in table.items()}).to_numpy(dtype=np.float32)
    x["passive_stable_gain"] = gain
    x["passive_stable_confidence"] = house.map({h: s["confidence"] for h, s in table.items()}).to_numpy(
        dtype=np.float32
    )
    c = x.Indoor_CoolSetpoint.to_numpy()
    h = x.Indoor_HeatSetpoint.to_numpy()
    for span in [12, 48, 144]:
        free = x[f"out_ewm{span}"].to_numpy() + gain
        x[f"passive_free{span}"] = free
        x[f"passive_clamp{span}"] = np.minimum(c, np.maximum(h, free))
        x[f"passive_heatload{span}"] = h - free
        x[f"passive_coolload{span}"] = free - c
    assert np.isfinite(x.filter(regex="^passive_").to_numpy()).all()
    return x
