from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit
from scipy.signal import lfilter

from .design import build, design_groups, features, households
from .solver import fit_huber, repeat_target


@dataclass
class RegimeModel:
    names: list[str]
    coefs: list
    relative: bool = False
    poles: np.ndarray | None = None
    raw_names: list[str] | None = None


def assign_regimes(x, names, relative=False):
    t = x[:, names.index("temperature")] * 30 + 60 + x[:, names.index("temp_ewm_48")] * 10
    if relative:
        h = x[:, names.index("heat")] * 10 + 65
        c = x[:, names.index("cool")] * 10 + 75
        return np.where(t < h - 20, 0, np.where(t > c - 10, 2, 1))
    return np.searchsorted([45.0, 65.0], t)


def raw_base(x, names):
    weather = x[:, names.index("temperature")] * 30 + 60 + x[:, names.index("temp_ewm_48")] * 10
    h = x[:, names.index("heat")] * 10 + 65 - 0.666664
    c = x[:, names.index("cool")] * 10 + 75 - 0.166664
    return np.minimum(c, np.maximum(h, weather + 20))


@njit(cache=False)
def varying_filter(values, poles):
    result = np.empty_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        for j in range(values.shape[1]):
            result[i, j] = poles[i] * result[i - 1, j] + (1 - poles[i]) * values[i, j]
    return result


def runtime_gates(energy):
    cool = np.clip(energy[:, 1] / 5, 0, 1)
    heat = np.clip(energy[:, 2] / 5, 0, 1)
    scale = np.maximum(cool + heat, 1)
    cool /= scale
    heat /= scale
    return np.column_stack([1 - cool - heat, cool, heat])


def ar_observations(td, lag):
    assert lag >= 1
    grid = td.set_index("timestamp")[["indoor_temperature", "cooling_energy", "heating_energy"]].asfreq(
        "30min"
    )
    previous = grid.indoor_temperature.shift(lag).loc[td.timestamp].to_numpy()
    valid = (
        (grid.indoor_temperature.rolling(lag + 1, min_periods=lag + 1).count() == lag + 1)
        .loc[td.timestamp]
        .to_numpy()
    )
    off = ((grid.cooling_energy == 0) & (grid.heating_energy == 0)).astype(float)
    off = (off.rolling(lag + 1, min_periods=lag + 1).sum() == lag + 1).loc[td.timestamp].to_numpy()
    c = (
        (grid.cooling_energy > 0)
        .astype(float)
        .rolling(lag + 1, min_periods=1)
        .max()
        .loc[td.timestamp]
        .to_numpy()
    )
    h = (
        (grid.heating_energy > 0)
        .astype(float)
        .rolling(lag + 1, min_periods=1)
        .max()
        .loc[td.timestamp]
        .to_numpy()
    )
    scale = np.maximum(c + h, 1)
    weights = np.column_stack([off, c / scale, h / scale]) * valid[:, None]
    return np.where(valid, previous - 70, 0), valid, weights


def smooth(values, pole):
    values = np.asarray(values, dtype=float)
    one = values.ndim == 1
    if one:
        values = values[:, None]
    if np.ndim(pole):
        result = varying_filter(values, np.asarray(pole, dtype=float))
    else:
        result, _ = lfilter([1 - pole], [1, -pole], values, axis=0, zi=(pole * values[0])[None, :])
    return result[:, 0] if one else result


def solar_geometry_features(values, names, dates, pole):
    assert dates is not None and len(dates) == len(values)
    day = pd.DatetimeIndex(dates).dayofyear.to_numpy()
    declination = np.deg2rad(23.44) * np.sin(2 * np.pi * (day - 80) / 365.25)
    hour_cosine = -values[:, names.index("cos1")]
    dry = 1 - np.clip(values[:, names.index("humidity")] * 30 + 65, 0, 100) / 100
    temperature = pd.Series(values[:, names.index("temperature")] * 30 + 60)
    amplitude = (
        temperature.rolling(48, center=True, min_periods=1).max()
        - temperature.rolling(48, center=True, min_periods=1).min()
    ).to_numpy() / 20
    solar = []
    solar_names = []
    for latitude in [25, 35, 45, 55]:
        phi = np.deg2rad(latitude)
        elevation = np.maximum(
            np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * hour_cosine, 0
        )
        for label, scale in [("clock", 1.0), ("dry", dry), ("range", amplitude)]:
            solar.append(elevation * scale)
            solar_names.append(f"solar_geometry_{latitude}_{label}")
    solar = np.column_stack(solar)
    return np.column_stack([solar, smooth(solar, pole)]), solar_names + [
        "inertia_" + n for n in solar_names
    ]


def dynamic_design(values, names, pole, dates, passive_pole):
    filtered = smooth(values, pole)
    solar, solar_names = solar_geometry_features(values, names, dates, pole)
    half = solar.shape[1] // 2
    design = np.column_stack(
        [values, (filtered - values)[:, 1:], solar, smooth(solar[:, :half], passive_pole)]
    )
    output_names = (
        names
        + ["inertia_" + name for name in names[1:]]
        + solar_names
        + ["passive_inertia_" + n for n in solar_names[:half]]
    )
    return design, smooth(raw_base(values, names), pole), output_names


def fit_regimes(groups, names, alpha, delta, iterations, relative):
    coefs = []
    for regime in range(3):
        items = []
        for g in groups:
            keep = assign_regimes(g["x"], names, relative) == regime
            items.append(dict(x=g["x"][keep], y=g["y"][keep]))
        coefs.append(fit_huber(items, alpha, delta, iterations))
        print(f"室溫分區 {regime + 1}/3 擬合完成。", flush=True)
    return coefs


def static_model(train, test, *, solar=False, extended=False, gain=False):
    groups = []
    for g, names in design_groups(
        train, test, solar_clock=solar, extended=extended, moisture=gain, solar_gain=gain
    ):
        residual = g["y"][:, 0] - raw_base(g["x"], names)
        groups.append(dict(x=g["x"], y=repeat_target(residual)))
    params = (30.0, 0.5, 8) if not extended else (10.0, 0.3, 12)
    return RegimeModel(names, fit_regimes(groups, names, *params, relative=gain), relative=gain)


def fit_poles(train, groups):
    ar_groups = []
    for (_, td), g in zip(train.groupby("household_id"), groups, strict=True):
        previous, valid, weights = ar_observations(td, 4)
        x = np.column_stack([g["x"], previous, valid.astype(float)])
        ar_groups.append(dict(x=x, y=repeat_target(g["y"][:, 0] - 70), weights=weights))
    modes = []
    for mode in range(3):
        items = [dict(g, sample_weight=g["weights"][:, mode]) for g in ar_groups]
        coefs = fit_huber(items, 30.0, 0.3, 6)
        modes.append([float(np.clip(b[-2, 0], 0, 0.995**4) ** 0.25) for b in coefs])
    return np.array(modes).T


def smoothed_design(raw, names, dates, poles, energy):
    def on_grid(values):
        return pd.DataFrame(values, index=dates).asfreq("30min").ffill().bfill()

    frame = on_grid(raw)
    gates = on_grid(runtime_gates(energy)).to_numpy()
    pole = gates @ np.asarray(poles)
    positions = frame.index.get_indexer(dates)
    x, base, labels = dynamic_design(frame.to_numpy(), names, pole, frame.index, float(poles[0]))
    return x[positions], base[positions], labels


def dynamic_model(train, test, tensor):
    groups, names = build(train, test, solar_clock=True)
    poles = fit_poles(train, groups)
    print("每戶三種熱慣性係數擬合完成。", flush=True)
    for i, (_, tr, te) in enumerate(households(train, test)):
        g = groups[i]
        raw = pd.concat([tr, te], ignore_index=True)
        ex, _, _ = features(raw, tensor=True)
        x, base, labels = smoothed_design(
            np.vstack([g["x"], g["z"]]), names, raw.timestamp, poles[i], ex @ tensor[i]
        )
        groups[i] = dict(x=x[: len(tr)].copy(), y=repeat_target(g["y"][:, 0] - base[: len(tr)]))
    coefs = fit_regimes(groups, labels, 30.0, 0.3, 12, relative=True)
    return RegimeModel(labels, coefs, True, poles, names)


def room_prediction(x, names, model, i, dates, energy):
    if model.poles is not None:
        raw = x[:, [names.index(n) for n in model.raw_names]]
        xx, out, labels = smoothed_design(raw, model.raw_names, dates, model.poles[i], energy)
        if model.names != labels:
            raise ValueError("熱慣性模型欄位順序不符。")
    else:
        xx = x[:, [names.index(n) for n in model.names]]
        out = raw_base(xx, model.names)
    regimes = assign_regimes(xx, model.names, model.relative)
    for r in range(3):
        mask = regimes == r
        out[mask] += xx[mask] @ model.coefs[r][i][:, 0]
    return np.clip(out, 40, 100)
