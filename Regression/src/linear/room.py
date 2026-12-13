import numpy as np
import pandas as pd

from .design import features, households
from .regimes import room_prediction
from .solver import fit_huber, repeat_target


def _add_temperature_history(f, base, dates, cool, heat, gh, gc):
    series = pd.Series(base, index=dates).asfreq("30min").ffill().bfill()
    f["base_temperature"] = (base - 70) / 10
    f["setpoint_width"] = (cool - heat) / 10
    for span in [4, 12, 48]:
        past = series.ewm(span=span, adjust=False).mean().loc[dates].to_numpy()
        future = series.iloc[::-1].ewm(span=span, adjust=False).mean().iloc[::-1].loc[dates].to_numpy()
        for label, value in [("past", past), ("future", future)]:
            f[f"base_{label}_{span}"] = (value - base) / 5
            for mode, gate in [("heat", gh), ("cool", gc), ("off", 1 - gh - gc)]:
                f[f"base_{label}_{span}_{mode}"] = (value - base) * gate / 5


def calibration_features(x, names, dates, ep, base, signals):
    c = np.clip(ep[:, 1], 0, 60) if signals is None else signals.gate
    h = np.clip(ep[:, 2], 0, 60)
    cool = x[:, names.index("cool")] * 10 + 75 - 0.166664
    heat = x[:, names.index("heat")] * 10 + 65 - 0.666664
    gc = np.clip(c / 5, 0, 1)
    gh = np.clip(h / 5, 0, 1)
    denominator = np.maximum(gc + gh, 1)
    gc /= denominator
    gh /= denominator
    f = {
        "constant": np.ones(len(x)),
        "heat_anchor_error": gh * (heat - base),
        "cool_anchor_error": gc * (cool - base),
        "heat_active": gh,
        "cool_active": gc,
        "off": 1 - gh - gc,
        "heat_runtime": h / 30,
        "cool_runtime": c / 30,
        "off_heat_distance": (1 - gh - gc) * (heat - base) / 10,
        "off_cool_distance": (1 - gh - gc) * (cool - base) / 10,
    }

    if signals is not None:
        for prefix, values, anchor in [("heat", signals.heat, heat), ("cool", signals.cool, cool)]:
            for j, name in enumerate(signals.names):
                f[f"{prefix}_distribution_{name}"] = values[:, j]
                f[f"{prefix}_distribution_{name}_anchor"] = values[:, j] * (anchor - base) / 10
    for prefix, gate in [("heat", gh), ("cool", gc), ("off", 1 - gh - gc)]:
        for feature in ["sin1", "cos1", "sin2", "cos2", "temp_ewm_12", "temp_ewm_48", "humidity"]:
            value = x[:, names.index(feature)]
            f[f"{prefix}_{feature}"] = gate * value
    for feature in ["heat_lag1", "heat_lead1", "cool_lag1", "cool_lead1"]:
        f[feature] = x[:, names.index(feature)]
    for feature in [n for n in names if n.startswith("schedule_")]:
        f[feature] = x[:, names.index(feature)]
    _add_temperature_history(f, base, dates, cool, heat, gh, gc)
    for feature in [
        "temperature",
        "cool_ewm4",
        "heat_ewm4",
        "cool_ewm12",
        "heat_ewm12",
        "cool_since_change",
        "heat_since_change",
        "cool_until_change",
        "heat_until_change",
    ]:
        f[feature] = x[:, names.index(feature)]

    return np.column_stack(list(f.values())), list(f)


def fit_control(train, test, tensor, tensor_names, first, second, signals=None):
    groups = []
    for i, (hh, tr, te) in enumerate(households(train, test)):
        raw = pd.concat([tr, te], ignore_index=True)
        x, names, _ = features(raw, tensor=True, extended=True)
        x = np.ascontiguousarray(x)
        ep = x[:, [names.index(n) for n in tensor_names]] @ tensor[i]
        gain = second.relative
        sx, sn, _ = features(raw, solar_clock=True, extended=gain, moisture=gain, solar_gain=gain)
        sx = np.ascontiguousarray(sx)
        one = room_prediction(sx, sn, first, i, raw.timestamp, ep)
        two = room_prediction(sx if gain else x, sn if gain else names, second, i, raw.timestamp, ep)
        base = (one + two) / 2
        values, labels = calibration_features(
            x, names, raw.timestamp, ep, base, None if signals is None else signals[hh]
        )
        residual = tr.indoor_temperature.to_numpy() - base[: len(tr)]
        groups.append(
            dict(hh=hh, x=values[: len(tr)], y=repeat_target(residual), all_rows=values, base=base)
        )

    prediction = {g["hh"]: g["base"].copy() for g in groups}
    for mode in ["heat_active", "cool_active", "off"]:
        index = labels.index(mode)
        items = [dict(g, sample_weight=g["x"][:, index]) for g in groups]
        coefs = fit_huber(items, 100.0, 0.3, 12)
        for g, b in zip(groups, coefs, strict=True):
            values = g["all_rows"]
            prediction[g["hh"]] += values[:, index] * (values @ b[:, 0])
        print(f"室溫校準 {mode}，{len(labels)} 欄。", flush=True)
    return {h: np.clip(pp, 40, 100) for h, pp in prediction.items()}
