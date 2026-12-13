import numpy as np
import pandas as pd

from .design import design_groups, households
from .physics import passive_design, runtime_features
from .solver import fit_huber, repeat_target, test_values


def degree_design(x, names):
    t = x[:, names.index("temperature")] * 30 + 60
    h = x[:, names.index("heat")] * 10 + 65
    f = {}
    for span in [0, 4, 12, 48, 144]:
        tt = t if span == 0 else t + x[:, names.index(f"temp_ewm_{span}")] * 10
        gap = h - tt
        f[f"gap_{span}"] = gap / 30
        for knot in [0, 10, 20, 30, 40, 50, 60]:
            f[f"gap_{span}_ramp{knot}"] = np.clip((gap - knot) / 10, 0, 1)
        load = np.maximum((gap - 15) / 30, 0)
        for feature in [
            "sin1",
            "cos1",
            "sin2",
            "cos2",
            "heat_lag1",
            "heat_lead1",
            "heat_lag6",
            "heat_ewm12",
        ]:
            f[f"load_{span}_{feature}"] = load * x[:, names.index(feature)]
    for hspan in [4, 12, 48]:
        hh = h + x[:, names.index(f"heat_ewm{hspan}")] * 10
        tt = t + x[:, names.index("temp_ewm_48")] * 10
        for knot in [0, 10, 20, 30, 40, 50]:
            f[f"heatmean_{hspan}_gap{knot}"] = np.clip((hh - tt - knot) / 10, 0, 1)
    return np.column_stack([x, *f.values()]), names + list(f)


def conditioned_design(g, names, raw, pp):
    x = np.vstack([g["x"], g["z"]])
    dates = raw.timestamp
    ser = pd.Series(pp, index=dates).asfreq("30min").ffill().bfill()
    heat = x[:, names.index("heat")] * 10 + 65
    cool = x[:, names.index("cool")] * 10 + 75
    t = x[:, names.index("temperature")] * 30 + 60
    f = {
        "indoor_pred": (pp - 70) / 10,
        "heat_deficit": (heat - pp) / 5,
        "cool_excess": (pp - cool) / 5,
        "room_outdoor_difference": (pp - t) / 30,
    }
    for kind, gap in [("heat", heat - pp), ("cool", pp - cool)]:
        for knot in [-5, -2, -1, 0, 1, 2, 5]:
            f[f"{kind}_roomgap{knot}"] = np.clip((gap - knot) / 2, 0, 1)
    for step in [1, 2, 6, 12]:
        for kind, offset in [("lag", step), ("lead", -step)]:
            f[f"indoor_{kind}{step}"] = (
                ser.shift(offset).ffill().bfill().loc[dates].to_numpy() - pp
            ) / 5
    for span in [4, 12, 48]:
        f[f"indoor_ewm{span}"] = (ser.ewm(span=span, adjust=False).mean().loc[dates].to_numpy() - pp) / 5
    gate = np.clip((heat - pp + 2) / 4, 0, 1)
    for span in [0, 12, 48, 144]:
        tt = t if span == 0 else t + x[:, names.index(f"temp_ewm_{span}")] * 10
        load = heat - tt
        for knot in [0, 10, 20, 30]:
            f[f"room_gate_load_{span}_{knot}"] = gate * np.maximum((load - knot) / 30, 0)
    xx = np.column_stack([x, *f.values()])
    n = len(g["x"])

    return xx[:n], xx[n:]


def predict_heat(train, test, *, gains=None, thermal=None, room=None):
    groups = []
    designs = design_groups(train, test, solar_clock=True)
    for (g, names), (hh, tr, te) in zip(designs, households(train, test), strict=True):
        if room is not None:
            raw = pd.concat([tr, te], ignore_index=True)
            x, z = conditioned_design(g, names, raw, room[hh])
        elif gains is None:
            x, _ = degree_design(g["x"], names)
            z, _ = degree_design(g["z"], names)
        else:
            x, _ = passive_design(g["x"], names, gains[hh])
            z, _ = passive_design(g["z"], names, gains[hh])
            if thermal is not None:
                raw = pd.concat([tr, te], ignore_index=True)
                joined = np.vstack([g["x"], g["z"]])
                heat = joined[:, names.index("heat")] * 10 + 65
                extra, _ = runtime_features(raw, thermal["houses"][hh], heat)
                x = np.column_stack([x, extra[: len(tr)]])
                z = np.column_stack([z, extra[len(tr) :]])
        groups.append(dict(g, x=x, z=z, y=repeat_target(g["y"][:, 2])))
    delta, iterations = (0.3, 30) if thermal is not None else (1.0, 12)
    coefs = fit_huber(groups, 30.0, delta, iterations, cap=60)
    return test_values(groups, coefs, len(test))


def log_heat(equipment, square_root, degree, passive, conditioned, logistic):
    average = (1 / 3) * equipment + (1 / 3) * square_root + (1 / 3) * degree
    return np.expm1(
        0.25 * np.log1p(passive)
        + 0.25 * np.log1p(conditioned)
        + 0.25 * np.log1p(logistic)
        + 0.25 * np.log1p(average)
    )


def heating_outputs(basic, schedule, weather, thermal_median, weather_median, log_prediction):
    fan = 0.25 * basic + 0.25 * schedule + 0.25 * thermal_median + 0.25 * log_prediction
    final = (
        (1 / 6) * basic
        + (1 / 6) * schedule
        + (1 / 6) * weather
        + 0.25 * weather_median
        + 0.25 * log_prediction
    )
    return np.rint(fan * 4) / 4, np.rint(final * 4) / 4
