import numpy as np
import pandas as pd

from ..data import RAW
from ..periodic import SOLAR, solar_memory
from ..thermal import simulate_homes
from .base import COOLING, combine_features, fit, matrices, parameters


def room_design(train, test, base):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    return combine_features(base, simulate_homes(train, test), solar_memory(raw, base[SOLAR]))


def room_point(train, features):
    n = len(train)
    offset = features.thermal_09_room.to_numpy()
    dm, dv = matrices(
        features,
        n,
        label=train.indoor_temperature.to_numpy() - offset[:n],
        weight=np.ones(n, np.float32),
    )
    model = fit(parameters(loss="reg:absoluteerror"), dm, 700)
    return np.r_[model.predict(dm), model.predict(dv)] + offset


def cooling_features(raw, probabilities):
    s = np.minimum.accumulate(np.clip(probabilities, 0, 1), axis=1)
    target = "cooling_energy"
    thresholds = COOLING
    edges = np.r_[thresholds, 60.0]
    widths = np.diff(edges)
    right = np.column_stack([s[:, 1:], np.zeros(len(s), dtype=np.float32)])
    mean = ((s + right) * (0.5 * widths)).sum(axis=1)
    var_proxy = np.maximum(
        ((s + right) * (0.5 * widths) * (edges[1:] + edges[:-1])).sum(axis=1) - mean**2, 0
    )
    names = {}
    prefix = f"owncdf_{target}"
    names[f"{prefix}_mean"] = mean
    names[f"{prefix}_std"] = np.sqrt(var_proxy)
    for threshold in [0, 5, 15]:
        names[f"{prefix}_over{threshold}"] = s[:, np.where(thresholds == threshold)[0][0]]
    extras = pd.DataFrame(names, dtype=np.float32)
    for column in [f"{prefix}_mean", f"{prefix}_over0"]:
        for span in [4, 12, 48]:
            result = np.empty(len(raw), dtype=np.float32)
            for _, rows in raw.groupby("household_id", sort=False):
                rows = rows.sort_values("timestamp")
                series = pd.Series(
                    extras.loc[rows.index, column].to_numpy(), index=pd.DatetimeIndex(rows.timestamp)
                )
                smoothed = (
                    series.asfreq("30min")
                    .ffill()
                    .ewm(span=span, adjust=False)
                    .mean()
                    .reindex(series.index)
                )
                result[rows.index] = smoothed.to_numpy() - series.to_numpy()
            extras[f"{column}_memory{span}"] = result
    return extras


def runtime_features(raw, heating, fan, point):
    columns = {}
    for target, values in [("heating_energy", heating), ("fan_energy", fan)]:
        name = f"chain_{target}"
        columns[name] = values.astype(np.float32)
        for span in [4, 12, 48]:
            result = np.empty(len(raw), np.float32)
            for _, rows in raw.groupby("household_id", sort=False):
                rows = rows.sort_values("timestamp")
                s = pd.Series(values[rows.index], index=pd.DatetimeIndex(rows.timestamp))
                result[rows.index] = (
                    s.asfreq("30min")
                    .ffill()
                    .ewm(span=span, adjust=False)
                    .mean()
                    .reindex(s.index)
                    .to_numpy()
                    - s.to_numpy()
                )
            columns[f"{name}_memory{span}"] = result
    columns["own_point"] = point
    return pd.DataFrame(columns, index=raw.index, copy=False)


def smooth(test, values):
    d = test[["household_id", "timestamp"]].copy()
    d["value"] = np.asarray(values)
    index = pd.MultiIndex.from_frame(d[["household_id", "timestamp"]])
    series = pd.Series(d.value.to_numpy(), index=index)
    assert series.index.is_unique
    neighbors = []
    for minutes in [-30, 0, 30]:
        query = pd.MultiIndex.from_arrays([d.household_id, d.timestamp + pd.Timedelta(minutes=minutes)])
        v = series.reindex(query).to_numpy()
        neighbors.append(np.where(np.isnan(v), d.value.to_numpy(), v))
    return np.median(np.column_stack(neighbors), axis=1)


def predict_room(train, test, features, point, cold_survival, heating, fan):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    x = combine_features(
        features,
        cooling_features(raw, cold_survival),
        runtime_features(raw, heating, fan, point),
    )
    n = len(train)
    dm, dv = matrices(
        x, n, label=train.indoor_temperature.to_numpy() - point[:n], weight=np.ones(n, np.float32)
    )
    params = parameters(loss="reg:absoluteerror", subsample_columns=True)
    params.update(
        booster="dart",
        rate_drop=0.1,
        skip_drop=0.5,
        one_drop=True,
        sample_type="uniform",
        normalize_type="tree",
    )
    model = fit(params, dm, 700)
    values = model.predict(dv) + point[n:]
    return smooth(test, np.rint(values / (1 / 6)) * (1 / 6))
