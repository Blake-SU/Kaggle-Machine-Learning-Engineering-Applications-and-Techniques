import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data import RAW
from ..periodic import SOLAR, solar_memory
from ..thermal import simulate_homes
from .base import standardize


def movement(values, dates):
    values = np.asarray(values, dtype=np.float64)
    dates = pd.DatetimeIndex(dates)
    assert dates.is_unique and dates.is_monotonic_increasing
    assert np.isfinite(values).all() and len(values) == len(dates) > 0
    gaps = np.diff(dates.asi8)
    assert ((gaps > 0) & (gaps % (1800 * 10**9) == 0)).all()
    return np.clip(np.r_[0.0, np.abs(np.diff(values))] / 0.5, 0, 1)


def phase_features(raw, values):
    values = np.asarray(values, dtype=np.float64)
    assert len(raw) == len(values)
    gate = np.full(len(raw), np.nan)
    for _, group in raw.groupby("household_id", observed=True, sort=True):
        ordered = group.sort_values("timestamp")
        gate[ordered.index] = movement(values[ordered.index], ordered.timestamp)
    assert np.isfinite(gate).all()
    phase = np.remainder(values, 1.0)
    x = raw[["household_id", "Schedule"]].copy()
    x["household_id"] = x.household_id.astype("category")
    x["Schedule"] = x.Schedule.astype("category")
    x["room_phase_raw"] = values
    x["room_phase_movement"] = gate.astype(np.float32)
    for k in range(1, 7):
        for name, function in [("sin", np.sin), ("cos", np.cos)]:
            value = function(2 * np.pi * k * phase)
            for degree in range(3):
                x[f"room_phase_{name}{k}_movement{degree}"] = (value * gate**degree).astype(np.float32)
    assert x.shape[1] == 40
    return x


def temporal_median(raw, values):
    assert raw.index.equals(pd.RangeIndex(len(raw)))
    assert raw.id.is_unique and not raw.duplicated(["household_id", "timestamp"]).any()
    values = np.asarray(values, dtype=np.float64)
    assert values.shape == (len(raw),) and np.isfinite(values).all()
    result = np.empty_like(values)
    delta = pd.Timedelta(minutes=30)
    for _, rows in raw.groupby("household_id", sort=False):
        ix = rows.index.to_numpy()
        time = pd.DatetimeIndex(rows.timestamp)
        left = time.get_indexer(time - delta)
        right = time.get_indexer(time + delta)
        li = np.where(left >= 0, left, np.arange(len(ix)))
        r = np.where(right >= 0, right, np.arange(len(ix)))
        result[ix] = np.median(np.column_stack([values[ix[li]], values[ix], values[ix[r]]]), axis=1)
    assert np.isfinite(result).all()
    return result


def room_design(base, train, test):
    daily = base.loc[:, :"Schedule"]
    solar = base.loc[:, "dewpoint":"solar_cos"]
    x = pd.concat([daily, solar, simulate_homes(train, test)], axis=1)
    x["household_id"] = x.household_id.astype("int64")
    if x.shape[1] != 192:
        raise ValueError("室溫特徵欄數不符。")
    return x


def room_point(x, train):
    n = len(train)
    offset = x.thermal_09_room.to_numpy(dtype=np.float64)
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=700,
        num_leaves=63,
        learning_rate=0.1,
        min_child_samples=20,
        n_jobs=6,
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(x.iloc[:n], train.indoor_temperature.to_numpy() - offset[:n])
    return model.predict(x) + offset


def refinement_features(x, train, test, offset, cold, heat):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    phase = phase_features(raw, offset).filter(regex="^room_phase_")
    extra = standardize(solar_memory(raw, x[SOLAR]), len(train))
    joined = pd.concat([x, phase, cold, heat], axis=1)
    numeric = [name for name, dtype in joined.dtypes.items() if pd.api.types.is_numeric_dtype(dtype)]
    observed = joined.iloc[: len(train)][numeric]
    mean = observed.mean()
    std = observed.std().clip(lower=1e-6).fillna(1)
    del observed

    scaled = {}
    for name, values in joined.items():
        if name in mean:
            column = values.to_numpy(dtype=np.float64, copy=True)
            column -= mean[name]
            column /= std[name]
            scaled[name] = column
        else:
            scaled[name] = values
    scaled.update(extra.items())
    return pd.DataFrame(scaled, copy=False)


def refine(x, train, test, offset):
    n = len(train)
    params = dict(
        objective="regression_l1",
        learning_rate=0.1,
        num_leaves=63,
        min_data_in_leaf=20,
        lambda_l2=0.0,
        verbosity=-1,
        feature_pre_filter=False,
        force_col_wise=True,
        num_threads=14,
    )
    residual = train.indoor_temperature.to_numpy() - offset[:n]
    dataset = lgb.Dataset(x.iloc[:n], label=residual, weight=np.ones(n), params=params)
    model = lgb.train(params, dataset, num_boost_round=700)
    pred = model.predict(x.iloc[n:], num_threads=14)
    return temporal_median(test, np.rint((offset[n:] + pred) * 6) / 6)


def predict_room(train, test, base, cold, heat):
    x = room_design(base, train, test)
    point = room_point(x, train)
    print("LightGBM 室溫基準已完成，開始校準。", flush=True)
    x = refinement_features(x, train, test, point, cold, heat)
    return refine(x, train, test, point)
