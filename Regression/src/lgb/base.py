import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data import RAW, TARGETS

THRESHOLDS = np.array([0, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 29.75, 40, 50, 59.75])


def point_predictions(x, train, test):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    offset = np.minimum(
        raw.Indoor_CoolSetpoint.fillna(75),
        np.maximum(raw.Indoor_HeatSetpoint.fillna(65), raw.Outdoor_Temperature.fillna(60) + 20),
    ).to_numpy()
    n = len(train)
    out = {}
    for target in TARGETS[:3]:
        y = train[target].to_numpy().copy()
        room = target == TARGETS[0]
        y = y - offset[:n] if room else np.sqrt(y)
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=700,
            num_leaves=63,
            learning_rate=0.1,
            min_child_samples=20,
            n_jobs=5,
            verbosity=-1,
            force_col_wise=True,
        )
        model.fit(x.iloc[:n], y)
        point = np.r_[model.predict(x.iloc[:n]), model.predict(x.iloc[n:])]
        out[target] = point + offset if room else np.maximum(point, 0) ** 2
        print(f"LightGBM 基礎點模型 {target} 完成。", flush=True)
    return pd.DataFrame(out)


def binary_survival(x, y, threads, *, include_train):
    params = dict(
        objective="binary",
        learning_rate=0.07,
        num_leaves=31,
        min_data_in_leaf=100,
        verbosity=-1,
        num_threads=threads,
        lambda_l2=0,
        feature_pre_filter=False,
        force_col_wise=True,
    )
    dataset = lgb.Dataset(
        x.iloc[: len(y)],
        label=(y > 0).astype(np.float32),
        free_raw_data=False,
        categorical_feature="auto",
        params=params,
    )
    dataset.construct()
    query = x if include_train else x.iloc[len(y) :]
    survival = np.empty((len(query), len(THRESHOLDS)), dtype=np.float64)
    for i, t in enumerate(THRESHOLDS):
        dataset.set_label((y > t).astype(np.float32))
        model = lgb.train(params, dataset, num_boost_round=300)
        survival[:, i] = model.predict(query, num_threads=threads)
        print(f"LightGBM 運轉分布 {i + 1}/{len(THRESHOLDS)}，門檻 {t:g} 分鐘。", flush=True)
    return survival


def residual_survival(x, shifted, thresholds, *, fan_weights=None):
    n = len(shifted)
    fan = fan_weights is not None
    params = dict(
        objective="regression",
        learning_rate=0.07,
        num_leaves=31,
        min_data_in_leaf=100,
        lambda_l2=100.0 if fan else 0.0,
        verbosity=-1,
        feature_pre_filter=False,
        num_threads=14,
    )
    if fan:
        params.update(linear_tree=True, linear_lambda=100.0, force_row_wise=True)
    dataset = lgb.Dataset(
        x.iloc[:n],
        label=(shifted > thresholds[0]).astype(np.float32),
        weight=fan_weights,
        free_raw_data=False,
        params=params,
    )
    dataset.construct()
    query = x.iloc[n:] if fan else x
    probability = np.empty((len(query), len(thresholds)), dtype=np.float64)
    for i, t in enumerate(thresholds):
        dataset.set_label((shifted > t).astype(np.float32))
        if fan:
            options = params
        elif t == 90:
            options = dict(params, force_row_wise=True, deterministic=True)
        else:
            options = dict(params, force_col_wise=True)
        model = lgb.train(options, dataset, num_boost_round=300)
        probability[:, i] = model.predict(query, num_threads=14)
        print(f"LightGBM 殘差分布 {i + 1}/{len(thresholds)}，門檻 {t:g} 分鐘。", flush=True)
    return probability


def standardize(frame, n):
    observed = frame.iloc[:n].astype(np.float64)
    mean = observed.mean()
    std = observed.std().clip(lower=1e-6).fillna(1)
    return (frame.astype(np.float64) - pd.Series(mean.to_dict())) / pd.Series(std.to_dict())
