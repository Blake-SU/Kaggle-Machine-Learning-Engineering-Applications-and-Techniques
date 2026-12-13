import json

import numpy as np
import pandas as pd
import xgboost as xgb

COOLING = np.array([0, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 29.75, 40, 50, 59.75])
FAN = COOLING[:13]
MATRIX = dict(enable_categorical=True, max_bin=255, nthread=14)


def combine_features(first, *others):
    columns = {}
    for frame in (first, *others):
        if not frame.index.equals(first.index):
            raise ValueError("XGBoost 特徵的列順序不一致。")
        for name, series in frame.items():
            if name in columns:
                raise ValueError(f"重複的特徵欄位 {name}")
            columns[name] = series
    return pd.DataFrame(columns, index=first.index, copy=False)


def parameters(leaves=63, rate=0.1, loss="reg:squarederror", *, subsample_columns=False):
    params = dict(
        device="cuda",
        tree_method="hist",
        max_bin=255,
        nthread=14,
        grow_policy="lossguide",
        max_depth=0,
        max_leaves=leaves,
        min_child_weight=20,
        eta=rate,
        objective=loss,
    )
    if subsample_columns:
        params.update(colsample_bytree=0.5, seed=0)
    return params


def matrices(frame, n, **options):
    train = xgb.QuantileDMatrix(frame.iloc[:n], **options, **MATRIX)
    test = xgb.QuantileDMatrix(frame.iloc[n:], ref=train, **MATRIX)
    return train, test


def fit(params, train, rounds, objective=None):
    model = xgb.train(params, train, num_boost_round=rounds, obj=objective)
    if not json.loads(model.save_config())["learner"]["generic_param"]["device"].startswith("cuda"):
        raise RuntimeError("XGBoost 未能使用 CUDA。")
    return model


def equal_households(train, test):
    a = train.household_id.value_counts().sort_index()
    b = test.household_id.value_counts().sort_index()
    return (train.household_id.map(b / a).to_numpy() * len(train) / len(test)).astype(np.float32)


def survival_heads(frame, y, thresholds, weights, *, half_columns=False):
    train, test = matrices(frame, len(y), weight=weights)
    params = parameters(31, 0.07, "binary:logistic", subsample_columns=half_columns)
    probabilities = np.empty((len(frame), len(thresholds)), dtype=np.float32)
    for j, threshold in enumerate(thresholds):
        label = (y > threshold).astype(np.float32)
        train.set_label(label)
        current = dict(params)
        if label.min() == label.max():
            current["base_score"] = float(np.clip(label[0], 1e-6, 1 - 1e-6))
        model = fit(current, train, 300)
        probabilities[: len(y), j] = model.predict(train)
        probabilities[len(y) :, j] = model.predict(test)
        print(f"XGBoost 運轉分布 {j + 1}/{len(thresholds)}，門檻 {threshold:g} 分鐘。", flush=True)
    return probabilities


def runtime_points(base, train):
    dm, dv = matrices(base.loc[:, :"Schedule"], len(train))
    data = {}
    for target in ("cooling_energy", "heating_energy"):
        dm.set_label(np.sqrt(train[target].to_numpy()))
        model = fit(parameters(), dm, 700)
        data[target] = np.maximum(np.r_[model.predict(dm), model.predict(dv)], 0) ** 2
        print(f"XGBoost 基礎模型 {target} 完成。", flush=True)
    return pd.DataFrame(data)
