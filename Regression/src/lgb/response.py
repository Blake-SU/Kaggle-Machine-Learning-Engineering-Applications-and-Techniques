import lightgbm as lgb
import numpy as np
import pandas as pd

from ..response import design, inverse_runtime


def query_features(model, frame, state, scaling, threads):
    numeric = list(scaling["mean"])
    mean = pd.Series(scaling["mean"])
    std = pd.Series(scaling["std"])
    response = np.empty((len(frame), 4), dtype=np.float64)
    for j, q in enumerate([0.0, 15.0, 30.0, 60.0]):
        query = frame.copy()
        query["cooling_runtime_mean"] = state["cooling_mean"].astype(np.float32)
        query["heating_runtime_mean"] = np.float32(q)
        query[numeric] = (query[numeric].astype(np.float64) - mean) / std
        response[:, j] = model.predict(query, num_threads=threads)
    assert np.isfinite(response).all()
    result = {f"thermal_forward_delta{int(q)}": response[:, j] for j, q in enumerate([0, 15, 30, 60])}
    result.update(
        thermal_forward_room_demand=inverse_runtime(response, state["desired_room"]),
        thermal_forward_setpoint_demand=inverse_runtime(response, state["desired_heat"]),
        thermal_forward_response_span=response[:, -1] - response[:, 0],
        thermal_forward_negative_response=(np.diff(response, axis=1) < 0).any(axis=1).astype(float),
        thermal_forward_room_goal=state["desired_room"],
        thermal_forward_heat_goal=state["desired_heat"],
        thermal_forward_cooling_mean=state["cooling_mean"],
    )
    return pd.DataFrame(result, dtype=np.float32)


def response_features(train, test, points):
    frame, state = design(train, test, points)
    threads = 14
    n = len(train)
    y = train.indoor_temperature.to_numpy() - state["reference"][:n]
    assert len(y) == 1313264 and np.isfinite(y).all()
    numeric = list(frame.select_dtypes("number").columns)
    mean = frame.iloc[:n][numeric].mean()
    std = frame.iloc[:n][numeric].std().replace(0, 1).fillna(1)
    scaling = dict(mean=mean.to_dict(), std=std.to_dict(), train_rows=n)
    trainx = frame.iloc[:n].copy()
    trainx[numeric] = (trainx[numeric].astype(np.float64) - mean) / std
    params = dict(
        objective="regression",
        monotone_constraints=[
            1 if c == "heating_runtime_mean" else (-1 if c == "cooling_runtime_mean" else 0)
            for c in frame.columns
        ],
        monotone_constraints_method="advanced",
        n_estimators=300,
        num_leaves=31,
        min_child_samples=200,
        learning_rate=0.05,
        n_jobs=threads,
        verbosity=-1,
        force_row_wise=True,
    )
    model = lgb.LGBMRegressor(**params)
    model.fit(trainx, y)

    return query_features(model.booster_, frame, state, scaling, threads)
