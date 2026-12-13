import numpy as np
import pandas as pd
import xgboost as xgb

from ..response import design, inverse_runtime
from ..thermal import add_passive
from .base import MATRIX, combine_features, equal_households, fit, matrices, parameters


def thermal_response(train, test, points):
    frame, state = design(train, test, points)
    n = len(train)
    params = dict(
        device="cuda",
        tree_method="hist",
        max_bin=255,
        nthread=14,
        objective="reg:squarederror",
        eta=0.05,
        grow_policy="lossguide",
        max_depth=0,
        max_leaves=31,
        min_child_weight=200,
        monotone_constraints=tuple(
            1 if c == "heating_runtime_mean" else -1 if c == "cooling_runtime_mean" else 0 for c in frame
        ),
    )
    dm = xgb.QuantileDMatrix(
        frame.iloc[:n],
        label=train.indoor_temperature.to_numpy() - state["reference"][:n],
        enable_categorical=True,
        max_bin=255,
        nthread=14,
    )
    model = fit(params, dm, 300)

    response = np.empty((len(frame), 4), np.float64)
    for j, runtime in enumerate([0.0, 15.0, 30.0, 60.0]):
        query = frame.copy()
        query["cooling_runtime_mean"] = state["cooling_mean"].astype(np.float32)
        query["heating_runtime_mean"] = np.float32(runtime)
        dq = xgb.QuantileDMatrix(query, ref=dm, enable_categorical=True, max_bin=255, nthread=14)
        response[:, j] = model.predict(dq)
    columns = {f"thermal_response_delta{int(q)}": response[:, j] for j, q in enumerate([0, 15, 30, 60])}
    columns.update(
        thermal_response_room_demand=inverse_runtime(response, state["desired_room"]),
        thermal_response_setpoint_demand=inverse_runtime(response, state["desired_heat"]),
        thermal_response_span=response[:, -1] - response[:, 0],
        thermal_response_negative=(np.diff(response, axis=1) < -1e-6).any(axis=1).astype(float),
        thermal_response_room_goal=state["desired_room"],
        thermal_response_heat_goal=state["desired_heat"],
        thermal_response_cooling_mean=state["cooling_mean"],
    )
    saved = pd.DataFrame(columns, dtype=np.float32)
    return saved


def censored_objective(lower, upper, delta):
    def objective(pred, dm):
        y = dm.get_label()
        lo, hi = np.asarray(lower, dtype=y.dtype), np.asarray(upper, dtype=y.dtype)
        residual = pred - y
        scale = np.sqrt(1 + (residual / delta) ** 2)
        inactive = ((y == lo) & (pred < lo)) | ((y == hi) & (pred > hi))
        grad = np.where(inactive, 0, residual / scale)
        hess = np.maximum(np.where(inactive, 0, 1 / scale**3), 0.01)
        weights = dm.get_weight()
        if len(weights):
            grad *= weights
            hess *= weights
        return grad, hess

    return objective


def bounds(y, mu, cap=60.0):
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    lower = np.where(y == 0, -np.inf, y - 0.125)
    upper = np.where(y == cap, np.inf, y + 0.125)
    return (lower - mu) / 0.25, (upper - mu) / 0.25


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def derivatives(y, mu, cap=60.0):
    lower, upper = bounds(y, mu, cap)
    fl, fu = sigmoid(lower), sigmoid(upper)
    return 0.1 * (1 - fl - fu), (0.1 / 0.25) * (fl * (1 - fl) + fu * (1 - fu))


def objective(cap=60.0):
    checked = False

    def calculate(pred, dm):
        nonlocal checked
        y = dm.get_label()
        if not checked:
            assert np.isfinite(y).all() and ((y >= 0) & (y <= cap)).all()
            assert np.array_equal(y * 4, np.rint(y * 4))
            checked = True
        grad, hess = derivatives(y, pred, cap)
        hess = np.maximum(hess, 0.01)
        weights = dm.get_weight()
        if len(weights):
            grad, hess = grad * weights, hess * weights
        return grad.astype(np.float32), hess.astype(np.float32)

    return calculate


def decode(mu, cap=60.0):
    values = np.asarray(mu, dtype=np.float64)
    assert np.isfinite(values).all()
    return np.clip(np.ceil(values * 4 - 0.5) / 4, 0, cap)


def heating_features(train, test, base, points):
    x = add_passive(base.copy(deep=False), train, test)
    return combine_features(x, thermal_response(train, test, points))


def heating_point(train, x):
    n = len(train)
    label = train.heating_energy.to_numpy()
    dm, dv = matrices(x, n, label=label, weight=np.ones(n, dtype=np.float32))
    params = parameters()
    params.update(base_score=float(np.median(label)), max_delta_step=5)
    model = fit(params, dm, 700, censored_objective(0, 60, 0.5))
    return np.clip(np.r_[model.predict(dm), model.predict(dv)], 0, 60)


def heating_parameters():
    params = parameters(subsample_columns=True)
    params.update(
        base_score=0.0,
        max_delta_step=5,
        monotone_constraints={
            "Indoor_HeatSetpoint": 1,
            "Outdoor_Temperature": -1,
            "heat_gap": 1,
            "passive_heatload12": 1,
            "passive_heatload48": 1,
            "passive_heatload144": 1,
        },
    )
    return params


def global_margin(train, x, weights):
    n = len(train)
    dm, dv = matrices(x, n, label=train.heating_energy.to_numpy(), weight=weights)
    model = fit(heating_parameters(), dm, 700, objective())
    return np.r_[model.predict(dm), model.predict(dv)]


def household_heating(train, test, x, weights, global_pred):
    n = len(train)
    y = train.heating_energy.to_numpy()
    reference = xgb.QuantileDMatrix(x.iloc[:n], label=y, weight=weights, **MATRIX)
    params = dict(heating_parameters(), max_leaves=8, eta=0.03)
    ids_tr, ids_te = train.household_id.to_numpy(), test.household_id.to_numpy()
    prediction = np.full(len(test), np.nan, np.float32)
    for count, house in enumerate(np.unique(ids_tr), 1):
        ii = np.flatnonzero(ids_tr == house)
        jj = np.flatnonzero(ids_te == house)
        dm = xgb.QuantileDMatrix(
            x.iloc[ii],
            label=y[ii],
            weight=weights[ii],
            base_margin=global_pred[ii],
            ref=reference,
            **MATRIX,
        )
        dv = xgb.QuantileDMatrix(x.iloc[n + jj], base_margin=global_pred[n + jj], ref=dm, **MATRIX)
        model = fit(params, dm, 50, objective())
        prediction[jj] = model.predict(dv)
        if count % 25 == 0:
            print(f"XGBoost 暖氣修正 {count}/200 戶。", flush=True)
    return decode(prediction)


def predict_heating(train, test, x):
    weights = equal_households(train, test)
    margin = global_margin(train, x, weights)
    return household_heating(train, test, x, weights, margin)
