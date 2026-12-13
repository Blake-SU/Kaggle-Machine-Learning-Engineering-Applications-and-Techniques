import lightgbm as lgb
import numpy as np
import pandas as pd

from ..coupling import compact_frame, cooling_ratio
from ..distribution import assigned_quantiles, decreasing_projection
from ..periodic import calendar_features
from .base import residual_survival, standardize
from .coupling import heating_ratio


def weights_for(train):
    age = (train.timestamp.max() - train.timestamp).dt.total_seconds().to_numpy() / 86400
    weight = pd.Series(2 ** (-age / 30))
    return (weight / weight.groupby(train.household_id.to_numpy()).transform("mean")).to_numpy()


def censored_pseudo_huber(lower, upper, delta=0.5, weights=None, hessian_floor=0.01):
    assert delta > 0 and hessian_floor > 0
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    def objective(y, pred):
        residual = pred - y
        scale = np.sqrt(1 + (residual / delta) ** 2)
        grad = residual / scale
        hess = 1 / scale**3
        lo = lower.astype(y.dtype, copy=False)
        hi = upper.astype(y.dtype, copy=False)
        inactive = ((y == lo) & (pred < lo)) | ((y == hi) & (pred > hi))
        grad = np.where(inactive, 0, grad)
        hess = np.maximum(np.where(inactive, 0, hess), hessian_floor)
        if weights is not None:
            grad = grad * weights
            hess = hess * weights
        return grad, hess

    return objective


def point_features(train, test, base, cold_cdf, heat_cdf):
    cols = ["id", "household_id", "timestamp", "Schedule"]
    raw = pd.concat([train[cols], test[cols]], ignore_index=True)
    n = len(train)
    background = base.recent_background_4_q50.to_numpy(dtype=np.float64)
    ratios = heating_ratio(train, background[:n])
    heat_ratio = raw.household_id.map(ratios).to_numpy(dtype=np.float64)
    cold_ratio = cooling_ratio(train, raw.household_id)
    cold = (
        np.r_[train.cooling_energy.to_numpy(), cold_cdf.cdf_cooling_energy_q50.iloc[n:].to_numpy()]
        * cold_ratio
    )
    heat = (
        np.r_[train.heating_energy.to_numpy(), heat_cdf.cdf_heating_energy_q50.iloc[n:].to_numpy()]
        * heat_ratio
    )
    frame, baseline = compact_frame(raw, base, background, cold, heat)
    frame = standardize(frame, n)
    frame.insert(
        0, "household_id", pd.Categorical(raw.household_id, categories=sorted(raw.household_id.unique()))
    )
    return frame, baseline


def fan_point(frame, train, baseline, weights):
    n = len(train)
    offset = baseline[:n]
    constraints = [[0, i] for i in range(1, len(frame.columns))]
    model = lgb.LGBMRegressor(
        objective=censored_pseudo_huber(-offset, 30 - offset, 0.5, weights),
        n_estimators=1000,
        num_leaves=15,
        max_depth=4,
        min_child_samples=100,
        learning_rate=0.07,
        n_jobs=14,
        verbosity=-1,
        linear_tree=True,
        linear_lambda=10.0,
        reg_lambda=10.0,
        max_delta_step=5.0,
        force_col_wise=True,
        interaction_constraints=constraints,
    )
    model.fit(frame.iloc[:n], train.fan_energy.to_numpy() - offset)
    raw = model.booster_.predict(frame, num_threads=14) + baseline
    return np.rint(np.clip(raw, 0, 30) * 4) / 4


def residual_features(frame, train, test, point, state):
    value = point[: len(train)]
    frame["fan_point_quarter"] = (point - float(value.mean())) / max(float(value.std(ddof=1)), 1e-6)
    calendar = calendar_features(pd.concat([train.timestamp, test.timestamp], ignore_index=True))
    return pd.concat([frame, standardize(calendar, len(train)), state], axis=1)


RESIDUAL_THRESHOLDS = np.array(
    [0, 15, 20, 25, 27, 28, 29, 29.75, 30, 30.25, 31, 32, 33, 35, 40, 45, 59.75], dtype=float
)
LOWER = np.r_[0.0, RESIDUAL_THRESHOLDS + 0.25]
UPPER = np.r_[RESIDUAL_THRESHOLDS, 60.0]
CENTER = (LOWER + UPPER) / 2
WIDTH = UPPER - LOWER
EPSILON = 0.125


def train_queries(shifted, ids):
    shifted = np.asarray(shifted, dtype=float)
    assert np.isfinite(shifted).all() and ((shifted >= 0) & (shifted <= 60)).all()
    assert np.array_equal(shifted * 4, np.rint(shifted * 4)) and len(shifted) == len(ids)
    bins = np.searchsorted(RESIDUAL_THRESHOLDS, shifted, side="left").astype(np.int16)
    assert ((shifted >= LOWER[bins]) & (shifted <= UPPER[bins])).all()
    return bins, assigned_quantiles(ids), shifted - CENTER[bins]


def test_queries(probability):
    survival = decreasing_projection(probability)
    boundary = np.column_stack([np.zeros(len(survival)), 1 - survival, np.ones(len(survival))])
    bins = np.argmax(boundary >= 0.5, axis=1) - 1
    assert ((bins >= 0) & (bins < len(LOWER))).all()
    rows = np.arange(len(bins))
    lo = boundary[rows, bins]
    hi = boundary[rows, bins + 1]
    assert (hi > lo).all()
    q = np.clip((0.5 - lo) / (hi - lo), 0, 1)
    assert (q > 0).all()
    return bins.astype(np.int16), q


def query_frame(x, bins, q):
    assert len(x) == len(bins) == len(q) and ((bins >= 0) & (bins < len(LOWER))).all()
    assert ((q >= 0) & (q <= 1)).all()
    out = x.copy(deep=False)
    out["conditional_bin"] = pd.Categorical(bins, categories=range(len(LOWER)))
    out["conditional_q"] = np.asarray(q, dtype=float)
    out["conditional_center"] = CENTER[bins] / 60
    out["conditional_width"] = WIDTH[bins] / 60
    return out


def gradient_hessian(y, pred, q, weights, lower, upper):
    r = pred - y
    s = np.sqrt(r * r + EPSILON * EPSILON)
    gradient = 0.5 * r / s + 0.5 - q
    curvature = 0.5 * EPSILON * EPSILON / s**3
    lo = lower.astype(y.dtype)
    hi = upper.astype(y.dtype)
    inactive = (lo == hi) | ((y == lo) & (pred < lo)) | ((y == hi) & (pred > hi))
    return np.where(inactive, 0, gradient) * weights, np.maximum(
        np.where(inactive, 0, curvature), 0.01
    ) * weights


def decode(raw, bins, offset):
    raw = np.asarray(raw, dtype=float)
    offset = np.asarray(offset, dtype=float)
    assert len(raw) == len(bins) == len(offset) and np.isfinite(raw).all() and np.isfinite(offset).all()
    assert ((offset >= 0) & (offset <= 30)).all() and np.array_equal(offset * 4, np.rint(offset * 4))
    shifted = np.rint(np.clip(CENTER[bins] + raw, LOWER[bins], UPPER[bins]) * 4) / 4
    return np.clip(shifted - 30 + offset, 0, 30)


def conditional_fan(x, train, offset, shifted, probability, weights):
    bins, q, y = train_queries(shifted, train.id.to_numpy())
    test_bins, test_q = test_queries(probability)
    design = query_frame(x.iloc[: len(train)], bins, q)
    lower = LOWER[bins] - CENTER[bins]
    upper = UPPER[bins] - CENTER[bins]

    def objective(labels, pred):
        return gradient_hessian(labels, pred, q, weights, lower, upper)

    model = lgb.LGBMRegressor(
        objective=objective,
        n_estimators=700,
        num_leaves=63,
        min_child_samples=100,
        learning_rate=0.05,
        reg_lambda=10.0,
        max_delta_step=5.0,
        n_jobs=14,
        verbosity=-1,
        force_col_wise=True,
        monotone_constraints=[int(c == "conditional_q") for c in design],
    )
    model.fit(design, y)
    query = query_frame(x.iloc[len(train) :], test_bins, test_q)
    raw = model.booster_.predict(query, num_threads=14)
    return decode(raw, test_bins, offset[len(train) :])


def predict_fan(train, test, base, cold, heat, state):
    weights = weights_for(train)
    frame, baseline = point_features(train, test, base, cold, heat)
    point = fan_point(frame, train, baseline, weights)
    print("LightGBM 風扇加法模型已完成，開始估計條件分位數。", flush=True)
    x = residual_features(frame, train, test, point, state)
    shifted = train.fan_energy.to_numpy() - point[: len(train)] + 30.0
    probability = residual_survival(x, shifted, RESIDUAL_THRESHOLDS, fan_weights=weights)
    return conditional_fan(x, train, point, shifted, probability, weights)
