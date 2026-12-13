import lightgbm as lgb
import numpy as np
import pandas as pd

from ..distribution import assigned_quantiles, decreasing_projection, with_memory
from ..thermal import add_passive
from .base import residual_survival
from .response import response_features

THRESHOLDS = np.array(
    [0, 30, 40, 50, 55, 57, 58, 59, 59.75, 60, 60.25, 61, 62, 63, 65, 70, 80, 90, 119.75], dtype=float
)


LOWER = np.r_[0.0, THRESHOLDS + 0.25]
UPPER = np.r_[THRESHOLDS, 120.0]
CENTER = (LOWER + UPPER) / 2
WIDTH = UPPER - LOWER
STATS = ["mean", "std", "q25", "q50", "q75", "p_on", "p_cap", "p_over5", "p_over15"]


def heating_features(base, train, test, points):
    x = add_passive(base.iloc[:, :-1].copy(deep=False), train, test)
    response = response_features(train, test, points)
    x = pd.concat([x, response], axis=1)
    x["household_order"] = x.household_id.astype("int64")
    return x


def _loss(y, pred):
    error = pred - y
    scale = np.sqrt(1 + (error / 0.1) ** 2)
    inactive = ((y == 0) & (pred < 0)) | ((y == 60) & (pred > 60))
    return np.where(inactive, 0, error / scale), np.maximum(np.where(inactive, 0, 1 / scale**3), 0.01)


def heating_point(x, train):
    n = len(train)
    numeric = list(x.select_dtypes(include="number").columns)
    mean = x.iloc[:n][numeric].mean()
    std = x.iloc[:n][numeric].std().replace(0, 1).fillna(1)
    scaled = x.copy(deep=False)
    scaled[numeric] = (x[numeric].astype("float64") - mean) / std
    model = lgb.LGBMRegressor(
        objective=_loss,
        n_estimators=700,
        num_leaves=31,
        learning_rate=0.1,
        min_child_samples=100,
        n_jobs=14,
        verbosity=-1,
        linear_tree=True,
        linear_lambda=100.0,
        reg_lambda=100.0,
        force_col_wise=True,
        max_delta_step=5.0,
    )
    model.fit(scaled.iloc[:n], train.heating_energy.to_numpy())
    pred = model.booster_.predict(scaled, num_threads=14)
    return np.clip(pred, 0, 60)


def interpolation(shifted):
    shifted = np.asarray(shifted, dtype=np.float64)
    assert np.isfinite(shifted).all() and np.array_equal(shifted * 4, np.rint(shifted * 4))
    bins = np.rint(shifted * 4).astype(int)
    assert bins.min() >= 0 and bins.max() <= 480
    cdf = np.cumsum(np.bincount(bins, minlength=481))
    grid = np.arange(480) / 4
    right = np.minimum(np.searchsorted(THRESHOLDS, grid, side="left"), len(THRESHOLDS) - 1)
    left = np.maximum(right - 1, 0)
    weight = np.zeros(480, dtype=np.float64)
    for j, value in enumerate(grid):
        a, b = left[j], right[j]
        if THRESHOLDS[b] == value or a == b:
            left[j] = b
            continue
        weight[j] = (value - THRESHOLDS[a]) / (THRESHOLDS[b] - THRESHOLDS[a])
        lo = cdf[int(THRESHOLDS[a] * 4)]
        hi = cdf[int(THRESHOLDS[b] * 4)]
        if hi > lo:
            weight[j] = (cdf[j] - lo) / (hi - lo)
    return left, right, weight


def summarize(probability, offset, shifted, chunk=32768):
    assert probability.shape == (len(offset), len(THRESHOLDS)) and chunk > 0
    offset = np.asarray(offset, dtype=np.float64)
    assert np.isfinite(offset).all() and ((offset >= 0) & (offset <= 60)).all()
    assert np.array_equal(offset * 4, np.rint(offset * 4))
    left, right, weights = interpolation(shifted)
    output = np.zeros((len(offset), len(STATS)), dtype=np.float64)
    for begin in range(0, len(offset), chunk):
        end = min(begin + chunk, len(offset))
        s = decreasing_projection(probability[begin:end])
        rows = np.arange(len(s))
        translation = 240 - np.rint(offset[begin:end] * 4).astype(int)
        mean = np.zeros(len(s))
        second = np.zeros(len(s))
        quantiles = np.zeros((len(s), 3))
        for j in range(240):
            where = j + translation
            a = s[rows, left[where]]
            b = s[rows, right[where]]
            p = a + weights[where] * (b - a)
            value = j / 4
            mean += 0.25 * p
            second += 0.25 * (2 * value + 0.25) * p
            quantiles += 0.25 * (p[:, None] > np.array([0.75, 0.5, 0.25]))
            if j in [0, 239, 20, 60]:
                column = {0: 5, 239: 6, 20: 7, 60: 8}[j]
                output[begin:end, column] = p
        output[begin:end, 0] = mean
        output[begin:end, 1] = np.sqrt(np.maximum(second - mean**2, 0))
        output[begin:end, 2:5] = quantiles
    assert np.isfinite(output).all()
    return pd.DataFrame(output, columns=STATS, dtype=np.float32)


def test_queries(probability):
    assert np.asarray(probability).ndim == 2 and probability.shape[1] == len(THRESHOLDS)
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


def train_queries(shifted, ids):
    shifted = np.asarray(shifted, dtype=float)
    assert len(shifted) == len(ids) and np.isfinite(shifted).all()
    assert ((shifted >= 0) & (shifted <= 120)).all() and np.array_equal(
        shifted * 4, np.rint(shifted * 4)
    )
    bins = np.searchsorted(THRESHOLDS, shifted, side="left").astype(np.int16)
    count = np.rint(WIDTH[bins] * 4).astype(np.int64)
    index = np.floor(assigned_quantiles(ids) * np.maximum(count, 1)).astype(np.int64)
    threshold = LOWER[bins] + index / 4
    assert ((threshold >= LOWER[bins]) & (threshold <= UPPER[bins])).all()
    assert ((count == 0) | (threshold < UPPER[bins])).all()
    return bins, threshold, (shifted > threshold).astype(float)


def query_frame(x, bins, threshold):
    bins = np.asarray(bins)
    threshold = np.asarray(threshold, dtype=float)
    assert len(x) == len(bins) == len(threshold) and ((bins >= 0) & (bins < len(LOWER))).all()
    assert (
        np.isfinite(threshold).all() and ((threshold >= LOWER[bins]) & (threshold <= UPPER[bins])).all()
    )
    out = x.copy(deep=False)
    out["conditional_bin"] = pd.Categorical(bins, categories=range(len(LOWER)))
    out["conditional_threshold"] = (threshold - CENTER[bins]) / 120
    out["conditional_center"] = CENTER[bins] / 120
    out["conditional_width"] = WIDTH[bins] / 120
    return out


def invert(bins, q, predict):
    bins = np.asarray(bins)
    q = np.asarray(q, dtype=float)
    assert len(bins) == len(q) and ((bins >= 0) & (bins < len(LOWER))).all()
    assert np.isfinite(q).all() and ((q > 0) & (q <= 1)).all()
    lo = np.rint(LOWER[bins] * 4).astype(np.int64)
    hi = np.rint(UPPER[bins] * 4).astype(np.int64)
    step = 0
    while np.any(lo < hi):
        rows = np.flatnonzero(lo < hi)
        mid = (lo[rows] + hi[rows]) // 2
        threshold = mid / 4
        probability = np.asarray(predict(rows, threshold), dtype=float)
        assert probability.shape == rows.shape and np.isfinite(probability).all()
        survival = np.clip(probability, 0, 1)
        left = survival <= 1 - q[rows]
        hi[rows[left]] = mid[left]
        lo[rows[~left]] = mid[~left] + 1
        step += 1
        assert step <= 8
    return lo / 4


def decode(shifted, bins, offset):
    shifted = np.asarray(shifted, dtype=float)
    offset = np.asarray(offset, dtype=float)
    assert len(shifted) == len(bins) == len(offset) and np.isfinite(offset).all()
    assert ((shifted >= LOWER[bins]) & (shifted <= UPPER[bins])).all()
    assert np.array_equal(shifted * 4, np.rint(shifted * 4))
    assert ((offset >= 0) & (offset <= 60)).all() and np.array_equal(offset * 4, np.rint(offset * 4))
    return np.clip(shifted - 60 + offset, 0, 60)


def conditional_median(x, train, offset, shifted, probability):
    n = len(train)
    ib, threshold, y = train_queries(shifted, train.id.to_numpy())
    bins, q = test_queries(probability[n:])
    design = query_frame(x.iloc[:n], ib, threshold)
    params = dict(
        objective="regression",
        n_estimators=700,
        num_leaves=63,
        min_child_samples=100,
        learning_rate=0.05,
        reg_lambda=10.0,
        max_delta_step=5.0,
        n_jobs=14,
        verbosity=-1,
        force_col_wise=True,
        monotone_constraints=[-int(c == "conditional_threshold") for c in design],
    )
    estimator = lgb.LGBMRegressor(**params)
    estimator.fit(design, y, sample_weight=np.ones(n, dtype=float))
    query = x.iloc[n:]

    def predict(rows, t):
        batch = query_frame(query.iloc[rows], bins[rows], t)
        return estimator.booster_.predict(batch, num_threads=14)

    return decode(invert(bins, q, predict), bins, offset[n:])


def predict_heating(train, test, base, points):
    x = heating_features(base, train, test, points)
    offset = np.rint(heating_point(x, train) * 4) / 4
    x["heating_point_quarter"] = offset
    shifted = train.heating_energy.to_numpy() - offset[: len(train)] + 60
    probability = residual_survival(x, shifted, THRESHOLDS)
    summary = with_memory(summarize(probability, offset, shifted), train, test, "heating_energy")
    pred = conditional_median(x, train, offset, shifted, probability)
    return pred, summary
