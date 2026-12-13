import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit

from ..distribution import assigned_quantiles
from .base import MATRIX, combine_features, fit, parameters


def objective(quantile, epsilon=0.125):
    def gradient(pred, matrix):
        probability = expit((pred - matrix.get_label()) / epsilon)
        grad = probability - quantile
        hess = np.maximum(probability * (1 - probability) / epsilon, 0.01)
        weights = matrix.get_weight()
        if len(weights):
            grad *= weights
            hess *= weights
        return grad, hess

    return gradient


def paired(ii, q, label, weights):
    original = np.asarray(q[ii], np.float64)
    assert ((original > 0) & (original < 1)).all()
    mirror = np.clip(1 - original, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    expanded = np.tile(ii, 2)
    queries = np.r_[original, mirror]
    labels = np.tile(np.asarray(label[ii], np.float32), 2)
    original_weight = np.asarray(weights[ii], np.float32)
    half = original_weight / np.float32(2)
    assert (half > 0).all() and np.array_equal(half + half, original_weight)
    return expanded, queries, labels, np.tile(half, 2)


def query_frame(x, q):
    assert len(x) == len(q) and ((q > 0) & (q <= 1)).all()
    query = pd.DataFrame({"query_quantile": np.asarray(q, np.float64)}, index=x.index, copy=False)
    return combine_features(x, query)


def test_queries(survival, thresholds):
    survival = np.asarray(survival)
    assert survival.ndim == 2 and survival.shape[1] == len(thresholds)
    assert np.isfinite(survival).all()
    s = np.minimum.accumulate(np.clip(survival, 0, 1), axis=1)
    boundary = np.column_stack([np.zeros(len(s)), 1 - s.astype(np.float64), np.ones(len(s))])
    bins = np.argmax(boundary >= 0.5, axis=1) - 1
    rows = np.arange(len(bins))
    left, right = boundary[rows, bins], boundary[rows, bins + 1]
    assert ((bins >= 0) & (bins < len(thresholds) + 1)).all() and (right > left).all()
    q = (0.5 - left) / (right - left)
    assert ((q > 0) & (q <= 1)).all()
    return bins.astype(np.int16), q


def paired_quantiles(frame, y, ids, weights, thresholds, cap, test_survival):
    lower = np.r_[0.0, thresholds + 0.25]
    upper = np.r_[thresholds, cap]
    center = (lower + upper) / 2
    bins = np.searchsorted(thresholds, y, side="left").astype(np.int16)
    q = assigned_quantiles(ids)
    label = y - center[bins]
    test_bins, test_q = test_queries(test_survival, thresholds)
    raw = np.full(len(test_bins), np.nan, dtype=np.float32)
    params = parameters(31, 0.07, subsample_columns=cap == 60)
    params.update(max_delta_step=5, base_score=0.0, monotone_constraints={"query_quantile": 1})
    for i in range(len(lower)):
        indices = np.flatnonzero(bins == i)
        expanded, queries, labels, half_weights = paired(indices, q, label, weights)
        inputs = query_frame(frame.iloc[expanded], queries)
        dm = xgb.QuantileDMatrix(inputs, label=labels, weight=half_weights, **MATRIX)
        model = fit(params, dm, 300, objective(queries))
        positions = np.flatnonzero(test_bins == i)
        if len(positions):
            subset = query_frame(frame.iloc[len(y) + positions], test_q[positions])
            dv = xgb.QuantileDMatrix(subset, ref=dm, **MATRIX)
            raw[positions] = model.predict(dv)
            del subset, dv
        del inputs, dm, model
        print(f"XGBoost 區間分位數 {i + 1}/{len(lower)}。", flush=True)
    if not np.isfinite(raw).all():
        raise ValueError("區間預測不完整。")
    values = raw.astype(np.float64) + center[test_bins]
    return np.rint(np.clip(values, lower[test_bins], upper[test_bins]) * 4) / 4
