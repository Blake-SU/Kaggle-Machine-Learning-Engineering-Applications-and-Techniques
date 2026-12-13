import hashlib
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from .features import FEATURES
from .folds import N_FOLDS
from .gpu import nvidia_target

ROUNDS = 400
BATCH_SIZE = 100_000
MONOTONE = {"run_len", "obs_run_len"}


def parameters() -> dict:
    device = nvidia_target()
    return {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "lambda_l2": 1.0,
        "num_threads": 16,
        "verbose": -1,
        "seed": 20261018,
        "boosting_type": "gbdt",
        "data_sample_strategy": "goss",
        "top_rate": 0.2,
        "other_rate": 0.1,
        "device_type": "gpu",
        "gpu_platform_id": device["platform_id"],
        "gpu_device_id": device["device_id"],
        "gpu_use_dp": True,
        "monotone_constraints": [int(name in MONOTONE) for name in FEATURES],
        "monotone_constraints_method": "basic",
    }


def best_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    last = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = np.cumsum(y[order], dtype=np.int64)[last]
    f1 = 2 * tp / (last + 1 + y.sum(dtype=np.int64))
    best = np.argmax(f1)
    return float(sorted_scores[last[best]]), float(f1[best])


def _training_dataset(matrix, order, included, y):
    destination = np.cumsum(included, dtype=np.int32) - 1
    data = np.empty((int(included.sum()), len(FEATURES)), dtype=np.float64)
    for start in range(0, len(order), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        ids = order[batch]
        keep = included[ids]
        data[destination[ids[keep]]] = matrix[batch][keep]
    return lgb.Dataset(
        data, label=y[included], feature_name=FEATURES, categorical_feature=["primary_use"]
    )


def _predict(model, matrix, order, selected=None):
    scores = np.zeros(len(order), dtype=np.float64)
    for start in range(0, len(order), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        ids, rows = order[batch], matrix[batch]
        if selected is not None:
            keep = selected[ids]
            ids, rows = ids[keep], rows[keep]
        if len(ids):
            scores[ids] = model.predict(rows, num_threads=16)
    if not np.isfinite(scores).all():
        raise ValueError("模型產生非有限分數。")
    return scores


def _progress(env):
    if (env.iteration + 1) % 100 == 0:
        print(f"  訓練第 {env.iteration + 1}/{ROUNDS} 棵樹。", flush=True)


def train_predict(path: Path, order: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    n = len(y)
    train_order, test_order = order[:n], order[n:] - n
    if not (
        np.array_equal(np.sort(train_order), np.arange(n))
        and np.array_equal(np.sort(test_order), np.arange(len(test_order)))
    ):
        raise ValueError("特徵列號未能與原始資料一一對應。")
    matrix = np.memmap(path, mode="r", dtype=np.float64, shape=(len(order), len(FEATURES)))
    oof = np.empty(n, dtype=np.float64)
    test_scores = np.zeros(len(test_order), dtype=np.float64)
    for fold in range(N_FOLDS):
        start = perf_counter()
        valid = folds == fold
        print(f"開始第 {fold + 1}/{N_FOLDS} 折，訓練 {int((~valid).sum()):,} 列。", flush=True)
        dataset = _training_dataset(matrix[:n], train_order, ~valid, y)
        model = lgb.train(parameters(), dataset, num_boost_round=ROUNDS, callbacks=[_progress])
        if model.num_trees() != ROUNDS or model.feature_name() != FEATURES:
            raise RuntimeError("實際訓練的樹數或欄位順序不符。")
        splits = ",".join(map(str, model.feature_importance("split")))
        fingerprint = hashlib.sha256(splits.encode("ascii")).hexdigest()[:16]
        print(f"  分裂次數指紋 {fingerprint}，開始預測。", flush=True)
        del dataset
        oof[valid] = _predict(model, matrix[:n], train_order, valid)[valid]
        test_scores += _predict(model, matrix[n:], test_order) / N_FOLDS
        del model
        print(f"第 {fold + 1} 折完成，耗時 {perf_counter() - start:.1f} 秒。", flush=True)
    del matrix
    threshold, f1 = best_threshold(y, oof)
    print(f"折外 F1 = {f1:.5f}，選定閾值 = {threshold!r}。", flush=True)
    return (test_scores >= threshold).astype(np.int8)
