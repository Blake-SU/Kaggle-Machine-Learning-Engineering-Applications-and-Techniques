import hashlib

import numpy as np
import pandas as pd

N_FOLDS = 5
FOLD_SEED = 20261018007
FOLD_SHA256 = "aa4443fc3207355272d109624769b5493e1aeff44f4ffe62b5cd692ebb4cb066"


def make_folds(train: pd.DataFrame, buildings: pd.DataFrame) -> np.ndarray:
    stats = (
        train.groupby(["building_id", "meter"])["anomaly"]
        .agg(["sum", "size"])
        .unstack(fill_value=0)
    )
    positive = stats["sum"].to_numpy(float)
    rows = stats["size"].to_numpy(float)
    sites = buildings.set_index("building_id").loc[stats.index, "site_id"]
    limit = (sites.value_counts() + N_FOLDS - 1) // N_FOLDS

    quantities = np.column_stack(
        [positive.sum(1), positive, rows.sum(1), rows, np.ones(len(stats))]
    )
    weights = np.array([3, 1, 1, 1, 1, 1, 0.3, 0.3, 0.3, 0.3, 0.5])
    totals = np.zeros((N_FOLDS, len(weights)))
    counts = {}
    assignment = np.empty(len(stats), dtype=np.int8)

    rng = np.random.default_rng(FOLD_SEED)
    priority = quantities[:, 0] * rng.uniform(0.7, 1.3, len(stats))
    priority += rng.uniform(0, 1, len(stats))
    for i in np.argsort(-priority):
        site = sites.iat[i]
        best_cost = np.inf
        for fold in rng.permutation(N_FOLDS):
            if counts.get((site, fold), 0) >= limit[site]:
                continue
            totals[fold] += quantities[i]
            variation = totals.std(0) / np.maximum(totals.mean(0), 1e-9)
            cost = (weights * variation).sum()
            totals[fold] -= quantities[i]
            if cost < best_cost:
                best_fold, best_cost = fold, cost
        assignment[i] = best_fold
        totals[best_fold] += quantities[i]
        counts[site, best_fold] = counts.get((site, best_fold), 0) + 1

    mapping = pd.Series(assignment, index=stats.index)
    folds = train["building_id"].map(mapping).to_numpy(np.int8)
    if hashlib.sha256(folds.tobytes()).hexdigest() != FOLD_SHA256:
        raise ValueError("訓練資料的五折分組不符，請檢查資料版本和套件環境。")
    print(f"五折分組核對通過，各折列數為 {np.bincount(folds).tolist()}。", flush=True)
    return folds
