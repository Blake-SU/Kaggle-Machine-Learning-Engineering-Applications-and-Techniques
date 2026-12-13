import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

FILENAME = "lg162_v2_relative_unit_representation_b1099_gt1000000_b1241_after0524.csv"
EXPECTED_SHA256 = "b91cf66cac7f2fab3ce067284057982564d016ca5c7862d60a5a4219091814de"


def rule_masks(test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    steam = (test.building_id == 1099) & (test.meter == 2) & (test.meter_reading > 1_000_000)
    hot_water = (
        (test.building_id == 1241)
        & (test.meter == 3)
        & (test.timestamp >= pd.Timestamp("2016-05-24 04:00:00"))
    )
    return steam.to_numpy(), hot_water.to_numpy()


def apply_rules(predictions, masks):
    result = predictions.copy()
    for building, mask in zip((1099, 1241), masks, strict=True):
        print(f"建築 {building} 命中 {mask.sum():,} 列，新增 {(result[mask] == 0).sum():,} 列。")
        result[mask] = 1
    print(f"異常總數由 {predictions.sum():,} 變為 {result.sum():,}。")
    return result


def write_submission(output_dir: Path, row_id: np.ndarray, predictions: np.ndarray) -> Path:
    output_dir.mkdir(exist_ok=True)
    submission = pd.DataFrame({"row_id": row_id, "anomaly": predictions})
    pending = output_dir / (FILENAME + ".tmp")
    submission.to_csv(pending, index=False, encoding="utf-8", lineterminator="\r\n")
    check = pd.read_csv(pending)
    if (
        check.columns.tolist() != ["row_id", "anomaly"]
        or len(check) != 3_999_646
        or not check.row_id.is_unique
        or not np.array_equal(check.row_id, row_id)
        or not all(pd.api.types.is_integer_dtype(t) for t in check.dtypes)
        or check.isna().any().any()
        or not check.anomaly.isin([0, 1]).all()
        or not np.array_equal(check.anomaly, predictions)
    ):
        raise ValueError("提交檔讀回檢查失敗。")
    with pending.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    print(f"已核對 {len(check):,} 列。SHA-256 = {digest}", flush=True)
    if digest != EXPECTED_SHA256:
        candidate = pending.replace(output_dir / ("unverified_" + FILENAME))
        raise RuntimeError(f"輸出與原始提交檔的雜湊不同，本次結果另存於 {candidate}。")
    return pending.replace(output_dir / FILENAME)
