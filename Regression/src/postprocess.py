import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .data import TARGETS

NAME = "blend_equal_l381_g215_x130"
EXPECTED_SHA256 = "701c49c37a2315381576114c238dea2d35550f256b859251b19353fee09df126"


def blend(linear: pd.DataFrame, lightgbm: pd.DataFrame, xgboost: pd.DataFrame) -> pd.DataFrame:
    ids = linear["id"]
    if len(ids) != 883_200 or not ids.is_unique:
        raise ValueError("預測筆數或 ID 唯一性異常。")
    for frame in (linear, lightgbm, xgboost):
        if frame.columns.tolist() != ["id", *TARGETS] or not frame.id.equals(ids):
            raise ValueError("模型的欄位或 ID 順序不一致。")
        if not np.isfinite(frame[TARGETS].to_numpy()).all():
            raise ValueError("模型輸出出現缺值或無限值。")

    result = linear[["id"]].copy()
    for column in TARGETS:
        result[column] = (
            linear[column].to_numpy() + lightgbm[column].to_numpy() + xgboost[column].to_numpy()
        ) / 3
    return result


def write_outputs(
    output_dir: Path, predictions: pd.DataFrame, sample_ids: np.ndarray
) -> tuple[Path, Path]:
    payload = predictions.to_parquet(index=False, engine="pyarrow", compression="snappy")
    digest = hashlib.sha256(payload).hexdigest()
    output_dir.mkdir(exist_ok=True, parents=True)
    if digest != EXPECTED_SHA256:
        diagnostic = output_dir / f"unverified_{NAME}.parquet"
        diagnostic.write_bytes(payload)
        raise ValueError(
            f"Parquet SHA-256 不符，請確認 Python、套件與硬體環境。\n"
            f"本次雜湊 {digest}\n待檢查檔案 {diagnostic}"
        )

    submission = predictions.set_index("id").loc[sample_ids].reset_index()
    if (
        len(submission) != len(predictions)
        or not submission.id.is_unique
        or not np.array_equal(submission.id.to_numpy(), sample_ids)
    ):
        raise ValueError("提交檔 ID 與範例檔不符。")
    parquet = output_dir / f"{NAME}.parquet"
    csv = output_dir / f"{NAME}.csv"
    with TemporaryDirectory(dir=output_dir) as work:
        source = Path(work)
        (source / parquet.name).write_bytes(payload)
        submission.to_csv(source / csv.name, index=False, lineterminator="\n")
        (source / parquet.name).replace(parquet)
        (source / csv.name).replace(csv)
    print(f"Parquet SHA-256 驗收通過，{digest}。", flush=True)
    return parquet, csv
