import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RAW = [
    "id",
    "timestamp",
    "household_id",
    "Schedule",
    "Indoor_CoolSetpoint",
    "Indoor_HeatSetpoint",
    "Outdoor_Temperature",
    "Outdoor_Humidity",
]
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
INPUT_SHA256 = {
    "train.csv": "ed7dff7706a9702dac4f66efc5caf2a38c45e376022e16d9e22374d085741034",
    "test.csv": "27c0d6b88af42ab8b07f648c0bb8489eea3187073e359a6579348fcbfdf4a766",
    "sample_submission.csv": "dd564e07497de883a31722cc56dfbc9cb891aa699f581b6f8b4cb718239f1286",
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    for name, expected in INPUT_SHA256.items():
        if digest(data_dir / name) != expected:
            raise ValueError(f"{name} 的 SHA-256 不符，請使用原始 CSV。")
    train = pd.read_csv(data_dir / "train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(data_dir / "test.csv", parse_dates=["timestamp"])
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    if (
        train.columns.tolist() != RAW + TARGETS
        or test.columns.tolist() != RAW
        or sample.columns.tolist() != ["id", *TARGETS]
        or not sample[TARGETS].eq(0).all().all()
        or not sample.id.equals(test.id)
    ):
        raise ValueError("欄位、測試 ID 或範例檔不符。")
    keys = ["household_id", "timestamp"]
    for table, expected in ((train, 1_315_200), (test, 883_200)):
        if (
            len(table) != expected
            or table.household_id.nunique() != 200
            or not table.id.is_unique
            or table.duplicated(keys).any()
        ):
            raise ValueError("資料筆數或住戶時間鍵異常。")
    if not test.groupby("household_id").size().eq(4416).all():
        raise ValueError("測試期間的半小時格點不完整。")
    train = train.dropna(subset=TARGETS).sort_values(keys, ignore_index=True)
    test = test.sort_values(keys, ignore_index=True)
    if len(train) != 1_313_264 or train.timestamp.max() >= test.timestamp.min():
        raise ValueError("有效訓練列數或訓練與測試期間不符。")
    print(f"原始檔核對完成。訓練 {len(train):,} 列，測試 {len(test):,} 列。", flush=True)
    return train, test, sample.id.to_numpy(copy=True)
