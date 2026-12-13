import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .folds import make_folds

INPUT_SHA256 = {
    "training_set.csv": "e4931148cdba8da0c955fb38b05253c35c272f3f346d7cc1d4fd5be5b627d329",
    "test_set.csv": "8a5daeb157e870f566ce369695a79d2cc8bc595958e776a84d54f56c3b04ae43",
    "building_data.csv": "d2f33f71ab09a4ac8ca0cb6e10bf8d9d3be46dae21ea4c223ef7e9e1dfb1ccf2",
    "site_data.csv": "81022191f16dacc21494c15dac7975611cb39922fc7332e419a857cbb00cc125",
    "sample_submission.csv": "68ee4d334bac9f8e508d6013535335a61262be43d4c5ba51ae29299a1ec09706",
}
METER_TYPES = {"building_id": "int16", "meter": "int8", "meter_reading": "float64"}
WEATHER_KEY = ["site_id", "timestamp"]


def _check_time(frame: pd.DataFrame, name: str) -> None:
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="%Y-%m-%d %H:%M:%S")
    time = frame["timestamp"]
    if time.min() != pd.Timestamp("2016-01-01") or time.max() != pd.Timestamp("2016-12-31 23:00"):
        raise ValueError(f"{name} 時間範圍不符。")


def _check_readings(frame: pd.DataFrame, name: str, n_rows: int, n_buildings: int) -> set:
    buildings = set(frame["building_id"].unique())
    if len(frame) != n_rows or len(buildings) != n_buildings:
        raise ValueError(f"{name} 列數或建築數不符。")
    _check_time(frame, name)
    if frame.duplicated(["building_id", "meter", "timestamp"]).any():
        raise ValueError(f"{name} 有重複的建築、電表與時間組合。")
    if frame.isna().any().any() or not np.isfinite(frame["meter_reading"]).all():
        raise ValueError(f"{name} 含缺值或非有限讀數。")
    if not frame["meter"].between(0, 3).all() or frame["meter_reading"].min() < 0:
        raise ValueError(f"{name} 電表類型或讀數超出預期範圍。")
    return buildings


def _check_metadata(buildings: pd.DataFrame, weather: pd.DataFrame) -> None:
    if len(buildings) != 673 or not buildings["building_id"].is_unique:
        raise ValueError("建築表列數不符或 building_id 重複。")
    if len(weather) != 139_773 or weather["site_id"].nunique() != 16:
        raise ValueError("天氣表列數或地點數不符。")
    _check_time(weather, "天氣表")
    if weather.duplicated(WEATHER_KEY).any():
        raise ValueError("天氣表有重複的地點與時間組合。")
    for name, frame, expected in (
        ("建築表", buildings, {"year_built": 407, "floor_count": 579}),
        (
            "天氣表",
            weather,
            {
                "air_temperature": 55,
                "cloud_coverage": 69_173,
                "dew_temperature": 113,
                "precip_depth_1_hr": 50_289,
                "sea_level_pressure": 10_618,
                "wind_direction": 6_268,
                "wind_speed": 304,
            },
        ),
    ):
        missing = frame.isna().sum()
        if missing[missing > 0].to_dict() != expected:
            raise ValueError(f"{name} 的缺值分布不符。")


def load_data(
    data_dir: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    for name, expected in INPUT_SHA256.items():
        with (data_dir / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} 的 SHA-256 不符，請使用原始 CSV。")
    print("五份原始 CSV 的 SHA-256 核對通過。", flush=True)
    train = pd.read_csv(data_dir / "training_set.csv", dtype={**METER_TYPES, "anomaly": "int8"})
    test = pd.read_csv(data_dir / "test_set.csv", dtype={**METER_TYPES, "row_id": "int32"})
    buildings = pd.read_csv(data_dir / "building_data.csv")
    weather = pd.read_csv(data_dir / "site_data.csv")
    train_ids = _check_readings(train, "訓練集", 4_006_232, 339)
    test_ids = _check_readings(test, "測試集", 3_999_646, 334)
    _check_metadata(buildings, weather)
    if train_ids & test_ids or train_ids | test_ids != set(buildings["building_id"]):
        raise ValueError("訓練與測試建築重疊，或建築表與讀數無法對應。")
    if train["anomaly"].value_counts().to_dict() != {0: 3_729_595, 1: 276_637}:
        raise ValueError("訓練標籤分布不符。")

    row_id = test.pop("row_id").to_numpy(np.int32, copy=True)
    sample = pd.read_csv(
        data_dir / "sample_submission.csv", dtype={"row_id": "int32", "anomaly": "int8"}
    )
    if (
        sample.columns.tolist() != ["row_id", "anomaly"]
        or not np.array_equal(row_id, np.arange(len(test), dtype=np.int32))
        or not np.array_equal(sample["row_id"], row_id)
        or not sample["anomaly"].eq(0).all()
    ):
        raise ValueError("測試集 row_id 或提交範例不符。")
    del sample
    folds = make_folds(train, buildings)
    y = train.pop("anomaly").to_numpy(np.int8, copy=True)
    train["is_test"], test["is_test"] = np.int8(0), np.int8(1)
    raw = pd.concat([train, test], ignore_index=True)
    del train, test

    usage = buildings["primary_use"]
    buildings["primary_use"] = pd.Categorical(usage, categories=sorted(usage.unique()))
    raw = raw.merge(buildings, on="building_id", how="left", sort=False)
    weather = weather[WEATHER_KEY + ["air_temperature", "dew_temperature"]]
    raw = raw.merge(weather, on=WEATHER_KEY, how="left", sort=False, indicator=True)
    if len(raw) != len(y) + len(row_id) or raw["site_id"].isna().any():
        raise ValueError("合併後列數異常或建築無法對應。")
    unmatched = raw.pop("_merge").eq("left_only").to_numpy()
    missing_train = int(unmatched[: len(y)].sum())
    missing_test = int(unmatched[len(y) :].sum())
    if (missing_train, missing_test) != (21_915, 20_809):
        raise ValueError("未對應天氣的讀數數量不符。")
    print(
        f"訓練集 {len(y):,} 列、測試集 {len(row_id):,} 列，建築無交集。"
        f"未匹配天氣的比例分別為 {missing_train / len(y):.3%}、{missing_test / len(row_id):.3%}。",
        flush=True,
    )
    return raw, y, folds, row_id
