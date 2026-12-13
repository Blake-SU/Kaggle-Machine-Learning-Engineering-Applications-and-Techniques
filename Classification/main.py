import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import lightgbm
import numpy as np
import pandas as pd

from src.data import load_data
from src.features import build_features
from src.gpu import nvidia_target
from src.postprocess import apply_rules, rule_masks, write_submission
from src.train import train_predict

ROOT = Path(__file__).resolve().parent


def main() -> None:
    start = perf_counter()
    if sys.platform != "win32":
        raise RuntimeError("此版本使用 Windows 的 NVIDIA OpenCL 環境，請參閱 README。")
    print(
        f"Python {sys.version.split()[0]}，NumPy {np.__version__}，pandas {pd.__version__}，"
        f"LightGBM {lightgbm.__version__}，{nvidia_target()['device_name']}。",
        flush=True,
    )
    raw, y, folds, row_id = load_data(ROOT / "data")
    masks = rule_masks(raw.iloc[len(y) :])
    with TemporaryDirectory(dir=ROOT, prefix="run_") as directory:
        features = Path(directory) / "features.bin"
        order = build_features(raw, features)
        del raw
        original = os.environ.get("APPDATA")
        os.environ["APPDATA"] = directory
        try:
            predictions = train_predict(features, order, y, folds)
        finally:
            if original is None:
                os.environ.pop("APPDATA", None)
            else:
                os.environ["APPDATA"] = original
    final = apply_rules(predictions, masks)
    path = write_submission(ROOT / "output", row_id, final)
    print(f"驗收通過，耗時 {perf_counter() - start:.1f} 秒。\n{path}")


if __name__ == "__main__":
    main()
