import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def train_family(name: str):
    if name == "L381":
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "4"
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("需要支援 CUDA 的 NVIDIA 顯示卡與 PyTorch，請參閱 README。")
        print(f"PyTorch {torch.__version__}，{torch.cuda.get_device_name(0)}。", flush=True)

    from src.data import load_data

    train, test, sample_ids = load_data(ROOT / "data")
    if name == "L381":
        from src.linear.train import train_predict

        predictions = train_predict(train, test)
    else:
        from src.tree_features import build_features

        if name == "G215":
            from src.lgb.train import train_predict
        elif name == "X130":
            from src.xgb.train import train_predict
        else:
            raise ValueError(f"未知的模型 {name}")
        predictions = train_predict(train, test, build_features(train, test))

    predictions.insert(0, "id", test.id.to_numpy())
    return predictions, sample_ids


def main() -> None:
    from src.postprocess import blend, write_outputs

    start = perf_counter()
    print(f"Python {sys.version.split()[0]}，開始完整重訓。", flush=True)
    outputs = []
    for name in ("L381", "G215", "X130"):
        begin = perf_counter()
        print(f"開始訓練 {name}。", flush=True)
        with ProcessPoolExecutor(max_workers=1) as worker:
            predictions, sample_ids = worker.submit(train_family, name).result()
        outputs.append(predictions)
        print(f"{name} 已完成，耗時 {perf_counter() - begin:.1f} 秒。", flush=True)

    result = blend(*outputs)
    parquet, csv = write_outputs(ROOT / "output", result, sample_ids)
    print(f"總耗時 {perf_counter() - start:.1f} 秒。\n{parquet}\n{csv}")


if __name__ == "__main__":
    main()
