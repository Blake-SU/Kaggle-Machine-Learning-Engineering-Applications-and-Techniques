# 迴歸任務

執行 `main.py` 會從原始資料重新訓練 L381、G215、X130。四個目標都按這個順序將三組預測相加，再除以 3。

## 執行環境

驗證環境為 64 位元 Windows、Python 3.12.10、32 GB 記憶體與 NVIDIA GeForce RTX 3070 Ti Laptop GPU（8 GB）。PyTorch 和 XGBoost 需要支援 CUDA 的 NVIDIA 顯示卡與相容驅動程式。請使用這個資料夾的 `requirements.txt` 建立獨立環境。

將三份原始 CSV 保留在 `data/`，檔名與內容須維持原樣。

| 檔案 | 筆數 | 用途 |
|---|---:|---|
| `train.csv` | 1,315,200 | 取四個目標都完整的 1,313,264 筆訓練 |
| `test.csv` | 883,200 | 提供測試期間的特徵與 ID |
| `sample_submission.csv` | 883,200 | 核對欄位和 ID 順序 |

## 第一次執行

在 `Regression` 資料夾開啟 PowerShell，確認 `python --version` 顯示 `Python 3.12.10`，再依序執行以下指令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## 再次執行

```powershell
.\.venv\Scripts\python.exe main.py
```

每次執行都會從三份 CSV 重新計算特徵、訓練三組模型。可以從空的 `output/` 開始，也可以保留之前的輸出。程式會依序啟動三個獨立程序以釋放記憶體，請預留數小時。

## 訓練流程

先按住戶與時間排序，將四個目標都缺失的 1,936 筆訓練列排除。時序特徵會處理這些缺口。測試期間使用 `test.csv` 的特徵，`sample_submission.csv` 的零值只供格式核對。

1. **L381** 估計每戶設備與熱平衡參數，擬合冷暖氣運轉時間分布，再估計風扇運轉量、校正室溫。
2. **G215** 使用 LightGBM 估計基礎預測、運轉分布和區間內分位數。固定直方圖加總順序，避免每次自動測速選擇不同的計算方式。
3. **X130** 使用 CUDA XGBoost 擬合熱反應、運轉狀態和條件分位數，最後校正室溫。

三組模型都會輸出 `indoor_temperature`、`cooling_energy`、`heating_energy` 和 `fan_energy`。融合前會逐列核對 ID 和欄位，並檢查所有預測值是否有限。

## 輸出與驗收

- `output/blend_equal_l381_g215_x130.parquet` 保留住戶、時間順序，共 883,200 列。
- `output/blend_equal_l381_g215_x130.csv` 依 `sample_submission.csv` 的 ID 順序排列，供提交使用。

程式核對 Parquet 的 SHA-256 後才更新兩份正式檔案。預期雜湊為 `701c49c37a2315381576114c238dea2d35550f256b859251b19353fee09df126`。跨硬體、驅動程式或套件版本的浮點運算可能有差異。若驗收失敗，當次結果會以 `unverified_` 前綴另存，方便檢查。

## 程式結構

- `src/data.py` 核對三份 CSV、檢查有效列數，依住戶與時間排序。
- `src/linear/` 包含分層迴歸、冷暖氣運轉分布、風扇連動與室溫校正。
- `src/lgb/` 和 `src/xgb/` 分別訓練 LightGBM 與 XGBoost。兩者共用的時序、熱反應與分布計算放在 `src/` 下。
- `src/postprocess.py` 負責對齊 ID、融合、檢查雜湊與匯出。
