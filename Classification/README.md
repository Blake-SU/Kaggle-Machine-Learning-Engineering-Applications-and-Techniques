# 執行方式

使用 64 位元 Windows、Python 3.13.13 和支援 OpenCL 雙精度運算的 NVIDIA 顯示卡。請在專案所在磁碟預留至少 16 GB 空間。

確認 `data/` 內有以下五個檔案。

```text
training_set.csv
test_set.csv
building_data.csv
site_data.csv
sample_submission.csv
```

## 第一次執行

在 `Classification` 資料夾開啟 PowerShell，確認 `python --version` 顯示 `Python 3.13.13`，再依序執行以下指令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## 再次執行

```powershell
.\.venv\Scripts\python.exe main.py
```

執行完成後，預測檔會存放在 `output/lg162_v2_relative_unit_representation_b1099_gt1000000_b1241_after0524.csv`。
