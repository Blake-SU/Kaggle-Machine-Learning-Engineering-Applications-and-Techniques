# Machine Learning: Engineering Applications and Techniques

**Student ID**　B11702119

本專案包含兩項 Kaggle 競賽的程式碼與執行說明。

[閱讀競賽筆記（PDF，28 頁）](docs/機器學習工程應用與技法_競賽筆記.pdf)

## Classification

使用 LightGBM 偵測建築物電表讀數異常。

[分類任務執行說明](Classification/README.md)

## Regression

整合線性模型、LightGBM 與 XGBoost 的預測結果，估計室內溫度、冷房能耗、暖房能耗及風扇能耗。

[迴歸任務執行說明](Regression/README.md)

## Data

請從各自的 Kaggle 競賽頁面下載原始資料，依照執行說明建立 `Classification/data/` 和 `Regression/data/`，並將對應的 CSV 檔放入各自的資料夾。

兩項任務使用不同的 Python 版本，請分別建立虛擬環境。執行完成後，預測檔會存放在各自的 `output/` 資料夾。
