# 🥇 Dự Đoán Biến Động Giá Vàng – SVM & Random Forest

> **Hệ thống Machine Learning** dự đoán hướng biến động giá vàng (tăng/giảm) sử dụng  
> Support Vector Machine (SVM) và Random Forest Classifier  
> với dữ liệu từ Yahoo Finance, chỉ báo kỹ thuật pandas-ta, và dashboard Streamlit.

---

## 📋 Tổng Quan Dự Án

| Thành phần | Công nghệ |
|---|---|
| Dữ liệu | yfinance (GC=F, DXY, ^TNX) – 10 năm |
| Chỉ báo kỹ thuật | pandas-ta (RSI, MACD, BB, EMA, ATR, OBV) |
| Mô hình ML | Logistic Regression, SVM (RBF/Linear), Random Forest |
| Tối ưu hóa | GridSearchCV với TimeSeriesSplit |
| XAI | SHAP (TreeExplainer + KernelExplainer) |
| Backtesting | Vốn ban đầu €8,475.08 – 2 năm cuối |
| Dashboard | Streamlit |

---

## 🗂️ Cấu Trúc Thư Mục

```
gold-prediction/
├── data/
│   ├── raw/                    # Dữ liệu thô từ yfinance
│   └── processed/              # Dữ liệu đã xử lý
├── notebooks/
│   ├── 01_data_collection.ipynb    # Thu thập & làm sạch dữ liệu
│   ├── 02_eda_features.ipynb       # EDA & chỉ báo kỹ thuật
│   ├── 03_model_training.ipynb     # Huấn luyện & tối ưu mô hình
│   └── 04_evaluation_xai.ipynb     # Đánh giá & SHAP XAI
├── models/                     # Mô hình đã xuất (.joblib)
├── figures/                    # Biểu đồ được lưu
├── src/
│   ├── data_pipeline.py        # Thu thập & merge dữ liệu
│   ├── feature_engineering.py  # Tính chỉ báo & tạo nhãn
│   ├── models.py               # SVM, RF, Baseline, GridSearch
│   ├── evaluation.py           # Metrics, SHAP, Backtesting
│   └── utils.py                # Hàm tiện ích, paths
├── app.py                      # Streamlit Dashboard
├── requirements.txt
└── README.md
```

---

## ⚡ Cài Đặt Nhanh

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Chạy pipeline thu thập dữ liệu

```bash
# Bước 1: Thu thập dữ liệu (GC=F, DXY, FED Rate)
python -c "from src.data_pipeline import run_data_pipeline; run_data_pipeline()"

# Bước 2: Tính chỉ báo kỹ thuật & gán nhãn
python -c "from src.feature_engineering import run_feature_pipeline; run_feature_pipeline()"
```

### 3. Huấn luyện tất cả mô hình

```bash
python -c "
from src.utils import load_processed_data
from src.models import train_all_models
df = load_processed_data('gold_features.csv')
train_all_models(df)
print('✓ Tất cả mô hình đã được lưu vào models/')
"
```

### 4. Chạy Dashboard Streamlit

```bash
streamlit run app.py
```

---

## 📔 Chạy Notebooks Theo Thứ Tự

```bash
jupyter notebook notebooks/01_data_collection.ipynb
jupyter notebook notebooks/02_eda_features.ipynb
jupyter notebook notebooks/03_model_training.ipynb
jupyter notebook notebooks/04_evaluation_xai.ipynb
```

---

## 🤖 Các Mô Hình

| Mô hình | Mô tả |
|---|---|
| `baseline_lr` | Logistic Regression – baseline |
| `svm_rbf` | SVM với kernel RBF |
| `svm_linear` | SVM với kernel Linear |
| `random_forest` | Random Forest (300 cây) |
| `svm_optimised` | SVM sau GridSearchCV |
| `rf_optimised` | RF sau GridSearchCV |

---

## 📊 Chỉ Báo Kỹ Thuật

| Chỉ báo | Tham số | Ý nghĩa |
|---|---|---|
| RSI | 14 ngày | Momentum – Overbought/Oversold |
| MACD | 12, 26, 9 | Xu hướng & tín hiệu giao nhau |
| Bollinger Bands | 20 ngày, 2σ | Biên độ biến động |
| EMA | 20, 50, 200 ngày | Xu hướng ngắn/trung/dài hạn |
| ATR | 14 ngày | Độ biến động thực |
| OBV | — | On-Balance Volume |
| ROC | 5 ngày | Rate of Change |

---

## 📈 Backtesting

- **Vốn ban đầu:** €8,475.08
- **Giai đoạn:** 2 năm cuối của dữ liệu
- **Logic:** Mua khi dự đoán TĂNG, giữ tiền mặt khi dự đoán GIẢM
- **Phí giao dịch:** 0.1% mỗi lần mua/bán
- **So sánh:** ROI chiến lược vs Buy & Hold benchmark

---

## 🔍 SHAP XAI

SHAP (SHapley Additive exPlanations) giải thích **tại sao** mô hình dự đoán tăng/giảm:
- **Summary Plot:** Tầm quan trọng tổng thể của từng đặc trưng
- **Waterfall Plot:** Giải thích dự đoán cho một ngày cụ thể
- **Dependence Plot:** Mối quan hệ giữa giá trị đặc trưng và tác động SHAP

---

## 📦 Xuất Mô Hình

Các mô hình được lưu tự động vào `models/` dưới định dạng `.joblib`:

```python
import joblib
model = joblib.load('models/random_forest.joblib')
prediction = model.predict(X_new)
```

---

## 📝 Ghi Chú

- **No Look-ahead Bias:** Tất cả chỉ báo chỉ dùng dữ liệu từ thời điểm t trở về trước
- **FED Rate Proxy:** Dùng US 10-Year Treasury Yield (^TNX) từ Yahoo Finance
- **Không shuffle:** TimeSeriesSplit bảo toàn tính tuần tự của dữ liệu

---

*Dự án môn học – Ứng dụng SVM & Random Forest trong dự đoán tài chính*
