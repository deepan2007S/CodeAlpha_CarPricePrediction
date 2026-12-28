# Task 3: Car Price Prediction with Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Regression-orange) ![Task](https://img.shields.io/badge/CodeAlpha-Task%203-success)

Supervised regression project for the **CodeAlpha Data Science Internship** predicting used vehicle selling prices (in Lakhs INR) from CarDekho listing attributes using Scikit-learn preprocessing pipelines and model benchmarking.

## Project Structure

```text
CodeAlpha_CarPricePrediction/
├── data/
│   └── car_data.csv                            # CarDekho used vehicle dataset (301 raw rows)
├── outputs/
│   ├── 01_eda_overview.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_model_comparison.png
│   ├── 04_actual_vs_predicted_and_residuals.png
│   ├── 05_feature_importance.png
│   ├── best_car_price_model.pkl                # Serialized best Scikit-learn pipeline
│   └── metrics.json                            # Verified evaluation metrics
├── car_price_prediction.ipynb                  # Interactive Jupyter notebook
├── car_price_prediction.py                     # End-to-end reproducible pipeline
├── requirements.txt
└── README.md
```

## Dataset & Feature Engineering

- **Raw records:** 301 vehicle listings (`0` missing values, `2` duplicate rows removed → **299 clean rows**)
- **Target:** `Selling_Price` (range: `0.10`–`35.00` Lakhs INR, mean: `4.59` Lakhs)
- **Engineered features:**
  - `Car_Age`: `2019 - Year` (anchored to `max(Year) + 1` so vehicle age aligns with `Present_Price` showroom quotes; range `1`–`16` years)
  - `Brand_Grouped`: Extracted brand/model prefix from `Car_Name`, grouping rare labels (`< 10` listings) into `other` (**44 raw prefixes → 11 categories**) to prevent sparse overfitting
- **Preprocessing pipeline (`ColumnTransformer`):** `StandardScaler` on numeric features + `OneHotEncoder(handle_unknown="ignore")` on categorical features

## Model Benchmark (80/20 Split + 5-Fold CV)

| Model | 5-Fold CV R² | CV Std | Test R² | Test RMSE (Lakhs) | Test MAE (Lakhs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | 0.8357 | ±0.1005 | **0.7782** | **2.3910** | 1.3949 |
| Ridge Regression (`alpha=1.0`) | 0.8613 | ±0.0571 | 0.7758 | 2.4038 | 1.4132 |
| Lasso Regression (`alpha=0.05`) | 0.8757 | ±0.0424 | 0.7587 | 2.4936 | 1.4753 |
| Gradient Boosting | 0.8860 | ±0.1109 | 0.6924 | 2.8158 | **1.2178** |
| Random Forest | **0.8987** | ±0.0667 | 0.5617 | 3.3611 | 1.3797 |

## Key Engineering Insights

1. **Why tree models score higher in CV and lower MAE, yet Linear Regression wins Test R²:**
   - Random Forest (`0.8987` CV R²) and Gradient Boosting (`1.2178` Lakhs MAE) model typical cars very accurately, **but cannot extrapolate** beyond the maximum showroom price seen during training.
   - Because the dataset contains an extreme luxury-SUV outlier (`Present_Price = 92.60` Lakhs, `Selling_Price = 35.00` Lakhs) that fell into the hold-out test split, Linear/Ridge/Lasso regression extrapolate smoothly and achieve lower RMSE and higher Test R².
2. **Dominant price drivers (Random Forest importance):**
   - `Present_Price`: **`0.9100`** (91.0%)
   - `Car_Age`: **`0.0574`** (5.7%)
   - `Kms_Driven`: **`0.0121`** (1.2%)
   - `Brand: other`: **`0.0110`** (1.1%)
3. **Sample predictions (Linear Regression):**
   - `Present=6.5L, Age=4y, 30k km, Petrol, Manual, Dealer` → **`4.60 Lakhs INR`**
   - `Present=14.0L, Age=3y, 45k km, Diesel, Automatic, Dealer (City)` → **`11.62 Lakhs INR`**
   - `Present=0.95L, Age=5y, 28k km, Petrol, Manual, Individual (Bajaj)` → **`0.81 Lakhs INR`**

## Visual Results

| EDA Overview | Model Benchmark | Feature Importance |
| --- | --- | --- |
| ![EDA](outputs/01_eda_overview.png) | ![Model Comparison](outputs/03_model_comparison.png) | ![Feature Importance](outputs/05_feature_importance.png) |

## How to Run

```bash
pip install -r requirements.txt
python car_price_prediction.py
```

Or open `car_price_prediction.ipynb` in Jupyter Notebook / JupyterLab / Google Colab and run all cells.
