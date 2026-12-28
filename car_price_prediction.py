"""
CodeAlpha Data Science Internship - Task 3: Car Price Prediction
==============================================================
Predicts used car selling prices (in Lakhs INR) using CarDekho vehicle
listings with data cleaning, feature engineering (including car age and
brand extraction), Scikit-learn pipelines, and regression model comparison.

Outputs saved to ./outputs/:
  - 01_eda_overview.png
  - 02_correlation_heatmap.png
  - 03_model_comparison.png
  - 04_actual_vs_predicted_and_residuals.png
  - 05_feature_importance.png
  - metrics.json
  - best_car_price_model.pkl
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "car_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 140


def load_and_clean_data() -> tuple[pd.DataFrame, dict]:
    """Load CarDekho dataset, clean duplicates, and engineer features."""
    raw = pd.read_csv(DATA_PATH)
    raw_rows = len(raw)
    missing_count = int(raw.isna().sum().sum())
    dup_count = int(raw.duplicated().sum())

    df = raw.drop_duplicates().copy().reset_index(drop=True)

    # Reference year tied to dataset listing period (max Year + 1 = 2019)
    # so Car_Age reflects vehicle age relative to Present_Price showroom quotes.
    reference_year = int(df["Year"].max()) + 1
    df["Car_Age"] = reference_year - df["Year"]
    df["Brand"] = (
        df["Car_Name"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.split()
        .str[0]
        .replace({"royal": "royal enfield", "land": "land rover"})
    )
    # Group rare brands (< 10 listings) into 'other' to reduce sparse overfitting
    brand_counts = df["Brand"].value_counts()
    frequent_brands = brand_counts[brand_counts >= 10].index
    df["Brand_Grouped"] = np.where(df["Brand"].isin(frequent_brands), df["Brand"], "other")

    print("=" * 70)
    print("TASK 3: CAR PRICE PREDICTION - DATA CLEANING & FEATURE ENGINEERING")
    print("=" * 70)
    print(f"Raw dataset rows      : {raw_rows}")
    print(f"Missing values        : {missing_count}")
    print(f"Duplicate rows dropped: {dup_count}")
    print(f"Clean dataset rows    : {len(df)}")
    print(f"Reference year for age: {reference_year} (Car_Age range: {df['Car_Age'].min()}-{df['Car_Age'].max()} yrs)")
    print(f"Unique raw brands     : {df['Brand'].nunique()} (grouped into {df['Brand_Grouped'].nunique()} categories)")
    print("\nDescriptive summary (numeric columns):")
    print(
        df[["Selling_Price", "Present_Price", "Kms_Driven", "Car_Age", "Owner"]]
        .describe()
        .round(2)
        .to_string()
    )

    stats = {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df)),
        "missing_values": missing_count,
        "duplicates_removed": dup_count,
        "reference_year": reference_year,
        "unique_brands_raw": int(df["Brand"].nunique()),
        "unique_brands_grouped": int(df["Brand_Grouped"].nunique()),
        "selling_price_min": round(float(df["Selling_Price"].min()), 2),
        "selling_price_max": round(float(df["Selling_Price"].max()), 2),
        "selling_price_mean": round(float(df["Selling_Price"].mean()), 2),
    }
    return df, stats


def perform_eda(df: pd.DataFrame) -> None:
    """Create exploratory visualizations for car price drivers."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    sns.histplot(df["Selling_Price"], kde=True, bins=28, color="#1d3557", ax=axes[0, 0])
    axes[0, 0].set_title("Distribution of Selling Price (Lakhs INR)", fontweight="bold")
    axes[0, 0].set_xlabel("Selling Price (Lakhs)")

    sns.scatterplot(
        data=df,
        x="Present_Price",
        y="Selling_Price",
        hue="Fuel_Type",
        alpha=0.8,
        s=55,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Selling Price vs Present Showroom Price", fontweight="bold")
    axes[0, 1].set_xlabel("Present Price (Lakhs)")
    axes[0, 1].set_ylabel("Selling Price (Lakhs)")

    sns.boxplot(
        data=df,
        x="Fuel_Type",
        y="Selling_Price",
        hue="Transmission",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Selling Price by Fuel Type & Transmission", fontweight="bold")
    axes[1, 0].set_xlabel("Fuel Type")
    axes[1, 0].set_ylabel("Selling Price (Lakhs)")

    sns.regplot(
        data=df,
        x="Car_Age",
        y="Selling_Price",
        scatter_kws={"alpha": 0.55, "s": 35, "color": "#457b9d"},
        line_kws={"color": "#e63946", "linewidth": 2},
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Depreciation Trend: Selling Price vs Car Age", fontweight="bold")
    axes[1, 1].set_xlabel("Car Age (Years)")
    axes[1, 1].set_ylabel("Selling Price (Lakhs)")

    fig.suptitle("Car Price Prediction - Exploratory Data Analysis", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_eda_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Numeric correlation heatmap
    num_cols = ["Selling_Price", "Present_Price", "Kms_Driven", "Car_Age", "Owner"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        df[num_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Car Features)", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train and compare regression pipelines using 5-fold CV and test split."""
    numeric_features = ["Present_Price", "Kms_Driven", "Car_Age", "Owner"]
    categorical_features = ["Fuel_Type", "Seller_Type", "Transmission", "Brand_Grouped"]

    X = df[numeric_features + categorical_features].copy()
    y = df["Selling_Price"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(alpha=0.05, max_iter=5000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    fitted_pipes: dict[str, Pipeline] = {}

    print("\n" + "=" * 70)
    print("MODEL TRAINING & EVALUATION (80/20 Split + 5-Fold CV)")
    print("=" * 70)
    for name, regressor in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", regressor)])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = r2_score(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = mean_absolute_error(y_test, preds)

        fitted_pipes[name] = pipe
        results.append(
            {
                "model": name,
                "cv_r2_mean": round(float(cv_r2.mean()), 4),
                "cv_r2_std": round(float(cv_r2.std()), 4),
                "test_r2": round(float(r2), 4),
                "test_rmse_lakhs": round(rmse, 4),
                "test_mae_lakhs": round(float(mae), 4),
            }
        )
        print(
            f"{name:20s} | CV R2: {cv_r2.mean():.4f} (+/- {cv_r2.std():.4f}) "
            f"| Test R2: {r2:.4f} | RMSE: {rmse:.3f}L | MAE: {mae:.3f}L"
        )

    results_df = pd.DataFrame(results).sort_values(by="test_r2", ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted_pipes[best_name]
    y_pred_best = best_pipe.predict(X_test)

    print("\n" + "-" * 70)
    print(f"Best Model Selected: {best_name}")
    print(
        f"  Test R2 = {results_df.iloc[0]['test_r2']:.4f} | "
        f"RMSE = {results_df.iloc[0]['test_rmse_lakhs']:.4f} Lakhs | "
        f"MAE = {results_df.iloc[0]['test_mae_lakhs']:.4f} Lakhs"
    )
    print("-" * 70)

    # Save best model artifact
    with open(OUTPUT_DIR / "best_car_price_model.pkl", "wb") as f:
        pickle.dump(
            {
                "model_name": best_name,
                "pipeline": best_pipe,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
            },
            f,
        )

    # 3. Model comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(results_df))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, results_df["cv_r2_mean"], width, label="5-Fold CV R²", color="#457b9d")
    b2 = axes[0].bar(x + width / 2, results_df["test_r2"], width, label="Test R²", color="#1d3557")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(results_df["model"], rotation=18, ha="right")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("R² Score")
    axes[0].set_title("Model R² Comparison", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    axes[0].bar_label(b1, fmt="%.2f", padding=2, fontsize=8)
    axes[0].bar_label(b2, fmt="%.2f", padding=2, fontsize=8)

    b3 = axes[1].bar(
        x - width / 2, results_df["test_rmse_lakhs"], width, label="RMSE (Lakhs)", color="#e76f51"
    )
    b4 = axes[1].bar(
        x + width / 2, results_df["test_mae_lakhs"], width, label="MAE (Lakhs)", color="#f4a261"
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(results_df["model"], rotation=18, ha="right")
    axes[1].set_ylim(0, float(results_df["test_rmse_lakhs"].max()) * 1.22)
    axes[1].set_ylabel("Error (Lakhs INR)")
    axes[1].set_title("Test Error Comparison (Lower is Better)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    axes[1].bar_label(b3, fmt="%.2f", padding=2, fontsize=8)
    axes[1].bar_label(b4, fmt="%.2f", padding=2, fontsize=8)

    fig.suptitle("Car Price Prediction - Regression Model Benchmark", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Actual vs Predicted + Residuals
    residuals = y_test - y_pred_best
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, y_pred_best, alpha=0.75, color="#1d3557", edgecolor="white", s=55)
    min_val = min(float(y_test.min()), float(y_pred_best.min()))
    max_val = max(float(y_test.max()), float(y_pred_best.max()))
    axes[0].plot([min_val, max_val], [min_val, max_val], "--", color="#e63946", linewidth=2, label="Ideal Fit")
    axes[0].set_title(f"Actual vs Predicted ({best_name})", fontweight="bold")
    axes[0].set_xlabel("Actual Selling Price (Lakhs)")
    axes[0].set_ylabel("Predicted Selling Price (Lakhs)")
    axes[0].legend()

    axes[1].scatter(y_pred_best, residuals, alpha=0.75, color="#2a9d8f", edgecolor="white", s=55)
    axes[1].axhline(0, color="#e63946", linestyle="--", linewidth=2)
    axes[1].set_title("Residuals vs Predicted Price", fontweight="bold")
    axes[1].set_xlabel("Predicted Selling Price (Lakhs)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_actual_vs_predicted_and_residuals.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Feature Importance (from best tree-based model, or Random Forest)
    tree_name = best_name if best_name in ("Random Forest", "Gradient Boosting") else "Random Forest"
    tree_pipe = fitted_pipes[tree_name]
    feature_names = tree_pipe.named_steps["preprocess"].get_feature_names_out()
    clean_names = [
        fn.replace("num__", "").replace("cat__", "").replace("Brand_Grouped_", "Brand: ")
        for fn in feature_names
    ]
    importances = tree_pipe.named_steps["model"].feature_importances_
    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(10)
        .sort_values("Importance", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#2a9d8f")
    ax.set_title(f"Top 10 Features Driving Resale Price ({tree_name})", fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance")
    for idx, val in enumerate(imp_df["Importance"]):
        ax.text(val + 0.006, idx, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(imp_df["Importance"]) * 1.15)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # Sample predictions
    samples = pd.DataFrame(
        [
            {
                "Present_Price": 6.5,
                "Kms_Driven": 30000,
                "Car_Age": 4,
                "Owner": 0,
                "Fuel_Type": "Petrol",
                "Seller_Type": "Dealer",
                "Transmission": "Manual",
                "Brand_Grouped": "swift" if "swift" in df["Brand_Grouped"].values else "other",
            },
            {
                "Present_Price": 14.0,
                "Kms_Driven": 45000,
                "Car_Age": 3,
                "Owner": 0,
                "Fuel_Type": "Diesel",
                "Seller_Type": "Dealer",
                "Transmission": "Automatic",
                "Brand_Grouped": "city" if "city" in df["Brand_Grouped"].values else "other",
            },
            {
                "Present_Price": 0.95,
                "Kms_Driven": 28000,
                "Car_Age": 5,
                "Owner": 0,
                "Fuel_Type": "Petrol",
                "Seller_Type": "Individual",
                "Transmission": "Manual",
                "Brand_Grouped": "bajaj" if "bajaj" in df["Brand_Grouped"].values else "other",
            },
        ]
    )
    sample_preds = best_pipe.predict(samples)
    sample_records = []
    print("\nSample Used Vehicle Price Predictions:")
    for i, row in samples.iterrows():
        pred_val = max(0.1, float(sample_preds[i]))
        sample_records.append(
            {
                "input": row.to_dict(),
                "predicted_selling_price_lakhs": round(pred_val, 2),
            }
        )
        print(
            f"  Vehicle {i+1}: Present={row['Present_Price']}L, Age={row['Car_Age']}y, "
            f"{row['Fuel_Type']}, {row['Transmission']}, {row['Seller_Type']} "
            f"-> Predicted Selling Price: {pred_val:.2f} Lakhs INR"
        )

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_model": best_name,
        "models": results_df.to_dict(orient="records"),
        "top_features": [
            {"feature": r["Feature"], "importance": round(float(r["Importance"]), 4)}
            for _, r in imp_df.sort_values("Importance", ascending=False).iterrows()
        ],
        "sample_predictions": sample_records,
    }


def main() -> None:
    df, clean_stats = load_and_clean_data()
    perform_eda(df)
    eval_stats = train_and_evaluate(df)

    summary = {"dataset": clean_stats, "evaluation": eval_stats}
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
