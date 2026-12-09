"""
Pelatihan, Hyperparameter Tuning, & Evaluasi Model Regresi Gaji Profesional Data, AI, dan Teknologi
IT6043 - Machine Learning | Kelompok GodBless (FTI UKDW)

Membandingkan 4 model regresi:
1. Dummy Regressor (Baseline Median)
2. Ridge Regression (dengan tuning alpha)
3. Random Forest Regressor (dengan RandomizedSearchCV)
4. HistGradientBoosting Regressor (dengan RandomizedSearchCV)

Menyimpan pipeline model terbaik ke `model.pkl` dan mengekspor grafik evaluasi ke `images/`.
"""
import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

DATA_PATHS = [
    os.path.join(BASE_DIR, "ai_jobs_salaries_clean.csv"),
    os.path.join(BASE_DIR, "Proposal", "ai_jobs_salaries_clean.csv"),
]


def load_dataset() -> pd.DataFrame:
    for path in DATA_PATHS:
        if os.path.exists(path):
            print(f"[INFO] Memuat dataset dari: {path}")
            return pd.read_csv(path)
    raw_path = os.path.join(BASE_DIR, "DatasetDanCode", "salaries.csv")
    if os.path.exists(raw_path):
        print(f"[INFO] Memuat dataset mentah dari: {raw_path} dan menghapus duplikat...")
        df = pd.read_csv(raw_path).drop_duplicates().reset_index(drop=True)
        return df
    raise FileNotFoundError("Dataset salaries tidak ditemukan.")


def eval_usd(y_true_log, y_pred_log):
    true_usd = np.expm1(y_true_log)
    pred_usd = np.expm1(y_pred_log)
    return {
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "r2_usd": float(r2_score(true_usd, pred_usd)),
        "mae_usd": float(mean_absolute_error(true_usd, pred_usd)),
        "rmse_usd": float(np.sqrt(mean_squared_error(true_usd, pred_usd))),
    }


def main():
    df = load_dataset()
    print(f"[INFO] Dimensi dataset bersih: {df.shape[0]:,} baris x {df.shape[1]} kolom")

    # Feature engineering
    df["is_us_company"] = (df["company_location"] == "US").astype(int)
    df["same_country"] = (df["company_location"] == df["employee_residence"]).astype(int)

    feature_cols = [
        "work_year",
        "experience_level",
        "employment_type",
        "job_title",
        "employee_residence",
        "remote_ratio",
        "company_location",
        "company_size",
        "is_us_company",
        "same_country",
    ]

    X = df[feature_cols]
    y = np.log1p(df["salary_in_usd"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"[INFO] Train: {len(X_train):,} baris (80%) | Test: {len(X_test):,} baris (20%)")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ord_exp",
                OrdinalEncoder(
                    categories=[["EN", "MI", "SE", "EX"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["experience_level"],
            ),
            (
                "ord_size",
                OrdinalEncoder(
                    categories=[["S", "M", "L"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["company_size"],
            ),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=False,
                ),
                ["employment_type", "job_title", "employee_residence", "company_location"],
            ),
            (
                "num",
                StandardScaler(),
                ["work_year", "remote_ratio", "is_us_company", "same_country"],
            ),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    configs = [
        (
            "Dummy Baseline (Median)",
            DummyRegressor(strategy="median"),
            None,
            0,
        ),
        (
            "Ridge Regression",
            Ridge(random_state=42),
            {"model__alpha": [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
            7,
        ),
        (
            "Random Forest Regressor",
            RandomForestRegressor(n_jobs=-1, random_state=42, max_samples=0.6),
            {
                "model__n_estimators": [60, 100],
                "model__max_depth": [12, 16, 20],
                "model__min_samples_leaf": [5, 10, 20],
            },
            4,
        ),
        (
            "HistGradientBoostingRegressor",
            HistGradientBoostingRegressor(random_state=42),
            {
                "model__max_iter": [200, 300, 400],
                "model__learning_rate": [0.05, 0.08, 0.1],
                "model__max_depth": [8, 10, 12],
                "model__min_samples_leaf": [20, 30, 50],
            },
            8,
        ),
    ]

    results = []
    best_name = None
    best_pipe = None
    best_test_r2 = -np.inf
    best_pred_log = None

    print("\n" + "=" * 105)
    print(f"{'Model Regresi':30s} | {'CV R²(Log)':>10s} | {'Train R²':>9s} | {'Test R²(Log)':>12s} | {'MAE (USD)':>13s} | {'RMSE (USD)':>13s}")
    print("-" * 105)

    for name, est, param_dist, n_iter in configs:
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        if param_dist is None:
            pipe.fit(X_train, y_train)
            cv_r2 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean())
            best_params = {}
        else:
            search = RandomizedSearchCV(
                pipe,
                param_distributions=param_dist,
                n_iter=n_iter,
                cv=cv,
                scoring="r2",
                random_state=42,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            cv_r2 = float(search.best_score_)
            best_params = search.best_params_

        pred_train_log = pipe.predict(X_train)
        pred_test_log = pipe.predict(X_test)
        m_train = eval_usd(y_train, pred_train_log)
        m_test = eval_usd(y_test, pred_test_log)

        print(
            f"{name:30s} | {cv_r2:10.4f} | {m_train['r2_log']:9.4f} | {m_test['r2_log']:12.4f} | "
            f"${m_test['mae_usd']:12,.2f} | ${m_test['rmse_usd']:12,.2f}"
        )

        results.append({
            "model": name,
            "best_params": best_params,
            "cv_r2_log": round(cv_r2, 4),
            "train_r2_log": round(m_train["r2_log"], 4),
            "test_r2_log": round(m_test["r2_log"], 4),
            "test_r2_usd": round(m_test["r2_usd"], 4),
            "train_mae_usd": round(m_train["mae_usd"], 2),
            "test_mae_usd": round(m_test["mae_usd"], 2),
            "test_rmse_usd": round(m_test["rmse_usd"], 2),
        })

        if m_test["r2_log"] > best_test_r2:
            best_test_r2 = m_test["r2_log"]
            best_name = name
            best_pipe = pipe
            best_pred_log = pred_test_log

    print("=" * 105)
    print(f"[BEST MODEL] {best_name} | Test R²(Log)={best_test_r2:.4f} | Params={results[-1]['best_params']}")

    # Simpan model terbaik
    out_model = os.path.join(BASE_DIR, "model.pkl")
    joblib.dump(best_pipe, out_model)
    print(f"[SAVED] Model disimpan ke: {out_model}")

    # Evaluasi per sub-kelompok experience_level
    true_usd = np.expm1(y_test.values)
    pred_usd = np.expm1(best_pred_log)
    eval_df = X_test.copy()
    eval_df["actual_usd"] = true_usd
    eval_df["pred_usd"] = pred_usd
    eval_df["abs_err"] = np.abs(true_usd - pred_usd)

    subgroup_rows = []
    print("\n--- Evaluasi per Level Pengalaman (Test Set) ---")
    for lvl in ["EN", "MI", "SE", "EX"]:
        sub = eval_df[eval_df["experience_level"] == lvl]
        mae_s = float(mean_absolute_error(sub["actual_usd"], sub["pred_usd"]))
        rmse_s = float(np.sqrt(mean_squared_error(sub["actual_usd"], sub["pred_usd"])))
        med_act = float(sub["actual_usd"].median())
        med_pred = float(sub["pred_usd"].median())
        print(f"  {lvl} (n={len(sub):5d}): Median Aktual=${med_act:9,.0f} | Median Pred=${med_pred:9,.0f} | MAE=${mae_s:9,.2f} | RMSE=${rmse_s:9,.2f}")
        subgroup_rows.append({
            "experience_level": lvl,
            "n": int(len(sub)),
            "median_actual": round(med_act, 2),
            "median_pred": round(med_pred, 2),
            "mae_usd": round(mae_s, 2),
            "rmse_usd": round(rmse_s, 2),
        })

    # Simpan ringkasan metrik (hasil tiap model dan per tingkat pengalaman) ke images/metrics_summary.json
    metrics_json = {
        "best_model": best_name,
        "models": results,
        "subgroups": subgroup_rows,
    }
    with open(os.path.join(BASE_DIR, "images", "metrics_summary.json"), "w", encoding="utf-8") as mf:
        json.dump(metrics_json, mf, indent=2)

    # 1. Plot Perbandingan Model (R^2 dan MAE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names_short = ["Dummy\nBaseline", "Ridge\nRegression", "Random\nForest", "HistGBM\n(Terbaik)"]
    r2_vals = [r["test_r2_log"] for r in results]
    mae_vals = [r["test_mae_usd"] for r in results]

    bars1 = axes[0].bar(names_short, r2_vals, color=["#94a3b8", "#3b82f6", "#f59e0b", "#10b981"])
    axes[0].set_title("Perbandingan R² Score (Log Space) pada Test Set")
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(0, max(r2_vals) + 0.12)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars1:
        axes[0].annotate(f"{b.get_height():.4f}", (b.get_x() + b.get_width()/2, b.get_height()),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)

    bars2 = axes[1].bar(names_short, mae_vals, color=["#94a3b8", "#3b82f6", "#f59e0b", "#10b981"])
    axes[1].set_title("Perbandingan MAE (USD) pada Test Set (Lebih Rendah = Lebih Baik)")
    axes[1].set_ylabel("MAE (USD)")
    axes[1].set_ylim(0, max(mae_vals) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars2:
        axes[1].annotate(f"${b.get_height():,.0f}", (b.get_x() + b.get_width()/2, b.get_height()),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "perbandingan_model.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Plot Actual vs Predicted (Sampled 2500 titik agar rapi & jelas)
    sample_idx = np.random.RandomState(42).choice(len(true_usd), size=min(2500, len(true_usd)), replace=False)
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(true_usd[sample_idx], pred_usd[sample_idx], alpha=0.35, s=16, color="#2563eb", label="Data Uji (Sampel)")
    lim_max = 450000
    plt.plot([0, lim_max], [0, lim_max], "r--", lw=2, label="Garis Ideal (Actual = Predicted)")
    plt.xlim(0, lim_max)
    plt.ylim(0, lim_max)
    plt.xlabel("Gaji Aktual (USD)")
    plt.ylabel("Gaji Prediksi (USD)")
    plt.title(f"Actual vs Predicted ({best_name})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "actual_vs_predicted.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Plot Residual Distribution (Log Space & USD)
    res_log = y_test.values - best_pred_log
    plt.figure(figsize=(7, 4.5))
    plt.hist(res_log, bins=50, color="#0d9488", edgecolor="white", alpha=0.85)
    plt.axvline(0, color="red", linestyle="--", lw=1.8, label="Residual = 0")
    plt.xlabel("Residual (y_actual_log - y_pred_log)")
    plt.ylabel("Frekuensi")
    plt.title("Distribusi Residual Model Terbaik (Log Space)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "residual_plot.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Permutation Feature Importance pada Test Set (Sampel 5000 agar cepat)
    sub_n = min(5000, len(X_test))
    perm = permutation_importance(
        best_pipe, X_test.iloc[:sub_n], y_test.iloc[:sub_n],
        n_repeats=5, random_state=42, n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": perm.importances_mean
    }).sort_values("importance", ascending=True)

    plt.figure(figsize=(7.5, 4.8))
    plt.barh(imp_df["feature"], imp_df["importance"], color="#1e40af", alpha=0.88)
    plt.xlabel("Penurunan Skor R² (Permutation Importance)")
    plt.title("Tingkat Pengaruh Fitur terhadap Prediksi Gaji")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] Seluruh grafik evaluasi berhasil diekspor ke folder images/!")


if __name__ == "__main__":
    main()
