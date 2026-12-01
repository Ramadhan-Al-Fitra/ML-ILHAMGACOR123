# -*- coding: utf-8 -*-
"""
train_model.py
==============
Melatih ulang model regresi linier untuk prediksi produksi padi Sumatera dan
menyimpan artefak siap-pakai backend:

    - model_padi.joblib   : Pipeline (preprocessing + LinearRegression)
    - model_metadata.json : kontrak input/output + metrik evaluasi

Jalankan:
    python train_model.py

Hasil deterministik dengan SEED = 42 (sama dengan notebook model_prediksi_padi.ipynb).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data_Tanaman_Padi_Sumatera_Rapi.csv"
MODEL_PATH = BASE_DIR / "model_padi.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"

SEED = 42
TARGET = "Produksi"
FEATURES = ["Provinsi", "Tahun", "Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]
NUMERIC_FEATURES = ["Tahun", "Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]
CATEGORICAL_FEATURES = ["Provinsi"]
FITUR_3 = ["Luas Panen", "Curah hujan", "Suhu rata-rata"]


def hitung_metrik(y_true, y_pred) -> dict:
    """Hitung MAE, MSE, RMSE, dan R2."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def buat_preprocessor() -> ColumnTransformer:
    """Preprocessing: numerik -> median + StandardScaler, kategorikal -> one-hot."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0,
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    # --- validasi data -----------------------------------------------------
    kolom_wajib = set(FEATURES + [TARGET])
    hilang = kolom_wajib - set(df.columns)
    if hilang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(hilang)}")
    if df[sorted(kolom_wajib)].isna().any().any():
        print("[info] Terdapat missing value; akan ditangani oleh SimpleImputer.")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )

    # --- baseline ----------------------------------------------------------
    baseline = DummyRegressor(strategy="mean").fit(
        X_train.select_dtypes(include="number"), y_train
    )
    y_pred_baseline = baseline.predict(X_test.select_dtypes(include="number"))
    metrik_baseline = hitung_metrik(y_test, y_pred_baseline)

    # --- model utama -------------------------------------------------------
    model = Pipeline(steps=[
        ("preprocessor", buat_preprocessor()),
        ("regressor", LinearRegression()),
    ]).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrik_model = hitung_metrik(y_test, y_pred)

    # --- cross-validation --------------------------------------------------
    kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_mae = -cross_val_score(model, X, y, cv=kfold, scoring="neg_mean_absolute_error")
    cv_r2 = cross_val_score(model, X, y, cv=kfold, scoring="r2")

    # --- eksperimen 3 fitur ------------------------------------------------
    X3_train, X3_test, y3_train, y3_test = train_test_split(
        df[FITUR_3], df[TARGET], test_size=0.20, random_state=SEED
    )
    model_3 = LinearRegression().fit(X3_train, y3_train)
    metrik_3fitur = hitung_metrik(y3_test, model_3.predict(X3_test))

    # --- koefisien dalam satuan asli --------------------------------------
    pre_fitted = model.named_steps["preprocessor"]
    scaler = pre_fitted.named_transformers_["num"].named_steps["scaler"]
    regressor = model.named_steps["regressor"]
    nama_fitur = pre_fitted.get_feature_names_out()
    koef_standar = pd.Series(regressor.coef_, index=nama_fitur)

    koef_asli = koef_standar.copy()
    for i, f in enumerate(NUMERIC_FEATURES):
        key = f"num__{f}"
        koef_asli[key] = koef_standar[key] / scaler.scale_[i]
    intercept_asli = regressor.intercept_ - sum(
        koef_standar[f"num__{f}"] * scaler.mean_[i] / scaler.scale_[i]
        for i, f in enumerate(NUMERIC_FEATURES)
    )

    # --- metadata & simpan ------------------------------------------------
    metadata = {
        "nama_model": "Regresi Linier - Prediksi Produksi Padi Sumatera",
        "versi": "1.0.0",
        "target": TARGET,
        "satuan_target": "ton",
        "features": FEATURES,
        "fitur_numerik": NUMERIC_FEATURES,
        "fitur_kategorikal": CATEGORICAL_FEATURES,
        "provinsi_tersedia": sorted(df["Provinsi"].unique().tolist()),
        "provinsi_acuan_onehot": "Aceh",
        "rentang_tahun_data": [int(df["Tahun"].min()), int(df["Tahun"].max())],
        "metrik_test": {k: round(v, 4) for k, v in metrik_model.items()},
        "metrik_baseline": {k: round(v, 4) for k, v in metrik_baseline.items()},
        "metrik_3fitur": {k: round(v, 4) for k, v in metrik_3fitur.items()},
        "cross_validation": {
            "skema": "KFold(5, shuffle=True, random_state=42)",
            "mae_rata_rata": round(float(cv_mae.mean()), 2),
            "mae_std": round(float(cv_mae.std()), 2),
            "r2_rata_rata": round(float(cv_r2.mean()), 4),
            "r2_std": round(float(cv_r2.std()), 4),
        },
        "koefisien_satuan_asli": {k: round(float(v), 2) for k, v in koef_asli.items()},
        "intercept_satuan_asli": round(float(intercept_asli), 2),
        "random_state": SEED,
    }

    joblib.dump(model, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- ringkasan ---------------------------------------------------------
    print("=" * 66)
    print("HASIL TRAINING - MODEL PREDIKSI PRODUKSI PADI")
    print("=" * 66)
    print(f"Data        : {df.shape[0]} baris, {df['Provinsi'].nunique()} provinsi, "
          f"{df['Tahun'].min()}-{df['Tahun'].max()}")
    print(f"Train/Test  : {X_train.shape[0]} / {X_test.shape[0]} baris")
    print()
    print(f"{'Metrik':<8}{'Baseline':>18}{'Regresi Linier':>18}")
    for k in ["MAE", "MSE", "RMSE", "R2"]:
        print(f"{k:<8}{metrik_baseline[k]:>18,.2f}{metrik_model[k]:>18,.2f}")
    print()
    print(f"CV MAE      : {cv_mae.mean():,.0f} ton (std {cv_mae.std():,.0f})")
    print(f"CV R2       : {cv_r2.mean():.3f} (std {cv_r2.std():.3f})")
    print(f"3 fitur R2  : {metrik_3fitur['R2']:.3f} (MAE {metrik_3fitur['MAE']:,.0f} ton)")
    print()
    print(f"Model disimpan   : {MODEL_PATH}")
    print(f"Metadata disimpan: {METADATA_PATH}")
    print("=" * 66)


if __name__ == "__main__":
    main()
