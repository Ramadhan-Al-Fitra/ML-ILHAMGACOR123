# -*- coding: utf-8 -*-
"""
predict.py
==========
Modul prediksi produksi padi yang siap dipakai backend website.

Cara pakai sebagai modul (Flask/FastAPI/Django):

    from predict import load_model, predict, ModelInputError

    model = load_model()                     # sekali saat startup
    hasil = predict({
        "Provinsi": "Aceh",
        "Tahun": 2021,
        "Luas Panen": 350000,
        "Curah hujan": 1600,
        "Kelembapan": 82,
        "Suhu rata-rata": 26.5,
    })
    # -> {"prediksi_ton": 2156159.0, "prediksi_juta_ton": 2.156, ...}

Contoh endpoint FastAPI:

    @app.post("/predict")
    def predict_endpoint(payload: dict):
        try:
            return predict(payload)
        except ModelInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

Uji dari terminal:
    python predict.py --provinsi Aceh --tahun 2021 --luas-panen 350000 \
        --curah-hujan 1600 --kelembapan 82 --suhu 26.5
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_padi.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"


class ModelInputError(ValueError):
    """Dilempar bila input prediksi tidak valid."""


@lru_cache(maxsize=1)
def load_model():
    """Muat pipeline model sekali (di-cache)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan di {MODEL_PATH}. Jalankan 'python train_model.py' terlebih dahulu."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Muat metadata model (kontrak input/output)."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan di {METADATA_PATH}. Jalankan 'python train_model.py' terlebih dahulu."
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def _validasi(payload: dict) -> dict:
    """Validasi & normalisasi input. Mengembalikan dict siap-pakai untuk DataFrame."""
    meta = load_metadata()
    fitur = meta["features"]

    if not isinstance(payload, dict):
        raise ModelInputError("Input harus berupa objek/dict.")

    kurang = [f for f in fitur if f not in payload]
    if kurang:
        raise ModelInputError(f"Field wajib belum lengkap: {kurang}")

    bersih: dict[str, Any] = {}
    try:
        bersih["Provinsi"] = str(payload["Provinsi"]).strip().title()
        bersih["Tahun"] = int(payload["Tahun"])
        bersih["Luas Panen"] = float(payload["Luas Panen"])
        bersih["Curah hujan"] = float(payload["Curah hujan"])
        bersih["Kelembapan"] = float(payload["Kelembapan"])
        bersih["Suhu rata-rata"] = float(payload["Suhu rata-rata"])
    except (TypeError, ValueError) as exc:
        raise ModelInputError(f"Nilai input tidak dapat dikonversi ke angka: {exc}") from exc

    provinsi_valid = meta["provinsi_tersedia"]
    if bersih["Provinsi"] not in provinsi_valid:
        raise ModelInputError(
            f"Provinsi '{payload['Provinsi']}' tidak dikenal. Pilihan: {provinsi_valid}"
        )

    if bersih["Tahun"] <= 0:
        raise ModelInputError("Tahun harus > 0.")
    if bersih["Luas Panen"] <= 0:
        raise ModelInputError("Luas Panen harus > 0.")
    if bersih["Curah hujan"] < 0:
        raise ModelInputError("Curah hujan tidak boleh negatif.")
    if not (0 <= bersih["Kelembapan"] <= 100):
        raise ModelInputError("Kelembapan harus dalam rentang 0-100 (%).")
    if not (-10 <= bersih["Suhu rata-rata"] <= 50):
        raise ModelInputError("Suhu rata-rata harus dalam rentang -10 sampai 50 (°C).")

    return bersih


def predict(payload: dict) -> dict:
    """
    Prediksi produksi padi untuk satu observasi.

    Mengembalikan dict berisi prediksi (ton), versi juta ton, dan catatan
    bila input berada di luar rentang data latih (ekstrapolasi).
    """
    bersih = _validasi(payload)
    meta = load_metadata()
    model = load_model()

    frame = pd.DataFrame([bersih])[meta["features"]]
    nilai = float(model.predict(frame)[0])
    nilai = max(nilai, 0.0)  # produksi tidak mungkin negatif

    tahun_min, tahun_max = meta["rentang_tahun_data"]
    di_luar_rentang = not (tahun_min <= bersih["Tahun"] <= tahun_max)

    return {
        "prediksi_ton": round(nilai, 2),
        "prediksi_juta_ton": round(nilai / 1_000_000, 3),
        "input": bersih,
        "model_versi": meta["versi"],
        "catatan": (
            f"Prediksi ekstrapolasi: tahun {bersih['Tahun']} di luar rentang data latih "
            f"{tahun_min}-{tahun_max}; akurasi tidak dijamin."
            if di_luar_rentang
            else "Prediksi berada dalam rentang data latih."
        ),
    }


def predict_batch(daftar: list[dict]) -> list[dict]:
    """Prediksi banyak observasi sekaligus."""
    return [predict(item) for item in daftar]


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Prediksi produksi padi (ton).")
    parser.add_argument("--provinsi", required=True)
    parser.add_argument("--tahun", type=int, required=True)
    parser.add_argument("--luas-panen", type=float, required=True, dest="luas_panen")
    parser.add_argument("--curah-hujan", type=float, required=True, dest="curah_hujan")
    parser.add_argument("--kelembapan", type=float, required=True)
    parser.add_argument("--suhu", type=float, required=True, dest="suhu")
    args = parser.parse_args()

    hasil = predict({
        "Provinsi": args.provinsi,
        "Tahun": args.tahun,
        "Luas Panen": args.luas_panen,
        "Curah hujan": args.curah_hujan,
        "Kelembapan": args.kelembapan,
        "Suhu rata-rata": args.suhu,
    })
    print(json.dumps(hasil, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
