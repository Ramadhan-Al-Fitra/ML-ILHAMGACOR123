# -*- coding: utf-8 -*-
"""
app.py
======
Web API + antarmuka HTML untuk model prediksi produksi padi.

Jalankan:
    uvicorn app:app --reload
    # atau
    python app.py

Buka:
    http://127.0.0.1:8000          -> halaman web
    http://127.0.0.1:8000/docs     -> dokumentasi API (Swagger)
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field

import predict as predictor

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("padi-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Muat model & metadata sekali saat server start."""
    try:
        predictor.load_model()
        predictor.load_metadata()
        log.info("Model dan metadata berhasil dimuat.")
    except Exception as exc:  # pragma: no cover - hanya saat file hilang
        log.error("Gagal memuat model: %s", exc)
    yield
    log.info("Server berhenti.")


app = FastAPI(
    title="API Prediksi Produksi Padi Sumatera",
    description=(
        "Regresi linier untuk memprediksi produksi padi (ton) berdasarkan provinsi, "
        "tahun, luas panen, curah hujan, kelembapan, dan suhu rata-rata. "
        "Hasil bersifat asosiatif, bukan kausal."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# --------------------------------------------------------------------------- skema
class InputPadi(BaseModel):
    """Satu observasi input untuk prediksi."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "Provinsi": "Aceh",
                "Tahun": 2021,
                "Luas Panen": 350000,
                "Curah hujan": 1600,
                "Kelembapan": 82,
                "Suhu rata-rata": 26.5,
            }
        },
    )

    provinsi: str = Field(..., alias="Provinsi", description="Nama provinsi di Sumatera")
    tahun: int = Field(..., alias="Tahun", description="Tahun prediksi (data latih 1993-2020)")
    luas_panen: float = Field(..., alias="Luas Panen", description="Luas panen (ha)")
    curah_hujan: float = Field(..., alias="Curah hujan", description="Curah hujan (mm)")
    kelembapan: float = Field(..., alias="Kelembapan", description="Kelembapan (%)")
    suhu_rata_rata: float = Field(..., alias="Suhu rata-rata", description="Suhu rata-rata (derajat C)")

    def ke_dict(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True)


class HasilPrediksi(BaseModel):
    prediksi_ton: float
    prediksi_juta_ton: float
    input: dict[str, Any]
    model_versi: str
    catatan: str


# --------------------------------------------------------------------------- halaman
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def halaman_utama(request: Request):
    """Halaman web antarmuka prediksi."""
    return templates.TemplateResponse(request, "index.html", {"judul": "Prediksi Produksi Padi"})


# --------------------------------------------------------------------------- api
@app.get("/health", tags=["Sistem"], summary="Status server & model")
def health() -> dict:
    try:
        meta = predictor.load_metadata()
        predictor.load_model()
        return {
            "status": "ok",
            "model": meta["nama_model"],
            "versi": meta["versi"],
            "metrik_test": meta["metrik_test"],
        }
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


@app.get("/metadata", tags=["Sistem"], summary="Kontrak input & metrik model")
def metadata() -> dict:
    try:
        return predictor.load_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=HasilPrediksi, tags=["Prediksi"], summary="Prediksi satu observasi")
def prediksi_satu(data: InputPadi) -> dict:
    try:
        return predictor.predict(data.ke_dict())
    except predictor.ModelInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/predict/batch",
    response_model=list[HasilPrediksi],
    tags=["Prediksi"],
    summary="Prediksi banyak observasi sekaligus",
)
def prediksi_batch(daftar: list[InputPadi]) -> list[dict]:
    if not daftar:
        raise HTTPException(status_code=400, detail="Daftar input kosong.")
    if len(daftar) > 500:
        raise HTTPException(status_code=400, detail="Maksimal 500 observasi per permintaan.")
    try:
        return predictor.predict_batch([item.ke_dict() for item in daftar])
    except predictor.ModelInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
