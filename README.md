# Model AI Prediksi Produksi Tanaman Padi

Model regresi linier untuk memprediksi **produksi padi (ton)** di 8 provinsi Sumatera berdasarkan luas panen, tahun, dan kondisi iklim. Dilengkapi **API FastAPI + antarmuka web**, sehingga model `.joblib` dapat langsung dipakai sebagai backend website.

---

## 1. Ringkasan

| Item | Keterangan |
|---|---|
| Jenis masalah | Regresi (target kontinu) |
| Algoritma | `LinearRegression` di dalam `Pipeline` |
| Preprocessing | `SimpleImputer` + `StandardScaler` (numerik), `OneHotEncoder(drop='first')` (provinsi) |
| Dataset | 224 baris: 8 provinsi × 28 tahun (1993–2020), 0 missing value |
| Target | `Produksi` (ton) |
| Random seed | `42` (deterministik) |
| Evaluasi | MAE / MSE / RMSE / R² + baseline `DummyRegressor` + `KFold(5)` CV |
| Web | FastAPI + Jinja2/HTML + JavaScript (fetch API) |

---

## 2. Struktur Folder

```
Kelompok/
├── Data_Tanaman_Padi_Sumatera_Rapi.csv   # dataset (sumber)
├── model_prediksi_padi.ipynb             # notebook lengkap (Bab 8 & 11 jobsheet)
├── train_model.py                        # script training ulang -> artefak model
├── predict.py                            # modul prediksi + CLI (dipakai backend)
├── app.py                                # aplikasi FastAPI (web + API)
├── templates/
│   └── index.html                        # halaman antarmuka web
├── static/
│   ├── style.css                         # tema & tata letak
│   └── app.js                            # logika form, fetch API, render hasil
├── model_padi.joblib                     # artefak model (dihasilkan train_model.py)
├── model_metadata.json                   # kontrak input/output + metrik
├── actual_vs_predicted.png               # plot evaluasi
├── residual_plot.png                     # plot residual
├── koefisien_padi.png                    # plot koefisien
├── README.md                             # dokumen ini
└── AGENT.md                              # panduan untuk AI/agent
```

---

## 3. Instalasi

Gunakan virtual environment yang sudah tersedia:

```powershell
D:\semester 5\Machine Learning\_venv_ml\Scripts\activate
```

Dependensi: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`, `fastapi`, `uvicorn`, `jinja2`.
Jika `fastapi`/`uvicorn` belum ada:

```powershell
pip install fastapi uvicorn
```

---

## 4. Cara Menjalankan

### a. Training ulang model

```powershell
python train_model.py
```

Perintah ini menulis ulang `model_padi.joblib` dan `model_metadata.json`.

### b. Menjalankan web (FastAPI)

```powershell
python app.py
# atau
uvicorn app:app --reload
```

Lalu buka:

| URL | Kegunaan |
|---|---|
| http://127.0.0.1:8000 | Halaman web prediksi |
| http://127.0.0.1:8000/docs | Swagger UI (dokumentasi interaktif) |
| http://127.0.0.1:8000/health | Status server & model |
| http://127.0.0.1:8000/metadata | Kontrak input & metrik model |

### c. Prediksi dari terminal

```powershell
python predict.py --provinsi Aceh --tahun 2021 --luas-panen 350000 `
    --curah-hujan 1600 --kelembapan 82 --suhu 26.5
```

---

## 5. Antarmuka Web

Halaman web (`GET /`) menyediakan:

- **Form prediksi**: dropdown Provinsi (otomatis dari `/metadata`), input Tahun, Luas Panen, Curah hujan, Kelembapan, Suhu.
- **Kartu hasil**: prediksi dalam ton dan juta ton, badge hijau (*dalam rentang*) atau oranye (*ekstrapolasi*).
- **Tabel performa model**: MAE, RMSE, R² — baseline vs regresi linier, plus info cross-validation.
- **Demo prediksi batch** (3 contoh) yang memanggil `/predict/batch`.
- **Dokumentasi endpoint** dengan contoh JSON request.
- Validasi input & pesan error ditampilkan langsung di halaman.

---

## 6. Dokumentasi API

### Endpoint

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/` | — | Halaman HTML |
| GET | `/health` | — | `{status, model, versi, metrik_test}` |
| GET | `/metadata` | — | Kontrak input, daftar provinsi, metrik |
| POST | `/predict` | 1 objek | `HasilPrediksi` |
| POST | `/predict/batch` | array objek (maks. 500) | array `HasilPrediksi` |
| GET | `/docs` | — | Swagger UI |

### Contoh `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Provinsi":"Aceh","Tahun":2021,"Luas Panen":350000,"Curah hujan":1600,"Kelembapan":82,"Suhu rata-rata":26.5}'
```

Respons:

```json
{
  "prediksi_ton": 2156158.64,
  "prediksi_juta_ton": 2.156,
  "input": { "Provinsi": "Aceh", "Tahun": 2021, "...": "..." },
  "model_versi": "1.0.0",
  "catatan": "Prediksi ekstrapolasi: tahun 2021 di luar rentang data latih 1993-2020; akurasi tidak dijamin."
}
```

### Contoh `POST /predict/batch`

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[{"Provinsi":"Aceh","Tahun":2019,"Luas Panen":300000,"Curah hujan":1700,"Kelembapan":82,"Suhu rata-rata":26.5},{"Provinsi":"Lampung","Tahun":2019,"Luas Panen":320000,"Curah hujan":2000,"Kelembapan":84,"Suhu rata-rata":27.0}]'
```

### Kode status

| Status | Arti |
|---|---|
| 200 | Berhasil |
| 400 | Input tidak valid (provinsi asing, nilai negatif, dsb.) |
| 422 | Tipe/format body tidak sesuai skema |
| 503 | Model/metadata belum tersedia (jalankan `train_model.py`) |

---

## 7. Kontrak Input / Output

**Input (JSON body):**

| Field | Tipe | Wajib | Contoh |
|---|---|---|---|
| `Provinsi` | string | ✅ | `"Aceh"` |
| `Tahun` | integer | ✅ | `2021` |
| `Luas Panen` | number (ha) | ✅ | `350000` |
| `Curah hujan` | number (mm) | ✅ | `1600` |
| `Kelembapan` | number (%) | ✅ | `82` |
| `Suhu rata-rata` | number (°C) | ✅ | `26.5` |

**Provinsi yang tersedia:** `Aceh`, `Bengkulu`, `Jambi`, `Lampung`, `Riau`, `Sumatera Barat`, `Sumatera Selatan`, `Sumatera Utara`.

**Pemakaian sebagai modul Python:**

```python
from predict import load_model, predict, predict_batch, ModelInputError

model = load_model()  # sekali saat startup

hasil = predict({
    "Provinsi": "Aceh",
    "Tahun": 2021,
    "Luas Panen": 350000,
    "Curah hujan": 1600,
    "Kelembapan": 82,
    "Suhu rata-rata": 26.5,
})
print(hasil["prediksi_ton"])
```

---

## 8. Hasil Evaluasi

| Metrik | Baseline (`DummyRegressor` mean) | Regresi Linier |
|---|---|---|
| MAE | 802.560,73 ton | **229.035,40 ton** |
| MSE | 943.792.121.294,89 | 90.358.283.238,02 |
| RMSE | 971.489,64 ton | **300.596,55 ton** |
| R² | −0,0675 | **0,8978** |

**Cross-validation (KFold 5, shuffle, seed 42):** MAE **248.585 ± 12.353 ton**, R² **0,882 ± 0,020**.

**Eksperimen 3 fitur** (`Luas Panen`, `Curah hujan`, `Suhu rata-rata`): R² 0,868; MAE 241.711 ton.

---

## 9. Interpretasi Utama

Dengan fitur lain dianggap tetap (asosiasi, bukan kausalitas):

- **Luas Panen**: +2,64 ton per hektare → prediktor dominan.
- **Curah hujan**: +100,86 ton per mm.
- **Suhu rata-rata**: −36.352 ton per °C.
- **Kelembapan**: +4.615,81 ton per %.
- **Tahun**: +32.177 ton per tahun.
- **Provinsi** (relatif terhadap Aceh): Sumatera Utara +684.680 ton, Lampung +329.909 ton, Riau −731.417 ton.

---

## 10. Keterbatasan

1. Hanya 8 provinsi Sumatera, tahun 1993–2020; prediksi di luar rentang = ekstrapolasi.
2. Koefisien bersifat asosiatif, **bukan kausal**.
3. Indikasi heteroskedastisitas dan beberapa error ekstrem.
4. Multikolinearitas tren antara `Tahun` dan `Luas Panen`.
5. Model linier tidak menangkap interaksi non-linier.

---

## 11. Referensi

- James, G., et al. (2023). *An Introduction to Statistical Learning: With Applications in Python*. Springer.
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.
- Scikit-learn Developers. (2026). *Scikit-learn User Guide: Linear Models and regression metrics*.
- Jobsheet Praktikum Machine Learning RPL3504 — Bab 8 (Regresi Linier) dan Bab 11 (Evaluasi dan Validasi Model).
