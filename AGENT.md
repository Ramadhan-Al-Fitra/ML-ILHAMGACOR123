# AGENT.md — Panduan untuk AI/Agent

Dokumen ini menjelaskan struktur project, konvensi, dan jebakan yang sudah diketahui agar agent berikutnya dapat melanjutkan pekerjaan tanpa merusak reproducible hasil.

---

## 1. Tujuan Project

Membangun model **regresi linier** untuk memprediksi **produksi padi (ton)** di 8 provinsi Sumatera (1993–2020), mengemasnya sebagai artefak `.joblib`, lalu menyajikannya melalui **API FastAPI + antarmuka HTML** yang siap dipakai/di-deploy.

Bukan klasifikasi, bukan clustering. Target = `Produksi` (kontinu).

---

## 2. Peta File

| File | Peran | Jangan diubah sembarangan |
|---|---|---|
| `Data_Tanaman_Padi_Sumatera_Rapi.csv` | dataset sumber (224 baris) | Ya — semua hasil bergantung pada file ini |
| `model_prediksi_padi.ipynb` | notebook utama (Bab 8 & 11) | Ya — dieksekusi `Run All`, tanpa error |
| `train_model.py` | training ulang → `.joblib` + `.json` | Ya |
| `predict.py` | loader + validasi + prediksi (inti bisnis) | Ya |
| `app.py` | FastAPI: halaman web + endpoint API | Ya |
| `templates/index.html` | antarmuka web (Jinja2) | Boleh diperbarui (jaga kontrak field) |
| `static/style.css` | tema tampilan | Boleh diperbarui |
| `static/app.js` | fetch ke API, render hasil, dropdown provinsi | Ya — jaga nama field JSON |
| `model_padi.joblib` | artefak model (dihasilkan) | Jangan diedit manual |
| `model_metadata.json` | kontrak input/output + metrik | Skema harus sinkron dengan `predict.py` |
| `README.md` | dokumentasi manusia | Boleh diperbarui |
| `AGENT.md` | dokumen ini | Boleh diperbarui |

---

## 3. Arsitektur & Alur Data

```
Browser (templates/index.html + static/app.js)
   │  fetch GET /metadata          → isi dropdown provinsi & tabel metrik
   │  fetch POST /predict          → 1 observasi
   │  fetch POST /predict/batch    → banyak observasi
   ▼
app.py (FastAPI, validasi Pydantic, error 400)
   ▼
predict.py (load_model → validasi → model.predict → dict hasil)
   ▼
model_padi.joblib  (Pipeline: ColumnTransformer + LinearRegression)
```

- Model dimuat **sekali saat startup** (fungsi `load_model()` memakai `lru_cache`).
- `app.py` **tidak** menduplikasi logika model — semua prediksi lewat `predict.py`.
- Daftar provinsi & metrik di UI **selalu** diambil dari `/metadata`, bukan hardcode.

---

## 4. Konvensi Wajib

1. **Seed = 42** di semua langkah acak (`train_test_split`, `KFold`).
2. **Split**: `test_size=0.20`, `random_state=42`, tanpa stratify (regresi).
3. **Urutan fitur**: `["Provinsi", "Tahun", "Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]`.
4. **Preprocessing**:
   - Numerik → `SimpleImputer(median)` + `StandardScaler`.
   - Kategorikal (`Provinsi`) → `SimpleImputer(most_frequent)` + `OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)`.
   - `ColumnTransformer(sparse_threshold=0)` agar output padat.
5. **Fit hanya pada train** (Pipeline menjamin).
6. **Metrik**: MAE, MSE, RMSE, R² + baseline `DummyRegressor(strategy='mean')`.
7. **CV**: `KFold(n_splits=5, shuffle=True, random_state=42)`, `scoring='neg_mean_absolute_error'` (+ `r2`).
8. **Koefisien**: `β_asli = β_standar / scale`; intercept dikoreksi mean/scale.
9. **Nama field JSON**: peka spasi & huruf besar — `"Luas Panen"`, `"Curah hujan"`, `"Suhu rata-rata"`.

---

## 5. Alur Kerja

```
Data CSV
  └─ train_model.py ──► model_padi.joblib + model_metadata.json
        │                        │
        └─ notebook (edukasi)    ├─ predict.py ──► CLI / modul
                                 └─ app.py ──► web + API (/predict, /predict/batch)
```

**Setelah mengubah data / fitur / model:**
1. `python train_model.py`
2. **Restart server** (`python app.py`) — karena model di-cache di memori.
3. Uji `GET /health` dan `POST /predict`.
4. Rekam ulang notebook:
   `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 model_prediksi_padi.ipynb` (dari folder `Kelompok`).
5. Pastikan metrik di `model_metadata.json`, README, web (`/metadata`), dan notebook **konsisten**.

---

## 6. Baseline Angka Acuan

| Metrik | Nilai |
|---|---|
| Test MAE | 229.035,40 ton |
| Test RMSE | 300.596,55 ton |
| Test R² | 0,8978 |
| CV MAE | 248.585 ± 12.353 ton |
| CV R² | 0,882 ± 0,020 |
| Baseline MAE | 802.560,73 ton |
| Baseline R² | −0,0675 |
| 3-fitur R² | 0,8679 |

Jika berubah jauh, cek dataset, urutan fitur, atau parameter preprocessing.

---

## 7. Jebakan yang Sudah Diketahui

1. **One-hot tanpa `drop='first'`** → multikolinearitas sempurna dengan intercept; solusi OLS tidak unik. Sudah diperbaiki.
2. **Output sparse** membuat solver LinearRegression berbeda → hasil tidak stabil. Gunakan `sparse_output=False` + `sparse_threshold=0`.
3. **Jangan hapus `Luas Panen`** — korelasi 0,906 dengan target.
4. **Model di-cache** saat startup → wajib restart server setelah retrain.
5. **Nama kolom berspasi** harus persis di body JSON (`"Suhu rata-rata"`).
6. **Jangan hardcode** provinsi/metrik di JS — gunakan `/metadata`.
7. **Ekstrapolasi**: model valid 1993–2020; API menandai tahun di luar rentang.
8. **Encoding terminal Windows**: set `$env:PYTHONIOENCODING="utf-8"` untuk teks Indonesia.
9. **CORS**: saat ini `allow_origins=["*"]` untuk kemudahan demo; batasi sebelum produksi.
10. **`--reload`** hanya untuk development, jangan dipakai di produksi.

---

## 8. Checklist Sebelum Deploy

- [ ] `python train_model.py` berjalan tanpa error.
- [ ] `model_padi.joblib` & `model_metadata.json` baru terbentuk.
- [ ] Server start: `python app.py` tanpa traceback.
- [ ] `GET /health` → `status: ok`.
- [ ] `GET /` menampilkan halaman + dropdown provinsi terisi.
- [ ] `POST /predict` valid → 200, nilai konsisten dengan CLI.
- [ ] `POST /predict` provinsi asing → 400 dengan pesan jelas.
- [ ] `POST /predict/batch` → daftar hasil sesuai panjang input.
- [ ] Notebook `Run All` tanpa error.
- [ ] Metrik README/metadata/notebook/UI sama.
- [ ] Batasan model (asosiasi ≠ kausal, ekstrapolasi) tercantum di UI/dokumentasi.

---

## 9. Ide Pengembangan

- Bandingkan `Ridge`/`Lasso` + eksperimen `alpha` (Bab 12).
- Tambah fitur eksternal (pupuk, irigasi, harga gabah).
- Riwayat prediksi (database) + autentikasi sederhana.
- Unit test endpoint dengan `fastapi.testclient.TestClient` + pytest.
- Validasi skema input dengan `pydantic` (sudah dipakai) & rate limiting.
- Deploy ke Render/Railway/VPS; batasi CORS dan tambahkan HTTPS.
