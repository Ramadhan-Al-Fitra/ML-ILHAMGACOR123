/* ============================================================
   Frontend - Prediksi Produksi Padi
   Berkomunikasi dengan API FastAPI: /metadata, /predict, /predict/batch
   ============================================================ */

const rupiahLike = new Intl.NumberFormat("id-ID", { maximumFractionDigits: 0 });
const desimal = new Intl.NumberFormat("id-ID", { maximumFractionDigits: 3 });

const el = (id) => document.getElementById(id);
const SAMPLE_BATCH = [
  { Provinsi: "Aceh", Tahun: 2019, "Luas Panen": 300000, "Curah hujan": 1700, Kelembapan: 82, "Suhu rata-rata": 26.5 },
  { Provinsi: "Lampung", Tahun: 2019, "Luas Panen": 320000, "Curah hujan": 2000, Kelembapan: 84, "Suhu rata-rata": 27.0 },
  { Provinsi: "Riau", Tahun: 2019, "Luas Panen": 100000, "Curah hujan": 1800, Kelembapan: 83, "Suhu rata-rata": 26.8 },
];

function tampilkanError(pesan) {
  const box = el("pesan-error");
  box.textContent = pesan;
  box.classList.remove("hidden");
}

function sembunyikanError() {
  el("pesan-error").classList.add("hidden");
}

function formatTon(nilai) {
  return rupiahLike.format(Math.round(nilai));
}

/* ------------------------------------------------------------ metadata */
async function muatMetadata() {
  try {
    const res = await fetch("/metadata");
    if (!res.ok) throw new Error("Metadata tidak tersedia (HTTP " + res.status + ")");
    const meta = await res.json();

    // Dropdown provinsi
    const select = el("provinsi");
    select.innerHTML = "";
    for (const prov of meta.provinsi_tersedia) {
      const opt = document.createElement("option");
      opt.value = prov;
      opt.textContent = prov;
      select.appendChild(opt);
    }

    el("model-versi").textContent = "versi " + meta.versi;

    // Statistik hero
    el("stat-r2").textContent = desimal.format(meta.metrik_test.R2);
    el("stat-mae").textContent = formatTon(meta.metrik_test.MAE) + " ton";
    el("stat-rmse").textContent = formatTon(meta.metrik_test.RMSE) + " ton";

    // Tabel metrik
    const tbody = el("tabel-metrik").querySelector("tbody");
    const baris = [
      ["MAE (ton)", meta.metrik_baseline.MAE, meta.metrik_test.MAE, true],
      ["RMSE (ton)", meta.metrik_baseline.RMSE, meta.metrik_test.RMSE, true],
      ["R²", meta.metrik_baseline.R2, meta.metrik_test.R2, false],
    ];
    tbody.innerHTML = baris
      .map(([label, base, model, pakaiTon]) => {
        const fmt = pakaiTon ? (v) => formatTon(v) : (v) => desimal.format(v);
        return `<tr><td>${label}</td><td>${fmt(base)}</td><td><strong>${fmt(model)}</strong></td></tr>`;
      })
      .join("");

    // Info CV
    if (meta.cross_validation) {
      const cv = meta.cross_validation;
      el("info-cv").textContent =
        `Cross-validation KFold(5): MAE ${formatTon(cv.mae_rata_rata)} ± ${formatTon(cv.mae_std)} ton · ` +
        `R² ${desimal.format(cv.r2_rata_rata)} ± ${desimal.format(cv.r2_std)}`;
    }
  } catch (err) {
    tampilkanError("Gagal memuat metadata model: " + err.message);
  }
}

/* ------------------------------------------------------------ prediksi */
async function kirimPrediksi(event) {
  event.preventDefault();
  sembunyikanError();

  const inputNumerik = [
    ["Tahun", "tahun"],
    ["Luas Panen", "luas-panen"],
    ["Curah hujan", "curah-hujan"],
    ["Kelembapan", "kelembapan"],
    ["Suhu rata-rata", "suhu"],
  ];

  const payload = { Provinsi: el("provinsi").value };
  if (!payload.Provinsi) {
    tampilkanError("Pilih provinsi terlebih dahulu.");
    return;
  }

  for (const [namaField, inputId] of inputNumerik) {
    const raw = el(inputId).value.trim();
    if (raw === "") {
      tampilkanError(`Nilai untuk "${namaField}" wajib diisi.`);
      return;
    }
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      tampilkanError(`Nilai untuk "${namaField}" tidak valid.`);
      return;
    }
    payload[namaField] = num;
  }

  const tombol = el("tombol-prediksi");
  tombol.disabled = true;
  tombol.textContent = "Menghitung…";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      const pesan = data.detail
        ? typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail)
        : "Terjadi kesalahan pada server.";
      throw new Error(pesan);
    }

    tampilkanHasil(data);
  } catch (err) {
    tampilkanError(err.message);
  } finally {
    tombol.disabled = false;
    tombol.textContent = "Prediksi";
  }
}

function tampilkanHasil(data) {
  el("hasil-utama").textContent = formatTon(data.prediksi_ton);
  el("hasil-unit").textContent = `ton (± ${desimal.format(data.prediksi_juta_ton)} juta ton)`;
  el("json-hasil").textContent = JSON.stringify(data, null, 2);

  const badge = el("status-ekstrapolasi");
  const ekstrapolasi = /ekstrapolasi/i.test(data.catatan);
  badge.textContent = ekstrapolasi ? "⚠ Ekstrapolasi" : "✓ Dalam rentang data latih";
  badge.className = "status-badge " + (ekstrapolasi ? "warn" : "ok");
  el("catatan-hasil").textContent = data.catatan;
}

/* ------------------------------------------------------------ batch */
async function jalankanBatch() {
  const box = el("pesan-error-batch");
  box.classList.add("hidden");
  const tombol = el("tombol-batch");
  tombol.disabled = true;
  tombol.textContent = "Memproses…";

  try {
    const res = await fetch("/predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(SAMPLE_BATCH),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal memproses batch.");

    const tabel = el("tabel-batch");
    const tbody = tabel.querySelector("tbody");
    tbody.innerHTML = data
      .map(
        (item) => `<tr>
          <td>${item.input.Provinsi}</td>
          <td>${item.input.Tahun}</td>
          <td>${formatTon(item.input["Luas Panen"])}</td>
          <td><strong>${formatTon(item.prediksi_ton)}</strong></td>
        </tr>`
      )
      .join("");
    tabel.classList.remove("hidden");
  } catch (err) {
    box.textContent = err.message;
    box.classList.remove("hidden");
  } finally {
    tombol.disabled = false;
    tombol.textContent = "Jalankan Prediksi Batch (3 contoh)";
  }
}

/* ------------------------------------------------------------ init */
document.addEventListener("DOMContentLoaded", () => {
  muatMetadata();
  el("form-prediksi").addEventListener("submit", kirimPrediksi);
  el("form-prediksi").addEventListener("reset", sembunyikanError);
  el("tombol-batch").addEventListener("click", jalankanBatch);
});
