# Aplikasi Streamlit: Klasifikasi Kelayakan Air Minum (CRISP-DM)
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kelayakan Air Minum", layout="wide")

# File model berada di folder yang sama dengan app.py
FILE_MODEL = Path(__file__).parent / "model_kelayakan_air.json"

FITUR = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
         "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

# label, satuan, nilai awal (median data latih), step, batas maksimum input
INFO = {
    "ph": ("pH", "skala 0 sampai 14", 7.04, 0.1, 14.0),
    "Hardness": ("Hardness (kesadahan)", "mg/L", 196.93, 1.0, 500.0),
    "Solids": ("Solids (padatan terlarut)", "ppm", 20866.34, 100.0, 100000.0),
    "Chloramines": ("Chloramines (kloramin)", "ppm", 7.12, 0.1, 20.0),
    "Sulfate": ("Sulfate (sulfat)", "mg/L", 333.07, 1.0, 800.0),
    "Conductivity": ("Conductivity (daya hantar listrik)", "uS/cm", 424.94, 1.0, 1500.0),
    "Organic_carbon": ("Organic_carbon (karbon organik)", "ppm", 14.22, 0.1, 50.0),
    "Trihalomethanes": ("Trihalomethanes", "ug/L", 66.57, 1.0, 300.0),
    "Turbidity": ("Turbidity (kekeruhan)", "NTU", 3.97, 0.1, 20.0),
}

# Rentang nilai data latih (dari statistik deskriptif pada notebook)
RENTANG = {
    "ph": (0.0, 14.0), "Hardness": (47.432, 323.124), "Solids": (320.94, 61227.2),
    "Chloramines": (0.352, 13.127), "Sulfate": (129.0, 481.03),
    "Conductivity": (181.48, 753.34), "Organic_carbon": (2.2, 28.3),
    "Trihalomethanes": (0.738, 124.0), "Turbidity": (1.45, 6.739),
}

# Contoh data (sama dengan simulasi pada notebook). None = parameter tidak terukur
CONTOH = {
    "Isi manual": None,
    "Sampel A (nilai mendekati rata-rata)": {
        "ph": 7.1, "Hardness": 195.0, "Solids": 21000.0, "Chloramines": 7.1, "Sulfate": 333.0,
        "Conductivity": 425.0, "Organic_carbon": 14.3, "Trihalomethanes": 66.0, "Turbidity": 3.9},
    "Sampel B (pH rendah dan keruh)": {
        "ph": 4.8, "Hardness": 150.0, "Solids": 35000.0, "Chloramines": 9.5, "Sulfate": 380.0,
        "Conductivity": 520.0, "Organic_carbon": 18.0, "Trihalomethanes": 95.0, "Turbidity": 6.5},
    "Sampel C (sulfat dan trihalometana tidak terukur)": {
        "ph": 7.4, "Hardness": 210.0, "Solids": 18000.0, "Chloramines": 6.5, "Sulfate": None,
        "Conductivity": 380.0, "Organic_carbon": 12.0, "Trihalomethanes": None, "Turbidity": 3.2},
}


class ModelPohon:
    """Decision Tree yang dibaca dari file JSON, tanpa membutuhkan scikit-learn."""

    def __init__(self, paket):
        self.feature_names_in_ = list(paket["fitur"])
        self.median = np.array(paket["median"], dtype=float)
        self.kiri = np.array(paket["children_left"])
        self.kanan = np.array(paket["children_right"])
        self.fitur = np.array(paket["feature"])
        self.ambang = np.array(paket["threshold"], dtype=float)
        nilai = np.array(paket["value"], dtype=float)
        self.proba = nilai / nilai.sum(axis=1, keepdims=True)

    def predict_proba(self, df):
        X = df[self.feature_names_in_].to_numpy(dtype=float)
        X = np.where(np.isnan(X), self.median, X).astype(np.float32)  # isi data kosong dengan median
        hasil = np.zeros((len(X), self.proba.shape[1]))
        for i, x in enumerate(X):
            node = 0
            while self.kiri[node] != -1:
                node = self.kiri[node] if x[self.fitur[node]] <= self.ambang[node] else self.kanan[node]
            hasil[i] = self.proba[node]
        return hasil


@st.cache_resource
def load_model():
    with open(FILE_MODEL) as f:
        paket = json.load(f)
    return ModelPohon(paket), []


def terapkan_contoh():
    """Mengisi form dengan contoh data yang dipilih."""
    nilai = CONTOH[st.session_state["pilihan_contoh"]]
    if nilai is None:
        return
    for f in FITUR:
        st.session_state[f"na_{f}"] = nilai[f] is None
        st.session_state[f"in_{f}"] = INFO[f][2] if nilai[f] is None else float(nilai[f])


def rekomendasi(data, label, peluang):
    """Rekomendasi sederhana berdasarkan hasil prediksi, pH, dan kekeruhan."""
    saran = []
    if label == "TIDAK LAYAK MINUM":
        saran.append("Jangan dikonsumsi langsung sebelum ada konfirmasi uji laboratorium.")
        saran.append("Lakukan pengujian laboratorium lengkap, termasuk parameter mikrobiologi yang tidak ada pada dataset.")
        saran.append("Telusuri kemungkinan sumber pencemar di sekitar sumber air.")
        saran.append("Jika air harus dipakai sementara, lakukan penyaringan dan disinfeksi, lalu uji ulang.")
    elif peluang >= 0.7:
        saran.append("Peluang layak minum tinggi. Tetap lakukan pemantauan kualitas secara berkala.")
    else:
        saran.append("Prediksi layak tetapi peluangnya belum tinggi. Lakukan uji laboratorium konfirmasi sebelum dikonsumsi.")
    ph, turb = data["ph"], data["Turbidity"]
    if not pd.isna(ph) and (ph < 6.5 or ph > 8.5):
        saran.append("Nilai pH berada di luar kisaran umum 6,5 sampai 8,5. Periksa penyebabnya.")
    if not pd.isna(turb) and turb > 5:
        saran.append("Kekeruhan di atas 5 NTU tergolong tinggi. Lakukan penyaringan atau pengendapan sebelum disinfeksi.")
    return saran


# --- MEMUAT MODEL ---
try:
    model, peringatan_versi = load_model()
except Exception as e:
    st.title("Klasifikasi Kelayakan Air Minum")
    st.error(f"Model gagal dimuat: {e}")
    st.write("Pastikan file model_kelayakan_air.json berada di folder yang sama dengan app.py di repositori.")
    st.stop()

FITUR_MODEL = list(getattr(model, "feature_names_in_", FITUR))
for f in FITUR:
    st.session_state.setdefault(f"in_{f}", float(INFO[f][2]))
    st.session_state.setdefault(f"na_{f}", False)

# --- SIDEBAR ---
with st.sidebar:
    st.header("Pengaturan")
    threshold = st.slider("Threshold peluang layak minum", 0.10, 0.90, 0.50, 0.05,
                          help="Sampel dinyatakan layak jika peluangnya sama dengan atau di atas nilai ini. "
                               "Naikkan agar model lebih berhati-hati menyatakan air layak.")
    st.caption("Nilai 0,5 sama dengan yang dipakai pada evaluasi di notebook.")
    for p in peringatan_versi:
        st.warning("Peringatan versi library: " + p[:300])

# --- UI STREAMLIT ---
st.title("Klasifikasi Kelayakan Air Minum")
st.write("Prediksi kelayakan air minum dengan Decision Tree berdasarkan sembilan parameter kualitas air "
         "(CRISP-DM, Kelompok 1).")
st.info("Aplikasi ini adalah alat skrining awal, bukan pengganti uji laboratorium. "
        "Model tidak memuat parameter mikrobiologi seperti bakteri koliform.")

st.selectbox("Contoh data (opsional)", list(CONTOH.keys()), key="pilihan_contoh", on_change=terapkan_contoh)

with st.form("form_prediksi"):
    kolom = st.columns(3)
    for i, f in enumerate(FITUR):
        label_f, satuan, _, step, maks = INFO[f]
        with kolom[i % 3]:
            st.number_input(f"{label_f} ({satuan})", min_value=0.0, max_value=maks,
                            step=step, format="%.3f", key=f"in_{f}")
            st.checkbox("Parameter tidak terukur", key=f"na_{f}",
                        help="Jika dicentang, nilai dianggap kosong dan diisi median data latih.")
    kirim = st.form_submit_button("Prediksi")

if kirim:
    st.session_state["data_terakhir"] = {
        f: (np.nan if st.session_state[f"na_{f}"] else float(st.session_state[f"in_{f}"])) for f in FITUR}

data = st.session_state.get("data_terakhir")
if data is not None:
    baris = pd.DataFrame([data])[FITUR_MODEL].astype(float)
    peluang = float(model.predict_proba(baris)[:, 1][0])
    label = "LAYAK MINUM" if peluang >= threshold else "TIDAK LAYAK MINUM"

    st.subheader("Hasil prediksi")
    k1, k2, k3 = st.columns(3)
    k1.metric("Peluang layak minum", f"{peluang * 100:.1f} persen")
    k2.metric("Hasil prediksi", label)
    k3.metric("Threshold", f"{threshold:.2f}")
    st.progress(min(max(peluang, 0.0), 1.0))
    if label == "LAYAK MINUM":
        st.success("Prediksi: air LAYAK MINUM menurut model.")
    else:
        st.error("Prediksi: air TIDAK LAYAK MINUM menurut model.")

    n_kosong = int(sum(pd.isna(v) for v in data.values()))
    if n_kosong >= 5:
        st.warning(f"{n_kosong} dari 9 parameter kosong. Hasil prediksi kurang andal.")
    luar = [f"{f} = {v:g}" for f, v in data.items()
            if not pd.isna(v) and (v < RENTANG[f][0] or v > RENTANG[f][1])]
    if luar:
        st.warning("Nilai di luar rentang data latih (prediksi kurang andal): " + "; ".join(luar))

    st.subheader("Rekomendasi tindakan")
    for s in rekomendasi(data, label, peluang):
        st.markdown("- " + s)
    st.caption("Peluang Decision Tree bersifat kasar karena mengikuti daun pohon. "
               "Hasil ini bukan pengganti uji laboratorium.")

with st.expander("Tentang model"):
    st.write("Dataset: Water Quality dan Water Potability (Kaggle), 3.276 sampel, 9 parameter. "
             "Model: Decision Tree dengan class_weight balanced dan pengisian median untuk data kosong.")
    st.table(pd.DataFrame({
        "Accuracy": [0.6006, 0.6555], "Precision (layak)": [0.4901, 0.5728],
        "Recall (layak)": [0.5820, 0.4609], "F1-score": [0.5321, 0.5108], "ROC-AUC": [0.6297, 0.6641],
    }, index=["Decision Tree (dipakai)", "Random Forest (pembanding)"]))
    st.write("Kemampuan model memisahkan kedua kelas tergolong terbatas. Hasil harus selalu dikonfirmasi uji laboratorium.")
