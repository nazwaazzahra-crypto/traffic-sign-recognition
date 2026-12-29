import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="TrafficSign AI | Custom CNN vs ResNet50",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# CUSTOM CSS (Top Navbar + Editorial Modern)
# ==========================================
st.markdown("""
<style>
    /* Sembunyikan sidebar & header bawaan Streamlit */
    [data-testid="stSidebar"] { display: none; }
    header[data-testid="stHeader"] { display: none; }
    .block-container {
        padding-top: 0rem !important;
        padding-left: 3rem !important;
        padding-right: 3rem !important;
        max-width: 100% !important;
    }
    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }

    /* Top Header / Hero Area */
    .top-hero {
        background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 65%, #0F172A 100%);
        padding: 1.8rem 2.5rem 2.2rem 2.5rem;
        border-radius: 0 0 24px 24px;
        border-bottom: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.8rem;
    }
    .brand-badge {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        border: 1.5px solid #93C5FD;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        color: #FFFFFF;
        background: rgba(30, 58, 138, 0.45);
        font-size: 0.9rem;
    }
    .brand-name {
        font-size: 1.25rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: 0.02em;
    }
    .page-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0.2rem 0 0.3rem 0;
        line-height: 1.15;
    }
    .page-subtitle {
        font-size: 1rem;
        color: #CBD5E1;
        margin: 0;
    }

    /* Styling tombol Top Navbar */
    div[data-testid="stRadio"] > div {
        flex-direction: row;
        justify-content: center;
        gap: 0.5rem;
        background: #162032;
        padding: 0.45rem;
        border-radius: 999px;
        border: 1px solid #2A3A52;
        margin-top: -0.5rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stRadio"] label {
        background: transparent;
        padding: 0.45rem 1.15rem !important;
        border-radius: 999px !important;
        color: #CBD5E1 !important;
        font-weight: 600 !important;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background: #F1F5F9 !important;
        color: #0F172A !important;
    }
    div[data-testid="stRadio"] input {
        display: none !important;
    }

    /* Panel Konten */
    .panel-card {
        background-color: #162032;
        border: 1px solid #2A3A52;
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .recommend-box {
        background: linear-gradient(90deg, rgba(59,130,246,0.18), rgba(16,185,129,0.08));
        border-left: 4px solid #3B82F6;
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }
    .bar-track {
        background-color: #0F172A;
        border-radius: 999px;
        height: 12px;
        width: 100%;
        overflow: hidden;
        margin-top: 0.25rem;
        margin-bottom: 0.85rem;
    }
    .bar-fill-cnn {
        background: linear-gradient(90deg, #3B82F6, #60A5FA);
        height: 100%;
        border-radius: 999px;
    }
    .bar-fill-resnet {
        background: linear-gradient(90deg, #F59E0B, #FBBF24);
        height: 100%;
        border-radius: 999px;
    }
    .metric-mini {
        background: #0F172A;
        border: 1px solid #2A3A52;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        text-align: left;
    }
    .metric-mini-label {
        font-size: 0.82rem;
        color: #94A3B8;
    }
    .metric-mini-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #FFFFFF;
        margin-top: 0.15rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA, MODEL, & SESSION STATE
# ==========================================
MODELS_DIR = "models"
RESULTS_DIR = "results"
ASSETS_DIR = "assets/sign_examples"

if "history" not in st.session_state:
    st.session_state.history = []

@st.cache_resource
def load_models():
    cnn_path = os.path.join(MODELS_DIR, "cnn_gtsrb.keras")
    resnet_path = os.path.join(MODELS_DIR, "resnet_gtsrb.keras")
    cnn_model = tf.keras.models.load_model(cnn_path) if os.path.exists(cnn_path) else None
    resnet_model = tf.keras.models.load_model(resnet_path) if os.path.exists(resnet_path) else None
    return cnn_model, resnet_model

@st.cache_data
def load_metadata():
    labels = {}
    labels_path = os.path.join(MODELS_DIR, "labels.json")
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

    metrics = {"CNN": 0.9980, "ResNet50": 0.3933}
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return labels, metrics

def preprocess_image(image: Image.Image, target_size: tuple) -> np.ndarray:
    img = image.convert("RGB").resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def get_top3(preds: np.ndarray, labels: dict):
    probs = preds[0]
    top_indices = np.argsort(probs)[::-1][:3]
    return [(labels.get(str(idx), f"Kelas {idx}"), float(probs[idx]) * 100) for idx in top_indices]

def render_compare_bar(label_name: str, cnn_val: float, resnet_val: float):
    st.markdown(f"**{label_name}**")
    c1, c2 = st.columns([5, 1])
    with c1:
        st.markdown(f"""
        <div style="font-size:0.82rem;color:#93C5FD;">Custom CNN</div>
        <div class="bar-track"><div class="bar-fill-cnn" style="width:{min(max(cnn_val,0),100):.1f}%;"></div></div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div style='text-align:right;padding-top:1.1rem;font-weight:700;color:#93C5FD;'>{cnn_val:.2f}%</div>", unsafe_allow_html=True)

    r1, r2 = st.columns([5, 1])
    with r1:
        st.markdown(f"""
        <div style="font-size:0.82rem;color:#FCD34D;">ResNet50</div>
        <div class="bar-track"><div class="bar-fill-resnet" style="width:{min(max(resnet_val,0),100):.1f}%;"></div></div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown(f"<div style='text-align:right;padding-top:1.1rem;font-weight:700;color:#FCD34D;'>{resnet_val:.2f}%</div>", unsafe_allow_html=True)

cnn_model, resnet_model = load_models()
labels, metrics = load_metadata()
cnn_acc = metrics.get("CNN", 0.9980) * 100
resnet_acc = metrics.get("ResNet50", 0.3933) * 100

# ==========================================
# TOP NAVIGATION BAR
# ==========================================
page = st.radio(
    "Navigasi",
    ["Beranda", "Identifikasi", "Dataset & EDA", "Evaluasi model", "Riwayat", "Tentang"],
    horizontal=True,
    label_visibility="collapsed",
)

# Subtitle dinamis sesuai halaman
subtitles = {
    "Beranda": "Sistem klasifikasi 43 kelas rambu lalu lintas (GTSRB) berbasis Custom CNN & ResNet50.",
    "Identifikasi": "Unggah gambar rambu lalu lintas atau pilih contoh cepat untuk melihat perbandingan prediksi.",
    "Dataset & EDA": "Eksplorasi data GTSRB: distribusi kelas, dimensi citra, dan contoh augmentasi.",
    "Evaluasi model": "Perbandingan kinerja Custom CNN dan ResNet50 dari hasil training aktual.",
    "Riwayat": "Daftar riwayat gambar rambu yang telah dianalisis selama sesi ini.",
    "Tentang": "Detail arsitektur model, struktur repositori, dan informasi proyek UAP.",
}

# HERO BANNER ATAS
st.markdown(f"""
<div class="top-hero">
    <div class="brand-row">
        <div class="brand-badge">TS</div>
        <div class="brand-name">TrafficSign AI</div>
    </div>
    <div class="page-title">{page}</div>
    <p class="page-subtitle">{subtitles[page]}</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 1. BERANDA
# ==========================================
if page == "Beranda":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-mini"><div class="metric-mini-label">Total Kelas Rambu</div><div class="metric-mini-value">43 Kelas</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-mini"><div class="metric-mini-label">Akurasi Custom CNN</div><div class="metric-mini-value" style="color:#60A5FA;">{cnn_acc:.2f}%</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-mini"><div class="metric-mini-label">Akurasi ResNet50</div><div class="metric-mini-value" style="color:#FBBF24;">{resnet_acc:.2f}%</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-mini"><div class="metric-mini-label">Status Sistem</div><div class="metric-mini-value">Siap ✅</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Ringkasan Proyek")
        st.write(
            "**TrafficSign AI** adalah aplikasi klasifikasi rambu lalu lintas otomatis menggunakan "
            "dataset **GTSRB (German Traffic Sign Recognition Benchmark)** dengan **43 kelas**.\n\n"
            "Proyek ini membandingkan dua pendekatan Deep Learning:\n"
            "- **Custom CNN (32×32)** — dibangun dari nol (*scratch*), ringan, dan cepat konvergen.\n"
            "- **ResNet50 (64×64)** — *transfer learning* 50 layer sebagai pembanding performa."
        )
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Sampel Rambu (assets/sign_examples)")
        if os.path.isdir(ASSETS_DIR):
            imgs = sorted([f for f in os.listdir(ASSETS_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".ppm"))])[:6]
            cols = st.columns(3)
            for i, img_name in enumerate(imgs):
                with cols[i % 3]:
                    st.image(os.path.join(ASSETS_DIR, img_name), caption=img_name.split(".")[0], use_container_width=True)
        else:
            st.caption("Folder `assets/sign_examples` belum ditemukan.")
        st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 2. IDENTIFIKASI
# ==========================================
elif page == "Identifikasi":
    col_in, col_out = st.columns([1, 1.3], gap="large")
    img_to_run = None
    img_name = "Gambar Unggahan"

    with col_in:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["📤 Upload Gambar", "🗂️ Contoh Cepat"])
        with tab1:
            uploaded = st.file_uploader("Pilih gambar rambu (JPG, PNG, JPEG, PPM)", type=["jpg", "jpeg", "png", "ppm"])
            if uploaded is not None:
                img_to_run = Image.open(uploaded)
                img_name = uploaded.name
        with tab2:
            if os.path.isdir(ASSETS_DIR):
                sample_files = sorted([f for f in os.listdir(ASSETS_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".ppm"))])
                if sample_files:
                    pick = st.selectbox("Pilih contoh rambu:", sample_files)
                    if st.button("Analisis Contoh Ini", use_container_width=True):
                        img_to_run = Image.open(os.path.join(ASSETS_DIR, pick))
                        img_name = pick
            else:
                st.warning("Folder `assets/sign_examples` tidak tersedia.")

        if img_to_run is not None:
            st.image(img_to_run, caption=img_name, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_out:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Hasil Analisis & Perbandingan")
        if img_to_run is None:
            st.info("Unggah gambar rambu atau pilih contoh cepat di sebelah kiri untuk mulai mendeteksi.")
        elif cnn_model is None or resnet_model is None:
            st.error("Model `.keras` tidak ditemukan di folder `models/`.")
        else:
            cnn_preds = cnn_model.predict(preprocess_image(img_to_run, (32, 32)), verbose=0)
            resnet_preds = resnet_model.predict(preprocess_image(img_to_run, (64, 64)), verbose=0)
            cnn_top3 = get_top3(cnn_preds, labels)
            resnet_top3 = get_top3(resnet_preds, labels)

            # Simpan ke riwayat
            st.session_state.history.insert(0, {
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "File": img_name,
                "Prediksi Custom CNN": f"{cnn_top3[0][0]} ({cnn_top3[0][1]:.2f}%)",
                "Prediksi ResNet50": f"{resnet_top3[0][0]} ({resnet_top3[0][1]:.2f}%)",
            })

            st.markdown(f"""
            <div class="recommend-box">
                <span style="color:#94A3B8;font-size:0.85rem;">Prediksi Utama (Custom CNN)</span><br>
                <span style="font-size:1.5rem;font-weight:800;color:#FFFFFF;">{cnn_top3[0][0]}</span>
                <span style="color:#60A5FA;font-weight:700;margin-left:0.6rem;">{cnn_top3[0][1]:.2f}%</span>
            </div>
            """, unsafe_allow_html=True)

            render_compare_bar("Tingkat Keyakinan Prediksi Teratas", cnn_top3[0][1], resnet_top3[0][1])

            with st.expander("Lihat Detail Top-3 Probabilitas Kedua Model", expanded=True):
                t1, t2 = st.columns(2)
                with t1:
                    st.markdown("**Top-3 Custom CNN**")
                    for n, p in cnn_top3:
                        st.write(f"- **{n}:** `{p:.2f}%`")
                with t2:
                    st.markdown("**Top-3 ResNet50**")
                    for n, p in resnet_top3:
                        st.write(f"- **{n}:** `{p:.2f}%`")
        st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 3. DATASET & EDA
# ==========================================
elif page == "Dataset & EDA":
    dist_img = os.path.join(RESULTS_DIR, "class_distribution.png")
    dim_img = os.path.join(RESULTS_DIR, "image_dimensions.png")
    aug_img = os.path.join(RESULTS_DIR, "augmentation_examples.png")
    summary_json = os.path.join(RESULTS_DIR, "dataset_summary.json")

    if os.path.exists(summary_json):
        with open(summary_json, "r", encoding="utf-8") as f:
            ds = json.load(f)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Kelas", ds.get("total_classes", 43))
        s2.metric("Total Gambar Train", f"{ds.get('total_images', 0):,}")
        s3.metric("Rata-rata Ukuran", f"{ds.get('avg_width', 0)}×{ds.get('avg_height', 0)} px")
        s4.metric("Gambar Rusak (Sampel)", ds.get("invalid_images_sampled", 0))

    if os.path.exists(dist_img):
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.image(dist_img, caption="Distribusi Jumlah Gambar per Kelas (GTSRB)", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists(dim_img):
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.image(dim_img, caption="Sebaran Dimensi Gambar", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        if os.path.exists(aug_img):
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.image(aug_img, caption="Contoh Hasil Augmentasi Data", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 4. EVALUASI MODEL (Mirip Referensi)
# ==========================================
elif page == "Evaluasi model":
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Perbandingan performa")
    st.caption("Hasil aktual dari dataset validasi yang sama (GTSRB 43 kelas).")

    st.markdown("""
    <div class="recommend-box">
        <span style="color:#CBD5E1;font-size:0.9rem;">Model rekomendasi:</span>
        <span style="font-size:1.35rem;font-weight:800;color:#FFFFFF;margin-left:0.5rem;">Custom CNN</span>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        render_compare_bar("Validation Accuracy", cnn_acc, resnet_acc)
    with c2:
        # Perbandingan efisiensi resolusi input (norma relatif)
        render_compare_bar("Efisiensi Ukuran Input (32×32 vs 64×64)", 100.0, 50.0)

    comp_csv = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if os.path.exists(comp_csv):
        st.divider()
        st.markdown("**Tabel Ringkasan Metrik**")
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        perf_img = os.path.join(RESULTS_DIR, "model_performance_comparison.png")
        if os.path.exists(perf_img):
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.image(perf_img, caption="Grafik Perbandingan Akurasi", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    with g2:
        eff_img = os.path.join(RESULTS_DIR, "model_efficiency_comparison.png")
        if os.path.exists(eff_img):
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.image(eff_img, caption="Grafik Perbandingan Jumlah Parameter", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 5. RIWAYAT
# ==========================================
elif page == "Riwayat":
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Riwayat Prediksi Sesi Ini")
    if not st.session_state.history:
        st.info("Belum ada gambar yang dianalisis. Buka tab **Identifikasi** untuk mulai mencoba.")
    else:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("Hapus Riwayat"):
            st.session_state.history = []
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 6. TENTANG
# ==========================================
elif page == "Tentang":
    t1, t2 = st.columns(2, gap="large")
    with t1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Custom CNN (32×32)")
        st.write(
            "- Dibangun dari nol (*scratch*) untuk klasifikasi 43 rambu lalu lintas.\n"
            "- Ukuran input **32×32** sesuai dengan resolusi rata-rata dataset GTSRB.\n"
            f"- Akurasi validasi mencapai **{cnn_acc:.2f}%**."
        )
        cnn_txt = os.path.join(RESULTS_DIR, "cnn_architecture.txt")
        if os.path.exists(cnn_txt):
            with st.expander("Lihat Detail Layer Custom CNN"):
                with open(cnn_txt, "r", encoding="utf-8") as f:
                    st.code(f.read(), language="text")
        st.markdown('</div>', unsafe_allow_html=True)

    with t2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("ResNet50 (64×64)")
        st.write(
            "- *Transfer learning* 50 layer dengan *residual block* (*skip connection*).\n"
            "- Dirancang untuk gambar **224×224**, sehingga input **64×64** kehilangan detail saat *downsampling*.\n"
            f"- Akurasi validasi mencapai **{resnet_acc:.2f}%**."
        )
        res_txt = os.path.join(RESULTS_DIR, "resnet50_architecture.txt")
        if os.path.exists(res_txt):
            with st.expander("Lihat Detail Layer ResNet50"):
                with open(res_txt, "r", encoding="utf-8") as f:
                    st.code(f.read(), language="text")
        st.markdown('</div>', unsafe_allow_html=True)