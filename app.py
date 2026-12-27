import os
import json
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Traffic Sign Recognition | CNN & ResNet50",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS (Tampilan Modern & Elegan)
# ==========================================
st.markdown("""
<style>
    /* Header Banner Gradien */
    .hero-banner {
        background: linear-gradient(135deg, #1D4ED8 0%, #0F172A 60%, #1E293B 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        border: 1px solid rgba(59, 130, 246, 0.35);
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #CBD5E1;
        margin-top: 0.5rem;
        margin-bottom: 0;
        font-size: 1.05rem;
    }

    /* Kartu Hasil Prediksi */
    .result-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.4rem;
        margin-top: 0.8rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    }
    .result-card-cnn {
        border-top: 4px solid #3B82F6;
    }
    .result-card-resnet {
        border-top: 4px solid #10B981;
    }
    .model-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .badge-cnn {
        background-color: rgba(59, 130, 246, 0.2);
        color: #60A5FA;
    }
    .badge-resnet {
        background-color: rgba(16, 185, 129, 0.2);
        color: #34D399;
    }
    .pred-label {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0.3rem 0;
    }
    .pred-conf {
        font-size: 0.95rem;
        color: #94A3B8;
    }

    /* Metric box */
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 1rem 1.2rem;
        border-radius: 12px;
    }

    /* Merapikan jarak atas */
    .block-container {
        padding-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL & LABEL
# ==========================================
MODELS_DIR = "models"
CNN_PATH = os.path.join(MODELS_DIR, "cnn_gtsrb.keras")
RESNET_PATH = os.path.join(MODELS_DIR, "resnet_gtsrb.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

@st.cache_resource
def load_assets():
    if not (os.path.exists(CNN_PATH) and os.path.exists(RESNET_PATH) and os.path.exists(LABELS_PATH)):
        return None, None, None, None
    cnn = tf.keras.models.load_model(CNN_PATH)
    resnet = tf.keras.models.load_model(RESNET_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return cnn, resnet, labels, metrics

def predict_image(model, image: Image.Image, img_size: tuple):
    img_resized = image.convert("RGB").resize(img_size)
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    confidence = float(preds[top_idx]) * 100
    # Top 3 prediksi
    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = [(int(i), float(preds[i]) * 100) for i in top3_idx]
    return top_idx, confidence, top3

# ==========================================
# HERO BANNER
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>🚦 Klasifikasi Rambu Lalu Lintas</h1>
    <p>Sistem deteksi & perbandingan performa model <b>Custom CNN</b> vs <b>ResNet50</b> pada dataset <b>GTSRB (43 Kelas)</b>.</p>
</div>
""", unsafe_allow_html=True)

cnn_model, resnet_model, labels, metrics = load_assets()

if cnn_model is None:
    st.error("Folder `models/` belum lengkap. Pastikan file `cnn_gtsrb.keras`, `resnet_gtsrb.keras`, dan `labels.json` ada di dalamnya.")
    st.stop()

# ==========================================
# SIDEBAR INFORMASI & STATISTIK
# ==========================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/traffic-light.png", width=64)
    st.title("Panel Informasi")
    st.markdown("Aplikasi ini memprediksi jenis rambu lalu lintas secara real-time menggunakan dua arsitektur Deep Learning.")

    st.divider()
    st.subheader("Akurasi Validasi Model")
    cnn_acc = metrics.get("CNN", 0) * 100
    res_acc = metrics.get("ResNet50", 0) * 100
    st.metric("Custom CNN (32×32)", f"{cnn_acc:.2f}%")
    st.metric("ResNet50 (64×64)", f"{res_acc:.2f}%")

    st.divider()
    st.subheader("Detail Proyek")
    st.markdown("""
    - **Dataset:** GTSRB (German Traffic Sign)
    - **Jumlah Kelas:** 43 kelas rambu
    - **Framework:** TensorFlow / Keras
    - **Interface:** Streamlit
    """)

# ==========================================
# RINGKASAN ATAS
# ==========================================
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Kelas Rambu", "43 Kelas")
m2.metric("Akurasi Custom CNN", f"{cnn_acc:.2f}%")
m3.metric("Akurasi ResNet50", f"{res_acc:.2f}%")
m4.metric("Status Model", "Siap ✅")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# AREA UPLOAD & PREDIKSI
# ==========================================
col_input, col_output = st.columns([1, 1.35], gap="large")

with col_input:
    st.subheader("📤 Unggah Gambar Rambu")
    uploaded_file = st.file_uploader(
        "Pilih gambar rambu lalu lintas (JPG, PNG, JPEG, PPM)",
        type=["jpg", "jpeg", "png", "ppm"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Gambar yang diunggah", use_container_width=True)
    else:
        st.info("Silakan unggah gambar rambu lalu lintas di atas untuk melihat hasil prediksi kedua model.")

with col_output:
    st.subheader("🔍 Hasil Analisis & Perbandingan")
    if uploaded_file is not None:
        with st.spinner("Menganalisis gambar dengan CNN & ResNet50..."):
            cnn_idx, cnn_conf, cnn_top3 = predict_image(cnn_model, image, (32, 32))
            res_idx, res_conf, res_top3 = predict_image(resnet_model, image, (64, 64))

        cnn_name = labels.get(str(cnn_idx), f"Kelas {cnn_idx}")
        res_name = labels.get(str(res_idx), f"Kelas {res_idx}")

        # Kartu Custom CNN
        st.markdown(f"""
        <div class="result-card result-card-cnn">
            <span class="model-badge badge-cnn">MODEL 1 • CUSTOM CNN</span>
            <div class="pred-label">{cnn_name}</div>
            <div class="pred-conf">Tingkat Keyakinan: <b>{cnn_conf:.2f}%</b></div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(min(int(cnn_conf), 100))

        # Kartu ResNet50
        st.markdown(f"""
        <div class="result-card result-card-resnet">
            <span class="model-badge badge-resnet">MODEL 2 • RESNET50 (Transfer Learning)</span>
            <div class="pred-label">{res_name}</div>
            <div class="pred-conf">Tingkat Keyakinan: <b>{res_conf:.2f}%</b></div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(min(int(res_conf), 100))

        # Detail Top-3 Prediksi
        with st.expander("📊 Lihat Detail Top-3 Probabilitas Kedua Model"):
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Top-3 Custom CNN**")
                for idx, conf in cnn_top3:
                    st.write(f"- {labels.get(str(idx), f'Kelas {idx}')}: **{conf:.2f}%**")
            with t2:
                st.markdown("**Top-3 ResNet50**")
                for idx, conf in res_top3:
                    st.write(f"- {labels.get(str(idx), f'Kelas {idx}')}: **{conf:.2f}%**")
    else:
        st.markdown("""
        <div class="result-card" style="text-align:center; padding: 3rem 1.5rem; color: #94A3B8;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🖼️</div>
            Belum ada gambar yang dianalisis.<br>
            Hasil prediksi dan persentase keyakinan dari <b>Custom CNN</b> dan <b>ResNet50</b> akan muncul di sini.
        </div>
        """, unsafe_allow_html=True)