import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Traffic Sign Recognition AI", page_icon="🚦", layout="wide")

# Custom CSS agar UI/UX menarik dan responsif
st.markdown("""
    <style>
    .title {font-size: 2.3rem; font-weight: 800; color: #1E3A8A; text-align: center;}
    .subtitle {font-size: 1.05rem; color: #4B5563; text-align: center; margin-bottom: 1.5rem;}
    .result-card {padding: 1.2rem; border-radius: 12px; background-color: #EFF6FF; border-left: 6px solid #2563EB;}
    </style>
""", unsafe_allow_html=True)

# Daftar label kelas (Sesuaikan urutan dengan folder dataset / GTSRB 43 kelas)
CLASSES = {
    0: 'Batas Kecepatan 20 km/jam', 1: 'Batas Kecepatan 30 km/jam', 2: 'Batas Kecepatan 50 km/jam',
    3: 'Batas Kecepatan 60 km/jam', 4: 'Batas Kecepatan 70 km/jam', 5: 'Batas Kecepatan 80 km/jam',
    6: 'Akhir Batas Kecepatan 80 km/jam', 7: 'Batas Kecepatan 100 km/jam', 8: 'Batas Kecepatan 120 km/jam',
    9: 'Dilarang Menyalip', 10: 'Truk Dilarang Menyalip', 11: 'Prioritas di Persimpangan Berikutnya',
    12: 'Jalan Prioritas', 13: 'Beri Jalan (Yield)', 14: 'STOP', 15: 'Dilarang Masuk (Semua Kendaraan)',
    16: 'Truk Dilarang Masuk', 17: 'Dilarang Masuk', 18: 'Hati-hati / Bahaya Umum',
    19: 'Tikungan Tajam ke Kiri', 20: 'Tikungan Tajam ke Kanan', 21: 'Tikungan Ganda',
    22: 'Jalan Bergelombang', 23: 'Jalan Licin', 24: 'Penyempitan Jalan di Kanan',
    25: 'Pekerjaan Jalan', 26: 'Lampu Lalu Lintas', 27: 'Penyeberangan Pejalan Kaki',
    28: 'Anak-anak Menyeberang', 29: 'Penyeberangan Sepeda', 30: 'Waspada Es/Salju',
    31: 'Hewan Liar Melintas', 32: 'Akhir Semua Batasan', 33: 'Wajib Belok Kanan',
    34: 'Wajib Belok Kiri', 35: 'Wajib Lurus', 36: 'Lurus atau Kanan', 37: 'Lurus atau Kiri',
    38: 'Tetap di Jalur Kanan', 39: 'Tetap di Jalur Kiri', 40: 'Wajib Mengitari Bundaran',
    41: 'Akhir Dilarang Menyalip', 42: 'Akhir Truk Dilarang Menyalip'
}

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model('models/cnn_traffic_sign.h5')
    resnet = tf.keras.models.load_model('models/resnet50_traffic_sign.h5')
    return cnn, resnet

st.markdown('<div class="title">🚦 Traffic Sign Recognition AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Klasifikasi Rambu Lalu Lintas Real-Time Menggunakan CNN dan ResNet50</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_choice = st.selectbox("Pilih Model AI:", ["ResNet50 (Transfer Learning)", "Custom CNN"])
    input_mode = st.radio("Metode Input Gambar:", ["Upload File Gambar", "Kamera Real-Time"])

image = None
if input_mode == "Upload File Gambar":
    uploaded_file = st.file_uploader("Unggah gambar rambu (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
else:
    cam_file = st.camera_input("Arahkan kamera ke rambu lalu lintas")
    if cam_file:
        image = Image.open(cam_file).convert('RGB')

if image is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Input Gambar", use_container_width=True)
    with col2:
        st.subheader("Hasil Klasifikasi")
        with st.spinner("Mengenali rambu lalu lintas..."):
            cnn_model, resnet_model = load_models()
            model = resnet_model if "ResNet50" in model_choice else cnn_model
            
            # Preprocessing sama seperti saat training
            img_resized = image.resize((64, 64))
            img_array = np.array(img_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            preds = model.predict(img_array)[0]
            class_idx = int(np.argmax(preds))
            confidence = float(np.max(preds)) * 100
            label_name = CLASSES.get(class_idx, f"Kelas {class_idx}")
            
            st.markdown(f"""
                <div class="result-card">
                    <h4>{label_name}</h4>
                    <p>Model: <b>{model_choice}</b> | Kelas ID: <b>{class_idx}</b></p>
                </div>
            """, unsafe_allow_html=True)
            st.metric("Tingkat Keyakinan (Confidence)", f"{confidence:.2f}%")
            st.progress(int(confidence))