import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image, target_size: tuple) -> np.ndarray:
    """
    Mengubah gambar PIL menjadi array numpy siap prediksi:
    - Konversi ke RGB
    - Resize sesuai ukuran input model
    - Normalisasi nilai piksel ke rentang 0-1
    - Menambah dimensi batch (1, H, W, 3)
    """
    img = image.convert("RGB").resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def preprocess_for_cnn(image: Image.Image) -> np.ndarray:
    """Preprocessing khusus untuk model Custom CNN (32x32)."""
    return preprocess_image(image, target_size=(32, 32))


def preprocess_for_resnet(image: Image.Image) -> np.ndarray:
    """Preprocessing khusus untuk model ResNet50 (64x64)."""
    return preprocess_image(image, target_size=(64, 64))