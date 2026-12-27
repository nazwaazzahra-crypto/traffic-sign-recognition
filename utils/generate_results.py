import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

TRAIN_DIR = "dataset/Train"
MODELS_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

NUM_CLASSES = 43

# ==========================================
# 1. EDA DATASET (Distribusi Kelas, Dimensi, Manifest, Summary)
# ==========================================
print("[1/4] Menganalisis dataset/Train untuk EDA...")
class_counts = []
dimensions = []
manifest_rows = []
invalid_images = []

for class_id in range(NUM_CLASSES):
    class_folder = os.path.join(TRAIN_DIR, str(class_id))
    if not os.path.isdir(class_folder):
        continue

    files = sorted([
        f for f in os.listdir(class_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".ppm"))
    ])
    class_counts.append({"class_id": class_id, "count": len(files)})

    for i, fname in enumerate(files):
        fpath = os.path.join(class_folder, fname)
        manifest_rows.append({"filename": fname, "class_id": class_id, "path": fpath})
        # Ambil sampel dimensi & cek validitas (biar tetap cepat, cek maks 150 gambar/kelas untuk dimensi)
        if i < 150:
            try:
                with Image.open(fpath) as img:
                    w, h = img.size
                    dimensions.append({"class_id": class_id, "width": w, "height": h})
            except Exception as e:
                invalid_images.append({"path": fpath, "error": str(e)})

# Simpan CSV & JSON dataset
df_dist = pd.DataFrame(class_counts)
df_dist.to_csv(os.path.join(RESULTS_DIR, "class_distribution.csv"), index=False)

df_dim = pd.DataFrame(dimensions)
df_dim.to_csv(os.path.join(RESULTS_DIR, "image_dimensions.csv"), index=False)

df_manifest = pd.DataFrame(manifest_rows)
df_manifest.to_csv(os.path.join(RESULTS_DIR, "dataset_manifest.csv"), index=False)

df_invalid = pd.DataFrame(invalid_images, columns=["path", "error"])
df_invalid.to_csv(os.path.join(RESULTS_DIR, "invalid_images.csv"), index=False)

dataset_summary = {
    "total_classes": int(len(df_dist)),
    "total_images": int(df_dist["count"].sum()) if not df_dist.empty else 0,
    "min_images_per_class": int(df_dist["count"].min()) if not df_dist.empty else 0,
    "max_images_per_class": int(df_dist["count"].max()) if not df_dist.empty else 0,
    "avg_width": round(float(df_dim["width"].mean()), 2) if not df_dim.empty else 0,
    "avg_height": round(float(df_dim["height"].mean()), 2) if not df_dim.empty else 0,
    "invalid_images_sampled": int(len(df_invalid))
}
with open(os.path.join(RESULTS_DIR, "dataset_summary.json"), "w", encoding="utf-8") as f:
    json.dump(dataset_summary, f, indent=2)

# Plot class_distribution.png
if not df_dist.empty:
    plt.figure(figsize=(12, 4.5))
    plt.bar(df_dist["class_id"], df_dist["count"], color="#3B82F6")
    plt.xlabel("Class ID (0 - 42)")
    plt.ylabel("Jumlah Gambar")
    plt.title("Distribusi Jumlah Gambar per Kelas (GTSRB)")
    plt.xticks(range(0, NUM_CLASSES, 2))
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=150)
    plt.close()

# Plot image_dimensions.png
if not df_dim.empty:
    plt.figure(figsize=(6, 5))
    plt.scatter(df_dim["width"], df_dim["height"], alpha=0.35, color="#10B981", s=12)
    plt.xlabel("Width (px)")
    plt.ylabel("Height (px)")
    plt.title("Sebaran Dimensi Gambar Dataset GTSRB (Sampel)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "image_dimensions.png"), dpi=150)
    plt.close()

# ==========================================
# 2. CONTOH AUGMENTASI (augmentation_examples.png)
# ==========================================
print("[2/4] Membuat augmentation_examples.png...")
sample_img_path = manifest_rows[0]["path"] if manifest_rows else None
if sample_img_path and os.path.exists(sample_img_path):
    base_img = Image.open(sample_img_path).convert("RGB").resize((64, 64))
    arr = np.array(base_img, dtype=np.float32) / 255.0
    aug_layer = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.2),
    ])
    plt.figure(figsize=(10, 2.5))
    plt.subplot(1, 5, 1)
    plt.imshow(arr)
    plt.title("Original")
    plt.axis("off")
    for idx in range(2, 6):
        aug_img = np.clip(aug_layer(tf.expand_dims(arr, 0), training=True)[0].numpy(), 0, 1)
        plt.subplot(1, 5, idx)
        plt.imshow(aug_img)
        plt.title(f"Aug {idx-1}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "augmentation_examples.png"), dpi=150)
    plt.close()

# ==========================================
# 3. ARSITEKTUR MODEL (cnn_architecture.txt & resnet50_architecture.txt)
# ==========================================
print("[3/4] Menyimpan arsitektur model...")
def save_model_summary(keras_path, txt_name):
    if os.path.exists(keras_path):
        model = tf.keras.models.load_model(keras_path)
        lines = []
        model.summary(print_fn=lambda x: lines.append(x))
        with open(os.path.join(RESULTS_DIR, txt_name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return model.count_params()
    return 0

cnn_params = save_model_summary(os.path.join(MODELS_DIR, "cnn_gtsrb.keras"), "cnn_architecture.txt")
resnet_params = save_model_summary(os.path.join(MODELS_DIR, "resnet_gtsrb.keras"), "resnet50_architecture.txt")

# ==========================================
# 4. PERBANDINGAN & RINGKASAN AKHIR
# ==========================================
print("[4/4] Membuat perbandingan model & analysis_summary.txt...")
metrics_path = os.path.join(MODELS_DIR, "metrics.json")
metrics = {}
if os.path.exists(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

cnn_acc = metrics.get("CNN", 0.0)
resnet_acc = metrics.get("ResNet50", 0.0)

# model_comparison.csv
df_comp = pd.DataFrame([
    {"Model": "Custom CNN", "Input Size": "32x32", "Parameters": cnn_params, "Validation Accuracy": round(cnn_acc, 4)},
    {"Model": "ResNet50", "Input Size": "64x64", "Parameters": resnet_params, "Validation Accuracy": round(resnet_acc, 4)},
])
df_comp.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

# best_model.json
best_model_name = "Custom CNN" if cnn_acc >= resnet_acc else "ResNet50"
best_acc = max(cnn_acc, resnet_acc)
with open(os.path.join(RESULTS_DIR, "best_model.json"), "w", encoding="utf-8") as f:
    json.dump({"best_model": best_model_name, "validation_accuracy": round(best_acc, 4)}, f, indent=2)

# cnn_summary.json & resnet50_summary.json
with open(os.path.join(RESULTS_DIR, "cnn_summary.json"), "w", encoding="utf-8") as f:
    json.dump({"model": "Custom CNN", "input_size": [32, 32, 3], "parameters": cnn_params, "validation_accuracy": round(cnn_acc, 4)}, f, indent=2)
with open(os.path.join(RESULTS_DIR, "resnet50_summary.json"), "w", encoding="utf-8") as f:
    json.dump({"model": "ResNet50", "input_size": [64, 64, 3], "parameters": resnet_params, "validation_accuracy": round(resnet_acc, 4)}, f, indent=2)

# model_performance_comparison.png
plt.figure(figsize=(6, 4))
bars = plt.bar(["Custom CNN", "ResNet50"], [cnn_acc * 100, resnet_acc * 100], color=["#3B82F6", "#10B981"])
plt.ylim(0, 105)
plt.ylabel("Validation Accuracy (%)")
plt.title("Perbandingan Akurasi: Custom CNN vs ResNet50")
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 1.5, f"{yval:.2f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "model_performance_comparison.png"), dpi=150)
plt.close()

# model_efficiency_comparison.png
plt.figure(figsize=(6, 4))
bars = plt.bar(["Custom CNN", "ResNet50"], [cnn_params / 1e6, resnet_params / 1e6], color=["#60A5FA", "#34D399"])
plt.ylabel("Total Parameter (Juta)")
plt.title("Perbandingan Jumlah Parameter Model")
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.3, f"{yval:.2f}M", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "model_efficiency_comparison.png"), dpi=150)
plt.close()

# analysis_summary.txt
summary_text = f"""=== RINGKASAN ANALISIS PROYEK GTSRB ===
Dataset           : GTSRB (German Traffic Sign Recognition Benchmark)
Total Kelas       : {dataset_summary['total_classes']}
Total Gambar      : {dataset_summary['total_images']}
Rata-rata Dimensi : {dataset_summary['avg_width']} x {dataset_summary['avg_height']} px
Gambar Rusak      : {dataset_summary['invalid_images_sampled']} (dari sampel)

=== PERFORMA MODEL ===
Custom CNN (32x32) : {cnn_acc * 100:.2f}% | {cnn_params:,} parameter
ResNet50   (64x64) : {resnet_acc * 100:.2f}% | {resnet_params:,} parameter
Model Terbaik      : {best_model_name} ({best_acc * 100:.2f}%)
"""
with open(os.path.join(RESULTS_DIR, "analysis_summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)

print(f"\nSELESAI! {len(os.listdir(RESULTS_DIR))} file evaluasi & visualisasi berhasil dibuat di '{RESULTS_DIR}/'.")