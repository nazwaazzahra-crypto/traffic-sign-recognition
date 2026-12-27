import os
import shutil

TRAIN_DIR = "dataset/Train"
OUTPUT_DIR = "assets/sign_examples"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Ambil 1 contoh gambar untuk setiap kelas (0 sampai 42)
for class_id in range(43):
    class_folder = os.path.join(TRAIN_DIR, str(class_id))
    if not os.path.isdir(class_folder):
        continue
    files = [f for f in os.listdir(class_folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if files:
        src = os.path.join(class_folder, files[0])
        ext = os.path.splitext(files[0])[1]
        dst = os.path.join(OUTPUT_DIR, f"class_{class_id}{ext}")
        shutil.copy(src, dst)

print(f"Selesai! Contoh gambar rambu tersimpan di '{OUTPUT_DIR}'.")