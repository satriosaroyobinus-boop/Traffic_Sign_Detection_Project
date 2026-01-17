import os
import cv2
from pathlib import Path

def enhance_folder(in_dir, out_dir):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CLAHE object
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # format image yang umum
    exts = {".jpg", ".jpeg", ".png"}

    for img_path in in_dir.iterdir():
        if img_path.suffix.lower() not in exts:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Skip (gagal baca): {img_path.name}")
            continue

        # Convert ke LAB lalu CLAHE di channel L
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = clahe.apply(l)
        lab2 = cv2.merge((l2, a, b))
        out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

        out_path = out_dir / img_path.name  # NAMA HARUS SAMA
        cv2.imwrite(str(out_path), out)

    print(f"Selesai: {in_dir} -> {out_dir}")

if __name__ == "__main__":
    # Sesuaikan kalau folder kamu beda
    enhance_folder("train/images", "train_enh/images")
    enhance_folder("valid/images", "valid_enh/images")
    enhance_folder("test/images",  "test_enh/images")
