# Traffic Sign Detection (YOLOv8n) + CLAHE Enhancement

Project Computer Vision untuk **deteksi rambu lalu lintas** berbasis gambar menggunakan **YOLOv8n**.  
Output sistem: **bounding box + label kelas + confidence score**, bisa diuji pada **image/video/webcam**.

> Dataset diambil dari **Roboflow** (format YOLO: `images/` + `labels/`).  
> Project ini juga menambahkan **image enhancement (CLAHE)** untuk membuat versi dataset baru: `*_enh/`. :contentReference[oaicite:1]{index=1}

---

## 1) Project Pipeline (Simple)

1. **Image Input (Roboflow Dataset)**  
   Dataset sudah ter-split `train/valid/test` dengan label format YOLO.

2. **Image Enhancement (CLAHE) – Optional (Ada di project)**  
   Membuat dataset baru: `train_enh/ valid_enh/ test_enh/` (gambar ditingkatkan kontrasnya, label tetap sama). :contentReference[oaicite:2]{index=2}

3. **Pre-processing (YOLOv8 otomatis)**  
   Resize input ke **640×640** (sesuai parameter training/inference).

4. **YOLOv8n Detection**  
   CNN backbone melakukan **feature extraction** → head memprediksi **bbox + class + confidence**.

5. **Post-processing**  
   **NMS** + filter berdasarkan **confidence threshold** (misal `conf=0.5`).

6. **Output**  
   Menampilkan **bbox + label + confidence** secara real-time.

---

## 2) Repository Structure (Recommended)

> Catatan: jangan upload dataset mentah & folder `runs/` besar ke GitHub (pakai `.gitignore`).

## 3) Anggota Kelompok

1. Muhammad Randy
2. Satrio Wicaksono Saroyo
3. Fernando Andreas Lim
4. Alvin Oentoro Abadi 
