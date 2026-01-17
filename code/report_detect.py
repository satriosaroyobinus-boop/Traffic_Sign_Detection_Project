from ultralytics import YOLO
from pathlib import Path
import numpy as np

from sklearn.metrics import classification_report

# -----------------------------
# Helper: IoU for bbox (xyxy)
# -----------------------------
def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter + 1e-9
    return inter / union

# -----------------------------
# Load GT labels YOLO format
# label txt: class x y w h (normalized)
# -----------------------------
def load_gt_labels(label_path, img_w, img_h):
    gts = []
    if not label_path.exists():
        return gts
    for line in label_path.read_text().strip().splitlines():
        c, x, y, w, h = map(float, line.split())
        # convert normalized xywh -> xyxy pixels
        x1 = (x - w/2) * img_w
        y1 = (y - h/2) * img_h
        x2 = (x + w/2) * img_w
        y2 = (y + h/2) * img_h
        gts.append((int(c), np.array([x1, y1, x2, y2], dtype=float)))
    return gts

def main():
    # 1) ganti path model best kamu
    model = YOLO("runs/traffic_sign_enh2/weights/best.pt")  # <-- sesuaikan

    # 2) folder test kamu
    test_img_dir = Path("test/images")
    test_lbl_dir = Path("test/labels")

    # 3) prediksi semua image test
    results = model.predict(source=str(test_img_dir), conf=0.25, iou=0.5, verbose=False)

    y_true = []
    y_pred = []

    # mapping id -> nama class (kalau ada)
    names = model.names  # dict: {id: "classname"}

    iou_match_thresh = 0.5  # standar matching

    for r in results:
        img_path = Path(r.path)
        # ambil ukuran image (H,W)
        img_h, img_w = r.orig_shape

        # GT label file
        label_file = test_lbl_dir / (img_path.stem + ".txt")
        gts = load_gt_labels(label_file, img_w, img_h)

        # pred boxes
        preds = []
        if r.boxes is not None and len(r.boxes) > 0:
            for b in r.boxes:
                cls_id = int(b.cls.item())
                xyxy = b.xyxy[0].cpu().numpy().astype(float)
                preds.append((cls_id, xyxy))

        # matching: untuk setiap GT cari pred terbaik berdasarkan IoU
        used_pred = set()
        for gt_cls, gt_box in gts:
            best_iou = 0
            best_j = -1
            best_cls = None
            for j, (p_cls, p_box) in enumerate(preds):
                if j in used_pred:
                    continue
                cur = iou_xyxy(gt_box, p_box)
                if cur > best_iou:
                    best_iou = cur
                    best_j = j
                    best_cls = p_cls

            # kalau ketemu match
            if best_iou >= iou_match_thresh and best_j >= 0:
                used_pred.add(best_j)
                y_true.append(gt_cls)
                y_pred.append(best_cls)
            else:
                # kalau GT tidak terdeteksi, kamu bisa:
                # - skip (biar report fokus ke "yang terdeteksi")
                # - atau hitung sebagai miss (butuh class "background")
                # Di sini kita skip supaya report-nya bersih.
                pass

    # 4) print report
    # label list biar urut
    label_ids = sorted(list(set(y_true) | set(y_pred)))
    target_names = [names[i] if i in names else str(i) for i in label_ids]

    print("\n=== CLASSIFICATION REPORT (dari bbox yang match IoU) ===")
    print(classification_report(y_true, y_pred, labels=label_ids, target_names=target_names, digits=3))

if __name__ == "__main__":
    main()
