import cv2
from ultralytics import YOLO

model = YOLO("runs/traffic_sign_enh2/weights/best.pt")  # sesuaikan folder kamu

cam_index = 1  # <- ganti 1 dulu (webcam eksternal)
cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)  # CAP_DSHOW biar stabil di Windows

if not cap.isOpened():
    raise RuntimeError("Webcam eksternal tidak kebuka. Coba ganti cam_index jadi 2/3.")

# (opsional) set resolusi
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# fullscreen window
win = "Traffic Sign Detection"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=0.5, verbose=False)
    annotated = results[0].plot()

    cv2.imshow(win, annotated)

    # tekan q atau ESC untuk keluar
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
