from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data_enh.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        name="traffic_sign_enh",
        project="runs",
        patience=0
    )

if __name__ == "__main__":
    main()
