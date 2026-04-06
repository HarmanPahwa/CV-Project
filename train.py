from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="helmet_dataset_yolo/data.yaml",
    epochs=30,
    imgsz=640
)
