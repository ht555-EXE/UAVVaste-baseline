from ultralytics import YOLO

model = YOLO('yolo26m.pt')
model.train(data="data.yaml", epochs=300, imgsz=1280, batch=2,
    workers=0,
    cache=False,
    device="mps",
    patience=50,)