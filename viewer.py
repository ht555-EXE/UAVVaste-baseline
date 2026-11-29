import cv2
from ultralytics import YOLO

model = YOLO("yolo26m.pt")

stream_url = "rtmp://127.0.0.1:1935/live/stream"

results = model.predict(
    source=stream_url,
    stream=True,
    classes=[0],
    conf=0.25,
    device="mps",
    verbose=False,
)

for result in results:
    annotated_frame = result.plot()
    cv2.imshow("person detector", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()