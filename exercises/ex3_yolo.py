import cv2
from ultralytics import YOLO

# 1. Load YOLOv8 model
model = YOLO('yolov8n.pt')  # TODO: make sure the model file path is correct

# Uncomment and pass classes=targeted_classes to model() below to disable person detection:
# targeted_classes = [id for id, name in model.names.items() if name != 'person']

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

win_name = "YOLOv8 Real-Time Detection"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win_name, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_KEEPRATIO)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    annotated_frame = frame  # fallback if no detections

    # 2. Execute the detection on the current frame
    results = model(frame)  # TODO: add stream=True for memory efficiency

    # 3. Iterate through the results and generate the annotated frame
    # HINT: Use the ".plot()" method on each result object
    for r in results:
        annotated_frame = r.plot()  # TODO: understand what .plot() returns and draws

    cv2.imshow(win_name, annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
