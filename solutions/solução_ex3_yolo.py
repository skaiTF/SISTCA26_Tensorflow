import cv2
from ultralytics import YOLO

yolo_model = YOLO('yolov8n.pt')

targeted_classes = [id for id, name in yolo_model.names.items() if name != 'person']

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

    results_yolo = yolo_model(frame, stream=True, classes=targeted_classes)
    for result_yolo in results_yolo:
        annotated_frame = result_yolo.plot()
    
    cv2.imshow(win_name, annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()