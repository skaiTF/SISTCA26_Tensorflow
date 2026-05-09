import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.applications.MobileNetV2(weights='imagenet')

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]
    initial_point = (width // 4, height // 4)
    final_point = (3 * width // 4, 3 * height // 4)

    color = (0, 255, 0)
    color2 = (255, 0, 0)
    thickness = 2

    # 1. Extract the Region of Interest (ROI) based on the calculated points
    # HINT: ROI is extracted using frame[y1:y2, x1:x2]
    roi = frame  # TODO: frame[initial_point[1]:final_point[1], initial_point[0]:final_point[0]]

    # 2. Prepare the image for MobileNetV2 (expects 224x224 input)
    img_resized = cv2.resize(roi, (224, 224))  # TODO: make sure roi (not the full frame) is resized
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_resized.astype(np.float32))
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=1)[0]

    # 3. Extract the label and confidence of the top prediction
    label = "unknown"  # TODO: decoded[0][1]
    confidence = 0.0   # TODO: decoded[0][2]

    cv2.rectangle(frame, initial_point, final_point, color, thickness)

    result_text = f"Detected: {label} ({confidence*100:.1f}%)"
    cv2.putText(frame, result_text, (initial_point[0], initial_point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color2, thickness)

    cv2.imshow("Integrated System (OpenCV + TensorFlow)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
