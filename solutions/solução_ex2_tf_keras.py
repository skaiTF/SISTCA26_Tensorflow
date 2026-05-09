import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.applications.MobileNetV2(weights='imagenet')

# ===== [ VIDEO CAPTURE ] =================================================================================================
# Connection to the camera's hardware
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    # cam.read() returns two values:
    # 'ret': boolean that indicates if the frame was successfully read
    # 'frame': image matrix
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)

    # ===== [ DEFINITION OF THE AREA OF INTEREST (ROI) ] ==================================================================
    # Acquisiton of the frame's height and width to calculate the center of the screen
    height, width = frame.shape[:2]
    
    # Definition of the rectangle's points in order for it to occupy the central part of the feed
    initial_point = (width // 4, height // 4)
    final_point = (3 * width // 4, 3 * height // 4)

    color = (0, 255, 0)     # Green (BGR)
    color2 = (255, 0, 0)    # Blue (BGR)
    thickness = 2           # Line thickness of the rectangle in pixels

    # ===== [ AI WORK ] ===================================================================================================
    # Image slicing to send only the rectangle to the AI
    roi = frame[initial_point[1]:final_point[1], initial_point[0]:final_point[0]]

    # Image resized to match MobileNetV2 specific input size (224x224)
    img_resized = cv2.resize(roi, (224, 224))
    # Pixel vales (0-255) scaled to the range the model uses (-1 to 1)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_resized)
    # TensorFlow expects a list of images
    # Dimension added to turn one image (224, 224, 3) into a list of one image (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # The model analyzes the pixels and returns a list of 1000 mathematical probabilities
    predictions = model.predict(img_array, verbose=0)
    # Index of the highest probability converted into a human-readable name
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=1)[0]
    
    # Storing results in variables for display
    label = decoded[0][1]       # Object name (String)
    confidence = decoded[0][2]  # Accuracy score (0.0 to 1.0)

    # ===== [ VISUAL ELEMENTS ] ===========================================================================================
    # Draw of the guide rectangle in the colorful frame
    cv2.rectangle(frame, initial_point, final_point, color, thickness)

    # Text says what the AI is seeing
    result_text = f"Detected: {label} ({confidence*100:.1f}%)"
    cv2.putText(frame, result_text, (initial_point[0], initial_point[1] -10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color2, thickness)

    # ===== [ EXHIBITION ] ================================================================================================
    cv2.imshow("Integrated System (OpenCV + TensorFlow)", frame)

    # ===== [ EXIT CONDITION ] ============================================================================================
    # Waits a millisecond for a key
    # If 'q' is pressed, the program closes
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===== [ CLEANING ] ======================================================================================================
# Releases the camera and closes all open windows
cap.release()
cv2.destroyAllWindows()