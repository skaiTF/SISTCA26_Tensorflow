import cv2

# ===== [ VIDEO CAPTURE ] =================================================================================================
# Connection to the camera's hardware
cap = cv2.VideoCapture(0)

while True:
    # cam.read() returns two values:
    # 'ret': boolean that indicates if the frame was successfully read
    # 'frame': image matrix
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    # ===== [ PRE-PROCESSING ] ============================================================================================
    # Conversion of the image from BGR (colorful) to a gray scale
    # This is done because IA algorythms process 1 channel (color) images much quicker than 3 channels (colors) images
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ===== [ DEFINITION OF THE AREA OF INTEREST (ROI) ] ==================================================================
    # Acquisiton of the frame's height and width to calculate the center of the screen
    height, width = frame.shape[:2]

    # Definition of the rectangle's points in order for it to occupy the central part of the feed
    initial_point = (width // 4, height // 4)       # Upper left corner
    final_point = (3 * width // 4, 3 * height // 4) # Bottom right corner
    
    color = (0, 255, 0)     # Green (BGR)
    thickness = 2           # Line thickness of the rectangle in pixels

    # ===== [ VISUAL ELEMENTS ] ===========================================================================================
    # Draw of the guide rectangle in the colorful frame
    cv2.rectangle(frame, initial_point, final_point, color, thickness)

    # Instruction for the user (above the rectangle)
    cv2.putText(frame, "Put your hand/object here", (final_point[0], initial_point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)

    # ===== [ EXHIBITION ] ================================================================================================
    # Window with guide
    cv2.imshow("Original Feed with Guide", frame)
    # Secondary window of what the system sees internally
    cv2.imshow("Processing (Cinza)", gray_frame)

    # ===== [ EXIT CONDITION ] ===========================================================================================
    # Waits a millisecond for a key
    # If 'q' is pressed, the program closes
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===== [ CLEANING ] ======================================================================================================
# Releases the camera and closes all open windows
cap.release()
cv2.destroyAllWindows()