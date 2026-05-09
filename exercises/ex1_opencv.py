import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Convert the 'frame' into a grayscale
    # HINT: Use the 'cv2.cvtColor' function
    gray_frame = frame  # TODO: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Define the rectangle on the center of the screen
    # HINT: Use cv2.rectangle(frame, point1, point2, color, thickness)
    height, width = frame.shape[:2]
    initial_point = (0, 0)          # TODO: set to (width // 4, height // 4)
    final_point = (width, height)   # TODO: set to (3 * width // 4, 3 * height // 4)

    color = (0, 255, 0)
    thickness = 2

    cv2.rectangle(frame, initial_point, final_point, color, thickness)

    cv2.putText(frame, "Put your hand/object here", (final_point[0], initial_point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)

    cv2.imshow("Feed", frame)
    cv2.imshow("Processing", gray_frame)

    # 3. Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):  # TODO: understand why 0xFF is needed here
        break

cap.release()
cv2.destroyAllWindows()
