import cv2
from ultralytics import YOLO
import time

model = YOLO("yolo26n.pt")

# Person + vehicle classes
TARGET_CLASSES = [0, 2, 3, 5, 7]

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    # Detection + tracking
    results = model.track(
        frame,
        persist=True,
        classes=TARGET_CLASSES,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]

    # Draw boxes and tracking IDs
    annotated_frame = result.plot()

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "IBVAP - Vehicle & Person Tracking",
        annotated_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()