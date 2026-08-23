import cv2
from ultralytics import YOLO
import time

model = YOLO("yolo26n.pt")

# COCO class IDs
TARGET_CLASSES = [0, 2, 3, 5, 7]

CLASS_NAMES = {
    0: "Person",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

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

    # Detect only people and vehicles
    results = model(
        frame,
        classes=TARGET_CLASSES,
        verbose=False
    )

    result = results[0]

    # Get annotated frame
    annotated_frame = result.plot()

    # Count objects in current frame
    counts = {
        "Person": 0,
        "Car": 0,
        "Motorcycle": 0,
        "Bus": 0,
        "Truck": 0
    }

    if result.boxes is not None:
        for cls in result.boxes.cls:
            class_id = int(cls)
            class_name = CLASS_NAMES.get(class_id)

            if class_name:
                counts[class_name] += 1

    # Total vehicles
    total_vehicles = (
        counts["Car"]
        + counts["Motorcycle"]
        + counts["Bus"]
        + counts["Truck"]
    )

    total_objects = counts["Person"] + total_vehicles

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Display statistics
    y = 40

    cv2.putText(
        annotated_frame,
        f"Person: {counts['Person']}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y += 30

    cv2.putText(
        annotated_frame,
        f"Car: {counts['Car']}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y += 30

    cv2.putText(
        annotated_frame,
        f"Motorcycle: {counts['Motorcycle']}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y += 30

    cv2.putText(
        annotated_frame,
        f"Bus: {counts['Bus']}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y += 30

    cv2.putText(
        annotated_frame,
        f"Truck: {counts['Truck']}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y += 35

    cv2.putText(
        annotated_frame,
        f"TOTAL VEHICLES: {total_vehicles}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    y += 35

    cv2.putText(
        annotated_frame,
        f"TOTAL OBJECTS: {total_objects}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    # FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, y + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "IBVAP - Person & Vehicle Detection",
        annotated_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()