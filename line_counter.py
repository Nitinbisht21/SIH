import cv2
from ultralytics import YOLO
import time

model = YOLO("yolo26n.pt")

# --------------------------------------------------
# CLASSES
# --------------------------------------------------

TARGET_CLASSES = [0, 2, 3, 5, 7]

CLASS_NAMES = {
    0: "Person",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

VEHICLE_CLASSES = {2, 3, 5, 7}

# --------------------------------------------------
# CAMERA
# --------------------------------------------------

cap = cv2.VideoCapture("rtsp://192.168.1.7:8554")

if not cap.isOpened():
    print("Error: Could not open RTSP stream.")
    exit()

# --------------------------------------------------
# LINE SETTINGS
# --------------------------------------------------

line_height = 60
line_position = 50
line_length = 70

# 0 = IN
# 1 = OUT
direction = 0

# --------------------------------------------------
# TRACKING
# --------------------------------------------------

previous_positions = {}

counted_ids = set()

vehicle_count = 0

prev_time = time.time()


# --------------------------------------------------
# CONTROL WINDOW
# --------------------------------------------------

cv2.namedWindow("Line Controls", cv2.WINDOW_NORMAL)

cv2.createTrackbar(
    "Line Height",
    "Line Controls",
    line_height,
    100,
    lambda x: None
)

cv2.createTrackbar(
    "Line Position",
    "Line Controls",
    line_position,
    100,
    lambda x: None
)

cv2.createTrackbar(
    "Line Length",
    "Line Controls",
    line_length,
    100,
    lambda x: None
)

cv2.createTrackbar(
    "Direction (0=IN 1=OUT)",
    "Line Controls",
    direction,
    1,
    lambda x: None
)


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read RTSP frame.")
        break

    height, width = frame.shape[:2]

    # --------------------------------------------------
    # READ CONTROLS
    # --------------------------------------------------

    line_height = cv2.getTrackbarPos(
        "Line Height",
        "Line Controls"
    )

    line_position = cv2.getTrackbarPos(
        "Line Position",
        "Line Controls"
    )

    line_length = cv2.getTrackbarPos(
        "Line Length",
        "Line Controls"
    )

    direction = cv2.getTrackbarPos(
        "Direction (0=IN 1=OUT)",
        "Line Controls"
    )

    line_length = max(5, line_length)

    # --------------------------------------------------
    # CALCULATE LINE
    # --------------------------------------------------

    line_y = int(height * line_height / 100)

    line_width = int(width * line_length / 100)

    line_center_x = int(
        width * line_position / 100
    )

    line_x1 = line_center_x - line_width // 2
    line_x2 = line_center_x + line_width // 2

    # Keep line inside frame
    line_x1 = max(0, line_x1)
    line_x2 = min(width - 1, line_x2)

    # --------------------------------------------------
    # YOLO TRACKING
    # --------------------------------------------------

    results = model.track(
        frame,
        persist=True,
        classes=TARGET_CLASSES,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]

    annotated_frame = result.plot()

    # --------------------------------------------------
    # LINE COLOR / LABEL
    # --------------------------------------------------

    if direction == 0:

        line_color = (0, 255, 0)
        direction_text = "IN"

    else:

        line_color = (0, 0, 255)
        direction_text = "OUT"

    cv2.line(
        annotated_frame,
        (line_x1, line_y),
        (line_x2, line_y),
        line_color,
        4
    )

    cv2.putText(
        annotated_frame,
        f"{direction_text} LINE",
        (line_x1, max(30, line_y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        line_color,
        2
    )

    # --------------------------------------------------
    # TRACKED VEHICLES
    # --------------------------------------------------

    current_vehicle_ids = set()

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()

        track_ids = (
            result.boxes.id
            .int()
            .cpu()
            .tolist()
        )

        classes = (
            result.boxes.cls
            .int()
            .cpu()
            .tolist()
        )

        for box, track_id, class_id in zip(
            boxes,
            track_ids,
            classes
        ):

            # Only vehicles are counted
            if class_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(
                int,
                box
            )

            center_x = int(
                (x1 + x2) / 2
            )

            center_y = int(
                (y1 + y2) / 2
            )

            current_vehicle_ids.add(
                track_id
            )

            # Draw center point
            cv2.circle(
                annotated_frame,
                (center_x, center_y),
                5,
                (255, 255, 255),
                -1
            )

            previous_y = previous_positions.get(
                track_id
            )

            if previous_y is not None:

                crossed = False

                # --------------------------------------
                # IN
                # TOP → BOTTOM
                # --------------------------------------

                if direction == 0:

                    if (
                        previous_y < line_y
                        and center_y >= line_y
                        and line_x1 <= center_x <= line_x2
                    ):
                        crossed = True

                # --------------------------------------
                # OUT
                # BOTTOM → TOP
                # --------------------------------------

                else:

                    if (
                        previous_y > line_y
                        and center_y <= line_y
                        and line_x1 <= center_x <= line_x2
                    ):
                        crossed = True

                # --------------------------------------
                # COUNT
                # --------------------------------------

                if crossed and track_id not in counted_ids:

                    vehicle_count += 1

                    counted_ids.add(
                        track_id
                    )

                    print(
                        f"{direction_text}: "
                        f"{CLASS_NAMES[class_id]} "
                        f"ID {track_id}"
                    )

            previous_positions[
                track_id
            ] = center_y

    # --------------------------------------------------
    # FPS
    # --------------------------------------------------

    current_time = time.time()

    elapsed = current_time - prev_time

    if elapsed > 0:
        fps = 1 / elapsed
    else:
        fps = 0

    prev_time = current_time

    # --------------------------------------------------
    # INFORMATION PANEL
    # --------------------------------------------------

    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (300, 125),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"DIRECTION: {direction_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        line_color,
        2
    )

    cv2.putText(
        annotated_frame,
        f"VEHICLES: {len(current_vehicle_ids)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"COUNT: {vehicle_count}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------
    # DISPLAY
    # --------------------------------------------------

    cv2.imshow(
        "IBVAP - Single Direction Vehicle Monitoring",
        annotated_frame
    )

    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()