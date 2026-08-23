import cv2

url = "rtsp://192.168.1.7:8554"

print("Opening RTSP stream...")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("FAILED: OpenCV could not open RTSP stream.")
    exit()

print("SUCCESS: RTSP stream opened.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("FAILED: Could not read frame.")
        break

    cv2.imshow("RTSP Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()