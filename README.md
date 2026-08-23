# IBVAP — Vehicle Detection Module

## Goal
SIH 2026 Problem Statement 26187 — build AI video analytics using existing CCTV.

## Run
```powershell
venv\Scripts\activate
pip install ultralytics opencv-python
python line_counter.py
```

## Current Stack
- Python
- OpenCV
- Ultralytics YOLO26n
- ByteTrack
- RTSP/IP camera

## Working
- Vehicle detection
- Vehicle classification: Car, Motorcycle, Bus, Truck
- Person detection
- Object tracking with IDs
- Vehicle counting
- Single-direction IN/OUT counting
- Adjustable virtual line:
  - Height
  - Left/right position
  - Length

## Current Input
Phone RTSP stream:
```text
rtsp://192.168.1.7:8554
```

VLC can play the stream. The laptop webcam is blurry, so the next test will use an actual CCTV/traffic video.

## Main Files
```text
test.py
webcam.py
tracking.py
line_counter.py
rtsp_test.py
yolo26n.pt
```


## Current Pipeline
```text
CCTV/Video
   ↓
YOLO26n
   ↓
Vehicle Detection
   ↓
ByteTrack
   ↓
Virtual Line
   ↓
Vehicle Count
```

## Next Step
Test the system on the actual CCTV video and tune detection, tracking, line position, direction, and performance.

## Later
- ANPR
- Virtual-fence intrusion detection
- Alerts
- Event logging
- Dashboard
- Multi-camera support
