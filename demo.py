from ultralytics import YOLO
import numpy as np
import cv2

# Load pretrained YOLOv8n (auto-downloads on first run, no training needed)
model = YOLO("yolov8n.pt")

# Stores last known (x, y) position for each tracked person ID
track_history = {}

# ---- CHANGE THIS PATH to point to your downloaded video ----
VIDEO_PATH = "videos/clip3.mp4"

# ---- Display window size (fits any screen) ----
DISPLAY_WIDTH = 900   # change if you want it bigger/smaller

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"ERROR: Could not open video at {VIDEO_PATH}")
    print("Check the file path and make sure the video file exists.")
    exit()

# Make the window resizable and positioned at top-left
cv2.namedWindow("Suraksha Setu - Demo", cv2.WINDOW_NORMAL)
cv2.moveWindow("Suraksha Setu - Demo", 50, 50)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video reached.")
        break

    frame_count += 1

    # ---- Resize frame to fit screen, preserving aspect ratio ----
    h, w = frame.shape[:2]
    scale = DISPLAY_WIDTH / w
    new_h = int(h * scale)
    frame = cv2.resize(frame, (DISPLAY_WIDTH, new_h))

    # Run detection + tracking, only for class 0 = "person"
    results = model.track(frame, persist=True, classes=[0], verbose=False)

    vectors = []

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xywh.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, tid in zip(boxes, ids):
            x, y = float(box[0]), float(box[1])

            if tid in track_history:
                prev_x, prev_y = track_history[tid]
                vectors.append((x - prev_x, y - prev_y))

            track_history[tid] = (x, y)

    # ---- Risk scoring: density x divergence ----
    risk = 0.0
    divergence = 0.0
    density = len(vectors)

    if density > 1:
        angles = [np.arctan2(v[1], v[0]) for v in vectors]
        opposing_pairs = 0
        total_pairs = 0

        for i in range(len(angles)):
            for j in range(i + 1, len(angles)):
                total_pairs += 1
                if np.cos(angles[i] - angles[j]) < -0.3:
                    opposing_pairs += 1

        if total_pairs > 0:
            divergence = opposing_pairs / total_pairs

        risk = density * divergence

    # ---- Visualize ----
    annotated = results[0].plot()

    if risk < 1.0:
        color = (0, 200, 0)
    elif risk < 3.0:
        color = (0, 200, 200)
    else:
        color = (0, 0, 255)

    cv2.putText(annotated, f"People: {density}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated, f"Divergence: {divergence:.2f}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated, f"RISK: {risk:.2f}", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Suraksha Setu - Demo", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Done. Processed {frame_count} frames.")
