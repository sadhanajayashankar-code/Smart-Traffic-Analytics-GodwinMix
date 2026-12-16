
import cv2
import os
import pandas as pd
from ultralytics import YOLO

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_PATH = os.path.join(
    BASE_DIR, "input_videos",
    "1192116-hd_1280_720_30fps.mp4"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "output_videos",
    "traffic_analytics.mp4"
)

CSV_PATH = os.path.join(
    BASE_DIR, "output_videos",
    "traffic_counts.csv"
)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not out.isOpened():
    raise RuntimeError("Cannot create output video")

# Vehicle classes
vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

vehicle_counts = {
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Truck": 0
}

previous_positions = {}
counted_ids = set()

count_line_y = height // 2
total_crossings = 0
frame_number = 0
current_people = 0

print("Smart Traffic Analytics Started!")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.35,
            verbose=False
        )

        current_vehicles = 0
        current_people = 0

        result = results[0]

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            ids = result.boxes.id.cpu().numpy().astype(int)

            for box, cls, track_id in zip(boxes, classes, ids):

                x1, y1, x2, y2 = map(int, box)
                center_y = (y1 + y2) // 2

                if cls in vehicle_classes:

                    label = vehicle_classes[cls]
                    color = (0, 255, 0)
                    current_vehicles += 1

                    if track_id in previous_positions:
                        previous_y = previous_positions[track_id]

                        crossed = (
                            previous_y < count_line_y <= center_y
                            or previous_y > count_line_y >= center_y
                        )

                        if crossed and track_id not in counted_ids:
                            vehicle_counts[label] += 1
                            total_crossings += 1
                            counted_ids.add(track_id)

                    previous_positions[track_id] = center_y

                elif cls == 0:
                    label = "Person"
                    color = (255, 0, 0)
                    current_people += 1

                else:
                    continue

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), color, 2
                )

                cv2.putText(
                    frame,
                    f"{label} ID:{track_id}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2
                )

        # Traffic status
        if current_vehicles < 5:
            traffic_status = "LOW"
        elif current_vehicles < 12:
            traffic_status = "MEDIUM"
        else:
            traffic_status = "HIGH"

        # Counting line
        cv2.line(
            frame,
            (0, count_line_y),
            (width, count_line_y),
            (0, 255, 255), 2
        )

        # Display statistics
        display_text = [
            f"Cars: {vehicle_counts['Car']}",
            f"Motorcycles: {vehicle_counts['Motorcycle']}",
            f"Buses: {vehicle_counts['Bus']}",
            f"Trucks: {vehicle_counts['Truck']}",
            f"People in frame: {current_people}",
            f"Total crossings: {total_crossings}",
            f"Traffic: {traffic_status}"
        ]

        for index, text in enumerate(display_text):
            cv2.putText(
                frame, text,
                (20, 35 + index * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2
            )

        out.write(frame)

        # Preview
        cv2.imshow("Smart Traffic Analytics", frame)

        if cv2.waitKey(max(1, round(1000 / fps))) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    out.release()
    cv2.destroyAllWindows()

# Save CSV AFTER processing
data = pd.DataFrame([{
    "Car": vehicle_counts["Car"],
    "Motorcycle": vehicle_counts["Motorcycle"],
    "Bus": vehicle_counts["Bus"],
    "Truck": vehicle_counts["Truck"],
    "Total Crossings": total_crossings,
    "People in Final Frame": current_people,
    "Frames Processed": frame_number
}])

data.to_csv(CSV_PATH, index=False)

print("\nDetection completed!")
print("Vehicle counts:", vehicle_counts)
print("Total crossings:", total_crossings)
print("CSV saved:", CSV_PATH)
print("Video saved:", OUTPUT_PATH)
