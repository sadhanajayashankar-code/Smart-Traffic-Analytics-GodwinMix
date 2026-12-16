
import cv2
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "input_videos",
    "1192116-hd_1280_720_30fps.mp4"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "output_videos",
    "human_and_motion_detection.mp4"
)

# Open input video
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

print("Video opened successfully!")

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30

# Create output folder
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

if not out.isOpened():
    print("Error: Could not create output video.")
    cap.release()
    exit()

# Background subtraction for moving objects
background = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=40,
    detectShadows=False
)

# HOG human detector
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

print("Human and moving-object detection started!")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # 1. Detect moving regions
    mask = background.apply(frame)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    moving_count = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        if area > 1500:
            x, y, w, h = cv2.boundingRect(contour)

            moving_count += 1

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Moving Object",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # 2. Detect pedestrians
    people, weights = hog.detectMultiScale(
        frame,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05
    )

    people_count = len(people)

    for (x, y, w, h) in people:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            "Human",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    # 3. Display counts
    cv2.putText(
        frame,
        f"People detected: {people_count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"Moving regions: {moving_count}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Save and display
    out.write(frame)

    cv2.imshow("Human and Moving Object Detection", frame)
    cv2.imshow("Motion Mask", mask)

    if cv2.waitKey(max(1, round(1000 / fps))) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

print("Detection completed!")
print("Output saved at:", OUTPUT_PATH)
