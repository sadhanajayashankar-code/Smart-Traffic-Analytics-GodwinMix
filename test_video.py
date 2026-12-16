
import cv2

# Locate our video
video_path = "input_videos/1192116-hd_1280_720_30fps.mp4"

# Open the video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video!")

else:
    print("Video started successfully!")
    print("Press Q to close the video.")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Display the video
        cv2.imshow("My First OpenCV Video", frame)

        # Wait for the next frame
        if cv2.waitKey(33) & 0xFF == ord('q'):
            break

# Close everything
cap.release()
cv2.destroyAllWindows()

print("Video playback finished!")
