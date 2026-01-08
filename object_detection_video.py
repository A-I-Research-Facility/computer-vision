import cv2
from ultralytics import YOLO

# capture live camera feed
# replace '0' with video file name to detect from video
capture = cv2.VideoCapture(0)

# define model for object detection
model = YOLO("yolov8n.pt")

while True:
    ret, frame = capture.read()

    if not ret:
        print("Camera feed is empty")
        break

    result = model(frame)
    annotated_frame = result[0].plot()
    cv2.imshow("Live camera feed", annotated_frame)

    # press Esc key to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# stop the live feed
capture.release()

# close all windows
cv2.destroyAllWindows()
