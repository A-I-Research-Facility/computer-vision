import cv2
from ultralytics import YOLO

# use the pre trained nano v8 model
model = YOLO("yolov8n.pt")

image = cv2.imread("man.jpg")

result = model(image)

annotated_image = result[0].plot()

cv2.imshow("annotated image", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
