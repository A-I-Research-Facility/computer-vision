This is a basic tutorial on usage of OpenCV

## image_processing.py
Modify image properties, e.g.:
* resize
* greyscale
* blur
* detect edges

## annotation.py
Annotate some text on and image

## detect_motion.py
1. Capture frames from video or camera feed
2. Find difference between 2 adjacent frames
3. If the difference is big, flag the event and record the frame, else ignore

## object_detection.py
Detect objects using Ultralytics YOLO v8 model
