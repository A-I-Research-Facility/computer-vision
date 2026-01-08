import cv2

# capture frames from live feed
# to capture frames from a video file, replace '0' with video name
capture = cv2.VideoCapture(0)

frames = []
frame_count = 0

last_saved = -50

# define number of frames to measure difference
frame_gap = 5

while True:
    ret, frame = capture.read()

    # exit if nothing is captured in a frame
    if not ret:
        print("Camera feed is empty")
        break

    # convert the frame to gray scale and append to frames list
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frames.append(gray_frame)

    # remove first frame from list if count > gap
    if len(frames) > frame_gap + 1:
        frames.pop(0)

    # annotate the frame
    cv2.putText(
        frame,
        f"Frame count : {frame_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    if len(frames) > frame_gap:
        # calculate difference between first and last frame in list
        diff = cv2.absdiff(frames[0], frames[-1])

        # add threshold min: 30, max: 255
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        # find clusters of pixels that show max change
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # draw rectangle around contours with area > 500
        for c in contours:
            if cv2.contourArea(c) < 5000:
                continue

            x, y, w, h = cv2.boundingRect(c)

            # draw a white rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)

        # if motion is detected, this will be True, else False
        motion = any(cv2.contourArea(c) > 5000 for c in contours)

        # if motion detected, save the frame
        if motion and frame_count - last_saved > 50:
            cv2.putText(
                frame,
                "Motion detected",
                (10, 60),
                cv2.FONT_HERSHEY_COMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            cv2.imwrite(f"frames/motion_frame_{frame_count:04d}.jpg", frame)
            last_saved = frame_count
            print(f"Saved: motion_frame_{frame_count:04d}.jpg")

        cv2.imshow("Motion detection", frame)

        frame_count += 1

        # press Esc key to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

# stop capturing the video feed
capture.release()

# close all open windows
cv2.destroyAllWindows()
