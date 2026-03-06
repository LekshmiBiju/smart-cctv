import cv2
import os
import numpy as np

INPUT_FOLDER = "input_videos"
CLIPS_FOLDER = "output_clips"
OUTPUT_FOLDER = "output"

os.makedirs(CLIPS_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

video_files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".mp4")]

for video_file in video_files:

    video_path = os.path.join(INPUT_FOLDER, video_file)

    print("Processing:", video_file)

    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    bg_subtractor = cv2.createBackgroundSubtractorMOG2()

    clip_frames = []
    clips = []

    recording = False
    frame_buffer = []

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        mask = bg_subtractor.apply(frame)

        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_detected = False

        for contour in contours:

            area = cv2.contourArea(contour)

            # Ignore birds, shake, noise
            if area > 2000:
                motion_detected = True
                break

        if motion_detected:

            recording = True
            frame_buffer.append(frame)

        else:

            if recording and len(frame_buffer) > fps:

                clips.append(frame_buffer.copy())

            recording = False
            frame_buffer = []

    cap.release()

    # Combine clips
    output_name = os.path.splitext(video_file)[0] + "_processed.mp4"
    output_path = os.path.join(OUTPUT_FOLDER, output_name)

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    for clip in clips:
        for frame in clip:
            out.write(frame)

    out.release()

    print("Saved processed video:", output_name)

print("All videos processed.")