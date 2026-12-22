"""Webcam test: show a dot on the tip of your index finger. Press q to quit."""
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
INDEX_TIP = 8    # MediaPipe numbers 21 points on the hand; 8 is this fingertip

def load_tracker():
    """Create the hand tracker, downloading its model file the first time."""
    if not MODEL.exists():
        print("Downloading the hand-tracking model...")
        part = MODEL.with_suffix(".part")   # so a failed download isn't kept
        urllib.request.urlretrieve(MODEL_URL, part)
        part.rename(MODEL)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1)
    return vision.HandLandmarker.create_from_options(options)

def find_fingertip(tracker, frame, timestamp_ms):
    """Return the index fingertip as (x, y) pixels, or None if no hand is seen."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV uses BGR
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = tracker.detect_for_video(image, timestamp_ms)
    if not result.hand_landmarks:
        return None
    tip = result.hand_landmarks[0][INDEX_TIP]
    height, width = frame.shape[:2]
    return int(tip.x * width), int(tip.y * height)   # tip.x and tip.y are 0 to 1

def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open the webcam. Is another app using it?")
        return

    start = time.monotonic()
    last_ms = -1
    with load_tracker() as tracker:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Lost the webcam picture.")
                break
            frame = cv2.flip(frame, 1)   # mirror it, so moving right goes right

            # the tracker needs every timestamp to be later than the one before
            last_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
            tip = find_fingertip(tracker, frame, last_ms)
            if tip is not None:
                cv2.circle(frame, tip, 10, (0, 0, 255), -1)

            cv2.imshow("Hand", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
