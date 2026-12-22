"""Webcam test: pinch your thumb and index finger to draw. c clears, q quits."""
import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

# MediaPipe numbers 21 points on the hand; these are the ones we use
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE = 0, 4, 8, 9

# Thumb-to-index gap, as a fraction of palm length. Stopping needs a wider gap
# than starting, so a gap near the limit doesn't flicker on and off.
PINCH_START = 0.25
PINCH_STOP = 0.40
RELEASE_MS = 400      # fingers must be seen open this long to end the stroke, so
                      # brief tracking mistakes don't break the line
LOST_MS = 1000        # wait longer if the hand vanishes: fast movement blurs it,
                      # which doesn't mean you let go
SMOOTHING = 0.5       # 0 is no smoothing; closer to 1 is smoother but lags more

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

def find_hand(tracker, frame, timestamp_ms):
    """Return the hand's 21 points as (x, y) pixels, or None if no hand is seen."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV uses BGR
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = tracker.detect_for_video(image, timestamp_ms)
    if not result.hand_landmarks:
        return None
    height, width = frame.shape[:2]   # p.x and p.y below are 0 to 1
    return [(int(p.x * width), int(p.y * height)) for p in result.hand_landmarks[0]]

def is_pinching(hand, was_pinching):
    """Are the thumb and index fingertips touching?"""
    gap = math.dist(hand[THUMB_TIP], hand[INDEX_TIP])
    palm = math.dist(hand[WRIST], hand[MIDDLE_KNUCKLE])
    limit = PINCH_STOP if was_pinching else PINCH_START
    return gap < limit * palm

def pen_position(hand):
    """Halfway between the two fingertips, so one misplaced tip matters less."""
    (x1, y1), (x2, y2) = hand[THUMB_TIP], hand[INDEX_TIP]
    return (x1 + x2) // 2, (y1 + y2) // 2

def smooth(previous, new):
    """Move only part of the way to the new point, which evens out shaking."""
    return tuple(round(SMOOTHING * a + (1 - SMOOTHING) * b)
                 for a, b in zip(previous, new))

def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open the webcam. Is another app using it?")
        return

    start = time.monotonic()
    last_ms = -1
    strokes = []        # each stroke is a list of points; the last may be unfinished
    drawing = False     # is the last stroke still open?
    last_pinch_ms = 0
    open_since_ms = None   # when the fingers were first seen open
    with load_tracker() as tracker:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Lost the webcam picture.")
                break
            frame = cv2.flip(frame, 1)   # mirror it, so moving right goes right

            # the tracker needs every timestamp to be later than the one before
            last_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
            hand = find_hand(tracker, frame, last_ms)
            pinching = hand is not None and is_pinching(hand, drawing)
            if pinching:
                last_pinch_ms = last_ms
                open_since_ms = None
                pen = pen_position(hand)
                if drawing:
                    strokes[-1].append(smooth(strokes[-1][-1], pen))
                else:
                    strokes.append([pen])            # like pressing the mouse button
                    drawing = True
            else:
                if hand is None:
                    open_since_ms = None
                elif open_since_ms is None:
                    open_since_ms = last_ms
                released = (open_since_ms is not None
                            and last_ms - open_since_ms > RELEASE_MS)
                if released or last_ms - last_pinch_ms > LOST_MS:
                    drawing = False                  # like letting go of it

            for points in strokes:
                cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, (255, 0, 0), 3)
            if hand is not None:
                if pinching:
                    color = (0, 255, 0)     # green: drawing
                elif drawing:
                    color = (0, 255, 255)   # yellow: pinch lost, waiting for it
                else:
                    color = (0, 0, 255)     # red: not drawing
                cv2.circle(frame, pen_position(hand), 10, color, -1)

            cv2.imshow("Hand", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                strokes.clear()
                drawing = False    # if still pinching, start a new stroke
            elif key == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
