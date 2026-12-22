"""Webcam pen: tracks your hand and turns a pinch into pen strokes."""
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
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

class HandPen:
    """Remembers the pinch between frames. Call update() once per frame."""

    def __init__(self):
        self.pinching = False       # fingertips touching in this frame?
        self.drawing = False        # is the pen down? Stays True through short glitches
        self.position = None        # where the pen is, or None if no hand is seen
        self.ink = None             # the last point drawn
        self.last_pinch_ms = 0
        self.open_since_ms = None   # when the fingers were first seen open

    def update(self, hand, now_ms):
        self.pinching = hand is not None and is_pinching(hand, self.drawing)
        if self.pinching:
            pen = pen_position(hand)
            # smooth from the last inked point, but not across separate strokes
            self.position = self.ink = smooth(self.ink, pen) if self.drawing else pen
            self.drawing = True
            self.last_pinch_ms = now_ms
            self.open_since_ms = None
            return

        self.position = None if hand is None else pen_position(hand)
        if hand is None:
            self.open_since_ms = None
        elif self.open_since_ms is None:
            self.open_since_ms = now_ms
        released = (self.open_since_ms is not None
                    and now_ms - self.open_since_ms > RELEASE_MS)
        if released or now_ms - self.last_pinch_ms > LOST_MS:
            self.drawing = False
