"""Draw rough shapes and have them snap to clean ones.

python snap.py            draw with the mouse
python snap.py --webcam   draw by pinching in front of the webcam
"""
import argparse
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from shapes import recognize

@dataclass
class Stroke:
    points: list = field(default_factory=list)  # the raw input, never changed
    color: tuple = (0, 0, 0)                    # OpenCV uses BGR, not RGB
    thickness: int = 3
    shape: dict | None = None                   # filled in when we snap

MIN_SIZE = 20    # strokes smaller than this many pixels are thrown away

# The tracker mixes up fingers when your wrist is out of the picture. So it sees
# the whole picture, but the window leaves out this much of the bottom.
HIDDEN_BOTTOM = 0.25

strokes = []     # finished strokes
current = None   # the one being drawn now

def draw_stroke(img, s):
    if s.shape is None:
        pts = np.array(s.points, dtype=np.int32)
        cv2.polylines(img, [pts], False, s.color, s.thickness)
    elif s.shape["kind"] == "line":
        cv2.line(img, s.shape["start"], s.shape["end"], s.color, s.thickness)

    elif s.shape["kind"] == "circle":
        cv2.circle(img, s.shape["center"], s.shape["radius"], s.color, s.thickness)

    else:  # triangle or rectangle: join the corners, True closes the shape
        cv2.polylines(img, [s.shape["corners"]], True, s.color, s.thickness)

def render(img):
    """Draw every stroke on top of img."""
    for s in strokes:
        draw_stroke(img, s)
    if current is not None:
        draw_stroke(img, current)

# The mouse and the webcam both draw through these three steps.

def start_stroke(point, color=(0, 0, 0)):
    global current
    current = Stroke(points=[point], color=color)

def move_stroke(point):
    if current is not None:
        current.points.append(point)

def end_stroke():
    global current
    if current is not None:
        width, height = np.ptp(current.points, axis=0)
        if max(width, height) > MIN_SIZE:      # ignore accidental dots
            current.shape = recognize(current.points)
            strokes.append(current)
        current = None

def handle_key(key):
    """Undo or clear. Return False when it's time to quit."""
    global current
    if key == ord("z") and strokes:
        strokes.pop()
    elif key == ord("c"):
        strokes.clear()
        current = None
    return key != ord("q")

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        start_stroke((x, y))
    elif event == cv2.EVENT_MOUSEMOVE:
        move_stroke((x, y))
    elif event == cv2.EVENT_LBUTTONUP:
        end_stroke()

def run_mouse():
    cv2.namedWindow("Snap")
    cv2.setMouseCallback("Snap", on_mouse)
    running = True
    while running:
        img = np.full((600, 800, 3), 255, np.uint8)
        render(img)
        cv2.imshow("Snap", img)
        running = handle_key(cv2.waitKey(10) & 0xFF)

def update_from_pen(pen):
    """Turn what the hand did in this frame into a stroke step."""
    if not pen.drawing:
        end_stroke()
    elif pen.pinching:
        if current is None:
            start_stroke(pen.position, color=(255, 0, 0))   # blue shows up on video
        else:
            move_stroke(pen.position)

def draw_pen(img, pen):
    if pen.position is None:
        return
    if pen.pinching:
        color = (0, 255, 0)     # green: drawing
    elif pen.drawing:
        color = (0, 255, 255)   # yellow: pinch lost, waiting for it
    else:
        color = (0, 0, 255)     # red: not drawing
    cv2.circle(img, pen.position, 10, color, -1)

def run_webcam():
    from hand import HandPen, find_hand, load_tracker   # slow, so only when needed

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open the webcam. Is another app using it?")
        return

    pen = HandPen()
    start = time.monotonic()
    last_ms = -1
    running = True
    with load_tracker() as tracker:
        while running:
            ok, frame = camera.read()
            if not ok:
                print("Lost the webcam picture.")
                break
            frame = cv2.flip(frame, 1)   # mirror it, so moving right goes right

            # the tracker needs every timestamp to be later than the one before
            last_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
            pen.update(find_hand(tracker, frame, last_ms), last_ms)
            update_from_pen(pen)

            visible = round(frame.shape[0] * (1 - HIDDEN_BOTTOM))
            frame = frame[:visible]
            render(frame)
            draw_pen(frame, pen)
            cv2.imshow("Snap", frame)
            running = handle_key(cv2.waitKey(1) & 0xFF)
    camera.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw rough shapes that snap to clean ones.")
    parser.add_argument("--webcam", action="store_true", help="draw by pinching in the air")
    if parser.parse_args().webcam:
        run_webcam()
    else:
        run_mouse()
    cv2.destroyAllWindows()
