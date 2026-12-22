import cv2
import numpy as np
from dataclasses import dataclass, field

from shapes import recognize

@dataclass
class Stroke:
    points: list = field(default_factory=list)  # the raw input, never changed
    color: tuple = (0, 0, 0)                    # OpenCV uses BGR, not RGB
    thickness: int = 3
    shape: dict | None = None                   # filled in when we snap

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

def render():
    img = np.full((600, 800, 3), 255, np.uint8)
    for s in strokes:
        draw_stroke(img, s)
    if current is not None:
        draw_stroke(img, current)
    return img

def on_mouse(event, x, y, flags, param):
    global current
    if event == cv2.EVENT_LBUTTONDOWN:
        current = Stroke(points=[(x, y)])
    elif event == cv2.EVENT_MOUSEMOVE and current is not None:
        current.points.append((x, y))
    elif event == cv2.EVENT_LBUTTONUP and current is not None:
        if len(current.points) > 10:
            strokes.append(current)
            current.shape = recognize(current.points)
        current = None

cv2.namedWindow("Snap")
cv2.setMouseCallback("Snap", on_mouse)

while True:
    cv2.imshow("Snap", render())
    key = cv2.waitKey(10) & 0xFF
    if key == ord("z") and strokes:
        strokes.pop()
    elif key == ord("c"):
        strokes.clear()
    elif key == ord("q"):
        break

cv2.destroyAllWindows()