import cv2
import numpy as np

# A circle must beat the best four-cornered outline by this much. Raise it if
# rough rectangles become circles; lower it if circles become rectangles.
CIRCLE_LEAD = 0.05

def trim_ends(pts):
    """Cut off tails: join the stroke where its start and end come closest."""
    n = max(2, len(pts) // 4)
    first, last = pts[:n], pts[-n:]
    dist = np.linalg.norm(first[:, None] - last[None, :], axis=2)
    i, j = np.unravel_index(dist.argmin(), dist.shape)
    return pts[i:len(pts) - n + j + 1]

def match_area(corners, area):
    """Resize a shape around its middle so it has the given area."""
    center = corners.mean(axis=0)
    scale = np.sqrt(area / cv2.contourArea(corners))
    return (center + (corners - center) * scale).astype(np.float32)

def fit_polygon(hull, sides):
    """Simplify the outline until this many corners are left, or return None."""
    perimeter = cv2.arcLength(hull, True)
    for tolerance in np.arange(0.01, 0.20, 0.0025):
        corners = cv2.approxPolyDP(hull, tolerance * perimeter, True)
        if len(corners) <= sides:
            break
    if len(corners) != sides:
        return None
    return match_area(corners.reshape(-1, 2), cv2.contourArea(hull))

def fit_ellipse(hull):
    """Return center, stretch (1.0 = circle) and outline of the best ellipse."""
    m = cv2.moments(hull)
    center = np.array([m["m10"], m["m01"]]) / m["m00"]
    spread = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    values, directions = np.linalg.eigh(spread)
    axes = 2 * np.sqrt(values)
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    outline = center + (np.column_stack([np.cos(t), np.sin(t)]) * axes) @ directions.T
    return center, axes[1] / axes[0], outline.astype(np.float32)

def overlap(a, b):
    """1.0 = the two outlines match exactly, 0.0 = they don't touch."""
    shared, _ = cv2.intersectConvexConvex(a, b)
    return shared / (cv2.contourArea(a) + cv2.contourArea(b) - shared)

def recognize(points):
    """Take a list of (x, y) pixel points. Return a shape dict or None."""
    pts = np.array(points, dtype=np.float32)
    length = cv2.arcLength(pts, False)
    if length == 0:
        return None

    # ends far apart compared to the path drawn: a straight line
    if np.linalg.norm(pts[0] - pts[-1]) / length > 0.9:
        return {"kind": "line", "start": points[0], "end": points[-1]}

    pts = trim_ends(pts)
    if np.linalg.norm(pts[0] - pts[-1]) / length > 0.2:   # open squiggle
        return None

    # the hull is the outline you'd get from a rubber band around the stroke
    hull = cv2.convexHull(pts)
    area = cv2.contourArea(hull)
    if area < 100 or cv2.contourArea(pts) / area < 0.85:  # tiny, or a scribble
        return None

    # fit every shape, then keep the one that overlaps the stroke best
    triangle = fit_polygon(hull, 3)
    rectangle = match_area(cv2.boxPoints(cv2.minAreaRect(hull)), area)
    center, stretch, ellipse = fit_ellipse(hull)
    scores = {
        "triangle": 0.0 if triangle is None else overlap(hull, triangle),
        "rectangle": overlap(hull, rectangle),
        "circle": overlap(hull, ellipse),
    }
    kind = max(scores, key=scores.get)

    # rounded, uneven rectangles can look like circles, so check for 4 corners
    if kind == "circle":
        four_sided = fit_polygon(hull, 4)
        if four_sided is not None:
            scores["four corners"] = overlap(hull, four_sided)
            if scores["circle"] - scores["four corners"] < CIRCLE_LEAD:
                kind = "rectangle"
    print(kind, {k: round(float(v), 2) for k, v in scores.items()})

    if max(scores.values()) < 0.8:   # nothing fits well enough
        return None
    if kind == "circle":
        if stretch > 2:          # a long oval, not a circle
            return None
        x, y = center
        return {"kind": "circle", "center": (round(x), round(y)),
                "radius": round(np.sqrt(area / np.pi))}
    corners = triangle if kind == "triangle" else rectangle
    return {"kind": kind, "corners": np.round(corners).astype(np.int32)}
