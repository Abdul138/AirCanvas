# AirCanvas

A drawing canvas that turns rough, hand-drawn strokes into clean shapes. Draw with the mouse, or in the air by pinching your thumb and index finger in front of a webcam.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
python snap.py                 # draw with the mouse
python snap.py --webcam        # draw in the air
```

The first webcam run downloads an 8 MB hand-tracking model.

| Input | Action |
|---|---|
| Left mouse drag | Draw (mouse) |
| Pinch thumb and index finger, then move | Draw (webcam) |
| Open your fingers | Finish the stroke (webcam) |
| `z` | Undo |
| `c` | Clear |
| `q` | Quit |

## How shape snapping works

1. Strokes whose ends are far apart compared to the path drawn become lines.
2. For closed strokes, overshooting ends are trimmed off.
3. A triangle, a rectangle and an ellipse are each fitted to the stroke's outline.
4. The shape that overlaps the stroke best wins. A circle must also clearly beat a loose four-cornered outline, or the stroke becomes a rectangle.
5. If nothing overlaps by at least 80%, the stroke stays as drawn.

`shapes.py` handles recognition and only needs a list of points, so it doesn't depend on where they come from. `snap.py` handles the window, input and drawing. `hand.py` tracks the hand and turns a pinch into pen strokes.

## Roadmap

- [x] Draw with the mouse
- [x] Recognise lines, circles, triangles and rectangles
- [x] Replace rough strokes with clean shapes
- [ ] Measure accuracy on real hand-drawn strokes
- [x] Draw in the air using a webcam
- [ ] Gestures, colours and saving
