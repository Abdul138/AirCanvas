# AirCanvas

A drawing canvas that turns rough, hand-drawn strokes into clean shapes. It works with the mouse today; the goal is to draw in the air with a fingertip tracked by a webcam.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
python snap.py
```

| Input | Action |
|---|---|
| Left mouse drag | Draw |
| `z` | Undo |
| `c` | Clear |
| `q` | Quit |

## How shape snapping works

1. Strokes whose ends are far apart compared to the path drawn become lines.
2. For closed strokes, overshooting ends are trimmed off.
3. A triangle, a rectangle and an ellipse are each fitted to the stroke's outline.
4. The shape that overlaps the stroke best wins. If nothing overlaps by at least 80%, the stroke stays as drawn.

`shapes.py` handles recognition and only needs a list of points, so it doesn't depend on where they come from. `snap.py` handles the window, input and drawing.

## Roadmap

- [x] Draw with the mouse
- [x] Recognise lines, circles, triangles and rectangles
- [x] Replace rough strokes with clean shapes
- [ ] Measure accuracy on real hand-drawn strokes
- [ ] Draw with a fingertip using a webcam
- [ ] Gestures, colours and saving
