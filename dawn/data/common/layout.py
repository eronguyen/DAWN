"""The observation layouts: the main and the wrist view, each letterboxed into a square
`side x side` slot, either side by side or one above the other.

    pair    MAIN | WRIST                side x 2 side   (256: 256 x 512, SD1.5 latents 32 x 64)
    stack   MAIN                        2 side x side   (256: 512 x 256, latents 64 x 32)
            ----
            WRIST

Views are letterboxed into their slot (never stretched): a square view (CALVIN) fills it, a
wider one (DROID 16:9) gets black bars above and below. A missing or dropped wrist view is
pure black. Augment the views before composing so that the black stays black.
"""

import cv2
import numpy as np

LAYOUTS = ("pair", "stack")
SIDE = 256


def check_layout(layout):
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    return layout


def observation_shape(side=SIDE, layout="pair"):
    """(height, width) of the observation."""
    side = int(side)
    return (side, 2 * side) if check_layout(layout) == "pair" else (2 * side, side)


def view_slots(height, width):
    """(top, left, side, side) of the main and the wrist slot in an observation of this shape:
    a pair if it is twice as wide as high, a stack if twice as high as wide."""
    if width == 2 * height:
        return [(0, 0, height, height), (0, height, height, height)]
    if height == 2 * width:
        return [(0, 0, width, width), (width, 0, width, width)]
    raise ValueError(f"a {height} x {width} observation is neither a pair nor a stack")


def view_boxes(height, width, aspect=1.0):
    """(top, left, height, width) of the main and the wrist content inside their slots, for
    views of the given width / height ratio (CALVIN: 1)."""
    boxes = []
    for top, left, side, _ in view_slots(height, width):
        scale = min(side / aspect, side)
        w, h = max(1, round(aspect * scale)), max(1, round(scale))
        boxes.append((top + (side - h) // 2, left + (side - w) // 2, h, w))
    return boxes


def letterbox(img, w, h):
    """Resize keeping aspect ratio, centred in a w x h black image. None -> black."""
    out = np.zeros((h, w, 3), np.uint8)
    if img is None:
        return out
    img = np.asarray(img)
    if img.dtype != np.uint8:
        raise ValueError("expect uint8 RGB HxWx3")
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * s)), max(1, round(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    r = cv2.resize(np.ascontiguousarray(img), (nw, nh), interpolation=interp)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = r
    return out


def compose(main, wrist=None, side=SIDE, layout="pair"):
    """The observation, uint8 [*observation_shape(side, layout), 3]."""
    views = [letterbox(main, side, side), letterbox(wrist, side, side)]
    return np.hstack(views) if check_layout(layout) == "pair" else np.vstack(views)
