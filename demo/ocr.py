import numpy as np
from PIL import Image


def split_lines(img: Image.Image, cut: float = 0.12, pad: int = 9):
    """Split a page into tightly cropped text lines using the ink profile."""
    gray = np.array(img.convert("L"), dtype=float)
    ink = gray < min(gray.mean() - gray.std(), 180)
    profile = ink.sum(axis=1).astype(float)
    if profile.max() == 0:
        return [img]
    profile = np.convolve(profile, np.ones(3) / 3, mode="same")
    # Rows with little ink (stray ascenders and descenders) separate lines.
    rows = profile > cut * np.percentile(profile[profile > 0], 90)

    bands, start = [], None
    for y, on in enumerate(np.append(rows, False)):
        if on and start is None:
            start = y
        elif not on and start is not None:
            bands.append((start, y))
            start = None
    if not bands:
        return [img]
    typical = np.median([b - a for a, b in bands])

    lines = []
    for a, b in bands:
        if b - a < 0.4 * typical:
            continue
        top, bottom = max(0, a - pad), min(img.height, b + pad)
        cols = np.flatnonzero(ink[top:bottom].any(axis=0))
        left, right = max(0, cols[0] - pad), min(img.width, cols[-1] + pad)
        lines.append(img.crop((left, top, right, bottom)))
    return lines or [img]
