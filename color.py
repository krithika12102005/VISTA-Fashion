"""Dominant colour of a garment crop (GrabCut + k-means in HSV space)."""
import cv2
import numpy as np
from PIL import Image


def foreground_mask(bgr):
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * .05), int(h * .05), max(1, int(w * .9)), max(1, int(h * .9)))
    try:
        cv2.grabCut(bgr, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3,
                    cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = np.zeros((h, w), bool)
    if fg.mean() < .05:  # GrabCut failed: fall back to the centre of the crop
        fg = np.zeros((h, w), bool)
        fg[h // 4:max(h // 4 + 1, 3 * h // 4), w // 4:max(w // 4 + 1, 3 * w // 4)] = True
    return fg


def colour_name(h, s, v):
    """OpenCV ranges: H 0-179, S 0-255, V 0-255."""
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 200 else "grey"
    if 10 <= h < 25 and v < 160:
        return "brown"
    if 10 <= h < 35 and s < 100 and v >= 160:
        return "beige"
    for upper, name in [(8, "red"), (22, "orange"), (35, "yellow"), (85, "green"),
                        (100, "teal"), (130, "blue"), (145, "purple"), (170, "pink")]:
        if h < upper:
            return name
    return "red"


def dominant_colours(image: Image.Image, k=3):
    rgb = np.array(image.convert("RGB").resize((160, 160)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[foreground_mask(bgr)]
    # Hue is circular (0 and 179 are both red), so cluster on a colour wheel.
    angle = pixels[:, 0] * (2 * np.pi / 180)
    sat = pixels[:, 1].astype(float)
    feats = np.stack([sat * np.cos(angle), sat * np.sin(angle), pixels[:, 2]], 1)
    feats = feats.astype(np.float32)
    k = min(k, len(feats))
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(feats, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    shares = {}
    for i, (x, y, v) in enumerate(centres):
        hue = (np.degrees(np.arctan2(y, x)) % 360) / 2
        name = colour_name(hue, np.hypot(x, y), v)
        shares[name] = shares.get(name, 0) + float((labels == i).mean())
    return sorted(shares.items(), key=lambda kv: -kv[1])
