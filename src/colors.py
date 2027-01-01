"""Evidence for explicit requests for bright, saturated colors."""

import cv2
import numpy as np
from PIL import Image

from .encoder import Matrix

HUES = {
    "red": 0,
    "orange": 15,
    "yellow": 30,
    "green": 60,
    "cyan": 90,
    "blue": 115,
    "purple": 140,
    "pink": 165,
}
WINDOW = 8


def vivid(image: Image.Image) -> Matrix:
    rgb = cv2.resize(np.asarray(image), (480, 270), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    hue = h.astype(np.int16)
    bright = (s >= 110) & (v >= 145)
    counts = []
    for center in HUES.values():
        distance = np.abs(hue - center)
        pixels = bright & (np.minimum(distance, 180 - distance) <= 9)
        summed = cv2.boxFilter(
            pixels.astype(np.uint8),
            cv2.CV_16U,
            (WINDOW, WINDOW),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        counts.append(summed.max())
    return np.asarray(counts, dtype=np.float32)
