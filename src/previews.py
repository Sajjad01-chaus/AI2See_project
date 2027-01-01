"""Small, local JPEGs for checking shortlisted frames after indexing."""

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

Pixels = NDArray[np.uint8]


def pack(image: Image.Image) -> bytes:
    scale = min(1.0, 640 / max(image.size))
    size = tuple(max(1, round(n * scale)) for n in image.size)
    pixels = cv2.resize(np.asarray(image), (size[0], size[1]), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", pixels[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not store search preview")
    return data.tobytes()


def unpack(data: bytes) -> Pixels:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape[:2]) > 640:
        raise ValueError("Damaged search preview. Rebuild the index.")
    return np.asarray(image[:, :, ::-1], dtype=np.uint8)
