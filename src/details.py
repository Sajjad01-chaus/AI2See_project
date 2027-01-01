"""Sparse high-resolution views on the existing sampling grid."""

import re
from collections.abc import Iterator
from itertools import batched

import numpy as np
from PIL import Image

from .actions import HUMAN
from .encoder import Images, Matrix
from .video import Frame

INTERVAL = 10
VIEWS = 45
LOCATION = re.compile(
    r"\s+(?:(?:sitting|resting|lying|placed|located|standing|laid out)\s+)?"
    r"(?:on|at|by|near|beside|behind|in|next to|under|above|below|against)\s+",
    re.I,
)


def subject(text: str) -> str | None:
    """Keep a short object phrase before a location, without the surrounding scene."""
    parts = LOCATION.split(text, maxsplit=1)
    if len(parts) != 2 or HUMAN.search(text.lower()):
        return None
    name = re.sub(r"^(?:there is|there's|there are)\s+", "", parts[0].strip(), flags=re.I)
    if (
        not name
        or len(name.split()) > 7
        or re.search(
            r"\b(?:walking|driving|moving|passing|riding|crossing|running|wearing|holding|after|before)\b",
            name,
            re.I,
        )
    ):
        return None
    return name


def bonus(fine: Matrix, vector: Matrix) -> Matrix:
    peaks = (fine @ vector).max(axis=1)
    return np.asarray(0.5 * np.clip(peaks - np.median(peaks), 0, 0.08), dtype=np.float32)


def anchor(frame: Frame, previous: Frame | None) -> bool:
    return (
        previous is None
        or previous.video_id != frame.video_id
        or int(previous.time_s // INTERVAL) != int(frame.time_s // INTERVAL)
    )


def anchors(frames: list[Frame]) -> list[int]:
    return [i for i, f in enumerate(frames) if anchor(f, frames[i - 1] if i else None)]


def windows(size: tuple[int, int]) -> Iterator[tuple[int, int, int, int]]:
    w, h = size
    cols, rows = (9, 5) if w >= h else (5, 9)
    side = max(1, round(1.25 * max(w / cols, h / rows)))
    width, height = min(w, side), min(h, side)
    for y in np.linspace(0, h - height, rows).round().astype(int):
        for x in np.linspace(0, w - width, cols).round().astype(int):
            yield int(x), int(y), int(x + width), int(y + height)


def encode(image: Image.Image, encoder: Images, batch_size: int) -> Matrix:
    patches = (image.crop(box) for box in windows(image.size))
    return np.concatenate([encoder.encode(batch) for batch in batched(patches, batch_size)])
