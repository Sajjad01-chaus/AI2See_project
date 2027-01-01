import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image


@dataclass(frozen=True, slots=True)
class Frame:
    video_id: str
    time_s: float
    number: int


def sources(directory: Path) -> dict[str, Path]:
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Expected MP4 files with unique stems")
    return {p.stem: p for p in paths}


def rgb(frame: NDArray[np.uint8]) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def sample(path: Path, rate: float) -> Iterator[tuple[Frame, Image.Image]]:
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Sampling FPS must be finite and positive")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path.name}")
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        number, tick = 0, 0
        previous = -1.0
        while cap.grab():
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or pts <= previous:
                raise ValueError(f"Invalid presentation timestamp in {path.name} at frame {number}")
            previous = pts
            if number == 0:
                origin = pts
            elapsed = pts - origin
            if elapsed * rate + 1e-7 >= tick:
                ok, pixels = cap.retrieve()
                if not ok:
                    raise ValueError(f"Decode failure in {path.name} at frame {number}")
                yield (
                    Frame(path.stem, round(elapsed, 6), number),
                    rgb(np.asarray(pixels, dtype=np.uint8)),
                )
                tick = math.floor(elapsed * rate + 1e-7) + 1
            number += 1
        if number == 0 or (expected > 0 and number < expected):
            raise ValueError(f"Incomplete {path.name}: decoded {number} of {expected} frames")
    finally:
        cap.release()


def read_frame(path: Path, number: int) -> Image.Image:
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES, number):
            ok, pixels = cap.read()
            if ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == number + 1:
                return rgb(np.asarray(pixels, dtype=np.uint8))
        raise ValueError(f"Cannot retrieve {path.name} frame {number}")
    finally:
        cap.release()
