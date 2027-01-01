"""Open-vocabulary verification on a single shortlisted preview."""

from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from .colors import HUES
from .encoder import Matrix, Text
from .previews import Pixels
from .weights import world_asset


@dataclass(frozen=True)
class Region:
    confidence: float
    box: tuple[int, int, int, int]

    def crop(self, image: Pixels) -> Pixels:
        x, y, right, bottom = self.box
        return image[y:bottom, x:right]


class Detector(Protocol):
    def locate(self, image: Pixels, phrase: str) -> Region: ...


def top_region(output: Matrix, w: int, h: int) -> Region:
    if (
        output.ndim != 2
        or output.shape[0] != 6
        or not output.shape[1]
        or not np.isfinite(output).all()
    ):
        raise ValueError("Invalid object detector output")
    x, y, width, height, score, _ = output[:, int(output[4].argmax())]
    left, right = max(0, int(x - width / 2)), min(w, int(x + width / 2))
    top, bottom = max(0, int(y - height / 2)), min(h, int(y + height / 2))
    if left >= right or top >= bottom:
        return Region(0.0, (0, 0, w, h))
    return Region(float(score), (left, top, right, bottom))


class World:
    def __init__(self, encoder: Text):
        self.encoder = encoder

    @cached_property
    def net(self) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        return ort.InferenceSession(str(world_asset()), opts, providers=["CPUExecutionProvider"])

    @cached_property
    def background(self) -> Matrix:
        return np.asarray(self.encoder.encode([" "])[0], dtype=np.float32)

    def locate(self, image: Pixels, phrase: str) -> Region:
        h, w = image.shape[:2]
        canvas = np.full(
            (1, 3, (h + 31) // 32 * 32, (w + 31) // 32 * 32), 114 / 255, dtype=np.float32
        )
        canvas[0, :, :h, :w] = image.transpose(2, 0, 1) / 255
        prompts = np.stack((self.encoder.encode([phrase])[0], self.background))
        output = self.net.run(["output0"], {"images": canvas, "txt_feats": prompts[None]})[0]
        return top_region(output[0], w, h)


def color_supported(image: Pixels, color: str, region: Region) -> bool:
    """Use a localized area when confident. Require only a patch otherwise."""
    local = region.confidence >= 0.10
    crop = region.crop(image) if local else image
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
    delta = np.abs(hue.astype(np.int16) - HUES[color])
    close = np.minimum(delta, 180 - delta) <= 10
    floor = 135 if color == "pink" else 105 if local else 65
    mask = close & (saturation >= 95) & (value >= floor)
    if color == "pink":
        red, green, blue = crop.astype(np.int16).transpose(2, 0, 1)
        mask |= (red > 180) & (red - green > 19) & (blue - green > 5) & (red >= blue)
    if local:
        return bool(np.mean(mask) >= 0.04)
    counts = cv2.boxFilter(
        mask.astype(np.uint8), -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    return bool(counts.max() >= 12)
