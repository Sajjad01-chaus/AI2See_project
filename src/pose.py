from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from .encoder import Matrix


class PoseDetector:
    def __init__(self, path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def detect(self, image: Image.Image) -> Matrix:
        w, h = image.size
        side = min(w, h)
        offsets = sorted({0, (abs(w - h)) // 2, abs(w - h)})
        parts = []
        for offset in offsets:
            x, y = (offset, 0) if w > h else (0, offset)
            rows = self._square(image.crop((x, y, x + side, y + side)))
            parts.append(np.column_stack((rows, np.full(len(rows), offset, dtype=np.float32))))
        return np.concatenate(parts)

    def _square(self, image: Image.Image) -> Matrix:
        pixels = np.asarray(image.resize((640, 640), Image.Resampling.BILINEAR), np.float32)
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None] / 255)
        predictions: Matrix = self.net.run(["output0"], {"images": batch})[0][0].T
        candidates = predictions[predictions[:, 4] >= 0.10]
        if not len(candidates):
            return np.empty((0, 59), np.float32)
        boxes = candidates[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        selected = cv2.dnn.NMSBoxes(boxes.tolist(), candidates[:, 4].tolist(), 0.10, 0.45)
        people = []
        for i in np.asarray(selected).ravel():
            person = candidates[i]
            x, y, w, h = person[:4]
            patch = pixels[
                max(0, int(y - h * 0.23)) : int(y), max(0, int(x - w * 0.25)) : int(x + w * 0.25)
            ]
            color = np.median(patch, axis=(0, 1)) if patch.size else np.zeros(3)
            people.append(np.concatenate([person, color]))
        return np.asarray(people, dtype=np.float32).reshape(-1, 59)
