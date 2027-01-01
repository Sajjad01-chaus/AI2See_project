from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from .weights import MODELS, asset

Matrix = NDArray[np.float32]


class Images(Protocol):
    def encode(self, images: Sequence[Image.Image]) -> Matrix: ...


class Text(Protocol):
    def encode(self, texts: Sequence[str]) -> Matrix: ...


class CachedText:
    """Reuse single-prompt inference within one search process."""

    def __init__(self, encoder: Text, capacity: int = 256):
        self.encoder = encoder
        self.single = lru_cache(maxsize=capacity)(self._single)

    def _single(self, prompt: str) -> Matrix:
        return self.encoder.encode([prompt])

    def encode(self, texts: Sequence[str]) -> Matrix:
        if len(texts) == 1:
            return self.single(texts[0]).copy()
        return self.encoder.encode(texts)


def unit(data: Matrix) -> Matrix:
    norm = np.linalg.norm(data, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-8):
        raise ValueError("Encoder returned a non-finite or empty vector")
    return np.asarray(data / norm, dtype=np.float32)


def session(name: str, tower: str) -> ort.InferenceSession:
    m = MODELS[name]
    size = m.vision_bytes if tower == "vision" else m.text_bytes
    path = asset(name, f"onnx/{tower}_model_quantized.onnx", size)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class VisionEncoder:
    def __init__(self, name: str, center_crop: bool = False) -> None:
        if center_crop and name != "clip":
            raise ValueError("The center crop comparison is supported for CLIP only")
        self.center_crop = center_crop
        self.net = session(name, "vision")
        self.clip = name == "clip"
        self.mean = np.array(
            [0.48145466, 0.4578275, 0.40821073] if self.clip else [0.5] * 3, np.float32
        )
        self.std = np.array(
            [0.26862954, 0.26130258, 0.27577711] if self.clip else [0.5] * 3, np.float32
        )

    def prepare(self, image: Image.Image) -> Matrix:
        if self.center_crop:
            image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
        elif self.clip:
            image = image.resize((224, 224), Image.Resampling.BICUBIC)
        else:
            image = image.resize((384, 384), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255
        return np.asarray(((pixels - self.mean) / self.std).transpose(2, 0, 1), dtype=np.float32)

    def encode(self, images: Sequence[Image.Image]) -> Matrix:
        batch = np.ascontiguousarray(np.stack([self.prepare(im) for im in images]))
        key = "image_embeds" if self.clip else "pooler_output"
        return unit(self.net.run([key], {"pixel_values": batch})[0])


class TextEncoder:
    def __init__(self, name: str) -> None:
        self.net = session(name, "text")
        self.clip = name == "clip"
        self.tokens = Tokenizer.from_file(
            str(asset(name, "tokenizer.json", MODELS[name].tokenizer_bytes))
        )
        self.tokens.enable_truncation(max_length=77 if self.clip else 64)
        if self.clip:
            self.tokens.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
        else:
            self.tokens.enable_padding(length=64, pad_id=0, pad_token="<pad>")

    def encode(self, texts: Sequence[str]) -> Matrix:
        tokens = self.tokens.encode_batch([t.strip().lower() for t in texts])
        feed = {"input_ids": np.array([t.ids for t in tokens], dtype=np.int64)}
        if any(i.name == "attention_mask" for i in self.net.get_inputs()):
            feed["attention_mask"] = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        key = "text_embeds" if self.clip else "pooler_output"
        return unit(self.net.run([key], feed)[0])
