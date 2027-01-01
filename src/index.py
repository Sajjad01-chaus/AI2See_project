import json
import math
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from .common import log
from .encoder import Images, Matrix
from .regions import VIEWS, encode_tiles
from .video import Frame, sample, sources
from .weights import MODELS


@dataclass
class Index:
    model: str
    rate: float
    frames: list[Frame]
    vectors: Matrix
    center_crop: bool = False
    regions: Matrix | None = None

    def validate(self) -> None:
        if not math.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("Invalid index sampling rate")
        previous: dict[str, Frame] = {}
        last_id = None
        for frame in self.frames:
            if (
                not frame.video_id
                or frame.number < 0
                or not math.isfinite(frame.time_s)
                or frame.time_s < 0
            ):
                raise ValueError("Invalid frame metadata")
            prior = previous.get(frame.video_id)
            if prior and (
                last_id != frame.video_id
                or frame.number <= prior.number
                or frame.time_s <= prior.time_s
            ):
                raise ValueError("Expected contiguous clips with increasing frame timestamps")
            last_id = frame.video_id
            previous[last_id] = frame
        if not self.frames or self.vectors.shape != (len(self.frames), MODELS[self.model].dim):
            raise ValueError("Inconsistent frame count or embedding dimensions")
        if self.vectors.dtype != np.float32 or not np.allclose(
            np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5
        ):
            raise ValueError("Expected normalized float32 embeddings")
        if self.regions is not None:
            if self.regions.shape != (len(self.frames), VIEWS, self.vectors.shape[1]):
                raise ValueError("Region embeddings do not align with frames")
            if self.regions.dtype != np.float32 or not np.allclose(
                np.linalg.norm(self.regions, axis=2), 1, atol=1e-5
            ):
                raise ValueError("Expected normalized float32 region embeddings")

    def save(self, directory: Path) -> int:
        self.validate()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "frames.npz"
        doc = {
            "version": 2 if self.regions is not None else 1,
            "model": self.model,
            "revision": MODELS[self.model].revision,
            "fps": self.rate,
            "center_crop": self.center_crop,
            "frames": [asdict(f) for f in self.frames],
        }
        with path.with_suffix(".tmp").open("wb") as stream:
            if self.regions is None:
                np.savez(stream, vectors=self.vectors, metadata=json.dumps(doc))
            else:
                np.savez(
                    stream, vectors=self.vectors, metadata=json.dumps(doc), regions=self.regions
                )
        path.with_suffix(".tmp").replace(path)
        return path.stat().st_size

    @classmethod
    def load(cls, directory: Path) -> "Index":
        try:
            with np.load(directory / "frames.npz", allow_pickle=False) as data:
                doc = json.loads(data["metadata"].item())
                name = doc["model"]
                if doc["version"] not in (1, 2) or doc["revision"] != MODELS[name].revision:
                    raise ValueError("Index format or weight revision changed. Rebuild the index.")
                index = cls(
                    name,
                    doc["fps"],
                    [Frame(**f) for f in doc["frames"]],
                    data["vectors"],
                    doc["center_crop"],
                    data["regions"] if doc["version"] == 2 else None,
                )
            index.validate()
        except (KeyError, TypeError, BadZipFile, EOFError) as exc:
            raise ValueError("Damaged or incompatible index. Rebuild it.") from exc
        return index


def build(
    directory: Path,
    name: str,
    rate: float,
    encoder: Images,
    batch_size: int = 4,
    *,
    regions: bool = False,
) -> Index:
    rows: list[Frame] = []
    vectors: list[Matrix] = []
    local: list[Matrix] = []
    for vid, path in sources(directory).items():
        start = perf_counter()
        count = len(rows)
        for batch in batched(sample(path, rate), batch_size):
            images = [im for _, im in batch]
            vectors.append(encoder.encode(images))
            if regions:
                local.append(encode_tiles(images, encoder, batch_size))
            rows.extend(frame for frame, _ in batch)
        log(
            "indexed", video=vid, frames=len(rows) - count, seconds=round(perf_counter() - start, 3)
        )
    return Index(
        name, rate, rows, np.concatenate(vectors), regions=np.concatenate(local) if local else None
    )
