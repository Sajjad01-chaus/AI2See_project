import json
import math
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from . import colors, details, previews
from .common import log
from .encoder import Images, Matrix
from .pose import PoseDetector
from .regions import VIEWS, encode_tiles
from .video import Frame, sample, sources
from .weights import MODELS, POSE_REVISION


@dataclass
class Index:
    model: str
    rate: float
    frames: list[Frame]
    vectors: Matrix
    center_crop: bool = False
    regions: Matrix | None = None
    poses: list[Matrix] | None = None
    fine: Matrix | None = None
    vivid: Matrix | None = None
    thumbnails: list[bytes] | None = None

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
        if self.fine is not None:
            shape = (len(details.anchors(self.frames)), details.VIEWS, self.vectors.shape[1])
            if (
                self.regions is None
                or self.fine.shape != shape
                or self.fine.dtype != np.float32
                or not np.allclose(np.linalg.norm(self.fine, axis=2), 1, atol=1e-5)
            ):
                raise ValueError("Invalid detail embeddings or anchor count")
        if self.thumbnails is not None and (
            len(self.thumbnails) != len(self.frames) or not all(self.thumbnails)
        ):
            raise ValueError("Preview count does not match frame count")
        if self.vivid is not None and (
            self.vivid.shape != (len(self.frames), len(colors.HUES))
            or self.vivid.dtype != np.float32
            or not np.all((self.vivid >= 0) & (self.vivid <= colors.WINDOW**2))
        ):
            raise ValueError("Invalid vivid color counts")
        if self.poses is not None:
            if (
                self.regions is None
                or len(self.poses) != len(self.frames)
                or any(
                    p.ndim != 2
                    or p.shape[1] != 60
                    or p.dtype != np.float32
                    or not np.isfinite(p).all()
                    for p in self.poses
                )
            ):
                raise ValueError("Pose rows do not align with frames")

    def save(self, directory: Path) -> int:
        self.validate()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "frames.npz"
        doc: dict[str, object] = {
            "version": 2 if self.regions is not None else 1,
            "model": self.model,
            "revision": MODELS[self.model].revision,
            "fps": self.rate,
            "center_crop": self.center_crop,
            "frames": [asdict(f) for f in self.frames],
        }
        arrays: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
            "vectors": self.vectors
        }
        if self.thumbnails is not None:
            doc["jpeg_sizes"] = [len(data) for data in self.thumbnails]
            arrays["jpeg"] = np.frombuffer(b"".join(self.thumbnails), dtype=np.uint8)
        if self.vivid is not None:
            doc["color_schema"] = 1
            arrays["vivid"] = self.vivid
        if self.regions is not None:
            arrays["regions"] = self.regions
        if self.poses is not None:
            doc.update(version=3, pose_revision=POSE_REVISION, counts=[len(p) for p in self.poses])
            arrays["poses"] = np.concatenate(self.poses)
        if self.fine is not None:
            doc.update(version=4, interval=details.INTERVAL, has_pose=self.poses is not None)
            arrays["fine"] = self.fine
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, allow_pickle=False, metadata=json.dumps(doc), **arrays)
        path.with_suffix(".tmp").replace(path)
        return path.stat().st_size

    @classmethod
    def load(cls, directory: Path) -> "Index":
        try:
            with np.load(directory / "frames.npz", allow_pickle=False) as data:
                doc = json.loads(data["metadata"].item())
                name = doc["model"]
                if doc["version"] not in (1, 2, 3, 4) or doc["revision"] != MODELS[name].revision:
                    raise ValueError("Index format or weight revision changed. Rebuild the index.")
                poses = None
                fine = None
                if doc["version"] == 4:
                    if doc["interval"] != details.INTERVAL or type(doc["has_pose"]) is not bool:
                        raise ValueError("Invalid detail metadata")
                    fine = data["fine"]
                if doc["version"] == 3 or (fine is not None and doc["has_pose"]):
                    counts = doc["counts"]
                    records = data["poses"]
                    if (
                        doc["pose_revision"] != POSE_REVISION
                        or len(counts) != len(doc["frames"])
                        or any(type(x) is not int or x < 0 for x in counts)
                        or sum(counts) != len(records)
                    ):
                        raise ValueError("Invalid pose metadata")
                    poses = list(np.split(records, np.cumsum(counts)[:-1]))
                if doc.get("color_schema", 1) != 1:
                    raise ValueError("Unsupported color schema. Rebuild the index.")
                thumbnails = None
                if "jpeg_sizes" in doc:
                    sizes = doc["jpeg_sizes"]
                    packed = data["jpeg"]
                    if (
                        packed.dtype != np.uint8
                        or packed.ndim != 1
                        or len(sizes) != len(doc["frames"])
                        or any(type(n) is not int or n <= 0 for n in sizes)
                        or sum(sizes) != len(packed)
                    ):
                        raise ValueError("Invalid preview lengths")
                    thumbnails = [x.tobytes() for x in np.split(packed, np.cumsum(sizes)[:-1])]
                index = cls(
                    name,
                    doc["fps"],
                    [Frame(**f) for f in doc["frames"]],
                    data["vectors"],
                    doc["center_crop"],
                    data["regions"] if doc["version"] >= 2 else None,
                    poses,
                    fine,
                    data["vivid"] if "color_schema" in doc else None,
                    thumbnails,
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
    pose: PoseDetector | None = None,
    fine: bool = False,
) -> Index:
    rows: list[Frame] = []
    vectors: list[Matrix] = []
    local: list[Matrix] = []
    detections: list[Matrix] = []
    detail_vectors: list[Matrix] = []
    counts: list[Matrix] = []
    thumbnails: list[bytes] = []
    for vid, path in sources(directory).items():
        start = perf_counter()
        count = len(rows)
        for batch in batched(sample(path, rate), batch_size):
            images = [im for _, im in batch]
            vectors.append(encoder.encode(images))
            if regions:
                local.append(encode_tiles(images, encoder, batch_size))
                counts.extend(colors.vivid(image) for image in images)
                if name == "clip":
                    thumbnails.extend(previews.pack(image) for image in images)
            if pose is not None:
                detections.extend(pose.detect(im) for im in images)
            for frame, image in batch:
                if fine and details.anchor(frame, rows[-1] if rows else None):
                    detail_vectors.append(details.encode(image, encoder, batch_size))
                rows.append(frame)
        log(
            "indexed", video=vid, frames=len(rows) - count, seconds=round(perf_counter() - start, 3)
        )
    return Index(
        name,
        rate,
        rows,
        np.concatenate(vectors),
        regions=np.concatenate(local) if local else None,
        poses=detections if pose is not None else None,
        fine=np.stack(detail_vectors) if fine else None,
        vivid=np.stack(counts) if counts else None,
        thumbnails=thumbnails or None,
    )
