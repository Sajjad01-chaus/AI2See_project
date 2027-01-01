import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .common import log


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    vision_bytes: int
    text_bytes: int
    tokenizer_bytes: int
    dim: int


MODELS = {
    "clip": Model(
        "Xenova/clip-vit-base-patch32",
        "6b7c523703ae26e39be4b03774966f8571c7f523",
        89117001,
        64504507,
        2224119,
        512,
    ),
    "siglip2": Model(
        "onnx-community/siglip2-base-patch16-384-ONNX",
        "99f5d40afb5331b81eecee4bb02c360fbb9cdf8a",
        95720693,
        283438275,
        34363039,
        768,
    ),
}


POSE_REPO = "undeadrewrite/tessera-models"
POSE_REVISION = "dce41fb15452eeec1bc965c62fc319aff3646ff2"


def pose_asset() -> Path:
    return _download("pose", "yolov8n-pose.onnx", 13514518, POSE_REPO, POSE_REVISION)


def world_asset() -> Path:
    return _download(
        "world",
        "yolov8s-worldv2.onnx",
        51142204,
        "Instemic/yolo-world-onnx",
        "7e1d02c9467c32b141df81890737490764776785",
    )


def asset(name: str, filename: str, size: int) -> Path:
    model = MODELS[name]
    return _download(name, filename, size, model.repo, model.revision)


def _download(name: str, filename: str, size: int, repo: str, revision: str) -> Path:
    path = Path(os.getenv("VIDEO_MODEL_CACHE", ".models")) / name / filename
    if path.is_file() and path.stat().st_size == size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    for attempt in range(5):
        start = partial.stat().st_size if partial.exists() else 0
        log("download", model=name, asset=filename, offset=start, expected=size)
        try:
            headers = {"Range": f"bytes={start}-"} if 0 < start < size else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                resume = response.status_code == 206
                if resume and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-"
                ):
                    raise OSError(f"Unexpected byte range for {filename}")
                with partial.open("ab" if resume else "wb") as out:
                    for part in response.iter_content(262144):
                        out.write(part)
            if partial.stat().st_size == size:
                partial.replace(path)
                return path
            log("incomplete", asset=filename, received=partial.stat().st_size)
        except requests.RequestException as exc:
            log("transfer_error", asset=filename, reason=type(exc).__name__)
            if attempt == 4:
                raise OSError(f"Could not fetch {filename} for {name}") from exc
        time.sleep(2**attempt)
    raise OSError(f"Size mismatch for {filename} from {repo}")
