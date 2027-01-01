import json
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from main import parser, run
from src.common import queries
from src.encoder import Matrix, unit
from src.index import Index
from src.retrieval import Search, ordered_support
from src.video import Frame, sample


class ToyText:
    def encode(self, texts: Sequence[str]) -> Matrix:
        vocab = {"blue": 0, "green": 1, "red": 2}
        return np.eye(512, dtype=np.float32)[[vocab[text] for text in texts]]


class ToyVision:
    def encode(self, images: Sequence[Image.Image]) -> Matrix:
        rgb = np.array([im.getpixel((0, 0)) for im in images])
        return np.asarray(np.eye(512, dtype=np.float32)[2 - rgb.argmax(axis=1)], dtype=np.float32)


def clip(path: Path, bgr: tuple[int, int, int]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    try:
        for _ in range(10):
            writer.write(np.full((48, 64, 3), bgr, dtype=np.uint8))
    finally:
        writer.release()


def test_two_command_contract(tmp_path: Path) -> None:
    folder = tmp_path / "inputs with spaces"
    folder.mkdir()
    clip(folder / "alpha.mp4", (255, 0, 0))
    clip(folder / "z-9.mp4", (0, 0, 255))
    data = tmp_path / "features"
    with (
        patch("main.VisionEncoder", return_value=ToyVision()),
        patch("main.pose_asset"),
        patch("main.PoseDetector") as detector,
    ):
        detector.return_value.detect.return_value = np.empty((0, 60), np.float32)
        run(parser().parse_args(["index", "--videos", str(folder), "--out", str(data)]))
    db = Index.load(data)
    assert [r.time_s for r in db.frames] == [0, 0.5, 0, 0.5]
    assert [r.number for r in db.frames] == [0, 5, 0, 5]
    folder.rename(tmp_path / "unavailable")
    tasks = tmp_path / "questions.json"
    tasks.write_text(json.dumps([{"id": 9, "text": "Show me red."}, {"id": "Q", "text": "blue"}]))
    output = tmp_path / "reports" / "out.json"
    with patch("main.TextEncoder", return_value=ToyText()):
        run(
            parser().parse_args(
                ["search", "--queries", str(tasks), "--index", str(data), "--out", str(output)]
            )
        )
    assert json.loads(output.read_text()) == [
        {"id": 9, "video_id": "z-9", "time_s": 0.0, "status": "FOUND", "score": 1.0},
        {"id": "Q", "video_id": "alpha", "time_s": 0.0, "status": "FOUND", "score": 1.0},
    ]


def test_order_is_strict_and_local() -> None:
    frames = [Frame(k, float(i), i) for k in ["a", "b"] for i in range(3)]
    db = Index("clip", 1, frames, ToyText().encode(["red", "blue", "blue", "blue", "green", "red"]))
    scores = db.vectors[:, 0]
    np.testing.assert_array_equal(ordered_support(db, scores, True), [-1, 0, 1, -1, 1, 1])
    np.testing.assert_array_equal(ordered_support(db, scores, False), [1, 1, -1, 0, 0, -1])
    search = Search(db, ToyText())
    assert search.best("red before blue").frame == frames[0]
    assert search.best("red after blue and green are gone").frame == frames[5]


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_bad_embeddings(value: float) -> None:
    with pytest.raises(ValueError, match="vector"):
        unit(np.full((1, 512), value, np.float32))


def test_invalid_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="FPS"):
        list(sample(tmp_path / "missing.mp4", 0))
    bad = tmp_path / "queries.json"
    bad.write_text('[{"id":42,"text":" "}]')
    with pytest.raises(ValueError, match="position 0"):
        queries(bad)
    with pytest.raises(ValueError, match="dimensions"):
        Index("clip", 2, [Frame("a", 0, 0)], np.ones((1, 768), np.float32)).save(tmp_path)


def test_reject_stale_model(tmp_path: Path) -> None:
    meta = json.dumps({"model": "clip", "revision": "old", "version": 1})
    np.savez(tmp_path / "frames.npz", metadata=meta)
    with pytest.raises(ValueError, match="revision"):
        Index.load(tmp_path)
