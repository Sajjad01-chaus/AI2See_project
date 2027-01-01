from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from src import details
from src.encoder import Matrix
from src.index import Index
from src.regions import VIEWS
from src.retrieval import Search
from src.video import Frame


@pytest.mark.parametrize("size", [(1920, 1080), (540, 960), (117, 117), (300, 80)])
def test_grid_has_no_blind_spots(size: tuple[int, int]) -> None:
    w, h = size
    covered = np.zeros((h, w), bool)
    boxes = list(details.windows(size))
    assert len(boxes) == details.VIEWS
    for x, y, x2, y2 in boxes:
        assert 0 <= x < x2 <= w and 0 <= y < y2 <= h
        covered[y:y2, x:x2] = True
    assert covered.all()


def test_subject_ignores_actions_and_keeps_object_attributes() -> None:
    assert details.subject("a striped mug resting on a counter") == "a striped mug"
    assert details.subject("a striped mug next to a lamp") == "a striped mug"
    assert details.subject("a worker in shorts near the doorway") is None
    assert details.subject("a train moving in a tunnel") is None
    assert details.subject("sunrise") is None


class Text:
    def encode(self, texts: Sequence[str]) -> Matrix:
        return np.eye(512, dtype=np.float32)[[int(text == "a striped mug") for text in texts]]


def test_detail_bonus_stays_on_its_sample_and_survives_round_trip(tmp_path: Path) -> None:
    frames = [
        Frame("north", 0, 0),
        Frame("north", 9.98, 15),
        Frame("north", 10.02, 16),
        Frame("south", 0, 0),
    ]
    assert details.anchors(frames) == [0, 2, 3]
    vectors = np.zeros((4, 512), np.float32)
    vectors[:, 0] = [0.3, 0.32, 0.31, 0.3]
    vectors[:, 2] = np.sqrt(1 - vectors[:, 0] ** 2)
    tiles = np.repeat(vectors[:, None], VIEWS, axis=1)
    patches = np.zeros((3, details.VIEWS, 512), np.float32)
    patches[:, :, 2] = 1
    patches[1, -1, 1:3] = [1, 0]
    db = Index("clip", 2, frames, vectors, regions=tiles, fine=patches)
    db.save(tmp_path)
    restored = Index.load(tmp_path)
    query = "A striped mug on a counter".lower()
    original = Search(restored, Text(), raw=True).scores(query)
    scores = Search(restored, Text()).scores(query)
    assert original.argmax() == 1 and scores.argmax() == 2
    np.testing.assert_allclose(scores - original, [0, 0, 0.04, 0], atol=1e-6)
    db.fine = patches[:-1]
    with pytest.raises(ValueError, match="detail"):
        db.validate()


def test_uniform_background_cannot_supply_a_detail_bonus() -> None:
    assert not details.bonus(np.ones((3, 45, 2), np.float32), np.ones(2, np.float32)).any()
