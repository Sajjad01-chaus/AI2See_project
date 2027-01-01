from collections.abc import Sequence

import numpy as np
import pytest
from PIL import Image

from src.encoder import Matrix
from src.evidence import EvidenceSearch
from src.grounding import GroundedSearch, ObjectRequest, request
from src.index import Index
from src.objects import Region
from src.previews import Pixels, pack
from src.retrieval import Search
from src.video import Frame


def test_object_extraction_respects_scope() -> None:
    assert request("a person carrying a green umbrella in a park") == ObjectRequest(
        "umbrella", "green"
    )
    assert request("a white hat and blue boots on a woman") is None
    assert request("a cyclist after the rain") is None
    assert request("a passenger seated on the pink bench") == ObjectRequest("bench", "pink", True)


class Encoder:
    def encode(self, texts: Sequence[str]) -> Matrix:
        return np.eye(1, 512, dtype=np.float32)


class Fixed:
    def __init__(self, confidence: float):
        self.confidence = confidence

    def locate(self, image: Pixels, phrase: str) -> Region:
        return Region(self.confidence, (0, 0, 32, 32))


def verifier(confidence: float) -> GroundedSearch:
    frames = [Frame(k, 0, 0) for k in ("street", "park")]
    vectors = np.repeat(np.eye(1, 512, dtype=np.float32), 2, axis=0)
    jpg = pack(Image.new("RGB", (32, 32), "red"))
    return GroundedSearch(
        EvidenceSearch(Search(Index("clip", 2, frames, vectors, thumbnails=[jpg, jpg]), Encoder())),
        Fixed(confidence),
    )


def test_confident_box_is_checked_for_ordinary_color() -> None:
    search = verifier(0.8)
    assert search.decide("a red umbrella").answer(1)["status"] == "FOUND"
    assert search.decide("a blue umbrella").answer(9) == {"id": 9, "status": "NOT_FOUND"}


def test_flat_gallery_and_missing_object_do_not_verify_a_match() -> None:
    assert verifier(0.001).decide("a piano").reason == "weak_object"


def test_second_instance_must_really_contain_requested_color() -> None:
    class Pair:
        def locate(self, image: Pixels, phrase: str) -> Region:
            return Region(0.8, (0, 0, 32, 32) if phrase == "car" else (32, 0, 64, 32))

    search = verifier(0.8)
    search.detector = Pair()
    image = Image.new("RGB", (64, 32), "white")
    image.paste("red", (32, 0, 64, 32))
    search.index.thumbnails = [pack(image)] * 2
    assert search.decide("a red car").reason == "supported"
    assert search.decide("a blue car").reason == "missing_color"
    assert search.decide("a car with a green roof").reason == "missing_color"


def test_unreadable_preview_is_a_failure() -> None:
    search = verifier(0.8)
    search.index.thumbnails = [b"broken", b"broken"]
    with pytest.raises(ValueError, match="preview"):
        search.decide("a red umbrella")
