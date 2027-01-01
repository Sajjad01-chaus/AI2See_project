from unittest.mock import Mock

import numpy as np
import pytest

from src.encoder import CachedText
from src.index import Index
from src.retrieval import Search
from src.video import Frame
from tests.test_search import ToyText


def test_cached_vectors_are_isolated_and_evicted() -> None:
    encoder = Mock(wraps=ToyText())
    text = CachedText(encoder, 1)
    text.encode(["red"])[:] = 0
    assert text.encode(["red"])[0, 2] == 1
    assert encoder.encode.call_count == 1
    text.encode(["green"])
    text.encode(["red"])
    assert encoder.encode.call_count == 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("After blue, show red.", 2),
        ("Before blue, find red.", 0),
        ("Show red, before blue.", 0),
        ("Find red after blue.", 2),
    ],
)
def test_order_returns_the_target_not_the_reference(text: str, expected: int) -> None:
    enc = ToyText()
    frames = [Frame("road", i / 2, i) for i in range(3)]
    ix = Index("clip", 2, frames, enc.encode(["red", "blue", "red"]))
    assert Search(ix, enc).best(text).frame.number == expected


def test_leading_cue_does_not_cross_video_boundaries() -> None:
    enc = ToyText()
    frames = [Frame(k, i, i) for k in ("first", "second") for i in range(2)]
    ix = Index("clip", 1, frames, enc.encode(["green", "blue", "red", "green"]))
    scores = Search(ix, enc).scores("After blue, show red")
    assert np.all(scores <= 0)
