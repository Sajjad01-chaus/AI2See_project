from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from src.colors import HUES
from src.details import VIEWS
from src.encoder import Matrix
from src.evidence import EvidenceSearch, parts
from src.index import Index
from src.retrieval import Search
from src.video import Frame


class Words:
    def encode(self, texts: Sequence[str]) -> Matrix:
        keys = {"a boat": 0, "the lake": 1, "nothing": 3}
        return np.eye(512, dtype=np.float32)[[keys.get(t, 2) for t in texts]]


def example() -> Index:
    frames = [Frame("A", 0, 0), Frame("B", 0, 0)]
    vectors = np.eye(2, 512, dtype=np.float32) * 0.8
    vectors[:, 2] = 0.6
    return Index("clip", 2, frames, vectors, vivid=np.zeros((2, len(HUES)), np.float32))


def test_reject_split_evidence_even_with_high_rank() -> None:
    index = example()
    verifier = EvidenceSearch(Search(index, Words()))
    decision = verifier.decide("Find a red boat on the lake.")
    assert decision.candidate.score > 0.5
    assert decision.reason == "incompatible_subject_and_place"
    assert decision.answer(31) == {"id": 31, "status": "NOT_FOUND"}
    index.vectors[0, :3] = [0.48, 0.64, 0.6]
    index.vectors[1, :4] = [0, 0, 0, 1]
    assert verifier.decide("a boat on the lake").reason == "supported"


def test_color_in_a_different_video_cannot_rescue_top_frame(tmp_path: Path) -> None:
    ix = example()
    assert ix.vivid is not None
    ix.vivid[1, 0] = 64
    ix.save(tmp_path)
    verifier = EvidenceSearch(Search(Index.load(tmp_path), Words()))
    assert verifier.decide("bright red kite").reason == "missing_vivid_color"
    assert verifier.decide("red kite").reason == "supported"
    assert verifier.decide("nothing").answer("x") == {"id": "x", "status": "NOT_FOUND"}


def test_model_failure_is_not_absence() -> None:
    ix = example()
    ix.vectors[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        EvidenceSearch(Search(ix, Words())).decide("a boat")


def test_scope_of_decomposition() -> None:
    assert parts("someone riding a horse across the field") == ("a horse", "the field")
    assert parts("the truck parked next to a wall in the yard") == ("the truck", "the yard")
    assert parts("a child on a swing after lunch") is None
    assert parts("an apple or pear on the ground") is None


@pytest.mark.parametrize(("advantage", "winner"), [(0.001, "A"), (0.03, "B")])
def test_near_tie_in_context_cannot_overturn_better_frame(advantage: float, winner: str) -> None:
    ix = example()
    ix.vectors[:, :3] = [[0.3, 0.3, 0.35], [0.3, 0.3 + advantage, 0.30]]
    ix.fine = np.zeros((2, VIEWS, 512), dtype=np.float32)
    ix.fine[1, 0, 0] = 0.4
    search = Search(ix, Words())
    assert search.best("a boat on the lake").frame.video_id == "A"
    match = EvidenceSearch(search).decide("a boat on the lake")
    assert match.candidate.frame.video_id == winner
