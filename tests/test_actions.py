from collections.abc import Sequence

import numpy as np
import pytest

from src.actions import Intent, Posture, airborne, intent, meeting_hands
from src.encoder import Matrix
from src.index import Index
from src.regions import VIEWS
from src.retrieval import Search, scene_prompt
from src.video import Frame


def figure(hand_x: float = 95, shoulder_y: float = 30) -> Matrix:
    row = np.zeros((1, 60), np.float32)
    row[0, :5] = (50, 60, 30, 100, 0.9)
    points = row[0, 5:56].reshape(17, 3)
    points[0] = (50, 15, 0.9)
    points[5:7] = (50, shoulder_y, 0.9)
    points[9] = (hand_x, 40, 0.9)
    points[11:13] = (50, 60, 0.9)
    return row


def cues(*poses: Matrix) -> Posture:
    return Posture([Frame("clip", i / 2, i) for i in range(len(poses))], list(poses))


def test_reach_with_hidden_legs_and_one_visible_wrist() -> None:
    pose = figure()
    request = Intent("reach", None)
    assert cues(figure(60), pose).score(request)[1] > 0.9
    pose[0, 5 + 9 * 3 + 2] = 0
    assert cues(figure(60), pose).score(request)[1] == 0


def test_meeting_requires_two_visible_reaches_in_one_view() -> None:
    pair = np.concatenate((figure(72), figure(73)))
    pair[1, 0] = 95
    pair[1, 20] = pair[1, 23] = 95
    assert meeting_hands(pair) > 0.9
    pair[1, 59] = 10
    assert meeting_hands(pair) == 0
    pair[1, 59] = 0
    pair[1, 34] = 0.1
    assert meeting_hands(pair) == 0


def test_static_figure_does_not_supply_motion() -> None:
    stationary = cues(figure(), figure(), figure())
    for action in ("reach", "bend", "rise"):
        assert not stationary.score(Intent(action, None)).any()
    assert stationary.score(Intent("stand", None))[1] > 0
    assert intent("a mannequin standing at a window") is None
    assert intent("a person in blue standing up") == Intent("rise", "blue")


def test_jump_requires_both_feet_and_a_rise_and_fall() -> None:
    ground = figure()
    points = ground[0, 5:56].reshape(17, 3)
    points[15:17] = (50, 100, 0.9)
    peak = ground.copy()
    raised = peak[0, 5:56].reshape(17, 3)
    raised[:, 1] -= 12
    assert airborne(ground, peak, ground)
    assert not airborne(ground, peak, peak)
    raised[15, 1] = 100
    assert not airborne(ground, peak, ground)
    raised[15] = (50, 88, 0)
    assert not airborne(ground, peak, ground)
    raised[15, 2] = 0.9
    peak[0, 59] = 400
    assert not airborne(ground, peak, ground)


def test_hidden_head_cannot_support_standing() -> None:
    pose = figure()
    pose[0, 7] = 0.15
    assert not cues(pose).score(Intent("stand", None)).any()


@pytest.mark.parametrize("missing", ["shoulder", "view", "clip", "detection"])
def test_rise_requires_visible_neighbors_in_same_view(missing: str) -> None:
    rows = [figure(60, y) for y in (42, 30, 18)]
    request = Intent("rise", None)
    assert cues(*rows).score(request)[1] > 0.9
    if missing == "shoulder":
        rows[0][0, 5 + 5 * 3 + 2] = 0
    elif missing == "view":
        rows[0][0, 59] = 400
    elif missing == "detection":
        rows[0] = np.empty((0, 60), np.float32)
    ids = "abb" if missing == "clip" else "aaa"
    frames = [Frame(k, i / 2, i) for i, k in enumerate(ids)]
    assert not Posture(frames, rows).score(request).any()


def test_scene_prefix_is_limited_to_place_subjects() -> None:
    assert scene_prompt("a reading room with shelves").startswith("security camera")
    assert scene_prompt("a lamp in a room") == "a lamp in a room"


class ObjectText:
    def encode(self, texts: Sequence[str]) -> Matrix:
        return np.eye(len(texts), 512, dtype=np.float32)


def test_local_detail_overcomes_distracting_scene() -> None:
    frames = [Frame("seating", 0, 0), Frame("object", 0, 0)]
    vectors = np.zeros((2, 512), np.float32)
    vectors[:, 0] = [0.5, 0.3]
    vectors[:, 1] = np.sqrt(1 - vectors[:, 0] ** 2)
    tiles = np.repeat(vectors[:, None], VIEWS, axis=1)
    tiles[1, -1, :2] = [1, 0]
    db = Index("clip", 2, frames, vectors, regions=tiles)
    db.validate()
    assert Search(db, ObjectText(), local_weight=0).best("small bag").frame == frames[0]
    assert Search(db, ObjectText()).best("small bag").frame == frames[1]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("An adult in red stands near a gate", Intent("stand", "red")),
        ("The visitor stood up from a stool", Intent("rise", None)),
        ("A worker in white stretches out her right arm", Intent("reach", "white")),
        ("A shopper with both hands extended", Intent("reach", None)),
        ("Someone stoops to pick up keys", Intent("bend", None)),
        ("An upright piano", None),
        ("A sign stands near the entrance", None),
        ("A statue standing in a garden", None),
        ("The worker is not reaching for a tool", None),
        ("The river stretches across a valley", None),
    ],
)
def test_action_paraphrases(text: str, expected: Intent | None) -> None:
    assert intent(text) == expected
