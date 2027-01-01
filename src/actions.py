"""Soft posture cues for reranking visually similar frames."""

import re
from dataclasses import dataclass

import numpy as np

from .encoder import Matrix
from .video import Frame

LIMB = r"(?:(?:a|an|the|one|his|her|their|both)\s+)?(?:(?:left|right)\s+)?(?:hands?|arms?)"
ACTION_WORDS = {
    "rise": r"\b(?:(?:get(?:s|ting)?|got|stand(?:s|ing)?|stood) up|ris(?:e|es|ing)|rose from)\b",
    "bend": r"\b(?:(?:bend(?:s|ing)?|bent|lean(?:s|ing|ed)?) (?:over|down|forward)|stoop(?:s|ing|ed)?)\b",
    "reach": rf"\b(?:reach(?:es|ing|ed)?|(?:extend(?:s|ing|ed)?|stretch(?:es|ing|ed)?) (?:out )?{LIMB}|{LIMB} (?:outstretched|extended))\b",
    "stand": r"\b(?:standing|stands|stood|stand still|upright)\b",
}
HUMAN = re.compile(
    r"\b(?:person|people|somebody|someone|individual|pedestrian|man|men|woman|women|"
    r"child|children|boy|girl|worker|adult|customer|visitor|player|shopper|figure|he|she|they)\b"
)
COLORS = ("red", "green", "blue", "black", "white")
VISIBLE = 0.25


@dataclass(frozen=True)
class Intent:
    action: str
    color: str | None


def intent(text: str) -> Intent | None:
    text = " ".join(text.lower().split())
    if re.search(r"\b(?:mannequins?|dummies|dummy|statues?|not|never|without)\b", text):
        return None
    for name, pattern in ACTION_WORDS.items():
        verb = re.search(pattern, text)
        if verb:
            if not HUMAN.search(text) and not re.search(rf"\b{LIMB}\b", text):
                return None
            color = re.search(r"\b(" + "|".join(COLORS) + r")\b", text[: verb.start()])
            return Intent(name, color[1] if color else None)
    return None


def wardrobe(rgb: Matrix, color: str | None) -> Matrix:
    if color is None:
        return np.ones(len(rgb), np.float32)
    if color == "black":
        return np.asarray(np.clip(1 - rgb.max(axis=1) / 65, 0, 1), dtype=np.float32)
    if color == "white":
        return np.asarray(np.clip(rgb.min(axis=1) / 180, 0, 1), dtype=np.float32)
    channel = COLORS.index(color)
    difference = rgb[:, channel] - np.delete(rgb, channel, axis=1).max(axis=1)
    return np.asarray(np.clip(difference / 20, 0, 1), dtype=np.float32)


def motion(rows: Matrix, other: Matrix) -> tuple[Matrix, Matrix]:
    """Estimate shoulder lift and upper body motion in the same camera crop."""
    if not len(other):
        empty = np.zeros(len(rows), np.float32)
        return empty, empty
    distance = np.linalg.norm(rows[:, None, :2] - other[None, :, :2], axis=2)
    distance[rows[:, None, 59] != other[None, :, 59]] = np.inf
    nearest = other[distance.argmin(axis=1)]
    height = np.maximum(rows[:, 3], 1)
    current = rows[:, 5:56].reshape(-1, 17, 3)
    adjacent = nearest[:, 5:56].reshape(-1, 17, 3)
    visible = (current[:, :, 2] > VISIBLE) & (adjacent[:, :, 2] > VISIBLE)
    matched = (distance.min(axis=1) < 0.32 * height) & visible[:, 5:7].all(axis=1)
    delta = (adjacent[:, :, :2] - current[:, :, :2]) / height[:, None, None]
    shoulders = delta[:, 5:7].mean(axis=1)
    joints = [0, 7, 8, 9, 10]
    relative = np.linalg.norm(delta[:, joints] - shoulders[:, None], axis=2)
    movement = np.where(visible[:, joints], relative, 0).max(axis=1)
    return (
        np.where(matched, shoulders[:, 1], 0).astype(np.float32),
        np.where(matched, movement, 0).astype(np.float32),
    )


def meeting_hands(rows: Matrix) -> float:
    """Check whether two people in one detector view reach inward at the same height."""
    rows = rows[rows[:, 4] >= 0.4]
    if len(rows) < 2:
        return 0.0
    points = rows[:, 5:56].reshape(-1, 17, 3)
    shoulders = points[:, 5:7]
    center = shoulders[:, :, 0].mean(axis=1)
    wrists = points[:, 9:11]
    visible = (wrists[:, :, 2] > VISIBLE) & (shoulders[:, :, 2] > VISIBLE).all(
        axis=1, keepdims=True
    )
    height = np.maximum(rows[:, 3], 1)
    reach = (wrists[:, :, 0] - center[:, None]) / height[:, None]
    left, arm_l = np.where(visible & (reach > 0.12))
    right, arm_r = np.where(visible & (reach < -0.12))
    if not len(left) or not len(right):
        return 0.0
    scale = (height[left, None] + height[right]) / 2
    same_view = rows[left, 59, None] == rows[right, 59]
    apart = center[right] - center[left, None] > 0.35 * scale
    gap = np.linalg.norm(wrists[left, arm_l, None, :2] - wrists[right, arm_r, :2], axis=2) / scale
    return float(np.where(same_view & apart, np.clip(1 - gap / 0.25, 0, 1), 0).max())


def airborne(before: Matrix, current: Matrix, after: Matrix) -> bool:
    """Require a local vertical peak in both the upper body and feet in one view."""
    if not len(before) or not len(after):
        return False
    for person in current:
        height = max(1.0, float(person[3]))
        if person[4] < 0.4 or height < 32:
            continue
        points = person[5:56].reshape(17, 3)[[5, 6, 15, 16]]
        if np.any(points[:, 2] <= VISIBLE):
            continue
        for other in (before, after):
            rows = other[(other[:, 59] == person[59]) & (other[:, 4] >= 0.4)]
            if not len(rows):
                break
            distance = np.linalg.norm(rows[:, :2] - person[:2], axis=1)
            nearest = rows[distance.argmin()]
            if distance.min() > 0.65 * height or abs(nearest[3] - height) > 0.35 * height:
                break
            reference = nearest[5:56].reshape(17, 3)[[5, 6, 15, 16]]
            if np.any(reference[:, 2] <= VISIBLE):
                break
            dy = (reference[:, 1] - points[:, 1]) / height
            if dy[:2].mean() < 0.04 or dy[2:].min() < 0.05:
                break
        else:
            return True
    return False


class Posture:
    def __init__(self, frames: list[Frame], poses: list[Matrix]):
        self.frame_count = len(frames)
        self.positions = np.repeat(np.arange(len(frames)), [len(p) for p in poses])
        people = np.concatenate(poses)
        self.rgb = people[:, 56:59]
        keypoints = people[:, 5:56].reshape(-1, 17, 3)
        height = np.maximum(people[:, 3], 1)
        shoulder = keypoints[:, 5:7, :2].mean(axis=1)
        hips = keypoints[:, 11:13, :2].mean(axis=1)
        nose = keypoints[:, 0, 1]
        wrists = keypoints[:, 9:11, :]
        arm = np.abs(wrists[:, :, 0] - hips[:, None, 0]) / height[:, None]
        visible = keypoints[:, :, 2] > VISIBLE
        torso = visible[:, [5, 6, 11, 12]].all(axis=1)
        hand = visible[:, 9:11]
        length = np.linalg.norm(wrists[:, :, :2] - keypoints[:, 5:7, :2], axis=2) / height[:, None]
        outstretched = np.clip((length - 0.18) / 0.22, 0, 1)
        extension = np.where(hand, np.clip((arm - 0.12) / 0.24, 0, 1) * outstretched, 0).max(axis=1)
        low_head = (nose - shoulder[:, 1]) / height
        low_hand = np.where(hand, wrists[:, :, 1] - hips[:, None, 1], 0).max(axis=1) / height
        rise = np.zeros(len(people), np.float32)
        movement = np.zeros_like(rise)
        start = 0
        for i, (frame, rows) in enumerate(zip(frames, poses, strict=True)):
            end = start + len(rows)
            if len(rows):
                lifts = []
                for j in (i - 1, i + 1):
                    if 0 <= j < len(frames) and frames[j].video_id == frame.video_id:
                        dy, change = motion(rows, poses[j])
                        movement[start:end] = np.maximum(movement[start:end], change)
                        lifts.append(dy)
                if len(lifts) == 2:
                    rise[start:end] = np.clip(np.minimum(lifts[0], -lifts[1]) / 0.10, 0, 1)
            start = end
        reliability = np.clip(people[:, 4] * 3, 0, 1) * np.clip(height / 70, 0, 1)
        moving = np.clip((movement - 0.02) / 0.06, 0, 1)
        self.cues = {
            "bend": torso
            * visible[:, 0]
            * moving
            * np.clip((low_head + 0.04) / 0.07, 0, 1)
            * np.clip(low_hand / 0.12, 0, 1),
            "reach": torso * moving * extension,
            "stand": torso
            * visible[:, 0]
            * np.clip((height / np.maximum(people[:, 2], 1) - 1.5) / 1.5, 0, 1)
            * np.clip(-low_head / 0.06, 0, 1),
            "rise": rise,
        }
        self.reliability = reliability

    def score(self, request: Intent) -> Matrix:
        color = wardrobe(self.rgb, request.color)
        support = self.cues[request.action] * self.reliability * (0.25 + 0.75 * color)
        result = np.zeros(self.frame_count, np.float32)
        np.maximum.at(result, self.positions, support)
        return result
