"""Verify a ranked candidate with independent subject, place and color evidence."""

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .actions import HUMAN, meeting_hands
from .colors import HUES
from .encoder import Matrix
from .retrieval import Match, Search, scene_prompt

PLACE = re.compile(
    r"\s+(?:in front of|next to|on|at|by|near|beside|behind|in|under|above|below|against|"
    r"across|through|between|past|along|outside|inside)\s+"
)
TRANSFER = re.compile(r"\b(?:exchange|exchanging|handoff|handing|hands over|shaking hands)\b")
VIVID = re.compile(r"\b(?:bright|vivid|neon|vibrant|saturated)[ -](" + "|".join(HUES) + r")\b")
GAP = 0.020


def parts(prompt: str) -> tuple[str, str] | None:
    if re.search(r"\b(?:after|before|without|not|or)\b", prompt):
        return None
    phrases = PLACE.split(prompt)
    if len(phrases) < 2:
        return None
    subject = re.sub(
        r"\s+(?:parked|resting|lying|placed|standing|sitting|riding|driving|passing|moving|running)$",
        "",
        phrases[0],
    )
    if HUMAN.search(subject):
        riding = re.search(r"\briding (.+)", subject)
        if not riding:
            return None
        subject = riding[1]
    if scene_prompt(subject) != subject or len(subject.split()) > 7:
        return None
    # Check the underlying object independently of descriptive color words.
    subject = re.sub(
        r"\b(?:bright |vivid |neon )?(?:red|blue|yellow|green|white|black|pink|orange|purple|grey|gray) ",
        "",
        subject,
    )
    return subject, phrases[-1]


@dataclass(frozen=True)
class Decision:
    candidate: Match
    reason: str
    conflict: float = 0.0
    pixels: int | None = None

    def answer(self, query_id: str | int) -> dict[str, object]:
        if self.reason != "supported":
            return {"id": query_id, "status": "NOT_FOUND"}
        return self.candidate.answer(query_id)


class EvidenceSearch:
    def __init__(self, search: Search):
        self.search = search
        self.index = search.index
        self.starts = [
            i
            for i, f in enumerate(self.index.frames)
            if i == 0 or f.video_id != self.index.frames[i - 1].video_id
        ]

    @cached_property
    def exchange(self) -> Matrix:
        return np.asarray([meeting_hands(r) for r in self.index.poses or []], dtype=np.float32)

    def agreement(self, subject: str, place: str, scores: Matrix) -> tuple[float, bool]:
        """Compare the strongest component scores available in each contiguous clip."""
        vector = self.search.encoder.encode([subject])[0]
        obj = self.search.similarity(vector)
        context = self.search.cosine(place)
        by_clip = np.maximum.reduceat(obj, self.starts)
        locations = np.maximum.reduceat(context, self.starts)
        gap = np.maximum(obj.max() - by_clip, context.max() - locations)
        weak = obj.max() < 0.24 and obj.max() - np.median(obj) < 0.015
        if self.index.fine is not None and self.search.anchor_rows:
            anchors = self.search.anchor_rows
            fine = (self.index.fine @ vector).max(axis=1)
            lift = fine - np.median(fine)
            weak = weak and lift.max() < 0.015
            # Reconsider a different clip only if scene and close-up independently favor it.
            incumbent = int(np.searchsorted(self.starts, scores.argmax(), side="right")) - 1
            target = int(locations.argmax())
            advantage = float(locations[target] - locations[incumbent])
            anchor_clips = np.searchsorted(self.starts, anchors, side="right") - 1
            if advantage > 0 and anchor_clips[fine.argmax()] == target:
                scores[anchors] += (anchor_clips == target) * np.clip(lift, 0, min(0.04, advantage))
        return float(gap.min()), bool(weak)

    def decide(self, text: str) -> Decision:
        prompt = re.sub(r"^(?:find|show)(?: me)?\s+", "", " ".join(text.lower().split())).strip(
            " .?"
        )
        scores = self.search.scores(text)
        conflict, weak = 0.0, False
        if TRANSFER.search(prompt):
            if self.index.poses is not None:
                scores += 0.06 * self.exchange
        elif self.index.model == "clip" and (pair := parts(prompt)):
            conflict, weak = self.agreement(*pair, scores)
        if not np.isfinite(scores).all() or not np.isfinite(conflict):
            raise ValueError("Non-finite search score")
        i = int(scores.argmax())
        match = Match(self.index.frames[i], float(scores[i]))
        pixels = None
        color = VIVID.search(prompt)
        if color and self.index.vivid is not None and " or " not in prompt:
            pixels = int(self.index.vivid[i, tuple(HUES).index(color[1])])
        reason = "supported"
        if pixels is not None and pixels < 8:
            reason = "missing_vivid_color"
        elif conflict > GAP:
            reason = "incompatible_subject_and_place"
        elif self.index.model == "clip" and (match.score < 0.23 or weak):
            reason = "weak_evidence"
        return Decision(match, reason, conflict, pixels)
