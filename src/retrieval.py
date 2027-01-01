import re
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from . import details
from .actions import Posture, intent
from .encoder import Matrix, Text
from .index import Index
from .video import Frame


def scene_prompt(text: str) -> str:
    subject = re.split(
        r"\s+(?:with|near|in|on|at|of|by|behind|beside)\s+", text, maxsplit=1, flags=re.I
    )[0]
    if re.search(
        r"\b(?:room|area|lobby|interior|space|hall|hallway|corridor|plaza)$", subject, re.I
    ):
        return "security camera footage of " + text
    return text


@dataclass(frozen=True)
class Match:
    frame: Frame
    score: float

    def answer(self, query_id: str | int) -> dict[str, object]:
        return {
            "id": query_id,
            "status": "FOUND",
            "video_id": self.frame.video_id,
            "time_s": self.frame.time_s,
            "score": round(self.score, 6),
        }


def ordered_support(index: Index, scores: Matrix, after: bool) -> Matrix:
    """Strongest reference strictly earlier (or later) within the same clip."""
    support = np.full_like(scores, -1.0)
    start = 0
    for _, group in groupby(index.frames, key=lambda frame: frame.video_id):
        end = start + sum(1 for _ in group)
        if after:
            support[start + 1 : end] = np.maximum.accumulate(scores[start : end - 1])
        else:
            support[start : end - 1] = np.maximum.accumulate(scores[start + 1 : end][::-1])[::-1]
        start = end
    return support


class Search:
    def __init__(
        self,
        index: Index,
        encoder: Text,
        raw: bool = False,
        *,
        local_weight: float = 0.5,
        use_pose: bool = True,
    ):
        self.index = index
        self.encoder = encoder
        self.raw = raw
        self.local_weight = local_weight
        self.anchor_rows = (
            details.anchors(index.frames)
            if index.fine is not None and local_weight > 0 and not raw
            else []
        )
        self.posture = (
            Posture(index.frames, index.poses)
            if use_pose and index.poses is not None and not raw
            else None
        )

    def cosine(self, text: str) -> Matrix:
        multi_view = not self.raw and self.index.regions is not None and self.local_weight != 0
        vector = self.encoder.encode([scene_prompt(text) if multi_view else text])[0]
        return self.similarity(vector)

    def similarity(self, vector: Matrix) -> Matrix:
        full = np.asarray(self.index.vectors @ vector, dtype=np.float32)
        if self.raw or self.index.regions is None or self.local_weight == 0:
            return full
        local = (self.index.regions @ vector).max(axis=1)
        return np.asarray(full + (local - full) * self.local_weight, dtype=np.float32)

    def scores(self, text: str) -> Matrix:
        if self.raw:
            return self.cosine(text)
        prompt = re.sub(r"^(?:find|show)(?: me)?\s+", "", text.strip(), flags=re.IGNORECASE).strip(
            " .?"
        )
        leading = re.fullmatch(r"(after|before)\s+(.+?),\s*(.+)", prompt, re.I)
        if leading:
            relation, cue, target = leading.groups()
            if re.match(r"\w+ing\b", cue, re.I):
                cue = "a person " + cue
            reference = self.scores(cue)
            support = ordered_support(self.index, reference, relation.lower() == "after")
            visual = self.scores(target)
            carried = re.search(
                r"\bwith (?:the |a |an )?(.+? on (?:their|his|her) \w+)", target, re.I
            )
            if carried:
                visual = (2 * visual + self.cosine("a " + carried[1])) / 3
            return np.asarray(visual - (reference.max() - support), dtype=np.float32)
        parts = re.split(r"\s+(after|before)\s+", prompt, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 3:
            scores = self.cosine(prompt or text)
            action = intent(prompt)
            if action and self.posture is not None:
                scores += 0.04 * self.posture.score(action)
            elif action is None and self.anchor_rows and self.index.fine is not None:
                name = details.subject(prompt)
                if name and scene_prompt(prompt) == prompt:
                    vector = self.encoder.encode([name])[0]
                    scores[self.anchor_rows] += details.bonus(self.index.fine, vector)
            return scores
        target, relation, cue = parts
        target = target.rstrip(",")
        if re.match(r"\d", cue):
            return self.cosine(prompt)
        refs = re.sub(
            r"\s+(?:(?:is|are|was|were) gone|(?:has|have) left)$", "", cue, flags=re.IGNORECASE
        )
        penalties = []
        for ref in re.split(r"\s+and\s+", refs, flags=re.IGNORECASE):
            evidence = self.cosine(ref)
            prior = ordered_support(self.index, evidence, relation.lower() == "after")
            penalties.append(evidence.max() - prior)
        visual = self.cosine(target)
        crossing = re.match(r"(.+?)\s+(?:crossing|passing|driving|moving)\s+", target, re.I)
        if crossing:
            visual = 0.5 * (visual + self.cosine(crossing[1]))
        return np.asarray(visual - np.mean(penalties, axis=0), dtype=np.float32)

    def best(self, text: str) -> Match:
        scores = self.scores(text)
        i = int(scores.argmax())
        return Match(self.index.frames[i], float(scores[i]))
