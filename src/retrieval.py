import re
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .encoder import Matrix, Text
from .index import Index
from .video import Frame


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
    def __init__(self, index: Index, encoder: Text, raw: bool = False):
        self.index = index
        self.encoder = encoder
        self.raw = raw

    def cosine(self, text: str) -> Matrix:
        vector = self.encoder.encode([text])[0]
        return np.asarray(self.index.vectors @ vector, dtype=np.float32)

    def scores(self, text: str) -> Matrix:
        if self.raw:
            return self.cosine(text)
        prompt = re.sub(r"^(?:find|show)(?: me)?\s+", "", text.strip(), flags=re.IGNORECASE).strip(
            " .?"
        )
        parts = re.split(r"\s+(after|before)\s+", prompt, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 3:
            return self.cosine(prompt or text)
        target, relation, cue = parts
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
        return np.asarray(self.cosine(target) - np.mean(penalties, axis=0), dtype=np.float32)

    def best(self, text: str) -> Match:
        scores = self.scores(text)
        i = int(scores.argmax())
        return Match(self.index.frames[i], float(scores[i]))
