from dataclasses import dataclass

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


class Search:
    def __init__(self, index: Index, encoder: Text):
        self.index = index
        self.encoder = encoder

    def cosine(self, text: str) -> Matrix:
        vector = self.encoder.encode([text])[0]
        return np.asarray(self.index.vectors @ vector, dtype=np.float32)

    def best(self, text: str) -> Match:
        scores = self.cosine(text)
        i = int(scores.argmax())
        return Match(self.index.frames[i], float(scores[i]))
