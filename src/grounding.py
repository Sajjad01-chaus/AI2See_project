"""Candidate-level checks for short object descriptions."""

import re
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .actions import HUMAN, airborne, intent
from .colors import HUES
from .encoder import Matrix
from .evidence import PLACE, TRANSFER, Decision, EvidenceSearch
from .objects import Detector, Region, color_supported
from .previews import unpack
from .retrieval import Match, scene_prompt

COLOR = re.compile(r"\b(" + "|".join(HUES) + r")\b")
DESCRIPTOR = re.compile(
    r"\b(?:small|big|large|little|metal|silver|tiny|light-colored|white|black|dark|tan|"
    r"bright|vivid|neon|patterned|camouflage-pattern|camo|freestanding|old|wooden|the|a|an)\b"
)
VERB = re.compile(
    r"\s+(?:is|are|was|were|with|viewed|standing|seated|sitting|parked|resting|lying|"
    r"placed|laid|located|behind|rides?|riding|crosses|crossing|driving|passing|passes|"
    r"moving|running|rolls|walks|walking|wearing)\b"
)
SYNONYMS = {
    "bike": "bicycle",
    "cyclist": "bicycle",
    "bicyclist": "bicycle",
    "coach": "bus",
    "rucksack": "backpack",
    "purse": "handbag",
    "hydrant": "fire hydrant",
    "seating": "bench",
    "benches": "bench",
    "lockers": "locker",
}


@dataclass(frozen=True)
class ObjectRequest:
    name: str
    color: str | None
    secondary: bool = False


def request(prompt: str) -> ObjectRequest | None:
    if TRANSFER.search(prompt) or re.search(
        r"\b(?:after|before|without|not|or|and|never)\b", prompt
    ):
        return None
    prompt = re.sub(r"^(?:there(?:'s| is| are)|show(?: me)?|find)\s+", "", prompt)
    secondary = False
    if HUMAN.search(PLACE.split(prompt, maxsplit=1)[0]) or re.search(r"\bseated on\b", prompt):
        relation = re.search(r"\b(?:riding|wearing|holding|carrying)\s+(.+)", prompt)
        if relation and not re.search(
            r"\b(?:bends?|reaches|rises?|getting|stands?|leaning|extends?)\b", prompt
        ):
            prompt = relation[1]
        else:
            location = re.search(r"\b(?:sitting|seated)\s+on (.+)", prompt)
            if not location:
                return None
            prompt = location[1]
            secondary = True
    prompt = re.sub(r"^.*?\b(?:has|contains|shows)\s+", "", prompt)
    part = VERB.split(PLACE.split(prompt, maxsplit=1)[0], maxsplit=1)[0]
    if scene_prompt(part) != part or re.search(
        r"\b(?:people|person|individual|pedestrian)\b", part
    ):
        return None
    hue = COLOR.search(part)
    name = " ".join(DESCRIPTOR.sub("", COLOR.sub("", part)).split())
    name = re.sub(r"^(?:row|pair|group|bunch|set|pile|bags?) of ", "", name)
    if not name or len(name.split()) > 3 or name in {"clothes", "shirt", "top", "jacket", "shoes"}:
        return None
    return ObjectRequest(SYNONYMS.get(name, name), hue[1] if hue else None, secondary)


class GroundedSearch:
    def __init__(self, base: EvidenceSearch, detector: Detector, capacity: int = 128):
        self.base = base
        self.detector = detector
        self.index = base.index
        self.starts = base.starts
        self.ends = self.starts[1:] + [len(self.index.frames)]
        self.locate = lru_cache(maxsize=capacity)(self._locate)

    def _locate(self, row: int, phrase: str) -> Region:
        if self.index.thumbnails is None:
            raise ValueError("Missing previews")
        return self.detector.locate(unpack(self.index.thumbnails[row]), phrase)

    def relative(self, prompt: str, original: Decision) -> Decision:
        if intent(prompt) is not None:
            return original
        pair = re.search(
            r"\b(?:pedestrian|person|woman|man)\b.*?\b(left|right) of (?:the |a )?(.+?)(?: on | in | at |,|$)",
            prompt,
        )
        poses, previews = self.index.poses, self.index.thumbnails
        if not pair or poses is None or previews is None or original.reason != "supported":
            return original
        direction, landmark = pair.groups()
        subject = prompt[: pair.start(1)].split(",")[0]
        ranks = self.base.search.scores(prompt) + self.base.search.cosine(subject)
        candidates = [
            int(i)
            for i in np.argsort(-ranks)
            if self.index.frames[i].video_id == original.candidate.frame.video_id
            and len(poses[i])
            and poses[i][:, 4].max() >= 0.4
        ]
        for i in candidates[:3]:
            anchor = self.locate(i, landmark)
            if anchor.confidence < 0.05:
                continue
            person = self.locate(i, "person")
            left, top, right, bottom = person.box
            x1, y1, x2, y2 = anchor.box
            if (
                person.confidence > 0
                and top < y2
                and bottom > y1
                and (right < x1 if direction == "left" else left > x2)
            ):
                return Decision(Match(self.index.frames[i], float(ranks[i] / 2)), "supported")
        return original

    def inspect(self, row: int, obj: ObjectRequest) -> tuple[Region, bool]:
        if self.index.thumbnails is None:
            raise ValueError("Rebuild the index for object verification")
        region = self.locate(row, obj.name)
        if obj.color is None:
            return region, True
        image = unpack(self.index.thumbnails[row])
        if color_supported(image, obj.color, region):
            return region, True
        # A second instance may match the color better than the top category box.
        if region.confidence >= 0.10:
            specific = self.locate(row, f"{obj.color} {obj.name}")
            if specific.confidence >= 0.10 and color_supported(image, obj.color, specific):
                return specific, True
        # A description of someone on a seat can refer to a different seat in the view.
        return region, obj.secondary and color_supported(image, obj.color, Region(0, region.box))

    def support(self, name: str) -> tuple[Matrix, Matrix]:
        search = self.base.search
        forms = [name]
        if name.endswith("s") and not name.endswith(("ss", "es", "us")):
            forms.append(name[:-1])
        coarse = np.zeros(len(self.starts), np.float32)
        fine = np.zeros_like(coarse)
        for form in forms:
            phrase = ("an " if form[0] in "aeiou" else "a ") + form
            vector = search.encoder.encode([phrase])[0]
            visual = search.similarity(vector)
            coarse = np.maximum(
                coarse, np.maximum.reduceat(visual, self.starts) - np.median(visual)
            )
            if self.index.fine is not None and search.anchor_rows:
                peaks = (self.index.fine @ vector).max(axis=1)
                boundaries = np.searchsorted(search.anchor_rows, self.starts)
                fine = np.maximum(fine, np.maximum.reduceat(peaks, boundaries) - np.median(peaks))
        return coarse, fine

    def context(self, prompt: str) -> Matrix | None:
        places = PLACE.split(prompt)
        if len(places) < 2:
            return None
        return np.maximum.reduceat(self.base.search.cosine(places[-1]), self.starts)

    def alternative(
        self, text: str, obj: ObjectRequest, original: Decision, clip: int
    ) -> Decision | None:
        ranks = self.base.search.scores(text)
        a, b = self.starts[clip], self.ends[clip]
        row = a + int(ranks[a:b].argmax())
        if original.candidate.score - ranks[row] > 0.012:
            return None
        region, ok = self.inspect(row, obj)
        if not ok or (obj.secondary and region.confidence < 0.05):
            return None
        return Decision(Match(self.index.frames[row], float(ranks[row])), "supported")

    def jump(self, text: str, original: Decision) -> Decision:
        poses = self.index.poses
        if poses is None or original.reason != "supported":
            return original
        distance = max(1, round(0.5 * self.index.rate))
        scores = self.base.search.scores(text)
        for row in np.argsort(-scores):
            if scores[row] < original.candidate.score - 0.025:
                break
            if self.index.frames[row].video_id != original.candidate.frame.video_id:
                continue
            a, b = row - distance, row + distance
            if (
                a < 0
                or b >= len(poses)
                or self.index.frames[a].video_id != self.index.frames[b].video_id
            ):
                continue
            if airborne(poses[a], poses[row], poses[b]):
                return Decision(Match(self.index.frames[row], float(scores[row])), "supported")
        return replace(original, reason="no_jump_motion")

    def decide(self, text: str) -> Decision:
        original = self.base.decide(text)
        prompt = " ".join(text.lower().split()).strip(" .?")
        if re.search(r"\b(?:left|right) of\b", prompt) and not re.search(
            r"\b(?:after|before)\b", prompt
        ):
            return self.relative(prompt, original)
        if (
            HUMAN.search(prompt)
            and re.search(r"\b(?:jump|leap|hop)(?:s|ing|ping|ed|ped)?\b", prompt)
            and not re.search(r"\b(?:before|after|not|without|never)\b", prompt)
        ):
            return self.jump(text, original)
        obj = request(prompt)
        if obj is None or self.index.thumbnails is None or original.reason == "missing_vivid_color":
            return original
        if original.conflict > 0.025:
            return original
        i = self.index.frames.index(original.candidate.frame)
        clip = int(np.searchsorted(self.starts, i, side="right")) - 1
        if re.search(r"\b(?:wearing|holding|carrying|riding)\b", prompt):
            contexts = self.context(prompt)
            if contexts is not None and contexts.max() - contexts[clip] > 0.015:
                return replace(original, reason="wrong_setting")
        region, hue_ok = self.inspect(i, obj)
        attribute = re.search(r"\bwith (?:an? |the )?(" + "|".join(HUES) + r")\s+\w+", prompt)
        if attribute and not color_supported(
            unpack(self.index.thumbnails[i]), attribute[1], Region(0, region.box)
        ):
            return replace(original, reason="missing_color")
        if obj.secondary:
            if hue_ok or original.reason != "supported":
                return original
            # Allow one close competing clip with a verified object and color.
            scores = np.maximum.reduceat(self.base.search.scores(text), self.starts)
            scores[clip] = -np.inf
            if len(self.starts) > 1:
                other = self.alternative(text, obj, original, int(scores.argmax()))
                if other:
                    return other
        if not hue_ok:
            return replace(original, reason="missing_color")
        if region.confidence >= 0.05 and original.candidate.score >= 0.215:
            return replace(original, reason="supported")
        if len(self.starts) < 2:
            return original
        # A small object can be clearer on a fine crop than in the detector preview.
        coarse, detail = self.support(obj.name)
        if max(coarse[clip], detail[clip]) >= 0.022 and original.candidate.score >= 0.23:
            return replace(original, reason="supported")
        if coarse[clip] < 0.016 and region.confidence < 0.008:
            contexts = self.context(prompt)
            if contexts is not None:
                target = int(contexts.argmax())
                if target != clip and coarse[target] >= 0.022 and original.reason == "supported":
                    other = self.alternative(text, obj, original, target)
                    if other:
                        return other
            return replace(original, reason="weak_object")
        return original
