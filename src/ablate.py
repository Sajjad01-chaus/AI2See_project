"""Replay retrieval variants and simulate missing keypoints without decoding video."""

import argparse
from dataclasses import replace
from pathlib import Path

from .common import queries, write_json
from .encoder import TextEncoder
from .index import Index
from .retrieval import Search


def hide(index: Index, joints: range, *, phase: int | None = None) -> Index:
    if index.poses is None:
        raise ValueError("Missing pose features")
    poses = [p.copy() for p in index.poses]
    for i, people in enumerate(poses):
        if phase is not None and i % 2 != phase:
            continue
        for joint in joints:
            people[:, 5 + joint * 3 + 2] = 0
    return replace(index, poses=poses)


def replay(index: Index, prompts: Path) -> list[dict[str, object]]:
    if index.regions is None or index.poses is None:
        raise ValueError("Rebuild the default multi-view pose index first")
    enc = TextEncoder(index.model)
    coarse = replace(index, fine=None)
    variants = {
        "global": Search(index, enc, local_weight=0, use_pose=False),
        "tiles": Search(coarse, enc, local_weight=1, use_pose=False),
        "combined": Search(coarse, enc, use_pose=False),
        "without_fine": Search(coarse, enc),
        "final": Search(index, enc),
        "hidden_knees_ankles": Search(hide(index, range(13, 17)), enc),
        "hidden_wrists": Search(hide(index, range(9, 11)), enc),
        "hidden_wrists_even": Search(hide(index, range(9, 11), phase=0), enc),
        "hidden_wrists_odd": Search(hide(index, range(9, 11), phase=1), enc),
        "hidden_shoulders": Search(hide(index, range(5, 7)), enc),
    }
    rows = []
    for q in queries(prompts):
        result: dict[str, object] = {"id": q["id"]}
        for name, search in variants.items():
            pick = search.best(q["text"])
            result[name] = [pick.frame.video_id, pick.frame.time_s, round(pick.score, 6)]
        rows.append(result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "queries", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    write_json(args.out, replay(Index.load(args.index), args.queries))
