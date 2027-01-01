"""Measure warm search and save per-query ablations on the same index."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import queries, write_json
from .encoder import TextEncoder
from .index import Index
from .retrieval import Search
from .weights import MODELS, POSE_REPO, POSE_REVISION


def measure(directory: Path, prompts: Path, repeats: int) -> dict[str, object]:
    ix = Index.load(directory)
    model = MODELS[ix.model]
    enc = TextEncoder(ix.model)
    rows = queries(prompts)
    if not rows or repeats < 1:
        raise ValueError("Need queries and at least one timed repetition")
    search = Search(ix, enc)
    raw = Search(ix, enc, raw=True)
    results = []
    for q in rows:
        original = raw.best(q["text"])
        winner = search.best(q["text"])
        results.append(
            {
                "id": q["id"],
                "raw": [original.frame.video_id, original.frame.time_s],
                "ranked": [winner.frame.video_id, winner.frame.time_s],
            }
        )
    samples = []
    for _ in range(repeats):
        for q in rows:
            start = perf_counter()
            search.best(q["text"])
            samples.append((perf_counter() - start) * 1000)
    return {
        "model": model.repo,
        "revision": model.revision,
        "device": "CPUExecutionProvider",
        "center_crop": ix.center_crop,
        "tiles_per_frame": ix.regions.shape[1] if ix.regions is not None else 0,
        "fine_frames": len(ix.fine) if ix.fine is not None else 0,
        "fine_tiles_per_anchor": ix.fine.shape[1] if ix.fine is not None else 0,
        "pose_model": POSE_REPO + "/yolov8n-pose.onnx" if ix.poses is not None else None,
        "pose_revision": POSE_REVISION if ix.poses is not None else None,
        "fps": ix.rate,
        "frames": len(ix.frames),
        "index_bytes": (directory / "frames.npz").stat().st_size,
        "warm_queries": len(samples),
        "mean_ms": round(float(np.mean(samples)), 3),
        "median_ms": round(float(np.median(samples)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True, nargs="+")
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    write_json(args.out, [measure(d, args.queries, args.repeats) for d in args.index])
