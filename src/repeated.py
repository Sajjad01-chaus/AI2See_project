"""Time each complete query in a fresh CPU search process."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import queries, write_json
from .encoder import CachedText, Text, TextEncoder
from .evidence import EvidenceSearch
from .grounding import GroundedSearch
from .index import Index
from .objects import World
from .retrieval import Search


def measure(directory: Path, prompts: Path, cached: bool) -> dict[str, object]:
    start = perf_counter()
    rows = queries(prompts)
    if not rows:
        raise ValueError("Expected at least one prompt")
    ix = Index.load(directory)
    encoder: Text = TextEncoder(ix.model)
    if cached:
        encoder = CachedText(encoder)
    engine = GroundedSearch(
        EvidenceSearch(Search(ix, encoder)), World(encoder), 128 if cached else 0
    )
    setup = perf_counter() - start
    passes = []
    first = []
    for run in range(4):
        times = []
        for j, q in enumerate(rows):
            tick = perf_counter()
            answer = engine.decide(q["text"]).answer(q["id"])
            times.append((perf_counter() - tick) * 1000)
            if run == 0:
                first.append(answer)
            elif answer != first[j]:
                raise ValueError(f"Answer changed for {q['id']}")
        passes.append(times)
    warm = np.asarray(passes[1:])
    return dict(
        cpu=True,
        cached=cached,
        frames=len(ix.frames),
        index_bytes=(directory / "frames.npz").stat().st_size,
        setup_ms=setup * 1000,
        cold_first_ms=setup * 1000 + passes[0][0],
        cold_pass_ms=setup * 1000 + sum(passes[0]),
        warm_median_ms=float(np.median(warm)),
        warm_p95_ms=float(np.percentile(warm, 95)),
        warmup_ms=passes[0],
        warm_ms=passes[1:],
        answers=first,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "queries", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--uncached", action="store_true")
    args = parser.parse_args()
    write_json(args.out, measure(args.index, args.queries, not args.uncached))
