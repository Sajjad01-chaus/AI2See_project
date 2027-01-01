"""Compare the top ranked frames from two runs on a common sampling grid."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .common import log, queries
from .index import Index
from .sheet import font
from .video import Frame, read_frame, sample, sources

MINT = "#75e1c0"
PALE = "#c3d1de"
CREDIT = "MEVA   /   Kitware and IARPA   •   CC BY 4.0   •   AI2SEE excerpts   •   Frames resized for review"


@dataclass(frozen=True)
class Pick:
    frame: Frame
    score: float


@dataclass(frozen=True)
class Pair:
    label: str
    text: str
    before: Pick
    after: Pick


def pairs(index: Index, prompts: Path, baseline: Path, answers: Path) -> list[Pair]:
    frames = {(f.video_id, f.time_s): f for f in index.frames}
    results = [json.loads(p.read_text(encoding="utf-8")) for p in (baseline, answers)]
    rows = []
    for q, old, new in zip(queries(prompts), *results, strict=True):
        picks = []
        for item in (old, new):
            if item["id"] != q["id"] or item["status"] != "FOUND":
                raise ValueError(f"Missing or out-of-order result for {q['id']}")
            frame = frames.get((item["video_id"], item["time_s"]))
            if frame is None:
                raise ValueError(f"Unknown timestamp for {q['id']}")
            picks.append(Pick(frame, item["score"]))
        rows.append(Pair(str(q["id"]), q["text"], picks[0], picks[1]))
    return rows


def verify(files: dict[str, Path], rows: list[Pair], rate: float) -> None:
    pending = {pick.frame for row in rows for pick in (row.before, row.after)}
    count = len(pending)
    for video in files.values():
        for frame, image in sample(video, rate):
            if frame in pending:
                if image != read_frame(video, frame.number):
                    raise ValueError(f"Frame seek does not match sequential decode at {frame}")
                pending.remove(frame)
    if pending:
        raise ValueError(f"Failed to verify {len(pending)} selected frames")
    log("verified", unique_frames=count, selections=len(rows) * 2)


def render(files: dict[str, Path], rows: list[Pair], out: Path) -> None:
    canvas = Image.new("RGB", (1880, 185 + 630 * len(rows)), "#101b28")
    draw = ImageDraw.Draw(canvas)
    draw.text((34, 24), "Stage 2   /   First-ranked evidence", fill="white", font=font(40))
    draw.text(
        (36, 82),
        "Four clips     •     Same queries and timestamps sampled at both checkpoints     •     Scores are specific to each ranking method",
        fill=PALE,
        font=font(23),
    )
    for i, row in enumerate(rows):
        top = 132 + 630 * i
        draw.line((36, top, 1844, top), fill="#405468", width=2)
        draw.text((36, top + 13), row.label, fill=MINT, font=font(28))
        draw.text((136, top + 13), row.text, fill="white", font=font(26))
        for x, title, pick, color in (
            (36, "Frozen baseline", row.before, PALE),
            (952, "Stage 2", row.after, MINT),
        ):
            f = pick.frame
            detail = f"{title}     /     {f.video_id}    {f.time_s:.3f} s      •      Frame {f.number}      •      Score {pick.score:.4f}"
            draw.text((x, top + 60), detail, fill=color, font=font(23))
            image = read_frame(files[f.video_id], f.number)
            canvas.paste(ImageOps.pad(image, (892, 502), color="black"), (x, top + 99))
    draw.text((36, canvas.height - 46), CREDIT, fill=PALE, font=font(21))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=94, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("videos", "index", "queries", "baseline", "answers", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--groups", type=int, nargs="+")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    index = Index.load(args.index)
    files = sources(args.videos)
    rows = pairs(index, args.queries, args.baseline, args.answers)
    sizes = args.groups or [len(rows)]
    if sum(sizes) != len(rows) or min(sizes) < 1:
        parser.error("Page sizes must be positive and cover every query")
    if args.verify:
        verify(files, rows, index.rate)
    start = 0
    for page, size in enumerate(sizes, 1):
        render(files, rows[start : start + size], args.out / f"comparison-{page}.jpg")
        start += size
