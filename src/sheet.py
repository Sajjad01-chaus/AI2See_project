"""Render evidence from the saved answers, independently of the search model."""

import argparse
import json
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .common import queries
from .index import Index
from .video import read_frame, sources


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render(videos: Path, index: Path, prompts: Path, answers: Path, out: Path) -> None:
    files = sources(videos)
    frames = {(f.video_id, f.time_s): f.number for f in Index.load(index).frames}
    rows = queries(prompts)
    results = json.loads(answers.read_text(encoding="utf-8"))
    canvas = Image.new("RGB", (1440, 192 + 560 * len(rows)), "#101b28")
    draw = ImageDraw.Draw(canvas)
    mint = "#76e2c3"
    draw.text((40, 23), "Video search   /   Top retrieved moments", font=font(40), fill="white")
    draw.text(
        (42, 82),
        "STAGE 01     •     One frame per request     •     Times relative to the supplied clips",
        font=font(23),
        fill=mint,
    )
    for i, (row, answer) in enumerate(zip(rows, results, strict=True)):
        if answer["id"] != row["id"]:
            raise ValueError("Answers are out of order")
        video, time_s = answer["video_id"], answer["time_s"]
        number = frames[video, time_s]
        image = read_frame(files[video], number)
        y = 140 + 560 * i
        canvas.paste(ImageOps.pad(image, (960, 540), color="black"), (440, y))
        draw.line((40, y, 416, y), fill="#46586d", width=2)
        draw.text((40, y + 32), str(row["id"]), font=font(38), fill=mint)
        draw.text((40, y + 101), f"{video}   /   {time_s:.3f} s", font=font(30), fill="white")
        lines = wrap(row["text"], width=24)
        draw.multiline_text(
            (40, y + 185), "\n".join(lines), font=font(26), spacing=10, fill="#e2e9f0"
        )
        draw.text(
            (40, y + 472),
            f"Frame {number}    •    Score {answer['score']:.4f}",
            font=font(21),
            fill="#b4c5d8",
        )
    draw.text(
        (40, canvas.height - 48),
        "MEVA  /  Kitware and IARPA  •  CC BY 4.0  •  AI2SEE excerpts  •  Frames resized for review",
        font=font(21),
        fill="#b4c5d8",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=94, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("videos", "index", "queries", "answers", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    render(args.videos, args.index, args.queries, args.answers, args.out)
