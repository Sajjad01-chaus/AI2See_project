import argparse
from pathlib import Path
from time import perf_counter

import cv2
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    InvalidGraph,
    InvalidProtobuf,
    RuntimeException,
)

from src.common import log, queries, write_json
from src.encoder import CachedText, TextEncoder, VisionEncoder
from src.evidence import EvidenceSearch
from src.grounding import GroundedSearch
from src.index import Index, build
from src.objects import World
from src.pose import PoseDetector
from src.retrieval import Search
from src.weights import MODELS, pose_asset


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Search a local collection of MP4s by visual evidence."
    )
    commands = root.add_subparsers(dest="command", required=True)
    create = commands.add_parser("index")
    create.add_argument("--videos", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--fps", type=float, default=2.0)
    create.add_argument("--no-pose", action="store_true", help="Skip human pose estimation")
    create.add_argument("--no-details", action="store_true", help="Skip sparse fine crops")
    create.add_argument(
        "--global-only", action="store_true", help="Build the original single-view index"
    )
    create.add_argument("--model", choices=MODELS, default="clip")
    create.add_argument(
        "--center-crop", action="store_true", help="Compare CLIP with a square center crop"
    )
    search = commands.add_parser("search")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--queries", type=Path, required=True)
    search.add_argument("--out", type=Path, required=True)
    modes = search.add_mutually_exclusive_group()
    modes.add_argument("--rank-only", action="store_true", help="Reproduce the Stage 2 ranker")
    modes.add_argument("--first-pass", action="store_true", help="Use the first Stage 3 release")
    modes.add_argument(
        "--raw",
        action="store_true",
        help="Use the original text without temporal scoring or cleanup",
    )
    return root


def run(args: argparse.Namespace) -> None:
    if args.command == "index":
        start = perf_counter()
        ix = build(
            args.videos,
            args.model,
            args.fps,
            VisionEncoder(args.model, args.center_crop),
            regions=not args.global_only,
            fine=not args.global_only and not args.no_details,
            pose=None if args.global_only or args.no_pose else PoseDetector(pose_asset()),
        )
        ix.center_crop = args.center_crop
        size = ix.save(args.out)
        log(
            "saved",
            model=args.model,
            revision=MODELS[args.model].revision,
            device="CPU",
            frames=len(ix.frames),
            fps=args.fps,
            index_bytes=size,
            seconds=round(perf_counter() - start, 4),
        )
        return
    items = queries(args.queries)
    ix = Index.load(args.index)
    search = Search(ix, CachedText(TextEncoder(ix.model)), args.raw)
    verifier: EvidenceSearch | GroundedSearch | None = None
    if not args.raw and not args.rank_only:
        verifier = EvidenceSearch(search)
        if ix.thumbnails is not None and not args.first_pass:
            verifier = GroundedSearch(verifier, World(search.encoder))
    answers = []
    for q in items:
        start = perf_counter()
        if verifier is None:
            answer = search.best(q["text"]).answer(q["id"])
            reason = "rank_only"
        else:
            decision = verifier.decide(q["text"])
            answer = decision.answer(q["id"])
            reason = decision.reason
        answers.append(answer)
        log(
            "retrieved",
            id=q["id"],
            status=answer["status"],
            reason=reason,
            ms=round(1000 * (perf_counter() - start), 3),
        )
    write_json(args.out, answers)


def main() -> int:
    args = parser().parse_args()
    try:
        run(args)
    except (Fail, InvalidArgument, InvalidGraph, InvalidProtobuf, RuntimeException) as exc:
        log("model_error", command=args.command, reason=str(exc))
        return 1
    except (OSError, TypeError, ValueError, cv2.error) as exc:
        log("failed", command=args.command, reason=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
