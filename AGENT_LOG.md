# How I used Codex in Stage 1

## What I asked for

I asked Codex to build a local video retrieval baseline, compare CLIP and SigLIP 2 on CPU, and explain the trade-offs. I wanted the same commands to work on new video IDs, paths and queries.

## What I checked with Codex

I used Codex to run both encoders on the same 480 timestamps, compare whole-query and split-query scores, and inspect the selected frames and their neighbors. For the contact sheet, I had Codex compare the five frames read by seeking with the corresponding frames from sequential decoding. All five matched pixel for pixel.

I also had Codex rerun the two commands from a clean Git archive with the weights cached. All five answer records matched. The automated tests cover a separate case where the videos are unavailable at search time.

## What I decided

I kept full-frame CLIP at 2 FPS. At the same 4 FPS sampling rate, SigLIP 2 took about ten times as long to index and still retrieved a cyclist for the pedestrian query. I kept the original scoring path behind `--raw` so I can reproduce that kind of failure. I documented the [shorter bench query that still fails](docs/stage1.md) alongside the improvements.
