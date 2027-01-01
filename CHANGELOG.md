# Changelog

## Stage 4 — Repeated search

I froze the original 24 results in `a387a52`, separated the timing cue from the target in `1ec5b22`, added bounded inference caches in `5d217be` and recorded the two runs and visual evidence in `ac64d13`. I kept all earlier snapshots intact.

## Stage 1 — Find the moment

I grouped my first local checkpoint into focused commits before publishing so the baseline and the changes can be reviewed separately.

| Commit | What I changed and why |
|---|---|
| [f1e9c81](https://github.com/Sajjad01-chaus/AI2See_project/commit/f1e9c81) | I saved frame embeddings with clip-relative timestamps so I could search without decoding the videos again. |
| [8a2b8ce](https://github.com/Sajjad01-chaus/AI2See_project/commit/8a2b8ce) | I established the whole-query cosine baseline. It picked the bus for the pedestrian question. |
| [fe182ea](https://github.com/Sajjad01-chaus/AI2See_project/commit/fe182ea) | I separated the target action from timing conditions and tested ordering within each clip. |
| [267cca3](https://github.com/Sajjad01-chaus/AI2See_project/commit/267cca3) | I compared encoders, sampling rates, crop settings and prompt wording. |
| [b836803](https://github.com/Sajjad01-chaus/AI2See_project/commit/b836803) | I saved the answers and contact sheet and verified the selected frames against sequential decoding. |

## Stage 2 — Small objects and interactions

| Commit | What I changed and why |
|---|---|
| [ccefa37](https://github.com/Sajjad01-chaus/AI2See_project/commit/ccefa37) | I froze the Stage 1 results on four clips and predicted how cropping might help the missed backpack. |
| [0ec28d9](https://github.com/Sajjad01-chaus/AI2See_project/commit/0ec28d9) | I indexed six overlapping crops alongside each original frame to preserve edge details. |
| [9138a99](https://github.com/Sajjad01-chaus/AI2See_project/commit/9138a99) | I combined scene and crop scores, added pose and movement cues and tested missing joints and stationary figures. |
| [6b9b951](https://github.com/Sajjad01-chaus/AI2See_project/commit/6b9b951) | I compared the two rankings, checked the selected frames against sequential decoding and measured the effects of missing keypoints. |

I kept the [exact Stage 1 snapshot](https://github.com/Sajjad01-chaus/AI2See_project/tree/e9439781b2102098f28a5b71bf6e0eafa37814e7) available. I recorded my [Stage 2 review, costs and reproduction steps](docs/stage2.md).

### Stage 2 follow-up

| Commit | What I changed and why |
|---|---|
| [31ce80c](https://github.com/Sajjad01-chaus/AI2See_project/commit/31ce80c) | I recorded the wording failures and reserved a second set of 13 prompts. |
| [ab26573](https://github.com/Sajjad01-chaus/AI2See_project/commit/ab26573) | I recovered two missed action phrases and tested nonhuman uses of the same words. |
| [e4be09d](https://github.com/Sajjad01-chaus/AI2See_project/commit/e4be09d) | I added object phrase scoring on sparse fine crops and kept older indexes readable. |
| [23d01d6](https://github.com/Sajjad01-chaus/AI2See_project/commit/23d01d6) | I saved the new evidence, benchmark results and comparisons on alternate wording and unrelated clips. |

I recorded the effect of adding four distractor videos in my [transfer report](docs/transfer.md).

## Stage 3 — Negative queries

| Commit | What I changed and why |
|---|---|
| [7dd660b](https://github.com/Sajjad01-chaus/AI2See_project/commit/7dd660b) | I saved 20 baseline matches and chose a calibration split before changing search. |
| [87f87cb](https://github.com/Sajjad01-chaus/AI2See_project/commit/87f87cb) | I added color counts and a two-person wrist check after inspecting the coach and exchange. |
| [6bab1db](https://github.com/Sajjad01-chaus/AI2See_project/commit/6bab1db) | I fixed the first rejection rule and preserved the earlier ranker. |
| [2170640](https://github.com/Sajjad01-chaus/AI2See_project/commit/2170640) | I saved the handbag regression and reserved eight more prompts. |
| [252176c](https://github.com/Sajjad01-chaus/AI2See_project/commit/252176c) | I limited the influence of a crop when context scores nearly tie. |
| [ae34a36](https://github.com/Sajjad01-chaus/AI2See_project/commit/ae34a36) | I verified the answers and saved evidence for all seven new queries. |

I followed [my first Stage 3 release](https://github.com/Sajjad01-chaus/AI2See_project/commit/f2db4e6) with separate commits for the evaluation split (`b7a4ea0`), private previews (`719c1ba`), detector (`e82b392`), object and setting checks (`adf2b6a`), jump evidence (`4cdf8f7`), first comparison (`00117c1`) and second-instance color correction (`e53f40b`). I recorded the costs and remaining false matches in [my follow-up report](docs/stage3-transfer.md).
