# Changelog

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
