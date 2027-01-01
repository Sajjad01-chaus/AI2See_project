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
