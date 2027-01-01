# How well did my Stage 2 changes transfer?

I froze [the first Stage 2 version](https://github.com/Sajjad01-chaus/AI2See_project/tree/fb85a11) and [two sets of prompts](https://github.com/Sajjad01-chaus/AI2See_project/commit/31ce80c). I used the first set during development. I saved the second set before editing the ranker and waited until [the refined implementation](https://github.com/Sajjad01-chaus/AI2See_project/tree/e4be09d) was committed to score it. I knew the wording and had already seen the footage. I treat this as a sensitivity check.

I counted a match when the selected frame plausibly showed the subject in context and, where requested, in the action. I accepted alternate timestamps. The hand and clothing ambiguities in my [main review](stage2.md) still apply. These are my visual judgments, separate from the automated tests.

| Check | Earlier version | Refined | What changed |
|---|---:|---:|---|
| [Development phrasing](../results/stage2/wording/paraphrases.json) | [10/13](../results/stage2/wording/before.json) | [13/13](../results/stage2/wording/after.json) | I recovered P06, P10 and P12. |
| [Reserved phrasing](../results/stage2/wording/validation.json) | [9/13](../results/stage2/wording/validation-before.json) | [11/13](../results/stage2/wording/validation-after.json) | I recovered V10 and V12. V04 and V09 still failed. |
| [Unrelated video excerpts](../results/stage2/wording/independent.json) | [8/8](../results/stage2/wording/independent-before.json) | [8/8](../results/stage2/wording/independent-results.json) | I saw no clear gain. These clips have distinct scenes. |

## Where the results changed

- **Backpack.** P06 switched from the gym at 45.5 s to the waiting room at 20 s. I checked that [the winning fine crop](../results/stage2/details.jpg) actually shows the patterned backpack. V06 also picked 20 s.
- **Actions.** I originally recognized “standing” and “reaching” but missed “stands” and “stretches an arm”. I expanded the verb patterns and required human or limb wording to avoid applying pose bonuses to phrases such as “an upright piano”. P10 and V10 now select the person left of the chairs at 2 s. P12 and V12 pick the reach at 43.5 s. This rule still relies on English vocabulary and can miss unfamiliar roles or verbs.
- **Remaining misses.** For “By the windows somebody is seated on pink seating” both versions picked the gym at 21 s. For “Bags of orange snacks laid out beside the lockers” both picked a bus at 15.5 s. I kept these misses visible. I would next test an independent object verifier on new scenes with similar furniture and packaging.

## Independent footage

I used the first 12 seconds of four public OpenCV test videos. I chose queries after previewing the scenes, before scoring them. I decoded frames sequentially with OpenCV and encoded silent MP4s using `mp4v`, preserving dimensions and frame rates. I kept both sets of video files outside Git.

| Local ID | OpenCV source | Frames | What I checked |
|---|---|---:|---|
| cobalt | [david.webm](https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/tracking/david/data/david.webm) | 300 at 25 FPS | Yellow checked shirt and glasses in dim light |
| amber | [dudek.webm](https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/tracking/dudek/data/dudek.webm) | 300 at 25 FPS | Seated person, keyboard and monitor |
| lilac | [faceocc2.webm](https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/tracking/faceocc2/data/faceocc2.webm) | 300 at 25 FPS | Book partially covering a face and artwork on the cover |
| teal | [vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) | 120 at 10 FPS | Road crossing and tripod on grass |

I used the same coarse features for the earlier version, leaving out only the new fine array and running the previous search code. I inspected each returned frame. In the face occlusion example both versions picked 6 s, with the eyes visible over the book. This single example cannot establish reliable occlusion handling.

## What extra distractors changed

I combined the four original and four independent clips. I ran [all 47 queries](../results/stage2/wording/mixed.json) in the order Q, P, V and X. The score can vary because the median fine evidence depends on the collection. Of 47 selections, 45 kept the same video and time, including all 13 supplied queries. P04 changed from the reddish bench in the waiting room to a person at a computer, a regression. X6 moved from 10 to 11 s in the same clip and retained the book. Stability alone does not imply correctness.

I first combined the two sets of cached features. I then ran both evaluator commands from a clean archive of `e4be09d` on the eight MP4s in a single directory. I indexed 576 timestamps in 275.395 s. All 47 answer records, including the rounded scores, matched the feature replay.

## Repeating the checks

I used the [default index](../README.md) for the wording tests and a separate index for the unrelated clips. I used the same filenames in the combined directory. To reproduce the earlier results I use the commands from commit `fb85a11` with the same query files and videos.

```sh
python main.py search --index index --queries results/stage2/wording/paraphrases.json --out paraphrases-out.json
python main.py search --index index --queries results/stage2/wording/validation.json --out validation-out.json
python main.py index --videos independent-clips --out index-independent
python main.py search --index index-independent --queries results/stage2/wording/independent.json --out independent-out.json
python main.py index --videos eight-clips --out index-eight
python -c "from pathlib import Path; from src.common import queries,write_json; p=Path('results/stage2'); write_json(Path('mixed-prompts.json'),queries(p/'queries.json')+[q for n in ('paraphrases','validation','independent') for q in queries(p/'wording'/(n+'.json'))])"
python main.py search --index index-eight --queries mixed-prompts.json --out mixed-out.json
```
