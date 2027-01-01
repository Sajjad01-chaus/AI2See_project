# Stage 3 · When I return no match

I kept this report for the first Stage 3 release. My [follow-up evaluation](stage3-transfer.md) covers the current detector, additional checks, new footage and updated costs. The 20 supplied answers are identical across both revisions.

On the 20 supplied questions I judged 16 requests present and four absent. I rejected **four false matches**, recovered two genuine events the baseline missed and lost **zero genuine matches** in my final run. I lost one in my first attempt. On eight new prompts I kept separate for the last check, I got seven right. These are my visual judgments on a small sample.

[All queries](../results/stage3/queries.json) · [Frozen answers](../results/stage3/baseline.json) · [Final answers](../results/stage3/answers.json) · [Positive evidence](../results/stage3/matches.jpg) · [Rejected frames](../results/stage3/rejections.jpg)

## What I saw

| Query | Frozen Stage 2 | Final Stage 3 | Evidence at the selected time |
|---|---|---|---|
| Q01 | V1 30 s | Same | Rows of seats in the waiting room |
| Q02 | V2 16.5 s | Same | White coach in the foreground |
| Q03 | V2 35.5 s | Same | Rider passing parked cars |
| Q04 | V1 5 s | Same | Person on the pink bench by the window |
| Q05 | V2 52 s | Same | Pedestrian walking left after the vehicles pass |
| Q06 | V1 20 s | Same | Camouflage backpack on the right bench |
| Q07 | V2 12 s | Same | Small red hydrant at far left, partly hidden |
| Q08 | V3 10 s | Same | Silver dispensers at left by the bleachers |
| Q09 | V4 0 s | Same | Orange packets on the near table |
| Q10 | V3 5.5 s | Same | Red top standing left of the chairs |
| Q11 | V4 34.5 s | Same | Bend over a bag, shoes partly obscured |
| Q12 | V3 43.5 s | Same | Arm extended toward the drinks |
| Q13 | V4 9.5 s | Same | Rising between the seated and upright frames |
| Q14 | V3 44.5 s | NOT_FOUND | Gym floor, rider only outdoors |
| Q15 | V4 10 s | V1 10 s | Small sign on a thin pole at far left |
| Q16 | V2 15 s | NOT_FOUND | White bus with blue stripes |
| Q17 | V1 5 s | Same | Light handbag beside a seated person in a light top |
| Q18 | V4 27 s | NOT_FOUND | Lockers and customers, no yellow helmet visible |
| Q19 | V1 4 s | V4 51.5 s | Customer in dark glasses and seller reach across the snacks. I cannot identify the item. |
| Q20 | V2 35.5 s | NOT_FOUND | Moving rider outdoors, no bike beside the pink bench |

I checked the retrieved frames, [earlier close-ups and action sequences](stage2.md), a five-second overview of each clip and a one-second sequence around the snack table. A missed brief event is possible. I used manual crops only for review. For the two new sheets I resized and cropped the AI2SEE excerpts under [the V1–V2 credit](../results/stage1/CREDIT.txt) and [V3–V4 credit](../results/stage2/CREDIT.txt).

## How I chose the rule

I saved all 20 predictions from [the submitted Stage 2 commit](https://github.com/Sajjad01-chaus/AI2See_project/commit/29856f5995d12ba4dcfaf4efd6478bc453a63070) before editing code. I saw all baseline scores. I [reserved Q17, Q18 and Q20](https://github.com/Sajjad01-chaus/AI2See_project/commit/7dd660b) before tuning. I used Q02, Q03, Q06, Q09, Q14, Q15, Q16 and Q19 for development and the other nine earlier questions for regression checks.

The wrong yellow bus scored 0.289, above the real backpack at 0.245. I could not separate them with a single cutoff. I added three checks to [my default CLIP search](../src/evidence.py).

1. **Subject and location.** For simple requests I score the object and final location phrase separately. For each clip I take the larger of the two drops from their respective collection peaks. I reject if even the smallest such gap exceeds 0.020. I chose that value between the backpack (0.0117) and the cyclist in the gym (0.0345). This checks clip compatibility only. Two things can occur at different times or in unrelated parts of the frame. With a single clip the gap is always zero.
2. **Explicit vivid color.** I tried substituting color words, but even the wrong yellow bus scored competitively in the full frame. I instead count saturated pixels at indexing time. For words like “bright yellow” I require eight pixels in one 8 × 8 window of the selected 480 × 270 view, with saturation ≥110, value ≥145 and circular OpenCV hue distance ≤9. I chose one eighth of a window to ignore isolated noise. Q16 had zero. I avoid applying that threshold to ordinary color descriptions because the real orange packets had only two matching pixels. An unrelated patch can still pass the check.
3. **Weak evidence.** I set a loose ranking floor of 0.23 below the lowest genuine development winner. For parsed subjects below 0.24 I also require a peak at least 0.015 above the median in either the coarse or fine views. I chose that margin just below the sign’s coarse uplift of 0.016. These are heuristics on one encoder and collection. My reported score ranks frames and has no probability interpretation.

I rerank before deciding. For exchanges I add up to 0.06 for opposing reaches with nearby visible wrists in the same detector view. I needed to overcome a 0.019 deficit for the correct clip. The hand cue alone peaked in the gym. For objects I allow a different clip to win when both the strongest fine crop and the location favor it. I add up to 0.04 of above-median crop similarity at the actual sampled frame, capped by the location advantage over the original clip.

## What failed outside development

- **First reserved run.** [My first rule](https://github.com/Sajjad01-chaus/AI2See_project/commit/6bab1db) rejected Q18 and Q20 correctly but moved Q17 to the gym. Both contexts rounded to 0.233. A tiny lead on “a seated person wearing a light top” allowed too large a crop bonus. I [saved that regression](../results/stage3/first-pass.json) before [adding the cap](https://github.com/Sajjad01-chaus/AI2See_project/commit/252176c). Q17 then returned to V1. I count it as development after that correction.
- **[First eight probes](../results/stage3/probes.json).** I kept all four positives and rejected two of four negatives. I [accepted a blue coach and a giraffe](../results/stage3/probe-answers.json). Blue stripes and scene similarity can mislead the model.
- **[Eight fresh prompts](../results/stage3/reserved.json).** I committed these before the correction and [ran them afterward](../results/stage3/reserved-answers.json). I rejected all four negatives and kept three of four positives. The “tan purse” candidate scored 0.226 at V1 8 s, below my floor. I left the threshold fixed. These prompts reuse the same scenes.
- **[Four independent clips](transfer.md).** All [eight positive answers](../results/stage3/independent-answers.json) matched my earlier results exactly. This checks retention on other footage. I have no independent negative labels for those clips.

## Cost and reproduction

I used the [README commands](../README.md) with the same pinned models, Ryzen 7 7445HS CPU and 2 FPS grid. Indexing 480 frames took 215.04 s. The index grew from 10,256,560 to 10,272,238 bytes. I verified that the previous vectors, tiles, fine crops, pose arrays and timestamps were identical. After one warm pass I alternated the order of both rankers over ten repeats of all 20 questions. Median latency rose from 6.94 to 14.53 ms and p95 from 12.97 to 22.38 ms.

I rebuilt the index from a clean archive of `6bab1db` with cached weights. I replayed search from a clean archive of `252176c` on that index and a separate fresh index of the independent clips. I reproduced all 64 records byte for byte across the baseline, final answers, two probe files and independent answers. For the baseline I add `--rank-only`. For each probe file I substitute its path for `--queries`. I compared 25 distinct selected frames with sequential decoding. All matched.
