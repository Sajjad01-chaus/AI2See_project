# Stage 2 · Search for details

## What I observed before changing the code

I ran the frozen [Stage 1 commit](https://github.com/Sajjad01-chaus/AI2See_project/commit/e9439781b2102098f28a5b71bf6e0eafa37814e7) on all four MP4s together. I concatenated the two query arrays in packet order. My [baseline answers](../results/stage2/baseline.json) cover all 13 questions. At 2 FPS I embedded 480 frames in 37.056 s. My index occupied 1,082,408 bytes. After warm-up I measured 7.168 ms median and 17.089 ms p95 over 130 requests on the Stage 1 CPU.

For Q06 I got V3 at 54.5 s. I inspected that gym frame and found chairs, bleachers and a drinks table. In V1 at 5 s I could see the patterned backpack on the black bench to the right of the pink seat. The bag is only about 3–4% of the image width, roughly eight pixels when I squeeze the entire view to 224 pixels. I suspect the embedding responds more to the general seating area than to the bag.

**My prediction.** Keeping the frame grid and CLIP weights fixed, I expect the best matching overlapping square crop to give the bag more visual detail and raise V1 above V3 for Q06. I will compare the full frame, local crops and a combination on the same collection. I expect a cost in indexing time and the risk of losing scene context. I'll check all five earlier requests, including Q01, which already switched from the waiting room to the gym when I expanded the archive.

## What changed at rank one

I saved [my prediction before implementation](https://github.com/Sajjad01-chaus/AI2See_project/commit/ccefa37). I checked the same 13 questions against the same 480 timestamps. For each pair I looked for the object in its stated context or the action in progress. I used the adjacent samples to check motion. These are my judgments on development examples. I have no hidden evaluation labels.

[Earlier queries](../results/stage2/comparison-1.jpg) · [Small objects](../results/stage2/comparison-2.jpg) · [Interactions](../results/stage2/comparison-3.jpg) · [Final JSON](../results/stage2/answers.json)

| Query | Frozen Stage 1 on four clips | Stage 2 | What I saw |
|---|---|---|---|
| Q01 | V3 10 s | V1 30 s | I recovered the waiting room. The gym also has rows of seats. |
| Q02 | V2 19 s | V2 16.5 s | I see the whole bus earlier in its pass. |
| Q03 | V2 35.5 s | V2 35.5 s | Same rider between cars. |
| Q04 | V1 5 s | V1 5 s | Same seated person by the window. |
| Q05 | V2 54.5 s | V2 52 s | I see the pedestrian farther right in the same leftward walk, after the vehicles pass. |
| Q06 | V3 54.5 s | V1 18.5 s | I can see the patterned bag on the right bench. |
| Q07 | V2 12.5 s | V2 12 s | The hydrant is at the far left. A parked car hides its base in both frames. |
| Q08 | V3 5.5 s | V3 6 s | I see the silver dispensers on the table in both. |
| Q09 | V4 55.5 s | V4 0 s | I see the snacks in both, with a clear view at the start. |
| Q10 | V3 0 s | V3 5.5 s | The red top is left of the chairs in both. The first looks mid-step. I prefer the clearer standing pose. |
| Q11 | V4 53 s | V4 34.5 s | I see the bend over the floor bag. The bag and bystander partly obscure the shoes. Hair detail is weak. |
| Q12 | V3 35 s | V3 43.5 s | The outstretched hand now reaches the drinks table. I cannot confirm which item it touches. |
| Q13 | V4 1 s | V4 9.5 s | I see the transition between sitting at 9 s and standing at 10 s. |

I count five clear corrections (Q01, Q06, Q11–Q13), one clearer pose (Q10) and seven retained matches. I found no lost match on Q01–Q05 in the final run. I would review Q11 closely if every appearance detail must be visible simultaneously. I cannot extrapolate an accuracy percentage from these examples.

![My review crops of the four small objects](../results/stage2/details.jpg)

## What the crops explain

I kept the full-frame embedding and took six overlapping views per frame in the same decoding pass. At 1920 × 1080 each square is 734 pixels wide. I used a 3 × 2 grid covering both outer edges. My visual score is half the full-frame cosine plus half the largest tile cosine. I wanted to retain the scene when a crop omits a relationship. In my [replay](../results/stage2/ablation.json), tiles alone moved the chair transition to the wrong clip.

For Q06 I measured the best score per clip at each step.

| View | V1 | V2 | V3 | V4 |
|---|---:|---:|---:|---:|
| Whole frame | 0.20566 | 0.20854 | **0.21542** | 0.21196 |
| Best tile | **0.27198** | 0.23823 | 0.24895 | 0.23919 |
| Equal mix at each timestamp | **0.23304** | 0.21790 | 0.22668 | 0.22557 |

My ranking prediction held. My explanation was incomplete. At 18.5 s the strongest tile was bottom center (0.26451), outside the backpack on the right. The upper-right tile scored 0.20905. The bench may be driving the win. I would test on other rooms with similar benches and different bags before trusting object localization. I made the close-ups by cropping the selected frames for review after search. They never enter the index or scoring path.

## How I ranked actions

I used the same [CLIP weights and preprocessing](stage1.md). I added a pinned [YOLOv8n-pose ONNX export](https://huggingface.co/undeadrewrite/tessera-models/tree/dce41fb15452eeec1bc965c62fc319aff3646ff2) (AGPL-3.0, downloaded separately) with the [COCO keypoint layout](https://docs.ultralytics.com/datasets/pose/coco/). I ran it on three overlapping square views resized to 640 × 640. I kept low-score candidates down to 0.10 because the gym subjects are small. I applied per-view non-maximum suppression at 0.45 IoU and took the strongest pose contribution per frame so overlapping detections do not add up.

For a place as the subject I prepend `security camera footage of`. Without it, even the mixed score chose the gym for Q01. Adding the prefix everywhere also changed unrelated searches, so I limited it to place nouns. For simple ordering questions I kept my Stage 1 within-clip timing penalty. For other recognized actions I add at most 0.04 to the visual score. I scale that bonus by detector confidence, person height and approximate torso color. The first supported color before the verb is a weak cue. It can confuse jacket color and shoe color. Scores rank frames within one request and are uncalibrated.

- I estimate standing from body shape and visible head height. I have no explicit chair boundary detector.
- For a bend I look for a lowered head and a visible wrist below the hips. For a reach I combine sideways displacement with shoulder-to-wrist extension. The sideways measure alone favored a raised hand at 53.5 s.
- For these two actions I also check upper-body movement relative to the shoulders in an adjacent sample. For rising I require shoulders moving up on both sides of the selected timestamp. I match the nearest center within 32% of body height in the same crop and clip. People crossing can swap matches.

![My half-second neighbors around the selected actions](../results/stage2/motion.jpg)

## What happens under occlusion

I ignore joint confidence at or below 0.25. My first standing rule used a weak head estimate and chose V3 at 18.5 s behind the chairs. With the visibility check I got 5.5 s. I replayed the real detections with selected confidences set to zero. This isolates missing pose evidence while leaving the RGB embeddings unchanged. A real obstruction can affect both.

| Evidence removed | What I measured |
|---|---|
| Knees and ankles | All 13 answers and scores stayed identical. My cues do not use these joints. |
| Wrists on alternating samples | I tried both phases. The bend stayed at 34 or 34.5 s. The reach stayed at 43.5 s in one run and moved to 54 s in the other, where the hand extends toward the table edge and the target is less clear. |
| Both wrists throughout | I lost the bend and reach. They reverted to V1 at 30 s and V3 at 33.5 s. The rise stayed at 9.5 s. |
| Both shoulders throughout | All four action searches fell back to the combined visual ranking. |

I tested a stationary synthetic pose in [my regression tests](../tests/test_actions.py). It earns no motion bonus, but it can still support standing. For explicit mannequin or statue requests I use visual similarity alone. I did not identify a confirmed mannequin example in this packet. I cannot reliably distinguish a motionless person from a mannequin, recover fully hidden evidence or verify every person in a scene. I return one frame per query.

## Cost and reproducibility

I measured all runs on the same CPU at 2 FPS. I timed index construction including model initialization and saving. I repeated each of the 13 queries ten times after warm-up with the index and text model loaded. My [side-by-side measurements](../results/stage2/benchmarks.json) use one benchmark invocation for all three indexes. I report the original frozen timing separately above.

| Index | Build time | Bytes on disk | Warm median | Warm p95 |
|---|---:|---:|---:|---:|
| Full frame | 37.056 s | 1,082,408 | 5.988 ms | 14.383 ms |
| Full frame and tiles | 140.938 s | 6,980,894 | 5.805 ms | 13.945 ms |
| Full frame, tiles and poses | 212.889 s | 8,044,344 | 5.751 ms | 13.341 ms |

I paid about 5.7× the build time and 7.4× the disk space. I would treat the small warm latency differences as run variation. I verified identical full-frame vectors across runs and identical tile vectors with and without pose. From a clean archive of [9138a99](https://github.com/Sajjad01-chaus/AI2See_project/commit/9138a99), I rebuilt the index in 190.367 s and reproduced all 13 answers exactly. I also compared all 26 selections (23 distinct frames) with sequential decoding pixel for pixel.

I used the [README commands](../README.md) for the default index. To reproduce the other measurements I ran the following with all four clips in the same external directory. In the replay each triple is video ID, seconds and score. The global variant reproduces the frozen answers. The tile and combined variants include the place prompt. I used `--raw` only as a separate whole-query diagnostic.

```sh
python main.py index --videos videos --out index-global --global-only
python main.py index --videos videos --out index-tiles --no-pose
python -m src.benchmark --index index-global index-tiles index --queries results/stage2/queries.json --out timings.json
python -m src.ablate --index index --queries results/stage2/queries.json --out replay.json
python -m src.compare --videos videos --index index --queries results/stage2/queries.json --baseline results/stage2/baseline.json --answers answers.json --out review --groups 5 4 4 --verify
```

I used the MEVA excerpts supplied by AI2SEE. I resized and cropped frames for review. [V1–V2 credit](../results/stage1/CREDIT.txt) · [V3–V4 credit](../results/stage2/CREDIT.txt).
