# Stage 4 · Repeated search

I kept the first 20 answer records unchanged and checked the four new requests against the [surrounding frames](../results/stage4/sequence.jpg). I saved the [frozen Stage 3 output](../results/stage4/baseline.json) before editing search. My [final answers](../results/stage4/answers.json) use a ranking score, with no probability interpretation. These are visual checks on public examples.

## Two failures I investigated

**Q21 · V2, 39.5 s → 50.5 s.** My first answer had both the vehicle and pedestrian, but the pedestrian was still on the right. I combined the person description with the full prompt, shortlisted frames with pose evidence and compared the horizontal positions of two detector boxes with vertical overlap. At 50.5 s I see the pedestrian clearly to the left of the SUV. A broader version moved Q10 from 5.5 to 41 s because a generic person box can belong to a bystander. I kept the pose ranker for explicit postures. A failed box check falls back to the original ranking.

**Q23 · V4, 35 s → 48.5 s.** I had ranked the bend itself. My parser expected the reference at the end. I now separate a leading before/after clause and subtract the gap between the strongest reference and the best one strictly on the required side in the same clip. I add evidence for the carried item to the target. At 41.5 s a bystander obscures part of the bag. At 48.5 s I see the customer back on their feet with the bag hanging from their shoulder.

For Q22 I averaged the moving subject and full target similarities before applying the order penalty. At V2 20 s the bus obscures most of the orange lift, visible earlier at 18 s. The cyclist follows at 35.5 s. Q24 stayed at V3 54.5 s. I see the light-blue person at the table at 43.5 s and the dark figure moving left toward them at 54.5 s. I use soft ordering. I cannot guarantee identity continuity or establish that every cue occurred. I cropped the supplied MEVA excerpts manually for review ([credit 1](../results/stage1/CREDIT.txt), [credit 2](../results/stage2/CREDIT.txt)).

## What repeated inference cost

I used one freshly built index for both runs on a Ryzen 7 7445HS CPU, Windows, Python 3.12. I indexed V1–V4 at 2 FPS, 480 samples in 288.294 s including feature extraction and saving 40,923,954 bytes. I kept the same CLIP full frames, six tiles, sparse fine views, pose features and 640-pixel maximum preview edge. I compared the final ranker with inference caches disabled and enabled, separately from the historical retrieval baseline.

| Run | Setup | Cold through first answer | Cold through all 24 | Warm median | Warm p95 |
|---|---:|---:|---:|---:|---:|
| [Disabled](../results/stage4/uncached.json) | 458.17 ms | 467.18 ms | 1.972 s | 18.678 ms | 148.931 ms |
| [Enabled](../results/stage4/cached.json) | 453.96 ms | 463.32 ms | 1.970 s | 0.748 ms | 4.800 ms |

I ran each mode in a fresh process with weights on disk. I timed from reading queries through loading the index, building models and producing answers in memory. I excluded interpreter startup, imports, downloads and JSON output. The detector loads lazily during the first full pass. I used that pass as warm-up and timed each subsequent request over three complete passes, including ranking and verification. The linked files contain all individual times.

I accepted Codex’s suggestion to reuse inference after checking equality across all passes. I retain up to 256 exact text embeddings and 128 frame/phrase detections per search instance. I recompute the ranking and color checks. All 24 records matched exactly. The gain depends on reuse within one process. I expect little benefit on a fresh batch of unique prompts. The caches consume additional memory and disappear on exit.

```sh
python -m src.repeated --index index --queries results/stage4/all_public.json --out uncached.json --uncached
python -m src.repeated --index index --queries results/stage4/all_public.json --out cached.json
```
