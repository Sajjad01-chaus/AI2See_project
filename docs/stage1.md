# Stage 1 · My retrieval experiments

I chose full-frame CLIP at 2 FPS. I could see the requested subjects in all five selected frames, with one ambiguity in the pedestrian result. I used both clips during development, so these observations can't establish how well my approach will work on unseen videos.

## What I saw

| Query | Selected frame | What is visible |
|---|---|---|
| Q01 | V1 · 23.0 s | Several rows of seating in a waiting area |
| Q02 | V2 · 19.0 s | Large white bus passing in front of parked cars |
| Q03 | V2 · 35.5 s | Rider on a bicycle just left of the red SUV |
| Q04 | V1 · 5.0 s | Person seated on the right end of the pink bench by the windows |
| Q05 | V2 · 54.5 s | Pedestrian crossing the foreground after the bus and cyclist passed |

I compared the [five selected frames](../results/stage1/contact-sheet.jpg) with nearby moments. For Q05, the pedestrian moves left relative to the parked cars between 54 and 55 seconds. I interpreted “gone” as clear of the foreground crossing. A distant bus is still visible at the upper right. My ranking rule cannot verify complete absence or track direction.

## What I measured

I ran Python 3.12 on Windows with an AMD Ryzen 7 7445HS, ONNX Runtime's CPUExecutionProvider, four intra-op threads and cached weights. Both clips have 1,800 frames at 30 FPS. For each configuration I decoded 3,600 frames and embedded the subset shown below.

I timed one indexing pass from encoder loading through saving the index. I excluded interpreter startup and network transfers. For warm search, I ran all five prompts once, then timed ten repetitions of each prompt individually. Those 50 measurements include tokenization, text inference and ranking. They exclude initialization, file I/O and rendering.

| Encoder and view | FPS | Embedded | Index time (s) | Bytes | Warm median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| CLIP full | 1 | 120 | 10.19 | 271,376 | 6.37 | 17.25 |
| **CLIP full** | **2** | **240** | **16.36** | **541,728** | **6.42** | **17.01** |
| CLIP full | 4 | 480 | 26.79 | 1,087,208 | 5.88 | 15.84 |
| CLIP center | 2 | 240 | 15.03 | 541,724 | 6.04 | 16.22 |
| CLIP center | 4 | 480 | 24.12 | 1,087,196 | 6.19 | 16.46 |
| SigLIP 2 full | 4 | 480 | 272.27 | 1,578,732 | 27.79 | 86.15 |

My default configuration averaged **8.27 ms** per warm query. I ran the first two 4 FPS experiments before adding the crop setting to the index metadata. I included that setting in the file sizes above. [Full measurements and selections](../results/stage1/benchmarks.json).

## What changed my decision

**Sampling rate.** At 1 FPS I got the cyclist at 31 s. At 2 FPS I got the cyclist at 35.5 s. Both moments looked plausible. I chose 2 FPS to halve the interval between samples for brief actions. Going to 4 FPS doubled the index size again without a clear visual benefit. I can still miss an event that falls entirely between samples.

**Image framing.** With a center crop at 2 FPS I got the parking lot at 33.5 s for the pink bench query. When I changed only the image view to a full-frame resize, I got the person on the bench at 5 s. My hypothesis is that the wider view preserves useful scene context. The trade-off is distortion when resizing a wide frame to a square. I'd test this on more examples with objects at different distances from the image center.

**Model choice.** At 4 FPS, SigLIP 2 found the right room for Q04 but picked a cyclist at 35.27 s for Q05. It took about ten times as long to index as full-frame CLIP at the same rate. I based my choice on these specific quantized exports and this CPU.

**Reproducibility.** I compared the full-frame CLIP embeddings at timestamps common to the 2 and 4 FPS runs. Their median cosine similarity was 0.987. I used batches of four, but changing the rate also changed the other frames in each batch. I can't attribute every ranking change to sampling alone.

## Why the pedestrian query initially found the bus

I suspected that CLIP was matching the nouns in “after the bus and bicycle are gone.” If so, removing that clause should shift the top result from a bus or bicycle to a pedestrian. I tested that prediction on the same 2 FPS full-frame index.

| Text or scoring change | Top match in V2 |
|---|---|
| I used the whole question | Bus at 19 s |
| I removed only the request verb | Bus at 19 s |
| I searched for the pedestrian action alone | Pedestrian at 54.5 s |
| I added the same-clip ordering rule | Pedestrian at 54.5 s |

The bus and bicycle references peaked separately at 19 and 35.5 s. Isolating the action accounted for the improvement here. I tested the ordering rule separately with synthetic clips where changing the temporal condition changes which frame should win.

### How I score a frame

For an ordinary request, I take cosine similarity with the cleaned query. For a simple trailing before/after clause, I score the target and each reference separately. I split coordinated references on “and” and remove trailing phrases such as “are gone.”

For each reference, I take its best cosine across the collection and subtract its best cosine strictly earlier in the same clip for “after,” or strictly later for “before.” I use −1 when there are no frames on that side. I subtract the mean of those differences from the target cosine. I use a running maximum in each direction so the work is linear in the number of frames per reference.

I use this score only for ranking. The rule cannot establish disappearance, handle nested clauses or apply numeric time filters.

## Where a shorter prompt still fails

I shortened the bench prompt to “A person sitting on a red bench.” CLIP switched to V2 at 34 s. SigLIP 2 stayed in V1. Adding “security camera footage of” helped CLIP on that bench prompt but moved the transit vehicle prompt to a frame with a pedestrian. I kept one prompt per concept to limit inference cost and avoid picking templates separately for each question.

I chose these [five wording probes](../results/stage1/paraphrases.json) during development and ran them on the same clips. [Probe outputs](../results/stage1/probes.json).

## How I ran the comparisons

I ran the default index command in the README first. I used separate output directories for each configuration. Substitute the local packet paths for `videos` and `queries.json`.

```sh
python main.py index --videos videos --out index-1 --fps 1
python main.py index --videos videos --out index-4 --fps 4
python main.py index --videos videos --out index-center --center-crop
python main.py index --videos videos --out index-center4 --fps 4 --center-crop
python main.py index --videos videos --out index-sig --model siglip2 --fps 4
python -m src.benchmark --index index index-1 index-4 index-center index-center4 index-sig --queries queries.json --out measurements.json
python -m src.benchmark --index index index-sig --queries results/stage1/paraphrases.json --out probes.json
```

For both models I used `onnx/vision_model_quantized.onnx`, `onnx/text_model_quantized.onnx` and the same revision's `tokenizer.json`.

- [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) · `6b7c523703ae26e39be4b03774966f8571c7f523` · 224 pixels, 512 dimensions, CLIP mean and standard deviation, bicubic resize.
- [onnx-community/siglip2-base-patch16-384-ONNX](https://huggingface.co/onnx-community/siglip2-base-patch16-384-ONNX/tree/99f5d40afb5331b81eecee4bb02c360fbb9cdf8a) · `99f5d40afb5331b81eecee4bb02c360fbb9cdf8a` · 384 pixels, 768 dimensions, bilinear resize, RGB scaled to [−1, 1], 64-token padding.
