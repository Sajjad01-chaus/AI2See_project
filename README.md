# Find the moment

## Stage 4 · Final submission

[My short report](docs/stage4.md) · [All 24 answers](results/stage4/answers.json) · [Sequence checks](results/stage4/sequence.jpg) · [Uncached measurements](results/stage4/uncached.json) · [Cached measurements](results/stage4/cached.json) · [AI log](AGENT_LOG.md)

I use Python 3.12 on CPU. I keep the MP4s and the index containing previews private. I replace `videos` with the input directory and `queries.json` with any compatible query array, including [the complete public list](results/stage4/all_public.json). First use requires network access for the pinned weights. I can reuse the local model cache offline.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

I built a Python command-line tool that searches silent videos using natural language. I index the clips once, then search the saved frame embeddings for the strongest match across the whole collection.

## Stage 3 · Negative queries

**Final revision.** I added [local object and color verification](docs/stage3-transfer.md). I kept the 20 supplied answers unchanged and improved rejection on 12 development negatives from 4 to 12. On 32 additional prompts the first reserved run rejected 6 of 16 negatives. After a color correction I rejected 8 of 16. I describe the other misses and the cost in my report.

I use the default commands below with a fresh index. My index contains compressed frame previews, so I keep it private alongside the footage. Search downloads the pinned 51 MB [YOLO-World v2 small ONNX export](https://huggingface.co/Instemic/yolo-world-onnx/tree/7e1d02c9467c32b141df81890737490764776785) on first use of the object check. I use the existing CLIP text encoder and ONNX Runtime on CPU. I add `--first-pass` to reproduce my earlier Stage 3 rule. Older indexes without previews use that rule automatically.

I rejected four wrong matches, recovered the sign and the exchange, and kept all 13 earlier answers unchanged. These are my judgments on the supplied footage. On eight additional prompts I reserved for the final check, I got seven right. I rejected a real handbag described as a “tan purse.”

[My calibration and all 20 comparisons](docs/stage3.md) · [Frozen baseline](results/stage3/baseline.json) · [Final answers](results/stage3/answers.json) · [Matches](results/stage3/matches.jpg) · [Rejections](results/stage3/rejections.jpg) · [Agent log](AGENT_LOG.md) · [Changelog](CHANGELOG.md)

I used Python 3.12 and a fresh index of all four MP4s. I replace `videos` with my local video directory and `queries.json` with [the 20 queries](results/stage3/queries.json). I rebuild older indexes to include the color check.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

I keep the original `FOUND` fields and ranking score. For insufficient evidence I return only the ID and `"status": "NOT_FOUND"`. I record the reason on stderr. Invalid inputs and processing failures exit with an error. To replay the Stage 2 ranker I add `--rank-only` to search. I use the earlier snapshots below to reproduce historical measurements.

## Stage 2 · Small objects and interactions

I searched four clips together. My frozen baseline picked a seated person at 1 s for **getting up from the chair**. I added a check for upward shoulder movement on both sides of the candidate frame. My new answer is 9.5 s, between sitting at 9 s and standing at 10 s.

[My experiment and limitations](docs/stage2.md) · [Frozen answers](results/stage2/baseline.json) · [New answers](results/stage2/answers.json) · [Agent log](AGENT_LOG.md) · [Changelog](CHANGELOG.md)

I also [tested different wording and unrelated footage](docs/transfer.md). On 13 reserved paraphrases I judged 11 matches plausible, up from nine. Pink seating and orange snacks still failed with alternate wording.

| Rank-one comparisons | Enlarged evidence |
|---|---|
| [Q01–Q05 · Earlier questions](results/stage2/comparison-1.jpg) | [Original Stage 1 sheet](results/stage1/contact-sheet.jpg) |
| [Q06–Q09 · Small objects](results/stage2/comparison-2.jpg) | [Object close-ups](results/stage2/details.jpg) |
| [Q10–Q13 · Interactions](results/stage2/comparison-3.jpg) | [Half-second neighbors](results/stage2/motion.jpg) |

## How I ran Stage 2

I used Python 3.12 on Windows with a Ryzen 7 7445HS CPU. I kept all four videos in one directory outside the repository. I ran these commands from the repository root in a clean environment, replacing `videos` with the path to that directory and `queries.json` with [my combined query file](results/stage2/queries.json).

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json --rank-only
```

I use each MP4 filename without its extension as the video ID. The query file is a UTF-8 JSON array of objects with `id` and `text`. I return one answer per input in the same order, with `id`, `status`, `video_id`, `time_s` and `score`. In Stages 1 and 2 I return the highest-ranked frame for a valid request. If decoding or inference fails, the command exits with an error and writes diagnostics to stderr.

On first use, the two commands download about 156 MB of pinned CLIP weights and tokenizer data plus 13.5 MB for the pose model from Hugging Face. I cache those files in `.models/`. I use `VIDEO_MODEL_CACHE` to share a cache across working directories. Once the assets are cached, both commands run offline. I keep all video processing local.

I sample at 2 FPS and save CLIP embeddings for the full frame and six overlapping tiles, plus pose detections. At the first sample of each ten-second interval I also encode 45 smaller crops. At search time I average the full-frame and best coarse tile similarities. I use additional evidence from the fine crops for object phrases, pose evidence for recognized actions and a separate timing rule for before/after requests. The score is a ranking value. I describe the [scoring rules, costs and occlusion tests](docs/stage2.md) in my report.

## Stage 1 · Original two-clip baseline

I kept [my original snapshot](https://github.com/Sajjad01-chaus/AI2See_project/tree/e9439781b2102098f28a5b71bf6e0eafa37814e7), [answers](results/stage1/answers.json) and [experiments](docs/stage1.md). To reproduce that baseline here I use only the first two clips, the Stage 1 queries, `--global-only` at indexing and `--rank-only` at search.

### Why I chose the original design

- **Sampling.** I use OpenCV to take the first available frame at or after each half-second tick. I record its actual presentation time relative to the first frame and its zero-based frame number. I reject missing or non-increasing timestamps.
- **Index.** I resize the entire frame to 224 × 224 and encode four images at a time. I store the normalized float32 vectors, frame metadata, configuration and model revision together in `frames.npz`. I check the revision, dimensions, vector norms and time order when loading it with pickle disabled.
- **Search.** I load only the text encoder and the saved index. For 240 vectors, I can compare every frame directly by cosine similarity. I break ties by filename and then frame order. For simple before/after requests, I also check the timing of the reference events within each clip. My [scoring notes](docs/stage1.md) explain what the score means and where the rule fails.
- **Cost.** My default full-frame CLIP run took 16.36 seconds to build a 541,728-byte index. Median warm query latency was 6.42 ms. I compared the models at the same 4 FPS rate before choosing CLIP and then used 2 FPS for the final run.

### How I checked Stage 1

I kept `--raw` so I can repeat the whole-query baseline against the same index. The sheet command reads the selected frames from the original MP4s without running the model again.

```sh
python main.py search --index index --queries queries.json --out baseline.json --raw
python -m src.sheet --videos videos --index index --queries queries.json --answers answers.json --out contact-sheet.jpg
python -m src.benchmark --index index --queries queries.json --out measurements.json
```

## Tests and checks

I used generated clips, synthetic keypoints and deterministic encoders for the tests. In one test I moved the source directory away before searching to check that search can run without the footage. I recorded the real model runs separately for [Stage 1](results/stage1/benchmarks.json) and [Stage 2](results/stage2/benchmarks.json).

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m mypy
ruff check main.py src tests
ruff format --check main.py src tests
```

## References

I used [CLIP](https://proceedings.mlr.press/v139/radford21a.html), evaluated [SigLIP 2](https://arxiv.org/abs/2502.14786) and added [YOLOv8n-pose](https://huggingface.co/undeadrewrite/tessera-models/tree/dce41fb15452eeec1bc965c62fc319aff3646ff2) in Stage 2. I pinned the revisions in [weights.py](src/weights.py). I resized and cropped the MEVA excerpts supplied by AI2SEE for the evidence sheets. [V1–V2 credit](results/stage1/CREDIT.txt) · [V3–V4 credit](results/stage2/CREDIT.txt).
