# Find the moment

I built a Python command-line tool that searches silent videos using natural language. I index the clips once, then search the saved frame embeddings for the strongest match across the whole collection.

The most instructive failure came from a request for a pedestrian walking left **after the bus and bicycle were gone**. My first search returned the bus at 19 seconds. When I separated the action from its timing conditions, the same index returned the pedestrian at 54.5 seconds.

[My results](results/stage1/answers.json) · [Five-frame contact sheet](results/stage1/contact-sheet.jpg) · [Experiments and limitations](docs/stage1.md) · [How I used Codex](AGENT_LOG.md)

## How I ran Stage 1

I used Python 3.12 on Windows with a Ryzen 7 7445HS CPU. I kept the videos outside the repository. Replace `videos` and `queries.json` below with the local packet paths. Run from the repository root in a clean Python environment.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

I use each MP4 filename without its extension as the video ID. The query file is a UTF-8 JSON array of objects with `id` and `text`. I return one answer per input in the same order, with `id`, `status`, `video_id`, `time_s` and `score`. For Stage 1 I always return the highest-ranked frame for a valid request. If decoding or inference fails, the command exits with an error and writes diagnostics to stderr.

On first use, the two commands download about 156 MB of pinned CLIP weights and tokenizer data from Hugging Face. I cache those files in `.models/`. Set `VIDEO_MODEL_CACHE` to share a cache across working directories. Once the assets are cached, both commands run offline. I keep all video processing local.

## Why I chose this design

- **Sampling.** I use OpenCV to take the first available frame at or after each half-second tick. I record its actual presentation time relative to the first frame and its zero-based frame number. I reject missing or non-increasing timestamps.
- **Index.** I resize the entire frame to 224 × 224 and encode four images at a time. I store the normalized float32 vectors, frame metadata, configuration and model revision together in `frames.npz`. I check the revision, dimensions, vector norms and time order when loading it with pickle disabled.
- **Search.** I load only the text encoder and the saved index. For 240 vectors, I can compare every frame directly by cosine similarity. I break ties by filename and then frame order. For simple before/after requests, I also check the timing of the reference events within each clip. My [scoring notes](docs/stage1.md) explain what the score means and where the rule fails.
- **Cost.** My default full-frame CLIP run took 16.36 seconds to build a 541,728-byte index. Median warm query latency was 6.42 ms. I compared the models at the same 4 FPS rate before choosing CLIP and then used 2 FPS for the final run.

## How I checked the results

I kept `--raw` so I can repeat the whole-query baseline against the same index. The sheet command reads the selected frames from the original MP4s without running the model again.

```sh
python main.py search --index index --queries queries.json --out baseline.json --raw
python -m src.sheet --videos videos --index index --queries queries.json --answers answers.json --out contact-sheet.jpg
python -m src.benchmark --index index --queries queries.json --out measurements.json
```

I used generated clips and deterministic encoders for the tests. In one test I moved the source directory away before searching to check that search can run without the footage. I recorded the real model runs separately in [benchmarks.json](results/stage1/benchmarks.json).

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m mypy
ruff check main.py src tests
ruff format --check main.py src tests
```

## References

I used [CLIP](https://proceedings.mlr.press/v139/radford21a.html) and evaluated [SigLIP 2](https://arxiv.org/abs/2502.14786). I listed the exact ONNX revisions and preprocessing choices in [my experiment notes](docs/stage1.md). I used the MEVA excerpts supplied by AI2SEE for the resized contact sheet. [Dataset credit and license](results/stage1/CREDIT.txt).
