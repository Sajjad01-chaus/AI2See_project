# Stage 3 follow-up · Testing new descriptions and footage

## Results

I ran 126 requests with the earlier and revised rules. I counted a false acceptance when I returned a frame for an absent request. I checked the visible evidence separately because a correct presence decision can still select the wrong frame.

| Comparison | Earlier rule | Current rule |
|---|---|---|
| [20 packet queries](../results/stage3/transfer/official-comparison.json) | 16 found, 4 rejected | All 20 records identical |
| [12 development pairs](../results/stage3/transfer/development-comparison.json) | 4/12 negatives rejected | 12/12 rejected, 12/12 positives retained |
| 26 earlier paraphrases in that same file | 23/26 retained | 26/26 retained |
| [16 previous probes](../results/stage3/transfer/probes-comparison.json) | 6/8 negatives rejected, 7/8 positives retained | 8/8 rejected, 8/8 retained |
| [Eight earlier independent positives](../results/stage3/transfer/independent-comparison.json) | 8/8 retained | All eight records identical |
| [16 new descriptions](../results/stage3/transfer/wording-comparison.json) | 0/8 negatives rejected, 7/8 positives retained | 4/8 rejected, 7/8 retained |
| [16 prompts on four new clips](../results/stage3/transfer/unseen-comparison.json) | 1/8 negatives rejected, 8/8 positives retained | 4/8 rejected, 8/8 retained |

I froze the implementation at [4cdf8f7](https://github.com/Sajjad01-chaus/AI2See_project/commit/4cdf8f7) before the last two sets. I [saved the first run](https://github.com/Sajjad01-chaus/AI2See_project/tree/00117c1/results/stage3/transfer) before changing the color rule. On those 32 prompts I first kept 14/16 positives and rejected 6/16 negatives. For FOUND decisions that gives 58.3% precision and 87.5% recall, up from 50% precision but down from 93.8% recall. I inspected U3P and saw that the detector chose the pale car at the bottom instead of the red car at the top. I added a second detection with the requested color and checked color terms after “with”. That recovered U3P and rejected U2N and W1N. On replay I measured 65.2% precision and 93.8% recall. I treat the replay as development evidence.

I judged 13 of those 16 positive requests visually plausible in the final run. W3P picked a bus for a handbag, W8P rejected real snacks and U8P picked bottles for shop glassware. I saw a cyclist in U4P but could only partly see the rider. I still returned eight false matches including a handstand, skiing, a pool, a truck by lockers, a wine glass, horseback riding, skateboarding and cycling in a store. I cannot infer general accuracy from these clips.

## What changed

I use [YOLO-World](https://huggingface.co/Instemic/yolo-world-onnx/tree/7e1d02c9467c32b141df81890737490764776785) with CLIP prompts on shortlisted previews. For a confident box (score ≥0.10) I require at least 4% matching color pixels. Otherwise I look for a small patch anywhere in the view. The latter can accept unrelated background colors. I use a short noun phrase and compare the chosen clip’s peak similarity against the collection median in both broad and fine views. A weak detector response below 0.008 and a coarse gain below 0.016 count against a match. A gain of 0.022 can rescue a small object. I chose these margins after seeing strong gains for the real hydrant and weak support for the skateboard. I keep strong location conflicts and check the setting again for carrying, riding and wearing. I only reconsider nearby rankings within 0.012 for a context or seat change. The [implementation](../src/grounding.py) documents the other branches.

I require both feet and shoulders to rise and fall in the selected clip for a human jump request. I tested a synthetic positive and real negatives. I have no verified real jump positive. Occlusion or a short jump between samples can defeat this check.

I rebuilt the 480-frame index on CPU in 223.26 s. The JPEG previews increased it from 10,272,238 to 40,923,954 bytes. I verified every saved array against the replay index. I measured 15.40 ms median and 126.68 ms p95 over three warm passes on the 20 packet queries. I checked the default CLI output against the saved answers. I ran 57 automated tests, strict mypy and Ruff.

I repeat the [README commands](../README.md) for each collection. I substitute the query files below and run search both with and without `--first-pass`. For the previous probes I use [probes](../results/stage3/probes.json) and [reserved](../results/stage3/reserved.json). For the earlier unrelated clips I use the [original instructions](transfer.md).

## My evaluation plan

I froze [my first Stage 3 version](https://github.com/Sajjad01-chaus/AI2See_project/commit/f2db4e6e7077df8a9da3325f550f598d32db3f38) and its [50 predictions](../results/stage3/transfer/before.json). I use the [12 pairs from my follow-up review](../results/stage3/transfer/development.json), then the 13 earlier [development](../results/stage2/wording/paraphrases.json) and 13 [validation](../results/stage2/wording/validation.json) descriptions in that order. I already saw the errors on these, so I treat all 50 as development. I accepted all twelve present requests but picked the gym for the pink bench. I only rejected four of twelve absent requests. I also rejected three earlier genuine descriptions.

I reserved [eight more pairs on V1–V4](../results/stage3/transfer/wording.json) and [eight pairs on four new clips](../results/stage3/transfer/unseen.json). I inspected samples to write the prompts. I will compare the two versions on these pairs after freezing the change. P means I expect the request to be present and N means absent. I will report decision counts separately from my judgments about the specific retrieved moments. I use the IDs for evaluation only.

I downloaded four full MP4s from [Intel's sample videos](https://github.com/intel-iot-devkit/sample-videos) outside my repository. I used bottle-detection as cedar, car-detection as pine, person-bicycle-car-detection as birch and store-aisle-detection as maple. I will search all four together in a separate index. I keep the previous OpenCV clips as a separate regression check.
