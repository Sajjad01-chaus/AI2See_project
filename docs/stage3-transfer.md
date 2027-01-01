# Stage 3 follow-up · Testing new descriptions and footage

## My evaluation plan

I froze [my first Stage 3 version](https://github.com/Sajjad01-chaus/AI2See_project/commit/f2db4e6e7077df8a9da3325f550f598d32db3f38) and its [50 predictions](../results/stage3/transfer/before.json). I use the [12 pairs from my follow-up review](../results/stage3/transfer/development.json), then the 13 earlier [development](../results/stage2/wording/paraphrases.json) and 13 [validation](../results/stage2/wording/validation.json) descriptions in that order. I already saw the errors on these, so I treat all 50 as development. I accepted all twelve present requests but picked the gym for the pink bench. I only rejected four of twelve absent requests. I also rejected three earlier genuine descriptions.

I reserved [eight more pairs on V1–V4](../results/stage3/transfer/wording.json) and [eight pairs on four new clips](../results/stage3/transfer/unseen.json). I inspected samples to write the prompts. I will compare the two versions on these pairs after freezing the change. P means I expect the request to be present and N means absent. I will report decision counts separately from my judgments about the specific retrieved moments. I use the IDs for evaluation only.

I downloaded four full MP4s from [Intel's sample videos](https://github.com/intel-iot-devkit/sample-videos) outside my repository. I used bottle-detection as cedar, car-detection as pine, person-bicycle-car-detection as birch and store-aisle-detection as maple. I will search all four together in a separate index. I keep the previous OpenCV clips as a separate regression check.
