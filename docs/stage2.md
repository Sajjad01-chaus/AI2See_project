# Stage 2 · Search for details

## What I observed before changing the code

I ran the frozen [Stage 1 commit](https://github.com/Sajjad01-chaus/AI2See_project/commit/e9439781b2102098f28a5b71bf6e0eafa37814e7) on all four MP4s together. I concatenated the two query arrays in packet order. My [baseline answers](../results/stage2/baseline.json) cover all 13 questions. At 2 FPS I embedded 480 frames in 37.056 s. My index occupied 1,082,408 bytes. After warm-up I measured 7.168 ms median and 17.089 ms p95 over 130 requests on the Stage 1 CPU.

For Q06 I got V3 at 54.5 s. I inspected that gym frame and found chairs, bleachers and a drinks table. In V1 at 5 s I could see the patterned backpack on the black bench to the right of the pink seat. The bag is only about 3–4% of the image width, roughly eight pixels when I squeeze the entire view to 224 pixels. I suspect the embedding responds more to the general seating area than to the bag.

**My prediction.** Keeping the frame grid and CLIP weights fixed, I expect the best matching overlapping square crop to give the bag more visual detail and raise V1 above V3 for Q06. I will compare the full frame, local crops and a combination on the same collection. I expect a cost in indexing time and the risk of losing scene context. I'll check all five earlier requests, including Q01, which already switched from the waiting room to the gym when I expanded the archive.
