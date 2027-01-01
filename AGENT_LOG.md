# How I used Codex in Stage 1

## What I asked for

I asked Codex to build a local video retrieval baseline, compare CLIP and SigLIP 2 on CPU, and explain the trade-offs. I wanted the same commands to work on new video IDs, paths and queries.

## What I checked with Codex

I used Codex to run both encoders on the same 480 timestamps, compare whole-query and split-query scores, and inspect the selected frames and their neighbors. For the contact sheet, I had Codex compare the five frames read by seeking with the corresponding frames from sequential decoding. All five matched pixel for pixel.

I also had Codex rerun the two commands from a clean Git archive with the weights cached. All five answer records matched. The automated tests cover a separate case where the videos are unavailable at search time.

## What I decided

I kept full-frame CLIP at 2 FPS. At the same 4 FPS sampling rate, SigLIP 2 took about ten times as long to index and still retrieved a cyclist for the pedestrian query. I kept the original scoring path behind `--raw` so I can reproduce that kind of failure. I documented the [shorter bench query that still fails](docs/stage1.md) alongside the improvements.

# How I used Codex in Stage 4

I asked Codex to implement and verify the final checkpoint. Codex ran the locked revision, inspected adjacent frames, edited the ranker and measured both cache settings. I kept the inference cache after all 24 records matched and limited the spatial check after it changed the standing query. I used synthetic ordering and eviction tests alongside the [measured runs](docs/stage4.md). I have no private evaluation labels.

# How I used Codex in Stage 2

**Instruction.** I asked Codex to preserve my Stage 1 baseline, search all four videos and check whether occlusion or a mannequin-like pose could mislead the ranking.

**Check.** I had Codex compare the selected frames with the original footage, inspect the strongest tile for the backpack and rerun search with joint confidences removed. I found the bag in the final frame but outside the winning tile. With no wrist evidence, I lost the bend and the reach. An immobile synthetic figure received no motion bonus. I have no confirmed mannequin example in the footage.

**Decision.** I kept both full-frame and tile evidence. I required visible joints for the action bonus and kept the visual score available when pose evidence is missing. I documented where that fallback fails. I used Codex to rerun both evaluator commands from a clean archive and compare the answers. All 13 matched.

## Stage 2 follow-up

I asked Codex to check alternate wording and unrelated videos before I locked the snapshot. I kept a second set of prompts aside, committed the ranker and then examined the results. The reach and standing paraphrases improved, but the pink seating and snack paraphrases still missed. I left those queries in the [transfer report](docs/transfer.md) and kept the scoring rules fixed during evaluation. I checked the fine crops and used the actual model-selected views for three of the four small-object examples.

# How I used Codex in Stage 3

**Follow-up.** I asked Codex to challenge the rejection rule on new wording and footage and commit the changes separately. I used paired requests to check false matches and reviewed the red-car failure through the detector boxes. I kept the first reserved results in Git and reported the later color correction separately in [my transfer report](docs/stage3-transfer.md).

**Instruction.** I asked Codex to complete Stage 3 from the unlocked packet after I submitted Stage 2. Codex saved the earlier predictions, proposed and implemented the checks, inspected the frames and ran the comparisons.

**Check.** I used the saved first pass to investigate Q17. A crop from the gym won even though the context scores were nearly tied. I had Codex test the correction on synthetic examples, compare the selected frames with sequential decoding and replay the results from clean source archives.

**Decision.** I kept the cap on the crop bonus and recorded Q17 as development after the correction. I kept the rejection thresholds fixed for the last eight prompts and documented the missed purse and two earlier false matches in [my report](docs/stage3.md).
