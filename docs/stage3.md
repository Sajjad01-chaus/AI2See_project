# Stage 3 · When I return no match

## First evaluation and correction plan

I committed [my first rule](https://github.com/Sajjad01-chaus/AI2See_project/commit/6bab1db) before running the reserved queries. I got both negatives right but lost Q17 through reranking. In [my first pass](../results/stage3/first-pass.json), V3 at 10 s shows a gym instead of the handbag in V1 at 5 s. My location parser took “a seated person wearing a light top” as context. The peak context scores rounded to 0.233 in both clips. A tiny lead allowed a much larger crop bonus to overturn the correct result.

I will cap that bonus by the actual context advantage over the original clip. Q17 is now a development case. I will keep Q18 and Q20 as the original negative checks and use [eight more prompts](../results/stage3/reserved.json) for a separate evaluation, with R1–R4 present and R5–R8 absent by my review. I will also replay the eight earlier independent positives. On [my first extra probes](../results/stage3/probe-answers.json) I kept four positives and rejected two of four negatives. I incorrectly accepted a blue coach (the white vehicle has blue stripes) and a giraffe in a corridor. I will leave those failures visible and keep the rejection thresholds fixed.

## Before changing search

I ran [my submitted Stage 2 revision](https://github.com/Sajjad01-chaus/AI2See_project/commit/29856f5995d12ba4dcfaf4efd6478bc453a63070) on the same 480 samples from V1–V4. I appended the seven new requests in packet order. My [baseline](../results/stage3/baseline.json) returned 20 matches and reproduced the first 13 records exactly.

I saw the baseline ranks and scores for all 20. I chose Q02, Q03, Q06, Q09, Q14, Q15, Q16 and Q19 for development. These include the real bus and cyclist, two small objects, two wrong combinations and two genuine requests where the top video is wrong. I reserved Q17, Q18 and Q20 for evaluation after fixing my rule. I use the other nine earlier queries to check regressions. I have seen these scenes before, so I also wrote [fresh probes](../results/stage3/probes.json) to run only after committing the rule.

I see a white coach in V2 at 15 s for Q16 (0.288507), higher than the genuine backpack for Q06 (0.244695). A single minimum score cannot keep both decisions correct. For Q14 I get a gym with no rider. I predict that checking the subject separately from the location and contrasting requested colors with alternatives will catch more errors. For Q15 I see the sign at the left of V1, while the baseline picks a corridor. For Q19 I see two people reaching across the table late in V4, while the baseline picks V1. I will check whether I can recover those positives before rejecting candidates.
