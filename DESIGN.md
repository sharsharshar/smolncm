# smolncm design

ncm writes text coarse to fine: a tokenizer turns text into a stack of codes (gist first, exact words last), and a generator predicts one level at a time with every position in a level done in parallel, so an answer takes a handful of passes instead of one per token.

## what we're changing

the paper fixes the output length and pads. that's fine for fixed-size tasks, but a qa model has answers anywhere from one sentence to several paragraphs, so a fixed canvas wastes most of its compute on short answers. we want the length to adapt to the question.

## how variable length works

length gets decided coarse to fine, the same way ncm decides content. the tokenizer's part is fixed regions: every level-1 code covers 32 tokens no matter how long the answer is, so answers just get rounded up to whole regions (max 16, so 512 tokens) and the codes still mean the same thing. level 0 is a new first step in the generator that reads the question and guesses how many regions the answer needs. we lean that guess long instead of taking the average, because too long only costs some padding while too short cuts the answer off. level 1 can fire BLANK on trailing regions, and they get dropped before the fine levels run. the last level-1 position can fire MORE when the canvas is too small, which grows it and redoes level 1, and that's cheap because level 1 is the cheapest level. with MORE as a safety net the guess doesn't have to lean as long, so we'll sweep where to take it. the fine levels place the exact end inside the last region with pad tokens. at inference you can also override level 0 by hand, and setting it to 16 regions gives the paper's fixed-length model for comparison.

all of this gets learned in sft, since that's the only data with real question/answer pairs. level 0 trains on (question, true length) pairs, so stuff like "briefly" or "at least 3 sentences" (about 10% of smol-smoltalk questions) just becomes part of the pattern. level 1 sees canvases of random size (exact, too big, too small), and its targets (normal codes, BLANK, MORE) fall straight out of the true length. on MORE examples only levels 0 and 1 get graded, because at inference the fine levels never run on a canvas that's too small, so the fine levels only ever train on canvases that fit. pretraining has no level 0, since a chunk's length there is just wherever we cut it. a later stage could train level 1 on level 0's real guesses instead of random ones (on-policy), but that's an experiment, not the default.

## the tokenizer

regions have to be independent, so trimming a region can't break the ones before it. that's why shrink is a plain average and expand is a plain copy. the paper's interpolation and smoothing blend neighbors together, so dropping a region would change the region before it.

update after the first runs: average and copy only allows 1, 2, 4, 8, 16 or 32 positions per region, so some level has to double or quadruple the resolution, and that's exactly where the generator lost the text (the positions under one parent all picked the same word). so shrink is now an area average and expand is linear interpolation, both still inside each region so regions stay independent (at a region's edge it repeats the edge position instead of blending into the neighbor). that lets the schedule climb in small steps: 1-2-3-4-6-8-12-16-24-32, then five more passes at 32, 15 levels. one full-resolution level only rebuilt about 77% of tokens, the extra passes take it to 99.8%. the 9-level copy version (1-2-8-32 and five more at 32) stays as the comparison.

the rest is mostly the paper (the first design was 4 levels with 1, 2, 8, 32 positions per region): 4096 codes per level learned k-means style, nested dropout so early levels carry the big decisions, and a small decoder.

codebooks don't start random. before training, each level runs k-means on real data (the first batch's residuals at that level, one level at a time, so each level clusters what the levels before it left over). the k-means is seeded with the k-means++ rule: new centers get picked with probability proportional to how far each point is from its nearest existing center, so badly covered areas get most of the picks without every pick chasing one outlier. it adds centers in 8 rounds instead of one at a time, since one at a time would mean 4096 passes over the data.

during training, an entry counts as dead when its running usage drops below 1% of an even share, checked every 100 steps. dead entries get restarted with the same weighted rule: replacements come from the current batch, picked in proportion to how badly each vector is described, so they land where the codebook is doing its worst job instead of on a random vector.

## the generator

one 30-layer, 576-wide transformer, the same shape as smollm2-135m, so any quality gap lands on the generation method and not on a shape mismatch. its input is one sequence: the question as raw tokens (through its own 49k x 576 embedding, like a gpt), one level-0 position, then a block per level. each level's block is the canvas so far, shrunk to that level's number of positions and projected from 384 to 576. every position also gets a learned sticker saying which level it belongs to (or "question"), because the transformer only sees vectors, and an 8-position block could be level 2 of a 4-region answer or level 1 of an 8-region one. rope positions: the question sits at 0..p-1, and each canvas position sits at the middle of the answer tokens it covers. every question starts with a start token (id 0, smollm2's own start token). the memorization test caught why: with an empty prompt, level 1's positions all start from the same empty canvas, and rope only changes how much each position looks at the others, not what gets passed along, so every region came out with the same gist. one token at a fixed spot gives each position a different distance to measure from.

attention: the question sees only itself. level 0 and every level see the question plus their own block (bidirectionally inside the block) and never each other, since the canvas already holds the earlier levels. the paper found this block-diagonal pattern better than letting levels see earlier blocks (perplexity 15.41 vs 19.63) and faster. the question never changes, so its keys and values get computed once and reused at every level.

outputs: one head per level (576 to 4096 scores, level 1 gets 4098 with BLANK and MORE), because entry 17 means something different in each codebook. level 0 has its own position that reads the question, like bert's cls token, and a 576 to 16 head giving a distribution over 1-16 regions. MORE is only ever labeled at the last position and gets masked everywhere else at inference.

training: all levels in one pass, each level's canvas built from the true codes before it (teacher forcing), cross-entropy per level with every level weighted equally. code corruption swaps about 65% / 50% / 35% of levels 1-3's codes for random entries on the input canvas while the targets stay true, so the model learns to steer back from its own mistakes. pretraining cuts each document at a sentence or paragraph break into a prompt (length sampled like sft questions, median ~60 tokens, cap 1024, about 10% empty) and a canvas of 1-16 regions. sft adds level 0 and the random canvas mix (60 / 25 / 15).

inference: level 0 picks the region count, level 1 sketches the gist while BLANK trims and MORE grows, levels 2-4 refine, and between levels the tokenizer's codebooks turn the picked ids into canvas vectors. at the end the tokenizer's decoder writes the words, and the first pad ends the answer. that's 5 generator passes plus 1 decoder pass, against one pass per token for ar. temperature drops from 1.0 at level 1 to about 0 at level 4.

## how we'll know it works

tests before any gpu time: the mask matches the grid, changing level 3's input leaves level 2's outputs untouched, changing the question changes everything, positions land where they should, a tiny generator memorizes a few examples, and a scripted run trims on BLANK and grows on MORE.

evaluations: per-level code accuracy on true and on corrupted canvases. the blank-the-prompt test (answer loss with and without the question, compared against the same test on ar; catboy's only rose 3%). level 0 within one region of the true length (70%+), BLANK and MORE right on canvases of known wrong size (90%+), first pad at the true end (95%+), and length instructions actually followed. full generations that end properly: no cut-offs, no filler.

against ar, three models: ar, ncm with level 0 forced to 16 regions (the paper's fixed-length setup, free from the override), and full adaptive ncm. quality: llm-judge head-to-head win rate, rouge, and a small factual qa set (multiple-choice benchmarks like hellaswag score word-by-word probabilities, which ncm doesn't produce). speed: time per finished answer at batch 1 and at a big batch, broken down by answer length, plus tokens/s. compute: flops per answer, gpu-seconds per answer, sequential passes, wasted positions (pad and trimmed), and training gpu-hours per model.

what we expect: ncm does about the same arithmetic as ar per answer (maybe 10-30% more), just in ~5 parallel passes instead of hundreds. so it should win big on latency and gpu-seconds at batch 1, where ar mostly waits on memory, and by less at big batches. the clear compute saving is adaptive vs fixed-length ncm, which should cut more than half the work on a typical 234-token answer.

## data

both models get trained from scratch on the same 10b-token slice of hugging face's smollm-corpus (fineweb-edu-dedup plus cosmopedia-v2, skipping the python part). that corpus was published with the first smollm. smollm2-135m itself saw about 2t tokens from a bigger mix of the same kind of sources, so we see about 0.5% of that. 10b is roughly gpt-2-small level, about where a model this size starts being semi-useful, and should take an estimated 7-12 h100 hours per model. for scale, the paper's biggest language model (openwebtext, ~95m) saw about 65b positions, but it couldn't take a prompt.

sft is smol-smoltalk, the 460k-conversation set smollm2-135m-instruct was fine-tuned on, using the first question and answer of each conversation. it adds no knowledge, it teaches the answer format and, for ncm, the length machinery. text gets tokenized with smollm2's cosmo2 tokenizer (49,152 tokens), and its end-of-text token (id 0) doubles as our pad. the ar baseline is the smollm2-135m architecture trained from scratch on the same 10b tokens and the same sft. the real smollm2-135m-instruct is only a ceiling reference, not a fair opponent.

the ar baseline trains the normal ar way, but on exactly the same documents: each ncm data-prep worker records which documents it used, and the ar prep reads those same documents back and packs them into 2048-token windows with end-of-text between documents, like smollm2's own pretraining. both predict each document token about once (ar gets ~3% more: the sentence tails ncm skips between canvases), both use the same optimizer, schedule, batch size and sft, and we report compute for both. the one difference we declare instead of removing is context. ar gets long context for free, since every token is both a target and context for the next, while ncm pays for every prompt token it reads. the qa task itself has short context (median question 59 tokens), and an ablation gives ncm long prompts to see how much of any gap is context.

the tokenizer trains on a mix: 60% fineweb, 20% cosmopedia, 20% smol-smoltalk answers, so it sees chat-style answers with their pad tails and not just web text. validation is held out: the last shard of each corpus plus smol-smoltalk's test split.

## from the brainstorming

- "we need dynamic L from the start to be like an actual question/answer language model."
- "short questions only need short answers, and for longer questions a longer answer but to a certain point"
- "lets do the MORE. thats pretty novel imo." / "it fires when it realizes it doesnt have enough to generate"
- "you want a point where you're mostly filtering down rather than firing MORE every time"
- "if a MORE is triggered the finer levels should not use the previous one to learn, but rather use the one only when MORE is never triggered"
- "the 1 to 8 jump is the riskiest ... where the biggest jump is the safest at the end" (so 1-2-8-32)
- "yeah, lets average and copy."
- "same everywhere might be good" (codebook size)
- "is there a way to do it with a bit more intention instead of putting the entry onto a random vector?" (weighted restarts)
- "decode happens after trimming, so it doesn't matter too much right?" (decoder can see across regions)
- "a decoder that's able to look at neighboring positions helps you contextualize what a word should be whenever there's uncertainty"
- "if the decoder is too powerful it'll start learning the word relations more than actually picking what a word should be" (so 1 layer)
- "i think 50/50 is a good fit." (nested dropout)
- "matching the AR does make sense, since we can shift any blame to the model rather than a shape mismatch" (generator copies smollm2-135m's shape: 30 layers, width 576)
- "option b places the coarse position in the middle of its region" (rope positions: each canvas position is numbered by the middle of the answer tokens it covers, so every level shares one map of the answer)
- "the target should stay the true code ... so it knows to utilize the damaged canvas to go to the true code" (code corruption: during training, some earlier-level codes on the input canvas are swapped for random ones, targets stay true; early levels get corrupted more)
- "intuitively the hardest to learn are the initial direction codes during coarse, so the beginning levels should count a lot more" (loss weighted so every level counts equally, not every code)
- "cutting documents at natural boundaries in language also makes sense" (pretraining splits each document into a prompt part and a canvas part at a sentence or paragraph break, so the generator practices reading a prompt for all 10b tokens, not just in sft)
- "some examples should have no prompt" (about 10% of pretraining examples get an empty prompt: practice writing from nothing, and it enables classifier-free guidance later)
- "you should pick in the many positions, and then sample in the coarser levels" (temperature per level: sample the plan, pick the exact words, since many independent samples at fine levels invite clashes)
- "we need to understand questions and not just reconstruct" (the generator gets its own 49k x 576 token embedding for the prompt instead of reusing the tokenizer's)

## running params to ablate

tokenizer (each needs a retrain, run small):
- region size: 16 / **32** / 64
- schedule: **1-2-3-4-6-8-12-16-24-32 + 5 more at 32** / the same + 2 more at 32 (12 levels, tokenizer and generator retrained) / 1-2-4-6-8-10-13-16-19-23-27-32 (gentler top: the ncm repo's lm1b schedule scaled to 32-token regions, 12 levels, one level at 32, tokenizer and generator retrained) / 1-2-8-32 + 5 more at 32 / 1-2-8-32 / finer (20 levels)
- decoder depth: **1** / 4 layers
- stopping at 10 levels (the tokenizer screen, "greenlight step 1"): the schedule ends at its first 32, so 108 positions per region instead of 172. tried with the 4-layer decoder, and with a small 11th level at 32 that only has 256 codes
- what gets quantized: **the bare token embeddings** / a 2-layer encoder that only looks inside its own 32-token region runs first, so the same word can get a different code depending on its neighbors (regions still don't see each other, BLANK and MORE need that)
- codebook size per level: **4096 everywhere** / a small last level (256)
- rate penalty ("build and launch run 2"): **off** / a small prior guesses each level's codes from the text before the answer plus the levels below ("which doesn't match what the generator actually pays" otherwise), and the encoder gets penalized for codes the prior finds unlikely. soft assignment for the penalty, hard codes for rebuilding the text. weight 0.08 per text token, off until step 3,000
- how the words get written ("maybe try 1"): **all tokens at once from the finished canvas** / a small left-to-right decoder (4 layers, plus 1 that reads the whole canvas once) writes them one at a time from the canvas after level k, trained on the frozen tokenizer's canvases cut at a random level. costs speed, so k and the decoder's size are the things to sweep
- nested dropout share: **50%**
- dead-code threshold and restart rule: **weighted** / split the busiest
- shrink/expand: average + copy / **area average + linear interpolation, kept within regions**

generator:
- levels run at inference: all 15 / **the first 12** ("let's stop at 12 levels for now")
- level-0 percentile: 50 / 60 / 70 / 80 (inference only)
- how much to grow on MORE (inference only)
- temperature per level: **1.0 / 0.8 / 0.5 / ~0** for levels 1-4 (inference only)
- classifier-free guidance strength, mbr candidates (inference only)
- training canvas mix (exact / too big / too small): **60 / 25 / 15** / others. too big beats too small because level 0 leans long, so that's what level 1 mostly sees ("more will just be used as a crutch rather than a neat mechanism" if too-small is too common) / 40 / 45 / 15 reaching 8 too big / level 0's measured size errors on held-out answers, blended half and half with 60 / 25 / 15 ("i don't want to overfit")
- on-policy length stage: off / on
- spare regions on a too-big canvas: **BLANK trims them at level 1** / every level pads them and nothing gets trimmed (with a 40 / 45 / 15 mix reaching 8 regions too big)
- end detector: **off** / a small head reads the finished canvas and picks the region the answer ends in, later regions get cut (trained on the model's own answers, generator frozen, only cuts)
- second trim ("add a second trim decision at a later level"): **off** / level 4 gets its own BLANK at each region's first position, cutting that region and everything after. in sft the spare regions of a too-big canvas reach level 4 holding either another answer's regions or the model's own sketch of levels 1-3, half and half ("mix 1 and 2"), and only level 4 grades them
- rollout training ("let's try these", "both, compare"): **off** / levels 5 on are fed the model's own greedy picks instead of random wrong codes, levels 1-4 keep the true plan. the picks come from one extra pass on the true canvas, or from generating level by level as at inference; each level is graded on the true code, or on the code that repairs the canvas it was given. all four combinations run
- region-autoregressive ncm as a baseline: one region at a time, the text so far in the prompt, no level 0 / BLANK / MORE
- sft batch: 2,048 tokens per step / **131,072 by gradient accumulation** (the 10b ar's sft recipe; "make 131k token batches the standard")
- sft seed (600m ar): **0** / 1, to see whether its lead on short answers is luck
- generator shape: **matched to ar (30 x 576)** / paper-like (~12 x 768, same params)
- code corruption: mean rate **0.5** (paper's pick), **decreasing across levels** / flat / off / sliding from 0.65 down to 0.10 (lighter at the fine levels) / one random rate per example from 0 to 1 with level 1 left alone (what the ncm repo's configs record). the last two tried in sft only ("these might be good to queue")
- generator weight averaging: **off** / a running average of the weights kept during sft, decay 0.99 or 0.995, benchmarked beside the last weights
- loss weighting: every code equal / **every level equal** / coarse levels even more
- hidden questions in sft ("sft with about 10% empty prompts", from the teacher-free list): **none** / the question is hidden on 10% of sft examples so guidance has a trained no-question pass. length is not graded on those
- word loss on the slot-fixing levels ("go w your recommendation"): **off** / levels 5-8 are also graded on the words they decode to, and a word may sit up to 2 slots from where the answer has it. the code loss at those levels stays, or counts a quarter. the word loss counts as one level, or as ten
- sft answers: **the dataset's own** / written by an ar teacher for the same questions (distillation; "well if training based on an AR is the only way out might as well try it?"). which ar, and what to do where it loops, still to be picked
- prompt-style pretraining: **on** / off (measure how much answers depend on the prompt by blanking it)
- pretraining prompt length: **sampled like sft questions (cap 1024)** / fixed 32 / random up to 512 / the whole preceding document up to 1024 (closest to ar's context)
- pretraining canvas length: **random 1-16 regions** / matched to sft answer lengths
- telling level-1 positions apart: **start token** / start token plus a learned "which region" sticker

defaults in bold.
