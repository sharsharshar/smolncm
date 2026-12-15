# Status (updated 2026-12-14)

## Standing rules from the owner (2026-12-08): read these every session

There are two rules; the owner confirmed on 2026-12-09 that "three" was a typo.

1. Mandatory 10-example eye test. No new training run may be proposed until 10 random validation
   outputs (5 short, 5 long) from the current best model are printed beside the AR's answer and
   the reference, with a 3-bullet qualitative diagnosis of how the text is failing.
2. Mechanism hypothesis and budget box (no silent loops). Before launching a new direction, write
   one sentence: "This targets [specific failure mode]; we will know it has a pulse if
   [low-variance mechanism metric] moves." Cap each new direction at 2 runs (or $30). If it does
   not show a pulse within the box, pause and escalate with a diagnosis (bug, variance or dead
   end) before spending another dollar on variants.

## Where things stand (2026-12-14): experiments are closed; the paper write-up is next

- Closed out by the owner, 2026-12-14 about 18:05 Central. Before the Run 2 result: "so if this
  doesn't work we're closing out everything and writing the paper, correct?" After it, on my
  recommendation to close the tokenizer direction: "yeah, just close everything out". Nothing is
  running, nothing is queued, and no new training run is to be proposed. What is closed without
  having been run, to be disclosed in the paper as not tried: teacher variants (the 10B AR as
  teacher, a sampled teacher), rollout plus distillation, 10B pretraining for the NCM,
  teacher-free option 3, and for the tokenizer a higher penalty weight, a penalty without the
  encoder, a probe on `gen-12lv`'s tokenizer and any full-length encoder tokenizer or generator.
- For the paper: the main table is "Phase 4 result" below; the ablations are listed in
  `DESIGN.md` with their records in this file; the framing choices still open are under
  "Decisions waiting on the owner" near the end.

- The 2026-12-08 directive is finished: gates 1 and 3 signed off, gate 2 closed by the owner as
  a negative ablation, phase 4 done (the distilled model holds on a second seed).
- The teacher-free list is closed. Owner, 2026-12-13 about 13:45 Central, on my recommendation
  to skip option 3: "let's close out teacher free". Option 1 (word loss) and option 2 (hidden
  questions) are negative ablations with all six metrics; option 3 (training on the NCM's own
  best-of-32 answers, about $130 to $145) was not run. No teacher-free change moved the judge
  against the AR by more than 0.02.
- Best NCM for the paper: distilled from the 1B AR, mean of two seeds: ROUGE-L 0.257,
  perplexity 25.7, doubled words 4.8%, judge against the AR 0.23 (plain 0.242, 46.5, 5.9%,
  0.19; AR 0.298). Main table with parameters and FLOPs: "Phase 4 result" below.
- Teacher variants, rollout plus distillation and 10B pretraining were paused by the directive,
  never asked for again, and are closed with the rest (first bullet).
- Correction (2026-12-14): the AR's perplexity was listed here as owed. It is not: the corrected
  1B AR answers were scored on 2026-12-02 (7.1 seed 0, 7.2 seed 1; "Read this first" section).
  The phase 4 table's "not rescored here" cell is 7.1.
- 2026-12-14: the owner asked for a check of the tokenizer side ("lets check this out"). Done on
  CPU, $0, no training; result in the next section. It supports "the codes are much harder to
  predict than the text" and does not show that a different tokenizer would close the gap.
- 2026-12-14, later: the owner greenlit a tokenizer direction in two steps (next section). Step 1,
  a reconstruction screen, ran (`tok-screen`, about $5.50) and missed its bar: no 10-level
  variant rebuilds the text; an 11-level one with an encoder and a 256-code last level comes
  nearest (99.07% of benchmark tokens after 6,000 steps). The owner then set Run 2: a penalty
  against no-penalty pulse test at screen length on a 12-level tokenizer with the encoder. Its
  plan was quoted, the owner said "Build and launch Run 2", and it ran (`rate-pulse-0`,
  `rate-pulse-p`, about $9.30).
- Run 2 result: inconclusive by its bar. The penalty made the codes 6.2% cheaper for a probe
  generator at no reconstruction cost, but only 2.9% cheaper on levels 1 to 7 (the bar asked 5%
  on both), and both arms rebuild 99.17% of benchmark tokens at this length, under the 99.3%
  line. The larger finding: the encoder tokenizer's codes cost the probe 38% more than the
  current tokenizer's, so even with the penalty they are 30% dearer. The direction's two runs
  are used ($14.80 of the $30 box). Diagnosis under rule 2 in "Run 2 result" below. The owner
  closed the direction; the screen and this test go in the paper as ablations.

## Tokenizer direction (owner, 2026-12-14): both runs used, closed by the owner

Where it came from. The owner pasted an outside plan with two bets: a structural cleanup (a
2-layer encoder inside each region, a 4-layer decoder, no levels 11 to 15 or a tiny refinement
level) and a rate-distortion tokenizer (a prior scores the codes during tokenizer training and
the tokenizer is penalized for codes the prior finds hard). My assessment, which the owner
accepted: the plan's arithmetic is right; `causal-dec` is evidence against "a deeper decoder
recovers 10 levels" (it rebuilt 90.3% of words from true 10-level canvases); a prior that sees
only level 1 would reward frequent codes rather than predictable ones; the penalty can only
change the codes if something trainable sits between the words and the quantizer, so the encoder
has to come first; and any gain has to be judged like for like, on nats per answer token over
levels 1 to 10 at 99.5% or better reconstruction. So the order is a cheap reconstruction screen
first, the rate penalty second.

Rule 1: the 2026-12-08 eye test stands (the best model is unchanged). Rule 2 sentence for the
whole direction: "This targets code stacks that are hard to predict for reasons unrelated to
the answer; we will know it has a pulse if nats per answer token on levels 1 to 10 fall while
at least 99.5% of tokens are still rebuilt." Rule 2's cap is 2 runs or $30 for the direction:
the screen is run 1 (about $7), so step 2 gets a cost quote before it launches and the owner's
word if the two together would pass $30.

Owner, 2026-12-14: "Greenlight Step 1 (the ~$3-$5 tokenizer-only reconstruction screen). Keep
the 2026-12-08 eye test and your Rule-2 sentence on record. One note on the handoff: pass the
best encoder-equipped survivor into Step 2 even if a no-encoder variant edges it out slightly on
raw reconstruction, since Step 2 needs the encoder's degrees of freedom."

### Step 1: reconstruction screen (`tok-screen`)

Question: can a tokenizer that stops at 10 levels (schedule 1-2-3-4-6-8-12-16-24-32, 108
positions per region instead of 172, about 2.8x the AR's FLOPs per answer token instead of 4.4x)
rebuild text as well as the 12-level recipe? Four variants, each 6,000 steps of 32,768 tokens
with `gen-12lv`'s recipe, one after another on one on-demand g6e.xlarge:

| Variant | Levels | Decoder layers | Region encoder | Last level |
|---|---|---|---|---|
| `enc` (the one step 2 needs) | 10 | 4 | 2 layers | 4,096 codes |
| `dec4` | 10 | 4 | none | 4,096 codes |
| `enc-fine256` | 11 | 4 | 2 layers | 256 codes at 32 positions |
| `base` (control, runs last) | 10 | 1 | none | 4,096 codes |

The check: each variant's held-out token accuracy at steps 3,000 and 6,000 beside the two
tokenizers already trained with this recipe (`gen-12lv`, three levels at 32: 97.30% and 98.92%,
ending at 99.51% held out and 99.80% of benchmark tokens; `gen-gtop`, one level at 32 and a
1-layer decoder: 90.93% and 94.08%, ending at 96.20% and 98.42%), plus each variant's ceiling on
the 1,500 benchmark answers. Even the good tokenizer is under 99.5% this early, so the screen
reads "at or above `gen-12lv`'s curve at equal steps", and the 99.5% gate applies to the fully
trained survivor.

My choices, flagged: the encoder is 2 pre-norm transformer layers, 384 wide, 6 heads, with a
position embedding per slot of the 32-token region, no dropout (the codes are targets and
should be the same function of the text in training and evaluation), and attention that never
leaves a region (`smolncm/tokenizer/encoder.py`). The `base` control is my addition (about $1):
without it the 4-layer decoder's effect is confounded with the schedule. The owner's own earlier
reason for one decoder layer is in DESIGN.md ("if the decoder is too powerful it'll start
learning the word relations more than actually picking what a word should be"); if a 4-layer
variant wins, the next question is whether its mistakes turn into fluent wrong words.

Cost: my quote to the owner ("about $3 to $5") was low. Four variants are about 3.5 to 4 L40S
hours, about $7 on demand ($1.86 an hour); the hour cap is 6 ($11.20 at most).

Result (`tok-screen`, on-demand g6e.xlarge, 05:11 to 08:10 Central 2026-12-14, 2.97 hours,
about $5.50; the instance ended itself; no fallback to smaller batches, peak memory 30.9 of 46
GB; tokenizers saved under `runs/tok-screen/<variant>/tokenizer.pt`). Every variant finished its
6,000 steps. Held out = token accuracy on the tokenizer's validation text from all levels;
benchmark = the 1,500 benchmark answers.

| Variant | Held out, step 3,000 | Held out, step 6,000 | Benchmark tokens | Capitalized words | Answers word for word | Level 1 to 4 codes in use |
|---|---|---|---|---|---|---|
| `gen-12lv` (12 levels, the bar) | 97.30% | 98.92% | 99.80% at step 30,000 | | 77% at step 30,000 | |
| `enc-fine256` | 96.19% | 97.60% | 99.07% | 97.9% | 35% | 71%, 93%, 98%, 99% |
| `enc-fine256` cut at 10 levels | | | 97.65% | 95.8% | 13% | |
| `enc` | 93.28% | 94.99% | 97.91% | 96.0% | 16% | 66%, 88%, 97%, 99% |
| `gen-gtop` (12 levels, one at 32) | 90.93% | 94.08% | 98.42% at step 30,000 | 97.0% | 20% at step 30,000 | 40%, 64%, 88%, 94% |
| `dec4` | 88.01% | 89.94% | 94.95% | 90.9% | 6% | 24%, 37%, 53%, 68% |
| `base` | 85.79% | 87.56% | 93.23% | 88.7% | 4% | 22%, 35%, 50%, 66% |

Speed was 74,000 to 84,000 tokens a second for all four, so the encoder and the deeper decoder
cost almost nothing in tokenizer training.

In words:

- The bar ("at or above `gen-12lv`'s curve at equal steps") is missed by all four. The nearest,
  `enc-fine256`, is 1.3 points under it at step 6,000 and gets about one benchmark token in 108
  wrong where the fully trained 12-level tokenizer gets one in 500.
- Ten levels alone do not rebuild the text, whatever is added: the best 10-level variant gets
  one benchmark token in 48 wrong.
- The encoder is the largest single help: +5.1 points held out at step 6,000 over the same
  tokenizer without it (94.99% against 89.94%). It also changes how the coarse codebooks are
  used: 66% to 99% of the level 1 to 4 entries are in use, against 24% to 68% without it. That
  cuts both ways for step 2: more of each codebook in use means the coarse codes can carry more
  information, and it can also mean more bits for the generator to predict. Predictability was
  not measured here.
- The 4-layer decoder alone is worth +2.4 points over one layer (89.94% against 87.56%).
- The 256-code 11th level is worth +2.6 points on top of the encoder (97.60% against 94.99%)
  and takes exact answers from 16% to 35%. It adds 32 positions per region (140 in all, against
  108 and the current 172), so FLOPs per answer token would be about 3.6x the AR's rather than
  2.8x or 4.4x.
- Numbers are rebuilt almost perfectly everywhere (99.9%); capitalized words are the weak spot
  in every variant.

Projection, not a result: `gen-12lv`'s held-out error fell from 1.08% to 0.49% between steps
6,000 and 30,000, and benchmark error has run at about 0.4 of held-out error for every
tokenizer here. If `enc-fine256` follows the same path it ends near 98.9% held out and 99.5% to
99.6% of benchmark tokens: right at the gate, not clearly over it.

Where that leaves the direction. Rule 2's pulse metric (nats per answer token on the levels a
tokenizer needs, at 99.5% or better reconstruction) has not been measured for any new
tokenizer; the screen was reconstruction only. One of the direction's two runs is used ($5.50).
The best encoder-equipped variant is `enc-fine256`, so by the owner's handoff note it is the
one step 2 would start from, but it has not shown 99.5% and step 2's own kill line is 99.3%.
Note for the like-for-like comparison: it needs 11 levels, so its number to beat is not 5.82
(levels 1 to 10 of `fine-15lv`, which rebuild only 92.7%) but something between that and 8.18
(all 12 levels of `fine-15lv`). Asked 08:15 Central 2026-12-14; the owner's answer is the next
section: do not train `enc-fine256` further.

### Run 2: the step 2 pulse test (owner, 2026-12-14, after the screen; run, result below)

Owner: "Don't train `enc-fine256` to 30,000 steps. Spending Run 2 on an unpenalized full-length
run burns our 2-run cap without ever measuring the Rule 2 pulse metric (nats/token), and
`enc-fine256` has almost no rate-distortion headroom [...] Let's make Run 2 a single, clean Step
2 pulse test inside the remaining ~$24.50 of the $30 box". The owner's four points:

1. Prior: "condition the prior on preceding text plus the coarser levels of the same answer."
2. Headroom: use a schedule with room at lambda = 0, "either the 12-level schedule (with the
   2-layer region encoder + 4-layer decoder, or plain 12-level if cleaner) or `enc` with a full
   4,096-code 11th level. Pick whichever gives the cleanest like-for-like comparison against the
   12-level baseline".
3. "Run `no-penalty` (lambda = 0) vs `with-penalty` (lambda > 0) side-by-side at screen length
   (e.g., 6k-10k steps) and score both with the 8-layer probe generators on nats per answer
   token (broken down by level group: 1-4, 5-7, 8+) plus benchmark token reconstruction. Don't
   pay for a 30k run until the penalty proves it actually drops nats/token without collapsing
   reconstruction."
4. "log the hard-code conditional cross-entropy on held-out text alongside the relaxed rate
   loss so we verify the discrete codes are actually getting more predictable and the encoder
   isn't just gaming the soft temperature/distances."
5. "Quote the exact Run 2 plan (architecture choice, step count, lambda, pulse bar, and cost
   within the remaining ~$24.50) before launching."

The plan as quoted to the owner (09:10 Central):

- Tokenizer, both arms: the 12-level schedule 1-2-3-4-6-8-12-16-24-32-32-32, 4,096 codes per
  level, the 2-layer region encoder, the 1-layer decoder. One change from the 12-level baseline
  (the encoder, which the penalty needs), same 172 positions per region, so level groups line
  up one to one and a change in nats is predictability, not fewer positions.
- Data: the generator's pretraining pairs (`data/generator/pretrain-1b`), because the prior
  needs the preceding text; the continuation is the text the tokenizer rebuilds. 9,000 steps of
  32,768 tokens, standard recipe.
- Prior (trained in both arms, on the hard codes only): frozen SmolLM2-135M token embeddings,
  a linear map to 384, 2 causal layers over the last 256 prompt tokens; then for level k a
  shared 2-layer bidirectional trunk reads the prompt states and the canvas of hard codes from
  levels below k, and a head per level scores that level's 4,096 codes.
- Penalty arm: lambda = 0.08 per text token, 0 until step 3,000, linear to full at step 5,000,
  held to 9,000. The encoder's rate term is the cross-entropy between a soft assignment (softmax
  of negative squared distance to each code over a per-level temperature) and the prior's
  distribution, with the prior held fixed for that term; reconstruction keeps hard codes. Nested
  dropout stays at 50%. The term is computed on a quarter of each batch to keep the step cheap.
- Logged on held-out text at every evaluation, both arms: the prior's cross-entropy on the hard
  codes by level group, the soft rate, and the soft assignment's mass on the hard code.
- Probes: 8 layers by 576, 50M tokens of standard pretraining, on the lambda = 0 tokenizer, the
  lambda = 0.08 tokenizer and `fine-15lv` (the baseline, which also answers whether the encoder
  alone packs more into levels 1 to 4). Scored with true codes fed in on held-out pretraining
  pairs: nats per text token for levels 1 to 4, 5 to 7 and 8 to 12, with intervals.
- Pulse bar: the penalty arm's probe pays at least 5% fewer nats per token than the lambda = 0
  arm's, in total and on levels 1 to 7, with benchmark tokens rebuilt at 99.3% or better and
  within 0.3 points of the lambda = 0 arm, level 1 to 4 codes in use at 25% or more, and the
  prior's hard-code cross-entropy falling with the soft rate. Under 2% is no pulse; between is
  inconclusive and goes back to the owner.
- Cost: two on-demand g6e.xlarge jobs side by side, about 6 to 6.5 GPU hours, about $11 to $12;
  hour caps 5 and 4, so $16.75 at most. With the screen that is $17 expected and $22.25 at most
  for the direction, inside the $30 box.

Owner, 2026-12-14: "Build and launch Run 2". Built as quoted, with these details settled while
building (each is my choice; both arms share all of them):

- The prior's trunk runs once per level, so it reads the causal encoder's last 32 states, not
  all 256 prompt tokens (the encoder still reads 256). With one-region answers a batch holds
  1,024 rows, and 256 prompt states per row per level would have cost several times the
  tokenizer itself.
- The soft assignment's temperature is steered per level so that half its mass sits on the hard
  code (2% a step). A temperature tied to the nearest-code distance, as I first described it,
  would have left the mass spread over thousands of codes in 384 dimensions, which is the
  gaming the owner warned about.
- In-run stop for the penalty arm only: held-out accuracy more than 1 point under its own value
  at step 3,000, or under 25% of level 1 to 4 codes in use on held-out text. The 99.3% benchmark
  line is judged at the end. A stopped arm gets no probe.
- The prior and the tokenizer have separate optimizers and gradient clips, so with weight 0 the
  tokenizer's updates are what they would be without a prior.
- Held-out pretraining pairs: median prompt 37 tokens, 33% empty (not the 10% in the owner's
  note), 1.5% padding in the answers.
- Code: `smolncm/tokenizer/prior.py`, `smolncm/tokenizer/train_rate.py`, `scripts/probe_nats.py`,
  flags `--prefix-embeddings --rate-weight --rate-start --rate-full` on
  `scripts/train_tokenizer.py`. Jobs `rate-pulse-0` (lambda 0, plus the baseline probe) and
  `rate-pulse-p` (lambda 0.08).

### Run 2 result (2026-12-14): inconclusive by the bar; the encoder itself made the codes dearer

Jobs, both on-demand g6e.xlarge in us-east-1c, both exit 0 and self-terminated: `rate-pulse-0`
(i-0e5a7dbfc01103de6) 14:13 to 17:01 Central, 2.80 h, about $5.20; `rate-pulse-p`
(i-07218c9a670a0d429) 14:15 to 16:24 Central, 2.15 h, about $4.00. Run 2 about $9.30 with
shutdown minutes; the direction $14.80 of its $30 box. The penalty arm's 40-step preflight
passed; neither arm hit a deadline or the in-run stop; all three probes finished 12,207 steps.
Speed 55k to 61k tokens a second for the tokenizers, peak 27.3 of 46 GB. Results:
`runs/rate-pulse-0/{tok,ceiling,probe-arm,probe-base}`, `runs/rate-pulse-p/{tok,ceiling,probe-arm}`.

Tokenizer stage (step 9,000; held-out pretraining pairs; benchmark = the 1,500 answers):

| | lambda 0 | lambda 0.08 |
|---|---|---|
| held-out tokens rebuilt | 99.69% | 99.71% |
| benchmark tokens rebuilt / capitalized / numbers | 99.17% / 98.8% / 100% | 99.17% / 98.8% / 100% |
| benchmark answers word for word | 62.1% | 61.7% |
| level 1 to 4 codes in use (held out) | 53% | 51% |
| prior's cost on the hard codes, nats per token | 25.67 | 23.44 (-8.7%) |
| of which levels 1 to 4 / 5 to 7 / 8 to 12 | 2.11 / 4.91 / 18.65 | 2.09 / 4.75 / 16.60 |
| soft rate | 32.18 | 31.15 (-3.2%) |
| soft assignment's mass on the hard code | 0.48 | 0.49 |

The two arms matched until the penalty started (step 3,000: accuracy 98.84% both, prior 28.62
against 28.75, so run-to-run noise is about half a percent). The current tokenizer decoded from
its first 12 levels rebuilds 99.45% of benchmark tokens and 52% of answers (`ceil12`).

Probes (8 layers by 576, 50M tokens each, true codes fed in, 1,000 held-out pretraining pairs,
236,933 tokens; nats per text token; intervals are paired bootstraps over the same examples):

| levels | `fine-15lv` | lambda 0 | lambda 0.08 | penalty against lambda 0 | lambda 0 against `fine-15lv` |
|---|---|---|---|---|---|
| all 12 | 16.10 | 22.26 | 20.87 | -6.2% [-6.4, -6.1] | +38.2% [+37.9, +38.5] |
| 1 to 4 | 1.99 | 2.14 | 2.10 | -2.2% [-2.3, -2.0] | +7.7% [+7.3, +8.1] |
| 5 to 7 | 4.01 | 4.77 | 4.62 | -3.2% [-3.4, -3.1] | +19.2% [+18.8, +19.6] |
| 1 to 7 | 6.00 | 6.92 | 6.72 | -2.9% [-3.0, -2.8] | +15.4% [+15.0, +15.7] |
| 8 to 12 | 10.11 | 15.34 | 14.15 | -7.8% [-7.9, -7.6] | +51.8% [+51.4, +52.1] |
| 1 to 10 (rule 2's sentence) | 11.11 | 14.12 | 13.52 | -4.2% [-4.3, -4.1] | +27.1% [+26.7, +27.5] |

By level the penalty saves 0.3% on level 1, 2% to 4% on levels 2 to 9 and 9% to 11% on levels
10 to 12. These numbers are not comparable to 8.18 or 5.82 (the 30-layer 1B model on benchmark
answers); the `fine-15lv` column is the like-for-like baseline.

Against the bar as quoted:

- 5% fewer nats in total: met (6.2%).
- 5% fewer on levels 1 to 7: not met (2.9%, inside the 2% to 5% band I called inconclusive).
- Within 0.3 points of the lambda 0 arm on benchmark tokens: met (no difference).
- 99.3% of benchmark tokens: not met by either arm (99.17%), so this is the 9,000-step length
  and not the penalty.
- Level 1 to 4 codes in use at 25% or more: met (51%).
- Hard-code cross-entropy falling with the soft rate: met, and it fell more than the soft rate
  (8.7% against 3.2%), so the encoder did not game the soft assignment. The probe, which never
  saw the prior, confirms it with the same pattern by level.

Verdict: inconclusive by the bar. In words: the penalty does what it was built to do, for free,
but it mostly removes unpredictable detail from the last three levels; the coarse codes that
carry what the answer says are barely easier to guess.

What the baseline probe adds. The owner's worry ("the encoder is packing more entropy into
levels 1-4") is borne out and is wider than levels 1 to 4: the encoder tokenizer's codes cost
the probe 38% more than the current tokenizer's (22.26 against 16.10), 8% more on levels 1 to
4 and 52% more on levels 8 to 12. The penalty wins back 1.4 of those 6.2 nats, so the penalized
tokenizer is still 30% dearer than the one we have (20.87 against 16.10) while rebuilding
slightly fewer tokens (99.17% against 99.45%) and more whole answers (62% against 52%). Three
things differ between the baseline and the arms and this run cannot separate them: the encoder;
tokenizer training (9,000 steps on pretraining answers against 18,360 on the tokenizer set);
and the baseline probe trains on all 15 of its tokenizer's levels and is scored on the first
12 (as the main model is), where the arm probes train on 12. The last one works against the
baseline, so it does not explain the gap.

Cross-answer agreement on level 1 (CPU, $0, the saved benchmark answers, all 1,500 questions,
with `fine-15lv` rerun on the same 1,500 because the recorded +13.1 was on 300 of them): two
AR seeds answering the same question share 15.1% of codes on `fine-15lv`, 14.3% on the lambda
0 tokenizer and 14.6% on the penalty one; chance on different questions is 0.3%, 0.6% and
0.9%, so +14.8, +13.7 and +13.7 points. Neither the encoder nor the penalty made the coarse
codes more of a shared gist; if anything slightly less. Inside the first region alone the two
seeds agree less than before (33% and 32% against 43%).

Diagnosis for rule 2 (bug, variance or dead end):

- Not a bug: the in-training prior and an independently trained probe agree on size and on
  which levels moved; the arms were identical until the penalty turned on.
- Not scoring variance: the paired intervals are a few tenths of a point wide. Training
  variance is not measured (one tokenizer and one probe per arm); the arms' agreement before
  step 3,000 puts it near half a percent.
- As a route to codes cheaper than today's: a dead end in this form. The mechanism is real but
  about five times too small to pay back what the encoder cost, and it lands on the fine levels,
  not on levels 1 to 7 where the rule 2 sentence was aimed. A larger weight has room (the
  penalty cost no reconstruction at 0.08) but would be a third run, which the box does not have.

Not run, and not owed unless the owner reopens the direction: a higher weight; a penalty on a
tokenizer without the encoder; a probe on `gen-12lv`'s tokenizer (the same schedule with no
encoder, which would isolate the encoder's cost); any full-length tokenizer or generator; the
six benchmark metrics (no answer-generating model was trained in this direction). Recommendation:
close the direction and record the screen and this test as ablations in the paper. Asked of the
owner 17:20 Central 2026-12-14. Owner, about 18:05 Central: "yeah, just close everything out".
The direction is closed at $14.80.

### Step 2: the owner's first settings (superseded where Run 2 above differs)

Owner, 2026-12-14, on the encoder survivor of step 1:

1. Prior conditioning: "Condition on the preceding text using the generator pretraining
   prompt/continuation split (median ~60 tokens, ~10% empty prompts), using frozen SmolLM2 token
   embeddings + a lightweight 2-layer causal prefix encoder."
2. Penalty sweep: "Sweep beta in {0.02, 0.08} (normalized per text token), warmed linearly from 0
   after step 3,000 with 50% nested dropout kept on. Compute the rate loss against a
   differentiable soft-assignment distribution (p_soft from codebook distances) while keeping
   hard quantization for reconstruction so the rate gradient reaches the encoder cleanly. Kill a
   run early if benchmark token reconstruction falls under 99.3% or L1-4 active codebook usage
   drops below 25%."
3. Reporting: "Compare L1-10 nats/token directly against `fine-15lv` (5.82 baseline) and report
   cross-answer L1 agreement above different-question chance (+13.1% baseline for AR0 vs. AR1)."

Still to settle when step 2 is built, and to be asked rather than guessed: the prior's own size
and whether it sees coarser levels of the same answer (the pasted plan said a 2-layer prior),
the temperature of the soft assignment, and the size of the probe generators that read out
nats per token (the pasted plan said 8 layers).

## Tokenizer-side check (`scripts/code_swap.py`, 03:42 to 04:13 Central 2026-12-14, CPU, $0)

Owner, 2026-12-14, quoting my note that every experiment kept the tokenizer's codes fixed and
that the codes were trained only to rebuild text: "lets check this out". Rule 2 sentence, as put
to the owner first: "This targets codes that are hard to predict for reasons that do not change
the text; we will know it has a pulse if swapping the generator's own picks in at one level,
with true codes elsewhere, changes far fewer tokens than codes." No training, so no eye test yet.

What ran: the plain 1B NCM (`gen-sft-big`), 12 levels, teacher-forced on the reference's own
canvas at its true size, on every fifth question of the benchmark's 1,500 (300 questions, 69,303
answer tokens); four one-thread processes in the session container, no instance. Per level: code
errors, cross-entropy in nats per answer token, and the swap test (the generator's picks at one
level, true codes at the other eleven, decoded and compared with the all-true decode), with a
random other code and the true code's nearest codebook neighbour at the same wrong positions as
controls. Each answer is also scored under the 1B AR, SFT seed 1 (answer plus end token).
Test first: `tests/test_code_swap.py` failed on import, then 3 passed; full suite 169 passed,
1 skipped.

| what is predicted | nats per answer token [95%, questions resampled] |
|---|---|
| NCM, all 12 levels of codes | 8.18 [8.03, 8.32] |
| NCM, levels 1 to 4 (10 codes per region) | 1.44 [1.42, 1.46] |
| NCM, levels 5 to 7 | 2.34 [2.29, 2.39] |
| NCM, levels 8 to 10 | 2.04 [1.97, 2.11] |
| NCM, levels 11 and 12 | 2.36 [2.33, 2.40] |
| NCM, length guess (level 0) | 0.01 |
| AR, the whole answer and its end token | 1.46 [1.39, 1.54] |

| level | per region | codes wrong | true code in top 5 | wrong pick among the 8 nearest codes | nats per token | tokens changed: generator's picks | random codes | nearest code | of tokens under a wrong code, changed: generator / random |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 85.0% | 38.9% | 13.4% | 0.14 | 0.3% | 0.2% | 0.0% | 0.3% / 0.2% |
| 2 | 2 | 83.4% | 32.5% | 10.8% | 0.32 | 0.1% | 0.1% | 0.0% | 0.1% / 0.1% |
| 3 | 3 | 80.4% | 38.6% | 12.1% | 0.45 | 0.1% | 0.1% | 0.0% | 0.1% / 0.1% |
| 4 | 4 | 76.3% | 46.9% | 13.5% | 0.53 | 0.1% | 0.1% | 0.0% | 0.1% / 0.1% |
| 5 | 6 | 68.0% | 58.3% | 14.1% | 0.67 | 0.2% | 0.2% | 0.1% | 0.2% / 0.2% |
| 6 | 8 | 61.9% | 67.6% | 12.2% | 0.76 | 0.2% | 0.2% | 0.1% | 0.3% / 0.3% |
| 7 | 12 | 53.5% | 77.1% | 12.7% | 0.91 | 0.3% | 0.4% | 0.2% | 0.5% / 0.6% |
| 8 | 16 | 31.0% | 92.3% | 23.8% | 0.62 | 0.7% | 1.0% | 0.4% | 2.0% / 2.9% |
| 9 | 24 | 32.0% | 90.5% | 24.5% | 0.97 | 0.9% | 1.3% | 0.6% | 2.3% / 3.6% |
| 10 | 32 | 12.8% | 97.7% | 46.5% | 0.45 | 1.5% | 7.5% | 0.7% | 11.2% / 54.8% |
| 11 | 32 | 30.0% | 94.7% | 33.3% | 1.03 | 2.6% | 10.9% | 1.6% | 8.3% / 34.5% |
| 12 | 32 | 38.8% | 91.7% | 19.1% | 1.33 | 1.1% | 5.1% | 0.8% | 2.8% / 12.7% |

Letting the later levels be encoded again around the swapped code gives the same picture
(level 11: 2.6% both ways; random 10.3% against 10.9%), so they do not absorb a fine mistake.

In words:
- The codes cost 5.6 times what the words cost: 8.18 nats per answer token for the generator
  against 1.46 for the AR on the same answers. The codes are computed from the words, so none of
  the extra is uncertainty about the answer; it is the price of how the codes are built and
  predicted.
- The outline alone (levels 1 to 4) costs what the AR pays for the whole answer: 1.44 against
  1.46 (difference -0.02 [-0.08, +0.04]; on 59% of questions the outline alone costs more). The
  outline is a function of the text, so a model that predicts the text as well as the AR does
  gets the outline at no extra cost.
- Levels 11 and 12 take 2.36 nats per token, 29% of the total and 1.6 times the AR's whole cost,
  and their mistakes are near misses: 30% and 39% of codes wrong, 8% and 3% of the tokens under
  a wrong code changed, close to the smallest possible mistake (5% and 2%) and far from a
  random code (35% and 13%). Levels 13 to 15, trained but not run, are not in these figures.
- The bar as I wrote it is met at every level, and for levels 1 to 9 that means nothing: with
  the true fine codes in place even random codes there change under 1.5% of tokens, because the
  words sit in levels 10 to 12 and a coarse code is a small smooth shift of the canvas. The
  test only speaks for levels 10 to 12. For the coarse levels the `gap-diag` oracle table is
  the right test and says the opposite: each true coarse level changes the answer (ROUGE-L
  0.255, 0.296, 0.351, 0.419, 0.494 for 0 to 4 true levels). So "the generator's code mistakes
  do not change the text" holds for levels 11 and 12 and not for the levels that decide content.
- At the coarse levels the mistakes are not near misses either: 11% to 14% of wrong picks at
  levels 1 to 7 are among the true code's 8 nearest (chance 0.2%), against 47% at level 10.

Two readings from files already on hand (free):

- Knowing half a level barely helps with the other half. Validation loss per code of the
  two-step model `gen-2step-span`, first half / second half (which sees the first half's true
  codes), against the plain model's one pass: level 8 0.973 / 0.825 (plain 1.011), level 9
  1.096 / 0.946 (1.155), level 10 0.394 / 0.363 (0.404), level 11 0.892 / 0.849 (0.905),
  level 12 1.178 / 1.148 (1.183). The second half is 18%, 18%, 10%, 6% and 3% easier. So at the
  fine levels most of the cost is not that positions are picked without seeing each other. This
  is about likelihood on the small fixed validation set, not about doubled words.
- Coarse codes are not a stable gist (300 questions, saved answers encoded again, codes compared
  over the regions both answers have). Share of equal codes at levels 1 / 2 / 4 / 8: reference
  and AR seed 1 8.5% / 3.7% / 2.9% / 3.8%; AR seed 0 and seed 1 13.8% / 8.0% / 6.7% / 7.6%;
  reference and plain NCM 7.8% / 3.5% / 2.6% / 3.4%; AR seed 1 and distilled NCM 14.1% / 8.3% /
  6.6% / 7.5%; different questions 0.7% / 0.4% / 0.2% / 0.8%. In the first region alone:
  reference and AR 26.3% / 15.5% / 13.7% / 13.9%, the two AR seeds 42.0% / 31.0% / 28.7% / 28.9%.
  After the first region two answers drift apart by a few tokens and their windows hold
  different words. The tokenizer quantizes the token embedding table directly (no context), so a
  level-1 code is the nearest of 4,096 centres to the average of 32 word vectors: a fingerprint
  of the words in a fixed window more than a summary of meaning.

Verdict. Supported: the code targets are much harder to predict than the text they encode, the
excess is not information about the answer, 29% of it sits in levels 11 and 12 where mistakes
barely change words, and the coarse codes are tied to exact wording and position. Not supported:
that coarse mistakes are harmless. Not shown: that a different tokenizer closes the gap; the two
tokenizer changes tried so far did little (`gen-12lv`) or failed their gate (`gen-gtop`). What
the check leaves behind is a low-variance number, nats per answer token by level, that a
tokenizer variant can be judged by at small scale before a full retrain (about $55 for the
schedule retrain, over the $20 ask line).

Limits: 300 questions, one model (plain, seed 0), teacher forcing (true canvas, true length);
the generator's sum covers the padded tail of the last region where the AR pays one end token;
the two-step losses come from the small fixed validation batches; the agreement table depends
on re-tokenizing saved answer text. Rows and scripts for the two side readings are in the
session scratchpad only (`tokcheck/`), not in the bucket.

## The 2026-12-08 directive: gated plan, strictly in order

Phases run in order; phase N+1 does not start until phase N passes its gate and the owner signs
off. Everything queued before (distillation second seed, teacher variants, rollout plus
distillation, 10B) is paused. The gentler schedule (`gen-gtop`) is dropped permanently. The stale
six-hourly scheduled task is deleted (2026-12-08).

Hard rules:

- No ROUGE-only wins. Every experiment reports ROUGE-L with 95% interval, BERTScore, GPT-2 large
  perplexity, doubled-word rate, the Qwen judge's outright win / tie / loss rates (both orders,
  not only the averaged preference) and wall-clock latency.
- No synthetic speed benchmarks alone. Never time a fixed 512-token length by itself; always time
  the real validation length distribution too.
- Stop and ask before launching any single job over $20.

| Phase | Work | Budget | Gate |
|---|---|---|---|
| 1 | Speed benchmark rebuilt: batch sizes 1, 8, 32, 64 by answer lengths 32, 64, 128, 256, 512, plus the 1,500 validation questions with each model stopping where it chooses; plain NCM, distilled NCM, corrected 1B AR, a parameter-matched AR (about 260M). Leftovers: judge on the two small-batch pairs, the AR side of the gap diagnosis. Level 0 at the 50th, 60th, 70th percentile on 1,500 questions with the shortest-quarter ROUGE-L. Soft decisions on the existing 1B model (added the same day). | $8 to $13 | The full batch by length speedup table, and the exact batch size and answer length where the NCM becomes slower than the corrected AR. |
| 2 | Two-step strided (even / odd) decoding on levels 8 to 12, or two-step confidence unmasking, SFT mask adapted, one seed on the 1B plain NCM. | $15 to $20 | Doubled words under 2.5%, GPT-2 perplexity under 25, judge outright win rate above the plain NCM's 4%. If it fails all three: stop and escalate for a paper-framing decision. |
| 3 | Pretraining loss curves, gradient norms and learning-rate schedules for 600M, 1B, 2B (4,096-token batches); a 100M-token probe at 4,096 against 131,072 effective batch. | $5 to $10 | The loss and gradient-norm comparison, and whether pretraining was under-converged. |
| 4 | After gates 1 to 3: second SFT seed for the distilled 1B NCM ($14, 1B greedy teacher). Main table prints plain and distilled NCM with total parameters (263.7M with the tokenizer against the AR's 135M) and FLOPs per token (4.4x against 1.0x). | $14 | |

Phase 1 finished at 23:12 Central 2026-12-08 and the owner signed off gate 1 that night (about
23:20 Central). Owner decisions with the sign-off: phase 2 is to be proposed both as written (even / odd stride) and
with the confidence-unmasking variant; no compiled-NCM rerun on real questions unless it helps a
later step (it does not: no gate reads it); level 0 stays at the 70th percentile (the owner asked
why it would move; it was only my question). Phase 2 finished at 10:32 Central 2026-12-09 and misses gate 2 (below). Owner, about 12:00
Central 2026-12-09: two-step closes as a negative ablation and phase 3 starts ("lets do 1"). The
owner also wrote that distillation looks like a dead end and non-distillation methods are next;
I pointed out that the dead end was two-step and that distillation is the one method that helped
(0.242 to 0.257, perplexity 46.5 to 26.2). Phase 4 (the distilled second seed) stays in the plan
until the owner says otherwise. Phase 3 finished at 20:28 Central 2026-12-09 and gate 3 is
delivered (below). The owner signed off gate 3 on 2026-12-11 about 12:27 Central ("Sign off gate 3"),
after asking what gate 3 and phase 4 were. Nothing from phase 4 has been launched: the owner's
2026-12-10 message put it behind the teacher-free detour, which is still running (`gen-words`), so
I asked whether the second distilled seed ($14) starts now or after the detour. Owner, about
12:28 Central: "Launch phase 4 now" (`gen-kd-seed1`, below the word-loss sections). Owner,
2026-12-10: "can we do a quick detour and look into the non distillation first?" That is read as:
phase 4 waits, and teacher-free methods get a desk review first (next section). It is not read
as a gate 3 sign-off or as approval of any run.

### Detour, step 2: a placement-tolerant word loss (owner, 2026-12-11: "go w your recommendation")

Owner, 2026-12-11, on the list of three teacher-free options below: "let's do this", then "go w
your recommendation". Read as: build option 1 (the placement-tolerant loss) in the form I
recommended (a word-level loss through the frozen decoder) and run it. Options 2 and 3 are not
started; I told the owner I would build option 1 only until told otherwise. Gate 3 was not
signed off at that point (it was on 2026-12-11, later the same day) and phase 4 still waits.

The owner also asked whether the ROUGE-L work so far is hill climbing and whether something
fundamental is missing. My answer, from a free count on the 1,500 validation questions (share of
the reference's word sequences that the answer also contains, split by whether the sequence
could be copied from the question):

| reference sequence | share copyable | plain NCM | 1B AR | distilled NCM | NCM given the true first 4 levels |
|---|---|---|---|---|---|
| single words, in the question | 38.1% | 0.614 | 0.622 | 0.564 | 0.784 |
| single words, new | | 0.258 | 0.300 | 0.250 | 0.457 |
| word pairs, in the question | 12.1% | 0.403 | 0.503 | 0.370 | 0.574 |
| word pairs, new | | 0.094 | 0.130 | 0.099 | 0.228 |
| word triples, in the question | 6.6% | 0.279 | 0.473 | 0.281 | 0.454 |
| word triples, new | | 0.039 | 0.071 | 0.046 | 0.115 |

In words: the NCM finds nearly the same single words as the AR (0.614 against 0.622 on words
taken from the question) but loses them as soon as order counts (three-word runs: 0.279 against
0.473). It picks about the right words and cannot put them in a row. That is structural: the NCM
makes 13 rounds of picks that cannot see each other inside a round, the AR makes about 250 picks
that each see every earlier one. Most ROUGE-L gains so far added right words; the judge reads
order, which is why it barely moved. Copying from the question is not a special weakness. This
loss is the first teacher-free change aimed at order itself. If it does not move the judge, my
advice is to stop patching and take the framing decision (the owner's own contribution, adaptive
length, does not need parity with the AR).

Rule 2 line: this targets right words written one or two slots away from where the reference
has them at levels 5 to 8 (which the code loss counts as full misses, paying the model to hedge
across neighbouring slots); we will know it has a pulse if the doubled-word rate and the
aligned-against-in-slot accuracy (`scripts/slot_errors.py`) move against a control arm.
Budget box: 2 runs or $30 (a pulse job, about $4 to $5, then one full SFT, about $17 with the
judge). Spent so far: about $7.50, all on the pulse. Rule 1: the 2026-12-08 eye test stands;
there is no new best model.

What was built (commit 58b0b51, off by default, `--word-loss-levels 5 6 7 8`): at each chosen
level the canvas is the true levels below plus the model's pick at that level, the frozen
decoder turns it into word probabilities, and the answer's words are scored under every in-order
alignment that shifts a word at most 2 slots inside its 32-token region. A slot or word left
unmatched costs 3.0. The gradient reaches the generator only; the tokenizer stays frozen.

My choices inside it, flagged for the owner (none was specified):
- The model's pick is the probability-weighted average of the codes, not its top code, so the
  loss has a gradient. Risk: training on an averaged pick while generation uses the top one.
- The levels below are the true ones, not the corrupted canvas the model was fed.
- Alignment is per region; a word may not slide across a region seam (speed).
- Skip cost 3.0, band 2 slots, levels 5 to 8 (6, 8, 12, 16 positions per region).
- The word loss counts as much as one level. The code loss at those levels stays, at full weight
  by default; `--word-loss-code-weight` lowers it. With the code loss at full weight the
  pressure to hedge may remain, so the pulse job runs both.

Checks run: `tests/test_word_loss.py` (zero tolerance equals plain cross-entropy; a one-slot
shift costs about two skips, 6.0, where the in-place loss is above 40; a doubled word costs
about 6 - log 2; the gradient reaches the generator and not the tokenizer), failing before the
code and passing after; full suite 165 passed, 1 skipped.

Free check on the real 1B model before any GPU time (CPU, 30 validation answers, corrupted input
canvas as in training; word loss in nats per word, decoded from the true levels below plus the
pick at that level):

| level | pick | words right in slot | word loss in place | with 2 slots forgiven |
|---|---|---|---|---|
| 5 | model, averaged | 20.0% | 4.66 | 2.96 |
| 5 | model, top code | 17.2% | 5.02 | 3.08 |
| 5 | true code | 25.8% | 4.15 | 2.64 |
| 6 | model, averaged | 26.9% | 4.07 | 2.57 |
| 6 | true code | 33.8% | 3.51 | 2.23 |
| 7 | model, averaged | 36.5% | 3.39 | 2.14 |
| 7 | true code | 44.9% | 2.73 | 1.78 |
| 8 | model, averaged | 51.7% | 2.53 | 1.60 |
| 8 | model, top code | 47.0% | 3.05 | 1.75 |
| 8 | true code | 64.1% | 1.90 | 1.27 |

In words: forgiving a 2-slot shift takes about a third off the loss at every level, and it does
so for the true code as well (4.15 to 2.64 at level 5). So most of what the tolerance forgives
is the decoder's own doubt about where words sit on a half-finished canvas, not the model's
slips. The model's distance from the true code shrinks from about 0.5 to 0.3 once shifts are
forgiven: roughly 40% of what the model loses against the true code at these levels is
placement. The averaged pick decodes better than the top code (level 8: 51.7% against 47.0% of
words in slot), which is the risk flagged above, in numbers: the loss trains the averaged pick
and generation uses the top code. Small sample (30 answers); a direction, not a measurement.
The alignment costs 1.5 s against 52 s for the decoder passes on CPU, so it is not a speed issue.

Pulse job, the design (three launches failed or were stopped before the fourth ran; see below):
the finished 1B plain NCM (`gen-sft-big`) trained 120 more large-batch SFT steps (15.7M tokens,
lr 1e-4 decaying) three ways with the same seed and data order: control (as before), `words`
(word loss, code loss untouched), `words-c25` (word loss, code loss at levels 5 to 8 counting a
quarter). Then 1,500 questions at 12 levels, the same with the true first 4 and 6 levels,
perplexity, BERTScore and the judge of each word arm against the control. Written before the
result: it has a pulse if a word arm's doubled-word rate is at least 1 point under the control's
(which should sit near the plain model's 5.9%) or its aligned accuracy with the true first 4
levels is at least 2 points above the control's, with perplexity no worse. ROUGE-L alone does
not count.

The launches (all one Spot L40S, about $1.65 an hour; about $7.50 together):
- `wl-pulse` (01:50 to 01:59 Central 2026-12-11, about $0.30): failed. Three arms side by side
  at 2,048 tokens per micro-batch ran out of GPU memory within minutes of starting; my memory
  estimate was a guess. Nothing measured.
- `wl-pulse2` (02:47 to 03:49 Central, about $1.70): halving the micro-batch did not help, since
  one SFT trainer holds 15 to 20 GB whatever the micro-batch. The two word arms died, the control
  finished, and then my script hung on a bare `wait` behind a monitor loop that never ends; the
  GPU sat idle about 18 minutes until I stopped it. The control arm was kept and reused.
- `wl-pulse3` (03:50 to 04:30 Central, about $1.10): arms one after another, but the word arm
  ran at 42 s a step against the control's 19 and would have broken the hour cap. Stopped by me.
  Fix in commit 25a1aab: the alignment's inner loop became one cumulative sum per word (same
  values and gradients to 3e-5), about 27 s a step.
- `wl-pulse4` (04:31 to 07:11 Central, exit 0, about $4.40): the run below. Job scripts after
  `wl-pulse2` were dry-run locally with stub commands before launch.

#### Result of the pulse job (`wl-pulse4`): no pulse by the bar set beforehand

1,500 validation questions, 12 levels, level 0 at the 70th percentile. Differences are paired
over the same questions with a 95% bootstrap interval.

| | control | `words` | `words-c25` |
|---|---|---|---|
| ROUGE-L [95% CI] | 0.242 [0.235, 0.248] | 0.243 [0.237, 0.250] | 0.244 [0.238, 0.251] |
| ROUGE-L against control | | +0.001 [+0.001, +0.002] | +0.002 [+0.001, +0.004] |
| BERTScore | 0.100 | 0.106 | 0.112 |
| GPT-2 large perplexity | 45.5 | 43.6 | 41.3 |
| doubled words | 6.0% | 5.9% | 5.7% |
| doubled words against control (points) | | -0.12 [-0.25, +0.01] | -0.23 [-0.39, -0.07] |
| judge: prefers the word arm (both orders averaged) | | 0.504 [0.495, 0.514] | 0.516 [0.505, 0.527] |
| judge: word arm wins outright / control wins outright / split by order | | 12.1% / 11.2% / 76.7% | 17.0% / 13.1% / 69.9% |
| true first 4 levels: ROUGE-L, doubled | 0.495, 4.5% | 0.497, 4.4% | 0.498, 4.3% |
| true first 4 levels: tokens right in slot / after alignment | 21.8% / 49.8% | 22.3% / 50.6% | 22.3% / 50.0% |
| true first 6 levels: ROUGE-L, doubled | 0.684, 3.0% | 0.686, 3.0% | 0.686, 3.0% |
| true first 6 levels: tokens right in slot / after alignment | 57.6% / 73.0% | 57.6% / 73.3% | 57.7% / 73.4% |
| seconds per answer (three benchmarks shared the GPU, so noisy) | 0.55 | 0.44 | 0.49 |

Against the bar: doubled words fell 0.23 points where the bar was 1 point, and aligned accuracy
with the true first 4 levels rose 0.2 to 0.8 points where the bar was 2. Missed, by a factor of
about four. Perplexity did improve (45.5 to 41.3), so that condition held.

In words: the answers got slightly more fluent and the judge tilts slightly toward the stronger
word arm (it wins outright on 17% of questions and loses on 13%), but the failure this loss was
aimed at, a right word landing a slot off and being written twice, hardly moved. Eye test on 10
random questions, control next to `words-c25`: I cannot tell the two apart as a reader. Both
show the same doubled words ("distributions distributions", "ded ded"), the same stray tokens
and the same drift off the question (the orca question is answered with "Andean" filler by both).

Diagnosis (rule 2: bug, variance or dead end):
- Not a bug in the loss, as far as I can check: tests pass, and the three arms order the same way
  on every measure (perplexity, doubled words, BERTScore, judge, ROUGE-L), the quarter-code arm
  always furthest.
- Not question noise: the paired intervals for `words-c25` exclude zero. Seed noise is not
  measured (one seed per arm, shared with the control).
- The test was too weak to show a 1-point move, and I should have seen that before setting the
  bar. Two reasons. First, at weight 1 the word loss pulls about a tenth as hard as the code loss
  at the same levels: on 5 short validation batches (CPU; the 15 long ones did not fit in memory)
  its gradient was 9% to 14% the size of the code loss's at levels 5 to 8, pointing only partly
  the same way (cosine 0.21 to 0.40). Second, 120 steps at a decaying 1e-4 barely move a
  converged model: the control's own held-out loss at level 5 moved 0.03 between steps 40 and
  120, and the training word loss did not fall in either word arm (level 5: 2.78 at step 50,
  2.83 at step 100; 2.77 and 2.82 with the code loss at a quarter).
- What the quarter-code arm did change: held-out code loss at levels 5 to 8 rose about 0.03
  (level 5: 3.100 to 3.133) and code accuracy at level 5 fell a point (35.7% to 34.7%), while
  the text got a little better. Giving up some exact-slot accuracy cost nothing visible.
- So: not shown dead, not shown alive. A small real effect in the right direction, far under
  the bar, from a test that could not have cleared it.

Stopped here under rule 2; nothing further is launched. The full SFT is not started. Choices for
the owner:
1. One matched short arm, about $3: the same 120 steps with the word loss weighted 10 (so it
   pulls as hard as the code loss) and the code loss at a quarter. If the effect grows with the
   dose (doubled words down 0.7 points or more), the full run is justified; if it stays near
   0.2, the loss is a dead end at this size. This would be the second and last run in the box.
2. The full SFT with the word loss from the 1B pretrained model: about $22 with the judge by my
   estimate (the word loss slows a step from about 19 s to 27 s), over the $20 ask line, and it skips the
   pulse the rule asks for. Not recommended.
3. Drop the word loss and move to option 2 or 3 of the teacher-free list, or back to gate 3.

#### Matched arm (`wl-pulse5`), on the owner's word

Owner, 2026-12-11 about 09:50 Central, on the three choices above: "run shirt arm, if not drop it
and move to option 2/3 of the teacher free list". Read as: run choice 1; if it shows no pulse,
drop the word loss and go on to options 2 and 3 of the teacher-free list without asking again.

The arm: the same 120 steps, seed and data order, word loss weighted 10 at levels 5 to 8, code
loss there at a quarter (`words-w10`). The control's answers from `wl-pulse4` are reused, so one
model trains. One Spot L40S, cap 3 hours, expected about 1.5 hours and $2.50 to $3.

Written before the result: it has a pulse if doubled words fall at least 0.7 points against the
control (paired over the 1,500 questions), or aligned accuracy with the true first 4 levels
rises at least 2 points, with perplexity no worse than the control's 45.5. Anything less and the
word loss is dropped. ROUGE-L alone does not count.

#### Result of the matched arm (`wl-pulse5`, 09:52 to 11:15 Central 2026-12-11, exit 0, about $2.30): a pulse, narrowly

1,500 validation questions, 12 levels, level 0 at the 70th percentile; control answers are the
`wl-pulse4` ones. Differences are paired over the same questions with a 95% bootstrap interval.

| | control | `words-w10` (word loss x10, code loss at a quarter) |
|---|---|---|
| ROUGE-L [95% CI] | 0.242 [0.235, 0.248] | 0.251 [0.245, 0.257] |
| ROUGE-L against control | | +0.009 [+0.008, +0.011] |
| BERTScore [95% CI] | 0.100 [0.089, 0.111] | 0.133 [0.122, 0.143] |
| GPT-2 large perplexity | 45.5 | 34.5 |
| doubled words | 6.0% | 5.2% |
| doubled words against control (points) | | -0.74 [-0.98, -0.51] |
| repeated word pairs | 20.4% | 19.7% |
| judge: prefers the word arm (both orders averaged) | | 0.525 [0.513, 0.537] |
| judge: word arm wins outright / control wins outright / split by order | | 19.1% / 13.1% / 67.8% |
| true first 4 levels: ROUGE-L, doubled | 0.495, 4.5% | 0.495, 4.2% |
| true first 6 levels: ROUGE-L, doubled | 0.684, 3.0% | 0.682, 3.1% |
| seconds per answer | 0.55 (GPU shared by three benchmarks) | 0.34 (GPU to itself) |

Against the bar: doubled words fell 0.74 points where the bar was 0.7, and perplexity improved
(45.5 to 34.5). That is a pass, but a narrow one: the interval reaches down to 0.51. The second
criterion cannot be read: with the true first 4 levels only 193 of this arm's answers come back
at the reference's token count against the control's 470, so the aligned accuracy (52.4%
against 49.8%) is measured on different answers.

In words: the answers read more fluently (perplexity down a quarter), carry fewer doubled words
and sit closer to the reference in meaning, and the judge picks this arm outright on 19% of
questions against 13% for the control. The effect grew with the dose: the quarter-code arm at
weight 1 moved doubled words 0.23 points and perplexity 4, this arm 0.74 points and 11. Seconds
per answer are the same model and the same 13 passes; the two numbers differ only because the
control was timed on a shared GPU.

What the gain is not: with the true first 4 or 6 levels handed over, this arm is no better than
the control (ROUGE-L -0.000 and -0.002 [-0.004, -0.000]). So the word loss does not make levels
5 to 8 better at filling a correct plan; it makes them more forgiving of the model's own
imperfect plan. Its cost in code terms is visible: held-out code accuracy at level 5 fell from
35.7% to 30.3%, level 8 from 72.9% to 67.0%, and the training word loss still barely moved
(level 5: 2.75 at step 50, 2.79 at step 100). And fewer answers land on the reference's token
count under the true plan (193 against 470 at 4 levels, 607 against 704 at 6): the model seems
to drop or merge tokens more often. I have not looked into why.

Eye test (rule 1), 10 fresh random questions, control next to `words-w10`: on 4 of the 10 the
word arm reads visibly cleaner (the vaccination answer loses "vaccinations vaccinations ...
infectious diseases infectious diseases diseases"; the Greenview letter becomes a normal
sentence). On the other 6 both fail the same way: wrong content, the yes/no question answered
with "Step 1: Identify ...", code that dissolves into "< < < <". No new kind of failure in
these 10. It is a fluency gain on the same content, not a content gain.

Limits: 120 steps on top of a finished model, one seed, and the control is the same model with
120 plain steps, so this is a pulse and not an ablation number. The weights (10 and a quarter)
are my choice, made to match gradient sizes, not tuned.

Spent on this direction: about $9.80 (four pulse launches $7.50, this arm $2.30).

Next step and why it needs the owner: the paper-grade run is the standard SFT (1,525 steps from
the 1B pretrained model, same seed as `gen-sft-big`) with this loss. The word loss slows a step
from about 23 s to about 32 s, so it is about 14.5 hours on a Spot L40S, $24, plus about $2 for
the six-metric evaluation and judge: about $26. That is over the $20 ask line for one job, and
it takes the direction to about $36 against its $30 box. Not launched.

#### Full run with the word loss (`gen-words`), approved by the owner

Owner, 2026-12-11 about 12:22 Central, asked whether to launch the full run at about $26, over
the $20 line and the direction's $30 box: "yeah, laucnh the full run". The owner also confirmed
by question that the pulse used no distillation (it did not: plain model, original answers, the
NCM's own frozen decoder).

The job: the standard SFT as `gen-sft-big` ran it (1,525 steps of 131,072 tokens from the 1B
pretrained model, same seed, default lr) plus the word loss at levels 5 to 8 weighted 10 with
the code loss there at a quarter. Then 1,500 questions at 12 levels timed alone, the same with
the true first 4 and 6 levels, perplexity, and the judge with BERTScore against the plain NCM
and against the 1B AR seed 1. One Spot L40S, cap 18 hours (at most $30), expected about 15
hours and $25. One seed, so it pairs with `gen-sft-big`.

Gap found after launch, mine: `gen-sft-big` built its 131,072-token steps from 64 micro-batches
of 2,048 tokens; this run uses 128 of 1,024 (copied from the two-step runs, because the word
loss was only ever run at 1,024). Tokens per step, steps, seed and lr are the same, but the
examples drawn are not the same ones in the same order, so the pairing with `gen-sft-big` is
same-recipe, not same-data-order. Not restarted: 45 minutes were already spent and the larger
micro-batch is untested for memory with the word loss.

First check, 13:11 Central: step 50 is finite (loss 3.93, word loss 2.77 / 2.41 / 1.98 / 1.48,
clip biting on every step, as in the plain run) at 3,990 tokens a second, so about 14 hours of
training, inside the deadline. `gen-kd-seed1` is at step 50 too (loss 3.45 against seed 0's 3.36
there, 6,870 tokens a second, about 8 hours of training).

Risk I could not test cheaply: the pulse ran at lr 1e-4 on a finished model; this run starts
from the pretrained model at the recipe's lr. I check the first loss lines and stop the run if
they are not finite.

Written before the result: the word loss counts as a win over the plain model (0.242, doubled
5.9%, perplexity 46.5, judge against the AR 0.19 with 4.5% outright wins) if doubled words fall
to 4.9% or lower and perplexity to 36.5 or lower, the judge prefers it to the plain model with
an interval above 0.5 and more outright wins than losses, and ROUGE-L is not below the plain
model's. Missing any of these, it is reported as a negative or partial ablation.

### Phase 4: second seed for the distilled 1B NCM (`gen-kd-seed1`, launched 2026-12-11)

Owner, 2026-12-11 about 12:28 Central, after signing off gate 3: "Launch phase 4 now". The job
is `gen-kd` again with `--seed 1` and nothing else changed: the 1B pretrained NCM, the 1B AR's
greedy answers (the dataset's answer kept where the teacher hit the limit), 1,525 steps of
131,072 tokens. Then the six metrics: 1,500 questions at 12 levels timed alone, the true-length
run, perplexity, and the judge with BERTScore against the 1B AR seed 1, the plain NCM and
distilled seed 0. One Spot L40S, cap 12 hours (at most $20), expected about 8 hours and $13
(`gen-kd` took 7.3 hours). It runs beside `gen-words` on its own instance.

This is a replicate, so there is no pass bar. What it settles: whether seed 0's numbers (ROUGE-L
0.257, perplexity 26.2, doubled words 4.7%, judge against the AR 0.23) hold on a second seed;
the paper then reports the two-seed mean. Still owed for phase 4 after it ends: the main table
with total parameters (263.7M with the tokenizer against the AR's 135M) and FLOPs per token
(4.4x against 1.0x) for the plain and distilled NCM.

#### Result of the full run (`gen-words`, resumed as `gen-words-r2`, ended 04:48 Central 2026-12-12, exit 0): not a win

All 1,525 steps finished. Cost: 4.2 hours on Spot plus 7.9 on demand, about $22.20; the
direction has cost about $32 (box $30, exceeded with the owner's approval). 1,500 validation
questions, 12 levels, level 0 at the 70th percentile; the plain model is `gen-sft-big`.

| | plain NCM | word loss, full SFT | bar written before the run |
|---|---|---|---|
| ROUGE-L [95% CI] | 0.242 [0.236, 0.249] | 0.244 [0.238, 0.251]; paired +0.002 [-0.001, +0.005] | not below plain: met |
| doubled words | 5.9% | 4.7%; paired -1.18 points [-1.44, -0.93] | 4.9% or lower: met |
| GPT-2 large perplexity | 46.6 | 37.5 | 36.5 or lower: missed by 1.0 |
| judge against the plain model: preferred [95%]; wins / loses / split | | 0.46 [0.44, 0.47]; 16.3% / 25.4% / 58.3% | above 0.5, more wins than losses: missed, the other way |
| judge against the 1B AR seed 1: preferred [95%]; NCM wins / AR wins / split | 0.19 [0.18, 0.21]; 4.5% / 67.5% / 28.1% | 0.17 [0.16, 0.19]; 3.5% / 69.0% / 27.5% | |
| BERTScore | 0.10 | 0.11 | |
| repeated word pairs | 19.7% | 19.6% | |
| length against the reference (median) | 1.07x | 1.12x (22 tokens longer on average) | |
| seconds per answer, alone on an L40S | 0.42 (`speed-p1`) | 0.34 | |
| true first 4 / 6 levels: ROUGE-L | 0.495 / 0.684 (plain plus 120 plain steps, `wl-pulse4`) | 0.477 / 0.673 | |

Two of the four conditions are met and two are missed, so by the rule written beforehand this
is a partial, mostly negative ablation: fewer doubled words and more fluent text by perplexity,
but the judge prefers the plain model's answer outright on 25% of questions and this model's on
16%, and against the AR it does slightly worse than the plain model.

In words: trained with the word loss from the start, the model never learns where words go as
exactly as the plain model does. Held-out code accuracy at level 5 ends at 25% against the
plain model's 36%, at level 8 at 57% against 73%, and with the true plan handed over it
recovers less of the answer (0.477 against 0.495 with 4 true levels). It doubles fewer words
because it commits less to exact slots, but the answers come out longer and no better in
content. Eye test, 10 random questions, plain next to this model: no visible winner; the same
doubled words in different places ("making making", "community community"), one answer each
where one model keeps the question's facts and the other loses them.

Why the pulse did not carry over (my reading, not tested): the pulse added the loss for 120
steps at a low learning rate to a model that had already learned exact placement, so it only
loosened it slightly (level 5 code accuracy 35.7% to 30.3%), and the judge preferred that model
to its control (0.525, 19% wins against 13%). The full run applied the same weights from the
first SFT step at the recipe's learning rate and placement was never learned. The training word
loss itself never fell in either case (level 5: 2.77 at step 50, 2.74 at step 1,500), so the
loss is not being minimised so much as the code loss is being weakened. The weights (10 and a
quarter) were chosen from the pulse and are my choice.

Disclosed gaps: one seed; 128 micro-batches of 1,024 tokens against the plain run's 64 of 2,048
(same tokens per step, different draw of examples); the run was interrupted once at step 550 and
resumed from the step-500 checkpoint.

Stopped here under rule 2: two runs in this direction, the second one negative. Not launched
at that point: any variant (for example the word loss only for the last 100 to 200 SFT steps,
which is what the pulse actually tested), option 2 or option 3. The pulse model's missing
judge run against the AR followed on the owner's word (`wl-judge`, below).

#### Owner, 2026-12-12 about 11:48 Central: "judge pulse against ar and then run option 2"

Read as both, in that order, without a further check between them: (1) the judge on the pulse
model's existing answers against the AR (`wl-judge`, launched 11:50 Central, one on-demand A10G,
cap 2 hours, about $1; its control is judged too so the two compare), and (2) option 2 of the
teacher-free list as one full SFT. The word loss gets no further run.

#### The pulse model against the AR (`wl-judge`, 11:50 to 12:30 Central 2026-12-12, exit 0, about $0.70)

| against the 1B AR seed 1 | NCM preferred [95%] | NCM wins / AR wins / split | BERTScore NCM / AR |
|---|---|---|---|
| plain model plus 120 word-loss steps (`wl-pulse5`) | 0.20 [0.19, 0.21] | 4.4% / 65.8% / 29.8% | 0.13 / 0.28 |
| its control, plain model plus 120 plain steps | 0.19 [0.18, 0.21] | 4.5% / 67.0% / 28.5% | 0.10 / 0.28 |
| plain model, for reference | 0.19 [0.18, 0.21] | 4.5% / 67.5% / 28.1% | 0.10 / 0.28 |

In words: the short word-loss stage does not move the judge against the AR. The judge liked
the pulse model more than its control when the two were put side by side (19% wins against
13%), but next to the AR's answer the two look the same: the NCM wins outright on about 4.4% of
questions either way. So the late-stage word loss is a fluency polish on the NCM's own scale
(perplexity 45.5 to 34.5, doubled words 6.0% to 5.2%, BERTScore 0.10 to 0.13) and not a step
toward the AR. With this the pulse model has all six metrics; it stays an ablation row, and I
do not propose the late-stage variant as a further run.

### Teacher-free option 2: some questions hidden in SFT (`gen-empty`)

Rule 2 line: this targets guidance comparing the answer against a no-question pass that SFT
never trained (the plain model has not seen an SFT answer without its question since
pretraining); we will know it has a pulse if guidance 1.5 gains more on this model than the
plain model's +0.011 [+0.009, +0.014] ROUGE-L, paired on the same 1,500 questions, without the
plain model's rise in doubled words (5.9% to 6.7%). Budget box: 2 runs or $30. Rule 1: the eye
tests of 2026-12-11 and 2026-12-12 stand; there is no new best model.

Built (a32afd7, and the change committed with this note): `--empty-prompt-rate`, off by
default. My choices, flagged (the owner's list said "about 10% empty prompts" and no more):
- 10% of training examples, chosen independently per example, at every step.
- Level 0 (the length) is not graded on a hidden question: generation never asks for a length
  without the question, and the no-question pass is only ever used at the later levels.
- The choice of which questions to hide has its own random stream, so the examples, their order
  and the canvas sizes are the ones `gen-sft-big` drew. The runs differ only in the hidden
  questions (and in code changes since 2026-11-27, which I have not audited for random draws).
Checks: `tests/test_generator_training.py` (hidden share near the rate, length ungraded there,
rate 0 draws nothing, an SFT run with half the questions hidden end to end), failing before the
code and passing after; full suite passed before launch.

The job: `gen-sft-big`'s recipe exactly (1B pretrained model, 1,525 steps of 64 micro-batches
of 2,048 tokens, same seed) with the rate at 0.1. Then 1,500 questions at 12 levels without
guidance (timed alone) and with guidance 1.5 and 2.0, perplexity, and the judge with BERTScore:
guided 1.5 against the plain model's guided 1.5 answers (`yardstick`), and both settings
against the plain NCM and the 1B AR seed 1. One on-demand L40S (Spot was reclaimed yesterday),
cap 10 hours (at most $18.60), expected about 9 hours and $16.50.

Written before the result: it counts as a win if, with guidance 1.5 against the plain model
with guidance 1.5 (ROUGE-L 0.254, doubled words 6.7%, perplexity 39.6), the paired ROUGE-L
difference has an interval above zero, doubled words are not above 6.7%, perplexity is not
above 39.6, and the judge prefers it with an interval above 0.5 and more outright wins than
losses; and if without guidance it is not below the plain model (paired ROUGE-L interval not
wholly below zero). Missing any of these, it is reported as a negative or partial ablation.
Known ceiling either way: guidance costs twice the passes.

#### Result (`gen-empty`, 11:55 to 19:55 Central 2026-12-12, exit 0, all 1,525 steps, on demand, about $14.90): no gain

1,500 validation questions, 12 levels, level 0 at the 70th percentile. Plain is `gen-sft-big`;
its guided answers are from `yardstick`. Paired differences have 95% bootstrap intervals.

| | plain, no guidance | hidden questions, no guidance | plain, guidance 1.5 | hidden questions, guidance 1.5 | hidden questions, guidance 2.0 |
|---|---|---|---|---|---|
| ROUGE-L [95% CI] | 0.242 [0.236, 0.249] | 0.242 [0.236, 0.249] | 0.254 [0.247, 0.261] | 0.252 [0.245, 0.259] | 0.253 [0.246, 0.260] |
| BERTScore | 0.10 | 0.10 | 0.11 | 0.11 | |
| GPT-2 large perplexity | 46.6 | 46.7 | 39.6 | 40.3 | 38.2 |
| doubled words | 5.9% | 5.7% | 6.7% | 6.3% | 6.9% |
| judge vs 1B AR seed 1: preferred [95%]; NCM wins / AR wins / split | 0.19 [0.18, 0.21]; 4.5% / 67.5% / 28.1% | 0.20 [0.18, 0.21]; 5.6% / 67.3% / 27.1% | | 0.21 [0.19, 0.22]; 5.5% / 65.2% / 29.3% | |
| judge vs plain, no guidance: preferred [95%]; wins / loses / split | | 0.49 [0.48, 0.50]; 16.8% / 18.7% / 64.5% | | 0.52 [0.51, 0.53]; 20.7% / 16.4% / 62.9% | |
| passes; seconds per answer, alone on an L40S | 13.1; 0.42 (`speed-p1`) | 13.1; 0.34 | 25.1 | 25.1; 0.62 | 25.0; 0.61 |

Against the bar, guided 1.5 against the plain model guided 1.5:
- ROUGE-L, paired: -0.002 [-0.004, +0.000]. Interval above zero: missed.
- Doubled words 6.3% against 6.7% (paired -0.32 points [-0.59, -0.06]). Not above 6.7%: met.
- Perplexity 40.3 against 39.6. Not above 39.6: missed.
- Judge, the two guided answers side by side: 0.50 [0.49, 0.51], wins 16.5%, loses 17.0%,
  split 66.5%. Preferred with more wins than losses: missed, a tie.
- Without guidance not below plain: -0.000 [-0.003, +0.002]. Met.
Rule 2 pulse (guidance gains more than the plain model's +0.011): no. Guidance 1.5 adds +0.010
[+0.008, +0.012] on this model and +0.012 [+0.009, +0.014] on the plain one.

In words: hiding the question on a tenth of the SFT examples did train the no-question pass,
and it made no difference to the answers. The gap between the held-out loss without and with
the question fell from 24% on the plain model to 15% here, at no cost to the normal loss (2.254
against 2.247). But guidance then helps exactly as much as it did before, the guided answers of
the two models are a tie for the judge, and doubled words under guidance drop only from 6.7% to
6.3%. So guidance on the plain model was not held back by an untrained no-question pass.
Reported as a negative ablation. I did not run an eye test: no setting here is a new best
model, and no further run is proposed.

Diagnosis for rule 2: a dead end, not a bug or noise. The mechanism metric moved as intended
(the no-question loss), the runs share data order and seed, and every paired interval for the
outcome sits on zero. Stopped after one run; the second run of the box is not used. Spent on
this direction: about $14.90.

Where the teacher-free list stands (2026-12-12): option 1 (word loss) is a mostly negative
ablation with a small fluency-only gain as a late stage; option 2 is negative; option 3
(training on the NCM's own best-of-32 answers) is not started. Option 3 costed, not launched:
writing 32 candidates for the 444k training questions is about 3.4B answer tokens, about 77
L40S hours at the 12,500 tokens a second the speed benchmark measured, about $130 to $145
before the SFT itself; its ceiling is known from inference (best of 32: +0.018 ROUGE-L, judge
0.52 against plain, unchanged against the AR), and it is distillation, which the owner set
aside for this list. It needs the owner's word (over $20). Nothing teacher-free has moved the
judge against the AR by more than 0.02; distillation from the AR remains the one change that
did (0.19 to 0.23, now on two seeds).

#### Both jobs lost their instance at about 16:37 Central 2026-12-11, and were resumed

`gen-words` and `gen-kd-seed1` (both Spot, both in us-east-1c) stopped syncing at 16:36 and
16:34 Central with no `exit.json`; at the 20:50 check no instance was left. Two instances gone
in the same zone within minutes, a few minutes after a healthy check at 16:27, is what a Spot
reclaim looks like; I could not confirm it (the instance records had aged out and this key
cannot read CloudTrail). Nothing ran between about 16:37 and 20:53: my next check was not due
until 20:50, so about 4.3 hours of wall time were lost, though no extra money. Checkpoints were
on S3 (step 500 of `gen-words`, step 750 of `gen-kd-seed1`), so about 50 and 100 steps were
redone. Relaunched at 20:53 Central on demand ($1.86 an hour against Spot's $1.78 that day, and
no reclaim) as `gen-words-r2` (cap 11 hours) and `gen-kd-seed1-r2` (cap 6 hours), same scripts,
same run folders; the trainer resumes from `last.pt` with the same per-step random draws.

#### Phase 4 result: the distilled model holds on a second seed (`gen-kd-seed1-r2`, ended 01:08 Central 2026-12-12, exit 0)

All 1,525 steps finished. Cost: 4.1 hours on Spot plus 4.25 on demand, about $15.30 (the phase
budget was $14). 1,500 validation questions, 12 levels, level 0 at the 70th percentile.

| distilled 1B NCM | ROUGE-L [95%] | true length | BERTScore | GPT-2 large perplexity | doubled words | judge vs 1B AR seed 1: preferred [95%]; NCM wins / AR wins / split | judge vs plain NCM: preferred [95%]; wins / loses / split | seconds per answer |
|---|---|---|---|---|---|---|---|---|
| seed 0 (`gen-kd`) | 0.257 [0.250, 0.264] | 0.267 | 0.13 | 26.2 | 4.7% | 0.23 [0.21, 0.24]; 6% / 61% / 33% | 0.54 [0.53, 0.55]; 26% / 17% / 57% | 0.41 (`speed-p1`) |
| seed 1 (`gen-kd-seed1`) | 0.257 [0.250, 0.264] | 0.269 [0.261, 0.276] | 0.14 | 25.3 | 4.8% | 0.23 [0.21, 0.24]; 5.6% / 60.9% / 33.5% | 0.55 [0.53, 0.56]; 25.9% / 16.9% / 57.1% | 0.33 |
| mean of the two | 0.257 | 0.268 | 0.14 | 25.7 | 4.8% | 0.23; 6% / 61% / 33% | 0.54; 26% / 17% / 57% | |

Seed 1 against seed 0, judged directly: preferred 0.50 [0.49, 0.51], each wins outright on
17.6%, split 64.8%. In words: the two seeds are the same model as far as any of the six
measures can tell. Distillation's gain over the plain NCM (0.242 to 0.257, perplexity 46.5 to
about 26, doubled words 5.9% to 4.8%, the judge picking it over the plain model on 26% of
questions against 17%) is not a seed effect. What it does not change also holds: against the AR
the judge still picks the AR outright on 61% of questions and the NCM on 6%. The two timings
differ by run, not by model (seed 0's is from the dedicated speed benchmark).

Main table for the paper, with the cost columns the directive asked for (1B pretraining tokens,
large-batch SFT, 12 NCM levels; parameters and FLOPs from the accounting section):

| model | parameters to run it | FLOPs per answer token | ROUGE-L [95%] | BERTScore | doubled words | GPT-2 large perplexity | judge: NCM preferred against the AR | hits the 512 limit |
|---|---|---|---|---|---|---|---|---|
| AR, SmolLM2-135M shape | 135M | 1.0x | 0.298 [0.289, 0.306] | 0.28 | 1.1% | 7.1 (scored 2026-12-02, not rescored here) | | 8% |
| NCM, plain | 263.7M (generator 170.1M + frozen tokenizer 93.6M) | 4.4x | 0.242 [0.236, 0.249] | 0.10 | 5.9% | 46.5 | 0.19 [0.18, 0.21] | 0% |
| NCM, distilled from the AR, mean of 2 SFT seeds | 263.7M | 4.4x | 0.257 | 0.14 | 4.8% | 25.7 | 0.23 | 0% |

Phase 4 is complete as the directive wrote it. Not done: the AR's perplexity was not rescored
in this job; a second seed of the plain large-batch NCM exists (`gen-sft-seed1`, 0.242) but the
plain row above is seed 0 alone.

### Detour before phase 4: methods without a teacher (desk review, 2026-12-10, no GPU, $0)

What has been tried without an AR teacher, all on the 1B NCM (details in the sections named in
the results table): guidance (+0.011 to +0.013 ROUGE-L, twice the passes), best of 32 by
agreement (+0.018, 32 times the work), rollout with one extra pass and the repairing code
(+0.012, more doubled words), soft decisions at inference (+0.004, perplexity 46.5 to 20.8 but
loops), decode penalties (doubled words halved, -0.008), confidence and Mean-Field selection
(nothing), two-step levels three ways (-0.007 to -0.009), a causal decoder (fluency or content,
not both), region by region (-0.000 at 5.7 times the SFT compute), weight averaging and
corruption rates (nothing), code-weighted loss (-0.043), length fixes (at most +0.003). The best
teacher-free setting is rollout plus guidance 1.5: 0.262 at twice the passes, judge 0.21 against
the AR (plain 0.19). Nothing teacher-free has moved the judge against the AR by more than 0.02;
distillation moved it to 0.23 at no cost at inference.

One family has not been tried: a loss that does not punish a right word in the wrong slot. It
is the standard teacher-free remedy for doubled words in parallel translation (AXE, OAXE, CTC,
the DA-Transformer; OAXE reports repeated tokens falling from about 31% to 3% on undistilled
data, arXiv 2210.03999, read from a search summary only). Free test of whether it has anything
to fix here (`scripts/slot_errors.py`, test in `tests/test_slot_errors.py`): the saved `gap-diag` answers made with the true codes for the
first K levels and the true length share the reference's canvas, so tokens compare slot by slot.

| true levels K | answers on the reference's grid, of 1,500 | tokens right in their slot | right after alignment | of wrong tokens: the reference's token one slot off / two off | same by chance, per offset | doubled tokens | of doubled: one copy sits on its reference slot |
|---|---|---|---|---|---|---|---|
| 1 | 177 | 6.0% | 25.1% | 6.7% / 5.9% | 4.4% | 5.29% | 8% |
| 2 | 297 | 8.7% | 31.4% | 11.2% / 8.8% | 4.3% | 5.19% | 14% |
| 4 | 441 | 22.0% | 50.0% | 28.8% / 13.3% | 2.8% | 4.13% | 38% |
| 6 | 693 | 56.1% | 72.3% | 39.5% / 7.7% | 2.3% | 2.61% | 68% |
| 8 | 1,062 | 87.2% | 89.1% | 21.5% / 3.6% | 1.1% | 0.80% | 90% |
| 10 | 1,263 | 96.2% | 96.7% | 14.1% / 2.2% | 0.7% | 0.09% | 95% |

In words:
- Once the plan is right, a large share of what the fine levels get wrong is placement, not
  vocabulary. With the true first 4 levels the model writes half of the reference's tokens in
  the right order but only 22% in the right slot; with 6 levels, 72% against 56%. Of the wrong
  tokens there, 42% to 47% are the reference's own token one or two slots away, against 2% to
  3% by chance.
- Doubled words are mostly this: with 6 true levels, 68% of doubled tokens are a right word
  written in its own slot and in the neighbour's; with 8, 90%.
- Slots get fixed between levels 5 and 8 (6 to 16 positions per region): the same levels where
  the `gap-diag` oracle found fluency returns.
- With only 1 or 2 true levels the wrong tokens are wrong words (one slot off 7% to 11%,
  barely over chance): placement is not the problem until the content is roughly right.

Limits: only answers that tokenize back to the reference's length are counted (29% of them at
K = 4, 46% at 6, 71% at 8), and those are likely the better answers; the plan is the true one,
not the model's; it is measured on tokens after decoding, not on codes; it says a
placement-tolerant loss has something to fix, not that fixing it moves the judge (the other
half of the wrong tokens are wrong words, which is what the eye test calls filling that says
nothing).

What is left without a teacher, in my order (all the owner's calls; none is specified enough to
build yet):
1. A placement-tolerant loss on the levels that fix slots. Targets the doubled and dropped
   words; pulse metric: doubled-word rate and slot-against-aligned accuracy from this script.
   Open design question: our targets are residual codes per slot, not words, so "the right word
   one slot over" has to be defined (for example a token-level loss through the frozen decoder,
   or targets re-encoded from the answer shifted to match what the model has already placed).
   One SFT run is about $16 plus $1 for the judge.
2. SFT with about 10% empty prompts, so guidance is trained for (pretraining has them, SFT never
   did). Pulse exists (guidance: +0.011, judge 0.53 against plain). Small expected gain, and
   guidance still costs twice the passes. About $16.
3. Training on the NCM's own best-of-32 answers. No AR involved, but it is distillation, and its
   ceiling is known (best of 32: +0.018, judge 0.52 against plain, unchanged against the AR).
   Listed for completeness; the owner asked for non-distillation.
Not on the list because an analog already failed: self-correction and on-policy training
(rollout: content up, fluency down), a decoder trained to repair, an AR over the plan (region by
region: -0.000), remasking and confidence schedules (two-step, confidence unmasking).

### Phase 3: gate 3 delivered (`p3-probe2`, 12:59 to 20:28 Central 2026-12-09), signed off 2026-12-11

Hypothesis (standing rule 2): this targets under-converged pretraining from noisy 4,096-token
steps (the suspected reason more text stops helping the NCM); we will know it has a pulse if
batch noise dwarfs the shared signal in the gradient at the 600M, 1B and 2B checkpoints and the
clip bites on most steps, and the held-out loss of two 100M-token arms shows which batch size
uses a token better. Eye test: the 2026-12-08 one stands (no new best model).

Built in 7048932: the generator trainer logs the gradient norm before clipping (mean since the
last log line) and the share of steps the clip bit; `scripts/grad_noise.py` splits a batch's
gradient at a saved checkpoint into shared signal and batch noise. Checks: suite 157 passed, 1
skipped; CPU smoke of both.

The first launch, `p3-probe` (12:38 Central, i-0a30a87084538cc57), failed in about 7 minutes
(about $0.25), both mistakes mine: `scripts/grad_noise.py` could not import the package on the
instance (it lacked the path line every other script has, and my smoke hid that by setting
`PYTHONPATH`; fixed in 26c5e00, and the smoke now runs without it), and two pretraining runs
side by side do not fit an L40S (about 22 GB each). `p3-probe2` runs the two arms one after the
other.

`p3-probe2`: one Spot L40S (i-0cd10e1b7df8d449b), 8-hour cap. (1) Signal and noise at the final
600M, 1B and 2B NCM pretraining checkpoints, 64 held-out batches of 4,096 tokens, plus the 1B
checkpoint at 2,048 tokens as a check on the method (noise should double). (2) Two fresh
100M-token NCM pretraining probes on `pretrain-150m`, differing only in tokens per optimizer
step: 4,096 (24,414 steps) against 131,072 (763 steps of 32 micro-batches of 4,096); same peak
lr 6e-4, cosine to 6e-5, warmup over the same 4.1M tokens (1,000 and 31 steps). My choices, not
the owner's: the NCM and not the AR, the same lr for both arms, and no arm with a scaled lr.
Each arm took about 3.6 hours, not the 2.3 I estimated: the instance ran 7.5 hours at $1.65
(Spot), about $12.35, and with the failed launch phase 3 cost about $12.60. That is over the
phase's $5 to $10 budget and under the $20 ask line. Exit 0, instance ended itself.

#### Gate 3 answer

- Under-converged: yes in the plain sense, no in the sense the hypothesis meant. No run
  flattened, and what a run's loss is at a given token count is set by where its lr stands
  (the 4,096 probe, annealed over 100M tokens, ends at 3.72 where the full runs, still at peak
  lr after 98M tokens, stand at 3.97 to 4.00).
- The 4,096-token batch is not shown to be the cause. A 32 times larger batch at the same lr
  is clearly worse at equal tokens (4.29 against 3.72 held out after 100M), so on a fixed token
  budget the small batch was the better choice at this stage of training.
- What the probe cannot say: whether a larger batch helps late in a long run, where the
  gradient is 99% batch noise and the clip sets the step. It tested the first 100M tokens only,
  and with no arm that scaled the lr with the batch (the large arm never came near the clip, so
  it had room for a larger lr).
- The NCM's flat 1B to 2B result does not look like a noise problem: the levels that stop
  improving (1 to 4) sit at the same loss in every full run, and the large-batch probe reaches
  the level 1 and 2 values after only 100M tokens. That reads as a floor on what those levels
  can predict, which is a design question and the owner's call.

#### Gradient signal and noise at the end of the three full runs (done)

One batch's gradient is a shared part (what every batch agrees on) plus batch noise. Over 64
held-out batches of 4,096 tokens, at each run's final pretraining checkpoint:

| checkpoint | loss (corrupted input) | batch grad norm (sd) | signal norm | noise norm | noise/signal (squared) | signal share |
|---|---|---|---|---|---|---|
| 600M | 4.623 | 2.317 (1.217) | 0.207 | 2.605 | 158.5 | 0.6% |
| 1B | 4.556 | 2.790 (1.443) | 0.287 | 3.122 | 118.1 | 0.8% |
| 2B | 4.552 | 3.621 (1.940) | 0.392 | 4.082 | 108.3 | 0.9% |
| 1B at 2,048 tokens | 4.597 | 3.651 (1.774) | 0.289 | 4.043 | 196.2 | 0.5% |

- In words: at the end of each run less than 1% of a step's gradient (by squared size) is
  direction the batches share; the rest is noise particular to that batch. The batch would have
  to be about 110 to 160 times larger (450k to 650k tokens) for the two to be equal.
- The batch gradient norm averages 2.3 to 3.6 against a clip of 1.0, so at the end the clip
  cuts most steps, on average to a third or so (the share of clipped steps was not logged in
  those runs); the step size there is set by the clip and the lr, not by the gradient.
- Method check: halving the batch should double the ratio; it rose 1.66 times (118 to 196)
  and the signal norm stayed put (0.287 to 0.289), so the split measures what it claims, with a
  noise estimate that is not perfectly independent across batches.
- Caveat: any run annealed to a small lr sits in a noisy region at its end, so a high ratio
  alone does not prove the batch was too small. The two probes below are the test.

#### The two 100M-token probes: 4,096 against 131,072 tokens per optimizer step (done)

Both arms finished all their steps (24,414 and 763) and read the same 100M tokens. Held-out
loss is the mean over the 15 levels, on a small held-out set (it wobbles by about 0.02; single
coarse levels have few targets and wobble by about 0.1).

| tokens read | 4,096 per step | 131,072 per step | large minus small |
|---|---|---|---|
| 10M | 4.935 | 6.496 | +1.560 |
| 20M | 4.534 | 5.681 | +1.147 |
| 40M | 4.166 | 4.878 | +0.712 |
| 60M | 3.946 | 4.537 | +0.590 |
| 80M | 3.801 | 4.366 | +0.565 |
| 100M | 3.715 | 4.289 | +0.574 |

Per level at the end (held-out loss), beside the full runs' final values:

| level | 4,096 probe | 131,072 probe | 600M full | 1B full | 2B full |
|---|---|---|---|---|---|
| 1 | 6.46 | 6.27 | 6.40 | 6.25 | 6.27 |
| 2 | 6.13 | 6.00 | 6.02 | 5.98 | 6.02 |
| 3 | 5.88 | 5.92 | 5.69 | 5.66 | 5.66 |
| 4 | 5.50 | 5.67 | 5.21 | 5.15 | 5.18 |
| 8 | 2.38 | 3.07 | 1.91 | 1.83 | 1.81 |
| 10 | 1.07 | 1.68 | 0.76 | 0.70 | 0.69 |
| 12 | 2.11 | 3.16 | 1.47 | 1.38 | 1.36 |
| 15 | 3.30 | 4.35 | 2.55 | 2.46 | 2.44 |

Training trace (mean over each stretch; the norm is before clipping at 1.0):

| tokens | 4,096: train loss / grad norm / steps clipped | 131,072: train loss / grad norm / steps clipped | lr |
|---|---|---|---|
| 0 to 10M | 6.29 / 0.83 / 19% | 6.92 / 0.27 / 0% | warmup, then 6e-4 |
| 20 to 30M | 5.47 / 0.83 / 19% | 5.96 / 0.61 / 0% | 5.4e-4 |
| 40 to 50M | 5.25 / 0.85 / 18% | 5.69 / 0.62 / 0% | 3.9e-4 |
| 60 to 70M | 5.11 / 0.96 / 23% | 5.45 / 0.57 / 0% | 2.2e-4 |
| 80 to 90M | 5.02 / 1.11 / 33% | 5.44 / 0.56 / 0% | 9e-5 |
| 90 to 100M | 5.01 / 1.14 / 36% | 5.45 / 0.52 / 0% | 6.5e-5 |

Signal and noise at each probe's final checkpoint (64 held-out batches of 4,096 tokens):

| checkpoint | loss (corrupted input) | batch grad norm (sd) | signal norm | noise norm | noise/signal (squared) | signal share |
|---|---|---|---|---|---|---|
| 4,096 probe | 5.006 | 1.380 (0.730) | 0.186 | 1.548 | 69.6 | 1.4% |
| 131,072 probe | 5.399 | 2.652 (1.436) | 0.644 | 2.941 | 20.8 | 4.6% |

In words:
- At equal tokens the small batch wins by a wide margin at every point, and the gap stops
  closing at about 0.57 from 60M on. The small arm reaches the large arm's final loss (4.29)
  after about 32M tokens, so over the first 100M tokens a 4,096-token step uses text about
  three times better than a 131,072-token step at the same lr.
- At equal optimizer steps the large batch is far ahead: after 763 steps the large arm's train
  loss is 5.45 where the small arm's is about 6.4. One large step is worth about ten small ones
  (763 large steps match about 7,700 small ones) and costs 32.
- The small arm's gradient norm rises as its lr falls (0.83 to 1.14) and the clip bites more
  (19% of steps to 36%, 41% in the last 500 steps). The full runs continue the same trend: norms
  of 2.3 to 3.6 at their ends. So the clip matters little in the first 100M tokens and a lot
  late in a long run.
- The large arm never clips (norm 0.5 to 0.6): its steps were simply too few and too small. A
  larger lr for it was not tested.
- Coarse levels go the other way: levels 1 and 2 are lower in the large arm (6.27 and 6.00
  against 6.46 and 6.13), and equal to the 1B and 2B full runs' final values, after a tenth of
  the text. The differences are near the wobble of those levels (about 0.1), and accuracy does
  not follow (level 1: 3.2% small, 2.7% large), so this is a hint, not a result. A coarse level
  has one target per region where a full level has 32, so its gradient is the noisiest; the
  hint fits that, and it also fits a floor near 6.25 and 6.0 that neither text nor batch moves.
- Noise against signal grows through training: 21 in the less trained large arm, 70 at the end
  of the small arm, 108 to 158 at the ends of the full runs.

Gaps and assumptions: the probes read `pretrain-150m` and are scored on its held-out split,
the full runs on their own sets' held-out splits, so the per-level comparison across them is
approximate. One seed per arm. Same lr for both arms and no scaled-lr arm (my choice). The NCM
only, no AR probe (my choice). The late-training regime (does a larger batch or a longer low-lr
tail help a 1B checkpoint?) is not tested; a direct test would continue the 1B checkpoint for
about 50M tokens at 4,096 against 131,072 (about $7), and needs the owner's go-ahead as a new
direction under rule 2.

### Phase 3, the part that needed no GPU: loss curves and schedules of the six full runs

From the saved pretraining logs (`runs/{gen,ar}-full{600,1b,2b}/.../pretrain/log.jsonl`). All
six runs use one recipe: 4,096 tokens per step, lr warmed over 1,000 steps to 6e-4, then a
cosine down to 6e-5 stretched over the whole run, clip at 1.0, weight decay 0.1. Gradient norms
were never logged. Held-out loss is 4 batches per evaluation, so it wobbles by about 0.02.

| | tokens | held-out loss at the end | train loss, slope over the last 10% (per 100M tokens) |
|---|---|---|---|
| NCM (mean over the 15 levels) | 600M / 1B / 2B | 3.28 / 3.21 / 3.20 | -0.055 / -0.045 / -0.016 |
| AR | 600M / 1B / 2B | 3.11 / 3.05 / 3.00 | -0.082 / -0.059 / -0.030 |

Held-out loss at the same number of tokens read, in runs of different length (so at different
points of the lr schedule):

| tokens read | NCM: 600M run / 1B run / 2B run | AR: 600M run / 1B run / 2B run | lr there |
|---|---|---|---|
| 590M | 3.26 / 3.47 / 3.76 | 3.10 / 3.42 / 3.62 | 6e-5 / 2.5e-4 / 4.9e-4 |
| 983M | - / 3.21 / 3.61 | - / 3.04 / 3.47 | - / 6e-5 / 3.3e-4 |

In words:
- For most of every run the loss is set by where the learning rate stands, not by how much
  text has been read. The 2B NCM run, after reading 983M tokens, is 0.40 worse than the 1B run
  that ended there; the gap closes only as its own lr comes down. That is what training looks
  like when each step is mostly noise: the model hovers at a floor the lr sets, and the last
  stretch of the cosine does the converging.
- Every run is still improving when it stops, at the lowest lr, so none is converged in the
  plain sense.
- The NCM gains almost nothing from 1B to 2B at the end (3.21 to 3.20), where the AR still
  gains 0.05 per step of data. Its four coarsest levels end at the same held-out loss in all
  three runs (6.25 / 5.98 / 5.66 / 5.15 at 1B against 6.27 / 6.02 / 5.66 / 5.18 at 2B): the
  plan levels learn nothing more from more text under this recipe.

So the logs point to noise-limited steps but cannot say whether a larger batch would cure it;
that is what `p3-probe` measures.

Also checked while here: `generator_loss` is the mean over blocks, so a two-step model's five
extra blocks do cut level 1's weight from 1/15 to 1/20. The phase 2 confound is real in the
code; its size in ROUGE-L is still untested.

### Phase 2 as launched: the owner chose plan C (about 23:35 Central 2026-12-08)

Plan C: step 0, then the as-written run; a confidence training run only if either shows a pulse
(doubled words at 4.0% or lower). The owner also allowed the SFT job to run on demand at about
$20 to $21 if Spot has no capacity. Built in aafa8ef: `two_step_span` (which levels get two
passes; `--two-step-span 7 11` is levels 8 to 12 counted from 1) and
`--two-step-select confidence` (each region keeps the half of its first-pass picks with the
highest probability). Checks: suite 155 passed, 1 skipped; CPU smoke of two-step SFT on a span
from a one-step checkpoint and generation every other and by confidence, full and cut short.

- `p2-conf0` (step 0), finished (result below), launched 23:45 Central 2026-12-08, one on-demand A10G, 2-hour cap, about
  $1: confidence selection on `gen-2step-mf` at 12 levels, 1,500 questions,
  perplexity, the judge against the 1B AR seed 1 and against the plain NCM.
- `gen-2step-span` (as written), launched 23:45 Central 2026-12-08, one Spot L40S
  (i-0fb40cccd41fb827d), 13-hour cap, about 10.5 hours and $17 expected: SFT from the 1B
  pretrained checkpoint, fixed even / odd split at 0-based levels 7 to 11, the recipe as
  `gen-2step-mf` ran it (128 micro-batches of 1,024), then the 1,500 questions at 12 levels and
  perplexity. The judge and BERTScore follow in a separate A10G job (about $1.50). If Spot
  reclaims the instance, relaunch with the same command: it resumes from `last.pt`.

### Phase 2 as written: gate 2 is missed (`gen-2step-span`, finished 09:48 Central 2026-12-09, exit 0, about $16.40; judge `p2-span-judge`, 10:32 Central, exit 0, about $0.70)

The 1B-pretrained NCM fine-tuned with two passes at levels 8 to 12 counted from 1 (16, 24, 32,
32, 32 positions), the second pass trained on the fixed even / odd split, standard recipe, all
1,525 steps finished, one seed. One Spot L40S for 10.0 hours at $1.63 an hour; the judge on one
A10G for 0.7 hours. 1,500 questions at 12 levels, level 0 at the 70th percentile.

| 1B NCM, 12 levels | ROUGE-L [95%] | doubled words (bar: under 2.5%) | GPT-2 large perplexity (bar: under 25) | wins / splits / loses against the AR (bar: wins above plain's) | preferred against the AR [95%] | BERTScore | repeated pairs | length / reference | passes | seconds per answer (L40S, one at a time) |
|---|---|---|---|---|---|---|---|---|---|---|
| plain, one pass per level (`gen-sft-big`) | 0.242 [0.236, 0.249] | 5.9% | 46.5 | 4.5% / 28.1% / 67.5% | 0.19 [0.18, 0.21] | 0.10 | 19.7% | 1.06x | 13.1 | 0.42 (`speed-p1`) |
| two-step as written (`gen-2step-span`) | 0.236 [0.230, 0.242] | 4.6% | 40.8 | 4.8% / 26.0% / 69.2% | 0.19 [0.17, 0.20] | 0.09 | 21.6% | 1.14x | 18.3 | 0.45 |
| old two-step, random halves, 32-position levels (`gen-2step-mf`), every other | 0.234 [0.228, 0.240] | 5.1% | 41.9 | 3.8% / 27.5% / 68.7% | 0.18 [0.17, 0.20] | 0.09 | | 1.16x | 16.3 | |

Paired: as written minus plain, ROUGE-L -0.007 [-0.010, -0.004]; as written minus the old
two-step, +0.002 [+0.000, +0.004]. As written against plain, judged directly: preferred 0.49
[0.48, 0.51]; wins both orders 18.1%, splits 61.9%, loses both 20.0%. Regions too few / exact /
too many: 22 / 18 / 60% against plain's 26 / 23 / 51%.

Final training evaluation, first pass / second pass accuracy at the two-pass levels (plain's
one pass in brackets): level 8 73.8 / 77.1% (72.4), level 9 69.8 / 73.5% (68.3), level 10
88.3 / 88.6% (87.8), level 11 71.7 / 73.0% (71.8), level 12 63.4 / 64.2% (63.2). Level 1:
21.1% against plain's 24.6%; BLANK accuracy 74% against 89% (19 examples).

Gate 2: doubled words 4.6% against a bar of 2.5%, missed. Perplexity 40.8 against a bar of 25,
missed. Outright wins over the AR 4.8% against plain's 4.5%: over the bar on paper, but the
difference is 5 questions of 1,500 and the judge rates the two models level head to head
(0.49), so it is not a pass I would stand behind. The gate needs all three; it is missed. The
pulse test set before the run (doubled words at 4.0% or lower) is also missed, at 4.6%.

In words: seeing half of its neighbours' picks makes a position a little more accurate at the
16- and 24-position levels (3 to 4 points) and barely at all at the 32-position levels, and the
text shows it: about one doubled word in five goes away (5.9% to 4.6%), the answers stay about
as unpredictable (40.8 against 46.5, where the AR is near 6 and the distilled NCM 26), and the
judge cannot tell the model from the plain one. It costs 5 more passes and 0.007 ROUGE-L.

Diagnosis for standing rule 2 (bug, variance or dead end):

- Not a bug that I can find: the second-pass blocks train and gain accuracy, training and
  generation build the half-chosen canvas with the same function (tested), and the pass count
  is 13 plus 5.
- Not variance: the drop in doubled words is 20 questions' worth of words on 1,500 answers and
  matches the direction of both earlier two-step runs; SFT seeds differ by 0.002 ROUGE-L.
- A dead end for this gate. Once the coarser canvas is known, a neighbour's code says little
  about a position's own, and `gap-diag` had doubled words at 3.1% even with the true codes for
  levels 1 to 6: most doubling is set before level 8, where two passes do not reach.
- One confound, my reading and not tested: the fine-tune hurt level 1 (21.1% against 24.6%,
  BLANK 74% against 89%, as in `gen-2step-mf`), and answers run longer. Every block counts
  equally in the loss, so five extra blocks cut level 1's share from 1/15 to 1/20. That would
  explain the ROUGE-L and length cost; it does not touch the two bars that were missed by far.

Budget box: the two-step direction has now had its two runs in this phase (step 0 and this
one, about $18 with the judge, inside the directive's $15 to $20) plus $23 before the rules
existed. Paused; no confidence training run, nothing from phase 3 or 4 launched. Waiting for
the owner: the paper-framing decision the directive asks for when gate 2 fails.

### Phase 2, step 0: confidence unmasking on the existing model (`p2-conf0`, finished 00:43 Central 2026-12-09, exit 0, about $1)

The random-halves two-step model (`gen-2step-mf`) at 12 levels, 1,500 questions, the first half
of each two-pass level being each region's most probable picks. One A10G, 0.95 hours.

| `gen-2step-mf`, 12 levels | ROUGE-L [95%] | doubled words | repeated pairs | GPT-2 large perplexity | wins / splits / loses against the AR | preferred against the AR [95%] | BERTScore | passes | seconds per answer (A10G) |
|---|---|---|---|---|---|---|---|---|---|
| first half by confidence | 0.234 [0.228, 0.240] | 5.5% | 21.7% | 41.9 | 4.7% / 25.7% / 69.7% | 0.18 [0.17, 0.20] | 0.09 | 16.3 | 0.47 |
| first half every other (2026-11-27, `p1-evals`) | 0.234 [0.228, 0.240] | 5.1% | | 41.9 | 3.8% | 0.18 [0.17, 0.20] | 0.09 | 16.3 | |
| plain NCM, one pass per level | 0.242 [0.236, 0.249] | 5.9% | 19.7% | 46.5 | 4.5% / 28.1% / 67.5% | 0.19 [0.18, 0.21] | 0.10 | 13.1 | |

Confidence minus every other, paired: ROUGE-L +0.000 [-0.000, +0.001]. Confidence against the
plain NCM, judged directly: preferred 0.47 [0.46, 0.49]; wins both orders 16.2%, splits 61.9%,
loses both 21.9% (every other: 0.47, 16.1% / 62.3% / 21.6%).

In words: choosing the first half by confidence changes nothing. The text scores the same as
with every other position, is as unpredictable (41.9), has slightly more doubled words (5.5%
against 5.1%), and the judge treats the two alike (4.7% against 3.8% outright wins over the AR
is 14 questions of 1,500, inside the noise). No pulse by the proposal's test (doubled words at
4.0% or lower). Under plan C the confidence variant gets no training run of its own unless the
as-written run shows one. Seconds per answer are not comparable across rows (different
machines), so only this run's is given.

### Phase 2 proposal (2026-12-08 night), as put to the owner

Hypothesis (standing rule 2): this targets words written twice at the seams between positions
that are picked in the same pass without seeing each other (5.9% doubled words, perplexity
46.5); we will know it has a pulse if the doubled-word rate on the 1,500 questions falls to
4.0% or lower (plain 5.9%, the old two-step model 5.1%).

What earlier runs already say, so the box is honest: two-step has been trained twice
(`gen-2step-long`, about $5, fixed every other; `gen-2step-mf`, about $18, random halves), both
on the 32-position levels only. Doubled words fell from 5.6% to 4.8% and nothing else improved;
the second pass was barely more accurate than the first (79 / 81% and less; in `gen-2step-mf`'s
final evaluation 87.9 / 88.2, 72.3 / 72.7, 63.1 / 64.3, 56.9 / 55.8, 50.2 / 51.3, 45.6 / 45.9%). And `gap-diag`
found doubled words at 3.1% even with the true codes for levels 1 to 6, against gate 2's bar of
2.5%, so most doubling is set before level 8. What is new in phase 2: the 16- and 24-position
levels (levels 8 and 9) get two passes too, and the first half can be chosen by confidence. My
expectation, stated before the run: a small drop in doubled words and a miss on all three bars.

Design as I read it (levels counted from 1 as in `DESIGN.md`: levels 8 to 12 have 16, 24, 32,
32, 32 positions per region; training keeps 15 levels with 13 to 15 one-step; inference at 12
levels takes 18 passes against 13): as written, the second pass is trained on the fixed even /
odd split and decoded the same way; the confidence variant trains the second pass on random
halves and at inference keeps, in each region, the half of the first pass's picks with the
highest probability. SFT from the 1B pretrained checkpoint with the standard recipe (1,525
steps of 131,072 tokens), one seed, so each pairs with `gen-sft-big`.

Plans offered (estimates; a two-step SFT is about 10.5 L40S hours, $17 on Spot or $20 to $21
on demand, plus about $2.50 for the six-metric evaluation on an A10G):

- Step 0 in every plan, about $1.50, no training: confidence selection on the existing
  random-halves model (`gen-2step-mf`) at 12 levels, all six metrics.
- Plan A, about $40 to $45: two SFT runs, one per variant.
- Plan B, about $20 to $22: one SFT run on random halves at levels 8 to 12, decoded both even /
  odd and by confidence. The even / odd result then comes from a model not trained on that
  exact split.
- Plan C, about $20 to $22 now: the as-written run only; the confidence run follows only if
  step 0 or the as-written run shows a pulse.

Not yet built: the level range for two-step (today it is tied to the 32-position levels) and
the confidence selector. Check before any launch: the suite's two-step tests extended to the
new range and selector, and a CPU smoke run of training and generation.

## Phase 1 results (2026-12-08)

### Speed, rebuilt (`speed-p1`, `speed-p1x`, `speed-p1r`; last finished 23:12 Central 2026-12-08, all exit 0, about $14.55 together)

Gate 1's answer first. Against the corrected 135M AR, timed at fixed answer lengths (random
weights, bf16, both compiled, one L40S, 60-token prompt):

- Answers of 32, 64 and 128 tokens: the NCM is ahead up to batch 64 (1.5x to 2.0x there), level
  at batch 128 (0.97x, 0.97x, 0.99x, inside the run-to-run spread) and slower from batch 256 on
  (0.50x, 0.50x, 0.67x at batch 256; 0.35x, 0.43x, 0.68x at batch 512). Batches between 64 and
  128 were not timed, so the crossing sits in that gap, at about batch 125 by the arithmetic
  below.
- Answers of 256 and 512 tokens: the NCM is not slower at any batch tested, up to 512 (1.06x to
  1.13x at 256 tokens from batch 128 on; 1.84x to 2.00x at 512 tokens from batch 64 on). This
  part leans on how the AR was run (see "what the long-answer lead rests on").
- On the 1,500 real validation questions, each model stopping where it chooses, the NCM is
  ahead at every batch tested: 5.4x at batch 1, 9.1x at batch 8, 4.0x at batch 32, 3.6x at
  batch 64. Batches above 64 were not timed on real questions.

NCM speedup over the 135M AR (above 1 the NCM is faster):

| batch | 32 tokens | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| 1 | 1.49x | 2.97x | 5.88x | 12.02x | 24.27x |
| 8 | 1.71x | 3.24x | 6.40x | 11.28x | 14.91x |
| 32 | 1.66x | 2.83x | 3.72x | 3.80x | 3.84x |
| 64 | 1.47x | 1.88x | 1.97x | 1.96x | 1.99x |
| 128 | 0.97x | 0.97x | 0.99x | 1.13x | 2.00x |
| 256 | 0.50x | 0.50x | 0.67x | 1.12x | 1.95x |
| 512 | 0.35x | 0.43x | 0.68x | 1.06x | 1.84x |

NCM speedup over the parameter-matched 264M AR (random weights, same shape family):

| batch | 32 tokens | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| 1 | 1.93x | 3.51x | 7.01x | 14.33x | 30.15x |
| 8 | 1.92x | 3.68x | 7.31x | 12.98x | 17.01x |
| 32 | 1.91x | 3.28x | 4.32x | 4.41x | 4.46x |
| 64 | 1.73x | 2.18x | 2.29x | 2.27x | 3.31x |
| 128 | 1.14x | 1.13x | 1.23x | 1.86x | 3.37x |
| 256 | 0.66x | 0.79x | 1.09x | 1.85x | 3.09x |
| 512 | 0.60x | 0.76x | 1.08x | 1.69x | 2.92x |

Why the table has this shape. The AR takes about 10 ms per token step whatever the batch, until
the batch times the cache length gets large; the NCM takes a fixed 0.19 s per batch while the
batch is small and then levels off near 12,500 answer tokens a second. So for short answers the
AR's throughput is about 100 tokens a second times the batch, which passes the NCM's ceiling
near batch 125. For long answers the AR's own step slows first (20.6 ms at batch 128, 78 ms at
batch 512, both at 512 tokens), and the NCM keeps about a 2x lead.

| batch | AR ms per step at 32 tokens | at 512 tokens | NCM seconds per batch at 32 tokens | at 512 tokens |
|---|---|---|---|---|
| 1 | 8.5 | 9.0 | 0.18 | 0.19 |
| 8 | 10.1 | 9.9 | 0.19 | 0.34 |
| 32 | 10.0 | 9.7 | 0.19 | 1.29 |
| 64 | 10.0 | 10.2 | 0.22 | 2.62 |
| 128 | 10.3 | 20.6 | 0.34 | 5.29 |
| 256 | 10.7 | 40.8 | 0.69 | 10.73 |
| 512 | 16.0 | 78.2 | 1.47 | 21.79 |

What the long-answer lead rests on. The AR's slow steps at large batch and long answers are not
model compute: by FLOPs the NCM does 4.4x the AR's work per token, so an AR limited only by
compute would beat the NCM everywhere once both are saturated. The AR here runs in the
transformers generate loop with a static cache and a compiled forward; its 10 ms floor is loop
overhead, and the slowdown with batch times cache length is not diagnosed. A leaner AR loop
could move the cells at batch 128 and above with 256 and 512 tokens against the NCM. The cells
at batch 1 to 64 are the ones to quote; they hold for any AR that pays one forward per token.

The full table (ms per answer is batch seconds over batch size; tok/s is answer tokens over
batch seconds; batch 512 comes from `speed-p1x`, the rest from `speed-p1r`):

| batch | answer tokens | AR 135M ms/answer | AR 264M ms/answer | NCM ms/answer | AR 135M tok/s | AR 264M tok/s | NCM tok/s | NCM against 135M | against 264M |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 271.7 | 350.9 | 182.2 | 118 | 91 | 176 | 1.49x | 1.93x |
| 1 | 64 | 571.7 | 675.9 | 192.5 | 112 | 95 | 332 | 2.97x | 3.51x |
| 1 | 128 | 1,145.0 | 1,365.6 | 194.9 | 112 | 94 | 657 | 5.88x | 7.01x |
| 1 | 256 | 2,296.9 | 2,736.6 | 191.0 | 111 | 94 | 1,340 | 12.02x | 14.33x |
| 1 | 512 | 4,597.7 | 5,711.9 | 189.5 | 111 | 90 | 2,702 | 24.27x | 30.15x |
| 8 | 32 | 40.2 | 45.1 | 23.5 | 795 | 710 | 1,361 | 1.71x | 1.92x |
| 8 | 64 | 80.3 | 91.1 | 24.8 | 797 | 703 | 2,585 | 3.24x | 3.68x |
| 8 | 128 | 158.7 | 181.3 | 24.8 | 806 | 706 | 5,159 | 6.40x | 7.31x |
| 8 | 256 | 314.3 | 361.4 | 27.9 | 815 | 708 | 9,192 | 11.28x | 12.98x |
| 8 | 512 | 631.9 | 721.2 | 42.4 | 810 | 710 | 12,079 | 14.91x | 17.01x |
| 32 | 32 | 10.0 | 11.5 | 6.0 | 3,200 | 2,784 | 5,326 | 1.66x | 1.91x |
| 32 | 64 | 19.7 | 22.8 | 7.0 | 3,251 | 2,803 | 9,202 | 2.83x | 3.28x |
| 32 | 128 | 39.0 | 45.3 | 10.5 | 3,284 | 2,828 | 12,210 | 3.72x | 4.32x |
| 32 | 256 | 77.7 | 90.3 | 20.5 | 3,293 | 2,836 | 12,502 | 3.80x | 4.41x |
| 32 | 512 | 154.7 | 179.4 | 40.3 | 3,310 | 2,854 | 12,714 | 3.84x | 4.46x |
| 64 | 32 | 5.0 | 5.9 | 3.4 | 6,420 | 5,455 | 9,427 | 1.47x | 1.73x |
| 64 | 64 | 10.0 | 11.5 | 5.3 | 6,429 | 5,549 | 12,075 | 1.88x | 2.18x |
| 64 | 128 | 19.5 | 22.7 | 9.9 | 6,560 | 5,630 | 12,909 | 1.97x | 2.29x |
| 64 | 256 | 38.9 | 45.1 | 19.9 | 6,578 | 5,679 | 12,864 | 1.96x | 2.27x |
| 64 | 512 | 81.3 | 135.2 | 40.9 | 6,295 | 3,788 | 12,525 | 1.99x | 3.31x |
| 128 | 32 | 2.6 | 3.0 | 2.7 | 12,447 | 10,590 | 12,074 | 0.97x | 1.14x |
| 128 | 64 | 5.0 | 5.8 | 5.1 | 12,791 | 11,052 | 12,465 | 0.97x | 1.13x |
| 128 | 128 | 9.9 | 12.3 | 10.0 | 12,904 | 10,446 | 12,811 | 0.99x | 1.23x |
| 128 | 256 | 22.8 | 37.4 | 20.1 | 11,239 | 6,846 | 12,750 | 1.13x | 1.86x |
| 128 | 512 | 82.5 | 139.3 | 41.3 | 6,205 | 3,676 | 12,393 | 2.00x | 3.37x |
| 256 | 32 | 1.3 | 1.8 | 2.7 | 23,920 | 17,897 | 11,874 | 0.50x | 0.66x |
| 256 | 64 | 2.6 | 4.2 | 5.2 | 24,591 | 15,418 | 12,246 | 0.50x | 0.79x |
| 256 | 128 | 6.9 | 11.2 | 10.3 | 18,452 | 11,392 | 12,404 | 0.67x | 1.09x |
| 256 | 256 | 23.2 | 38.5 | 20.8 | 11,026 | 6,646 | 12,325 | 1.12x | 1.85x |
| 256 | 512 | 81.7 | 129.5 | 41.9 | 6,268 | 3,954 | 12,219 | 1.95x | 3.09x |
| 512 | 32 | 1.0 | 1.7 | 2.9 | 31,952 | 18,712 | 11,140 | 0.35x | 0.60x |
| 512 | 64 | 2.4 | 4.2 | 5.5 | 26,777 | 15,278 | 11,638 | 0.43x | 0.76x |
| 512 | 128 | 7.3 | 11.6 | 10.7 | 17,582 | 11,019 | 11,944 | 0.68x | 1.08x |
| 512 | 256 | 22.7 | 36.0 | 21.3 | 11,283 | 7,106 | 12,006 | 1.06x | 1.69x |
| 512 | 512 | 78.2 | 124.5 | 42.6 | 6,549 | 4,113 | 12,029 | 1.84x | 2.92x |

The real validation questions (1,500 questions, 12 levels, level 0 at the 70th percentile, the
AR greedy with a 512-token limit, whole batches only, an answer waits for its batch; batch 1
from `speed-p1`, batches 8 to 64 from `speed-p1r` with the questions shuffled; NCM uncompiled,
AR compiled with prompts padded to multiples of 128; trained weights):

| model | batch | answers | ms per answer | answer tok/s | mean answer tokens | ROUGE-L | hits the limit | NCM speedup (plain / distilled) |
|---|---|---|---|---|---|---|---|---|
| plain NCM | 1 | 1,500 | 415.7 | 594 | 247 | 0.243 | 0% | |
| distilled NCM | 1 | 1,500 | 412.0 | 543 | 224 | 0.256 | 0% | |
| 1B AR (135M) | 1 | 1,500 | 2,225.7 | 103 | 230 | 0.298 | 7.1% | 5.35x / 5.40x |
| plain NCM | 8 | 1,496 | 57.2 | 4,324 | 247 | 0.243 | 0% | |
| distilled NCM | 8 | 1,496 | 56.2 | 3,981 | 224 | 0.257 | 0% | |
| 1B AR (135M) | 8 | 1,496 | 521.0 | 437 | 228 | 0.299 | 6.8% | 9.11x / 9.27x |
| plain NCM | 32 | 1,472 | 43.2 | 5,733 | 248 | 0.242 | 0% | |
| distilled NCM | 32 | 1,472 | 41.4 | 5,413 | 224 | 0.256 | 0% | |
| 1B AR (135M) | 32 | 1,472 | 170.8 | 1,349 | 230 | 0.298 | 7.3% | 3.95x / 4.13x |
| plain NCM | 64 | 1,472 | 47.0 | 5,279 | 248 | 0.242 | 0% | |
| distilled NCM | 64 | 1,472 | 44.8 | 5,001 | 224 | 0.256 | 0% | |
| 1B AR (135M) | 64 | 1,472 | 169.9 | 1,350 | 229 | 0.298 | 7.2% | 3.62x / 3.80x |

In words: a single question takes the NCM 0.42 s and the AR 2.2 s. In batches the NCM settles
at 41 to 47 ms per answer and the AR at 170 ms. The distilled NCM costs the same as the plain
one, as it should (same network, same passes). The AR gains nothing from batch 32 to 64 because
about 7% of its answers run to the 512-token limit, so nearly every batch of 32 or more runs
all 512 steps while the average answer is 229 tokens.

The 264M AR on real questions is an estimate, not a trained model: random weights replaying the
trained AR's step counts on the first 320 questions of the order, against the 135M AR timed on
the same 320.

| batch | 264M ms per answer | 135M on the same 320 | 264M / 135M | plain NCM over the 264M (full-set speedup times this ratio, my estimate) |
|---|---|---|---|---|
| 1 (sorted order, short answers, mean 93 tokens) | 1,165.7 | 991.1 | 1.18x | 6.3x |
| 8 | 638.6 | 536.5 | 1.19x | 10.8x |
| 32 | 219.6 | 167.7 | 1.31x | 5.2x |
| 64 | 245.8 | 154.5 | 1.59x | 5.8x |

Uncompiled, for reference (`speed-p1`, fixed lengths, the AR with the default growing cache):
the NCM is 2.3x faster at 32 tokens at every batch from 1 to 64, 37.9x at batch 1 with 512
tokens and 4.6x at batch 64 with 512 tokens. Eager, the AR takes 27 ms per step and the NCM
0.37 s per small batch. Batches above 64 were not timed uncompiled.

Two flaws of mine in the first runs, and what they cost. (1) `generate()` with a static cache
sizes each new cache for the longest call the model has made, and every step reads all of it.
The extension to large batches (`speed-p1x`) timed short cells after long ones, so the AR's
short cells carried a 572-slot cache and came out 2x slow at batch 128 and up to 3.9x slow at
batch 256. That produced my statement to the owner
that the NCM was never slower up to batch 256, which was wrong: it is slower at batch 256 for
answers of 128 tokens or less. (2) On real questions the sample is stored sorted by reference
length, so batches held answers of one length, and one 937-token question made every AR batch
carry a 1,536-slot cache. That produced "5.3x and 5.7x at batch 32 and 64", which is 4.0x and
3.6x once the cache is sized per batch and the questions are shuffled (batch 8 was 8.7x and is
9.1x; batch 1 was unaffected). Fixed in 98444f6: the cache is forgotten before each cell and
each batch, and `--shuffle` randomises the question order. Cells kept from the first runs are
the ones the flaws could not touch: batch 1 on real questions, and batch 512 run alone with
lengths ascending. The rerun matches the first grid within 4% at batches 1 to 64 (same instance
size; the oversized cache costs nothing while the step sits at its 10 ms floor) and within 11%
of batch 64 on the smaller instance, where the AR's short cells were a little faster (0.29 s
against 0.32 s at 32 tokens, which would make that cell 1.30x in place of 1.47x).

Disclosures:

- Real questions: the NCM is uncompiled and the AR compiled, which favours the AR; in the grid,
  compiling makes the NCM about 2x faster at small batch. Not rerun compiled (about $3).
- Whole static batches: an answer waits for the longest answer in its batch. A server that
  refills finished slots would spare the AR most of its 512-step batches (mean answer 229
  tokens), which by my arithmetic would cut the NCM's real-question lead at batch 64 from 3.6x
  to roughly 1.6x. Not measured.
- The batch-1 AR row had 1 recompile inside its timed region (1 of 1,500 questions).
- One GPU type (L40S), one seed of timing order, 3 repeats per grid cell after 2 warmups.
- The directive asked for batches 1 to 64. Batches 128, 256 and 512 and the rerun were my
  additions: without them the answer to "where does the NCM become slower" was "not in range".

Costs: `speed-p1` about $7.60 (g6e.2xlarge, 3.4 h), `speed-p1x` about $2.75 (g6e.xlarge, 1.5 h),
`speed-p1r` about $4.20 (g6e.2xlarge, 1.9 h). Phase 1 in all: about $18.25 against a budget of
$8 to $13 ($2.40 `p1-evals`, $1.30 `soft-dec`, $14.55 speed). The overrun is the speed work:
about $7 of it is the extension to batch 512 and the rerun after my two flaws. No single job
passed $20.

### Eye test (standing rule 1), read before any phase 2 proposal

`scripts/eye_test.py` (seed 20261208) prints 5 questions from the shortest quarter of references
(up to 137 tokens) and 5 from the longest (321 or more): the distilled NCM (the best NCM by judge
and ROUGE-L without doubling the passes), the 1B AR seed 1 and the plain NCM beside the reference.
Questions 147, 152, 170, 332, 351 and 1152, 1175, 1186, 1388, 1463. How the NCM's text fails:

- Words collide at the seams of what is picked together. Nearly every sentence has a word or mark
  written twice or a word split wrongly ("you you're", "beach beach", ",,", "[homehome]",
  "fallaciesacies", "convert_to_c photovoltaic"). Distillation makes this rarer but it is in all 10
  distilled answers; the AR has none of it.
- The outline is right and the filling is not. The first sentence is usually sound (4 of the 10
  distilled answers start with the AR's own opening words), then the slots of a correct outline ("One approach
  is ... Another strategy is ... By implementing these ...") fill with on-topic words that do not
  say anything or loop ("a pet or a pet or a pet farmer", "a wide range of applications to a wide
  range of software"). Facts and logic go with it: a "strong positive relationship" for a
  coefficient of -0.35. The AR's answers are also often wrong, but each sentence means something.
- Exact text and short answers are worst. Code and maths (questions 332, 1463) come out as
  fragments that do not parse, where the AR writes code that runs, if wrong. On short
  references the canvas is too big and gets filled: 8 regions where the reference needs 4
  (question 332), 7 for 5 (351), 4 for 3 (147), and the extra room is where the loops are.

### The AR side of the gap diagnosis, redone on corrected AR answers (free)

The 2026-11-29 `gap-diag` section split the 1B questions by whether the AR ran to the 512 limit,
with the AR's start token hidden. Redone from saved answers with the corrected ARs (plain NCM at
12 levels, AR seeds 0 and 1, judge verdicts from `judge-fix-a`); best of 32 is the 15-level file.

| questions | n | NCM | NCM, true length | NCM, best of 32 | distilled NCM | AR mean | AR - NCM [95%] |
|---|---|---|---|---|---|---|---|
| neither AR seed runs to the limit | 1,319 | 0.247 | 0.259 | 0.266 | 0.262 | 0.310 | +0.063 [+0.057, +0.068] |
| at least one AR seed runs to the limit | 181 | 0.210 | 0.223 | 0.220 | 0.222 | 0.212 | +0.002 [-0.009, +0.015] |
| all | 1,500 | 0.242 | 0.255 | 0.261 | 0.257 | 0.298 | +0.055 [+0.050, +0.061] |

| judge, plain NCM against | questions | n | NCM preferred | NCM wins both orders / split / AR wins both |
|---|---|---|---|---|
| AR seed 0 | AR runs to the limit | 122 | 0.37 | 7% / 55% / 38% |
| AR seed 0 | AR stops | 1,378 | 0.17 | 3% / 24% / 73% |
| AR seed 1 | AR runs to the limit | 99 | 0.36 | 13% / 41% / 45% |
| AR seed 1 | AR stops | 1,401 | 0.18 | 4% / 26% / 71% |

Precision / recall: NCM 0.250 / 0.258, AR 0.347 / 0.298 (seed 0) and 0.346 / 0.299 (seed 1). Gap
by reference length (1, 2-4, 5-8, 9-16 regions): +0.175 / +0.084 / +0.047 / +0.038 against seed 0
and +0.144 / +0.085 / +0.051 / +0.039 against seed 1. The judge's preference for the NCM goes with
the AR's repeated 3-grams (correlation +0.37 and +0.35) and with the AR running to the limit
(+0.21, +0.17), not with the NCM's own doubled words (+0.11, +0.12).

In words: the old picture of two opposite cases that cancel is gone. The AR's run-ons are 12% of
questions now, not a third, and on those the two models tie; on the other 88% the AR leads by
0.063. The gap is on every length and is largest on the shortest answers. The NCM trails more on
precision (0.10) than on recall (0.04): its answers hold more wrong words rather than less of the
reference. Even where the AR runs on, the judge picks the NCM outright on only 7% to 13%.

### Level 0 at the 50th, 60th and 70th percentile (`p1-evals`, finished 19:52 Central 2026-12-08, exit 0, about $2.40)

The plain 1B NCM (`gen-sft-big`) at 12 levels on the 1,500 questions, with only the percentile of
level 0's length guess changed; no retraining. One A10G (`g5.xlarge`), 2.4 hours with the judge
pairs below. The judge is Qwen2.5-7B against the 1B AR seed 1, both orders. The 70th-percentile
row is rerun here; its text equals the saved file's on 1,062 of 1,500 questions (another GPU
type) with the same score, and its judge cells are the saved file's (`judge-fix-a`).

| percentile | ROUGE-L [95%] | change vs 70th, paired [95%] | precision / recall | doubled words | repeated word pairs | length vs reference | GPT-2 large perplexity | judge: NCM preferred [95%] | NCM wins both orders / split / AR wins both | BERTScore (AR 0.28) | s per answer (A10G) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50th | 0.245 [0.239, 0.252] | +0.003 [+0.000, +0.005] | 0.263 / 0.250 | 5.8% | 18.7% | 1.00x | 47.8 | 0.20 [0.19, 0.22] | 4.9% / 29.8% / 65.3% | 0.11 | 0.40 |
| 60th | 0.244 [0.237, 0.251] | +0.001 [-0.000, +0.004] | 0.256 / 0.254 | 5.8% | 19.1% | 1.02x | 47.0 | 0.20 [0.19, 0.21] | 4.5% / 29.2% / 66.3% | 0.11 | 0.40 |
| 70th (default) | 0.242 [0.236, 0.249] | | 0.250 / 0.258 | 5.9% | 19.7% | 1.06x | 46.5 | 0.19 [0.18, 0.21] | 4.5% / 28.1% / 67.5% | 0.10 | 0.40 |

| percentile | one-region references (n=64) | change vs 70th [95%] | shortest quarter, up to 137 tokens (n=377) | change vs 70th [95%] | by length (1, 2-4, 5-8, 9-16 regions) | regions: too few / exact / too many | mean regions (7.75 needed) |
|---|---|---|---|---|---|---|---|
| 50th | 0.396 [0.312, 0.486] | +0.040 [+0.005, +0.090] | 0.287 [0.268, 0.307] | +0.011 [+0.003, +0.020] | 0.396 / 0.264 / 0.259 / 0.212 | 37% / 23% / 40% | 7.72 |
| 60th | 0.376 [0.291, 0.466] | +0.019 [-0.002, +0.054] | 0.281 [0.261, 0.301] | +0.005 [-0.000, +0.012] | 0.376 / 0.260 / 0.259 / 0.212 | 31% / 24% / 44% | 8.02 |
| 70th | 0.356 [0.274, 0.443] | | 0.276 [0.256, 0.297] | | 0.356 / 0.257 / 0.260 / 0.212 | 26% / 23% / 51% | 8.37 |

The 0.356 baseline in the directive is the one-region bucket of the by-length split (64
questions), so both readings of "shortest quarter" are given.

In words: the 50th percentile is the better default by a small margin. Answers come out the
reference's length on average instead of 6% long, the shortest answers gain 0.04 (0.356 to 0.396
on a bucket of only 64 questions, so the interval is wide) and nothing longer loses. It is a
length fix only: the model still guesses the exact number of regions on 23% of questions at every
percentile, so a lower percentile trades canvases that are too big for canvases that are too
small one for one. Doubled words, perplexity, the judge (0.20 against 0.19, outright wins 4.9%
against 4.5%) and BERTScore do not move beyond noise. The two AR seeds score 0.50 and 0.53 on the
one-region bucket, so the short-answer gap narrows by about a quarter; it does not close. Not
changed in the code: the default stays at 0.7 until the owner says.

### Soft decisions on the existing 1B model (`soft-dec`, finished 18:50 Central 2026-12-08, exit 0, about $1.30)

The owner's addition of 2026-12-08. The same plain 1B NCM at 12 levels, no retraining: every level
adds the probability-weighted average of its codebook to the canvas instead of the picked entry
and the words are decoded from that canvas (`--soft-decisions`), at three mixture temperatures;
picked entries still decide BLANK and MORE. One A10G, 1.3 hours. Perplexity on all three, the judge on the best by ROUGE-L (0.5).

| soft temperature | ROUGE-L [95%] | change vs hard picks, paired [95%] | precision / recall | doubled words | repeated word pairs | GPT-2 large perplexity | by length | shortest quarter change [95%] | s per answer (A10G) |
|---|---|---|---|---|---|---|---|---|---|
| hard picks (default) | 0.242 [0.236, 0.249] | | 0.250 / 0.258 | 5.9% | 19.7% | 46.5 | 0.356 / 0.257 / 0.260 / 0.212 | | 0.40 |
| 1.0 | 0.208 [0.199, 0.216] | -0.035 [-0.039, -0.031] | 0.322 / 0.193 | 27.8% | 36.9% | 26.9 | 0.373 / 0.269 / 0.227 / 0.151 | +0.009 [-0.001, +0.020] | 0.39 |
| 0.5 | 0.247 [0.239, 0.254] | +0.004 [+0.001, +0.007] | 0.261 / 0.260 | 6.9% | 33.6% | 20.8 | 0.378 / 0.281 / 0.267 / 0.204 | +0.022 [+0.015, +0.030] | 0.38 |
| 0.25 | 0.234 [0.226, 0.241] | -0.009 [-0.012, -0.006] | 0.249 / 0.245 | 8.6% | 34.0% | 23.3 | 0.361 / 0.270 / 0.253 / 0.192 | +0.010 [+0.003, +0.018] | 0.38 |

| judge pair (soft 0.5 first) | first preferred [95%] | first wins both orders / split / second wins both | BERTScore, first / second |
|---|---|---|---|
| soft 0.5 against the 1B AR seed 1 | 0.21 [0.19, 0.22] | 6.3% / 28.3% / 65.4% | 0.08 / 0.28 |
| plain NCM against the 1B AR seed 1 (`judge-fix-a`) | 0.19 [0.18, 0.21] | 4.5% / 28.1% / 67.5% | 0.10 / 0.28 |
| soft 0.5 against the plain NCM | 0.50 [0.49, 0.52] | 20.9% / 59.5% / 19.5% | 0.08 / 0.10 |

In words: soft decisions at temperature 0.5 are a real but mixed change, not a free win. ROUGE-L
rises a little (+0.004), most on short and middle-length answers, and perplexity falls from 46.5
to 20.8, under the 25 that gate 2 asks of a trained fix. But the text does not read better: the
judge cannot tell it from the plain NCM (0.50, outright wins 21% against 20%), BERTScore falls
(0.10 to 0.08), doubled words rise (5.9% to 6.9%) and repeated word pairs nearly double (20% to
34%). Read by eye, long answers loop ("the x-axis and the x-axis and ...", "animal animal
animal"), and a loop of common words is what GPT-2 scores as likely, so part of the perplexity
drop is repetition rather than fluency (how much was not measured). This is the case hard rule 1
exists for: perplexity alone would have called it a win. At temperature 1.0 the canvas blurs and
over a quarter of all words are doubled; 0.25 is between. Soft decisions were never seen in training here, so this tests the switch at inference only.
Not made the default. Correction 2026-12-11: this line said the NCM reference trains with soft
decisions, and the review that asked for this test said the reference enables them by default
on XSum and WMT14. The copy of the public release on disk (HazyResearch/ncm at c702742, dated
2026-10-14) has no soft-decision setting: `generate` picks hard codes and the XSum config is
greedy with frequency and adjacency penalties on the words. Neither claim is backed by that
copy; other branches or versions were not checked.

### Judge on the two small-batch pairs (`p1-evals`)

The leftover from the 2026-12-02 AR reruns: the small-batch NCMs against the corrected small-batch
ARs, same judge, both orders.

| pair | NCM ROUGE-L | AR ROUGE-L | NCM preferred [95%] | NCM wins both orders / split / AR wins both | BERTScore NCM / AR | was, on the old AR answers |
|---|---|---|---|---|---|---|
| 600M, small-batch SFT | 0.219 | 0.248 | 0.34 [0.32, 0.35] | 11.4% / 43.8% / 44.8% | 0.04 / 0.12 | 0.35, 0.12 |
| 1B, small-batch SFT | 0.222 | 0.241 | 0.35 [0.33, 0.36] | 12.1% / 44.7% / 43.3% | 0.05 / 0.10 | 0.36, 0.09 |

In words: nothing changed, as the scores predicted. These ARs still run to the limit on a fifth
of the questions with the start token in view, so the judge still prefers the NCM on about a third
of questions, three times as often outright (11% to 12%) as against the large-batch ARs (4%). The
judge's order bias is also twice as large here (0.21 against 0.11), which I read as the judge
finding these two hard to tell apart.

### The existing two-step model against gate 2's bars (`p1-evals`, no training)

Phase 2 proposes two-step (even / odd) decoding of the fine levels. `gen-2step-mf` (2026-11-27,
about $18) already trained that on all the 32-position levels of the 1B NCM, so its saved
12-level every-other answers were scored against the three bars of gate 2 before any new run.

| | ROUGE-L [95%] | doubled words (bar: under 2.5%) | GPT-2 large perplexity (bar: under 25) | NCM wins both orders against the AR (bar: above plain) | NCM preferred against the AR [95%] | BERTScore | passes |
|---|---|---|---|---|---|---|---|
| plain NCM, 12 levels | 0.242 [0.236, 0.249] | 5.9% | 46.5 | 4.5% | 0.19 [0.18, 0.21] | 0.10 | 13 |
| two-step, every other, 12 levels | 0.234 [0.228, 0.240] | 5.1% | 41.9 | 3.8% | 0.18 [0.17, 0.20] | 0.09 | 16 |

Two-step against plain directly: the judge prefers two-step on 0.47 [0.46, 0.48] of questions;
it wins both orders on 16.1%, splits on 62.3% and loses both on 21.6%.

In words: the two-step model already trained misses all three bars and reads slightly worse than
the plain model to the judge. It differs from the phase 2 design in two ways (second pass trained
on random halves of every 32-position level, not a fixed even / odd stride on levels 8 to 12
only; small length regression from BLANK), so it is evidence, not a verdict. But it moved doubled
words by 0.8 points where the gate needs 3.4, with 3 more passes (16 against 13;
the 19 printed here until 2026-12-08 was wrong: at 12 levels only three levels take two passes).

## Read this first: every AR benchmark before 2026-12-02 hid the AR's start token

The benchmark called the AR's `generate()` without an attention mask. The start token in front of
every question has ID 0, the same ID as PAD, and the library, left to guess, treats every 0 as
padding and hides it. Training always showed the start token. So every AR answer recorded before
2026-12-02 (all sizes, both seeds, the loop guards, the sampled AR, the judge pairings, the AR's
share of answers that run to the limit) came from an AR answering under a condition it was never
trained for. The NCM is not affected: it does not go through `generate()`. The timed speed runs
(`scripts/benchmark_speed.py`) are not affected either: they time a fixed answer length on random
prompts that never contain ID 0.

How it was found (00:50 Central 2026-12-02): the distillation teacher passes a mask of ones, and
its answers on the 1,500 benchmark questions did not match the saved benchmark answers (1.9% the
same). On the real 1B AR (seed 1), run locally: without a mask the saved benchmark answers come
back exactly (8 of 8 questions), with the mask the teacher's answers come back exactly (8 of 8).
Fixed in `smolncm/bench.py` (`ar_answer`) and `scripts/sample_answers.py`, commit 15c4d2a, with a
test that failed before the fix. The check on the fix: the rerun's answers for the 1B AR seed 1
are the same text as the teacher's on 1,500 of 1,500 questions, with the same token counts and
hit-limit flags.

Every large-batch AR and the 10B AR rerun on the same 1,500 questions, official scorer
(`ar-rebench-a`, `-b`, `-c`, all A10G on demand, ended themselves; $4.60, $2.35, $1.20):

| AR | ROUGE-L, start token visible [95%] | as benchmarked before | precision / recall | doubled words | runs to the 512 limit (before) | by reference length, short to long |
|---|---|---|---|---|---|---|
| 600M seed 0 | 0.294 [0.286, 0.302] | 0.260 | 0.344 / 0.295 | 1.6% | 9% (20%) | 0.498 / 0.335 / 0.305 / 0.249 |
| 600M seed 1 | 0.292 [0.284, 0.300] | 0.268 | 0.341 / 0.295 | 1.1% | 9% (17%) | 0.524 / 0.331 / 0.300 / 0.247 |
| 1B seed 0 | 0.298 [0.289, 0.306] | 0.248 | 0.347 / 0.298 | 1.1% | 8% (18%) | 0.532 / 0.341 / 0.307 / 0.250 |
| 1B seed 1 | 0.298 [0.290, 0.306] | 0.262 | 0.346 / 0.299 | 1.1% | 7% (20%) | 0.501 / 0.341 / 0.310 / 0.251 |
| 2B seed 0 | 0.304 [0.296, 0.313] | 0.204 | 0.356 / 0.303 | 0.9% | 7% (39%) | 0.549 / 0.347 / 0.311 / 0.257 |
| 2B seed 1 | 0.302 [0.294, 0.310] | 0.200 | 0.345 / 0.305 | 0.9% | 7% (38%) | 0.494 / 0.351 / 0.313 / 0.254 |
| 10B (first node run, large-batch SFT) | 0.297 [0.289, 0.305] | 0.285 | 0.358 / 0.293 | 0.8% | 8% (12%) | 0.537 / 0.333 / 0.308 / 0.251 |
| NCM 1B plain, 12 levels, for scale | 0.242 [0.236, 0.249] | | 0.250 / 0.258 | 5.9% | 0% | 0.356 / 0.257 / 0.260 / 0.212 |
| NCM 1B rollout + guidance 1.5 (best NCM setting) | 0.262 [0.256, 0.269] | | 0.259 / 0.290 | 8.9% | 0% | 0.363 / 0.285 / 0.280 / 0.229 |

| seed means, paired on the same questions | 600M | 1B | 2B |
|---|---|---|---|
| AR, corrected | 0.293 | 0.298 | 0.303 |
| NCM | 0.239 | 0.242 | 0.243 |
| AR - NCM [95%] | +0.054 [+0.049, +0.059] | +0.056 [+0.050, +0.061] | +0.060 [+0.055, +0.065] |
| AR - NCM as recorded before | +0.025 | +0.013 | -0.041 |

AR against its own size series, seed means: 1B minus 600M +0.005 [+0.001, +0.008]; 2B minus 1B
+0.005 [+0.002, +0.009]; 2B minus 600M +0.010 [+0.007, +0.013]; 2B minus 10B +0.006 [+0.001,
+0.011] (one 10B model, from the first node run); 1B minus 10B +0.001 [-0.005, +0.006]. AR seeds differ by at most 0.002 at every size
(before: up to 0.014). Best NCM setting against the corrected 1B AR seed 1: -0.036 [-0.042,
-0.030]; the rollout model alone -0.044 [-0.050, -0.038].

The judge against the corrected 1B ARs (`judge-fix-a`, finished 05:42 Central 2026-12-02, exit
0, A10G for 1.75 hours, about $1.80, ended itself; same judge and settings as before, NCM at 12
levels):

| pairing | NCM preferred [95%] | NCM wins / AR wins / split | BERTScore NCM / AR | before the fix |
|---|---|---|---|---|
| NCM seed 0 vs AR seed 0 | 0.19 [0.17, 0.20] | 4% / 68% / 28% | 0.10 / 0.28 | 0.33 |
| NCM seed 0 vs AR seed 1 | 0.19 [0.18, 0.20] | 4% / 67% / 28% | 0.10 / 0.28 | 0.31 |
| NCM seed 1 vs AR seed 0 | 0.18 [0.17, 0.19] | 4% / 69% / 27% | 0.10 / 0.28 | |
| NCM seed 1 vs AR seed 1 | 0.19 [0.18, 0.21] | 4% / 67% / 29% | 0.10 / 0.28 | |
| mean of the four | 0.19 | | | 0.31 |
| rollout + guidance 1.5 vs AR seed 1 | 0.21 [0.19, 0.22] | 5% / 65% / 30% | 0.10 / 0.28 | not judged |
| corrected AR seed 1 vs its old answers | 0.63 [0.61, 0.65] for the corrected | 42% / 15% / 43% | 0.28 / 0.16 | |

What this changes, in words:
- The AR, run the way it was trained, mostly stops where it should and repeats itself far less.
  Its gain is on the questions with longer references, where the old AR ran on to the limit.
- The NCM is 0.054 to 0.060 ROUGE-L behind the same-text AR at every size, four times the 1B gap
  recorded before. It is behind in every length quarter, most on the shortest answers (0.36
  against 0.50 to 0.53). No NCM setting so far is level with the AR; the best is 0.036 behind.
- The judge picks the AR about four times in five, and the NCM wins about one question in
  twenty-five outright. Rollout plus guidance moves that by 0.01 to 0.02.
- Withdrawn: "the AR gets worse with more text" (it gains about 0.005 per step from 600M to 2B);
  "NCM leads at 2B" (it trails by 0.060); "the AR loops on a third of questions" (7% to 9% run
  to the limit); "AR SFT seeds differ by up to 0.014" (0.002); "the 10B AR is a ceiling above the
  1B AR" (it is level with it and 0.006 under the 2B AR).
- Unchanged: every NCM-only result (ablations against the plain NCM, length, levels, rollout,
  guidance, perplexity), the tokenizer work, and the timed speed benchmark. Speed figures taken
  from the benchmark's own answers are a little too kind to the NCM: the 1B AR's mean passes per
  answer fall from 250 to 229 (seed 1).

The judge at 600M, 2B and against the 10B AR (`judge-fix-b`, ended 07:57 Central 2026-12-02,
exit 0, A10G for 2.75 hours, about $2.80, ended itself; same judge and settings; NCM answers are
the ones judged before the fix: 15 levels at 600M and 2B, 12 levels against the 10B AR):

| pairing | NCM preferred [95%] | NCM wins / AR wins / split | BERTScore NCM / AR | before the fix |
|---|---|---|---|---|
| 600M, NCM seed 0 vs AR seed 0 | 0.20 [0.19, 0.21] | 5% / 67% / 28% | 0.09 / 0.27 | 0.31 |
| 600M, NCM seed 0 vs AR seed 1 | 0.20 [0.19, 0.22] | 5% / 65% / 30% | 0.09 / 0.27 | |
| 600M, NCM seed 1 vs AR seed 0 | 0.20 [0.19, 0.21] | 5% / 67% / 28% | 0.09 / 0.27 | |
| 600M, NCM seed 1 vs AR seed 1 | 0.20 [0.19, 0.22] | 5% / 65% / 30% | 0.09 / 0.27 | 0.29 |
| 600M, mean of the four | 0.20 | | | 0.30 |
| 2B, NCM seed 0 vs AR seed 0 | 0.17 [0.16, 0.18] | 3% / 71% / 26% | 0.11 / 0.30 | 0.44 |
| 2B, NCM seed 0 vs AR seed 1 | 0.18 [0.17, 0.20] | 4% / 69% / 27% | 0.11 / 0.30 | 0.46 |
| 2B, NCM seed 1 vs AR seed 0 | 0.17 [0.16, 0.18] | 4% / 71% / 25% | 0.10 / 0.30 | 0.43 |
| 2B, NCM seed 1 vs AR seed 1 | 0.18 [0.17, 0.19] | 4% / 69% / 26% | 0.10 / 0.30 | 0.44 |
| 2B, mean of the four | 0.18 | | | 0.44 |
| NCM 1B (large SFT, seed 0) vs the 10B AR | 0.19 [0.18, 0.20] | 5% / 67% / 28% | 0.10 / 0.28 | 0.21 (vs NCM 1B small) |

Perplexity of the corrected AR answers under GPT-2 large (mean over answers; references 9.6, NCM
1B plain 46.6): 600M 6.8 / 6.8, 1B 7.1 / 7.2, 2B 7.3 / 7.3 (seed 0 / 1), 10B 7.1. Before the fix:
600M 5.6 / 5.9, 1B 5.9 / 5.7, 2B 4.6 / 4.3. The perplexity tables further down still hold the
old AR figures.

In words: the judge reads the same at every size. It prefers the AR about four times in five,
the NCM wins about one question in twenty-five outright, and a quarter to a third are split
between the two orders. The old 2B figure (0.44, "the judge prefers the 2B AR less than at 1B")
was the AR running on, not the NCM catching up, and is withdrawn. BERTScore says the same: the
AR's rises a little with text (0.27, 0.28, 0.30) and the NCM's stays near 0.10. The corrected AR
text is less predictable than the old looping answers were and sits a little under the
references; the NCM's is still five to six times less predictable than either.

The two small-batch ARs, redone (`ar-rebench-d`, ended 08:04 Central 2026-12-02, exit 0, A10G
for 2.75 hours, about $2.80, ended itself):

| model | ROUGE-L [95%] | before the fix | precision / recall | doubled words | hits 512 limit | AR - NCM small, paired | large-batch AR - this, paired |
|---|---|---|---|---|---|---|---|
| AR 600M, small-batch SFT | 0.248 [0.241, 0.255] | 0.244 | 0.272 / 0.261 | 2.8% | 20% (was 19%) | 0.029 [0.024, 0.034] (was 0.025) | +0.046 [+0.040, +0.052] (was +0.015) |
| AR 1B, small-batch SFT | 0.241 [0.234, 0.248] | 0.237 | 0.268 / 0.257 | 2.4% | 20% (was 22%) | 0.019 [0.015, 0.024] (was 0.015) | +0.056 [+0.050, +0.063] (was +0.012) |

In words: the fix changes nearly every small-batch answer (74 of 1,500 are identical at 1B) but
not the score: +0.004 and +0.005. These two models still run to the limit on a fifth of the
questions with the start token in view, so their run-ons are real and come from the small-batch
SFT, not from the benchmark. Two things follow. The large-batch recipe is worth about 0.05 to the
AR, more than twice what it is worth to the NCM (+0.019 to +0.021), where before it looked worth
less. And the large-batch NCM (0.242 at 1B) is level with the small-batch AR (0.241, difference
+0.001 [-0.004, +0.006]), so the NCM-vs-AR gap at the old recipe (0.019 to 0.029) is a third to a
half of the gap at the recipe both models now use. The judge and BERTScore for the small-batch
pairs were redone on 2026-12-08 (`p1-evals`, in the phase 1 results above): unchanged, 0.34 and 0.35.

Not rerun: the loop guards and the sampled 600M AR. The judge on the small-batch pairs and the AR
side of `gap-diag` were redone on 2026-12-08 (phase 1 results above).

Sampled 1B AR, redone (`ar-rebench-e`, ended 07:56 Central, about $2.35): temperature 0.6, top-p
0.9 scores 0.293 [0.285, 0.301] (seed 0) and 0.295 [0.287, 0.303] (seed 1), against greedy 0.298
and 0.298: -0.005 [-0.010, -0.001] and -0.003 [-0.008, +0.002], paired. Precision falls (0.347 to
0.336, 0.346 to 0.331), recall does not move, doubled words 0.8% and 0.6% against 1.1% and 1.2%,
limit hit on 4% and 3% against 8% and 7%. In words: with the start token visible, sampling still
buys nothing; it costs a few thousandths, and greedy stays the AR's setting. The old reading
"sampling halves the AR's run-ons at no cost" was mostly the bug: the corrected greedy AR already
runs on less than the old sampled one did. Sections below that quote old AR answers carry a notice at their head.

## Where things stand (2026-12-02)

At equal pretraining text and the same SFT recipe, NCM trails the AR on ROUGE-L by 0.054
[0.049, 0.059] at 600M tokens, 0.056 [0.050, 0.061] at 1B and 0.060 [0.055, 0.065] at 2B (means
over two SFT seeds each), and an LLM judge prefers the AR about four to one at every size (NCM
preferred 0.20 at 600M, 0.19 at 1B, 0.18 at 2B, each over all four seed pairings). These replace the gaps
recorded up to 2026-12-01 (0.025, 0.013 and an NCM lead at 2B), which came from AR answers made
with the AR's start token hidden; see the section above. Both models are nearly flat in
pretraining text: the AR gains about 0.005 per step from 600M to 2B, NCM 0.004 in all, and the
10B AR is level with the 1B AR. SFT seeds differ by at most 0.002 for either model. NCM answers
17-22x faster at batch 1 on long answers and 1.5-2.2x at batch 64 (timed at a fixed answer
length, not affected by the bug). The 2026-12-08 rebuild under "Phase 1 results" replaces these
speed figures: it adds short answers, large batches and real questions, and finds the NCM slower
from batch 256 on for answers of 128 tokens or less. Its main open fault is where answers end: neither a wider nor
a fitted training mix fixes it, an end detector reading the finished canvas loses, and a second
trim at level 4 gains only +0.001 (the owner has settled length as a disclosed fault). Where the
gap arises (`gap-diag`): NCM's text is about five times less predictable to an outside model than
the references and the damage is made at the fine levels, not by the plan (the AR side of that
analysis used the old AR answers). A small left-to-right decoder for the words (`causal-dec`)
does not close it: it buys fluency only by losing content. Guidance at inference gains +0.011 to
+0.013 ROUGE-L, all of it recall from longer answers, with more doubled words; the judge prefers
the guided answer to the plain one 0.53 to 0.47. Rollout training with one extra pass and the
repairing code gains +0.012 ROUGE-L with more doubled words, and the judge prefers it to the
plain NCM only 0.51 to 0.49; with full generation as the feed it breaks the model on either
target (`gen-roll-gr`, `gen-roll-gt`). Guidance 1.5 on the rollout model reaches 0.262, the best
setting without an AR teacher, at twice the passes and with 8.9% doubled words: 0.036 behind the
1B AR, and the judge prefers it 0.21 against that AR. Counting every code equally in the SFT loss loses
0.043 (`gen-loss-code`). So nothing tried at inference or in SFT without a teacher has closed more
than a third of the ROUGE-L gap or moved the judge by more than 0.02. Distillation from the 1B AR (`gen-kd`;
owner, 2026-12-01: "well if training based on an AR is the only way out might as well try it?")
is the first change that helps everywhere at once: +0.014 [+0.011, +0.018] ROUGE-L at no cost at
inference, perplexity 46.6 to 26.2, doubled words 5.9% to 4.7%, and the judge prefers it to the
plain NCM 0.54 to 0.46 and moves from 0.19 to 0.23 against the AR. It leaves the NCM 0.041 behind
the AR that taught it. Guidance 1.5 on the distilled model reaches 0.267, the best NCM score so
far and 0.031 behind the AR, at twice the passes, but the judge does not prefer the guided
answers (0.51 against unguided, 0.23 against the AR). Every result below is on the same 1,500 validation
questions (seed 0), scored with `scripts/score_answers.py`.

### Results table for the paper

Main comparison. NCM: 30 layers, 170.1M parameters, 15 levels, BLANK length machinery, level 0
at percentile 0.7. AR: SmolLM2-135M shape, greedy, no loop guard. "Small" SFT is 2,048 tokens x
48,000 steps (98M tokens); "large" is 131,072 x 1,525 (200M tokens, the 10B AR's recipe). AR rows
are from the 2026-12-02 reruns with the start token visible, with the earlier figure in
brackets; the judge and BERTScore cells of the two small-batch AR rows are from `p1-evals`
(2026-12-08).

| model | pretraining tokens | SFT | ROUGE-L [95%] | AR - NCM, paired [95%] | judge: NCM preferred | BERTScore | doubled words | hits 512 limit | source |
|---|---|---|---|---|---|---|---|---|---|
| NCM | 600M | small | 0.219 [0.213, 0.225] | | | 0.04 | 6.4% | 0% | eval1500 |
| AR | 600M | small | 0.248 [0.241, 0.255] (was 0.244) | 0.029 [0.024, 0.034] (was 0.025) | 0.34 [0.32, 0.35] (was 0.35) | NCM 0.04, AR 0.12 | 2.8% | 20% | ar-rebench-d, p1-evals |
| NCM | 1B | small | 0.222 [0.216, 0.228] | | | 0.05 | 6.2% | 0% | eval1500 |
| AR | 1B | small | 0.241 [0.234, 0.248] (was 0.237) | 0.019 [0.015, 0.024] (was 0.015) | 0.35 [0.33, 0.36] (was 0.36) | NCM 0.05, AR 0.10 | 2.4% | 20% | ar-rebench-d, p1-evals |
| NCM | 600M | large | 0.239 [0.232, 0.245] | | | 0.09 | 6.2% | 0% | gen600-sft-big |
| AR | 600M | large | 0.294 [0.286, 0.302] (was 0.260) | see seed means | 0.20 [0.19, 0.21] (was 0.31) | NCM 0.09, AR 0.27 | 1.6% | 9% | ar-rebench-a, judge-fix-b |
| NCM, SFT seed 1 | 600M | large | 0.239 [0.233, 0.245] | | | | 6.2% | 0% | gen600-sft-seed1 |
| AR, SFT seed 1 | 600M | large | 0.292 [0.284, 0.300] (was 0.268) | see seed means | 0.20 [0.19, 0.22] vs NCM seed 1 (was 0.29) | NCM 0.09, AR 0.27 | 1.1% | 9% | ar-rebench-a, judge-fix-b |
| mean of 2 seeds each | 600M | large | NCM 0.239, AR 0.293 (was 0.264) | 0.054 [0.049, 0.059] (was 0.025) | 0.20 (all four seed pairings; was 0.30) | | | | gen600-sft-seed1, ar-rebench-a, judge-fix-b |
| NCM | 1B | large | 0.243 [0.237, 0.250] | | | 0.11 | 5.6% | 0% | gen-sft-big |
| NCM, SFT seed 1 | 1B | large | 0.242 [0.235, 0.248] | | | | 5.6% | 0% | gen-sft-seed1 |
| AR | 1B | large | 0.298 [0.289, 0.306] (was 0.248) | 0.055 [0.049, 0.061] vs NCM seed 0 at 12 levels | 0.19 [0.17, 0.20] (was 0.33) | NCM 0.10, AR 0.28 | 1.1% | 8% | ar-rebench-a, judge-fix-a |
| AR, SFT seed 1 | 1B | large | 0.298 [0.290, 0.306] (was 0.262) | 0.056 [0.050, 0.062] vs NCM seed 0 at 12 levels | 0.19 [0.18, 0.21] vs NCM seed 1 (was 0.31) | NCM 0.10, AR 0.28 | 1.1% | 7% | ar-rebench-a, judge-fix-a |
| mean of 2 seeds each | 1B | large | NCM 0.242, AR 0.298 (was 0.255) | 0.056 [0.050, 0.061] (was 0.013) | 0.19 (all four seed pairings; was 0.31) | | | | gen-sft-seed1, ar-rebench-a, judge-fix-a |
| NCM | 2B | large | 0.244 [0.238, 0.251] | | | | 5.2% | 0% | gen-full2b |
| NCM, SFT seed 1 | 2B | large | 0.242 [0.235, 0.248] | | | | 5.8% | 0% | gen2b-sft-seed1 |
| AR, SFT seed 0 / 1 | 2B | large | 0.304 [0.296, 0.313] / 0.302 [0.294, 0.310] (was 0.204 / 0.200) | see seed means | 0.17 [0.16, 0.18] / 0.18 [0.17, 0.19], same-seed NCM (was 0.44 / 0.44) | NCM 0.11 / 0.10, AR 0.30 / 0.30 | 0.9% / 0.9% | 7% / 7% | ar-rebench-b, judge-fix-b |
| mean of 2 seeds each | 2B | large | NCM 0.243, AR 0.303 (was 0.202) | 0.060 [0.055, 0.065] (was -0.041, NCM ahead) | 0.18 (all four seed pairings; was 0.44) | | | | gen-full2b, ar-rebench-b, judge-fix-b |
| AR, first node run | ~10B | node recipe | 0.297 [0.289, 0.305] (was 0.285) | 0.055 [0.049, 0.061] vs NCM 1B large at 12 levels | 0.19 [0.18, 0.20] vs NCM 1B large at 12 levels (was 0.21 vs NCM 1B small) | NCM 0.10, AR 0.28 | 0.8% | 8% | ar-rebench-c, judge-fix-b |

Ablations, change in ROUGE-L against the model named, paired on the same questions. The changes
against an NCM stand. Wherever a row adds a figure "vs the AR" (a gap to the AR seed mean, or a
judge preference against the AR seeds), that figure used the old AR answers: against the corrected
1B AR every NCM row is about 0.043 further behind on ROUGE-L, and the judge figures near 0.31 to
0.35 sit near 0.19 to 0.21 where they have been redone. The loop-guard and sampled-AR rows compare
old AR answers with old AR answers; the loop guards have not been redone, the sampled 1B AR has
(row below).

| ablation | against | change [95%] | source |
|---|---|---|---|
| large-batch SFT recipe (NCM 1B / 600M) | small-batch SFT | +0.021 [+0.018, +0.025] / +0.019 [+0.016, +0.023] | gen-sft-big, gen600-sft-big |
| large-batch SFT recipe (AR 1B / 600M) | small-batch SFT | +0.056 [+0.050, +0.063] / +0.046 [+0.040, +0.052] (was +0.012 / +0.015 on old answers); limit hit 8% / 9% against 20% / 20% | ar-rebench-a, ar-rebench-d |
| stop after 13 / 12 / 11 / 10 levels | 15 levels, NCM 1B small | -0.000 / -0.001 / -0.004 / -0.010 | eval-a |
| stop after 12 levels | 15 levels, NCM 1B large | -0.001 [-0.001, -0.000] | eval-12 |
| best of 16 / 32 candidates by agreement (LCS F1), 12 levels | one sample, NCM 1B large, 12 levels | +0.014 [+0.012, +0.017] / +0.018 [+0.015, +0.021]; judge: best of 32 preferred 0.52 [0.50, 0.53], against the AR unchanged (0.33) | eval-12, judge-mbr |
| true length given to level 0, 12 levels | level 0's guess, NCM 1B large, 12 levels | +0.013 [+0.009, +0.016] | eval-12 |
| region-autoregressive NCM, equal compute | single canvas, NCM 1B small | -0.015 [-0.019, -0.012] | gen-region |
| region-autoregressive NCM, equal answer tokens (5.7x SFT compute, 7x slower answers) | single canvas, NCM 1B large | -0.000 [-0.004, +0.003] | gen-region-eq |
| spare regions padded at every level instead of BLANK (with 40 / 45 / 15 mix) | BLANK, NCM 1B small | -0.010 [-0.014, -0.007] | gen-pad |
| the same, one end point chosen from all regions | BLANK, NCM 1B small | -0.007 [-0.010, -0.004] | pad-map |
| training mix 40 / 45 / 15 up to 8 spare (uniform), BLANK kept | 60 / 25 / 15 up to 3, NCM 1B large | -0.006 [-0.009, -0.003] | gen-mix |
| training mix half level 0's measured errors, half the old mix | 60 / 25 / 15 up to 3, NCM 1B large | -0.006 [-0.008, -0.003]; true length -0.006 [-0.010, -0.003] | gen-mix-l0 |
| end detector cuts after the region it picks, 12 levels | no cut, NCM 1B large, 12 levels | -0.004 [-0.005, -0.003] | end-det |
| 12-level schedule retrained end to end (tokenizer and generator, 1B tokens) | 15 levels stopped at 12, NCM 1B large | -0.003 [-0.006, +0.001]; vs the AR seed mean 0.015 [0.009, 0.021] against 0.013 [0.007, 0.019]; judge vs the ARs 0.31 against 0.32 | gen-12lv, judge-lt |
| second trim at level 4 (spare regions half another answer, half own sketch), 12 levels | no second trim, NCM 1B large, 12 levels | +0.001 [-0.002, +0.004]; the same model with the cut off +0.001 [-0.002, +0.003]; judge vs the ARs 0.32 against 0.32 | gen-trim4, judge-lt |
| causal decoder writes the words from the canvas after 12 / 10 / 8 / 6 / 4 levels (27.9M parameters, 3.2-3.6x slower answers) | parallel decoder, NCM 1B large, 12 levels | -0.001 / -0.006 / -0.016 / -0.024 / -0.033; judge vs the AR seeds 0.29 / 0.28 from level 8 and 0.26 / 0.24 from level 4, against 0.33 / 0.31 | causal-dec, judge-cd |
| rollout SFT, picks from one extra pass, graded on the repairing code, 12 levels | plain SFT, NCM 1B large, 12 levels | +0.012 [+0.009, +0.014]; true length +0.009 [+0.006, +0.012]; doubled words 5.9% to 8.6%; perplexity 49.8 against 46.6; AR seed mean ahead by +0.001 [-0.005, +0.007]; judge vs the AR seeds 0.33 / 0.31 (plain 0.33 / 0.31), vs plain 0.51 [0.50, 0.52] | gen-roll-pr, judge-r2b |
| guidance 1.5 / 2.0 on the pass + repair rollout model, 12 levels (twice the passes) | plain SFT, no guidance, NCM 1B large, 12 levels | +0.020 [+0.017, +0.023] / +0.014 [+0.011, +0.018]; over the rollout model alone +0.008 [+0.005, +0.011] / +0.003 [+0.000, +0.005]; doubled words 8.9% / 9.9%, length 1.14x / 1.17x; perplexity 45.1 / 47.0 against 46.6; NCM ahead of the AR seed mean by 0.007 [0.001, 0.013] / 0.002 [-0.004, +0.008]; judge (2.0) vs AR seed 0 0.35, vs plain 0.53 | judge-r2b |
| rollout SFT, picks from one extra pass, graded on the true code, 12 levels | plain SFT, NCM 1B large, 12 levels | +0.005 [+0.003, +0.008]; true length +0.005 [+0.002, +0.008]; doubled words 5.9% to 9.6%; perplexity 53.4 against 46.6; behind the repairing-code run by 0.006 [0.004, 0.009]; AR seed mean ahead by +0.007 [+0.001, +0.013] | gen-roll-pt |
| rollout SFT, picks from full generation, graded on the repairing code, 12 levels | plain SFT, NCM 1B large, 12 levels | -0.039 [-0.042, -0.035]; doubled words 31.5%; perplexity 103 | gen-roll-gr |
| rollout SFT, picks from full generation, graded on the true code, 12 levels | plain SFT, NCM 1B large, 12 levels | -0.046 [-0.050, -0.043]; true length -0.051 [-0.055, -0.048]; doubled words 36.5%; perplexity 97.9 | gen-roll-gt |
| question hidden on 10% of SFT examples (trains the no-question pass guidance uses), 12 levels, without / with guidance 1.5 | plain SFT, NCM 1B large, 12 levels, without / with guidance 1.5 | -0.000 [-0.003, +0.002] / -0.002 [-0.004, +0.000]; guidance adds +0.010 here against +0.012 on plain; doubled words 5.7% / 6.3% against 5.9% / 6.7%; perplexity 46.7 / 40.3 against 46.6 / 39.6; judge guided vs plain guided 0.50 [0.49, 0.51], vs the AR 0.21 guided, 0.20 not (plain 0.19) | gen-empty |
| placement-tolerant word loss at levels 5 to 8 (weight 10, code loss there at a quarter), full SFT, 12 levels | plain SFT, NCM 1B large, 12 levels | +0.002 [-0.001, +0.005]; doubled words 5.9% to 4.7%; perplexity 46.6 to 37.5; judge 0.46 [0.44, 0.47] vs plain (wins 16%, loses 25%), 0.17 vs the AR (plain 0.19); true first 4 levels 0.477 against 0.495 | gen-words |
| the same word loss for 120 extra steps on the finished plain model, 12 levels | the finished plain model with 120 plain steps | +0.009 [+0.008, +0.011]; doubled words 6.0% to 5.2%; perplexity 45.5 to 34.5; judge 0.53 [0.51, 0.54] vs its control (wins 19%, loses 13%); vs the AR 0.20 [0.19, 0.21] against the control's 0.19 (wins 4.4% and 4.5%) | wl-pulse5, wl-judge |
| SFT on the 1B AR's answers in place of the dataset's (sequence-level distillation; teacher AR seed 1, greedy; dataset answer kept where the teacher hit the limit, 7%), 12 levels | plain SFT, NCM 1B large, 12 levels | +0.014 [+0.011, +0.018]; true length +0.012 [+0.008, +0.016]; precision 0.250 to 0.292, recall unchanged; doubled words 5.9% to 4.7%; perplexity 26.2 against 46.6; 0.041 [0.036, 0.046] behind the teacher; judge 0.54 [0.53, 0.55] vs plain, 0.23 / 0.22 vs the AR seeds (plain 0.19) | gen-kd, judge-kd |
| guidance 1.5 / 2.0 on the distilled model, 12 levels (twice the passes) | distilled model, no guidance | +0.010 [+0.008, +0.013] / +0.011 [+0.008, +0.014]; recall 0.258 to 0.276 / 0.284; doubled words 4.7% to 5.4% / 5.7%; perplexity 24.4 / 25.3 against 26.2; judge (1.5) 0.51 vs unguided, 0.23 vs the teacher AR (unguided 0.23) | gen-kd-cfg |
| SFT loss with every code counting equally, 12 levels (pretraining unchanged: every level equal) | plain SFT (every level equal), NCM 1B large, 12 levels | -0.043 [-0.047, -0.039]; precision / recall 0.210 / 0.216; doubled words 5.9% to 6.8%; perplexity 53.0 against 46.6 | gen-loss-code |
| guidance 1.5 / 2.0 at inference, 12 levels (twice the passes) | no guidance, NCM 1B large, 12 levels | +0.011 [+0.009, +0.014] / +0.013 [+0.010, +0.015]; doubled words 5.9% to 6.7% / 7.1%, length 1.07x to 1.13x / 1.15x; perplexity 39.6 / 37.7 against 46.6; judge (2.0) vs the AR seeds 0.34 / 0.33 against 0.33 / 0.31, vs plain 0.53 | yardstick, yardstick2 |
| running average of the weights during SFT, decay 0.99 / 0.995 | last weights of the same run (identical to gen-sft-big), 12 levels | +0.000 [-0.002, +0.003] / -0.001 [-0.003, +0.001]; perplexity 45.8 / 46.1 against 46.6 | gen-ema |
| SFT corruption sliding 0.65 to 0.10 | 0.65 to 0.35, NCM 1B large, 12 levels | -0.000 [-0.002, +0.002]; perplexity 48.0 against 46.6 | gen-corr-low |
| SFT corruption at one random rate per example (0 to 1), level 1 clean | 0.65 to 0.35, NCM 1B large, 12 levels | -0.010 [-0.012, -0.007]; perplexity 65.0 against 46.6 | gen-corr-rand |
| AR sampled at temperature 0.6, top-p 0.9 (1B seed 0 / 1, 600M seed 0 / 1) | greedy, same model | -0.002 [-0.007, +0.004] / -0.002 [-0.008, +0.003] / -0.003 [-0.008, +0.002] / -0.005 [-0.010, +0.001]; hits the limit 10-14% against 17-20% (old answers, start token hidden). Redone 2026-12-02, 1B seed 0 / 1 only: -0.005 [-0.010, -0.001] / -0.003 [-0.008, +0.002]; hits the limit 4% / 3% against 8% / 7% | yardstick, ar-rebench-e |
| true length given to level 0 (200 questions) | level 0's guess, NCM 1B small | +0.006 overall, +0.05 on one-region answers | len-oracle |
| AR loop guard: repetition penalty 1.1 / 1.2 / 4-gram block (AR 1B seed 0) | no guard | -0.002 [-0.006, +0.003] / -0.031 [-0.036, -0.025] / -0.013 [-0.018, -0.009] | ar-guard |
| AR loop guard: repetition penalty 1.1 / 1.2 / 4-gram block (AR 600M seed 0) | no guard | +0.001 [-0.003, +0.006] / -0.027 [-0.032, -0.021] / -0.012 [-0.016, -0.007] | ar-guard |
| frequency + adjacency penalties / soft decisions (500 questions) | plain decoding, NCM 1B small | -0.008 [-0.009, -0.006] (doubled words 6.2% to 3.1%) / -0.071 [-0.077, -0.065] | decode-fix |
| two-step full-resolution levels on random halves (every other / Mean-Field first half) | one-step, NCM 1B large | -0.009 [-0.012, -0.006] / -0.009 [-0.012, -0.006] | gen-2step-mf |

Speed (random weights, bf16, both compiled, L40S; `speed-levels`): NCM over AR at batch 1 is
17.7x (15 levels) and 21.5x (12 levels) on 512-token answers; at batch 64 it is 1.5x and 2.2x.
Rebuilt on 2026-12-08 with short answers, larger batches and real questions: see "Speed,
rebuilt" under "Phase 1 results".
Compute per answer token: NCM 6.9x the AR's FLOPs at 15 levels, 4.4x at 12. Tokenizer ceiling:
the 15-level tokenizer rebuilds 99.93% of answer tokens (ROUGE-L 0.998 against the original);
decoded from 12 levels, 99.45% (0.990).

Disclosed gaps, to print next to the table: two SFT seeds per large-batch model, small-batch
models one; pretraining was run once per model;
NCM has 170.1M parameters to the AR's 135M; NCM also needs its tokenizer (93.6M parameters, 602M
tokens of training, not counted against the AR), which stopped at 18,360 of 30,000 steps; both
models saw the same pretraining text and SFT data; the AR's ceiling model had about 10B tokens and
a different run; the judge is one 7B model with a first-position lean of 0.15-0.24, averaged over
both orders; the AR's looping answers are scored as written.

## Where things stood on 2026-11-16

The first full run (8x B300, 2026-11-02) trained both models, and the AR baseline is fine. NCM is
not: its answers are word salad. Two causes were found by testing each stage on its own.

1. The tokenizer is lossy. Encoding real answers and decoding them straight back recovers only
   75-78% of tokens (the NCM paper reports 99.95%). Content words collapse onto a few frequent ones.
2. The generator cannot fill in fine levels. Given the true coarse codes it still gets only 31-38%
   of tokens right at the finest level, with runs like "that that that". The schedule 1-2-8-32
   makes each level expand every code into 4 positions guessed independently.

Fixing the tokenizer comes first: it caps everything downstream, and its schedule decides the
generator's jumps too. Rerunning SFT or pretraining on the current tokenizer would not help.

## Tokenizer experiments so far (one L40S, 32k-token batches, lr 2e-4)

| Run | Change | Full-depth exact tokens |
|---|---|---|
| baseline, 30k steps (~1B tokens) | 15x longer training | 75.4%, flat from step 3,000 |
| v1 | schedule 1-2-4-8-16-32 | 73.9% |
| v2 | schedule 1-2-4-8-16-32-32 | 80.7% |
| v3 | 16,384-entry codebooks | 84.0% at step 2,000, falling to 80.2% at 8,000 |
| tok-fix A | norm + untied output + EMA decay 0.95 | 74.0% at 2,000, rising to 76.3% at 8,000 |
| tok-fix A+B | A plus the level filter | 74.8% at 2,000, rising to 76.9% at 8,000 |
| tok-cap2 a | A+B, schedule 1-2-8-32-32 | 88.9 / 92.2 / 93.1 / 93.3% at 2k/4k/6k/8k, commitment 0.42 |
| tok-cap2 b | A+B, 16,384-entry codebooks | 87.7 / 88.2 / 88.5 / 88.5%, commitment 0.50 |
| tok-levels c | A+B, 1-2-4-8-16-16-32-32-32-32, 8,192 entries | 96.7 / 98.2 / 98.8 / 99.0%, commitment 0.31 |
| tok-levels b | same schedule, 4,096 entries | 95.5 / 98.2 / 98.9 / 99.0%, commitment 0.33 |
| tok-levels a | A+B, 1-2-4-8-16-32-32 | 89.3 / 92.4 / 93.2 / 93.5%, commitment 0.44 |
| tok-levels d | A+B, 16 levels (1-2-4-8-8-16-16-16 then 8x 32), 8,192 entries | 99.16 / 99.61 / 99.71 / 99.72%, commitment 0.21 |
| tok-cap2 c | A+B, 1-2-8-32-32, 16,384 entries | 95.7 / 96.2 / 96.3 / 96.1%, commitment 0.36 |
| tok-cap2 d | A+B unchanged, 30,000 steps | 77.6% at 8,000, 78.8% at 20,000, 78.9% at 30,000 (flat from 22,000), commitment 0.58 |
| tok-full a | A+B, 1-2-8 then 4x 32 (7 levels) | 95.26 / 97.79 / 98.45 / 98.63%, commitment 0.31 |
| tok-full b | A+B, 1-2-8 then 6x 32 (9 levels) | 97.50 / 98.75 / 99.16 / 99.19%, commitment 0.26 |
| tok-full c | A+B, 1-2-8 then 8x 32 (11 levels) | 98.84 / 99.31 / 99.45 / 99.48%, commitment 0.23 |
| tok-full d | A+B, 16 levels, 4,096 entries | 98.84 / 99.53 / 99.64 / 99.65%, commitment 0.19 |
| tok-long2 | 16 levels, 8,192 entries, 30,000 steps | 99.49% at 3,000, 99.73 at 6,000, 99.79 at 15,000, 99.83 at 30,000, commitment 0.25 |
| tok-deep a | A+B, 20 levels (twelve 32s), 4,096 entries | 99.56 / 99.78 / 99.84 / 99.83%, commitment 0.20 |
| tok-deep b | A+B, 16 levels, 4,096 entries, codebook decay 0.99 | 99.28 / 99.70 / 99.77 / 99.78%, commitment 0.28 |
| tok-deep c | A+B, 16 levels, 16,384 entries | 99.55 / 99.74 / 99.78 / 99.76%, commitment 0.21 |
| tok-restart a | A+B, 16 levels, 4,096 entries, restarts off | 98.92 / 99.51 / 99.59 / 99.58%, commitment 0.25 |
| tok-restart b | A+B, 10 levels, 4,096 entries, restarts off | 95.98 / 98.45 / 98.98 / 99.06%, commitment 0.34 |
| tok-lr c | A+B, 20 levels, 4,096 entries, decay 0.99 | 99.71 / 99.85 / 99.88 / 99.88%, commitment 0.20 |
| tok-lr a | A+B, 16 levels, 4,096 entries, lr 4e-4 | 99.54 / 99.74 / 99.76 / 99.77%, commitment 0.25 |
| tok-lr b | A+B, 16 levels, 4,096 entries, lr 1e-4 | 97.02 / 98.80 / 99.12 / 99.18%, commitment 0.25 |
| tok-11 | A+B, 11 levels (1-2-8 then eight 32s), 4,096 entries, decay 0.99, 30,000 steps | 99.71% at 3,000, 99.81 at 6,000, 99.89 at 15,000, 99.90 at 30,000, commitment 0.18 |
| tok-9 | A+B, 9 levels (1-2-8 then six 32s), 4,096 entries, decay 0.99, 30,000 steps | 99.44% at 3,000, 99.75 at 6,000, 99.87 at 15,000, 99.88 at 30,000 (flat from 21,000), commitment 0.22 |
| tok-curve-a 8lv | A+B, 8 levels (1-2-8 then five 32s), 4,096 entries, decay 0.99, 30,000 steps | 99.68% at 6,000, 99.82 at 12,000, 99.86 at 30,000, 88% of sequences exact |
| tok-curve-a 6lv | A+B, 6 levels (1-2-8 then three 32s), same recipe | 99.14% at 6,000, 99.46 at 12,000, 99.55 at 30,000, 67% of sequences exact |

More training does not help, more capacity helps far less than it should, and accuracy can fall as
training goes on. In the long run the commitment loss (distance between the encoder's vectors and
their codes) climbed from 0.00 to 1.78: the vectors and the codebooks drift apart.

Reading the authors' model code (`models/quant.py`, `models/vqvae.py`) showed why. They normalize
the vectors before quantizing with no learnable scale, and use a separate output layer. We had no
normalization and tied the output layer to the same embedding table the codebooks must match, which
rewards growing those vectors. They also pass each level through a small conv after upsampling.

Commit `0f0e517` adds these as tokenizer options, off by default so old checkpoints still load:
`--prequant-norm`, `--untie-output`, `--level-filter` (kept inside each 32-token region so regions
stay independent, which BLANK trimming needs) and `--ema-decay`.

The fixes (job `tok-fix`, 2026-11-16) cured the drift but not the ceiling: the commitment loss
stays flat near 0.6, accuracy keeps rising instead of stalling or falling, and end-of-answer
accuracy is 99%. Full-depth accuracy is still only 77%, and it was still rising at step 8,000. The
level filter adds 0.6 points at full depth and 3.5 at the 8-codes level. Use A+B as the base recipe:
`--prequant-norm --untie-output --ema-decay 0.95 --level-filter`.

## Morning summary (2026-11-16, 07:20 Central)

The tokenizer went from 76.9% to 99.83% exact tokens overnight, and from 1.4% to 85% of whole
512-token answers reproduced exactly. The change that did it is more levels at full resolution:
our four-level design spent 1.3 codes per token, the NCM authors spend 4 to 11.

Full-depth accuracy at 8,000 steps on the A+B recipe, by schedule (codes per region in brackets):

| Schedule | Levels | Full-res levels | 4,096 entries | 8,192 or 16,384 |
|---|---|---|---|---|
| 1-2-8-32 | 4 | 1 | 76.9% | 88.5% (16k) |
| 1-2-8-32-32 | 5 | 2 | 93.3% | 96.1% (16k) |
| 1-2-4-8-16-32-32 | 7 | 2 | 93.5% | |
| 1-2-8 + 4x 32 | 7 | 4 | 98.63% | |
| 1-2-4-8-16-16 + 4x 32 | 10 | 4 | 99.0% | 99.0% (8k) |
| 1-2-8 + 6x 32 | 9 | 6 | 99.19% | |
| 1-2-8 + 8x 32 | 11 | 8 | 99.48% | |
| 1-2-4-8-8-16-16-16 + 8x 32 | 16 | 8 | 99.65% | 99.72% (8k); 99.83% at 30,000 steps |

What it says:
- Full-resolution levels are the lever. Codebook size matters only when levels are few, and the
  gentle middle levels add 0.2 to 0.4 points for three to five extra generator passes.
- Training length is not the lever. The base recipe stops at 78.9% after 30,000 steps; the
  16-level one creeps from 99.72% to 99.83%.
- The fixes hold: commitment stays flat in every run and no run decays.

Where the last 0.17% is (CPU error analysis of the 30,000-step tokenizer on the 1.5M-token
validation set, 2,464 wrong positions): all of it is rare vocabulary. Tokens seen more than 1,000
times in validation are never wrong; tokens seen 20 times or fewer are 12% of positions and 87% of
the errors. 812 token types are wrong every single time they occur and account for 89% of all
errors, usually decoded as another rare token. Errors are spread evenly across positions in a
region and across answer lengths, and 83% of sequences have none. So the gap to the paper's
99.95% is the vocabulary tail, which more training tokens would likely fix (we train on 1B
positions, the paper's OpenWebText model on about 65B), not something more levels will close.

Decided by the owner (2026-11-16): the generator is built on 9 levels, `1,2,8` then six 32s
(first choice was 11; changed to 9 after the speed numbers), with codebook decay 0.99, and NCM
must still be faster than AR. Both decoders are to be optimized before the speedup is quoted. Code corruption slides evenly from
65% to 35% across the ten input levels; sampling temperature is 1.0 / 0.8 / 0.5 for the three
coarse levels and 0 for the eight full-resolution ones (`default_corruption`,
`default_temperatures`). DESIGN.md still describes the 4-level design and needs the owner's words.

The speed risk: eleven levels process about 4,272 positions per 512-token answer against AR's
512, roughly 8 times the arithmetic (the 4-level design was 1.3 times). Job `tok-11` measures it:
the old trained NCM against the trained AR on 200 validation questions (`scripts/benchmark.py`,
models from `runs/node-run-1`), then untrained NCM at 4, 7, 9, 11 and 16 levels against AR at
batch 1, 8 and 32 (`scripts/benchmark_speed.py`), then the 11-level tokenizer for 30,000 steps.
It also rebuilds the SFT data into `data/generator/sft` in S3.

Speed results (job `tok-11`, one L40S, 2026-11-16; both models plain PyTorch, AR through
`generate()` with its key/value cache, about 20 ms per token):

- Old trained models, 200 validation questions, one answer at a time: NCM (4 levels) 0.136 s per
  answer in 5.1 passes, AR 5.25 s in 227 passes: 39 times faster on average. By reference length:
  2.6x for one-region answers, about 25x for 2 to 7 regions, about 50x for 8 or more. NCM's
  answers are still word salad (ROUGE-L 0.158 against 0.287), so only the timing counts.
- Untrained models, fixed answer lengths, seconds for the whole batch in fp32 (AR over NCM):

| Levels | 64 tokens, batch 1 | 256, batch 1 | 512, batch 1 | 512, batch 8 | 512, batch 32 |
|---|---|---|---|---|---|
| 4 | 11x | 44x | 88x | 70x | 33x |
| 7 | 7.0x | 28x | 56x | 35x | 12x |
| 9 | 5.4x | 21x | 43x | 26x | 8.0x |
| 11 | 4.3x | 17x | 36x | 21x | 6.1x |
| 16 | 3.2x | 13x | 26x | 16x | 5.0x |

  NCM costs about 27 ms per pass at batch 1 whatever the length (0.12 s at 4 levels, 0.24 s at
  9, 0.29 s at 11); AR takes 1.3 s, 5.2 s and 10.3 s for 64, 256 and 512 tokens at any batch up
  to 32. Under bf16 autocast NCM holds its batch-1 time up to batch 8 and 11 levels is 18x at
  512 tokens, batch 32. The 4-level untrained time (0.117 s) matches the trained one (0.136 s
  with level 0 and MORE), so shape-only timing is a fair stand-in.
- Reading: every level costs speed in proportion, 11 levels keeps about 40% of the 4-level
  speedup, and NCM stays several times faster than AR in every cell measured. Not measured:
  batches above 32, where NCM's 8-times-larger arithmetic should close the gap further, and an
  optimized AR decoder (compiled, static cache), which would lower every ratio.

Compiled speed, first pass (job `tok-curve-a`, one L40S, 15:45 Central; `--compile default`):
AR compiled with a static cache takes 0.50 / 2.0 / 4.0 s for 64 / 256 / 512 tokens at batch 1,
2.6 times faster than uncompiled. The 4-level NCM takes 0.061 s (1.9 times faster than
uncompiled). The 9-level NCM row is NOT a fair measurement: torch stopped recompiling after 8
shapes and the 9-level model ran uncompiled (0.235 s, unchanged), so compiled AR was compared
with uncompiled NCM. As measured that is 2.1x / 8.5x / 17x at 64 / 256 / 512 tokens, batch 1,
and 5.0x at 512 tokens, batch 32; treat these as a floor. Fixed in `031ef6f` (recompile limit
raised; the reduce-overhead mode crashed and was dropped). The rerun is the first step of
`tok-curve-b`.

Compiled speed, corrected (job `tok-curve-b`, one L40S, 20:31 Central, both models compiled, no
recompile warning in the job log, full precision). Seconds per answer, and how many times faster
NCM is than AR:

| Answer | AR | 4-level NCM | 9-level NCM |
|---|---|---|---|
| 64 tokens, batch 1 | 0.49 | 0.057 (8.6x) | 0.118 (4.1x) |
| 256 tokens, batch 1 | 1.99 | 0.058 (34x) | 0.119 (17x) |
| 512 tokens, batch 1 | 3.96 | 0.059 (68x) | 0.121 (33x) |
| 64 tokens, batch 32 | 0.86 | 0.074 (12x) | 0.19 (4.5x) |
| 256 tokens, batch 32 | 3.41 | 0.16 (21x) | 0.60 (5.7x) |
| 512 tokens, batch 32 | 6.83 | 0.30 (23x) | 1.20 (5.7x) |

In words: against a properly optimized AR decoder the 9-level NCM still writes a one-off 512-token
answer 33 times faster and a short 64-token answer 4 times faster. Compiling halves the cost of an
NCM pass (about 12 ms, was 27), so going from 4 to 9 levels costs a factor of two, as before. In
batches of 32 the lead shrinks to about 5.7x at 9 levels, because AR batches well and NCM's
full-resolution levels do not. Random weights and fixed lengths: this is latency only, not quality.

Same benchmark under bf16 (21:01 Central, the precision both models train in). Batch 1 is
unchanged (9 levels: 4.2x / 17x / 34x at 64 / 256 / 512 tokens; 4 levels: 8.5x / 34x / 67x).
Batch 32 improves a lot for NCM: 9 levels take 0.15 / 0.22 / 0.40 s against AR's 0.60 / 2.30 /
4.75 s, so 4.1x / 10x / 12x (4 levels: 8.4x / 27x / 39x). In words: at half precision the wide
full-resolution passes stop being the bottleneck, and the batch-32 lead for long answers doubles
from about 6x to about 12x. Quote the bf16 table when both models are served in bf16.

Added at 09:25 Central: `tok-deep` finished (exit 0, instance terminated). Twenty levels reach
in 8,000 steps the 99.83% that sixteen needed 30,000 for, then flatten at the same value, which
fits the rare-vocabulary ceiling. The authors' codebook decay of 0.99 is worth 0.13 points at
sixteen levels (99.78 against 99.65 with 0.95) at no cost in generator passes, with more of the
codebook in use (82% of fine-level entries against about 55%). A 16,384-entry codebook is worth
about the same (99.76) but uses only 44% of its entries.

Added at 10:25 Central: `tok-restart` finished (exit 0, instance terminated). Dead-code restarts
make no clear difference to reconstruction: 99.58% without against 99.65% with at 16 levels, and
99.06% without against 99.0% with at 10. Both gaps are within what a single run can show (there
is no seed option, so every number here is one run). Whether restarts hurt generation, as the
NCM author reports, needs a generator and is untested.

Added at 12:25 Central: `tok-lr` finished (exit 0, instance terminated). Decay 0.99 and depth
stack: 20 levels with 0.99 reach 99.88%, the best so far (89% of whole sequences exact). Learning
rate matters in one direction: 4e-4 gives 99.77% at 16 levels against 99.65% at 2e-4, and 1e-4
only 99.18%, so 2e-4 was slightly low and a 4e-4 run of the chosen schedule is worth one try.

Added at 14:25 Central: `tok-11` finished (exit 0, instance terminated). The 11-level tokenizer
ends at 99.90% exact tokens with 91% of whole 512-token sequences exact, the best of the search
and 0.05 points from the paper's 99.95%. It is at `runs/tok-11/tokenizer-11lv/tokenizer.pt`.

Running (p5.4xlarge tried first on every launch; none has had capacity):
- `tok-9` finished at 14:32 (exit 0, instance terminated): 99.88% with 90% of sequences exact,
  0.02 points below 11 levels for about 20% less time per answer. This is the tokenizer the
  generator will use: `runs/tok-9/tokenizer-9lv/tokenizer.pt`.

Small generator result (job `gen-small`, finished 16:20 Central, exit 0; 8 layers, 78M
parameters, 98M pretraining tokens then 1,500 SFT steps, on the 9-level tokenizer):

- The answers are still not readable. 53% of the words in 20 sampled answers repeat the word
  before them (AR 1.6%, references 2.4%), typically in runs of four: "you you you you", "on on on
  on". Four is the expansion from 8 to 32 positions per region.
- Sampling is not the cure. With every level sampled at temperature 1.0 the repeats fall to 1%
  (references 1.5%), but token overlap with the reference halves (1-gram F1 21% to 10%, 2-gram
  below 1%): repeated words become unrelated words.
- Where the text is lost (CPU diagnostic, 40 validation answers, padding counted): give the
  generator the true codes for the first k levels and let it finish.

| True levels given | Generator finishes | Tokenizer alone on those levels |
|---|---|---|
| 0 | 8.9% tokens exact | |
| 3 (the coarse levels) | 26.4% | 36.2% |
| 4 (first full-resolution level) | 82.8% | 83.5% |
| 5 | 93.2% | 94.8% |
| 7 | 99.0% | 99.9% |

  Token identity is decided at the first full-resolution level (36% to 84% in the tokenizer),
  and the generator cannot make that step: from perfect coarse codes it reaches 26%, worse than
  decoding the coarse codes alone. Its later levels add nothing either (82.8 against 83.5). This
  is the same failure the first run showed (31-38% from true coarse codes), now with a tokenizer
  that is not the cause. Teacher-forced code accuracy by level after SFT: 14 / 14 / 15 / 40 / 62
  / 49 / 37 / 30 / 28%.
- What it does not settle: this generator is small and saw little text, so a 30-layer model on
  far more tokens would do better at that step. But the step asks for 32 tokens to be chosen in
  parallel from 8 codes, and the later levels are small residual corrections that cannot re-decide
  a token, so more capacity may not be enough. The NCM authors avoid this with many gradual
  levels (their OpenWebText schedule grows by a few positions per level).

Gentle schedule, first result (job `gen-gentle`, 10-level variant, 18:20 Central; same small
generator on the 10-level tokenizer 1-2-4-8-16-16 then four 32s): no better. 56% of sampled words
repeat the word before (9 levels: 53%), now in runs of 8 to 16 ("eyes eyes eyes ..."). The
true-codes diagnostic shows the same shape: given the first four true levels the generator ends
at 19.5% of tokens exact where the tokenizer alone gives 33.8%, given five 58.0% against 60.8%.
At no level does the generator add to what it was handed. So smaller steps alone are not the
fix at this model size, and the earlier reading (the 8-to-32 step is the problem) was too narrow.

What the two runs have in common: repeat runs as long as the copy-expansion factor. Copy-expansion
hands every position under one parent code the same input vector, and only rotary positions tell
them apart. Next test (`gen-slot`, queued): the 9-level generator with a learned vector per slot
in the region added to its inputs (`--slot-sticker`, off by default, commit `262636c`), 6,000
steps to match `gen-small`; then the plain 9-level generator for 18,000 steps to see whether
repeats fall with training alone. The slot sticker is an ablation, not a design change, until the
owner adopts it.

Slot sticker result (`gen-slot`, first variant, 19:52 Central): no help. 60% of sampled words
repeat the word before (plain: 53%), teacher-forced accuracy by level is unchanged (15 / 14 / 15
/ 40 / 63 / 50 / 38 / 32 / 29%). So the repeats are not caused by positions receiving identical
inputs; that hypothesis is wrong.

What is left, and it fits all four small runs: positions inside a level are chosen independently.
Given the coarse codes the model knows a word such as "you" belongs somewhere in a group of four
positions but not exactly where, so each position separately picks it. Sampling swaps the
repeats for unrelated words, which is the same uncertainty showing differently. This is the
standard weakness of writing many tokens in parallel, and it bites wherever one level adds a lot
of information at once: in the 9-level tokenizer the first full-resolution level takes decodable
tokens from 36% to 84% in one step. The later levels cannot repair it because they are small
residual corrections. Every schedule we can express has this shape, since copy-expansion inside a
32-token region only allows 1, 2, 4, 8, 16 or 32 positions, so each step doubles or quadruples.
The authors' schedules grow a few positions at a time (1, 4, 9, 16, ... up to 1,024), which our
shrink and expand cannot do.

Still running: the plain 9-level generator for 18,000 steps (`gen-slot`, second variant), to see
whether repeats fall with three times the training. The first run's 30-layer generator on about
five times more text had the same symptom ("that that that"), so scale alone is not expected to
cure it.

Options for the owner, none started:
1. Finer steps. Replace average-and-copy with interpolation kept inside each region (already on
   the DESIGN.md ablation list as "paper's smoothing (kept within regions)"), which allows
   schedules such as 1-2-3-4-6-8-12-16-24-32 where no level adds much. Needs new tokenizer and
   generator code and a tokenizer retrain. More levels, so slower per answer, though the early
   levels are small.
2. Full-resolution passes that can re-decide words after seeing their neighbours' picks
   (mask-predict style). A new mechanism, not in the design.
3. Scale only: train the full 30-layer generator on far more text and see. Needs H100s.

A caution on the true-codes table: exact-token scores from a generative model are low by nature
(AR also predicts well under half of next tokens), so the repeated-word rate and how the samples
read are the better signals.

### Bug found 2026-11-16, 21:40 Central: training and generation fed the generator different canvases

`smolncm/generator/teacher.py` built the input canvas from plain copies of the codes. Generation
rebuilds it with `canvas_from_ids`, which also applies the tokenizer's level filter, and the filter
is what the codes were computed against. Every generator trained on a level-filter tokenizer
(`gen-small`, `gen-gentle`, `gen-slot`) therefore met inputs at inference it had never seen.
Measured on the 9-level `gen-small` generator with true codes (24 validation answers, CPU): the
two canvases differ by 34 to 91% of their size, and code accuracy falls from training-style to
inference-style canvas at every level:

| Level | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| training-style canvas | 9.8 | 12.2 | 37.0 | 62.2 | 49.0 | 38.1 | 29.4 | 26.8 |
| inference-style canvas | 5.5 | 9.9 | 15.4 | 49.5 | 36.3 | 31.4 | 24.7 | 21.4 |

The worst hit is level 4, the 8-to-32 step blamed for the repeated words (37% to 15%). So the
repetition numbers above (53 / 56 / 60%) and the true-codes table are confounded, and the
"independent parallel choices" explanation is unproven. The first run's 4-level generator had no
level filter and also repeated, so the bug is not the whole story. Fixed in `5d8d93e` with a test
that training canvases equal generation's.

Owner decision (21:35 Central): go ahead with option 1; scaling up training can also be tried if
an H100 turns up.

Option 1 is implemented in `c024a4e`: `--interpolate` makes the tokenizer shrink by area
averaging and expand by linear interpolation inside each region, so schedule entries need not
divide 32. Design choices made here, for the owner to confirm: linear expansion applies at every
level when the flag is on (the authors' way), not only at the new in-between levels; at a region's
edge it repeats the edge position rather than blend into the next region; rotary positions stay
at the middle of the tokens a position covers.

Queued at 21:50 Central (each launch tries p5.4xlarge first, both L40S slots were busy):
- `gen-fix` (3-hour cap, about $5.60 at most): the plain 9-level small generator, 6,000 steps,
  identical to `gen-small` except for the fix. Compare repeated words with 53%.
- `tok-interp` (5-hour cap, about $9.30 at most), starts trying once `gen-fix` has launched:
  final recipe plus `--interpolate`, 30,000 steps each. `fine-15lv` =
  1-2-3-4-6-8-12-16-24-32-32-32-32-32-32 (the fine ramp, then the same six full-resolution levels
  as the 9-level tokenizer, since those carry reconstruction); `same-9lv` = the 9-level schedule
  with interpolation, to separate "linear instead of copy" from "finer steps".
- `gen-slot plain-18k` keeps running; it has the bug, so only its training-style accuracy at
  three times the training is usable, not its samples.

`gen-slot plain-18k` finished at 22:29 Central (exit 0, instance terminated): the plain 9-level
generator with three times the pretraining (18,000 steps, about 295M tokens), trained with the
canvas bug. Code accuracy by level on training-style canvases after SFT: 16 / 15 / 17 / 42 / 67 /
57 / 45 / 37 / 33% (6,000 steps: about 15 / 14 / 15 / 40 / 63 / 50 / 38 / 32 / 29%). In words:
three times the training buys 2 to 7 points per level, most at the full-resolution levels, so the
small generator is not saturated but scale alone moves slowly. Its samples still repeat (about
45% of words by a quick recount, against 53%), but they were generated on the mismatched canvas,
so that number says little.

`tok-curve-b` 7-level tokenizer (1-2-8-32-32-32-32, final recipe, 30,000 steps, done about
22:50 Central): 99.78% of tokens exact, 82% of whole sequences exact. The curve is now 5 levels
pending / 6 levels 99.55% (67%) / 7 levels 99.78% (82%) / 8 levels 99.86% (88%) / 9 levels
99.88% (90%) / 11 levels 99.90% (91%): each level past 8 buys almost nothing, 7 costs a visible
share of fully exact answers.

`tok-curve-b` finished at 23:51 Central (exit 0, instance terminated). 5-level tokenizer
(1-2-8-32-32, final recipe, 30,000 steps): 96.3% of tokens exact, 18% of whole sequences exact.
Full curve on the final recipe, tokens exact (whole sequences exact): 5 levels 96.3% (18%), 6
levels 99.55% (67%), 7 levels 99.78% (82%), 8 levels 99.86% (88%), 9 levels 99.88% (90%), 11
levels 99.90% (91%). In words: with two full-resolution levels about one token in 27 is wrong and
most answers have an error somewhere; the third full-resolution level removes nearly all of
that, and returns shrink quickly after the fifth (8 levels).

`gen-fix` started at 23:24 Central on an L40S. `tok-interp` had no capacity at 00:27 (no
g6e.xlarge or p5.4xlarge in any zone); its loop keeps trying.

### Fixed-canvas rerun (`gen-fix`, finished 00:29 Central 2026-11-17, exit 0): the bug was not the main cause

Same small 9-level generator as `gen-small`, only the canvas fix changed. Repeated words in 20
sampled answers: 42% against 47% before the fix (one counter for both; the earlier 53% used a
different count; AR 0.1% on this counter). Teacher-forced accuracy by level is unchanged (15 / 14
/ 14 / 39 / 62 / 51 / 38 / 30 / 27%). The answers are still unreadable ("students students
students students and and and and").

True-codes diagnostic on the fixed model (40 validation answers, CPU, padding counted): given k
true levels, the generator finishes and the tokenizer decodes.

| true levels given | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| tokens exact, generator finishes | 9.0 | 11.4 | 13.7 | 35.1 | 83.2 | 93.6 | 96.4 |
| tokens exact, tokenizer alone on k levels | - | 13.7 | 16.1 | 36.2 | 83.5 | 94.8 | 98.8 |
| adjacent repeated tokens | 87 | 82 | 76 | 50 | 7 | 7 | 7 |

In words: with the fix the generator's fine levels no longer make things worse (35.1 against 36.2
from three true levels; it was 26.4 with the bug), but they add nothing either. Everything is
lost at level 4, the first full-resolution level (8 to 32 positions per region). Decoding a
canvas that stops at level 3 gives the same word four times per block by construction, and the
generator's level 4 does not break that tie: its four positions under one parent see the same
input and each greedily picks the same most likely code. Give it the true level 4 and repeats
fall to 7% and 83% of tokens are right.

Owner decisions (00:35 Central): stay on the 9-level tokenizer; push on the generator side
overnight with autonomous experiments, as the night before.

Overnight plan (each launch tries p5.4xlarge first; small runs are about 70 minutes, about $2.30
each on an L40S; stop and summarise if the night passes about $40):
1. `gen-corr` (queued 00:42, 3-hour cap): corrective targets (`--corrective-targets`, commit
   `5314d50`, off by default). Later levels are graded on the code that best repairs the canvas
   they were given instead of the true code, which in a residual sum cannot undo an earlier
   mistake. This departs from the design note "the target should stay the true code", so it is
   an ablation for the owner to accept or drop. Read it two ways: default temperatures, and
   level 4 sampled (to break the tie) with later levels greedy (to repair).
2. `tok-interp` (running since 00:30, 5-hour cap), then `gen-interp` on the 15-level
   interpolating tokenizer: no level grows resolution by more than 1.5 times.
3. Whichever of 1 and 2 cuts repeats most gets combined with the other and with three times the
   training (18,000 steps).
4. If neither moves repeats by more than a few points, stop launching: the remaining idea
   (re-deciding positions inside a level after seeing neighbours' picks) is a new mechanism and
   waits for the owner.

Overnight results, 2026-11-17:

- `gen-corr` (corrective targets, 6,000 steps, finished 02:34 Central, exit 0, instance
  terminated): with the default temperatures (level 4 greedy) it does NOT fix the repeats: 46%
  of words repeat the one before (plain `gen-fix` 42%, same counter). Sample: "you you're you you
  you you you you collaborate on on on on on on on on". Teacher-forced accuracy at the late
  levels is much higher (15 / 13 / 16 / 39 / 74 / 72 / 63 / 50 / 40% against 15 / 14 / 14 / 39 /
  62 / 51 / 38 / 30 / 27%) because repair targets are easier to predict, but level 4 is unchanged
  at 39% and that is where the text is lost. Still to read: the same model with level 4 sampled
  and later levels greedy (CPU comparison started 04:25 Central, logs in the scratchpad at
  gcx/dup2.log for corrective and gfx/dup2.log for plain; about 7 minutes per setting).
- `tok-interp` `fine-15lv` (1-2-3-4-6-8-12-16-24-32x6, interpolating): stopped by its time limit
  at step 18,360 of 30,000 (it trains 2.4 times slower than 9 levels). 99.84% of tokens exact and
  87% of whole sequences exact, against 99.88% / 90% for the 9-level copy tokenizer at the full
  30,000 steps. So linear interpolation inside regions reconstructs as well as average-and-copy.
  Accuracy by level shows the gentle ramp: 10 / 12 / 14 / 17 / 22 / 29 / 40 / 58 / 70 / 87 / 94 /
  98.5 / 99.6 / 99.8 / 99.84%. The control `same-9lv` is still training.
- `gen-interp` queued at 04:23 Central (4-hour cap, about $7.50 at most): plain small generator
  on `fine-15lv`, 6,000 steps at 16,384 tokens per batch, or 12,000 steps at 8,192 if that does
  not fit (same tokens). No L40S capacity at 04:26.

- Sampling comparison (CPU, 20 validation questions, adjacent repeated tokens / 1-gram F1 /
  2-gram F1 against the reference; references repeat 1.5%):

  | Setting | plain `gen-fix` | corrective `gen-corr` |
  |---|---|---|
  | default (level 4 greedy) | 52.9% / 24.0 / 4.9 | 58.7% / 23.9 / 4.4 |
  | level 4 at temperature 0.7, later levels greedy | 22.0% / 27.1 / 5.4 | 24.5% / 26.3 / 4.1 |
  | level 4 at temperature 1.0, later levels greedy | 9.3% / 26.7 / 3.9 | 11.3% / 26.9 / 3.2 |

  In words: sampling only level 4 breaks most of the ties (53% of tokens repeated down to 9%)
  without losing word overlap with the reference; the earlier finding that sampling halves
  overlap came from sampling every level. Corrective targets are no better than plain in any
  row, so that ablation is a negative result and stays off. Word pairs in common with the
  reference stay at 3 to 5%, so the text is less repetitive but still not coherent: level 4
  chooses each word on its own. A level-4 temperature near 0.7 to 1.0 is a free improvement to
  the default (inference only; an owner decision, since the design says "pick in the many
  positions").
- `tok-interp` `same-9lv` (9-level schedule with interpolation) at step 18,000 of 30,000: 99.86%
  of tokens, 89% of sequences, level with the copy tokenizer. Still training.
- `gen-interp` started at 04:33 Central on an L40S; 16,384 tokens per batch fits.

- **`gen-interp` (finished 05:14 Central, exit 0, instance terminated): finer steps help a lot.**
  Plain small generator on the 15-level interpolating tokenizer, same data and steps as
  `gen-fix`, default temperatures (every full-resolution level greedy). Repeated words: 14%
  against 42% for the 9-level copy schedule (same counter). The text now has readable stretches:
  "Hope you you're doing well. I'm'm interested insights on your impact ... I appreciate your
  student deadlines." Still wrong: long runs of one fragment ("I'm'm'm'm'm'm") and no real
  sentence-level sense. Teacher-forced accuracy by level after SFT: 16 / 14 / 13 / 16 / 22 / 26 /
  32 / 49 / 48 / 74 / 53 / 43 / 35 / 32 / 27%. Sixteen passes per answer instead of ten.
  Gaps to disclose: its tokenizer had 18,360 of 30,000 steps; one run, one seed; 20 questions.
- `tok-interp` finished at 05:06 Central (exit 0, instance terminated). `same-9lv` (9-level
  schedule with interpolation, full 30,000 steps): 99.89% of tokens, 90% of sequences, the same
  as the copy tokenizer (99.88% / 90%). So interpolation costs nothing on reconstruction, and
  the generator gain above comes from the finer steps (not yet separated from "linear instead of
  copy" on the generator side: no generator was trained on `same-9lv`).
- Queued at 05:25 Central (no L40S capacity at first), following the plan (corrective targets dropped as a negative):
  `gen-interp18` (6-hour cap, about $11 at most): the same generator for 18,000 steps.
  `tok-interp2` (5-hour cap, about $9.30 at most): a 20-level tokenizer with steps of about 1.25
  times, 1-2-3-4-5-6-8-10-12-14-16-20-24-28-32x6, 18,000 steps to match `fine-15lv`, to see
  whether still finer steps keep helping. Night spend so far about $16 by my estimate.

- **`gen-interp18` (finished 09:49 Central, exit 0, instance terminated): three times the training
  on the 15-level interpolating tokenizer.** Repeated words 12% (6,000 steps: 14%; 9-level copy
  schedule: 42%; AR 0.1%; same counter). Teacher-forced accuracy by level after SFT: 16 / 16 / 14
  / 18 / 24 / 29 / 35 / 53 / 53 / 78 / 57 / 48 / 40 / 36 / 31%, up 2 to 5 points per level. The
  text is the best so far and has whole clauses that read: "I hope you're doing well ... I
  appreciate your insights on your educational class", "One notable way to approach this
  approach is to cultivate a mystical complexity". It still doubles short words ("I've've",
  "been been", "sure sure") and drifts off topic, so it is not yet at AR's level.
- `tok-interp2` (20 levels) was at 99.79% of tokens and 83% of sequences at step 15,000 of
  18,000 at 10:21 Central. The owner asked why 20 levels; no generator will be trained on it
  without the owner's say.

Morning summary of the night (2026-11-17, 10:25 Central), about $30 of L40S time by my estimate:
the canvas bug was real but minor (47% to 42% repeats); corrective targets did nothing; sampling
only the first full-resolution level cuts repeats to 9% on the 9-level model without losing
overlap; finer schedule steps through interpolation cut repeats from 42% to 14% with greedy
picking, and to 12% with three times the training. Not yet done: the level-sampling trick on the
15-level model, a generator on the 9-level interpolating control (to separate "linear" from
"finer steps"), speed for the 15-level schedule (the benchmark script does not take
`--interpolate` yet), and any run at full size.

`tok-interp2` finished at 10:43 Central (exit 0, instance terminated; no instance running, no
launch loop running). 20-level interpolating tokenizer (steps of about 1.25 times), full 18,000
steps: about 99.8% of tokens exact, 83% of whole sequences exact, against 99.84% / 87% for the
15-level one at 18,360 steps. So the finer ramp reconstructs slightly worse at equal training,
not better. No generator has been trained on it; that waits for the owner.

### Owner decisions, 2026-11-17 12:00 Central, and what is running

"let's go w your recommendations. keep on pushing and see if we can match the AR quality". So:
the working schedule is the 15-level interpolating one (1-2-3-4-6-8-12-16-24-32x6); the
interpolation choices are confirmed (linear at every level, edge position repeated at region
boundaries); DESIGN.md is updated. Level sampling becomes the default only if it also helps on
the 15-level model (CPU comparison running, scratchpad gi18x/dup4.log). The 20-level tokenizer
gets one small generator as an ablation and is otherwise dropped.

"Match AR" needs a number and a fair opponent. The existing AR (`runs/node-run-1/ar-sft`) has 30
layers and about 10B tokens; our small generators have 8 layers and 150M tokens (two passes).
Queued at 12:05 Central, each launch trying p5.4xlarge first:
- `ar-small` (6-hour cap, about $11 at most): ROUGE-L on 200 validation questions for
  `gen-interp18` against the full AR; then an 8-layer AR on the same 150M-token documents for the
  same 18,000 steps and SFT; then the same benchmark against that small AR. Rebuilds
  `data/ar/pretrain-150m` and keeps it in S3.
- `gen-abl` (5-hour cap, about $9.30 at most): small generators (6,000 steps) on `same-9lv`
  (separates "linear instead of copy" from "finer steps"; compare with 42% and 14% repeats) and
  on `finer-20lv` (does a still finer ramp help; compare with 14%).
Next after these: retrain the 15-level tokenizer for the full 30,000 steps (it stopped at
18,360), then the generator pushes that the benchmark points to.

- Level sampling on the 15-level model (`gen-interp18`, CPU, 20 questions; adjacent repeated
  tokens / 1-gram F1 / 2-gram F1): default 16.6% / 27.5 / 8.2; first full-resolution level at
  0.7: 15.6% / 27.5 / 8.2; at 1.0: 14.2% / 27.8 / 8.1. In words: with the fine ramp there is
  little left for sampling to fix, so the default stays greedy. Word pairs in common with the
  reference are now 8% against 4 to 5% on the 9-level model: the text is closer to the
  reference, not just less repetitive.
- 13:52 Central: the `ar-small` and `gen-abl` launch loops had died at 12:10 with a session
  restart (the AWS proxy went away with it), so nothing ran for 1 hour 40 minutes. Relaunching.

### First benchmark against AR (job `ar-small`, finished 15:14 Central, exit 0, instance terminated)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

200 validation questions, ROUGE-L against the reference, one L40S. NCM = `gen-interp18` (8
layers, 15-level schedule, 295M pretraining tokens, 12M SFT tokens). AR = the first run's full
model (30 layers, about 10B tokens), so this is the ceiling, not a fair opponent.

| | ROUGE-L | answer length / reference | seconds per answer | passes |
|---|---|---|---|---|
| NCM small | 0.157 | 2.78x | 0.14 | 16 |
| AR full | 0.287 | 1.06x | 5.29 | 227 |

By reference length (NCM / AR ROUGE-L; mean tokens written against the reference's):
1 region 0.04 / 0.58 (169 tokens for a 19-token reference); 2-4 regions 0.13 / 0.27 (181 for
78); 5-8 regions 0.18 / 0.31 (272 for 198); 9-16 regions 0.17 / 0.25 (312 for 341).

In words: NCM reaches a bit over half of the full AR's overlap and is 37 times faster per
answer. The biggest single loss is length, not wording: level 0 asks for about 7 regions when
the answer needs 1 (right within one region only 43% of the time; the design wants 70%), so
short questions get answers nine times too long. On long answers, where length matters less,
the gap is 0.17 against 0.25. The length machinery only learns in SFT, and these small runs
give SFT 12M tokens (1,500 steps at 8,192) where the first full run gave it 200M.

The same-size AR did not finish: its 8-layer pretraining ran (18,000 steps, 56.6M parameters
against NCM's 78M, eval loss 3.12, `data/ar/pretrain-150m` rebuilt and kept in S3), but SFT ran
out of GPU memory in the step-500 evaluation (default eval batch too large), so there is no
small-AR benchmark yet.

Queued at 15:30 Central (no L40S capacity at 15:28; loops retrying; H100 tried first):
- `ar-small2` (2-hour cap, about $3.70 at most): the small AR's SFT again with 8,192-token eval
  batches, then the benchmark of NCM against it.
- `gen-sftlong` (4-hour cap, about $7.50 at most): the same pretrained NCM with SFT for 6,000
  steps at 16,384 tokens (98M tokens, about one pass over the pairs), then samples and the
  benchmark against the full AR. Tests whether length, and with it ROUGE-L, is mostly an SFT
  budget problem. If it helps, the small AR gets the same longer SFT for a fair comparison.
- `gen-abl` (the 9-level interpolating control and the 20-level ablation) waits behind these.

17:40 Central, 2026-11-17. No L40S (g6e.xlarge or g6e.2xlarge) or H100 capacity in any zone
from 15:14 on. `ar-small2` ran on an A10G (g5.xlarge, 24 GB, about $1 per hour) at 17:22 and
failed the same way as before: the out-of-memory was not the eval batch setting but a bug. AR
SFT evaluation sized batches by answer length while padding every row to the longest question
plus answer, so one 1,000-token question next to 256 short answers asked for 24 to 48 GB of
logits. Fixed in `2de9364` (batches bounded by padded size, test added). `ar-small3` (same job
with the fix, 2-hour cap, about $2 at most) started at 17:32 on an A10G and resumes SFT from
step 1,000. `gen-sftlong` is still waiting for an L40S. Background launch loops only survive
while a turn is active, so launches are retried at each check-in.

### NCM against the same-size AR (job `ar-small3`, finished 17:48 Central, exit 0, instance terminated)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Same 200 validation questions. Both models: 8 layers, the same 150M-token documents for 18,000
pretraining steps, the same 1,500-step SFT (12M tokens). AR has 56.6M parameters, NCM 78M (NCM
carries a canvas projection and per-level heads). Timed on an A10G, so seconds are not
comparable with the L40S table above.

| | ROUGE-L | answer length / reference | seconds per answer | passes |
|---|---|---|---|---|
| NCM small (15-level) | 0.157 | 2.8x | 0.16 | 16 |
| AR small | 0.176 | 5.6x | 3.00 | 377 |

By reference length (NCM / AR): 1 region 0.04 / 0.15; 2-4 regions 0.13 / 0.15; 5-8 regions
0.18 / 0.20; 9-16 regions 0.17 / 0.17.

In words: at equal size and data NCM reaches 89% of AR's overlap with the reference and matches
it on long answers, while writing an answer about 19 times faster. Both small models are bad at
stopping: the AR runs to the 512-token limit on 59% of questions (answers 5.6 times too long),
NCM asks for too many regions (2.8 times too long). So the short SFT hurts both, and the
remaining gap is on short answers, where NCM's length guess is the problem. One run each, one
seed, 200 questions; a 0.02 gap is not established as real.

`gen-sftlong` started at 18:05 Central on a g6e.2xlarge (the only L40S available; it uses the
whole 8-vCPU G quota, about $2.24 per hour, 4-hour cap, about $9 at most), so jobs run one at a
time until it ends. Next in line: `ar-sftlong` (the small AR with the same 6,000-step SFT, then
the benchmark against the `gen-sftlong` model; 3-hour cap, about $6 at most), then `gen-abl`.

18:25 Central, 2026-11-17. `gen-sftlong` failed within four minutes of starting (about $0.20):
NCM SFT does not fit 16,384 tokens per batch on an L40S with 15 levels (out of memory). Relaunched
as `gen-sftlong2` at 18:25 on a g6e.xlarge: 12,000 steps at 8,192 tokens, the same 98M SFT tokens
(5-hour cap, about $9.30 at most). `ar-sftlong` is changed to the same 12,000 steps at 8,192 and
runs once `gen-sftlong2` has produced its generator. `gen-abl` takes the other slot when one is free.

### Longer SFT (job `gen-sftlong2`, finished 20:29 Central 2026-11-17, exit 0, instance terminated)

Same pretrained 15-level generator as before; SFT for 12,000 steps at 8,192 tokens (98M tokens)
instead of 1,500 (12M). Same 200 questions, against the full AR, on an L40S.

| | ROUGE-L | answer length / reference | length guess within 1 region | seconds per answer |
|---|---|---|---|---|
| NCM small, short SFT | 0.157 | 2.8x | 43% | 0.14 |
| NCM small, long SFT | 0.189 | 1.5x | 51% | 0.14 |
| AR full (ceiling) | 0.287 | 1.06x | - | 5.09 |
| AR small, short SFT (A10G run) | 0.176 | 5.6x | - | 3.00 |

By reference length, NCM long SFT / AR full: 1 region 0.17 / 0.58 (92 tokens written for a
19-token reference; was 169); 2-4 regions 0.17 / 0.27; 5-8 regions 0.21 / 0.31; 9-16 regions
0.18 / 0.25. Repeated words 11.5% (12% before). Teacher-forced accuracy by level: 21 / 18 / 19 /
21 / 28 / 33 / 39 / 57 / 56 / 79 / 59 / 50 / 42 / 38 / 33%, up 2 to 5 points at every level.
Sample: "Hi Emily, I hope you're well. I'm ... a student at at Lincoln High School. I'm
considering considering my high school ... curriculum. ... Let me me know if you're
interested. Best regards,".

In words: eight times the SFT lifts NCM's overlap with the reference by a fifth, mostly by
fixing length (answers 1.5 times too long instead of 2.8) and it also sharpens every level. NCM
with the long SFT is now above the small AR with the short SFT, but that is not a fair pair: the
small AR gets the same long SFT in `ar-sftlong`. Short answers are still the weak spot (92
tokens for a 19-token reference), and doubled words remain.

`ar-sftlong` could not launch at 20:35 (only one more g6e.xlarge fits the quota next to
`gen-abl`, and none was free); retried at each check-in. `gen-abl` is at step 5,500 of 6,000 on
its first variant.

`gen-abl` finished at 20:33 Central (exit 0, instance terminated, about 1.1 hours, about $2).
- 9-level schedule with interpolation (`same-9lv`, 6,000 steps): 49% of words repeat the one
  before, against 42% for the 9-level copy schedule and 14% for the 15-level fine ramp (same
  counter, same data and steps). Accuracy by level 15 / 13 / 13 / 37 / 57 / 48 / 35 / 28 / 24%.
  Sample: "I hope're're well well well well I I I I I'm feedback at at at at". In words: linear
  interpolation by itself does nothing for the generator; the whole gain comes from growing
  resolution in small steps. This is the clean ablation for the paper.
- 20-level schedule (`finer-20lv`): did not train. Pretraining ran out of GPU memory at 16,384
  tokens per batch. Not rerun: its tokenizer reconstructs slightly worse than the 15-level one,
  it needs half the batch, and the owner questioned it. Dropped unless the owner wants it.

`ar-sftlong` started at 20:55 Central on an A10G (g5.xlarge, about $1 per hour, 3-hour cap): the
small AR with the 12,000-step SFT, then the benchmark against the long-SFT NCM.

### The fair comparison with the long SFT (job `ar-sftlong`, finished 21:41 Central, exit 0, instance terminated)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Both models: 8 layers, the same 150M-token documents for 18,000 pretraining steps, the same SFT
of 12,000 steps at 8,192 tokens (98M tokens). Same 200 questions, timed on an A10G.

| | ROUGE-L | answer length / reference | seconds per answer | passes |
|---|---|---|---|---|
| NCM small (15-level) | 0.188 | 1.5x | 0.16 | 16 |
| AR small | 0.250 | 3.9x | 2.28 | 290 |
| AR full, first run (ceiling, L40S) | 0.287 | 1.06x | 5.09 | 227 |

By reference length, NCM / AR small: 1 region 0.17 / 0.37; 2-4 regions 0.17 / 0.27; 5-8 regions
0.21 / 0.27; 9-16 regions 0.18 / 0.22.

In words: the longer SFT helped the AR more than NCM (0.176 to 0.250 against 0.157 to 0.188), so
at equal size, data and SFT NCM is now at 75% of AR's overlap with the reference, not 89%, while
answering 14 times faster. The earlier "89%" came from a starved SFT that hid AR's advantage.
The gap is now at every length, so it is wording as well as length: NCM still doubles words and
drifts. The small AR is already close to the full AR (0.250 against 0.287), so on this benchmark
model size and data matter less than SFT budget. One run each, one seed.

Next push, launched under the owner's "keep pushing" (flagged for review): more pretraining
text for NCM, the stage where it is thinnest (150M tokens seen twice). Job `gen-600m` (14-hour
cap, about $26 at most on an L40S): rebuild 600M tokens of pretraining pairs
(`data/generator/pretrain-600m`, kept in S3), train the same 8-layer 15-level generator for one
pass (36,000 steps at 16,384 tokens), the long SFT, samples, and the benchmark against the
long-SFT small AR. I had said about 1B tokens; at the measured 19,500 tokens per second that
would take 14 hours of pretraining alone, so it is 600M. If it narrows the gap the small AR gets
the same 600M (about $7) for a fair pair; if it does not, the gap is in the generation method
(independent choices inside a level), which needs the owner's decision on a new mechanism.
Spend since 12:00 Central 2026-11-17: about $11 by my estimate before this job.

Owner decision, 2026-11-18 16:35 Central: skip the 600M-token run and go straight to the
mechanism question. `gen-600m` never launched (no L40S or H100 capacity in us-east-1 from 21:55
on 2026-11-17 to 16:30 on 2026-11-18, about 18.5 hours), so it cost nothing; its launch retries
are stopped and the hourly check-in is off. No instance is running. Spend since 12:00 Central on
2026-11-17: about $11 by my estimate.

The mechanism question, for the owner: every position inside a level is chosen at once from
its own distribution, so neighbours cannot coordinate. That is where the doubled words (12%) and
the remaining gap to the same-size AR (0.188 against 0.250 ROUGE-L) come from. Options put to
the owner: (1) two-step levels, half the positions first, then the other half seeing those
picks; (2) confidence-based re-deciding over a few rounds (mask-predict); (3) no change to the
generator, train NCM's SFT on answers written by the AR model (distillation).

Owner decision, 2026-11-18 evening: "lets start with option 1" (two-step levels).

Built in `3234f9b` (`--two-step`, off by default; 90 tests pass, 1 GPU-only skipped). At each of
the six full-resolution levels the generator chooses every other position first, then the rest
in a second pass that sees those picks on the canvas. 22 passes per answer instead of 16.
Choices made here for the owner to confirm:
- which levels: only where a level has one position per token (the owner was offered this as
  the starting point);
- which half goes first: even positions, a fixed split, no confidence ranking (that is option 2);
- how the second pass sees the first: the picked codes go onto the canvas through the same
  expand-and-filter path the tokenizer uses, and a learned sticker marks "already chosen"
  against "still to choose";
- grading: the first pass is graded on the half it keeps, the second on the other half; each
  pass counts as one level in the loss, so full-resolution levels weigh double;
- corruption: the first half's codes fed to the second pass are corrupted at that level's
  rate, like any earlier level (the last level borrows the previous level's rate).

Job `gen-2step` (6-hour cap, about $11 at most on an L40S): the pretrained 15-level generator
from `gen-interp18`, fine-tuned with two-step levels for the same long SFT (98M tokens) as
`gen-sftlong2`, then samples and the 200-question benchmark against the long-SFT small AR.
Compare with ROUGE-L 0.188 (AR small 0.250) and 11.5% repeated words. Gaps to disclose: the
two-step passes are learned in SFT only, never in pretraining; a two-step SFT step costs about
1.7 times a one-step one; if 8,192 tokens per batch does not fit it falls back to 4,096 for
twice the steps. Not launched yet: no L40S or H100 capacity in us-east-1 at 20:12 Central
(none since 21:55 on 2026-11-17). The hourly check-in retries.

Owner, 2026-11-18 20:30 Central: "yeah, lets start experiments". Still no L40S (either size) or
H100 at 20:39, so `gen-2step` stays queued and a smaller reading runs on an A10G, which has been
available: `gen-2step-quick` (g5.xlarge, started 20:41 Central, 4-hour cap, about $4 at most).
Same pretrained generator, two-step levels, the SHORT SFT budget (12M tokens: 3,000 steps at
4,096 tokens, or 6,000 at 2,048 if that does not fit 24 GB), samples and the 200-question
benchmark. Its fair baseline is the one-step model with the short SFT (`gen-interp18`): ROUGE-L
0.157, answers 2.8 times too long, about 12% repeated words. The batch is smaller than the
baseline's 8,192, which is a difference to disclose.

### Two-step levels, quick reading (job `gen-2step-quick2`, finished 21:48 Central 2026-11-18, exit 0, instance terminated)

The first attempt (`gen-2step-quick`) ran out of memory twice on the 24 GB A10G (training at
4,096 tokens, then the default 8,192-token evaluation batch; about $0.35). The rerun used 2,048
for both. Same pretrained 15-level generator, two-step at the six full-resolution levels, short
SFT (12M tokens: 6,000 steps at 2,048), 200 questions, A10G.

| | ROUGE-L | answer length / reference | repeated words | passes | seconds per answer |
|---|---|---|---|---|---|
| one-step, short SFT (`gen-interp18`, batch 8,192) | 0.157 | 2.8x | about 12% | 16 | 0.16 |
| two-step, short SFT (batch 2,048) | 0.154 | 2.8x | 12.3% | 22 | 0.21 |

By reference length, two-step / one-step: 0.03 / 0.04, 0.13 / 0.13, 0.17 / 0.18, 0.16 / 0.17.
Teacher-forced accuracy of the first and second pass at each full-resolution level, with the
second pass shown the TRUE codes of the other half: 76 / 79, 56 / 56, 46 / 47, 38 / 39, 34 /
34, 30 / 30%. Sample: "I hope you're doing well. I am am writing a collaborating on a student
... with Emily with Emily Emily and Emily."

In words: at this budget two-step changes nothing. The telling number is the second pass's
accuracy: seeing its neighbours' true codes makes it 3 points better at the first
full-resolution level and no better at the later ones. Either 12M tokens of SFT is too little
to learn a pass the model never saw in pretraining, or a neighbour's code at the same level
carries little information about a position's own code. The quick run cannot tell these apart.
Not a fair pair in one respect: the batch is a quarter of the baseline's.

Next, to tell them apart: `gen-2step-long` (A10G g5.xlarge, started 22:06 Central, 8-hour cap,
about $8 at most): the long SFT budget (98M tokens: 48,000 steps at 2,048) with two-step.
Baseline `gen-sftlong2`: ROUGE-L 0.188, 11.5% repeated words (batch 8,192). This replaces the
queued L40S job `gen-2step`, which is dropped so two copies cannot run. If the second pass is
still no more accurate than the first after eight times the training, the fixed half-and-half
split is not the fix and the question goes back to the owner (options 2 and 3).

### Two-step levels, long SFT (job `gen-2step-long`, finished 03:01 Central 2026-11-19, exit 0, instance terminated, about $5)

Same pretrained 15-level generator, two-step at the six full-resolution levels, the long SFT
budget (98M tokens: all 48,000 steps at 2,048 tokens), 200 questions, A10G.

| | ROUGE-L | answer length / reference | length guess within 1 | repeated words | passes | seconds per answer (A10G) |
|---|---|---|---|---|---|---|
| one-step, long SFT (`gen-sftlong2`, batch 8,192) | 0.188 | 1.5x | 51% | 11.5% | 16 | 0.16 |
| two-step, long SFT (batch 2,048) | 0.192 | 1.5x | 54% | 6.3% | 22 | 0.21 |
| AR small, long SFT | 0.250 | 3.9x | - | 3.3% on this counter | 290 | 2.28 |

By reference length, two-step / one-step: 1 region 0.16 / 0.17; 2-4 regions 0.19 / 0.17; 5-8
regions 0.21 / 0.21; 9-16 regions 0.19 / 0.18. First-pass / second-pass accuracy at the six
full-resolution levels, the second pass shown the true codes of the other half: 79 / 81, 60 /
60, 50 / 51, 41 / 43, 37 / 37, 33 / 33%. Sample: "I hope you're doing well! I'm'm considering
working on a college school school on a high school school ... I would greatly appreciate
thoughts on your feedback".

In words: two-step halves the doubled words (11.5% to 6.3%) but the overlap with the reference
does not move (0.192 against 0.188 is inside the noise of one run on 200 questions), and it
costs 6 more passes, about 30% more time per answer. So doubled words were a symptom, not the
reason NCM trails the same-size AR. The second pass is barely more accurate than the first even
when it is shown its neighbours' true codes: at a given level, once the canvas is known, a
neighbour's code says little about a position's own. That also argues against option 2 (more
rounds of the same idea). Where the accuracy is low is the coarse levels that set the content
(16 to 38% at levels 1 to 7, sampled at temperature 1.0 / 0.8 / 0.5), which is the part
distillation (option 3) targets. Not a fair pair in one respect: batch 2,048 against 8,192, and
two-step was learned in SFT only.

Temperature check (job `bench-temp`, A10G, finished 03:53 Central 2026-11-19, exit 0, instance
terminated, about $0.50; `scripts/benchmark.py --temperatures`, commit `bbb5498`). Same 200
questions, long-SFT models, only the sampling temperature of the first three levels changes:

| first three levels | one-step ROUGE-L | one-step length / reference | two-step ROUGE-L |
|---|---|---|---|
| 1.0 / 0.8 / 0.5 (default) | 0.188 | 1.5x | 0.192 |
| 0.5 / 0.5 / 0.5 | 0.187 | 2.3x | not run |
| greedy | 0.171 | 2.3x | 0.166 (1.9x) |

In words: sampling the plan is not what costs overlap with the reference. Picking the coarse
levels greedily is worse (0.171 against 0.188), and it makes answers longer because level 1
then trims fewer BLANK regions. The owner's "sample in the coarser levels" stands and the
default stays. No instance is running.

Owner decisions, 2026-11-19 afternoon: two-step stays in the code as an ablation, off by default
("sure"); no distillation ("i dont want to distill though"). Option 3 is closed.

Owner, 2026-11-19 13:05 Central: go ahead with the inference-only settings from the design's
ablation list. Built in `517c9c3` (93 tests pass, 1 GPU-only skipped), both off by default:
- guidance (`--guidance g`): each level's log-probabilities are moved from the empty-prompt
  prediction toward the prompted one and past it, blank + g x (prompted - blank). Applied at
  every level pass, not at level 0 (the length guess). Doubles the passes per level.
- candidate selection (`--candidates n`): write n answers with different seeds and keep the one
  with the highest mean overlap (longest common subsequence, token F1) with the others. The
  script writes them one after another, so its time is n times one answer; a batched version
  would cost much less than that.
Job `bench-infer` (A10G, started 13:10 Central, 3-hour cap, about $3 at most): the long-SFT
one-step model on the same 200 questions with guidance 1.5 / 2 / 3, candidates 4 / 8, and
guidance 2 with 4 candidates. Baseline ROUGE-L 0.188, AR small 0.250. Caveat to keep in mind:
SFT never used empty prompts, so the empty-prompt prediction comes from pretraining habits.

### Guidance and candidate selection (job `bench-infer`, A10G, finished 16:45 Central 2026-11-19, exit 0, about $1.20)

Long-SFT one-step 15-level model, same 200 questions, inference settings only.

| setting | ROUGE-L | answer length / reference | length within 1 region | passes | seconds per answer |
|---|---|---|---|---|---|
| default | 0.188 | 1.5x | 51% | 16 | 0.16 |
| guidance 1.5 | 0.194 | 1.6x | 48% | 31 | 0.29 |
| guidance 2 | 0.192 | 3.1x | 48% | 31 | 0.29 |
| guidance 3 | 0.185 | 3.0x | 45% | 31 | 0.28 |
| 4 candidates | 0.195 | 2.1x | 50% | 64 | 0.72 |
| 8 candidates | 0.197 | 2.7x | 54% | 129 | 1.63 |
| guidance 2 + 4 candidates | 0.193 | 3.1x | 51% | 125 | 1.24 |
| AR small (for reference) | 0.250 | 3.9x | - | 290 | 2.28 |

In words: neither setting closes the gap. Every variant lands between 0.185 and 0.197, a
spread of about one point that one run on 200 questions cannot separate from the 0.188 default.
Guidance above 1.5 makes answers twice as long, because it also pushes level 1 away from BLANK,
and costs twice the passes. Eight candidates give the best number (0.197) for ten times the
time as written here (candidates are generated one after another; batched they would cost far
less, but the gain is still under a point). The picked candidate tends to be a longer one.
Neither becomes a default. So with the 15-level schedule, long SFT, two-step, temperatures,
guidance and candidate selection all tried, the small NCM sits at 0.19 against the same-size
AR's 0.25 on this benchmark, about 14 times faster.

Owner, 2026-11-19 evening: go ahead with the recommendation. Treat the current numbers as the
result (small NCM about 0.19 ROUGE-L against the same-size AR's 0.25, about 14 times faster), and
queue the scale test `gen-600m` for whenever an L40S or H100 appears: 600M tokens of
pretraining text in one pass (36,000 steps at 16,384), the long SFT, samples and the benchmark;
14-hour cap, about $26 at most. No capacity at 18:05 Central; the hourly check-in retries.
If it narrows the gap, the small AR needs the same 600M tokens for a fair pair (about $7,
the owner's call).

`gen-600m` launched at 23:24 Central on 2026-11-19 (g6e.xlarge in us-east-1, 14-hour cap, about
$26 at most), after about 31 hours with no L40S capacity. It ends by 13:24 Central on 2026-11-20
at the latest.

### Scale test (job `gen-600m`, finished 09:32 Central 2026-11-20, exit 0, instance terminated, 10.1 hours, about $19)

Same 8-layer 15-level generator, pretrained on 600M tokens of text in one pass (all 36,000 steps
at 16,384) instead of 150M seen twice, then the same long SFT (12,000 steps at 8,192) and the
same 200 questions on an L40S. The small AR is the 150M one: it has NOT had the 600M tokens.

| | ROUGE-L | answer length / reference | length within 1 region | repeated words | seconds per answer |
|---|---|---|---|---|---|
| NCM, 150M tokens (`gen-sftlong2`) | 0.188 | 1.5x | 51% | 11.5% | 0.14 |
| NCM, 600M tokens | 0.197 | 2.9x | 51% | 8.8% | 0.14 |
| AR small, 150M tokens | 0.250 | 3.9x | - | 3.3% | 2.05 |

By reference length, 600M / 150M: 1 region 0.18 / 0.17; 2-4 regions 0.20 / 0.17; 5-8 regions
0.22 / 0.21; 9-16 regions 0.19 / 0.18. Teacher-forced accuracy by level after SFT: 21 / 19 / 19
/ 22 / 28 / 34 / 40 / 59 / 57 / 80 / 61 / 52 / 43 / 39 / 34% (150M: 21 / 18 / 19 / 21 / 28 / 33
/ 39 / 57 / 56 / 79 / 59 / 50 / 42 / 38 / 33%). Sample: "I hope you're doing well. ... I am
appreciate on your thoughts on teaching on school school. ... Let me me know if you".

In words: four times the pretraining text moved ROUGE-L by under one point (0.188 to 0.197,
inside the noise of one run on 200 questions) and code accuracy by about one point per level.
Fewer doubled words, but answers ran longer on average. So at this model size the gap to the
same-size AR (0.25) is not a matter of pretraining text: a quarter of the data gets NCM to the
same place. This does not test a larger model, and the AR was not given the 600M tokens (it
would only widen or hold the gap). `data/generator/pretrain-600m` is kept in S3.

Standing result for the paper at this scale: NCM about 0.19 to 0.20 ROUGE-L against 0.25 for the
same-size AR, about 14 times faster per answer; the schedule (fine steps) and the SFT budget are
the two things that moved quality; two-step, corrective targets, temperatures, guidance,
candidate selection and four times the text did not.

### Full-size runs (owner, 2026-11-20 evening: write the full-size job, keep checking for an H100, and see whether full training on an L40S is workable)

Probe (job `probe-full`, L40S, 01:18 to 01:31 Central 2026-11-21, exit 0, instance terminated,
about $0.40): the 30-layer generator on the 15-level schedule has 170.1M parameters (the AR has
135M; the extra is the canvas projection and 15 level heads). On an L40S only 4,096 tokens per
batch fits (8,192 and 16,384 run out of memory, in pretraining and in SFT), and it trains at
about 6,400 tokens per second.

What that means for an L40S: 600M tokens takes about 26 hours, 1B about 43 hours (about $80),
the design's 10B about 18 days (about $800). So a full 10B run on one L40S is not workable, but
a 600M to 1B run is: slow, cheap, and it does not depend on H100 capacity.

Launched: `gen-full600` (g6e.xlarge, started 01:32 Central 2026-11-21, 34-hour cap, about $63 at
most; ends by 11:32 Central on 2026-11-22). The 30-layer generator on the same 600M tokens
(`data/generator/pretrain-600m`, one pass: 146,000 steps at 4,096) and the same 98M-token SFT
(24,000 steps at 4,096) as the 8-layer `gen-600m`, then samples and the 200-question benchmark
against the full AR (0.287). Compare with the 8-layer model on the same data: ROUGE-L 0.197.
Only the model size differs, apart from the batch (4,096 against 16,384 / 8,192), which is a gap
to disclose. It can be stopped at any time; checkpoints sync to S3 every five minutes.

Ready for an H100 (not launched; no p5.4xlarge capacity): `gen-full-start` (3-hour cap) builds
1B tokens of pretraining pairs (`data/generator/pretrain-1b`) and trains the 30-layer generator
for about two hours, to measure the real H100 speed and batch size and leave a checkpoint.
Continuing it to the full 1B tokens (scratchpad `job_gen-full.txt`, estimated 17 to 20 hours on
one H100) waits for the owner, because the p5.4xlarge price could not be read from this
session (the IAM user has no pricing access) and the total may be around $150 to $200.

gen-full600 at 01:37 Central 2026-11-22: pretraining finished all 146,000 steps (598M tokens, 23 hours,
about 6,100 tokens per second). SFT then ran out of memory at 4,096 tokens per batch after 200 steps
(SFT rows carry the question too), so there was no SFT model and sampling and the benchmark failed. The
instance ended itself at 00:38 Central (about 23 hours, about $43). Relaunched only SFT, samples and
benchmark as `gen-full600-sft` (g6e.xlarge, started 01:31 Central, 8-hour cap, about $15 at most): 48,000
steps at 2,048 tokens per batch, the same 98M tokens. Gap to disclose: SFT batch 2,048 against 8,192 for
the 8-layer model. Results land in the same place, `runs/gen-full600/fine-15lv-30layer`.

### Full-size generator on 600M tokens (`gen-full600`, finished 06:14 Central 2026-11-22)

The 30-layer generator (170.1M parameters, 15-level schedule) pretrained on the same 600M tokens as
the 8-layer `gen-600m`, then SFT on the same 98M tokens, same 200 questions on an L40S. Steps
finished: pretraining 146,000 of 146,000 at 4,096 tokens per batch; SFT 48,000 of 48,000 at 2,048.

| | ROUGE-L | answer length / reference | length within 1 region | repeated words | seconds per answer |
|---|---|---|---|---|---|
| NCM 8 layers, 600M tokens (`gen-600m`) | 0.197 | 2.9x | 51% | 8.8% | 0.14 |
| NCM 30 layers, 600M tokens | 0.220 | 1.4x | 53% | 4.5% | 0.40 |
| AR full, 30 layers, 10B tokens | 0.287 | 1.1x | - | 0.1% | 5.16 |

By reference length, NCM 30 layers / AR full: 1 region 0.20 / 0.58; 2-4 regions 0.23 / 0.27; 5-8
regions 0.24 / 0.31; 9-16 regions 0.20 / 0.25 (8 layers: 0.18 / 0.20 / 0.22 / 0.19). Teacher-forced
accuracy by level after SFT: 18 / 19 / 19 / 22 / 30 / 36 / 43 / 64 / 61 / 83 / 64 / 53 / 45 / 40 /
36%. Level 0 length guess exact 34%, within one region 59%. Sample: "Alex confirms a call on Tuesday
on Tuesday at 2:00 PM and proposes a a calendar invite ... Alex also feedback on the impact of
engaging learners in online courses."

In words: the bigger model helped more than anything since the fine-step schedule. ROUGE-L went
from 0.197 to 0.220, which closes about a quarter of the gap to the full AR (0.090 down to 0.067),
doubled words halved, and answers stopped running long (1.4x the reference instead of 2.9x). The
text is still visibly broken in places and one-region answers are still far too long (7.6x). It is
13 times faster per answer than the full AR (0.40 s against 5.16 s, 16 passes against 227).

Gaps to disclose: 600M pretraining tokens against the AR's 10B; batch 4,096 against 16,384 in
pretraining and 2,048 against 8,192 in SFT compared with the 8-layer run, so model size is not the
only difference; 170M parameters against the AR's 135M; one run, one seed, 200 questions.

Cost: about $43 for pretraining (23.1 hours) plus about $9 for the SFT relaunch (4.7 hours), about
$52 in all on an L40S. Both instances ended themselves; nothing is running.

### Full-size generator on 1B tokens on an L40S (`gen-full1b`, started 14:14 Central 2026-11-22)

No H100 capacity in any zone across 36 hours of hourly tries, so the 1B-token run goes on one L40S
instead (owner's call). The 30-layer generator from scratch on 1B tokens of text in one pass
(`data/generator/pretrain-1b`, built on the instance in about 30 minutes): pretraining 244,140 steps
at 4,096 tokens per batch, SFT 48,000 steps at 2,048 (98M tokens), samples, benchmark against the
full AR. Same settings as `gen-full600` apart from the amount of text, so the two runs give a clean
600M-against-1B comparison at 30 layers. Expected about 45.5 hours of pretraining at 6,100 tokens per
second plus about 4.5 hours of SFT, done around 16:00 Central Tuesday 2026-11-24. g6e.xlarge,
56-hour cap, about $95 expected and $104 at most. Results in `runs/gen-full1b/fine-15lv-30layer`.
The hourly H100 tries are stopped so an H100 run cannot start alongside it.

### Queued after `gen-full1b`: the full AR on the same 1B tokens (`ar-full1b`)

Owner's call (2026-11-22): let `gen-full1b` finish, then train the full 30-layer AR on the same 1B
documents (`data/ar/pretrain-1b`, rebuilt from `data/generator/pretrain-1b`) with the same recipe:
244,140 pretraining steps at 4,096 tokens per batch, 48,000 SFT steps at 2,048, each model's own
default learning rate. The benchmark runs the 1B NCM against it on the same 200 questions. This
answers whether the gap to the existing full AR (10B tokens) is data or method. Recipe choice to
flag: the AR gets the NCM's small batches rather than the 65,536 it was trained with on the B300
node, so that the two runs differ only in the method. g6e.xlarge, 48-hour cap, about $89 at most;
the AR's L40S speed is not measured, so the expected time is not known yet. Launches from the hourly
check once `gen-full1b` has ended and its result is recorded.

### Full-size generator on 1B tokens (`gen-full1b`, finished 09:32 Central 2026-11-24)

Same as `gen-full600` apart from the amount of text: 30 layers, 1B tokens in one pass, then the same
98M-token SFT, same 200 questions on an L40S. Steps finished: pretraining 244,140 of 244,140 at
4,096 tokens per batch; SFT 48,000 of 48,000 at 2,048.

| | ROUGE-L | median length / reference | length within 1 region | repeated words | seconds per answer |
|---|---|---|---|---|---|
| NCM 30 layers, 600M tokens | 0.220 | 1.0x | 53% | 4.5% | 0.40 |
| NCM 30 layers, 1B tokens | 0.222 | 1.0x | 53% | 4.9% | 0.39 |
| AR full, 30 layers, 10B tokens | 0.287 | 1.0x | - | 0.1% | 5.09 |

By reference length, 1B / 600M / AR full: 1 region 0.20 / 0.20 / 0.58; 2-4 regions 0.23 / 0.23 /
0.27; 5-8 regions 0.24 / 0.24 / 0.31; 9-16 regions 0.21 / 0.20 / 0.25. Teacher-forced accuracy by
level after SFT: 18 / 18 / 21 / 23 / 30 / 36 / 45 / 65 / 63 / 83 / 64 / 54 / 46 / 41 / 36% (600M: 18 /
19 / 19 / 22 / 30 / 36 / 43 / 64 / 61 / 83 / 64 / 53 / 45 / 40 / 36%). Held-out pretraining loss
3.21 against 3.28. Level 0 length guess exact 32%, within one region 54%. Sample: "Alex confirms a
Tuesday on Tuesday at 2:00 PM EST and PM Tuesday. She proposes a webinar and webinar ...".
The summary file's mean length ratio reads 2.7x against 1.4x for 600M, but that is one-region
outliers (one answer of 262 tokens to a reference under 32); the median is 1.0x for both.

In words: 1B tokens did not move quality over 600M at 30 layers. Pretraining loss and code accuracy
improved by about a point, and none of it reached the answers: ROUGE-L is the same within noise in
every length bucket, and the text has the same doubled words and wrong-word slips. Together with the
8-layer result (four times the text, under one point), more text alone is not closing the gap at
this scale; model size was the lever that moved it. The equal-data AR run (`ar-full1b`, next)
tests whether the AR would also stall at 1B tokens.

Gaps to disclose: 1B pretraining tokens against the AR's 10B; batch 4,096 / 2,048 against 16,384 /
8,192 in the 8-layer runs; 170M parameters against 135M; one run, one seed, 200 questions.

Cost: 43.3 hours on one L40S, about $81. The instance ended itself.

`ar-full1b` launched 09:34 Central 2026-11-24 (g6e.xlarge, 48-hour cap). It reuses `data/generator/pretrain-1b`
from `gen-full1b`, so the AR sees the same 1B tokens of documents. Measured speed: about 27,600 tokens
per second at 4,096 per batch, 4.5 times the NCM's 6,100 on the same GPU (the NCM processes all 15
levels, about 8 positions per text token). Expected: pretraining done around 20:00 Central, SFT and
benchmark by about 21:30 Central today, about 12 hours and $22 in all.

### Full AR on the same 1B tokens (`ar-full1b`, finished 22:20 Central 2026-11-24)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

The 30-layer AR (135M) on the same 1B documents as `gen-full1b`, same recipe: 244,140 pretraining
steps at 4,096 tokens per batch, 48,000 SFT steps at 2,048. Both finished every step. Benchmarked
against the 1B NCM on the same 200 questions on an L40S.

| | ROUGE-L | median length / reference | doubled words | runs to 512-token limit | seconds per answer |
|---|---|---|---|---|---|
| NCM 30 layers, 1B tokens | 0.222 | 1.0x | 4.4% | 0% | 0.42 |
| AR 30 layers, 1B tokens | 0.234 | 1.0x | 2.1% | 25% | 6.79 |
| AR 30 layers, 10B tokens | 0.287 | 1.0x | - | 14% | 5.09 |

(Doubled words here is a simple count of a word repeated straight after itself over all 200
answers, not `rep.py`, so it is not comparable with the earlier percentages.)

By reference length, NCM / AR at 1B: 1 region 0.20 / 0.30; 2-4 regions 0.23 / 0.23; 5-8 regions
0.24 / 0.25; 9-16 regions 0.21 / 0.22. AR sample: "Alex confirms a call on Tuesday at 2:00 PM EST and
will send a outline of the eLearning authoring tool."

In words: at equal data the gap is small. The 10B AR leads the 1B NCM by 0.065; the 1B AR leads it
by 0.012, so about four fifths of the gap is the AR's extra text, not the method. On answers longer
than one region the two are within a point of each other; only one-region answers still favour the
AR clearly (10 questions). The AR's text is cleaner (half the doubled words) but it fails to stop in
a quarter of answers. The NCM is 16 times faster per answer.

The caution: the AR gains from data (0.234 at 1B to 0.287 at 10B), while the NCM did not move from
600M to 1B (0.220 to 0.222). So "mostly data" holds at 1B, but it is not yet shown that more text
would close the rest for the NCM. An AR at 600M would show whether the AR also stalls in that range
or whether the two methods scale differently.

Gaps to disclose: the AR got the NCM's small batches (4,096 / 2,048) rather than the 65,536 it was
trained with on the B300 node, which probably handicaps it; 135M against 170M parameters; one run,
one seed, 200 questions.

Cost: 12.8 hours on one L40S, about $24. The instance ended itself; nothing is running.

### Full AR on the same 600M tokens (`ar-full600`, started 11:43 Central 2026-11-25)

Owner's question: the NCM did not move from 600M to 1B tokens (0.220 to 0.222), so does the AR? The
30-layer AR on the same 600M documents as `gen-full600` (`data/ar/pretrain-600m`, built on the
instance), same recipe as `ar-full1b`: 146,000 pretraining steps at 4,096, 48,000 SFT steps at 2,048,
then the benchmark against the 600M NCM. If the AR also barely moves from 600M to 1B, the flat NCM
curve is this data range, not the method; if it climbs clearly, the two scale differently. No L40S
in g6e.xlarge size was free, so it runs on a g6e.2xlarge (same GPU, more CPU, about $2.24 per hour).
15-hour cap; expected about 9 hours and $20.

### Full AR on the same 600M tokens: result (`ar-full600`, finished 20:22 Central 2026-11-25)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Both stages finished every step (146,000 pretraining at 4,096, 48,000 SFT at 2,048). Benchmarked
against the 600M NCM on the same 200 questions.

| | 600M tokens | 1B tokens | 10B tokens |
|---|---|---|---|
| NCM 30 layers | 0.220 | 0.222 | - |
| AR 30 layers, same recipe as the NCM | 0.251 | 0.234 | - |
| AR 30 layers, B300 recipe (65,536 batch) | - | - | 0.287 |

AR at 600M by reference length: 1 region 0.31; 2-4 regions 0.27; 5-8 regions 0.28; 9-16 regions
0.22 (at 1B: 0.30 / 0.23 / 0.25 / 0.22). Median length 0.93x the reference; 16.5% of answers run to
the 512-token limit (25% at 1B); doubled words 2.8% by the same simple count as the 1B note. Held-out
pretraining loss 3.11 (1B AR 3.05). Sample: "Alex confirms a call for Tuesday at 2:00 PM EST and will
send the calendar invite details." 6.2 s per answer against 0.41 s for the NCM.

In words: the AR did not improve from 600M to 1B either. Its pretraining loss went down a little,
but its ROUGE-L went down by 0.017, mostly because the 1B AR ran to the length limit more often. So
the NCM's flat 600M-to-1B curve is not a sign that the method has stopped learning: in this range
neither model turns extra pretraining text into better answers on this benchmark, and the
answer-level score is set mainly by SFT and by how cleanly each model stops. At equal data the AR
leads by 0.031 at 600M and 0.012 at 1B. The two AR runs differ from each other by about as much as
they differ from the NCM, so on one seed and 200 questions the benchmark cannot resolve gaps under
about 0.02.

What this means for the 10B gap: the 10B AR (0.287) differs from these runs in data and also in
recipe (65,536-token batches on the B300 node, its own SFT), so its lead cannot all be put on data.
The clean statement is: at 600M and 1B, with the same recipe, the NCM is within 0.01 to 0.03 of the
AR and 15 times faster per answer.

Gaps to disclose: one run, one seed, 200 questions per point; the AR used the NCM's small batches;
135M against 170M parameters; the 10B AR used a different recipe.

Cost: 8.7 hours on a g6e.2xlarge, about $19. The instance ended itself; nothing is running.

### Length-guess sweep (`len-sweep`, started 23:24 Central 2026-11-25)

Why: short answers come out far too long. On the 1B NCM at the default 70% point, level 0 asks for
more regions than needed on 60% of questions (by 2.7 regions on average when it does), BLANK trims
only 0.7 of those, and the leftover regions get filled with text rather than pad, so a one-region
answer comes out at 140 to 260 tokens. After BLANK and MORE, 37% of answers also end up with fewer
regions than the reference (MORE fires on 9%). The level-0 percentile sweep from the ablation list
(50 / 60 / 70 / 80%) never ran; this runs it, inference only, on the 1B NCM against the 1B AR on the
same 200 questions. 70% is rerun as a repeat of the earlier 0.222. g6e.2xlarge, 4-hour cap, about
2 hours and $5.

### Length-guess sweep: result (`len-sweep`, finished 01:04 Central 2026-11-26)

1B NCM against the 1B AR (0.234), same 200 questions; only the point where level 0's guess is taken
changes.

| level-0 point | ROUGE-L | 1-region answers | regions exact | within 1 | too few regions | too many | level 0 over | MORE fired |
|---|---|---|---|---|---|---|---|---|
| 50% | 0.223 | 0.22 | 18% | 58% | 40% | 42% | 46% | 10% |
| 60% | 0.222 | 0.20 | 18% | 56% | 39% | 43% | 52% | 9% |
| 70% (default, repeat) | 0.222 | 0.20 | 15% | 52% | 37% | 48% | 60% | 9% |
| 80% | 0.219 | 0.20 | 19% | 50% | 30% | 51% | 68% | 6% |

The 70% repeat reproduced the earlier 0.222 exactly, so generation is deterministic for a fixed
model and questions. Seconds per answer stayed at 0.40 to 0.42.

In words: where the guess is taken barely matters. Lowering it from 70% to 50% cuts level 0's
overshoots from 60% to 46% of questions and moves "within one region" from 52% to 58%, but ROUGE-L
stays at 0.22 and short answers stay too long (median 82 tokens for one-region references at 50%).
Even at the lowest point level 0 still overshoots on nearly half the questions, and 40% of answers
end with too few regions. So the problem is not the guess point: level 0's distribution is too
spread out, and BLANK and MORE do not correct it. Fixing length needs training changes, not an
inference setting. 70% stays the default.

Cost: 1.7 hours on a g6e.2xlarge, about $4. The instance ended itself.

### Oracle length (`len-oracle`, finished 09:38 Central 2026-11-26)

The 1B NCM with level 0 replaced by each reference's true region count (MORE off, BLANK still on),
same 200 questions, against the 1B AR. Scored with `scripts/score_answers.py` (precision, recall,
bootstrap intervals). Run on an A10G (g5.xlarge) because no L40S was free; only the timings differ.

| | ROUGE-L [95%] | precision | recall | 1-region | 2-4 | 5-8 | 9-16 |
|---|---|---|---|---|---|---|---|
| NCM, own length guess | 0.222 [0.206, 0.237] | 0.242 | 0.236 | 0.20 | 0.23 | 0.24 | 0.21 |
| NCM, true length | 0.228 [0.212, 0.245] | 0.263 | 0.214 | 0.25 | 0.25 | 0.25 | 0.21 |
| AR | 0.234 [0.215, 0.254] | 0.262 | 0.246 | 0.30 | 0.23 | 0.25 | 0.22 |

AR minus NCM: 0.013 [0.000, 0.026] with its own guess, 0.006 [-0.008, 0.021] with the true length.

In words: a perfect length guess is worth only 0.006 overall, but 0.05 on one-region answers. It
also exposes the bigger length fault: even on a canvas of exactly the right size, BLANK trimmed
regions on 73 of 200 questions (1.7 regions on average), so recall fell from 0.236 to 0.214 while
precision rose to the AR's level. BLANK cuts real content; level 0's guess is the smaller problem.
Cutting today's answers to the reference's word count gains only 0.008 (0.222 to 0.230), so
trailing bloat is not where most of the gap is either. Most of the remaining gap is word quality.

Cost: about 35 minutes on a g5.xlarge, under $1. The instance ended itself.

### Why NCM's length goes wrong, and the fix (2026-11-26 evening)

Owner, about 15:05 Central: "do everything addressed by the advisor, also try finding out the length thing
for the ncm and fixing that". Probe: the 1B NCM's level 0 and level 1 on the 1,500 eval questions
(CPU, scratchpad `length_probe.py`, `lp1500.json`), on level 0's own canvas and on a right-sized one.

- Level 0 is a weak guess: its most likely count is exactly right on 23% of questions and it gives
  the true count 19% probability on average. At the 70th percentile it overshoots on 61% and
  undershoots on 19%.
- BLANK does not know where the answer ends. Its probability depends on how close a region is to
  the canvas end (0.26 for the last region, 0.17, 0.07, then 0.00 for every region further in),
  and hardly on where the answer really ends (0.09 one region before the true end, 0.14 at it).
  Training canvases are at most 3 regions too big (`CanvasMix.max_extra = 3`) and too big on 25%
  of examples, so level 1 learned "the last one to three regions might be spare" and nothing else.
- Level 0 overshoots by 4 or more regions on 17% of questions, out of anything training showed.
  There BLANK removes 1 of 5.2 spare regions on average; on overshoots of 1 to 3 it removes 0.7
  of 1.9. On right-sized canvases sampled BLANK still cuts 28% of answers, by 0.5 regions.
- The fine levels never see a spare region in training (they are trimmed first), so whatever
  BLANK leaves gets written full of text. That is the "one-sentence answers come out at 200
  tokens" failure.
- MORE is just as blind: on canvases that are too small it fires with probability 0.08, on the
  others 0.07.

In words: the length machinery is two guesses made from the question alone, and the second one
(BLANK) mostly encodes the training mix. This is the advisor's bottleneck point, confirmed.

The fix (b4d7005, `--pad-regions`, off by default so the BLANK model stays the comparison): on a
too-big SFT canvas the spare regions stay, level 1's target there is the code of an all-PAD
region, and every fine level learns to write PAD in them. Generation never trims; the answer ends
at the first PAD. A long canvas then costs padding instead of filler, as DESIGN.md assumed, and
every level, with a draft in front of it, can still end the answer earlier (code corruption
already trains later levels to overrule wrong level-1 codes). Training mix for it: 40% exact, 45%
too big by 1 to 8 regions, 15% too small (`--canvas-mix 0.4,0.45,0.15,8,2`), so level 0's real
overshoots are in range. Design choices to flag: no trimming at all (at batch 1 a bigger canvas
costs nothing, see `speed15`; at big batches it costs the padding), MORE kept as it is, and the
mix above. This is my version of the advisor's "stop decided after a draft exists"; a separate
stop-index head is not built.

Also built: a region-autoregressive NCM baseline (0d307cf): one region at a time with the question
plus the text so far as the prompt, stop at the first region holding a PAD; training data
`data/generator/sft-region` (3.38M one-region examples, mostly prompt). An LLM judge and BERTScore
(845355b, `scripts/judge_answers.py`: Qwen2.5-7B-Instruct, both answer orders, probabilities of A
and B averaged). `scripts/benchmark.py --models ncm` skips the AR.

Parameter and compute accounting (for the iso-parameter point):

| | parameters | used per generated token |
|---|---|---|
| AR | 134.5M (30 layers 106.2M, tied 49k embedding 28.3M) | one pass: about 0.27 GFLOP |
| NCM generator | 170.1M (same 30 layers 106.2M, prompt embedding 28.3M, 15 level heads 35.4M) | 268 positions per 32-token region: about 1.82 GFLOP |
| NCM tokenizer | 93.6M (codebooks 53.9M, decoder 20.9M, embedding 18.9M; frozen) | decoder only: about 0.04 GFLOP |

NCM does about 6.9x the AR's arithmetic per generated token (prompt reading is the same for both),
not the 10-30% DESIGN.md expected; it wins latency because those positions run in 16 parallel
passes. The extra 35.6M generator parameters are almost all the 15 per-level output heads, and
the transformer body is identical. The tokenizer adds 93.6M parameters and 602M training tokens
(18,360 steps x 32,768) that the AR does not have. Training tokens per model: pretraining 1B
(both), SFT 98M (both, equal-data runs).

Spot instances fail with `AuthFailure.ServiceLinkedRoleCreationNotPermitted`: the account needs the
EC2 Spot service-linked role, which the `smolncm-cloud` user may not create. The owner can create
it once from the laptop profile (`aws iam create-service-linked-role --aws-service-name
spot.amazonaws.com --profile smolncm`); that would allow two more GPUs at a time.

Running or queued at 16:00 Central (two GPUs at a time; NCM SFT runs out of memory on an A10G, so
the NCM jobs wait for an L40S, which had no capacity in any zone all afternoon):
- `ar-sft-big` (A10G, 17-hour cap, about 5 hours, about $5): the 1B AR with the 10B AR's SFT recipe
  (131,072 tokens per step by accumulation, 1,525 steps, 200M tokens), then 1,500 questions.
- `judge1500` (A10G, 4-hour cap, about 1 hour, about $1): judge and BERTScore on the three eval1500
  pairings.
- Waiting for an L40S, in order: `gen-pad` (the length fix, same SFT recipe as before, then 1,500
  questions at percentile 0.7 and 0.9 and with the true length; about 5 hours, $10) and
  `gen-region` (region-autoregressive baseline; about 5 hours, $10). Then the NCM with the 10B AR's
  SFT recipe (about 9.5 hours, $18) and MBR at 16 and 32 candidates on the best length setup.
- `gen-pad`'s first attempt (A10G) ran out of memory after 8 minutes (about $0.15).

### The pad-regions length fix, first result (`gen-pad`, finished 00:31 Central 2026-11-27, exit 0)

The 1B-pretrained NCM with `--pad-regions` and the 40 / 45 / 15 mix (up to 8 spare regions), old
small-batch SFT recipe (2,048 x 48,000, all steps finished), then 1,500 questions. One L40S, about
5.4 hours, about $10, plus two failed starts (out of memory: A10G about $0.15, L40S about $0.25).

| | ROUGE-L [95%] | change vs BLANK model, paired | precision | recall | 1-region | ends early / late |
|---|---|---|---|---|---|---|
| BLANK model (eval1500), percentile 0.7 | 0.222 [0.216, 0.228] | | 0.237 | 0.239 | 0.31 | 28% / 52% |
| padded, percentile 0.7 | 0.212 [0.206, 0.218] | -0.010 [-0.014, -0.007] | 0.253 | 0.207 | 0.28 | 54% / 28% |
| padded, percentile 0.9 | 0.213 [0.207, 0.219] | -0.009 [-0.012, -0.006] | 0.249 | 0.210 | 0.28 | 54% / 30% |
| padded, true length | 0.220 [0.214, 0.226] | -0.002 [-0.005, +0.002] | 0.272 | 0.200 | 0.33 | 51% / 0% |

In words: the fix moved the failure from too long to too short. With padding allowed, the model
now ends the answer early on about half the questions, even when given exactly the right canvas
(51%), so recall fell and ROUGE-L with it. It still does not know where the answer ends; it now
hedges by padding instead of by filling. A likely part of it is the sampling: level 1 picks each
region's code at temperature 1.0 on its own, so any region with a moderate chance of being padding
ends the answer there. `--pad-stop map` (bad5538) instead picks the one end point that best fits
all regions' padding probabilities; `pad-map` tests it on this model without retraining.
Confounds: the mix changed together with padding, and one run.

One end point instead of sampled padding (`pad-map`, Spot L40S, about 25 minutes, about $0.50,
finished 01:04 Central), same model and questions:

| padded model | ROUGE-L [95%] | vs BLANK model | vs sampled padding | ends early / late | regions exact / within 1 |
|---|---|---|---|---|---|
| map, percentile 0.7 | 0.215 [0.209, 0.221] | -0.007 [-0.010, -0.004] | +0.003 | 41% / 38% | 21% / 52% |
| map, percentile 0.9 | 0.213 [0.207, 0.219] | -0.009 [-0.012, -0.006] | +0.002 | 44% / 36% | 20% / 50% |
| map, true length | 0.223 [0.217, 0.229] | +0.001 [-0.003, +0.004] | +0.011 | 39% / 0% | 61% / 72% |
| map, percentile 0.7, 12 levels | 0.214 [0.208, 0.220] | -0.008 [-0.011, -0.006] | +0.002 | 42% / 37% | 21% / 51% |

In words: choosing one end point helps a little (most on right-sized canvases, where exact region
counts go from 49% to 61% and one-region answers score 0.34), but the padded model still trails the
BLANK model by 0.007 with its own length guess. Even on a right-sized canvas 39% of answers end
early, and those ends come from the fine levels writing PAD inside regions level 1 kept as content.
So the padding hedge is spread over every level, not just level 1. The BLANK model stays the best
length setup so far; the next length run waits for the large-batch SFT result (`gen-sft-big`),
since a better-trained model may place the end better under either scheme.

### Fewer levels, and the AR with large-batch SFT (`eval-a`, finished 00:29 Central 2026-11-27, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

One Spot L40S, about 1.5 hours, about $1.50; the instance ended itself. Same 1,500 questions.

Fewer levels without retraining: the 1B NCM stopped after its first K levels and decoded from there
(each level sees only the levels before it, so this is the same model a K-level schedule would
give, apart from how the shared weights were spent). Change against all 15 levels, paired:

| levels | positions per region | NCM compute vs AR | ROUGE-L [95%] | change vs 15 [95%] | doubled words |
|---|---|---|---|---|---|
| 15 | 268 | 6.9x | 0.222 [0.216, 0.228] | | 6.2% |
| 13 | 204 | 5.3x | 0.222 [0.216, 0.228] | -0.000 [-0.001, +0.000] | 6.3% |
| 12 | 172 | 4.4x | 0.222 [0.216, 0.227] | -0.001 [-0.001, -0.000] | 6.4% |
| 11 | 140 | 3.6x | 0.218 [0.212, 0.224] | -0.004 [-0.005, -0.003] | 6.7% |
| 10 | 108 | 2.8x | 0.212 [0.206, 0.218] | -0.010 [-0.011, -0.008] | 8.6% |

In words: the last three levels do nothing measurable. Stopping at 12 levels cuts NCM's compute by
36% (6.9x to 4.4x the AR's per token) for a ROUGE-L change of 0.001; at 11 the cost is 0.004, at
10 it is 0.010 and doubled words start to climb. The generator was never accurate enough at those
levels (36-46% of codes right) to use what the tokenizer could still add there. 12 levels is the
candidate for the shorter schedule.

The 1B AR with the 10B AR's SFT recipe (`ar-sft-big`, 131,072-token batches, 1,525 steps, 200M
tokens): ROUGE-L 0.248 [0.240, 0.256] against 0.237 with the small-batch recipe, +0.012 [+0.004,
+0.019] paired. Precision rose from 0.261 to 0.323 and answers got shorter (median 0.90x the
reference); 18% still loop to the 512-token limit. By reference length 0.37 / 0.29 / 0.27 / 0.21.
Against the 1B NCM with the old small-batch SFT the gap is now 0.026 [0.019, 0.034], but that is
not like for like: the NCM with the same recipe (`gen-sft-big`) is running.

### Speed of fewer levels (`speed-levels`, finished 03:14 Central 2026-11-27, exit 0)

One Spot L40S, about 2 hours with compilation, about $3.20; the instance ended itself. Random
weights, bf16, both models compiled (AR on a static KV cache), 60-token prompt, as in `speed15`.
Seconds per batch, with NCM's speedup over the AR in brackets:

| batch | answer tokens | AR | 15 levels | 13 | 12 | 11 | 10 | 15 / 12 |
|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0.281 | 0.256 (1.1x) | 0.225 (1.2x) | 0.182 (1.5x) | 0.168 (1.7x) | 0.146 (1.9x) | 1.40 |
| 1 | 128 | 1.146 | 0.278 (4.1x) | 0.217 (5.3x) | 0.195 (5.9x) | 0.171 (6.7x) | 0.150 (7.6x) | 1.42 |
| 1 | 512 | 4.476 | 0.253 (17.7x) | 0.215 (20.8x) | 0.208 (21.5x) | 0.174 (25.7x) | 0.150 (29.8x) | 1.22 |
| 16 | 32 | 0.305 | 0.272 (1.1x) | 0.238 (1.3x) | 0.198 (1.5x) | 0.186 (1.6x) | 0.159 (1.9x) | 1.38 |
| 16 | 128 | 1.197 | 0.315 (3.8x) | 0.254 (4.7x) | 0.231 (5.2x) | 0.213 (5.6x) | 0.185 (6.5x) | 1.37 |
| 16 | 512 | 4.810 | 0.956 (5.0x) | 0.763 (6.3x) | 0.676 (7.1x) | 0.581 (8.3x) | 0.479 (10.0x) | 1.42 |
| 64 | 32 | 0.361 | 0.300 (1.2x) | 0.260 (1.4x) | 0.225 (1.6x) | 0.214 (1.7x) | 0.180 (2.0x) | 1.33 |
| 64 | 128 | 1.423 | 0.945 (1.5x) | 0.750 (1.9x) | 0.668 (2.1x) | 0.570 (2.5x) | 0.469 (3.0x) | 1.42 |
| 64 | 512 | 5.703 | 3.826 (1.5x) | 3.011 (1.9x) | 2.642 (2.2x) | 2.252 (2.5x) | 1.860 (3.1x) | 1.45 |

In words: yes, fewer levels speed things up at large batches too, by about as much as the compute
saved. At batch 64 with long answers the GPU is busy computing, so 12 levels (172 positions per
region instead of 268, 36% fewer) runs 1.45x faster, close to the 1.56x the position count allows.
That lifts NCM's lead over the AR there from 1.5x to 2.2x. At batch 1 the time is mostly fixed cost
per pass, so the gain is similar (1.2-1.4x) but comes from running 13 passes instead of 16. Since 12
levels lost only 0.001 ROUGE-L (`eval-a`), the shorter schedule is close to free speed; 10 levels
reaches 3.1x at batch 64 but costs 0.010 ROUGE-L. Random weights, so answer length is fixed and
quality is not measured here.

### The 600M AR with large-batch SFT (`ar600-sft-big`, finished 03:42 Central 2026-11-27, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

The 600M-token AR fine-tuned with the standard recipe (131,072 tokens x 1,525 steps, all steps
finished), then the 1,500 questions in four shards. One Spot A10G, about 4.7 hours, about $4; the
instance ended itself. Eval loss 1.380 (the 1B AR with the same recipe: 1.337). Paired on the same
questions:

| | ROUGE-L [95%] | precision | recall | hits 512 limit | by length |
|---|---|---|---|---|---|
| NCM 600M, small-batch SFT (eval1500) | 0.219 [0.213, 0.225] | 0.237 | 0.233 | 0% | 0.274 / 0.225 / 0.237 / 0.198 |
| AR 600M, small-batch SFT (eval1500) | 0.244 [0.237, 0.251] | 0.266 | 0.258 | 19% | 0.340 / 0.257 / 0.262 / 0.217 |
| AR 600M, large-batch SFT | 0.260 [0.252, 0.268] | 0.307 | 0.271 | 20% | 0.477 / 0.281 / 0.269 / 0.222 |
| AR 1B, large-batch SFT (eval-a) | 0.248 [0.240, 0.256] | 0.323 | 0.247 | 18% | 0.366 / 0.286 / 0.266 / 0.208 |

Paired changes: large over small batch at 600M +0.015 [+0.008, +0.022]; 600M over 1B, both
large batch, +0.011 [+0.005, +0.018]; against the small-batch 600M NCM +0.040 [+0.034, +0.047]
(not like for like; `gen600-sft-big` is running).

In words: the large-batch recipe helps the 600M AR about as much as the 1B one (+0.015 against
+0.012). The surprise is that the 600M AR now scores above the 1B AR, although its eval loss is
worse. Almost half of the gap sits in the 64 questions with one-region references: there the 1B AR
runs to the 512-token limit on 19% of them against 5% for the 600M AR, and a looping answer to a
15-token question scores near zero. The 1B AR also writes shorter answers overall (0.90x the
reference against 1.00x), trading recall for precision. One SFT run each, so the order of the two
ARs may be seed noise as much as a real effect; the eval loss says the 1B AR is the better model.
For the NCM-vs-AR comparison, the fair pairs are each NCM against the AR with the same pretraining
tokens and the same SFT recipe.

### The 1B NCM with large-batch SFT (`gen-sft-big`, finished 05:37 Central 2026-11-27, exit 0)

The 1B-pretrained NCM fine-tuned with the standard recipe (131,072 tokens x 1,525 steps, 64
micro-batches of 2,048, lr 6e-4, all steps finished), BLANK length machinery unchanged, then the
1,500 questions at percentile 0.7 and 15 levels. One on-demand L40S, about 7 hours, about $13; the
instance ended itself. This is the like-for-like partner of `ar-sft-big`: same pretraining tokens,
same SFT data, same recipe.

| | ROUGE-L [95%] | precision | recall | doubled words | length vs reference | by length |
|---|---|---|---|---|---|---|
| NCM 1B, small-batch SFT (eval1500) | 0.222 [0.216, 0.228] | 0.237 | 0.239 | 6.2% | 1.03x | 0.307 / 0.223 / 0.237 / 0.202 |
| NCM 1B, large-batch SFT | 0.243 [0.237, 0.250] | 0.250 | 0.259 | 5.6% | 1.07x | 0.356 / 0.258 / 0.260 / 0.213 |
| AR 1B, large-batch SFT (eval-a) | 0.248 [0.240, 0.256] | 0.323 | 0.247 | 3.1% | 0.90x | 0.366 / 0.286 / 0.266 / 0.208 |

Paired: large over small batch for the NCM +0.021 [+0.018, +0.025]; AR minus NCM, both large
batch, +0.005 [-0.003, +0.013].

In words: the recipe helped the NCM almost twice as much as the AR (+0.021 against +0.012), and the
gap between them at 1B is now 0.005 and no longer clear of zero; it was 0.015 with the old recipe.
The NCM now has the higher recall and wins the longest-reference bucket; the AR keeps its lead in
precision, partly because 18% of its answers loop to the limit and are cut there, while the NCM
never runs away. Length placement barely moved: answers end early on 26% of questions (was 28%)
and late on 51% (was 52%), regions exact 23% (was 20%), within one 57% (was 49%). In the training
eval, level 0 gets the region count within one on 73% of examples (was 54%) and MORE is right
80% of the time (was 42%), but exact counts stayed at 29% (was 32%). So the gain comes from what
the model writes, not from where it ends, and length is still the main open fault.

Disclosed gaps for this pair: one SFT run each; the NCM costs about 6.9x the AR's FLOPs per answer
token at 15 levels (4.4x at 12); the NCM benchmark ran one process, the AR four shards (does not
change the answers). The 600M pair waits on `gen600-sft-big`.

### The 600M NCM with large-batch SFT (`gen600-sft-big`, finished 07:43 Central 2026-11-27, exit 0)

The 600M-pretrained NCM with the standard recipe (all 1,525 steps), otherwise as `gen-sft-big`. One
on-demand L40S, about 7 hours, about $13; the instance ended itself. Partner of `ar600-sft-big`.

| | ROUGE-L [95%] | precision | recall | doubled words | by length |
|---|---|---|---|---|---|
| NCM 600M, small-batch SFT (eval1500) | 0.219 [0.213, 0.225] | 0.237 | 0.233 | 6.4% | 0.274 / 0.225 / 0.237 / 0.198 |
| NCM 600M, large-batch SFT | 0.239 [0.232, 0.245] | 0.243 | 0.256 | 6.2% | 0.349 / 0.256 / 0.252 / 0.210 |
| AR 600M, large-batch SFT | 0.260 [0.252, 0.268] | 0.307 | 0.271 | 2.6% | 0.477 / 0.281 / 0.269 / 0.222 |

Paired: large over small batch for the NCM +0.019 [+0.016, +0.023]; AR minus NCM, both large
batch, +0.021 [+0.015, +0.027] (was 0.025 with the old recipe). Length: ends early 27% (was 29%),
late 51% (was 51%), regions exact 22%, within one 56% (was 51%).

In words: the recipe gives the 600M NCM about the same lift as the 1B one (+0.019 against +0.021),
but at 600M the AR gained just as much, so the gap barely closed and stays clear of zero. Most of
the 600M AR's edge over the 1B AR sits in the shortest answers (0.477 on one-region references,
against 0.349 for this NCM and 0.366 for the 1B AR), the bucket where looping decides the score; on
the other three buckets this pair is 0.025, 0.017 and 0.012 apart. Equal-recipe gaps, AR minus NCM:
0.021 at 600M tokens, 0.005 at 1B tokens. The NCM closes on the AR with more pretraining in both
recipes, but with one SFT run per model the 600M AR's strong short answers may be partly luck.
Length placement again barely changed with the recipe.

### Owner decisions, 2026-11-27 morning, and what was launched

- "let's stop at 12 levels for now and queue retraining": benchmark jobs pass `--levels 12` from
  here on. The 15-level tokenizer decoded from its first 12 levels (`ceil12`, Spot A10G, about
  $0.30) rebuilds 99.45% of tokens but only 52% of answers word for word (all 15: 99.93% / 93%;
  11 levels 97.5% / 15%; 10 levels 92.7% / 3%), ROUGE-L 0.990 against the original. That loss is
  too big to build on, so `gen-12lv` retrains everything with the 12-level schedule: tokenizer
  (fine-15lv's recipe, all 30,000 steps where fine-15lv stopped at 18,360; it stops if its ceiling
  is under 99.5% of tokens), 1B-token generator pretraining as `gen-full1b`, standard SFT, then
  1,500 questions. Spot L40S, 46-hour cap, about 33 hours and $52 expected, launched 09:27 Central.
- Canvas mix from level 0's real errors, "but i don't want to overfit" (a7c5365):
  `scripts/level0_offsets.py` measures level 0's canvas size minus the answer's true region count
  on 4,000 held-out answers, leaving out the 1,500 benchmark rows, and blends that half and half
  with the old 60 / 25 / 15 mix, tails clipped to -4 / +8. `--canvas-offsets` trains on it.
  The script reproduces the benchmark's level-0 picks (40 of 40 checked).
- Second SFT seed for the 600M AR (`ar600-sft-seed1`, `--seed 1` changes the data order only):
  Spot A10G, about 5 hours, about $4.50, launched 09:23 Central.
- Spot G quota is now 32 vCPUs (up to 8 single-GPU jobs at once); the on-demand G (32) and P (96)
  requests are still open.

### Distillation from the 1B AR (`gen-kd`, finished 12:40 Central 2026-12-02, exit 0): +0.014 ROUGE-L, perplexity 46.6 to 26.2

Owner, 2026-12-01: "well if training based on an AR is the only way out might as well try it?"
This reverses the earlier ruling against leaning on an AR, for training only. Inference does not
change, so the speed does not change.

What is being built is sequence-level distillation: the 1B AR answers every one of the 444k SFT
training questions, and its answers replace the dataset's answers as the canvases the NCM is
fine-tuned on. Validation during training and the benchmark stay on the dataset's own answers, so
the scores stay comparable with every other row.

Three choices are mine, because the dialog that asked the owner closed unanswered. Each is the
owner's to change, and the teacher answers are stored once so the second and third can be changed
without answering again:

| choice | used | alternatives |
|---|---|---|
| teacher | 1B AR, SFT seed 1 (`runs/ar-sft-seed1/sft/model`, ROUGE-L 0.298 with its start token visible, 0.262 as first benchmarked; same pretraining text as the NCM) | the 10B AR from `runs/node-run-1` (stronger, but then the NCM has learned from text it never saw) |
| where the teacher runs to the 512-token limit | keep the dataset's answer for that question | drop the question; or train on both answers for every question |
| decoding | greedy, start token visible as in training | sampled (0.6, top-p 0.9) |

Code: `smolncm/distill.py`, `scripts/distill_answers.py` (answers in chunks of 4,096 questions,
shortest prompt first; a finished chunk is skipped, so machines share the work and a stopped one
resumes), `scripts/build_distilled_sft.py`, `tests/test_distill.py`. A batch holds prompts of one
length only, so nothing is padded and a batched answer should be the answer the AR gives alone.

The check that was meant to prove that: on the 1,500 benchmark questions, the teacher's
validation answers must equal the answers saved by this AR's benchmark run
(`runs/kd-t1b-a/val-check.txt`). It came back at 00:44 Central 2026-12-02 and failed: "same
text 1.9%, same hit-limit flag 79.5%, teacher hit the limit on 6.8% of 23401 val questions". The
cause is in the benchmark, not the teacher (see the note at the top of this file): the benchmark
hid the AR's start token, the teacher shows it, as training did. With the benchmark call fixed,
the real model gives the teacher's answers token for token (8 of 8 questions run locally). So the
teacher answers stand, and they come from the AR run the way it was trained, which loops a third
as often. The full form of the check ran in `ar-rebench-a` (02:12 Central): the fixed benchmark's
answers equal the teacher's on 1,500 of 1,500 questions.

Pace and cost, corrected. I first quoted 3 to 5 hours and $6 to $10; that was wrong. Short prompts
go at about 10 minutes per chunk on an A10G (1,600 to 2,200 answer tokens per second). Long
prompts are far slower, because few questions share a prompt length and the batches shrink to one
or two rows: chunk 108 of 109 (prompts of 477 to 786 tokens) took 58 minutes at 203 tokens per
second. The whole set took about 26 machine-hours on A10Gs, about $26 on demand: `kd-t1b-a` and `-b`
from the short end and `-c` and `-d` from the long end (22:27 and 23:06 Central 2026-12-01),
`-e` for 20 minutes (stopped to free its slot for `ar-rebench-a`), and two finishers `-f` and
`-g` on the last ten chunks (04:33 to 05:12 Central 2026-12-02), launched when `-b` and `-d` ran
out of work and were stopped. All 109 chunks were complete at 05:12; `runs/kd-t1b-f/train` holds
the full set. Every teacher machine has ended. The first SFT launch (05:15) found no L40S on
demand in any zone; the retry at 05:24 got an on-demand g6e.xlarge (`gen-kd`, 12 h cap).

The set as built: 443,941 questions, 412,686 with the teacher's answer (93.0%), 31,255 where the
teacher ran to the limit keep the dataset's answer, none dropped. It holds 98.4M canvas tokens
against 107.7M in the original set, because the teacher's answers are shorter, so the same 1,525
steps of 131,072 tokens pass over it 2.03 times where the plain SFT passes 1.86 times. Step 50
at 05:54 Central, 6,900 tokens per second: training should end about 13:40 and the job, with
its two benchmarks and perplexity, about 14:00 Central, about $16.

Result. All 1,525 SFT steps finished; one on-demand g6e.xlarge for 7.3 hours, about $13.50,
ended itself. Same 1,500 questions, 12 levels, official scorer; the only change from the plain
NCM is the answers it was fine-tuned on.

| answers | ROUGE-L [95%] | precision / recall | doubled words | length | perplexity | by reference length |
|---|---|---|---|---|---|---|
| plain NCM 1B, level 0's guess | 0.242 [0.236, 0.249] | 0.250 / 0.258 | 5.9% | 1.01x | 46.6 | 0.356 / 0.257 / 0.260 / 0.212 |
| distilled NCM, level 0's guess | 0.257 [0.250, 0.264] | 0.292 / 0.258 | 4.7% | 0.96x | 26.2 | 0.443 / 0.278 / 0.269 / 0.220 |
| plain NCM, true length | 0.255 [0.248, 0.262] | 0.279 / 0.243 | 5.8% | 0.88x | 49.5 | 0.467 / 0.276 / 0.268 / 0.215 |
| distilled NCM, true length | 0.267 [0.260, 0.275] | 0.300 / 0.253 | 4.8% | 0.89x | 27.1 | 0.487 / 0.296 / 0.280 / 0.224 |
| teacher (1B AR seed 1) | 0.298 [0.290, 0.306] | 0.346 / 0.299 | 1.1% | 0.97x | 7.2 | 0.501 / 0.341 / 0.310 / 0.251 |

Paired: distilled minus plain +0.014 [+0.011, +0.018]; at true length +0.012 [+0.008, +0.016];
teacher minus distilled 0.041 [0.036, 0.046] (teacher minus plain 0.056 [0.050, 0.062]).
Agreement with the teacher's own answer on each question (ROUGE-L against the teacher's text):
distilled 0.340, plain 0.256, the other AR seed 0.409.

In words: this is the first training change that helps on every measure at once. The gain is all
precision: the distilled model writes slightly shorter answers with fewer wrong words, recall
does not move, and the largest gain is on the shortest answers (0.36 to 0.44), where the plain
model was furthest behind the AR. Its text is much more predictable to an outside model
(perplexity nearly halved) and it doubles fewer words, where guidance and rollout each bought
their ROUGE-L with more doubled words. It closes about a quarter of the ROUGE-L gap to the AR
(0.056 to 0.041); the text is still about three and a half times less predictable than the AR's. It beats
plain guidance (+0.011 to +0.013 at twice the passes) at no cost at inference, and is 0.005
under the best setting so far (rollout plus guidance 1.5, 0.262), which it has not been combined
with.

To disclose with it: the teacher saw the same pretraining text and SFT questions, so no new text
enters, but the NCM now depends on a trained AR; the distilled set is shorter, so the same steps
make 2.03 passes over it against 1.86; one SFT seed; the three teacher choices in the table above
are mine.

Judge (`judge-kd`, ended 14:16 Central, exit 0, A10G for about an hour, about $1, ended itself;
same judge and settings):

| pairing | distilled preferred [95%] | distilled wins / other wins / split | BERTScore distilled / other | plain NCM in its place |
|---|---|---|---|---|
| distilled vs AR seed 1 (the teacher) | 0.23 [0.21, 0.24] | 6% / 61% / 33% | 0.13 / 0.28 | 0.19 |
| distilled vs AR seed 0 | 0.22 [0.21, 0.24] | 6% / 62% / 33% | 0.13 / 0.28 | 0.19 |
| distilled vs plain NCM | 0.54 [0.53, 0.55] | 26% / 17% / 57% | 0.13 / 0.10 | |

In words: the judge agrees with the scores. It prefers the distilled answer to the plain one more
clearly than it preferred guidance (0.53) or rollout (0.51), and against the AR the NCM moves
from 0.19 to 0.22-0.23, the first move there larger than 0.02. The AR still wins six questions
in ten outright and the NCM about one in seventeen.

Guidance on the distilled model (owner, 2026-12-02: "try guidance on the distilled model";
`gen-kd-cfg`, ended 14:44 Central, exit 0, A10G for 1.4 hours, about $1.40, ended itself).
Inference only, twice the passes, same 1,500 questions at 12 levels:

| answers | ROUGE-L [95%] | precision / recall | doubled words | length | perplexity | vs unguided distilled, paired |
|---|---|---|---|---|---|---|
| distilled, no guidance | 0.257 [0.250, 0.264] | 0.292 / 0.258 | 4.7% | 0.96x | 26.2 | |
| distilled, guidance 1.5 | 0.267 [0.260, 0.275] | 0.292 / 0.276 | 5.4% | 1.01x | 24.4 | +0.010 [+0.008, +0.013] |
| distilled, guidance 2.0 | 0.268 [0.261, 0.275] | 0.284 / 0.284 | 5.7% | 1.05x | 25.3 | +0.011 [+0.008, +0.014] |
| rollout + guidance 1.5 (best before) | 0.262 | 0.259 / 0.290 | 8.9% | 1.07x | | |

Guidance 1.5 against 2.0: -0.001 [-0.003, +0.002], no difference. Teacher minus distilled with
guidance: 0.031 [0.026, 0.036] at 1.5, 0.030 [0.025, 0.035] at 2.0. Distilled with guidance 2.0
minus rollout with guidance 1.5: +0.006 [+0.002, +0.010]. Judge on guidance 1.5: against the
teacher 0.23 [0.22, 0.25] (6% / 61% / 33%; unguided 0.23), against the unguided distilled model
0.51 [0.50, 0.53] (18% / 16% / 66%); BERTScore 0.14.

In words: guidance stacks with distillation on ROUGE-L, by about the same +0.010 it gives the
plain model, and again it is recall from longer answers with a few more doubled words. 0.267 is
the best NCM score so far and the cleanest of the top settings (5.4% doubled words against 8.9%
for rollout plus guidance), and the gap to the AR is 0.031, down from 0.056. But the judge does
not see the guided answers as better: 0.51 against the unguided ones and no change against the
AR. So distillation is what the reader notices; guidance on top buys overlap, not preference,
at twice the passes. 1.5 is enough: 2.0 adds nothing.

### The NCM on 2B tokens (`gen-full2b`, finished 12:22 Central 2026-12-01, exit 0; second seed `gen2b-sft-seed1`, 13:30)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

The third data size: the 1B recipe on 2B tokens of the same mix in one pass (488,280 steps), the
15-level tokenizer, then the standard large-batch SFT, seeds 0 and 1. One on-demand L40S for 108.7
hours (about $202) and one on-demand g6e.2xlarge for 7.1 hours for the second seed (about $16);
both instances ended themselves. Pretraining eval loss by level is a little lower than at 1B at
every level (level 1: 6.27 against 6.25 is the one exception).

| NCM, large-batch SFT | 600M | 1B | 2B |
|---|---|---|---|
| ROUGE-L, seed 0 / 1 (15 levels) | 0.239 / 0.239 | 0.243 / 0.242 | 0.244 / 0.242 |
| seed mean | 0.239 | 0.242 | 0.243 |
| AR seed mean, same text | 0.264 | 0.255 | 0.202 |
| AR - NCM, seed means, paired [95%] | +0.025 [+0.020, +0.030] | +0.013 [+0.007, +0.019] | -0.041 [-0.048, -0.035] |

NCM 2B against 1B, seed means paired: +0.001 [-0.001, +0.003]; against 600M +0.004 [+0.003,
+0.006]. At 12 levels the 2B seeds score 0.243 / 0.242. Seed 0: precision 0.253, recall 0.258,
doubled words 5.2%, length 1.06x the reference.

At 2B, by whether the AR loops (658 questions where neither 2B AR seed runs to the 512 limit,
842 where at least one does): NCM 0.272 against AR 0.270 where the AR stops; 0.221 against 0.149
where it loops.

In words:
- More text no longer helps NCM: 0.239, 0.242, 0.243. From 1B to 2B the gain is +0.001 and not
  distinguishable from zero. Whatever limits it is not the amount of pretraining text.
- The 2B documents are not the problem behind the AR's fall. NCM trained on the same documents
  does not get worse, so the AR's 0.202 is the AR's own failure: it loops on more than half the
  questions (at least one seed), and on those it scores 0.149.
- So at 2B NCM is ahead of the greedy AR by 0.041 on ROUGE-L, but that lead is the AR looping,
  not NCM improving. Where the AR stops properly the two are level (0.272 against 0.270); note
  that this subset shrinks as the AR loops more, so it is an easier subset at 2B than at 1B.
- For the paper: the size series now shows the gap going +0.025, +0.013, -0.041 with NCM flat
  throughout. It should be shown with the AR's looping rate beside it (17-20%, 18-20%, 38-39%),
  and with the repetition-penalty AR at 2B (0.209 / 0.207, `ar2b-guard`), which does not rescue it.

Judge and perplexity (`judge-r2b`, A10G, finished 16:57 Central 2026-12-01, 3.2 hours, about $3,
instance ended itself; the 15-level answers, as at 600M and 1B):

| pairing | NCM preferred [95%] | NCM wins / AR wins / split | where the AR stops | where the AR hits the limit |
|---|---|---|---|---|
| NCM seed 0 vs AR seed 0 | 0.44 [0.42, 0.45] | 20% / 33% / 48% | 0.36 (913) | 0.56 (587) |
| NCM seed 1 vs AR seed 1 | 0.44 [0.43, 0.46] | 21% / 33% / 47% | 0.40 (934) | 0.53 (566) |
| NCM seed 0 vs AR seed 1 | 0.46 [0.44, 0.48] | 21% / 31% / 48% | 0.42 (934) | 0.53 (566) |
| NCM seed 1 vs AR seed 0 | 0.43 [0.41, 0.44] | 20% / 35% / 45% | 0.36 (913) | 0.54 (587) |

Mean 0.44 (600M 0.30, 1B 0.31). Perplexity under GPT-2 large: NCM 45.5 / 42.3 (1B: 46.6 at 12
levels), AR 4.6 / 4.3 (1B: 5.9 / 5.7; a looped answer is very predictable, so lower is not
better here).

In words: the judge still prefers the 2B AR, though less than at 1B. Where the AR stops on its
own the judge prefers it about as before (NCM 0.38 pooled); where it runs to the 512-token limit
the judge is close to even (NCM 0.54), so it does not punish a looping answer the way ROUGE-L
does (0.149 against 0.221). The two metrics disagree on the sign at 2B: ROUGE-L has NCM ahead by
0.041, the judge has the AR ahead. Both belong in the paper beside the looping rate.

The four reports were rebuilt from the saved verdicts with `win_rate` from
`scripts/judge_answers.py`: the judge finished every pairing, then the BERTScore step crashed on
an empty AR answer (`RobertaTokenizer has no attribute build_inputs_with_special_tokens`), so
there is no BERTScore at 2B and no `report.json` on S3 for these four.

Not done: a sampled 2B AR; BERTScore at 2B.

### Rollout training, all four runs (`gen-roll-pr`, `gen-roll-gr`, `gen-roll-pt`, `gen-roll-gt`; last finished 03:50 Central 2026-12-02)

Note 2026-12-02: the comparisons with the AR in this section (seed-mean gaps, the judge against
the AR seeds, "level with the greedy 1B AR") used AR answers made with the start token hidden.
Against the corrected 1B AR the rollout model is 0.044 behind and rollout + guidance 1.5 is 0.036
behind, judge 0.21 (top of this file). The comparisons with the plain NCM stand.

Owner, 2026-11-30: "let's try these", with both feeds and both targets ("both, compare"). SFT
of the 1B generator with levels 5 to 11 fed the model's own greedy picks in place of true codes
with random swaps (92e014d): the picks come from one extra pass on the true canvas (`pass`) or
from generating level by level as at inference (`generate`); each later level is graded on the
true code or on the code that best repairs its canvas (`repair`). Levels 1-4 keep the true plan
with the usual corruption. Same pretrained model, recipe and seed as `gen-sft-big`. Rollout SFT
runs 2.1 times slower than plain SFT (about 15 hours on an L40S). The first launch went onto
A10Gs for lack of L40S and ran out of memory at step one (under $1 lost); relaunched on L40S.
`gen-roll-gr` on-demand g6e.2xlarge, about $34; `gen-roll-pr` Spot g6e.xlarge. Both instances
ended themselves. The two true-code runs (`gen-roll-pt`, `gen-roll-gt`) were Spot-interrupted at
step 950; `gen-roll-pt` resumed 13:40 Central on demand (g6e.2xlarge) and finished 21:28 Central
2026-12-01, exit 0, 7.8 hours, about $17, instance ended itself. `gen-roll-gt` resumed 18:24
Central on Spot and was reclaimed again about 21:00 at step 1,000 of 1,525; it is waiting for an
L40S (none free on demand or Spot at 22:20).

The check stated beforehand: perplexity below the plain NCM's 46.6 with ROUGE-L holding or rising.

| SFT | ROUGE-L | change vs plain, paired [95%] | true length | precision / recall | doubled words | perplexity | length / reference |
|---|---|---|---|---|---|---|---|
| plain (`gen-sft-big`, 12 levels) | 0.242 | | 0.255 | 0.250 / 0.258 | 5.9% | 46.6 | 1.07x |
| pass + repair (`gen-roll-pr`) | 0.254 | +0.012 [+0.009, +0.014] | 0.264, +0.009 [+0.006, +0.012] | 0.259 / 0.272 | 8.6% | 49.8 | 1.08x |
| pass + true (`gen-roll-pt`) | 0.248 | +0.005 [+0.003, +0.008] | 0.260, +0.005 [+0.002, +0.008] | 0.256 / 0.264 | 9.6% | 53.4 | 1.07x |
| generate + repair (`gen-roll-gr`) | 0.204 | -0.039 [-0.042, -0.035] | 0.215 | 0.214 / 0.212 | 31.5% | 103 | 1.10x |
| generate + true (`gen-roll-gt`) | 0.196 | -0.046 [-0.050, -0.043] | 0.204, -0.051 [-0.055, -0.048] | 0.212 / 0.201 | 36.5% | 97.9 | 1.06x |

Against the 1B AR seed mean, `gen-roll-pr` trails by +0.001 [-0.005, +0.007] (plain: +0.013).
On the 1,036 questions where neither 1B AR loops: plain 0.252, `gen-roll-pt` 0.256,
`gen-roll-pr` 0.262, AR 0.287. `gen-roll-pt` trails the AR seed mean by +0.007 [+0.001, +0.013].

In words:
- One extra pass with the repairing code is the first training change that moves ROUGE-L: +0.012,
  with precision and recall both up and answers no longer. The model gets more of the right
  content onto the page. On ROUGE-L it is now level with the greedy 1B AR on all questions, and
  has closed about a third of the gap where the AR does not loop.
- It fails the check as stated: the text is not more fluent. Doubled words rise from 5.9% to
  8.6% and perplexity from 46.6 to 49.8. So it fixes what the fine levels write about, not how
  smoothly they write it. The judge does not reward it (below).
- Full generation with the repairing code breaks the model: a third of words doubled. Not
  explained yet; the true-code runs will show whether the feed or the target is at fault.
- Guidance gained a similar amount by a different route (recall only, longer answers);
  the two add up in part (below).
- With one extra pass as the feed, the target matters: graded on the true code the gain is
  +0.005, less than half of the repairing code's +0.012 (difference 0.006 [0.004, 0.009]), and
  the text is rougher still (9.6% doubled words, perplexity 53.4). So feeding the model its own
  picks helps a little by itself, and asking it to repair what it was fed is where most of the
  gain comes from. Neither target improves fluency. This also says the repairing target is not
  what broke the full-generation run; that points at the feed, which `gen-roll-gt` will confirm.
- `gen-roll-gt` confirms it (finished 03:50 Central 2026-12-02, exit 0; on demand g6e.xlarge for
  5.4 hours after two Spot interruptions, about $10, instance ended itself). Fed its own
  level-by-level generation and graded on the true code, the model loses 0.046 ROUGE-L, more
  than a third of adjacent words are doubled and the text is twice as unpredictable as the
  plain model's. That is the same breakage as with the repairing code (0.008 worse still,
  [0.006, 0.010]), so the cause is the feed: a canvas generated from scratch is too far from
  the true answer for the true code, or its repair, to be a learnable target at this model
  size. Of the four runs only the one-extra-pass feed helps, and the repairing code is its
  better target. All four are done.

Judge and guidance on `gen-roll-pr` (`judge-r2b`, finished 16:57 Central 2026-12-01):

| pairing | NCM / first model preferred [95%] | wins / losses / split |
|---|---|---|
| rollout vs AR 1B seed 0 | 0.33 [0.32, 0.35] (plain NCM: 0.33) | 12% / 47% / 41% |
| rollout vs AR 1B seed 1 | 0.31 [0.30, 0.33] (plain NCM: 0.31) | 10% / 48% / 41% |
| rollout vs plain NCM | 0.51 [0.50, 0.52] | 19% / 17% / 64% |
| rollout + guidance 2.0 vs AR 1B seed 0 | 0.35 [0.33, 0.36] | 13% / 44% / 43% |
| rollout + guidance 2.0 vs plain NCM | 0.53 [0.52, 0.54] | 22% / 17% / 61% |

| `gen-roll-pr`, 12 levels | ROUGE-L | vs plain, paired [95%] | vs rollout alone | precision / recall | doubled words | perplexity | length / reference | AR 1B seed mean minus this |
|---|---|---|---|---|---|---|---|---|
| no guidance | 0.254 | +0.012 [+0.009, +0.014] | | 0.259 / 0.272 | 8.6% | 49.8 | 1.08x | +0.001 [-0.005, +0.007] |
| guidance 1.5 | 0.262 | +0.020 [+0.017, +0.023] | +0.008 [+0.005, +0.011] | 0.259 / 0.290 | 8.9% | 45.1 | 1.14x | -0.007 [-0.013, -0.001] |
| guidance 2.0 | 0.257 | +0.014 [+0.011, +0.018] | +0.003 [+0.000, +0.005] | 0.248 / 0.291 | 9.9% | 47.0 | 1.17x | -0.002 [-0.008, +0.004] |

In words:
- The judge does not reward the rollout gain. It prefers the rollout answer to the plain one
  0.51 to 0.49, barely off even, and against either AR seed the rollout model sits exactly where
  the plain NCM did. The extra right words ROUGE-L counts do not make the answers read better.
- Rollout and guidance add up on ROUGE-L, partly: guidance 1.5 adds +0.008 on top of rollout's
  +0.012 (on the plain model it added +0.011). At 0.262 this is the first NCM setting ahead of
  the greedy 1B AR seed mean on ROUGE-L, by 0.007 [0.001, 0.013], and equal to the better AR
  seed. It costs twice the passes (about 8x faster than the AR instead of 15x) and the gain is
  recall from longer answers (1.14x the reference), with 8.9% of words doubled. (Speed as
  measured on the plain model in `yardstick2`, against the sampled AR.)
- Guidance 2.0 is past the best point on this model: precision drops and doubled words reach 9.9%.
- The judge still prefers the AR about two to one with both stacked (NCM 0.35 at guidance 2.0).
  So ROUGE-L parity is reached on content overlap, not on how the answers read. Guidance 1.5 on
  the rollout model was not judged.

Not done yet: the judge on guidance 1.5; a second seed; rollout in
pretraining.

### An outside review, and what was run from it (2026-11-30 and 2026-12-01)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

The owner passed on two outside reviews of this file. What was checked, by claim:

- Right, and acted on: the AR's drop from 600M to 1B (`ar-audit` below, headline corrected); the
  AR was only ever decoded greedily (`yardstick`); guidance was only tried on the small model
  (`yardstick`); perplexity belongs beside ROUGE-L (now computed for every new run); region seams
  unchecked (`yardstick2`: no pile-up); generator weight averaging and the corruption rates never
  tested (`gen-ema`, `gen-corr-low`, `gen-corr-rand`; the owner: "these might be good to queue").
- Already done or decided: levels 13-15 are not run (2026-11-27); the tokenizer trained to its full
  30,000 steps in `gen-12lv` gave -0.003; AR loop guards (`ar-guard`); level 0 is already a
  separate length classifier and the canvas is sized before any fine level runs.
- Not supported by what we have: best of 32 "in well under a second" (candidates are generated one
  after another here; batched candidates are not built or timed); generator weight averaging in
  the reference code (the public repo's only moving average is the codebook's); corruption decaying
  to 0.10 (the reference configs record a uniform random rate from 0 to 1).
- Open, the owner's call: distillation from the AR and reranking by an AR verifier (both lean on
  an AR, which the owner ruled out on 2026-11-29); a stronger outside judge; an AR with equal
  compute; a speed benchmark by answer length and batch size with fixed-length NCM beside it.

`yardstick` (one on-demand A10G, hit its 6-hour cap before the NCM timings, perplexity and seams;
about $6; `yardstick2` reruns those and the judge, about $3):

| AR, large-batch SFT | greedy | sampled 0.6 / 0.9 | change, paired [95%] | hits limit, greedy / sampled | where greedy stops, greedy / sampled |
|---|---|---|---|---|---|
| 1B seed 0 | 0.248 | 0.247 | -0.002 [-0.007, +0.004] | 18.1% / 13.2% | 0.274 / 0.260 |
| 1B seed 1 | 0.262 | 0.260 | -0.002 [-0.008, +0.003] | 20.3% / 13.8% | 0.290 / 0.273 |
| 600M seed 0 | 0.260 | 0.257 | -0.003 [-0.008, +0.002] | 19.9% / 14.1% | 0.288 / 0.272 |
| 600M seed 1 | 0.268 | 0.263 | -0.005 [-0.010, +0.001] | 16.5% / 10.1% | 0.293 / 0.274 |

Against the 1B NCM (seed 0, 12 levels) the sampled AR seed mean leads by +0.011 [+0.004, +0.017];
greedy by +0.013 [+0.007, +0.019]. Sampled 1B against sampled 600M: -0.007 [-0.011, -0.002].
Seconds per answer on the A10G, 200 questions: greedy 6.81; sampled 4.24 on the 122 questions
done before the cap (not the same set, rerun in `yardstick2`).

| NCM 1B, 12 levels | ROUGE-L | change, paired [95%] | precision / recall | doubled words | length / reference | passes |
|---|---|---|---|---|---|---|
| no guidance | 0.242 | | 0.250 / 0.258 | 5.9% | 1.07x | 13 |
| guidance 1.5 | 0.254 | +0.011 [+0.009, +0.014] | 0.251 / 0.281 | 6.7% | 1.13x | 25 |
| guidance 2.0 | 0.255 | +0.013 [+0.010, +0.015] | 0.247 / 0.288 | 7.1% | 1.15x | 25 |

The three SFT ablations (same pretrained 1B model, recipe and seed as `gen-sft-big`, 12 levels;
two Spot L40S and one on-demand, about 7 hours each, about $35 in all; all instances ended):

| change in SFT | ROUGE-L | change vs plain, paired [95%] | perplexity (plain 46.6) | doubled words |
|---|---|---|---|---|
| none: last weights of `gen-ema` | 0.242 | +0.000 [+0.000, +0.000] (the same answers: SFT repeats exactly) | 46.6 | 5.9% |
| running average of the weights, decay 0.99 | 0.243 | +0.000 [-0.002, +0.003] | 45.8 | 5.9% |
| running average of the weights, decay 0.995 | 0.242 | -0.001 [-0.003, +0.001] | 46.1 | |
| corruption sliding 0.65 to 0.10 | 0.242 | -0.000 [-0.002, +0.002] | 48.0 | |
| one random corruption rate per example | 0.233 | -0.010 [-0.012, -0.007] | 65.0 | 5.5% |

In words:
- Sampling the AR does not raise its score at either size. It loops on fewer answers (10-14%
  against 17-20%), but where greedy had stopped properly the sampled answer is worse (about 0.27
  against 0.29), and the two cancel. So greedy decoding was not holding the AR's ROUGE-L down, and
  the AR's drop from 600M to 1B is there with sampling too. Sampled answers are shorter, so the
  AR is faster than its greedy timing says; the clean number is in `yardstick2`.
- Guidance works on the 1B model, which it did not on the small one: +0.011 to +0.013, the size
  of the whole gap to the greedy AR. The gain is all recall: answers get 6-8% longer and cover more
  of the reference, precision does not move, and doubled words rise. So it adds content, not
  fluency. It doubles the passes as written here (the two could run as one batch of two). Whether
  the judge rewards it is the open question (`yardstick2`). SFT never trained on empty prompts, so
  a version trained for guidance may do better.
- Averaging the weights changes nothing. Lighter corruption at the fine levels changes nothing.
  One random rate per example is clearly worse (-0.010, far less fluent), at least when switched
  on in SFT only after pretraining with the fixed rates.

`yardstick2` (one on-demand A10G, 2.8 hours, about $3, finished 09:14 Central 2026-12-01, exit 0,
the instance ended itself). Judge, same judge and settings as `judge-cross`, NCM seed 0 at 12
levels against the 1B ARs:

| pair | first preferred [95%] | first wins | second wins | split | BERTScore first / second |
|---|---|---|---|---|---|
| NCM guidance 2.0 vs AR seed 0, greedy | 0.34 [0.33, 0.36] | 13% | 46% | 41% | 0.11 / 0.14 |
| NCM guidance 2.0 vs AR seed 1, greedy | 0.33 [0.31, 0.34] | 12% | 48% | 40% | 0.11 / 0.16 |
| NCM plain vs AR seed 0, sampled | 0.33 [0.32, 0.35] | 12% | 46% | 42% | 0.10 / 0.15 |
| NCM plain vs AR seed 1, sampled | 0.31 [0.30, 0.33] | 10% | 49% | 41% | 0.10 / 0.17 |
| NCM guidance 2.0 vs AR seed 0, sampled | 0.35 [0.34, 0.37] | 13% | 44% | 43% | 0.11 / 0.15 |
| NCM guidance 2.0 vs NCM plain | 0.53 [0.52, 0.54] | 21% | 14% | 65% | 0.11 / 0.10 |

For reference, NCM plain against the greedy ARs: 0.33 (seed 0) and 0.31 (seed 1), at 15 levels.
First-position lean 0.19-0.21 against the ARs, 0.00 between the two NCMs.

Seconds per answer, 200 questions at batch 1, trained weights, an A10G doing nothing else:

| model | seconds per answer | passes | answer tokens | hits limit | AR sampled time / this |
|---|---|---|---|---|---|
| AR 1B, greedy | 6.71 | 255 | 255 | 24% | |
| AR 1B, sampled 0.6 / 0.9 | 5.70 | 213 | 212 | 11% | 1 |
| NCM, 12 levels | 0.38 | 13 | 250 | | 14.9x |
| NCM, 12 levels, guidance 2.0 (two passes per level, one after the other) | 0.72 | 25 | 277 | | 7.9x |

Perplexity under GPT-2 large (references 9.6): NCM plain 46.6, guidance 1.5 / 2.0 39.6 / 37.7; AR
greedy 5.9 / 5.7 (1B seeds) and 5.6 / 5.9 (600M); AR sampled 7.1 / 6.6 and 6.8 / 7.2.

Region seams (`scripts/seam_errors.py`, doubled tokens by position): NCM 5.9% at seams against
6.3% inside regions; with guidance 8.1% against 7.6%; AR 4.2% against 4.1%. No pile-up at
seams. The check is weak for NCM: only 39% of its answers re-tokenize to the length they were
generated at, so positions drift; a firm answer needs the generated token ids saved.

In words:
- The judge agrees with ROUGE-L that guidance helps, but by little: guided answers beat plain
  ones head to head (21% to 14%, the rest split) and are more predictable text (37.7 against
  46.6), yet against the AR the preference moves by one or two points, inside the spread between
  AR seeds. It closes the ROUGE-L gap, not the judge gap.
- The sampled AR is judged the same as the greedy AR against NCM (0.33 / 0.31 both ways), so the
  comparison in the results table does not hang on greedy decoding. It is 15% faster than greedy
  because fewer answers run to the limit. NCM is 14.9 times faster than the sampled AR and 17.6
  times faster than the greedy one on this GPU; with guidance run as two passes, 7.9 times.
- Sampling makes the AR's text less predictable (about 7 against under 6), still more predictable
  than human text.

Not done: these ablations in pretraining; guidance with a model trained with empty prompts in
SFT; guidance run as a batch of two and timed; more than one sampling setting for the AR.

Loss weighting (`gen-loss-code`, finished 03:52 Central 2026-12-02, exit 0): the standard SFT
with `--loss-weighting code`, so each code counts the same and the fine levels, which hold most
of the codes, carry most of the loss; the default counts each level the same (owner: "the
beginning levels should count a lot more"). Started on Spot 18:26 Central 2026-12-01, reclaimed
at step 500, finished on demand (g6e.2xlarge, 4.8 hours, about $11); the instance ended itself.
ROUGE-L 0.200 against the plain 0.242, -0.043 [-0.047, -0.039], worse in every length quarter
(0.284 / 0.198 / 0.213 / 0.182 against 0.356 / 0.257 / 0.260 / 0.212), doubled words 6.8%,
perplexity 53.0 against 46.6. In words: taking weight off the coarse levels costs content, most
on short answers, and buys no fluency, which supports the owner's choice of level weighting.
Caveat: only SFT was switched; the model was pretrained with level weighting, so this is not a
test of code weighting from scratch. "Coarse levels even more" has not been run.

### Gentler schedule top: the tokenizer misses the gate (`gen-gtop`, stopped 02:02 Central 2026-12-01)

Owner, 2026-11-30: "let's try these", schedule 1-2-4-6-8-10-13-16-19-23-27-32 (12 levels, 161
positions per region, one level at 32). The tokenizer trained its full 30,000 steps (on-demand
g6e.2xlarge, 4.1 hours, about $9; the instance ended itself) and rebuilds 98.42% of the benchmark
answers' tokens (capitalized words 97.0%, at region seams 97.9%), ROUGE-L 0.976 against the
originals, 20% of answers word for word. The 12-level tokenizer with three levels at 32
(`gen-12lv`) rebuilds 99.80% and 77% of answers. The job's gate was 99.0%, so it stopped before
pretraining the generator.

In words: one pass at full resolution is not enough for this tokenizer to pin the words down;
about one token in 60 comes back wrong before the generator has done anything. A generator on
top of it would carry that error into every answer. The tokenizer is saved
(`runs/gen-gtop/tokenizer`). Waiting on the owner: retrain with two more levels at 32 (the
fallback named when the schedule was chosen; 14 levels, about 1.3x slower), train the generator
on this tokenizer anyway (about $55), or drop it.

### The AR gets worse with more pretraining text (`ar-audit`, 2026-11-30, saved answers and logs only)

Withdrawn 2026-12-02: this finding was the benchmark bug (start token hidden, see the top of this
file). Benchmarked as trained, the AR scores 0.294 at 600M, 0.298 at 1B and 0.304 at 2B (seed 0),
so it gains a little with more text. Nothing below should be quoted.

An outside review the owner passed on, 2026-11-30, pointed out that the headline read the smaller
gap at 1B as NCM catching up. Checked on the saved large-batch SFT answers (same 1,500 questions):

| AR | ROUGE-L | hits 512 limit | ROUGE-L where it stops | on the 833 questions no 600M or 1B AR loops on | pretraining eval loss |
|---|---|---|---|---|---|
| 600M seed 0 / 1 | 0.260 / 0.268 | 19.9% / 16.5% | 0.288 / 0.293 | 0.301 / 0.310 | 3.105 |
| 1B seed 0 / 1 | 0.248 / 0.262 | 18.1% / 20.3% | 0.274 / 0.290 | 0.299 / 0.302 | 3.050 |
| 2B seed 0 / 1 | 0.204 / 0.200 | 39.1% / 37.7% | 0.257 / 0.246 | 0.242 / 0.233 | 2.996 |

1B against 600M, seed means paired: -0.009 [-0.014, -0.004] on all questions, -0.005 [-0.011,
+0.001] on the 833 where neither size loops. The three pretraining runs share one recipe (peak
learning rate 6e-4, same warmup and decay shape, one pass), and the eval loss falls with more
text as it should.

In words: the AR's benchmark score falls as its pretraining text grows, a little from 600M to 1B
and a lot at 2B, while its pretraining loss improves. From 600M to 1B the looping rate does not
change, so the drop there is not only loops; at 2B loops double. So the narrowing of the NCM gap
from 0.025 to 0.013 is the AR falling by 0.009 plus NCM rising by 0.003. The cause is not found.
What it is not: the learning-rate schedule (identical). Still open: whether the fixed SFT recipe
(1,525 steps) fits a longer-pretrained model less well, and whether greedy decoding is what
punishes it (`yardstick` samples the 600M and 1B ARs at temperature 0.6, top-p 0.9). The 2B NCM
on the same documents is the other check. The AR ceiling model (about 10B tokens, the node run's
recipe) scores 0.285 with 12% at the limit, so more text does not have to hurt.

### A causal decoder for the words (`causal-dec`, finished 01:03 Central 2026-11-30, exit 0): fluency or content, not both

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Owner, 2026-11-29, on the options in the `gap-diag` section below: "i dont like these solutions--
all of them involve either doing a speed decrease or relying on an AR for distilling. maybe try 1".
Option 1 was built as a test that leaves the generator and tokenizer untouched (aea871a):
`smolncm/tokenizer/causal_decoder.py` and `scripts/train_causal_decoder.py`. The generator stops
after K levels; a small left-to-right decoder then writes the answer word by word, reading the
whole K-level canvas through one parallel layer and its own earlier words through four causal
layers (width 384, 27.9M parameters, greedy, cached). It trained on the frozen tokenizer's true
canvases, each row cut at a random level, for 15,000 steps of 32,768 tokens (492M tokens, final
loss 1.41). One on-demand g6e.2xlarge (no g6e.xlarge free), about 3.4 hours, about $7.50; the
judge afterwards (`judge-cd`, finished 03:37 Central) on one on-demand A10G, 1.5 hours, about
$1.60. Both instances ended themselves.

The check stated beforehand: with the generator stopped at K = 4, 6, 8, 10 and 12, does perplexity
fall toward the references' 9.6 without ROUGE-L dropping below 0.242? It does not, at any K.

The decoder alone, on true canvases (held-out rows, next-word accuracy): 44.8% from level 4,
61.0% from 6, 78.3% from 8, 90.3% from 10, 99.3% from 12.

On the 1,500 questions (1B NCM, large-batch SFT seed 0, level 0 at percentile 0.7):

| words written by | ROUGE-L | change vs plain, paired [95%] | perplexity | doubled words | AR mean - this |
|---|---|---|---|---|---|
| parallel decoder, 12 levels (plain NCM) | 0.242 | | 46.6 | 5.9% | +0.013 |
| causal decoder from level 12 | 0.242 | -0.001 [-0.001, -0.000] | 43.8 | 5.5% | +0.013 |
| causal decoder from level 10 | 0.236 | -0.006 [-0.008, -0.005] | 37.8 | 6.6% | +0.019 |
| causal decoder from level 8 | 0.227 | -0.016 [-0.018, -0.014] | 27.8 | 5.4% | +0.028 |
| causal decoder from level 6 | 0.219 | -0.024 [-0.027, -0.021] | 16.7 | 3.7% | +0.037 |
| causal decoder from level 4 | 0.210 | -0.033 [-0.037, -0.029] | 11.2 | 3.0% | +0.045 |

On the 1,036 questions where neither AR seed loops: 0.212 from level 4, 0.234 from level 8, 0.251
from level 12, against the plain NCM's 0.252 and the AR's 0.287.

The judge (same judge and settings as `judge-cross`; NCM seed 0 at 12 levels):

| pair | first preferred [95%] | first wins | second wins | split | BERTScore first / second |
|---|---|---|---|---|---|
| from level 4 vs AR 1B seed 0 | 0.26 [0.24, 0.27] | 8% | 57% | 35% | 0.07 / 0.14 |
| from level 4 vs AR 1B seed 1 | 0.24 [0.23, 0.26] | 7% | 59% | 34% | 0.07 / 0.16 |
| from level 8 vs AR 1B seed 0 | 0.29 [0.28, 0.31] | 10% | 52% | 38% | 0.06 / 0.14 |
| from level 8 vs AR 1B seed 1 | 0.28 [0.26, 0.29] | 8% | 53% | 39% | 0.06 / 0.16 |
| from level 4 vs plain NCM | 0.41 [0.40, 0.43] | 13% | 30% | 57% | 0.07 / 0.10 |

The plain NCM against the same AR seeds is preferred 0.33 and 0.31 (at 15 levels, `judge-big`,
`judge-cross`). By whether the AR answer runs to the 512 limit (seed 0 pair): from level 4, 0.43
where it loops and 0.22 where it stops; from level 8, 0.47 and 0.25; plain NCM 0.50 and 0.29.
First-position lean 0.15-0.18.

Speed, 200 questions at batch 1 on an idle L40S, trained weights, seconds per answer:

| model | seconds per answer | passes | AR time / this |
|---|---|---|---|
| AR 1B | 6.07 | | 1 |
| plain NCM, 12 levels | 0.34 | 13 | 17.7x |
| NCM 8 levels + causal decoder | 1.08 | 252 | 5.6x |
| NCM 12 levels + causal decoder | 1.22 | | 5.0x |

In words:
- From a late canvas the decoder transcribes what it is given, broken phrases included: nothing
  changes. From an early canvas it writes text nearly as predictable as human text, but the canvas
  no longer pins down the words, so it fills in details of its own and the answers match the
  references less. Every step toward fluency costs content, and no K gives both.
- The judge does not reward the fluent text. It prefers the level-4 answers less than the plain
  NCM's against both AR seeds (0.26 / 0.24 against 0.33 / 0.31), and head to head it picks the
  plain NCM more than twice as often as the level-4 answer (30% to 13%). Level 8 sits between.
  This holds both where the AR loops and where it stops. So fluency by itself was not what the
  judge was missing; it wants the right content written well, and this decoder trades one for
  the other.
- Speed: the decoder makes answers about 3.2 times slower than the plain NCM. The NCM with it is
  still 5.6 times faster than the AR, against 17.7 for the plain NCM.
- About 1% of answers (0.8-1.5% by K) come out under half the plain answer's length, because the
  decoder writes an early end ("Hi Michael, I hope you're well." and stop). On those ROUGE-L is
  0.10-0.15 against the plain NCM's 0.19-0.31. Too few to explain the loss.
- The likely reason, not tested: the decoder only ever saw true canvases. The generator's own
  fine levels are off in ways it never trained on, so from a late canvas it copies the errors and
  from an early one it has too little to go on. A decoder trained on the generator's own canvases
  with the true words as targets would be asked to repair rather than transcribe; that is a new
  design choice and has not been started.

Not done: one decoder size, one training length, greedy only; no decoder trained on the
generator's canvases; the judge ran on levels 4 and 8 only and on NCM seed 0 only; the plain-NCM
judge numbers quoted are at 15 levels, the decoder's at 12 or fewer.

### Where the gap to the AR arises (`gap-diag`, finished 21:18 Central 2026-11-29, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Owner, 2026-11-29: 12-level training and length are settled; "do some research and see how to
figure out where to close the gap and get comparable performance to the AR". Free analysis of the
saved 1B answers first, then one job (on-demand g6e.2xlarge, no g6e.xlarge free, 45 minutes, about
$2; the instance ended itself) with two new diagnostics (620bbcd): `benchmark.py --oracle-levels K`
gives the first K levels the reference's own codes and lets the model write the rest, and
`scripts/gen_perplexity.py` scores answers by perplexity under GPT-2 large, the NCM paper's fluency
metric.

From the saved answers (1B, large-batch SFT, NCM at 12 levels, AR seeds 0 and 1):

| questions | n | NCM | NCM, true length | NCM, best of 32 | AR mean | AR - NCM |
|---|---|---|---|---|---|---|
| neither AR seed runs to the 512 limit | 1,036 | 0.252 | 0.265 | 0.272 | 0.287 | +0.036 |
| at least one AR seed runs to the limit | 464 | 0.222 | 0.232 | 0.236 | 0.183 | -0.039 |
| all | 1,500 | 0.242 | 0.255 | 0.261 | 0.255 | +0.013 |

The judge (seed 0 pair, 15 levels): NCM preferred 0.50 on the 271 questions where that AR runs to
the limit and 0.29 on the 1,229 where it stops. Precision and recall (seed 0 pair): NCM 0.25 / 0.26,
AR 0.32 / 0.25. The judge's preference does not follow NCM's own doubled-word rate (correlation
+0.06) but follows the AR's looping (+0.47 with its repeated 3-grams).

Fluency, perplexity under GPT-2 large (mean over answers; lower is more predictable text):

| answers | perplexity | | answers | perplexity |
|---|---|---|---|---|
| references | 9.6 | | NCM, level 0's guess | 46.6 |
| AR 1B seed 0 / 1 | 5.9 / 5.7 | | NCM, true length | 49.5 |
| AR 2B seed 0 | 4.6 | | NCM, best of 32 | 36.9 |
| NCM 12-level retrain | 43.6 | | NCM, second trim | 47.7 |

True codes for the first K levels (true length too), the model's own picks for the rest:

| true levels K | positions given, of 172 per region | ROUGE-L | doubled words | perplexity |
|---|---|---|---|---|
| 0 | 0 | 0.255 | 5.9% | 49.5 |
| 1 / 2 / 3 / 4 | 1 / 3 / 6 / 10 | 0.296 / 0.351 / 0.419 / 0.494 | 5.7% / 5.5% / 5.0% / 4.4% | 47.9 / 51.2 / 53.5 / 54.6 |
| 6 | 24 | 0.682 | 3.1% | 41.6 |
| 8 | 52 | 0.856 | 1.2% | 22.7 |
| 10 | 108 | 0.950 | 0.4% | 14.8 |
| 11 | 140 | 0.980 | 0.3% | 12.1 |

In words:
- The 0.013 average hides two opposite cases. Where the AR stops properly it leads by 0.036 and the
  judge prefers it 0.71; where it loops NCM leads by 0.039. The AR's loops are a third of the
  questions, so they flatter NCM's headline gap.
- NCM's text is about five times less predictable than the references and eight times less than
  the AR's (the AR's greedy text is more predictable than human text, and loops are more so: this
  metric measures fluency, not quality). Best of 32 only gets to 36.9. This is what the judge sees:
  right topic and shape, broken phrases.
- The broken text is made at the fine levels, not by the plan. With the true plan for levels 1-4
  the content is far better (0.494) but the text is no more fluent (54.6). Fluency only returns
  when the true codes cover the levels with 12 or more positions per region. Levels 5 to 12, where
  many positions are picked at once without seeing each other, each add damage: the classic
  weakness of parallel text generation (2601.15593 finds the same in eight masked-diffusion models).
- ROUGE-L is already at the AR's mean with the true length (0.255) or best of 32 (0.261); the
  judge gap is the one that is far, and it is a fluency gap.
- More pretraining text alone has not moved NCM (0.239 at 600M, 0.242 at 1B).

Options, most promising first (all owner's calls; costs are estimates):
1. A small causal decoder for the last step: the tokenizer's one-layer parallel decoder is replaced
   by a few-layer left-to-right one that reads the canvas after level 8 or so. Removes the
   independent picks exactly where the damage is made; the generator's first levels are reused as
   they are, so only a decoder trains (about $10-20). Costs speed (a guess: 20x at batch 1 falls to
   roughly 5x) and changes the claim to "parallel plan, light sequential renderer". Prior art:
   PLANNER, STAR-LDM (2602.20528), the upstream repo's open PR #7. Tested 2026-11-30
   (`causal-dec`, section above): trades content for fluency, the judge prefers the plain NCM.
2. SFT on the AR's own answers (distillation), the standard remedy for this weakness in parallel
   translation models (Zhou et al. 1911.02727); evidence outside translation is mixed (ACL 2021,
   2021.acl-long.467). No change to the model or its speed; NCM then depends on an AR teacher, to
   disclose. About $35-50 (AR answers for the SFT questions, loops filtered, then one SFT).
3. Pick among NCM candidates by an AR's likelihood, with or instead of agreement (noisy parallel
   decoding): training-free, the scoring is one parallel pass per candidate. About $8. Likely a
   partial gain, since every candidate is broken in the same way (best of 32 by agreement: 36.9).
4. Training the fine levels on the model's own picks (rollout, as SAR and Infinity's
   self-correction do for images): uncertain here, since a true plan did not make the text fluent,
   and corrective targets did nothing in the early small test.
5. A gentler top of the schedule (the reference grows by at most 20% per level near the end, ours
   by 33-50%, then repeats 32): needs the tokenizer and generator retrained (about $55), and
   two-step levels, which add the same kind of conditioning, lost 0.009.

Also to decide: how the AR's loops are treated in the comparison (a third of questions at 1B, more
at 2B), since they move the headline gap more than any NCM change so far.

### The AR on 2B tokens (`ar-full2b`, finished 04:30 Central 2026-11-29, exit 0): worse than at 1B, unexplained

Explained 2026-12-02: the fall was the benchmark bug (start token hidden, see the top of this
file). Benchmarked as trained, the 2B AR seed 0 scores 0.304, not 0.204, and runs to the limit on
7% of questions, not 39%. Nothing below should be quoted.

The 1B AR's recipe on the 2B tokens the NCM sees (`gen-full2b`'s documents), one pass, 488,280
steps, then the large-batch SFT with seeds 0 and 1 and the 1,500 questions. One on-demand L40S,
28.9 hours, about $54; the instance ended itself. The commands match the 1B ARs' exactly.

| AR, large-batch SFT | pretraining val loss | SFT val loss | ROUGE-L [95%] | hits 512 limit | repeated bigrams | length |
|---|---|---|---|---|---|---|
| 1B, seed 0 / 1 | 3.050 | 1.337 (seed 0) | 0.248 / 0.262 | 18% / 20% | 40% / 42% | 0.90x / 0.95x |
| 2B, seed 0 / 1 | 2.996 | 1.315 (seed 0) | 0.204 [0.196, 0.211] / 0.200 [0.193, 0.208] | 39% / 38% | 53% / 53% | 1.17x / 1.23x |

Seed mean 2B minus 1B: -0.053 [-0.058, -0.048]. On 429 questions the 2B AR (seed 0) runs to the
limit where the 1B one stops, in greedy loops ("on a [product] on a [product] ...", "you would say
that you would say that ..."). In words: by its losses the 2B AR is the better model, but its
greedy answers fall into loops twice as often, on both seeds, so it scores far worse. Not a
result to put in the table until it is understood: `ar2b-guard` (launched 06:20 Central, one
on-demand L40S, 3-hour cap, about $2) reruns both seeds with the mild repetition penalty (1.1) that
was neutral on the 1B ARs. The data build was checked: each shard reads its own source file, so no
document repeats across shards, and the AR's shards match the 1B build's sizes.

`ar2b-guard` (finished 09:04 Central, 2.7 hours, about $5; the penalty made answers about 3x
slower; the instance ended itself): with repetition penalty 1.1 the 2B ARs score 0.209 [0.202,
0.216] / 0.207 [0.200, 0.214], +0.005 / +0.007 over plain greedy, and hit the limit on 29% instead
of 39%. On the 931 questions where neither the guarded 2B AR (seed 0) nor the 1B AR (seed 0) runs
to the limit, 0.251 against 0.287, at about the same length. So the loops are not the whole story:
the 2B AR writes worse answers even where it stops, though both its losses are lower. Cause not
found. `gen-full2b` (same documents) will tell whether the 2B data hurts both models or only the
AR; until then the 2B AR stays out of the results table.

### The 12-level schedule retrained end to end (`gen-12lv`, finished 18:57 Central 2026-11-28, exit 0)

Owner, 2026-11-27: "let's stop at 12 levels for now and queue retraining". Tokenizer (fine-15lv's
recipe with the 12-level schedule, all 30,000 steps), 1B-token pretraining as `gen-full1b`, the
standard large-batch SFT (seed 0), then the 1,500 questions. Spot L40S, 33.5 hours with no
interruption, about $53; the instance ended itself. 163.1M parameters (170.1M at 15 levels: fewer
level heads). Tokenizer ceiling: 99.80% of answer tokens and 76.8% of answers rebuilt exactly
(the 15-level tokenizer decoded from 12 levels: 99.45% / 52%; from all 15: 99.93% / 93%). SFT ran at
about 11,000 tokens per second against 6,900 at 15 levels, since a region has 172 canvas positions
instead of 268.

| at 12 levels, level 0 at 0.7 | ROUGE-L | by reference length (1 / 2-4 / 5-8 / 9-16 regions) | true length given | level 0 exact / within 1 (SFT eval) |
|---|---|---|---|---|
| 15-level model stopped at 12 (`gen-sft-big`, eval-12) | 0.242 | 0.356 / 0.257 / 0.260 / 0.212 | +0.013 [+0.009, +0.016] | 29% / 73% |
| 12-level model (`gen-12lv`) | 0.240 | 0.329 / 0.255 / 0.258 / 0.211 | +0.012 [+0.008, +0.015] | 38% / 69% |

Paired: the 12-level model against the 15-level one -0.003 [-0.006, +0.001]. Against the 1B ARs:
seed 0 0.008 [0.001, 0.016], seed 1 0.022 [0.016, 0.028], seed mean 0.015 [0.009, 0.021], where
the 15-level model at 12 levels has 0.013 [0.007, 0.019] on the same questions.

In words: training the whole stack at 12 levels gives the same answers as training at 15 and
stopping at 12, within noise, and slightly worse if anything (the loss sits on one-region answers,
0.329 against 0.356, 64 questions). What it buys is cheaper training: the generator's SFT
ran about 1.6x faster per token and the tokenizer rebuilds answers far better from 12 levels. At
inference the two cost the same, since both run 12 levels. So the 15-level series (600M, 1B, 2B)
stays valid as it is, run at 12 levels.

Judge (`judge-lt`, same judge and settings as `judge-cross`, one on-demand L40S, about 30
minutes, about $1; the instance ended itself): NCM preferred 0.32 [0.30, 0.34] against AR seed 0
and 0.29 [0.28, 0.31] against AR seed 1, mean 0.31 (wins 11% / 8%, AR wins 47% / 52%, split 42% /
40%; BERTScore NCM 0.11, AR 0.14 / 0.16; first-position lean 0.21). The 15-level model scored 0.33 /
0.31 against the same two, mean 0.32: the judge also sees no difference.

### Second trim at level 4 (`gen-trim4`, finished 21:00 Central 2026-11-28, exit 0)

Owner, 2026-11-28: "Add a second trim decision at a later level ... the whole goal of this is to
do adaptive length, so this should work"; level 4, and for what the spare regions hold in SFT,
"mix 1 and 2" (f70e826). Level 4 (4 positions per region) gets its own BLANK, fired at a region's
first position, cutting that region and every later one; level 1 keeps its BLANK. On a too-big SFT
canvas the spare regions now reach level 4 instead of vanishing after level 1. What they hold
there, for levels 1-3: on half the rows another answer's codes (the next row in the batch, read
from its start), on the other half the model's own sketch of those regions, sampled as generation
samples them (1.0 / 0.8 / 0.5) on top of the true codes elsewhere. They are graded only at level 4,
where each spare region's first position learns BLANK. Assumptions of mine: the 50 / 50 split, the
donor rule, and that levels 2-3 are not graded on the filler.

The run is `gen-sft-big`'s SFT exactly (same 1B pretrained model, recipe and seed 0) plus the trim,
so `eval-12`'s p70 run is the paired baseline; then the 1,500 questions at 12 levels with the cut
on and off (same model, level 1's trim only). On-demand L40S, 8.5 hours, about $16; the instance
ended itself. The spare fill made SFT steps about 16% slower. Local checks before launch: the unit
suite (130 passed), and on the real pretrained model the level-4 head gains its BLANK row with the
old rows kept, both fills run, and it generates.

In SFT's own held-out check (teacher-forced, spare regions filled as in training) level 4 cuts
98-100% of spare regions and wrongly cuts 0.2% of real ones. On the 1,500 questions:

| 12 levels, level 0 at 0.7 | ROUGE-L | regions exact | too short | too long | trim fired | regions cut by it |
|---|---|---|---|---|---|---|
| `gen-sft-big` (eval-12 p70) | 0.242 | 23.3% | 25.7% | 51.0% | | |
| trim model, cut off | 0.243 | 23.5% | 26.5% | 50.0% | | |
| trim model, cut on | 0.244 | 23.7% | 32.5% | 43.9% | 20.7% | 0.35 per answer |

Paired: cut on against `gen-sft-big` +0.001 [-0.002, +0.004]; cut off against `gen-sft-big`
+0.001 [-0.002, +0.003]; cut on against cut off +0.001 [+0.000, +0.001]. One-region answers 0.356
to 0.371 with the cut on. Of the 311 answers the cut changes, 160 get better and 124 worse (mean
+0.003); 198 of them were too long before, and 145 end up too short after.

In words: the second trim works as a mechanism and costs nothing (training with it leaves the
uncut answers as good as before), but it barely moves the score. It fires on one answer in five
and takes off about a third of a region on average, cutting long answers to the right size about
as often as it cuts them too short. The near-perfect held-out number does not carry over: the
filler it learned to spot in training is easier to tell from a real answer than the model's own
continuation at generation time. It does trim 4% of the regions the fine levels would otherwise
write (8.34 to 7.99 per answer).

Judge (`judge-lt`, as for `gen-12lv` above), cut on: NCM preferred 0.32 [0.31, 0.34] against AR
seed 0 and 0.31 [0.29, 0.32] against AR seed 1, mean 0.32 (wins 11% / 9%, AR wins 47% / 49%, split
42% / 42%; BERTScore NCM 0.11, AR 0.14 / 0.16; first-position lean 0.20-0.21), the same as the
model without the trim (0.33 / 0.31).

### End detector (`end-det`, finished 10:49 Central 2026-11-28, exit 0)

The owner's pick for length (2026-11-28, over a second trim level or an end token): a small head
(Linear 576 to 256, GELU, Linear to 1, plus a per-region bias) reads the generator's last pass,
averaged per region, and picks the region the answer ends in; later regions are cut. It was trained
on the 1B large-batch NCM's own answers to 20,000 SFT training questions, generated as the benchmark
does (12 levels, level 0 at 0.7), with the reference's region count as the label, capped at the
regions kept since it only cuts. The generator stays frozen. Then the 1,500 questions with it,
paired against `eval-12`'s p70 run (the same answers, uncut). One on-demand L40S, 1.2 hours, about
$2.20; the instance ended itself.

On 2,000 held-out training answers it picks the right end region 40.5% of the time, against 52.8%
for keeping every region (within one region 68.0%). On the 1,500 questions:

| | ROUGE-L | precision | recall | regions exact | too short | too long | length |
|---|---|---|---|---|---|---|---|
| uncut (eval-12 p70) | 0.242 | 0.250 | 0.258 | 23.3% | 25.7% | 51.0% | 1.07x |
| end detector | 0.239 | 0.264 | 0.244 | 21.7% | 41.1% | 37.3% | 1.00x |

Change -0.004 [-0.005, -0.003]. It cuts 37% of answers; of those, 212 get better and 303 worse,
mean -0.010. One-region answers gain a little (0.356 to 0.363); every longer bucket loses.

Two checks on the held-out answers, run locally from the saved features:
- Cutting only when the head is confident does not rescue it. Cutting only where it gives the last
  kept region under 5% leaves 46.5% exact, still below keeping all; every threshold in between is
  worse than keeping all. The head is overconfident: its top pick averages 0.85 probability and is
  right 40% of the time.
- A linear probe on the same features plus the region's distance from the last kept one gets
  52.5% at its best checkpoint (picked on the held-out set itself, so optimistic), against 52.8%
  with the distance alone and 52.8% for keeping all.

In words: the finished canvas, averaged per region, holds nothing a head can read about where this
question's reference stops. The 256-wide head learned noise on top of that and cut answers that
were the right length. With the gen-mix and gen-mix-l0 results this is the third length fix that
loses, and the one with the clearest reason: the end is not marked in what the model writes. The
ceiling on any length fix here is the true-length run, +0.013 at 12 levels.

### Judge on the cross-seed pairs (`judge-cross`, finished 00:49 Central 2026-11-28, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Same judge and settings as `judge-seed1`, on the two pairings it left out at each size: NCM seed
0 against AR seed 1 and NCM seed 1 against AR seed 0. No on-demand L40S was free, so one
on-demand A10G, about 1.2 hours, about $1.30; the instance ended itself.

| pairing (large-batch SFT) | NCM preferred [95%] | NCM wins | AR wins | split | BERTScore NCM | BERTScore AR |
|---|---|---|---|---|---|---|
| NCM 1B seed 0 vs AR 1B seed 1 | 0.31 [0.29, 0.32] | 10% | 50% | 40% | 0.11 | 0.16 |
| NCM 1B seed 1 vs AR 1B seed 0 | 0.32 [0.30, 0.33] | 11% | 48% | 41% | 0.11 | 0.14 |
| NCM 600M seed 0 vs AR 600M seed 1 | 0.29 [0.27, 0.30] | 9% | 52% | 39% | 0.09 | 0.18 |
| NCM 600M seed 1 vs AR 600M seed 0 | 0.32 [0.30, 0.33] | 10% | 48% | 42% | 0.09 | 0.16 |

All four pairings per size, NCM preferred: 1B 0.33 / 0.31 / 0.31 / 0.32, mean 0.31; 600M 0.31 /
0.29 / 0.29 / 0.32, mean 0.30.

In words: which AR seed is in the pair decides most of the spread, and which NCM seed hardly
matters. Against AR seed 1 the NCM is preferred 0.29-0.31, against AR seed 0 0.31-0.33, whatever
the NCM seed, the same pattern as ROUGE-L (the NCM's seeds agree, the AR's do not). The judge's
verdict is steady across all eight pairings: the AR's answer is preferred a little over two to
one at both sizes, and the 600M gap is not visibly wider than the 1B one to the judge, unlike on
ROUGE-L (0.025 against 0.013). First-position lean 0.17-0.21, inside the earlier range.

### Judge on the second seeds (`judge-seed1`, finished 20:25 Central 2026-11-27, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Same judge and settings as `judge-big`, on NCM seed 1 against AR seed 1 at each size. No
on-demand L40S was free, so one on-demand A10G, about 40 minutes, about $0.70; the instance
ended itself.

| pairing (large-batch SFT) | NCM preferred [95%] | NCM wins | AR wins | split | BERTScore NCM | BERTScore AR |
|---|---|---|---|---|---|---|
| NCM 1B seed 1 vs AR 1B seed 1 | 0.31 [0.29, 0.32] | 9% | 49% | 42% | 0.11 | 0.16 |
| NCM 600M seed 1 vs AR 600M seed 1 | 0.29 [0.27, 0.30] | 9% | 53% | 38% | 0.09 | 0.18 |
| for reference, seed 0 (`judge-big`): 1B / 600M | 0.33 / 0.31 | 12% / 10% | 47% / 49% | 42% / 42% | 0.11 / 0.09 | 0.14 / 0.16 |

In words: on the second seeds the judge prefers the AR a little more strongly than on the first
(0.31 and 0.29 against 0.33 and 0.31), in line with the stronger AR seeds' larger ROUGE-L leads.
The NCM wins outright on about one question in eleven, the AR on about one in two, and the rest
split. Averaged over the two seed-matched pairs, the NCM is preferred 0.32 at 1B and 0.30 at
600M. So both metrics agree on the direction, and the judge makes the gap look wider: the AR
wins outright five times as often as the NCM, while ROUGE-L puts the two 1-3 points apart. The
judge leaned toward the first position by 0.20 (1B) and 0.16 (600M), inside the range seen
before and cancelled by judging both orders. Cross-seed pairs (NCM seed 0 against AR seed 1 and
the reverse) were not judged.

### Second SFT seed for the 600M NCM (`gen600-sft-seed1`, finished 19:39 Central 2026-11-27, exit 0)

`gen600-sft-big` again with `--seed 1`, all 1,525 steps, then the 1,500 questions at 15 and 12
levels. One on-demand L40S (g6e.2xlarge), about 7.1 hours, about $16; the instance ended itself.

| 600M NCM, large-batch SFT | ROUGE-L [95%] | change vs seed 0 [95%] | 1-region | level 0 exact / within 1 | MORE fired | length vs reference |
|---|---|---|---|---|---|---|
| seed 0 (`gen600-sft-big`) | 0.239 [0.232, 0.245] | | 0.349 | 22% / 56% | 9% | 1.07x |
| seed 1 | 0.239 [0.233, 0.245] | +0.000 [-0.002, +0.003] | 0.322 | 21% / 55% | 12% | 1.09x |
| seed 1, 12 levels | 0.238 [0.232, 0.245] | -0.001 [-0.001, -0.000] vs 15 | 0.321 | 21% / 55% | 12% | 1.09x |

Against the AR seeds, paired: seed 0 AR leads by 0.021 [0.015, 0.027], seed 1 AR by 0.029
[0.023, 0.035]. On the mean of both seeds per model, per question, the AR leads by 0.025 [0.020,
0.030] (NCM 0.239, AR 0.264).

In words: the two 600M NCM seeds score the same to three places, which confirms that the NCM's
SFT is steady and the seed noise sits on the AR side. The 600M gap is about twice the 1B gap
(0.025 against 0.013): with more pretraining text the NCM closes on the AR (it gains 0.004 from
600M to 1B tokens, the AR loses 0.009 on the seed means), though two sizes are a thin trend and
the AR's drop is within its seed spread. As on the 1B seed, level 0 is a little less exact and
MORE fires a little more often than on seed 0, which reads as noise in where SFT leaves the
length guess. Judged in `judge-seed1`.

### Second SFT seed for the 1B NCM (`gen-sft-seed1`, finished 18:48 Central 2026-11-27, exit 0)

`gen-sft-big` again with `--seed 1` (data order and canvas-mix draws change; the pretrained model
and recipe do not), all 1,525 steps, then the 1,500 questions at 15 and 12 levels. One on-demand
L40S (g6e.2xlarge), about 7.2 hours, about $16; the instance ended itself.

| 1B NCM, large-batch SFT | ROUGE-L [95%] | change vs seed 0 [95%] | 1-region | level 0 exact / within 1 | MORE fired | length vs reference |
|---|---|---|---|---|---|---|
| seed 0 (`gen-sft-big`) | 0.243 [0.237, 0.250] | | 0.356 | 23% / 57% | 9% | 1.07x |
| seed 1 | 0.242 [0.235, 0.248] | -0.002 [-0.005, +0.001] | 0.310 | 22% / 54% | 11% | 1.08x |
| seed 1, 12 levels | 0.241 [0.234, 0.247] | -0.002 [-0.005, +0.001] vs seed 0 at 12; -0.001 vs 15 | 0.309 | 22% / 54% | 11% | 1.08x |

Against the AR seeds, paired: seed 0 AR leads by 0.007 [-0.001, +0.014], seed 1 AR by 0.020
[0.014, 0.026]. On the mean of both seeds per model, per question, the AR leads by 0.013 [0.007,
0.019] (NCM 0.242, AR 0.255).

In words: the NCM's SFT is much steadier than the AR's. Its two seeds land 0.002 apart where the
AR's land 0.014 apart, so nearly all the seed noise in the 1B comparison comes from the AR side.
The earlier "tie" at 1B was the AR's weaker seed. The real 1B gap is about 0.013, roughly half
the 600M gap; it is significant but small: on average the AR's answer matches about 1.3 more
words in a hundred of the reference, in order. The one-region bucket swings by seed on both models
(NCM 0.356 / 0.310, AR 0.366 / 0.496); it is only 64 questions, so read it loosely. 12 levels
again costs 0.001. Judged in `judge-seed1`.

### A training mix fitted to level 0's errors (`gen-mix-l0`, finished 17:35 Central 2026-11-27, exit 0)

`gen-sft-big` with only the canvas mix changed: half level 0's measured errors (4,000 held-out
answers, benchmark rows left out), half the old 60 / 25 / 15 mix, clipped to -4 / +8
(`runs/level0-offsets/offsets.json`: exact 41%, too big 43%, mostly +1 to +3, too small 16%).
Standard recipe, all 1,525 steps, then the 1,500 questions. One Spot L40S, about 8.1 hours,
about $13; the instance ended itself. Paired against the old-mix model at the same settings:

| | ROUGE-L [95%] | change vs old mix [95%] | 1-region | ends early / late | level 0 too small / exact / too big | MORE fired |
|---|---|---|---|---|---|---|
| old mix, percentile 0.7 (`gen-sft-big`) | 0.243 [0.237, 0.250] | | 0.356 | 26% / 51% | 17% / 23% / 61% | 9% |
| fitted mix, percentile 0.7 | 0.238 [0.231, 0.244] | -0.006 [-0.008, -0.003] | 0.335 | 28% / 52% | 14% / 19% / 67% | 20% |
| fitted mix, percentile 0.7, 12 levels | 0.237 [0.231, 0.243] | -0.005 [-0.008, -0.003] vs old mix at 12 | 0.336 | 28% / 52% | 14% / 19% / 67% | 20% |
| fitted mix, true length, 12 levels | 0.249 [0.242, 0.255] | -0.006 [-0.010, -0.003] vs old mix at 12 | 0.414 | 42% / 0% | given | 0% |

In words: matching the mix to the sizes level 0 really asks for does no better than spreading it
evenly (`gen-mix`, -0.006); both lose about 0.006 to the old mix. Level 1 still does not learn to
see where the answer ends: on canvases that are too big, answers still run long as often as
before (52% against 51%). What it learns instead is a habit of trimming. Trained on mostly
oversized canvases, it trims more, so with the true length it cuts 42% of answers short against
the old model's 28%. MORE also fires twice as often. Level 0 itself came out a little worse
(exact 19% against 23%), though its training target did not change. That is probably SFT noise
from the different random draws, and it is about the size of the gap between the AR's two seeds.
For the paper: the length fault is not a mismatch between training and use. Level 1's BLANK
decision behaves like a prior on how much to cut, not a reading of the content. The old mix
stays the standard, and the next length idea has to give level 1 a signal it can read (for
example, the end of the answer marked in the target) rather than a different mix. Not judged,
since it lost on ROUGE-L.

### Loop guards for the AR (`ar-guard`, finished 15:42 Central 2026-11-27, exit 0)

Superseded 2026-12-02: most of the looping these guards were tried against was the benchmark bug
(start token hidden, see the top of this file): the 1B ARs run to the limit on 7% to 8% of
questions as trained, not 18% to 20%. The guards have not been rerun on the corrected benchmark.

Both large-batch ARs (seed 0), the same 1,500 questions, greedy, with Hugging Face's repetition
penalty (1.1 or 1.2) or a block on repeated 4-grams; both guards also count the question's tokens.
One on-demand L40S (g6e.2xlarge), about 3.2 hours, about $7; the instance ended itself.

| AR, large-batch SFT | ROUGE-L [95%] | change vs no guard [95%] | precision | recall | hits 512 limit | doubled words | repeated bigrams | length vs reference |
|---|---|---|---|---|---|---|---|---|
| 1B, no guard | 0.248 [0.240, 0.256] | | 0.323 | 0.247 | 18% | 3.1% | 39.8% | 0.90x |
| 1B, penalty 1.1 | 0.247 [0.239, 0.254] | -0.002 [-0.006, +0.003] | 0.315 | 0.239 | 10% | 2.0% | 25.4% | 0.83x |
| 1B, penalty 1.2 | 0.218 [0.212, 0.224] | -0.031 [-0.036, -0.025] | 0.267 | 0.217 | 6% | 1.4% | 14.1% | 0.81x |
| 1B, 4-gram block | 0.235 [0.229, 0.241] | -0.013 [-0.018, -0.009] | 0.318 | 0.222 | 1% | 1.0% | 17.9% | 0.76x |
| 600M, no guard | 0.260 [0.252, 0.268] | | 0.307 | 0.271 | 20% | 2.6% | 42.5% | 1.00x |
| 600M, penalty 1.1 | 0.261 [0.253, 0.269] | +0.001 [-0.003, +0.006] | 0.313 | 0.262 | 8% | 1.6% | 24.3% | 0.89x |
| 600M, penalty 1.2 | 0.233 [0.226, 0.240] | -0.027 [-0.032, -0.021] | 0.274 | 0.237 | 5% | 1.0% | 12.9% | 0.87x |
| 600M, 4-gram block | 0.248 [0.242, 0.255] | -0.012 [-0.016, -0.007] | 0.308 | 0.244 | 1% | 0.9% | 18.3% | 0.86x |

In words: the guards stop the looping but do not raise the AR's ROUGE-L. A light penalty (1.1)
halves the answers that run to the limit and cuts repeated word pairs from about 40% to 25% at no
cost; anything stronger costs 0.012-0.031, because it also forbids the repeats a correct answer
needs (names, terms of the question) and shortens answers. So the AR's lead was not bought by
looping: ROUGE-L charges little for a loop after a good start, and removing the loop adds little.
For the paper, the unguarded AR stays the baseline (it scores as well as or better than any
guard); penalty 1.1 is the guard to mention if a reader asks, since it reads better at the same
score. Not judged; the judge would likely favour the guarded AR, which would widen its lead.

### Judge on the best-of-32 answers (`judge-mbr`, finished 15:39 Central 2026-11-27, exit 0)

Same judge and settings as `judge-big`. One on-demand A10G, about 40 minutes, about $0.70; the
instance ended itself.

| pairing | first preferred [95%] | first wins | second wins | split | BERTScore first | BERTScore second |
|---|---|---|---|---|---|---|
| NCM 1B best of 32 (12 levels) vs AR 1B seed 0 | 0.33 [0.31, 0.34] | 12% | 47% | 42% | 0.13 | 0.14 |
| NCM 1B one sample vs best of 32 (both 12 levels) | 0.48 [0.47, 0.50] | 16% | 19% | 66% | 0.10 | 0.13 |
| for reference: NCM 1B one sample (15 levels) vs AR 1B seed 0 (`judge-big`) | 0.33 [0.31, 0.34] | 12% | 47% | 42% | 0.11 | 0.14 |

In words: the judge sees only a small part of the ROUGE-L gain. It prefers the best-of-32 answer
to the single sample 0.52 to 0.48, and two thirds of its verdicts split; against the AR, best of
32 does no better than one sample (0.33 either way; only 66 of 1,500 verdicts are identical
between the two runs, so the matching shares are a coincidence). BERTScore rises a little (0.10
to 0.13). So most of the +0.018 ROUGE-L is the pick agreeing with the metric it resembles: it
favours the candidate whose wording overlaps the others most, which overlaps the reference more,
without reading better. Best of N stays an inference setting worth noting, not a result that
closes the gap; the AR-with-candidates comparison is not worth running for the paper's main claim.

### A wider training mix, BLANK kept (`gen-mix`, finished 15:00 Central 2026-11-27, exit 0)

`gen-sft-big` with only the canvas mix changed, from 60 / 25 / 15 (up to 3 spare regions) to
40 / 45 / 15 with up to 8 spare regions, uniform (the mix `gen-pad` used, without padding).
Standard recipe, all 1,525 steps, then the 1,500 questions. One Spot L40S, about 9 hours, about
$14.50; the instance ended itself. Paired against the old-mix model at the same settings:

| | ROUGE-L [95%] | change vs old mix [95%] | 1-region | ends early / late | regions exact / within 1 | MORE fired |
|---|---|---|---|---|---|---|
| old mix, percentile 0.7 (`gen-sft-big`) | 0.243 [0.237, 0.250] | | 0.356 | 26% / 51% | 23% / 57% | 9% |
| wide mix, percentile 0.7 | 0.238 [0.231, 0.244] | -0.006 [-0.009, -0.003] | 0.331 | 30% / 48% | 22% / 53% | 22% |
| wide mix, percentile 0.9 | 0.237 [0.230, 0.243] | -0.006 [-0.010, -0.003] | 0.331 | 29% / 52% | 20% / 50% | 11% |
| wide mix, percentile 0.7, 12 levels | 0.237 [0.231, 0.243] | -0.006 [-0.009, -0.003] vs old mix at 12 | 0.328 | 30% / 48% | 22% / 53% | 22% |
| wide mix, true length | 0.248 [0.242, 0.255] | -0.007 [-0.010, -0.003] vs old mix at 12 levels | 0.416 | 31% / 0% | 69% / 83% | 0% |

In words: training level 1 on canvases up to 8 regions too big, spread evenly, does not teach it
to trim them; answers end early and late about as often as before (30% / 48% against 26% / 51%),
and MORE fires more than twice as often (22% against 9%). With its length right the model is
also worse (the true-length row, against the old-mix model's 0.255 at 12 levels, a 0.001-cheaper
setting), so the even spread cost level 1 some of what it knew about the sizes level 0 actually
asks for, mostly +1 to +3. That also answers the `gen-pad` confound: the wide mix alone, with
BLANK, costs about 0.006, a good part of the padded model's 0.010 loss (different SFT recipes,
so only roughly). The mix matched to level 0's real errors (`gen-mix-l0`, above) loses the same
0.006.

### The best model at 12 levels, and choosing among candidates (`eval-12`, finished 14:51 Central 2026-11-27, exit 0)

`gen-sft-big` (1B NCM, large-batch SFT) stopped after 12 levels, the new standard, with level 0's
guess, the true length, and the candidate most in agreement with the others among 16 or 32
(`most_agreed`: mean token-level longest-common-subsequence F1 against the other candidates). One
on-demand L40S, about 4.3 hours, about $8; the instance ended itself. Seconds were measured with
up to six benchmark processes sharing the GPU, so compare passes, not seconds.

| 1B NCM, large-batch SFT | ROUGE-L [95%] | change [95%] | precision | recall | 1-region | 2-4 | 5-8 | 9-16 | passes |
|---|---|---|---|---|---|---|---|---|---|
| 15 levels | 0.243 [0.237, 0.250] | | 0.250 | 0.259 | 0.356 | 0.258 | 0.260 | 0.213 | 16 |
| 12 levels | 0.242 [0.236, 0.249] | -0.001 [-0.001, -0.000] vs 15 | 0.250 | 0.258 | 0.356 | 0.257 | 0.260 | 0.212 | 13 |
| 12 levels, true length | 0.255 [0.248, 0.262] | +0.013 [+0.009, +0.016] vs 12 | 0.279 | 0.243 | 0.467 | 0.276 | 0.268 | 0.215 | 12 |
| 12 levels, best of 16 | 0.257 [0.250, 0.264] | +0.014 [+0.012, +0.017] vs 12 | 0.266 | 0.269 | 0.381 | 0.283 | 0.274 | 0.221 | 210 |
| 12 levels, best of 32 | 0.261 [0.254, 0.268] | +0.018 [+0.015, +0.021] vs 12 | 0.273 | 0.273 | 0.383 | 0.292 | 0.277 | 0.223 | 419 |
| AR 1B, large-batch SFT | 0.248 [0.240, 0.256] | | 0.323 | 0.247 | 0.366 | 0.286 | 0.266 | 0.208 | |

In words: 12 levels again costs nothing measurable (0.001). Choosing among candidates now helps a
lot, unlike on the small model in `bench-infer`: the best of 32 gains 0.018 and lands above the
1B AR (0.261 against 0.248), with gains in every length bucket and without longer answers (1.05x
the reference). Most of it is a better pick of wording, not of length. The true length alone is
worth 0.013, mostly on one-region answers (0.467 against 0.356). Three cautions before this goes
in the paper. First, the pick rewards agreement measured almost exactly as ROUGE-L measures
overlap, so part of the gain may be the metric agreeing with itself; `judge-mbr` runs the judge on
the best-of-32 answers to check. Second, it costs 16-32 full generations: about 70x and 140x the
AR's FLOPs per answer token at 12 levels, though the candidates are independent and could run as
one batch. Third, the AR was not given the same treatment (sampled candidates, same pick); a fair
comparison of best-of-N needs that too.

### Region by region with equal answer tokens (`gen-region-eq`, finished 14:41 Central 2026-11-27, exit 0)

The region-autoregressive baseline (one region at a time, the answer so far in the prompt, no
level 0 / BLANK / MORE) fine-tuned on as many answer tokens as the standard NCM SFT (143.5M),
which takes 8,690 steps of 131,072 (all finished) and about 5.7x the NCM SFT's compute, then the
1,500 questions. One Spot L40S, about 12 hours, about $19; the instance ended itself.

| | ROUGE-L [95%] | precision | recall | 1-region | 2-4 | 5-8 | 9-16 | doubled words | ends early / late | seconds per answer | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one canvas, large-batch SFT (`gen-sft-big`) | 0.243 [0.237, 0.250] | 0.250 | 0.259 | 0.356 | 0.258 | 0.260 | 0.213 | 5.6% | 26% / 51% | 0.43 | 16 |
| region by region, equal answer tokens | 0.243 [0.236, 0.250] | 0.268 | 0.247 | 0.403 | 0.258 | 0.257 | 0.209 | 6.1% | 42% / 37% | 2.94 | 116 |
| region by region, equal compute (`gen-region`, small-batch recipe) | 0.207 [0.201, 0.213] | 0.241 | 0.209 | 0.319 | 0.199 | 0.225 | 0.185 | 8.5% | | | |
| AR 1B, large-batch SFT | 0.248 [0.240, 0.256] | 0.323 | 0.247 | 0.366 | 0.286 | 0.266 | 0.208 | 3.1% | | | |

Paired: region by region minus one canvas -0.000 [-0.004, +0.003]; minus the equal-compute region
run +0.036 [+0.032, +0.040]; the 1B AR minus region by region +0.006 [-0.002, +0.012].

In words: given as many answer tokens to learn from, writing one region at a time scores exactly
what the single canvas does, so the single canvas loses nothing in quality by planning the whole
answer at once, and it is about 7x faster (16 passes against 116). Region by region is better on
one-region answers (0.403 against 0.356, and above the AR's 0.366), where it never has to guess a
length, but it stops too early more often (42% against 26%), because a region that comes out not
quite full ends the answer. At equal compute it lost 0.015 (`gen-region`), so its tie here costs
5.7x the SFT compute. Confound: the equal-compute run used the old small-batch recipe, so the
+0.036 between the two region runs mixes recipe and tokens.

### Two-step levels on random halves, with Mean-Field selection (`gen-2step-mf`, finished 14:23 Central 2026-11-27, exit 0)

The doubled-word experiment: the 1B-pretrained NCM fine-tuned with two-step full-resolution levels
(each 32-position level chosen in two passes), the second pass trained on a random half per
example, standard recipe (all 1,525 steps), then the 1,500 questions with the first half chosen
every other position or by Mean-Field Parallel Decoding (arXiv 2606.15805, R = 2). One Spot L40S,
about 11.3 hours, about $18; the instance ended itself. Compared with `gen-sft-big` (same recipe,
one-step), paired:

| | ROUGE-L [95%] | change vs one-step [95%] | doubled words | length vs reference | ends early / late | passes |
|---|---|---|---|---|---|---|
| one-step (`gen-sft-big`), 15 levels | 0.243 [0.237, 0.250] | | 5.6% | 1.07x | 26% / 51% | 16 |
| two-step, every other, 15 levels | 0.235 [0.228, 0.241] | -0.009 [-0.012, -0.006] | 4.8% | 1.16x | 20% / 62% | 22 |
| two-step, Mean-Field, 15 levels | 0.234 [0.228, 0.241] | -0.009 [-0.012, -0.006] | 5.2% | 1.16x | | 22 |
| two-step, every other, 12 levels | 0.234 [0.228, 0.240] | -0.009 [-0.012, -0.006] | 5.1% | 1.16x | | 16 (corrected 2026-12-08: 19 was wrong) |
| two-step, Mean-Field, 12 levels | 0.234 [0.228, 0.240] | -0.009 [-0.012, -0.006] | 5.5% | 1.16x | | 16 (corrected 2026-12-08: 19 was wrong) |

Mean-Field minus every other, 15 levels: -0.000 [-0.000, +0.000].

In words: two-step levels trim doubled words a little (5.6% to 4.8%) but cost 0.009 ROUGE-L and
six more passes per answer, so they are not worth it. Most of the loss is length, not wording:
answers run longer (1.16x the reference against 1.07x) and end late on 62% of questions, because
level 1 got worse at BLANK in this fine-tune (training-eval BLANK accuracy 0.74 against 0.90),
though only the fine levels changed. The shared weights paid for the extra second-pass task.
Choosing the first half by Mean-Field coupling instead of every other position changes nothing
measurable and slightly raises doubled words; the idea does not transfer to NCM's levels, where
the first pass already sees every coarser level. One-step stays the default; two-step drops from
the plan.

### Second SFT seed for the 1B AR (`ar-sft-seed1`, finished 15:23 Central 2026-11-27, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

`ar-sft-big` with `--seed 1` (data order only), same 1,500 questions in four shards. One on-demand
L40S, about 3.7 hours, about $7; the instance ended itself. Eval loss 1.359 (seed 0: 1.337).

| | ROUGE-L [95%] | precision | recall | hits 512 limit | by length |
|---|---|---|---|---|---|
| AR 1B large-batch, seed 0 | 0.248 [0.240, 0.256] | 0.323 | 0.247 | 18% | 0.366 / 0.286 / 0.266 / 0.208 |
| AR 1B large-batch, seed 1 | 0.262 [0.254, 0.270] | 0.316 | 0.270 | 20% | 0.496 / 0.274 / 0.278 / 0.221 |
| NCM 1B large-batch, seed 0 | 0.243 [0.237, 0.250] | 0.250 | 0.259 | 0% | 0.356 / 0.258 / 0.260 / 0.213 |

Paired: AR seed 1 minus seed 0 +0.013 [+0.006, +0.020]; AR seed 1 minus the NCM +0.019
[+0.013, +0.025].

In words: this changes the 1B headline. The near tie (0.005) came from an unlucky first AR seed;
the second seed is 0.013 better, mostly on one-region answers (0.496 against 0.366), even though
its eval loss is worse. Over the two seeds the 1B AR averages 0.255, about 0.012 above the NCM's
first seed, and both 600M AR seeds (0.260, 0.268) sit above both 1B ones. The AR's ROUGE-L on
short answers swings a lot between SFT seeds, probably because whether a short answer stops or
loops decides its score. So every gap in the table needs seed means, and the NCM's second seeds
(`gen-sft-seed1`, `gen600-sft-seed1`) are now the deciding runs; the judge's two-to-one preference
for the AR was already seed 0 against seed 0, the AR's weaker seed.

### Second SFT seed for the 600M AR (`ar600-sft-seed1`, finished 14:00 Central 2026-11-27, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

`ar600-sft-big` with `--seed 1` (data order only), same 1,500 questions. One Spot A10G, about 4.6
hours, about $4; the instance ended itself. Eval loss 1.378 (seed 0: 1.380).

| | ROUGE-L [95%] | precision | recall | hits 512 limit | by length |
|---|---|---|---|---|---|
| AR 600M large-batch, seed 0 | 0.260 [0.252, 0.268] | 0.307 | 0.271 | 20% | 0.477 / 0.281 / 0.269 / 0.222 |
| AR 600M large-batch, seed 1 | 0.268 [0.259, 0.276] | 0.322 | 0.279 | 17% | 0.514 / 0.283 / 0.283 / 0.226 |

Paired: seed 1 minus seed 0 +0.008 [+0.002, +0.014]; seed 1 minus the 600M NCM (large batch)
+0.029 [+0.023, +0.035].

In words: the 600M AR's strength on short answers was not luck; the second seed is even better on
them (0.514 on one-region references) and a little better overall. Its lead over the 1B AR holds
across seeds, so with this recipe the 600M-pretrained AR is simply the better question answerer
here, despite the same eval loss as before. The more useful number is the spread: two SFT seeds of
the same model differ by 0.008 ROUGE-L, more than the 0.005 gap between the 1B NCM and AR. So the
1B tie can only be called once the 1B seeds (`gen-sft-seed1`, `ar-sft-seed1`) are in, and the
paper should report the mean over seeds with the seed spread next to it. Mean of the two 600M AR
seeds: 0.264, against 0.239 for the 600M NCM (its second seed is running).

### Judge and BERTScore on the large-batch models (`judge-big`, finished 10:54 Central 2026-11-27, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Same judge and settings as `judge1500` (Qwen2.5-7B-Instruct, both orders, reference shown;
BERTScore rescaled). One Spot L40S, about 25 minutes, about $0.70; the instance ended itself.

| pairing (both large-batch SFT unless noted) | first preferred [95%] | first wins | second wins | split | BERTScore first | BERTScore second |
|---|---|---|---|---|---|---|
| NCM 1B vs AR 1B | 0.33 [0.31, 0.34] | 12% | 47% | 42% | 0.11 | 0.14 |
| NCM 600M vs AR 600M | 0.31 [0.30, 0.33] | 10% | 49% | 42% | 0.09 | 0.16 |
| NCM 1B, small-batch vs large-batch SFT | 0.43 [0.42, 0.44] | 15% | 28% | 58% | 0.05 | 0.11 |

In words: the judge agrees the recipe made the NCM better (the large-batch model is preferred
0.57 to 0.43 and its BERTScore doubles, 0.05 to 0.11), but it does not see the near tie ROUGE-L
shows at 1B. The AR is still preferred about two to one and wins decisively four times as often
as the NCM; the gap is a little wider than with the old recipe (NCM preferred 0.36 then, 0.33
now), because the recipe improved the AR's answers as the judge reads them too (BERTScore 0.09 to
0.14). So ROUGE-L, which rewards getting the right words in roughly the right place, now puts the
two level at 1B, while a reader still finds NCM's text less coherent. Both measures should go in
the paper side by side; the gap between them is itself the finding about what NCM gets wrong.
Same disclosures as `judge1500`: one 7B judge, first-position lean 0.21.

### Region-autoregressive baseline (`gen-region`, finished 22:28 Central 2026-11-26, exit 0)

The 1B-pretrained generator fine-tuned on one-region examples (question plus answer so far as the
prompt), all 48,000 steps at 6,656 tokens per step (about the compute of the NCM SFT; it saw
about 57% as many answer tokens), then the same 1,500 questions written one region at a time.
One L40S, about 4.8 hours, about $9; the instance ended itself.

| | ROUGE-L [95%] | precision | recall | 1-region | 2-4 | 5-8 | 9-16 | doubled words | repeated bigrams | regions exact / within 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| NCM 1B, one canvas (eval1500) | 0.222 [0.216, 0.228] | 0.237 | 0.239 | 0.31 | 0.22 | 0.24 | 0.20 | 6.2% | 21.0% | 20% / 49% |
| NCM 1B, region by region | 0.207 [0.201, 0.213] | 0.241 | 0.209 | 0.32 | 0.20 | 0.23 | 0.19 | 8.5% | 27.4% | 16% / 41% |

Paired: region by region minus one canvas -0.015 [-0.019, -0.012]; the 1B AR minus region by region
+0.030 [+0.025, +0.034].

In words: writing one region at a time is worse than the single canvas, not better. It repeats
more (seeing earlier regions as finished text did not stop doubled words, which happen inside a
region), its length is no closer (it stops early more often: recall 0.209), and it gains only a
hair on one-region answers (0.32 against 0.31). It takes about 111 generator passes per answer
instead of 16 (2.8 s per answer on an L40S alone). So the single-canvas design holds up against
the baseline a reviewer would ask for. Disclosures: it saw 57% as many answer tokens at equal
compute, it starts from a generator pretrained for whole canvases, and it is one run.

### LLM judge and BERTScore on the 1,500 questions (`judge1500`, finished 17:07 Central, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

Qwen2.5-7B-Instruct read the request, the reference and both answers, in both orders; "NCM
preferred" is its probability that NCM's answer is better, averaged over the two orders (0.5 is a
tie). A decisive win needs both orders to agree. BERTScore is F1 against the reference with
roberta-large, rescaled so that unrelated text scores about 0. One A10G, about 1 hour, about $1;
its first attempt crashed on a tokenizer API change (f133916) within minutes.

| pairing | NCM preferred [95%] | NCM wins | AR wins | split | BERTScore NCM | BERTScore AR |
|---|---|---|---|---|---|---|
| 600M vs 600M | 0.35 [0.33, 0.36] | 12% | 45% | 43% | 0.04 | 0.12 |
| 1B vs 1B | 0.36 [0.34, 0.37] | 12% | 41% | 48% | 0.05 | 0.09 |
| NCM 1B vs AR 10B | 0.21 [0.19, 0.22] | 5% | 65% | 30% | 0.05 | 0.24 |

In words: the judge and BERTScore both see a larger equal-data gap than ROUGE-L did. The AR wins
decisively about three to four times as often as NCM, even though a fifth of its answers loop to
the 512-token limit (the judge still prefers the AR on those, 0.59 to 0.41). NCM's text is
judged less coherent: right-shaped answers with garbled words, which ROUGE-L half-credits and a
reader does not. BERTScore near 0 for NCM means its answers are barely closer in meaning to the
reference than unrelated text is. NCM fares worst on one-region answers (preferred 0.31) and best
on the longest (0.39), matching the length diagnosis. Disclosures: a 7B judge with a strong lean
toward whichever answer is shown first (0.15 to 0.24), which is why both orders are averaged and
many verdicts split; one judge model; the reference is shown to it.

### 1,500-question eval (`eval1500`, finished 14:24 Central 2026-11-26, exit 0)

Superseded 2026-12-02: the AR answers in this section were made with the AR's start token hidden
(see the top of this file). Its AR scores, loop shares and judge figures, and every NCM-against-AR
gap here, are too kind to the NCM; the NCM-only figures stand.

The same benchmark as before on 1,500 validation questions (seed 0) instead of 200, so gaps under
0.02 can be told apart from noise. Default decoding, scored with `scripts/score_answers.py`. One A10G
(g5.xlarge), about 5.1 hours, about $5.10; the instance ended itself.

| model (pretraining tokens) | ROUGE-L [95%] | precision | recall | 1-region | 2-4 | 5-8 | 9-16 | doubled words | repeated bigrams | hit 512 limit |
|---|---|---|---|---|---|---|---|---|---|---|
| NCM (600M) | 0.219 [0.213, 0.225] | 0.237 | 0.233 | 0.27 | 0.23 | 0.24 | 0.20 | 6.4% | 21.1% | 0% |
| AR (600M) | 0.244 [0.237, 0.251] | 0.266 | 0.258 | 0.34 | 0.26 | 0.26 | 0.22 | 2.9% | 42.6% | 19% |
| NCM (1B) | 0.222 [0.216, 0.228] | 0.237 | 0.239 | 0.31 | 0.22 | 0.24 | 0.20 | 6.2% | 21.0% | 0% |
| AR (1B) | 0.237 [0.229, 0.244] | 0.261 | 0.252 | 0.36 | 0.25 | 0.25 | 0.21 | 2.9% | 45.8% | 22% |
| AR (10B, node recipe) | 0.285 [0.277, 0.293] | 0.352 | 0.281 | 0.56 | 0.32 | 0.29 | 0.24 | 1.4% | 33.6% | 12% |

Questions per length bucket: 64 / 275 / 504 / 657. Gaps, paired per question:

- AR minus NCM at 600M: 0.025 [0.021, 0.030]; at 1B: 0.015 [0.010, 0.019]; AR 10B minus NCM 1B:
  0.063 [0.057, 0.070].
- 600M to 1B: NCM +0.003 [+0.000, +0.005]; AR -0.008 [-0.013, -0.003].

In words: the 200-question numbers held up, with intervals now a third as wide. At equal data the
AR is ahead at both sizes and the gap is real, not noise: 0.025 at 600M and 0.015 at 1B. The gap
narrows because the AR got slightly worse with more data while NCM gained a hair, so neither model
clearly benefits from going from 600M to 1B tokens with this recipe. The AR's lead is largest on
one-region answers (0.36 vs 0.31 at 1B), which fits the oracle result that NCM's length handling
costs most there. The AR's text repeats far more: a fifth of its answers loop until the 512-token
limit, and 42-46% of its word pairs are repeats against NCM's 21%; ROUGE-L barely charges for that.
NCM's length guess: 20% of canvases exactly right, 49% within one region, MORE used on 7%.

Disclosures: NCM is 170M parameters against the AR's 135M; one run and one seed each; SFT batch
2,048 tokens for both; the 10B AR used a different recipe (65,536-token batches on 8x B300).
Seconds per answer here (NCM 0.6-0.75 s, AR 9.4-11.2 s) are inflated because three pairings shared
one GPU, and the AR ran eager; use the `speed15` table below for speed.

### Speed, tokenizer ceiling and decoding sweep (`speed15`, finished 12:53 Central 2026-11-26, exit 0)

One L40S (g6e.xlarge), about 3.1 hours, about $5.80. The instance ended itself.

Speed, random weights, fixed answer lengths, bf16, AR compiled with a static KV cache (its fastest
setting here), seconds per batch:

| batch | tokens | NCM | AR | AR / NCM |
|---|---|---|---|---|
| 1 | 32 | 0.30 | 0.28 | 0.9 |
| 1 | 128 | 0.29 | 1.13 | 3.8 |
| 1 | 512 | 0.31 | 4.61 | 15.1 |
| 16 | 512 | 0.97 | 4.82 | 5.0 |
| 64 | 128 | 0.92 | 1.43 | 1.5 |
| 64 | 512 | 3.83 | 5.72 | 1.5 |

In words: one user at a time, NCM's time barely moves with answer length (16 passes either way)
while the AR's grows with every token, so the lead is zero for a one-region answer and 15x at 512
tokens. With 64 questions at once the GPU is busy either way and the lead shrinks to 1.5x. The
"15x per answer" figure from the benchmarks was against eager AR at batch 1; it holds only for
long answers.

Tokenizer ceiling, the same 1,500 validation answers the eval uses: the frozen tokenizer rebuilds
99.93% of tokens (numbers 100%, capitalized words 99.90%, region seams 99.92%), 93.1% of answers
word for word, every answer's end in the right place, and ROUGE-L 0.998 against the original. The
tokenizer is not what limits NCM; what it loses is worth under 0.002 ROUGE-L.

Decoding sweep, 1B NCM against the 1B AR, 500 validation questions (seed 0), settings from the
HazyResearch reference (soft temperature 1.0; frequency penalty 2.0 and deficit 1.0 with an
allowance from the SFT training canvases; adjacency 5,4,0.5):

| NCM decoding | ROUGE-L [95%] | precision | recall | doubled words | repeated bigrams | median length |
|---|---|---|---|---|---|---|
| plain | 0.223 [0.211, 0.235] | 0.236 | 0.235 | 6.2% | 20.7% | 1.01x |
| adjacency penalty | 0.222 [0.210, 0.234] | 0.241 | 0.233 | 5.5% | 20.0% | 1.00x |
| soft decisions | 0.152 [0.139, 0.165] | 0.378 | 0.127 | 37.9% | 38.4% | 1.02x |
| frequency penalties | 0.089 [0.075, 0.104] | 0.267 | 0.079 | 1.0% | 2.3% | 0.01x |
| soft + all penalties | 0.064 [0.052, 0.077] | 0.296 | 0.047 | 0.4% | 0.5% | 0.00x |

The AR scored 0.234 on these questions; AR minus plain NCM is 0.011 [0.004, 0.019].

In words: the adjacency penalty trims doubled words a little (6.2% to 5.5%) and changes nothing
else. Soft decisions hurt badly: short answers survive, but longer ones fill with doubled words and
runs of blank lines. The frequency penalties look like a bug in my port rather than a finding:
half the answers came out three tokens or shorter while the canvas size was unchanged, so the
answer is ending at an early PAD. The code confirms the cause: PAD is counted in the allowance and
is the most common canvas word, and the deficit adds deficit x (PAD's expected count) to PAD's
logit at the first positions, which on a long canvas outweighs any real word. Excluding PAD from
both penalties is the fix, then a rerun of those two rows (about an hour on an A10G, about $1).
Soft decisions also differ from the reference in that the second pass of a two-step level sees hard
picks, and the soft temperature was not tuned; one setting, one seed.

Rerun with the stop token kept out of the penalties (fix 6254d44; job `decode-fix`, A10G, finished
14:15 Central, exit 0, about 1.3 hours, about $1.30, instance ended itself). Same 500 questions and
settings; the change against plain is paired per question:

| NCM decoding | ROUGE-L [95%] | change vs plain [95%] | precision | recall | doubled words | repeated bigrams | median length |
|---|---|---|---|---|---|---|---|
| plain | 0.223 [0.211, 0.235] | | 0.236 | 0.235 | 6.2% | 20.7% | 1.01x |
| adjacency penalty | 0.222 | -0.001 [-0.002, 0.000] | 0.241 | 0.233 | 5.5% | 20.0% | 1.00x |
| frequency penalties + adjacency | 0.215 [0.204, 0.227] | -0.008 [-0.009, -0.006] | 0.237 | 0.224 | 3.1% | 12.5% | 1.00x |
| soft decisions | 0.152 | -0.071 [-0.077, -0.065] | 0.378 | 0.127 | 37.9% | 38.4% | 1.02x |
| soft + all penalties | 0.204 [0.192, 0.216] | -0.019 [-0.024, -0.014] | 0.255 | 0.191 | 2.6% | 8.7% | 0.89x |

In words: with the bug gone, the penalties do what they are for. Doubled words halve (6.2% to 3.1%)
and repeated word pairs fall from 21% to 13%, while ROUGE-L drops slightly, because the penalty
mostly swaps one wrong word for another: the same garbled sentence with "combatingativity" turned
into "loginativity". Only 30 of 500 answers are unchanged. They make the text less repetitive,
not more correct. Soft decisions lose on every setting tried. None of the reference's decoding
tricks closes the gap to the AR at these strengths; tuning them is not done.

Earlier state: Running or queued at 18:40 Central (each launch tries p5.4xlarge first):
- `gen-gentle` finished at 18:22 (exit 0, instance terminated). Its 16-level variant did NOT run:
  pretraining ran out of GPU memory at 16,384 tokens per batch (327 positions per region), so
  there is no 16-level generator result. Not rerun, since the 10-level result showed no gain;
  a rerun needs 8,192 tokens per batch.
- `tok-curve-a` finished at 18:44 (exit 0, instance terminated). On the final recipe: 6 levels
  99.55%, 8 levels 99.86%, 9 levels 99.88%, 11 levels 99.90%. Eight is the knee: three more
  levels buy 0.04 points, two fewer cost 0.31 (about three times the wrong tokens).
- `gen-slot` (running since 18:43 on an L40S): slot-sticker variant done, 18,000-step plain
  variant in progress.
- `tok-curve-b` (launching since 19:21): corrected compiled speed benchmark, then 7- and 5-level
  tokenizers.

Decision for the owner is deferred until `gen-slot` reports: the schedule cannot be chosen for
the generator until some small generator writes non-repeating text.

Spend so far is roughly $20 to $25 of L40S time (about 11 instance hours at about $1.90 to $2.24
per hour, prices from memory); the cloud key cannot read billing, so check the console for the real figure.

## Next steps

The 2026-12-08 directive at the top of this file replaces the 2026-12-05 list. What that list held
and where it went: the distilled model's second seed is phase 4; the speed rebuild and the cheap
leftovers are phase 1; teacher variants, rollout plus distillation and 10B are paused.

2026-12-14: the owner closed out all experiments ("yeah, just close everything out"). The one
next step is the paper write-up. No run is queued and the paused items above are closed, not run.

## Decisions waiting on the owner (2026-12-05)

Note, 2026-12-14 close-out: the experiments these items could have led to are closed (teacher
variants, rollout with distillation, a verifier). What remains open is paper framing only: which
NCM row is the main one, and whether guidance is in the headline setting.

- Does the paper's main NCM row become the distilled model? It is the best NCM (0.257, 0.267 with
  guidance; judge 0.23 against the AR, 0.54 against the plain NCM) but it needs a trained AR,
  which the plain row does not. Both rows can be printed.
- The teacher: 1B same-text AR (used), or the 10B AR; what to do where the teacher runs to the
  limit (dataset's answer kept now); greedy (used) or sampled. All three were my defaults.
- Guidance in the headline setting or not: +0.010 ROUGE-L at twice the passes, and the judge does
  not prefer the guided answers (0.51).
- Whether rollout joins the standard recipe (2.1x SFT time, +0.012, more doubled words), now
  mostly a question of whether to try it with distillation (step 3).
- The gentler schedule top (`gen-gtop`): dropped permanently by the owner on 2026-12-08.
- An AR or LM verifier to choose among candidates leans on an AR at inference, which the
  2026-12-01 reversal (training only) did not cover.
- The stale six-hourly scheduled task: deleted on 2026-12-08 at the owner's request.
- Real spend: the cloud key cannot read billing. By my estimates the total is past the $500 alert.

Settled since 2026-11-16 (kept for the record): one coarse code per 32-token region, yes; benchmark
on both ROUGE-L and an LLM judge, yes; 131,072-token SFT batches are the standard; 12 levels at
inference; 2026-11-29: the 15-level series stays for the paper, run at 12 levels, with the 12-level
retrain as an ablation and 12-level training only for runs that start fresh; length stays as is.

## Literature update (2026-11-27)

No scoop found: nobody claims adaptive output length for NCM or any multiscale/hierarchical VQ text
model. GitHub items were read directly; arXiv items come from search snippets only (arxiv.org was
blocked for the sweep), so check each before citing.

- NCM ecosystem: Red-fuchs/ncm-modular `torch-150m` has no commits since 11-12 and no 150M results;
  its earlier 27M pilot had AR beating NCM (57.6% vs 51.0% exact match), another small-scale AR
  win. HazyResearch/ncm issue #30 (11-20): NCM from scratch on TinyStories; a self-trained
  tokenizer cost about 1.4x generative perplexity, k-means codebook init halved it. PR #12 (open):
  level budgets and early exit, prior art for our truncated schedule. PR #7 (open, no numbers):
  a small causal decoder against stuttering, the advisor's doubled-word idea. PR #22 (merged
  11-23) fixes the `quadratic` schedule; we do not use it.
- Prior art for the pad-regions fix: VoidPadding (2606.17999), a separate padding token so the end
  marker only means "end". For a length decided after a draft: Survival-Guided Length Control
  (2608.26374). For a level-0-style length head: Predict-then-Diffuse (2605.04215), PILL
  (2609.02108). Zhan et al. (2608.22274) find the lengths that suit denoising need not match the
  reference, which may be part of why BLANK/MORE learned so little.
- Block diffusion (our region-by-region baseline): "When to Commit?" (2604.23994) and Adaptive
  Block Diffusion (2606.29275) report a train/decode mismatch for blockwise decoding of models
  trained on whole sequences; our baseline started from a whole-canvas pretrain, so disclose it.
- Doubled words in parallel decoding: CoCommit (2607.04469), SetCommit (2610.31120, training-free),
  Mean-Field Parallel Decoding (2606.15805), PACT (2611.04152), remasking (NAVIRA 2606.06031,
  R2D 2610.30744). Candidates for NCM's last levels.
- Compute and evaluation: "Revisiting the 16x Pretraining Compute Gap" (2610.17590) and "How
  Efficient Are Diffusion LMs?" (2510.18480, AR wins throughput in most settings) for iso-FLOP
  framing; judge practice: both orders and position consistency (2406.07791, 2602.02219).

## Literature (checked 2026-11-16)

- Adaptive answer length inside NCM is still unclaimed. The NCM paper names input-dependent
  schedules as future work and never handles variable output length.
- Prior art to cite for the length mechanisms: Mask-Predict (2019), DreamOn (2602.01326),
  "Diffusion LMs are natively length-aware" (2603.06123), DAEDAL (2508.00819), CARVE (2608.30922),
  FlexMDM (2509.01025). Ours differs by deciding length at the coarsest level of a multiscale
  hierarchy and adjusting it region by region.
- Scoop risk: github.com/Red-fuchs/ncm-modular, branch `torch-150m` (2026-11-12), has a
  FLOP-matched 150M AR-vs-NCM harness using the authors' released tokenizer. No results yet.
- NCM repo issue #26: NCM is 7-8x faster than same-shape AR at batch 1, but the gap closes with
  batch size. State speed per batch size.

## Useful commands

```
uv run pytest -q -m "not gpu"                      # 77 pass, 1 GPU-only skipped
bash scripts/aws/status.sh                          # running instances and quota requests
aws s3 ls s3://smolncm-699475951083-us-east-1/runs/ # results by job
```

Launch pattern (one variant per `run` line; commit first):

```
bash scripts/aws/launch.sh --name <job> --type g6e.2xlarge --hours 3 \
  --pull "data/tokenizer" --sync "runs/<job>" -- bash -c '
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { python -u scripts/train_tokenizer.py --data data/tokenizer --out runs/<job>/$1 \
  --steps 8000 --tokens-per-batch 32768 --lr 2e-4 --warmup-steps 500 --eval-every 2000 \
  --device cuda "${@:2}" || echo "variant $1 failed with $?"; }
run a-norm-untied --prequant-norm --untie-output --ema-decay 0.95'
```
