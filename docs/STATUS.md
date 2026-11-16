# Status (updated 2026-11-16)

## Where things stand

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
| tok-long2 (running) | 16 levels, 8,192 entries, 30,000 steps | 99.49% at 3,000, 99.73 at 6,000, 99.79 at 15,000, 99.81 at 24,000 |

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

## Running overnight (started 2026-11-16, 01:15 Central)

Two jobs, each on its own L40S (g6e.xlarge is 4 vCPUs, so two fit in the 8-vCPU G quota), 5-hour
caps, all variants on the A+B recipe. Results land in `runs/<job>/<variant>/log.jsonl` in S3.

- `tok-cap2`: `a-2full` (1,2,8,32,32), `b-cb16k`, `c-2full-cb16k`, `d-base-30k` (30,000 steps).
- `tok-levels`: more codes per token. `a-7lv` (1,2,4,8,16,32,32), `b-10lv`
  (1,2,4,8,16,16,32,32,32,32), `c-10lv-cb8k` (same, 8,192 entries), `d-16lv-cb8k`
  (1,2,4,8,8,16,16,16,32,32,32,32,32,32,32,32, 8,192 entries).

Why `tok-levels`: the authors' text tokenizers spend 4 to 11 codes per token (OpenWebText: 32
levels of 8,192 entries over 1,024 tokens; LM1B: 12 levels over 128), ours spends 1.3. Their
encoder is a plain embedding lookup and their decoder one block, like ours, so code count is the
largest remaining difference. More levels means more generator passes: the owner picks the point
on the accuracy-versus-levels curve.

Reading at 04:00 Central (`tok-cap2` and `tok-levels` both finished, exit 0, instances
terminated; longer training of the base recipe levels off at 78.9%): the number of full-resolution levels is the lever. Full-depth accuracy by
count of 32-per-region levels: one 76.9%, two 93.3-93.5% (with or without gentle steps before
them), four 99.0%, eight 99.72%. Whole 512-token sequences exact: 1.4%, 10%, 50%, 76%. Codebook
size matters only when levels are few: 16,384 entries lift two full levels from 93.3 to 96.1, but
8,192 adds nothing at ten levels. Commitment stays flat in every run and falls as levels are added.
The 16-level run gained only 0.01 points over its last 2,000 steps, so 99.95% is not yet reached.

Reading at 06:30 Central (`tok-full` finished, exit 0, instance terminated): the gentle middle
levels are worth 0.2 to 0.4 points at equal full-resolution depth (four full: 98.63 without them,
99.0 with; eight full: 99.48 against 99.65-99.72) and cost three to five extra generator passes.
At 16 levels the codebook barely matters (99.65 at 4,096 entries, 99.72 at 8,192). Longer training
of the 16-level variant is levelling off near 99.8%, with 84% of whole 512-token sequences exact,
so steps alone will not reach the paper's 99.95%.

Queued for the first free GPU (none of either kind at 06:30): `tok-deep`, three checks of what
could close the last 0.2 points with existing options. 20 levels with twelve at full resolution;
16 levels with the authors' codebook decay 0.99 in place of 0.95; 16 levels with 16,384 entries.

Overnight procedure (the owner asked for no interaction until morning): when a job ends, record
its numbers in the table above, commit and push, then launch the round that follows from them.
Try p5.4xlarge first on every launch and fall back to g6e. Stop conditions: full-depth accuracy
of 99% or better, a choice that changes the design rather than tunes it, or any job above ~$50.

## Next steps, in order

1. Capacity on the stable recipe (job name `tok-cap2`): A+B with (a) a second full-resolution
   level, `--schedule 1,2,8,32,32`; (b) 16,384-entry codebooks, `--codebook-size 16384`; (c) both;
   and (d) A+B alone for 30,000 steps to see where longer training levels off now. On the unstable
   recipe (a) gave +5 points and (b) +9 before falling back.
2. Take the best combination to a gentler schedule, aiming for well above 95% exact tokens. If
   capacity still buys little, compare the remaining differences from the authors' tokenizer:
   linear-interpolation upsampling, learned level-1 down/up sampling, commitment loss averaged
   over levels (see `models/quant.py` in github.com/HazyResearch/ncm).
3. Ablate dead-code restarts: an NCM author reports they help reconstruction but hurt generation.
4. Only then retrain a small generator on the new tokenizer and check generated text with
   `scripts/sample_answers.py` before any full pretraining run.
5. Full runs need generator pretraining data again (the 10B-token set lived on the first node and
   is gone): rebuild it on AWS with `scripts/prepare_generator_data.py` and keep it in S3.

## Decisions waiting on the owner

- Keep one coarse code per 32-token region in the redesign? (Recommended: yes, adaptive length
  depends on regions being independent.)
- LLM judge for the benchmark, ROUGE-L only, or both? (`scripts/benchmark.py` writes
  `answers.jsonl` so a judge can be added later without regenerating.)
- GPU availability (2026-11-16): the P quota is 64 vCPUs, but single-H100 p5.4xlarge has no
  capacity on demand or Spot (Spot placement score 1 of 10 everywhere). One L40S (g6e) is usually
  found after trying zones; A10G (g5.2xlarge, 24 GB, untested with our batches) scores 9. The
  8x A100 p4d.24xlarge scores 9 but needs 96 P vCPUs; requests for 96 on demand and 64 Spot are
  open. For now plan jobs for one L40S at a time.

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
