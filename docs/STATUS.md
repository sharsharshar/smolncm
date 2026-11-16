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

## Next steps, in order

1. Job `tok-fix` (launched 2026-11-16, results in `runs/tok-fix/` in S3): fix A = norm + untied
   output + EMA decay 0.95; fix A+B = A plus the level filter. Read each variant's `log.jsonl`:
   does full-depth accuracy keep rising past 75%, and does the commitment loss stay flat?
2. If the fixes work, combine them with more capacity (v2's second full-resolution level, or
   bigger codebooks) and a gentler schedule, aiming for well above 95% exact tokens.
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
- The H100 quota is 64 vCPUs: up to four single-H100 p5.4xlarge, not the 8-GPU machine.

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
