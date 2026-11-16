# smolncm working notes for Claude

Read `docs/STATUS.md` first: it says where the project stands and what to run next.

## What this is

A small question-answering model built on Next-Concept Modeling (arXiv 2610.14162, code
github.com/HazyResearch/ncm), with the owner's extension: adaptive answer length. It is compared
against an AR baseline with SmolLM2-135M's architecture trained on the same data. The owner plans a
paper, so ablations and honest accounting matter more than a single headline number.

## How to work with the owner

- The owner steers the architecture by describing it. Implement a design choice only when the
  description is specific enough; otherwise ask. Plain infrastructure (data, training loops,
  scripts) you may write yourself, but flag real design choices.
- Explain numbers in words: say what a result means about the text, not only the metric.
- Report clock times in US Central.
- `DESIGN.md` stays short, lowercase and casual, built from the owner's own words plus an ablation
  list. Do not turn it into a spec.
- When compute is short, prefer ablation coverage over closing small NCM-vs-AR fairness gaps, and
  disclose every gap (tokens seen, steps finished) next to the result.

## Rules

- State what you will build and the one check that proves it before starting; run the check and
  show its output before saying it is done. A skipped or timed-out check is "not run".
- Tests first where the suite covers the code: `uv run pytest -q -m "not gpu"`.
- Smallest change that solves the problem; no drive-by edits; frozen dataclasses for config.
- ASCII prose, sentence-case headings, no emoji, no em dashes. Comments say why.
- Commits: `<type>: <description>`, imperative, body says why. Never add a Claude byline or
  Co-Authored-By trailer.
- Finish by listing what you did not do and any assumption you made.

## Compute: AWS

- Account 699475951083, region us-east-1. On the laptop the CLI uses the SSO profile `smolncm`
  (`aws sso login --profile smolncm --use-device-code`). In a cloud session it uses the access
  key in the environment (IAM user `smolncm-cloud`: project bucket plus instances tagged
  `project=smolncm`, nothing else). If `aws` is missing, install AWS CLI v2 user-local.
- Everything goes through `scripts/aws/launch.sh`: it ships the committed HEAD, starts one
  instance, and the instance syncs results to S3 and terminates itself when the job ends or its
  hour cap passes. Commit before launching. `scripts/aws/status.sh` lists instances and quotas.
- Bucket `s3://smolncm-699475951083-us-east-1`: `data/tokenizer` (150M tokens, prepared),
  `runs/<job>` (results), `runs/_jobs/<job>/{job.log,exit.json}`, `runs/node-run-1` (models from
  the first 8x B300 run).
- Always give a job an hour cap, check that nothing is left running when you finish, and say what
  each launch costs. Budget alerts exist at $500, $2,000 and $5,000 total and $300 per day.
- GPU capacity runs out per zone and per type; the launch script tries every zone. An L40S
  (g6e.xlarge or g6e.2xlarge) fits 32k-token tokenizer batches; 65k runs out of memory.
