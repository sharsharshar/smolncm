"""Run the whole node session: data prep, autotune, tokenizer, both pretrainings, both SFTs,
with ablations filling every GPU that would otherwise sit idle.

    python scripts/runbook.py --budget-minutes 170                  # on the node, inside the container
    python scripts/runbook.py --profile rehearsal --device cpu --gpus 4 --budget-minutes 25   # laptop rehearsal
    python scripts/runbook.py --dry-run                              # print the plan only

Main jobs start as soon as their inputs exist, on fixed GPUs. Ablations are fillers: they run on
any free GPU, get stopped when a main job needs it, and resume later. Pretraining step counts
come from the autotune measurements so each learning-rate schedule finishes in time, and every
job also carries a hard deadline. Status: runs/runbook/status.json; logs: runs/runbook/<job>.log.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-W", "ignore"]
DDP_EFFICIENCY = 0.85  # assumed scaling from 1 GPU (autotune) to N GPUs
FINAL_EVAL_SECONDS = 180  # reserved at the end of each training job for its last evaluation and save


@dataclass(frozen=True)
class Profile:
    tokenizer_data_tokens: int
    pretrain_tokens: int  # target per model; cut down if the measured speed says it won't fit
    val_tokens: int
    sft_limit: int | None
    tokenizer_steps: int
    tokenizer_batch: int
    sft_tokens: int  # tokens per model for SFT (about one pass over smol-smoltalk at full size)
    layers: int | None  # model depth override (rehearsal only)
    ablation_scale: str
    autotune_batches: str
    autotune_steps: int
    sft_minutes: float  # reserved for each SFT after pretraining
    eval_tokens: int  # tokens per evaluation batch (tiny for CPU rehearsals: the 49k-token heads are slow there)


PROFILES = {
    "full": Profile(150_000_000, 10_000_000_000, 5_000_000, None, 20_000, 32_768, 200_000_000, None,
                    "small", "16384,65536", 15, 20, 8192),
    # Enough tokenizer data for 4,096-entry codebooks to initialize; everything else tiny.
    "rehearsal": Profile(3_000_000, 300_000, 100_000, 2_000, 4, 2048, 40_000, 2,
                         "rehearsal", "2048", 2, 3, 256),
}

TOKENIZER_ABLATIONS = ("schedule", "decoder_depth", "nested_dropout")
GENERATOR_ABLATIONS = ("corruption", "loss_weighting", "region_sticker", "prompt_pretraining")
SFT_ABLATIONS = ("canvas_mix",)


@dataclass
class Job:
    name: str
    command: object  # list[str], or a function returning one (evaluated when the job starts)
    gpus: tuple[int, ...] = ()  # () for CPU-only jobs
    after: tuple[str, ...] = ()
    filler: bool = False  # ablation: runs on any one free GPU, may be stopped and resumed
    state: str = "pending"  # pending, running, done, failed, skipped
    process: subprocess.Popen | None = None
    assigned: tuple[int, ...] = ()
    started: float | None = None
    runs: int = 0
    notes: list[str] = field(default_factory=list)


class Runbook:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.profile = PROFILES[args.profile]
        self.start = time.time()
        self.end = self.start + args.budget_minutes * 60
        self.runs = ROOT / "runs"
        self.logs = self.runs / "runbook"
        self.logs.mkdir(parents=True, exist_ok=True)
        split = args.ncm_gpus or args.gpus // 2
        self.ncm_gpus, self.ar_gpus = tuple(range(split)), tuple(range(split, args.gpus))
        self.matched_tokens: float | None = None
        self.jobs = {job.name: job for job in self._plan()}
        self.done_dir = self.logs / "done"
        self.done_dir.mkdir(exist_ok=True)
        for job in self.jobs.values():
            if (self.done_dir / job.name).exists() and not args.fresh:
                job.state = "done"  # finished in an earlier run of the runbook

    # --- the plan ----------------------------------------------------------------------

    def _plan(self) -> list[Job]:
        p, a = self.profile, self.args
        layers = ["--layers", str(p.layers)] if p.layers else []
        workers = ["--workers", str(a.workers)]
        jobs = [
            Job("prep_tokenizer", PY + ["scripts/prepare_tokenizer_data.py", "--train-tokens", str(p.tokenizer_data_tokens),
                                        "--val-tokens", str(max(100_000, p.tokenizer_data_tokens // 100))]),
            Job("prep_generator", PY + ["scripts/prepare_generator_data.py", "--stage", "pretrain", "--train-tokens",
                                        str(p.pretrain_tokens), "--val-tokens", str(p.val_tokens), *workers]),
            Job("prep_sft", PY + ["scripts/prepare_generator_data.py", "--stage", "sft"]
                + (["--sft-limit", str(p.sft_limit)] if p.sft_limit else [])),
            Job("prep_ar", PY + ["scripts/prepare_ar_data.py", *workers], after=("prep_generator",)),
            Job("autotune_generator", self._autotune("generator", layers), gpus=self.ncm_gpus[-1:]),
            Job("autotune_ar", self._autotune("ar", layers), gpus=self.ar_gpus[-1:]),
            Job("tokenizer", lambda: self._tokenizer(), gpus=self.ncm_gpus[:1], after=("prep_tokenizer",)),
            Job("ncm_pretrain", lambda: self._pretrain("generator"), gpus=self.ncm_gpus,
                after=("tokenizer", "prep_generator", "autotune_generator")),
            Job("ar_pretrain", lambda: self._pretrain("ar"), gpus=self.ar_gpus, after=("prep_ar", "autotune_ar")),
            Job("ncm_sft", lambda: self._sft("generator"), gpus=self.ncm_gpus, after=("ncm_pretrain", "prep_sft")),
            Job("ar_sft", lambda: self._sft("ar"), gpus=self.ar_gpus, after=("ar_pretrain", "prep_sft")),
        ]
        ablation = ["scripts/run_ablations.py", "--scale", p.ablation_scale, "--tokenizer", "runs/tokenizer/tokenizer.pt",
                    "--deadline", str(self.end - FINAL_EVAL_SECONDS), "--device", a.device]
        for names, after in ((TOKENIZER_ABLATIONS, ("prep_tokenizer",)),
                             (GENERATOR_ABLATIONS, ("tokenizer", "prep_generator")),
                             (SFT_ABLATIONS, ("tokenizer", "prep_generator", "prep_sft"))):
            for name in names:
                jobs.append(Job(f"ablation_{name}", PY + ablation + ["--names", name], after=after, filler=True))
        return jobs

    def _autotune(self, model: str, layers: list[str]) -> list[str]:
        return PY + ["scripts/autotune.py", "--model", model, "--out", f"runs/timing/{model}.json",
                     "--tokens-per-gpu", self.profile.autotune_batches, "--steps", str(self.profile.autotune_steps),
                     "--warmup", "1" if self.args.profile == "rehearsal" else "5", "--device", self.args.device, *layers]

    def _tokenizer(self) -> list[str]:
        p = self.profile
        steps = p.tokenizer_steps
        return PY + ["scripts/train_tokenizer.py", "--data", "data/tokenizer", "--out", "runs/tokenizer",
                     "--steps", str(steps), "--tokens-per-batch", str(p.tokenizer_batch),
                     "--warmup-steps", str(max(1, steps // 20)), "--eval-every", str(steps),
                     "--eval-tokens-per-batch", str(p.eval_tokens),
                     "--deadline", str(self.end - 2 * p.sft_minutes * 60), "--device", self.args.device]

    def _pretrain(self, model: str) -> list[str]:
        """Step count from the measured speed and the time left before this job's deadline."""
        p, gpus = self.profile, (self.ncm_gpus if model == "generator" else self.ar_gpus)
        best = json.loads((self.runs / "timing" / f"{model}.json").read_text())["best"]
        deadline = self.end - p.sft_minutes * 60 - FINAL_EVAL_SECONDS
        rate = best["tokens_per_s"] * len(gpus) * DDP_EFFICIENCY
        tokens_per_batch = best["tokens_per_gpu"] * len(gpus)
        tokens = self._matched(deadline)
        steps = max(10, int(tokens // tokens_per_batch))
        self.jobs[f"{'ncm' if model == 'generator' else 'ar'}_pretrain"].notes.append(
            f"plan: {tokens / 1e9:.2f}B tokens in {steps} steps of {tokens_per_batch} at ~{rate:,.0f} tok/s, "
            f"compile {best['compile']}")
        common = ["--stage", "pretrain", "--steps", str(steps), "--tokens-per-batch", str(tokens_per_batch),
                  "--warmup-steps", str(min(1000, max(1, steps // 20))), "--eval-every", str(max(1, steps // 10)),
                  "--eval-tokens-per-batch", str(p.eval_tokens),
                  "--deadline", str(deadline), "--device", self.args.device]
        common += ["--compile"] if best["compile"] else []
        common += ["--layers", str(p.layers)] if p.layers else []
        if model == "generator":
            return self._torchrun(gpus) + ["scripts/train_generator.py", *common, "--tokenizer",
                                           "runs/tokenizer/tokenizer.pt", "--data", "data/generator/pretrain",
                                           "--out", "runs/ncm-pretrain"]
        return self._torchrun(gpus) + ["scripts/train_ar.py", *common, "--data", "data/ar/pretrain",
                                       "--out", "runs/ar-pretrain"]

    def _matched(self, deadline: float) -> float:
        """One pretraining token count for both models (fairness: same data), set when the first
        of them starts: whatever the slower of the two can finish before the deadline."""
        if self.matched_tokens is None:
            seconds = max(60.0, deadline - time.time() - FINAL_EVAL_SECONDS)
            rates = []
            for model, gpus in (("generator", self.ncm_gpus), ("ar", self.ar_gpus)):
                best = json.loads((self.runs / "timing" / f"{model}.json").read_text())["best"]
                rates.append(best["tokens_per_s"] * len(gpus) * (DDP_EFFICIENCY if len(gpus) > 1 else 1.0))
            self.matched_tokens = min(self.profile.pretrain_tokens, min(rates) * seconds)
            self._say(f"matched pretraining budget: {self.matched_tokens / 1e9:.2f}B tokens per model "
                      f"(NCM ~{rates[0]:,.0f} tok/s on {len(self.ncm_gpus)} GPUs, AR ~{rates[1]:,.0f} on {len(self.ar_gpus)})")
        return self.matched_tokens

    def _sft(self, model: str) -> list[str]:
        p, gpus = self.profile, (self.ncm_gpus if model == "generator" else self.ar_gpus)
        best = json.loads((self.runs / "timing" / f"{model}.json").read_text())["best"]
        tokens_per_batch = best["tokens_per_gpu"] * len(gpus)
        steps = max(5, p.sft_tokens // tokens_per_batch)
        common = ["--stage", "sft", "--steps", str(steps), "--tokens-per-batch", str(tokens_per_batch),
                  "--warmup-steps", str(max(1, steps // 20)), "--eval-every", str(max(1, steps // 4)),
                  "--eval-tokens-per-batch", str(p.eval_tokens),
                  "--deadline", str(self.end - FINAL_EVAL_SECONDS), "--data", "data/generator/sft",
                  "--device", self.args.device]
        if model == "generator":
            return self._torchrun(gpus) + ["scripts/train_generator.py", *common, "--tokenizer",
                                           "runs/tokenizer/tokenizer.pt", "--init-from",
                                           "runs/ncm-pretrain/generator.pt", "--out", "runs/ncm-sft"]
        return self._torchrun(gpus) + ["scripts/train_ar.py", *common, "--init-from", "runs/ar-pretrain/model",
                                       "--out", "runs/ar-sft"]

    def _torchrun(self, gpus: tuple[int, ...]) -> list[str]:
        return PY + ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(len(gpus))]

    # --- the scheduler -------------------------------------------------------------------

    def run(self) -> None:
        self._say(f"runbook start: budget {self.args.budget_minutes} min, ends {time.ctime(self.end)}, "
                  f"profile {self.args.profile}, {self.args.gpus} GPUs (NCM {self.ncm_gpus}, AR {self.ar_gpus})")
        while any(j.state in ("pending", "running") for j in self.jobs.values() if not j.filler):
            self._tick()
            time.sleep(self.args.poll)
        for job in self.jobs.values():
            if job.state == "running":
                self._stop(job, "main jobs finished")
        self._write_status()
        self._say("runbook done. Copy runs/ off the node (scripts/node/pull_results.sh) and RELEASE THE NODE.")
        for job in self.jobs.values():
            self._say(f"  {job.name:24s} {job.state}" + (f"  ({'; '.join(job.notes)})" if job.notes else ""))

    def _tick(self) -> None:
        for job in self.jobs.values():
            if job.state == "running" and job.process.poll() is not None:
                ok = job.process.returncode == 0
                if job.filler and not ok and job.notes and job.notes[-1].startswith("stopped"):
                    job.state = "pending"  # a filler we stopped: resume later
                else:
                    job.state = "done" if ok else "failed"
                    if ok:
                        (self.done_dir / job.name).touch()
                    self._say(f"{job.name} {job.state} after {(time.time() - job.started) / 60:.1f} min")
        for job in self.jobs.values():
            if job.state == "pending" and any(self.jobs[d].state in ("failed", "skipped") for d in job.after):
                job.state = "skipped"
                self._say(f"{job.name} skipped: a job it needs failed")
        out_of_time = time.time() >= self.end - FINAL_EVAL_SECONDS
        for job in self.jobs.values():
            if job.state != "pending" or not all(self.jobs[d].state == "done" for d in job.after):
                continue
            if self._running() >= self.args.max_jobs:
                break
            if job.filler:
                fillers = sum(1 for j in self.jobs.values() if j.filler and j.state == "running")
                if not out_of_time and fillers < self.args.max_fillers:
                    free = [g for g in range(self.args.gpus) if g not in self._busy() and g not in self._reserved()]
                    if free:
                        self._launch(job, (free[0],))
            else:
                for other in self.jobs.values():
                    if other.filler and other.state == "running" and set(other.assigned) & set(job.gpus):
                        self._stop(other, f"stopped for {job.name}")
                if not set(job.gpus) & self._busy(main_only=True):
                    if not set(job.gpus) & self._busy():
                        self._launch(job, job.gpus)
        self._write_status()

    def _running(self) -> int:
        return sum(1 for j in self.jobs.values() if j.state == "running")

    def _busy(self, main_only: bool = False) -> set[int]:
        return {g for j in self.jobs.values() if j.state == "running" and not (main_only and j.filler) for g in j.assigned}

    def _reserved(self) -> set[int]:
        """GPUs a main job is about to need: its inputs are done or nearly so, so don't start fillers there."""
        reserved = set()
        for job in self.jobs.values():
            if not job.filler and job.state == "pending" and job.gpus:
                waiting = [self.jobs[d] for d in job.after if self.jobs[d].state != "done"]
                if all(d.state == "running" and d.name.startswith("autotune") for d in waiting):
                    reserved |= set(job.gpus)
        return reserved

    def _launch(self, job: Job, gpus: tuple[int, ...]) -> None:
        if time.time() >= self.end - FINAL_EVAL_SECONDS:
            job.state = "skipped"
            job.notes.append("out of time")
            self._say(f"{job.name} skipped: out of time")
            return
        command = job.command() if callable(job.command) else job.command
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        if self.args.device.startswith("cuda") and gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
        if self.args.device == "cpu":
            env["OMP_NUM_THREADS"] = "2"
        log = open(self.logs / f"{job.name}.log", "a")
        log.write(f"\n===== {time.ctime()} run {job.runs + 1}: {' '.join(command)}\n")
        log.flush()
        job.process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        job.state, job.assigned, job.started, job.runs = "running", gpus, time.time(), job.runs + 1
        self._say(f"{job.name} started on {'GPUs ' + str(list(gpus)) if gpus else 'CPU'}")

    def _stop(self, job: Job, reason: str) -> None:
        job.notes.append(reason)
        os.killpg(job.process.pid, signal.SIGTERM)
        try:
            job.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(job.process.pid, signal.SIGKILL)
            job.process.wait()
        self._say(f"{job.name} {reason}")
        job.state = "pending" if job.filler else "failed"

    def _write_status(self) -> None:
        status = {"elapsed_min": round((time.time() - self.start) / 60, 1),
                  "remaining_min": round((self.end - time.time()) / 60, 1),
                  "jobs": {j.name: {"state": j.state, "gpus": list(j.assigned), "runs": j.runs, "notes": j.notes}
                           for j in self.jobs.values()}}
        (self.logs / "status.json").write_text(json.dumps(status, indent=2))

    def _say(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - self.start) / 60:5.1f}m] {message}"
        print(line, flush=True)
        with open(self.logs / "runbook.log", "a") as handle:
            handle.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget-minutes", type=float, default=170, help="minutes from now until everything must stop")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--ncm-gpus", type=int, default=None, help="GPUs for NCM (default half); AR gets the rest")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 8), help="data-prep processes")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--poll", type=float, default=5.0)
    parser.add_argument("--max-fillers", type=int, default=8, help="ablation jobs at once (0 = no ablations)")
    parser.add_argument("--max-jobs", type=int, default=64, help="jobs at once; keep small on a laptop (memory)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="redo jobs an earlier run already finished")
    args = parser.parse_args()
    if args.gpus < 2 or (args.ncm_gpus is None and args.gpus % 2) or (args.ncm_gpus and not 0 < args.ncm_gpus < args.gpus):
        sys.exit("--gpus must be at least 2, split between NCM and AR (--ncm-gpus between 1 and gpus - 1)")
    book = Runbook(args)
    if args.dry_run:
        for job in book.jobs.values():
            where = f"GPUs {list(job.gpus)}" if job.gpus else ("any free GPU" if job.filler else "CPU")
            print(f"{job.name:24s} {where:18s} after {', '.join(job.after) or '-'}")
        return
    book.run()


if __name__ == "__main__":
    main()
