#!/usr/bin/env bash
# Runs once at boot on a training instance (EC2 user data); launch.sh prepends the job settings:
# JOB, BUCKET, REGION, HOURS, SYNC_DIRS, PULL_DIRS and JOB_CMD_B64. The instance terminates
# itself when the job ends, when anything here fails, or after HOURS, whichever comes first, so a
# forgotten or broken instance cannot keep billing.
set -u
LOG=/var/log/smolncm-job.log
exec > >(tee -a "$LOG") 2>&1
echo "boot $(date -u +%FT%TZ): job $JOB, cap $HOURS h"
shutdown -h +$((HOURS * 60)) "smolncm time cap reached"

WORK=/opt/smolncm
S3="s3://$BUCKET"
aws_s3() { aws --region "$REGION" s3 "$@"; }
sync_up() {
  for dir in $SYNC_DIRS; do
    [ -d "$WORK/$dir" ] && aws_s3 sync --only-show-errors "$WORK/$dir" "$S3/$dir"
  done
  aws_s3 cp --only-show-errors "$LOG" "$S3/runs/_jobs/$JOB/job.log"
}
finish() {
  echo "{\"job\": \"$JOB\", \"exit\": $1, \"finished\": \"$(date -u +%FT%TZ)\"}" > "$WORK/job_exit.json"
  aws_s3 cp --only-show-errors "$WORK/job_exit.json" "$S3/runs/_jobs/$JOB/exit.json"
  sync_up
  echo "job $JOB finished with exit $1; shutting down"
  shutdown -h now
}
mkdir -p "$WORK" && cd "$WORK"
# Every way out of this script, including a failure before the job starts, uploads the log and
# terminates now instead of idling until the hour cap.
trap 'finish $?' EXIT

aws_s3 cp --only-show-errors "$S3/code/$JOB.tar.gz" code.tar.gz || { echo "no code bundle"; exit 2; }
tar xzf code.tar.gz && rm code.tar.gz
# Inputs first (data, a trained tokenizer), then this job's own earlier results, so an
# interrupted Spot job resumes from its last checkpoint.
for dir in $PULL_DIRS $SYNC_DIRS; do aws_s3 sync --only-show-errors "$S3/$dir" "$WORK/$dir" || true; done

# The AMI ships CUDA PyTorch in its own environment; add our other dependencies on top of it.
# Its activate script reads unset variables (LD_LIBRARY_PATH), so relax -u while sourcing it.
set +u
for venv in /opt/pytorch /opt/conda/envs/pytorch; do
  [ -f "$venv/bin/activate" ] && source "$venv/bin/activate" && break
done
set -u
echo "python $(command -v python), $(python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())')"
python -m pip install -q huggingface_hub pyarrow tokenizers transformers pytest || { echo "pip install failed"; exit 3; }

( while sleep 300; do sync_up; done ) &
echo "$JOB_CMD_B64" | base64 -d > job.sh
echo "running: $(cat job.sh)"
bash job.sh
