#!/bin/sh
# Start the whole session on a National Compute node, detached from ssh.
#
#   On the node:  GITHUB_TOKEN=<read-only token> BUDGET_MINUTES=165 sh start.sh
#   (fetch this script first with the same token:
#    curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
#      https://raw.githubusercontent.com/sharsharshar/smolncm/main/scripts/node/start.sh -o start.sh)
#
#   Watch:  tail -F ~/ncm/runs/runbook/runbook.log     status: cat ~/ncm/runs/runbook/status.json
#   Stop:   docker rm -f ncm
#
# BUDGET_MINUTES counts from when this script starts, so run it as soon as the node is yours,
# and leave ~10 minutes of credits for copying results off and releasing.
# The token is only used for this download; it is never written to disk.
set -eu
: "${GITHUB_TOKEN:?set GITHUB_TOKEN to a read-only token for sharsharshar/smolncm}"
BUDGET_MINUTES=${BUDGET_MINUTES:-165}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.06-py3}  # the platform's own stock PyTorch image for B300s
START=$(date +%s)

mkdir -p "$HOME/ncm"
cd "$HOME/ncm"
echo "==> fetching the code"
curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
  https://api.github.com/repos/sharsharshar/smolncm/tarball/main | tar xz --strip-components=1
unset GITHUB_TOKEN

DOCKER=docker
docker info >/dev/null 2>&1 || DOCKER="sudo -n docker"
$DOCKER rm -f ncm >/dev/null 2>&1 || true
echo "==> pulling $IMAGE (several minutes the first time)"
$DOCKER pull -q "$IMAGE"

# Whatever the pull took comes out of the budget: the node bills from the moment it's ours.
LEFT=$(( BUDGET_MINUTES - ($(date +%s) - START) / 60 ))
echo "==> starting the runbook with $LEFT minutes"
mkdir -p runs/runbook
# --ipc=host and the ulimits are the image's own guidance for multi-GPU (NCCL) jobs.
$DOCKER run -d --name ncm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e PYTHONUNBUFFERED=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  -v "$HOME/ncm:/work" -w /work "$IMAGE" bash -c "
    set -e
    pip install -q huggingface_hub pyarrow tokenizers transformers
    python -m pytest -q -p no:cacheprovider -x tests/test_generator.py 2>&1 | tail -3
    python scripts/runbook.py --budget-minutes $LEFT --gpus 8 --device cuda || echo 'runbook exited with an error'
    # Keep the container up after the runbook: its exit would kill every job started
    # with docker exec (the first node run lost NCM pretraining this way).
    sleep infinity
  " >/dev/null
echo "==> running. tail -F ~/ncm/runs/runbook/runbook.log"
