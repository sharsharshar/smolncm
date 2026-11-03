#!/bin/sh
# Run in your Marshall workspace (it holds the node's ssh key): copy results off the node every
# few minutes, so a preemption or the credits running out loses minutes of work, not results.
#
#   sh pull_results.sh <ssh_user>@<node_ip> [/data/ncm-results] [seconds between copies]
#
# Copies logs, evaluation results, the final model weights of every run, ablation results and
# the timing files. Skips the training data and the resume checkpoints (last.pt), which are
# large and only useful on the node. Note: your workspace is under data sharing, so these files
# are collected by National Compute (tier 2 for .edu organizations).
set -u
NODE=${1:?usage: pull_results.sh <ssh_user>@<node_ip> [destination] [interval]}
DEST=${2:-/data/ncm-results}
EVERY=${3:-300}
mkdir -p "$DEST"
while true; do
  rsync -az --prune-empty-dirs \
    --include='*/' --include='*.json' --include='*.jsonl' --include='*.log' \
    --include='generator.pt' --include='tokenizer.pt' --include='model/***' \
    --exclude='*' "$NODE:ncm/runs/" "$DEST/" \
    && echo "$(date +%H:%M:%S) synced $(du -sh "$DEST" | cut -f1)" \
    || echo "$(date +%H:%M:%S) sync failed (node busy or gone); retrying"
  sleep "$EVERY"
done
