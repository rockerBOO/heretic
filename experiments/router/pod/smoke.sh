#!/usr/bin/env bash
# Runs all stages of the router experiments on a tiny random Qwen4 MoE model,
# on the pod's GPU. This catches environment problems (e.g. kernels that fail to
# compile for the GPU) within a minute, before the large model is loaded.
set -euo pipefail

export HF_HOME=/workspace/hf
export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
VENV=/workspace/venv
ROUTER=/workspace/heretic/experiments/router
TINY=/workspace/tiny-qwen4-moe

[[ -f "$TINY/config.json" ]] || "$VENV/bin/python" "$ROUTER/make_tiny_model.py" "$TINY"

rm -rf /workspace/run/smoke
HERETIC_MODEL="$TINY" HERETIC_CONFIG_FILE="$ROUTER/tiny.toml" \
ROUTER_STAGES=record,check,search ROUTER_TRIALS=3 ROUTER_STARTUP_TRIALS=2 \
ROUTER_OUTPUT=/workspace/run/smoke \
    "$VENV/bin/python" -u "$ROUTER/probe.py" 2>&1 | tail -n 25

echo "$(date -Is) smoke ok" | tee -a /workspace/run/progress.log
