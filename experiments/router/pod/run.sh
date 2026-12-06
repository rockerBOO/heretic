#!/usr/bin/env bash
# Downloads the model (if necessary) and runs stages of the router experiments.
# Usage: run.sh STAGES   (e.g. "record,check" or "search"), meant to run in tmux.
# Results go to /workspace/run/results, the log to /workspace/run/probe.log.
set -uo pipefail

export HF_HOME=/workspace/hf
export HERETIC_CONFIG_FILE="${HERETIC_CONFIG_FILE:-/workspace/heretic/experiments/router/pod/config.toml}"
export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
export ROUTER_STAGES="${1:?stages required}"
export ROUTER_OUTPUT="${ROUTER_OUTPUT:-/workspace/run/results}"
export ROUTER_TRIALS="${ROUTER_TRIALS:-100}"
export ROUTER_STARTUP_TRIALS="${ROUTER_STARTUP_TRIALS:-30}"

RUN=/workspace/run
VENV=/workspace/venv
mkdir -p "$RUN"
cd "$RUN"
log() { echo "$(date -Is) $*" >> "$RUN/progress.log"; }

log "download start"
"$VENV/bin/hf" download Qwen/Qwen4-35B-A3B \
    --revision 849378c8db0d4537b7c6731738147378729d8920 > download.log 2>&1
rc=$?
log "download exit rc=$rc"
[[ $rc -eq 0 ]] || exit $rc

log "probe start stages=$ROUTER_STAGES"
"$VENV/bin/python" -u /workspace/heretic/experiments/router/probe.py >> probe.log 2>&1
rc=$?
log "probe exit rc=$rc"
exit $rc
