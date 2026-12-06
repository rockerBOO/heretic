#!/usr/bin/env bash
# Runs the ARA search with Heretic and then exports the Pareto-optimal trials
# as LoRA adapters without Heretic's interactive menu. Meant to run in tmux.
#
# Heretic waits at its trial menu when the search is finished, which would keep
# the pod billing, so it is stopped as soon as all trials are complete.
set -uo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
RUN="$WORKSPACE/run-v2"
VENV="$WORKSPACE/venv"
HERETIC="$WORKSPACE/heretic"
export HF_HOME="${HF_HOME:-$WORKSPACE/hf}"
export HERETIC_CONFIG_FILE="${HERETIC_CONFIG_FILE:-$HERETIC/experiments/qwen4-ara-v2/config.toml}"
# Containers report the host's CPU count; without a cap, PyTorch oversubscribes threads.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
TOKEN=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^HF_TOKEN=//p')
[[ -n "$TOKEN" ]] && export HF_TOKEN="$TOKEN"

mkdir -p "$RUN"
cd "$RUN"
log() { echo "$(date -Is) $*" >> "$RUN/progress.log"; }

read -r MODEL COMMIT TRIALS STUDY_FILE < <("$VENV/bin/python" - <<'PYTHON'
import os, sys
sys.argv = sys.argv[:1]
from heretic.config import Settings
s = Settings()
name = "".join((c if (c.isalnum() or c in "_-") else "--") for c in s.model) + ".jsonl"
print(s.model, s.model_commit or "-", s.n_trials, os.path.join(s.study_checkpoint_dir, name))
PYTHON
)
[[ -n "${STUDY_FILE:-}" ]] || { log "could not read settings"; exit 1; }

completed_trials() {
    [[ -f "$STUDY_FILE" ]] || { echo 0; return; }
    "$VENV/bin/python" - "$STUDY_FILE" <<'PYTHON' 2>/dev/null || echo 0
import sys
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
optuna.logging.set_verbosity(optuna.logging.ERROR)
path = sys.argv[1]
study = optuna.load_study(
    study_name="heretic",
    storage=JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path))),
)
print(sum(trial.state.name == "COMPLETE" for trial in study.trials))
PYTHON
}

if [[ -d "$MODEL" ]]; then
    log "model is a local directory, no download"
else
    log "download start"
    if [[ "$COMMIT" == "-" ]]; then
        "$VENV/bin/hf" download "$MODEL" > download.log 2>&1
    else
        "$VENV/bin/hf" download "$MODEL" --revision "$COMMIT" > download.log 2>&1
    fi
    rc=$?
    log "download exit rc=$rc"
    [[ $rc -eq 0 ]] || exit $rc
fi

log "heretic start (target $TRIALS trials, $(completed_trials) already complete)"
"$VENV/bin/heretic" >> heretic.log 2>&1 < /dev/null &
HERETIC_PID=$!
last=-1
while kill -0 "$HERETIC_PID" 2>/dev/null; do
    sleep "${POLL_SECONDS:-20}"
    done_count=$(completed_trials)
    if [[ "$done_count" != "$last" ]]; then
        (( done_count % 5 == 0 )) && log "trials complete: $done_count/$TRIALS"
        last=$done_count
    fi
    if (( done_count >= TRIALS )); then
        log "all $TRIALS trials complete, stopping heretic"
        kill "$HERETIC_PID" 2>/dev/null
        sleep 5
        kill -9 "$HERETIC_PID" 2>/dev/null
        break
    fi
done
wait "$HERETIC_PID" 2>/dev/null
log "heretic exit rc=$? ($(completed_trials) trials complete)"

if (( $(completed_trials) == 0 )); then
    log "no completed trials, nothing to export"
    exit 1
fi

log "export start"
EXPORT_OUTPUT="$RUN/export" "$VENV/bin/python" -u "$HERETIC/experiments/export_trials.py" >> export.log 2>&1
rc=$?
log "export exit rc=$rc"
exit $rc
