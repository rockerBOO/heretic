#!/usr/bin/env bash
# Prepares a runpod/pytorch pod for the router experiments.
# Expects the Heretic checkout at /workspace/heretic. Safe to run again.
set -euo pipefail

export UV_LINK_MODE=copy HF_HOME=/workspace/hf
RUN=/workspace/run
VENV=/workspace/venv
mkdir -p "$RUN"
log() { echo "$(date -Is) $*" | tee -a "$RUN/progress.log"; }

PY=$(command -v python3)
$PY -c "import torch; print('image torch', torch.__version__, torch.cuda.is_available())"

if [[ ! -x "$VENV/bin/python" ]]; then
    command -v uv >/dev/null || $PY -m pip install -q uv
    # Keep the image's CUDA build of torch instead of resolving a new one.
    printf 'torch\ntorchvision\ntorchaudio\n' > /tmp/torch-excludes.txt
    uv venv --system-site-packages --python "$PY" "$VENV"
    # The constraints pin the main packages to the versions of the ARA study's
    # environment. Everything that belongs to torch (including triton) is left
    # to the image.
    uv pip install --python "$VENV/bin/python" \
        --excludes /tmp/torch-excludes.txt \
        --constraints /workspace/heretic/experiments/router/pod/constraints.txt \
        -e /workspace/heretic
fi

"$VENV/bin/python" - <<'PYTHON'
import torch, transformers, triton, peft, optuna
print("torch", torch.__version__, torch.__file__)
assert torch.cuda.is_available() and "+cpu" not in torch.__version__
print("transformers", transformers.__version__, "| triton", triton.__version__,
      "| peft", peft.__version__, "| optuna", optuna.__version__)
print("python", __import__("sys").version.split()[0], "| cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30), "GiB")
import heretic.modifiers.router_ablation  # noqa: F401
PYTHON

# The token is in the environment of PID 1 rather than in SSH shells.
export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
case "$HF_TOKEN" in hf_*) echo "HF_TOKEN resolved, len ${#HF_TOKEN}";; *) echo "HF_TOKEN missing or unresolved"; exit 1;; esac

log "setup ok"
