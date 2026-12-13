#!/usr/bin/env bash
# Start fastino/GLiDE-2B beside the Qwen4 decision server (which this leaves alone):
#   glide-decision-8098       GLiDE's own server (glide.server, POST /v1/systemone) on 100.73.210.77:8098
#   glide-decision-shim-8099  glide/decide_shim.py, the 8094 shim's API (POST /v1/decide), on 100.73.210.77:8099
# voice-nav: decisionUrl http://100.73.210.77:8099/v1 (protocol jev). Needs ~6 GiB; never starts 8093.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${GLIDE_MODEL:-$HOME/opt/models/GLiDE-2B}     # hf download fastino/GLiDE-2B --local-dir ~/opt/models/GLiDE-2B
VENV=${GLIDE_VENV:-$HOME/opt/glide-venv}            # uv venv --managed-python -p 3.12; torch 2.14.0 cu130 + requirements.txt
mkdir -p "$R/logs" "$HOME/opt/glide-triton-cache"
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 8 ] || { echo "only ${avail} GiB available; GLiDE needs ~6" >&2; exit 1; }
systemd-run --user --unit=glide-decision-8098 --working-directory="$MODEL" \
  -E GLIDE_MODEL="$MODEL" -E GLIDE_MODEL_NAME=GLiDE-2B -E TRITON_CACHE_DIR="$HOME/opt/glide-triton-cache" \
  -E PYTHONPATH="$MODEL" \
  /bin/sh -c 'exec "$0" -m glide.server --host 100.73.210.77 --port 8098 >> "$1" 2>&1 < /dev/null' \
  "$VENV/bin/python" "$R/logs/glide.log"
systemd-run --user --unit=glide-decision-shim-8099 \
  /bin/sh -c 'exec "$0" -I "$1" --upstream http://100.73.210.77:8098 --host 100.73.210.77 --port 8099 >> "$2" 2>&1 < /dev/null' \
  /usr/bin/python3 "$R/glide/decide_shim.py" "$R/logs/glide-shim.log"
echo "starting; wait for: curl -s http://100.73.210.77:8099/health then glide/warmup.sh (the first requests autotune Triton kernels)"
