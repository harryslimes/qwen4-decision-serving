#!/usr/bin/env bash
# Start fastino/GLiDE-2B on Flide beside the other decision servers (8094/8096, 8098/8099), which this leaves alone:
#   flide-glide-8101        flide serve (POST /v1/systemone) on 100.73.210.77:8101
#   flide-glide-shim-8103   flide/decide_shim.py, the 8094 shim's API (POST /v1/decide), on 100.73.210.77:8103
# voice-nav: decisionUrl http://100.73.210.77:8103/v1 (protocol jev). Needs ~7 GiB; never starts 8093.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${FLIDE_MODEL:-$HOME/opt/models/GLiDE-2B}     # hf download fastino/GLiDE-2B --local-dir ~/opt/models/GLiDE-2B
VENV=${FLIDE_VENV:-$HOME/opt/flide-venv}            # see flide/README.md: flide==0.2.4 flide-contrib, torch 2.14.0 cu130
LOGS=${FLIDE_LOGS:-$HOME/Projects/qwen4-decision-serving/logs}
mkdir -p "$LOGS"
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 9 ] || { echo "only ${avail} GiB available; Flide with GLiDE-2B needs ~7" >&2; exit 1; }
systemd-run --user --unit=flide-glide-8101 --working-directory="$HOME" -E FLIDE_NO_VISION=1 \
  /bin/sh -c 'exec "$0" -I "$1" serve --model "$2" --name GLiDE-2B --budget 16384 --host 100.73.210.77 --port 8101 >> "$3" 2>&1 < /dev/null' \
  "$VENV/bin/python" "$R/flide/flide_serve.py" "$MODEL" "$LOGS/flide-glide.log"
systemd-run --user --unit=flide-glide-shim-8103 \
  /bin/sh -c 'exec "$0" -I "$1" --upstream http://100.73.210.77:8101 --host 100.73.210.77 --port 8103 >> "$2" 2>&1 < /dev/null' \
  /usr/bin/python3 "$R/flide/decide_shim.py" "$LOGS/flide-shim.log"
echo "starting (~30 s: load, then CUDA graph capture); wait for: curl -s http://100.73.210.77:8103/health"
