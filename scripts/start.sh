#!/usr/bin/env bash
# Start the decision model: Infernix on 100.73.210.77:8096 (OpenAI-compatible + native /v1/decide)
# and the calibration shim on 100.73.210.77:8094 (/v1/decide with T=1.15, everything else proxied).
# Needs ~30 GB free: the owner's 8093 server (Qwen4-35B-A3B-abliterated) must be stopped first.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
# Infernix build: a0e95e01e + the decide-hf-prompt patch (/v1/decide "prompt": "hf"), built from
# infernix-src/ (branch decide-hf-prompt). The shim sends "prompt": "hf", which the unpatched
# ~/opt/infernix-qablate ignores, so roll the two back together (see README, Rollback).
# Prefix caching: the build in ~/opt/infernix-src-decide-prefix adds "prompt": "hf-prefix" (menu
# first, cached; infernix/0002-decide-hf-prefix.patch), which the shim sends by default. Roll back
# with INFERNIX_DIR=~/opt/infernix-decide-hf and the shim's --hf-prompt hf (see README, Rollback).
# cache_boundary_after (a boundary after voice-nav's stable options too): Infernix bfa1dfa2, branch
# decide-cache-boundary, same build dir; the previous binary is build-native/apps/infernix-serve.d01b1650
# (BIN=... scripts/start.sh to roll back; see README, Rollback).
INFERNIX_DIR=${INFERNIX_DIR:-$HOME/opt/infernix-src-decide-prefix}
BIN=${BIN:-$INFERNIX_DIR/build-native/apps/infernix-serve}
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 30 ] || { echo "only ${avail} GiB available; need ~30 (stop 8093 first: scripts/swap.sh to-decision)" >&2; exit 1; }
systemd-run --user --unit=qwen4-decision-8096 --working-directory="$INFERNIX_DIR" \
  -E INFERNIX_EXPERTS_ON_GPU=1 -E INFERNIX_DRAFT_EXPERT_PRUNE=0 -E INFERNIX_TMP_NGRAM_PARALLEL_GATHER=1 \
  /bin/sh -c 'exec "$0" --config "$1" >> "$2" 2>&1 < /dev/null' "$BIN" "$R/config/infernix-decision.toml" "$R/logs/infernix-decision.log"
systemd-run --user --unit=qwen4-decision-shim-8094 \
  /bin/sh -c 'exec "$0" -I "$1" --upstream http://100.73.210.77:8096 --host 100.73.210.77 --port 8094 >> "$2" 2>&1 < /dev/null' \
  /usr/bin/python3 "$R/scripts/decide_shim.py" "$R/logs/shim.log"
echo "starting; wait for: curl -s http://100.73.210.77:8096/health"
