#!/usr/bin/env bash
# Swap the GX10's 35B slot between the owner's abliterated server (8093) and the decision model (8096/8094).
#   scripts/swap.sh to-decision     stop 8093 (systemd user unit infernix-qwen4-8093), start the decision model
#   scripts/swap.sh to-abliterated  stop the decision model, start 8093 again exactly as it was launched
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
QB=$HOME/opt/infernix-qablate
start_8093() {
  # The same transient unit the owner's server ran under (systemctl --user cat infernix-qwen4-8093, 2026-12-13).
  [ -f "$HOME/opt/infernix-serve-35b-abl.log" ] && cp "$HOME/opt/infernix-serve-35b-abl.log" "$HOME/opt/infernix-serve-35b-abl.log.prev"
  systemd-run --user --unit=infernix-qwen4-8093 --working-directory="$QB" \
    -E INFERNIX_EXPERTS_ON_GPU=1 -E INFERNIX_DRAFT_EXPERT_PRUNE=0 -E INFERNIX_TMP_NGRAM_PARALLEL_GATHER=1 \
    /bin/sh -c 'exec "$0" --config "$1" > "$2" 2>&1 < /dev/null' \
    "$QB/build-native/apps/infernix-serve" "$HOME/opt/infernix-serve-35b-abl.toml" "$HOME/opt/infernix-serve-35b-abl.log"
}
case "${1:-}" in
  to-decision)
    systemctl --user stop infernix-qwen4-8093.service 2>/dev/null || true
    while pgrep -f -- "--config $HOME/opt/infernix-serve-35b-abl.toml" >/dev/null; do sleep 1; done
    sleep 5; "$R/scripts/start.sh" ;;
  to-abliterated)
    "$R/scripts/stop.sh"; sleep 5; start_8093; echo "8093 starting: curl -s http://100.73.210.77:8093/health" ;;
  *) echo "usage: $0 to-decision|to-abliterated" >&2; exit 2 ;;
esac
