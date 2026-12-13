#!/usr/bin/env bash
# Warm GLiDE after a start: the first requests of a fresh process compile/autotune Triton kernels
# (~20 s the very first time, ~1.5 s once ~/opt/glide-triton-cache is filled).
U=${1:-http://100.73.210.77:8099/v1}
until curl -sf "${U%/v1}/health" >/dev/null; do sleep 1; done
for n in 2 8 27 52 74; do
  python3 -I -c "import json,sys; n=int(sys.argv[1]); print(json.dumps({'state':'User said: \"warm up\"','questions':{'q':{'type':'choice','instructions':'Which action?','criteria':{f'o{i}':f'Option number {i}' for i in range(n)}}}}))" $n |
    curl -s -o /dev/null -w "options $n: %{time_total}s\n" "$U/decide" -H 'content-type: application/json' -d @-
done
