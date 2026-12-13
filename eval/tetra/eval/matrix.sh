#!/usr/bin/env bash
# Runs the evaluation matrix: 3 map shapes x 3 model settings. Needs KEY_FILE or LITELLM_MASTER_KEY.
cd "$(dirname "$0")/.."
R="node --experimental-strip-types --no-warnings eval/run.ts"
OFF='{"thinking":{"type":"disabled"}}'
for v in nested flat nested16; do
  $R --model deepseek-v4-flash --variant $v --extra "$OFF" --tag nothink &
  $R --model deepseek-v4-flash --variant $v --tag think &
  $R --model claude-haiku-5-5 --variant $v &
done
wait
