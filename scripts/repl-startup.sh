#!/usr/bin/env bash
# Measure REPL startup latency (best of three) and enforce a 1 s budget.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
best=999999
for _ in 1 2 3; do
  start=$(date +%s%N)
  "$ROOT/scripts/repl.sh" --eval 'return 0' >/dev/null
  end=$(date +%s%N)
  ms=$(( (end - start) / 1000000 ))
  if [ "$ms" -lt "$best" ]; then best=$ms; fi
done
echo "repl startup: ${best} ms (budget 1000 ms)"
[ "$best" -le 1000 ]
