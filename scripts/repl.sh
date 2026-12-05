#!/usr/bin/env bash
# Open the luatorch interactive REPL.
#
# Usage: scripts/repl.sh [--no-banner] [--eval CODE]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LUA_PATH="$ROOT/lua/?.lua;$ROOT/lua/?/init.lua;;"

no_banner=0
eval_code=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-banner) no_banner=1; shift ;;
    --eval|-e)
      [ $# -ge 2 ] || { echo "repl: $1 needs CODE" >&2; exit 2; }
      eval_code="$2"; shift 2 ;;
    -h|--help)
      echo "usage: scripts/repl.sh [--no-banner] [--eval CODE]"
      exit 0 ;;
    *) echo "repl: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

export LUATORCH_REPL_NO_BANNER="$no_banner"
export LUATORCH_REPL_EVAL="$eval_code"
exec luajit -e '
require("torch")()
local luafun = require("fun")
luafun()
fun = luafun
local ok = require("torch.repl").start()
os.exit(ok and 0 or 1)
'
