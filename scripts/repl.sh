#!/usr/bin/env bash
# Open the luatorch interactive REPL.
#
# Usage: scripts/repl.sh [--no-banner] [--eval CODE]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LUA_PATH="$ROOT/lua/?.lua;$ROOT/lua/?/init.lua"
# Use an explicit luaplotlib checkout (CI), the sibling checkout when
# developing the numeric-lua stack, or an installed rock through the trailing
# ';;'.
if [ -n "${LUAPLOTLIB_ROOT:-}" ]; then
  LUA_PATH="$LUA_PATH;$LUAPLOTLIB_ROOT/?.lua"
elif [ -d "$ROOT/../luaplotlib" ]; then
  LUA_PATH="$LUA_PATH;$ROOT/../luaplotlib/?.lua"
fi
export LUA_PATH="$LUA_PATH;;"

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
-- luafun stays a normal module (require("fun")); do not install its helpers
-- into _G, so the REPL namespace only contains torch/tensor/Tensor.
local plt_ok, plt_mod = pcall(require, "luaplotlib")
if plt_ok then
  luaplotlib = plt_mod
  plt = plt_mod
else
  io.stderr:write("repl: luaplotlib not available: " .. tostring(plt_mod) .. "\n")
end
local ok = require("torch.repl").start()
os.exit(ok and 0 or 1)
'
