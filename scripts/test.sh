#!/usr/bin/env bash
# Run the luatorch test suite against the locally built shim.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LUA_PATH="$ROOT/lua/?.lua;$ROOT/lua/?/init.lua;;"
luajit "$ROOT/tests/run.lua" "$@"
if [ "$#" -eq 0 ] && [ "$(uname -s)" = "Linux" ] && command -v python3 >/dev/null 2>&1; then
  python3 "$ROOT/tests/repl_pty.py"
fi
