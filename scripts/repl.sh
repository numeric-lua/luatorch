#!/usr/bin/env bash
# Open the luatorch interactive REPL.
#
# The interpreter starts with the Torch7-style globals installed:
#   torch, tensor, Tensor, and the luafun helpers (map, filter, reduce, ...).
# Syntax highlighting and completion are tracked in docs/repl.md and ROADMAP.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LUA_PATH="$ROOT/lua/?.lua;$ROOT/lua/?/init.lua;;"
exec luajit -e '
local torch = require("torch")()
local luafun = require("fun")
luafun()
fun = luafun
io.write(string.format("luatorch %s — %s\n", torch.VERSION, jit.version))
io.write("torch, tensor, Tensor and luafun globals loaded. Ctrl-D exits.\n")
' -i
