#!/usr/bin/env bash
# Build the shim with ASAN/UBSAN and run the Lua test suite against it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-asan}"
JOBS="${JOBS:-2}"

cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -g" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build "$BUILD_DIR" -j "$JOBS"

ASAN_LIB="$(gcc -print-file-name=libasan.so)"
CXX_LIB="$(gcc -print-file-name=libstdc++.so)"
LD_PRELOAD="$ASAN_LIB:$CXX_LIB" \
ASAN_OPTIONS="detect_leaks=0:abort_on_error=1" \
UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
LUATORCH_LIB="$BUILD_DIR/libluatorch.so" \
LUA_PATH="$ROOT/lua/?.lua;$ROOT/lua/?/init.lua;;" \
  luajit "$ROOT/tests/run.lua" "$@"
