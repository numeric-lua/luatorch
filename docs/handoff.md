# Maintainer handoff

## Layout

- `csrc/luatorch.cpp` — ATen/libtorch C shim and C ABI (`csrc/luatorch.h`).
- `lua/torch/lib.lua` — FFI declarations and native loader.
- `lua/torch/tensor.lua` — Tensor, autograd plumbing, dtype/device handling.
- `lua/torch/init.lua` — public `torch` namespace.
- `lua/torch/nn/`, `lua/torch/optim/`, `lua/torch/utils/data.lua` — ML stack.
- `lua/torch/fuse.lua`, `lua/torch/fusec.lua` — fusion compiler/cache.
- `lua/torch/signal.lua`, `lua/torch/metrics.lua`,
  `lua/torch/distributions.lua` — domain helpers.
- `tests/` — plain Lua test scripts; `tests/run.lua` is the runner.
- `scripts/` — build/test/install/benchmark entry points.

## Contracts

- Lua dimensions and labels are 1-based; `.npy` bytes remain NumPy-compatible.
- `torch.abi_version`/`torch.check_abi()` gate the native ABI.
- Native checkpoints are `LUATORCH-NN 2`; v1 is readable.
- Complex support is experimental; FFT also accepts real/imag pairs.
- CPU only; CUDA APIs fail explicitly.
- Release workflow expects an annotated tag on `main`.

## Known limits

Autocast/bfloat16, CUDA, prebuilt macOS binaries, sanitizer/fuzz CI and signed
assets are not available in this environment. See `ROADMAP.md` for the phase
status.
