## Model-level benchmark

`luajit scripts/bench_models.lua [iterations]` measures MLP, CNN and
Transformer-layer forwards plus eager versus fused linear+ReLU epilogues. On
this CPU (10 iterations):

- MLP 128→256→64→10, batch 32: ~0.13 ms
- CNN 3→16→32, 8×3×32×32: ~3.85 ms
- TransformerEncoderLayer d=32, 4 heads, seq 16: ~0.94 ms
- Linear+ReLU epilogue: eager ~0.022 ms, fused ~0.030 ms (0.73x at this small
  size; the kernel launch/allocation overhead dominates)

These are diagnostic numbers, not CI gates.

## Fusion scaling

`luajit scripts/bench_fusion_scaling.lua` measures elementwise fusion and the
linear+bias+ReLU epilogue across sizes.  This CPU (best of five):

- `(a*b+c):relu()`: 1.4x at 1k elements, 3.6x at 10k/100k, 4.27x at 1M and
  2.45x at 5M;
- linear 128→64 epilogue: 0.71–0.97x for batch 1–512 (launch/allocation
  overhead dominates) and 1.33x at batch 2048.

The epilogue is therefore profitable only for large batches; small-batch
callers should stay eager.

## Model memory diagnostics

`luajit scripts/bench_memory.lua` reports live/peak tensor bytes and tensor
counts around representative forwards (on this CPU):

- MLP 32×128: live/peak ~0.48 MB, 15 live tensors;
- CNN 8×3×32×32: ~2.01 MB, 20 tensors;
- TransformerEncoderLayer 4×16×32: ~1.03 MB, 95 tensors;
- a 64 MB tensor peaks at ~64.45 MB and returns to ~0.45 MB after GC.

`luajit scripts/bench_memory_training.lua [steps]` runs Adam training on the
MLP.  With 100 steps and the default 64 MB GC watermark, pre-GC live memory
reaches ~35.9 MB (1,423 tensors) but two collections take it back to ~0.80 MB
and 23 tensors — i.e. the growth is pending wrapper garbage, not a leak.

## Sanitizer coverage

`./scripts/asan.sh` builds `build-asan/libluatorch.so` with
`-fsanitize=address,undefined` and runs the full Lua suite with the sanitizer
runtime preloaded (`detect_leaks=0`; LuaJIT owns the Lua heap). The suite passes
1740/1740 under ASAN+UBSAN on this CPU, and the gcc CI job runs the
same sanitizer suite on every push/tag. The script is also exposed as
`make asan`.

## Phase 4 closure

Phase 4 closes with these guarantees and explicit limits:

- fused elementwise/multi-output/in-place kernels, including broadcast layouts;
- callable modules can be passed directly to `torch.fuse(model)`;
- `torch.fuse.train(fn, {differentiable=true})` keeps the eager graph so
  second-order gradients work; the default `fuse.train` path is a fused C
  forward/backward and is first-order only;
- linear/conv epilogues fuse bias/activation, but the matrix-multiply or
  convolution kernel itself remains ATen;
- persistent cache keys carry source, flags and ABI identity;
- fallback reasons are reported by `fused:diagnostics()`.

Not implemented: explicit SIMD intrinsics, parallel kernel compilation, and
automatic tracing of arbitrary Lua operator code.  Codegen relies on
`-O3 -march=native` autovectorization.

## Fusion cache identity

AOT kernels are keyed by generated source, compiler flags and an ABI identity
(`fusec.cache_abi`: schema, LuaJIT version, OS, architecture, word size,
endianness).  `LUATORCH_CACHE_TAG` appends a caller-chosen tag to isolate
toolchains or CPU feature sets.

## Fusion diagnostics and benchmark

`fused:diagnostics()` returns the last trace error, last C-compiler error, the
most recent eager-fallback reason and the trace cache. Fallback reasons cover
dtype mismatches, non-broadcastable shapes, unsupported argument types, integer
dtypes, autograd inputs and trace/generator failures.  `fused:into(output, ...)`
writes a fused kernel into a caller-provided contiguous buffer.

`luajit scripts/bench_fusion.lua [elements]` compares eager and fused elementwise
chains (best of five); it is a diagnostic tool, not a CI timing gate.

# Profiling tensor methods

`torch.profiler` is an opt-in, Lua-level profiler for tensor method dispatch. It
records call counts and CPU time per method name without changing kernels or
dtypes.

```lua
torch.profiler.start()
local y = model:forward(x)
local loss = criterion:forward(y, target)
loss:backward()
torch.profiler.stop()

print(torch.profiler.format())
```

Output is sorted by total CPU time:

```text
profiler: tensor method calls (CPU time)
  add                1024 calls     12.431 ms total     0.012 ms avg ...
```

## API

| Function | Behavior |
| --- | --- |
| `torch.profiler.start()` | clear previous statistics and enable recording |
| `torch.profiler.stop()` | disable recording, keeping the statistics |
| `torch.profiler.reset()` | clear statistics without changing enabled state |
| `torch.profiler.report()` | sorted rows with `name`, `count`, `total`, `average`, `max` |
| `torch.profiler.format()` | human-readable report |

## Scope and limits

- Records methods called through a tensor instance (`t:add(x)`), including
  internal tensor-method calls made by other tensor methods.
- Does **not** record constructors such as `torch.zeros`, module functions such
  as `torch.matmul`, or static calls such as `Tensor.add(t, x)`.
- Uses `os.clock`, so it measures CPU time, not accelerator time.
- The wrapper is installed only while enabled; disabled dispatch keeps the
  normal metatable path.
