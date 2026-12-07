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
