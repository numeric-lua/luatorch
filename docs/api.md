# luatorch API reference (0.140.0)

All examples assume:

```lua
local torch = require("torch")
```

## Loading and global import

`require("torch")` returns the module and leaves the global environment alone.
The module is callable for Torch7-style sessions:

```lua
require("torch")()   -- installs torch, tensor and Tensor globally
require("fun")()     -- installs luafun helpers globally
```

The call returns the module, so `local torch = require("torch")()` also works.
`torch.install_globals()` performs the same installation explicitly.
`scripts/repl.sh` / `make repl` use this style; see [docs/repl.md](repl.md).

## Conventions

- **Dimensions are 1-based.** `t:size(1)` is the first dimension, `t:sum(2)`
  reduces the second dimension, `t:select(-1, 1)` selects the first element of
  the last dimension. Dimension `0` is an error.
- **Indices are 1-based.** Positive indices start at 1, negative indices count
  from the end (`-1` is the last element). `get`, `set`, `select`, `narrow`,
  `slice`, `cat`, and `index_select` follow this rule.
- **`argmax`/`argmin` return 1-based indices**, unlike Python PyTorch.
- **Shapes** can be passed as varargs (`torch.zeros(2, 3)`) or as a table
  (`torch.zeros({2, 3})`). `-1` is accepted by `reshape`/`view` as an inferred
  dimension.
- **Options tables** use `{dtype = ..., device = "cpu", requires_grad = true}`.
  `dtype` accepts the constants below or their string names.
- **Mutating methods** end in `_` and return the same tensor object. Everything
  else is out-of-place.
- **Reductions with `dim = nil`** reduce over every dimension and return a
  **0-dim tensor**; use `:item()` to obtain a Lua number.
- **Errors** are raised as Lua errors (`pcall` catches them) with the original
  ATen message.

## Fusion

`torch.fuse(fn, options?)` traces a pure elementwise function and compiles it
into a single kernel:

```lua
local fused = torch.fuse(function(a, b, c)
  return (a * b + c):relu()
end, {backend = "auto"})        -- "auto" | "c" | "lua"

local out = fused(a, b, c)
local buffer = torch.empty(a:sizes(), {dtype = a:dtype()})
fused:into(buffer, a, b, c)     -- reusable output, no allocation
```

Supported: `+ - * / ^`, unary `-`, `abs`, `relu`, `sigmoid`, `tanh`, `exp`, `log`,
`sqrt`, `clamp`. Tensor inputs must be float32/float64 with the same shape;
scalar arguments are runtime values. Anything else (reductions, broadcasting,
autograd inputs, unsupported ops) falls back to eager ATen.

The default C backend requires `gcc`; it caches compiled kernels in
`.luatorch-cache/` (`LUATORCH_CACHE` overrides). The LuaJIT backend is always
available. `fused.last_error` / `fused.last_c_error` explain fallbacks. See
[docs/fusion.md](fusion.md) for internals and benchmarks.

`torch.fuse.train(fn)` (alias `torch.fuse_train`) is the trainable variant. It
compiles a backward kernel and wires both directions into PyTorch's autograd
engine:

```lua
local train_fused = torch.fuse.train(function(a, b, c)
  return (a * b + c):relu()
end)

local output = train_fused(a, b, c)
output:sum():backward()         -- compiled backward kernel
```

It supports first-order derivatives of the elementwise operations above and
requires the C backend. Unsupported expressions, missing derivative rules, or
the absence of `gcc` fall back to eager autograd. `train_fused.last_error`
explains the fallback.

`torch.fuse.reduce(fn, reduction)` (alias `torch.fuse_reduce`) fuses an
elementwise expression directly into a scalar reduction, avoiding the
intermediate tensor. Supported reductions are `"sum"`, `"mean"` and
`"logsumexp"`:

```lua
local mse = torch.fuse.reduce(function(prediction, target)
  return (prediction - target) ^ 2
end, "mean")

local loss = mse(prediction, target)   -- 0-dim tensor
```

When inputs require grad, a compiled backward kernel runs through a C++
autograd Function, so the 0-dim loss can be
used normally in training. Unsupported expressions or a missing C compiler fall
back to eager expression + reduction. `reduce.last_error` explains the
fallback.

## Dtypes

| Constant | String | Bytes |
| --- | --- | --- |
| `torch.float32` / `torch.float` | `"float32"` | 4 |
| `torch.float64` / `torch.double` | `"float64"` | 8 |
| `torch.float16` / `torch.half` | `"float16"` | 2 |
| `torch.int64` / `torch.long` | `"int64"` | 8 |
| `torch.int32` / `torch.int` | `"int32"` | 4 |
| `torch.int16` / `torch.short` | `"int16"` | 2 |
| `torch.int8` / `torch.char` | `"int8"` | 1 |
| `torch.uint8` / `torch.byte` | `"uint8"` | 1 |
| `torch.bool` / `torch.boolean` | `"bool"` | 1 |

Lua numbers have no int/float distinction, so numeric tables and scalars infer
**float32**. Integer tensors are explicit:

```lua
torch.tensor({1, 2, 3}, {dtype = torch.int64})
torch.LongTensor({1, 2, 3})
```

`float16` values can be created directly from Lua tables and scalars (including
`torch.HalfTensor{...}`). Construction stages a float32 tensor and lets ATen
perform the conversion, so values use IEEE round-to-nearest-even and overflow
becomes `inf`:

```lua
torch.tensor({1.5, 2.5}, {dtype = torch.float16})
torch.tensor(1.5, {dtype = torch.float16})
torch.HalfTensor({1.5, -2.25})
```

Printing includes the `dtype=torch.float16` suffix and renders `inf`/`-inf`/
`nan` like the other floating dtypes. `torch.from_blob` also accepts raw
IEEE-754 binary16 elements, so a `uint16_t` buffer can back a `float16` tensor
without a copy.

## Creation

```lua
torch.tensor(value, opts?)          -- table/number/boolean/Tensor
torch.zeros(shape..., opts?)
torch.ones(shape..., opts?)
torch.empty(shape..., opts?)
torch.rand(shape..., opts?)
torch.randn(shape..., opts?)
torch.full(shape..., value, opts?)
torch.eye(n, m?, opts?)
torch.arange(stop, opts?)           -- or (start, stop[, step], opts?)
torch.linspace(start, stop, steps, opts?)
torch.logspace(start, stop, steps, base?, opts?)
torch.randperm(n, opts?)
torch.randint(low, high, shape..., opts?)  -- high exclusive; (high, shape) uses low = 0
torch.meshgrid(t1, t2, ..., indexing?)     -- "ij" (default) or "xy"
torch.hann_window(length, periodic?, opts?)
torch.hamming_window(length, periodic?, opts?)
torch.bartlett_window(length, periodic?, opts?)
torch.blackman_window(length, periodic?, opts?)
torch.kaiser_window(length, periodic?, beta?, opts?)
```

`torch.tensor` infers `bool` for boolean tables and `float32` otherwise. Passing
an existing tensor returns a clone.

`torch.as_tensor(value, opts?)` builds a tensor from a table, number, boolean or
Tensor and, like PyTorch, returns an existing tensor unchanged instead of
copying it.

`torch.one_hot(t, num_classes?)` appends a last dimension of `num_classes` with
a single 1 per label and returns int64. Labels are 1-based like every other
index in luatorch, so they must be positive; the width defaults to the largest
label.

`torch.eye` accepts an optional second dimension for rectangular identity
matrices. `torch.meshgrid` takes one or more 1-D tensors of the same dtype and
returns expanded coordinate grids; `indexing = "xy"` swaps the first two
output dimensions, matching PyTorch.

`torch.logspace` exponentiates a linear spacing in the requested floating
dtype; `base` defaults to `10`. `torch.randint` samples integer values in
`[low, high)`, defaults to `int64`, and accepts either a shape table or trailing
shape dimensions.

The window creators default to `periodic = true`; pass `false` for the
symmetric form. `hann_window`, `hamming_window`, `bartlett_window`, and
`blackman_window` implement the standard cosine/triangular formulas, and
`kaiser_window` uses the modified Bessel function with `beta = 12` by default.
They accept float16/float32/float64 and return a 1-D tensor of the requested
length.

Random distributions:

```lua
torch.bernoulli(p, shape..., opts?)       -- 0/1 with probability p
torch.exponential(rate, shape..., opts?)  -- exponential waiting times
torch.geometric(p, shape..., opts?)       -- failures before success, p in (0, 1]
torch.cauchy(median, scale, shape..., opts?)
torch.log_normal(mean, std, shape..., opts?)
torch.normal(mean, std, shape..., opts?)
torch.uniform(low, high, shape..., opts?)
torch.poisson(rate, shape..., opts?)
torch.randint_like(t, low, high, opts?)
torch.bernoulli_like(t, p?, opts?)
```

Samples are drawn in `float64` and cast to the requested floating dtype.
`bernoulli` returns `0`/`1` rather than booleans; `geometric(1)` is all zeros.
`normal` and `uniform` take scalar parameters; `poisson` uses Knuth's method
and is intended for small rates. `randint_like` and `bernoulli_like` preserve
the source tensor shape and default to its dtype.

`torch.manual_seed(seed)` seeds the default CPU generator and returns `seed`.
`torch.seed()` draws a non-deterministic seed, installs it, and returns it as a
Lua number; the value is kept within 53 bits so `torch.manual_seed(torch.seed())`
reproduces the installed state exactly.
`torch.get_rng_state()` returns a 1-D uint8 tensor holding the generator state,
and `torch.set_rng_state(state)` restores it (a state from another PyTorch
version may still be rejected by the backend):

```lua
torch.manual_seed(2024)
local state = torch.get_rng_state()
local first = torch.rand(4)
torch.set_rng_state(state)
assert(first:equal(torch.rand(4)))
```

Like-constructors:

```lua
torch.zeros_like(t, opts?)
torch.ones_like(t, opts?)
torch.empty_like(t, opts?)
torch.empty_strided(sizes, strides, opts?)
torch.full_like(t, value, opts?)
torch.rand_like(t)
torch.randn_like(t)
```

### `torch.from_blob(buffer, shape[, opts])`

Creates a tensor sharing memory with a Lua string or LuaJIT FFI buffer. The
tensor keeps the buffer alive through `tensor._owner`. A Lua string is immutable,
so tensors backed by strings must be treated as read-only. FFI array buffers
are mutable and changes are visible in both directions.

```lua
local ffi = require("ffi")
local buffer = ffi.new("float[4]", { 1, 2, 3, 4 })
local t = torch.from_blob(buffer, { 2, 2 }, { dtype = "float32" })
t:set(1, 1, 9)       -- buffer[0] is now 9
```

`shape` is a table of dimensions. `opts.dtype` defaults to `float32`.
Array cdata sizes are checked with `ffi.sizeof`; pointer cdata must provide
`opts.nbytes`. `opts.requires_grad` is honored.

All dtypes are supported, including `float16`. Half-precision buffers contain
raw IEEE-754 binary16 elements (2 bytes each), for example a `uint16_t` array
of bit patterns; LuaJIT's `ffi.new("float[...]")` buffer only matches
`dtype = "float32"`. Use `:to(torch.float32)` to read half values as Lua
numbers:

```lua
local bits = ffi.new("uint16_t[4]", { 0x3C00, 0x4000, 0x4200, 0x3800 })
local h = torch.from_blob(bits, { 2, 2 }, { dtype = torch.float16 })
print(h:to(torch.float32))  -- values 1, 2, 3, 0.5
bits[0] = 0x4000            -- h:get(1, 1) is now 2
```

### Torch7-style constructors

```lua
torch.Tensor(2, 3)                  -- uninitialised float32
torch.Tensor({1, 2, 3})             -- float32 values
torch.FloatTensor(2, 3)
torch.DoubleTensor({1.5, 2.5})
torch.LongTensor({1, 2, 3})
torch.IntTensor(...)   torch.ShortTensor(...)   torch.CharTensor(...)
torch.ByteTensor(...)  torch.BoolTensor(...)    torch.HalfTensor(...)
```

## Dtype promotion

```lua
torch.promote_types(first, second)  -- dtype id
torch.result_type(first_tensor, second_tensor)  -- dtype id
```

`torch.promote_types` accepts dtype ids, names, or aliases and returns the
promoted numeric id. Booleans defer to the other operand, integers widen to the
larger signed width (`uint8` plus a signed 8-bit type becomes `int16`), floats
take precedence over integers, and larger floats win. `torch.result_type` is
the tensor-only form; it promotes the two tensor dtypes and rejects scalars.

## Fused linear/conv epilogues

`torch.fuse.linear(activation, opts?)` returns `f(input, weight, bias)` that
runs the matrix multiply on ATen and compiles bias+activation into a fused
kernel over the result; `torch.fuse.conv2d(activation, opts?)` does the same
after a 2-D convolution.

```lua
local linear = torch.fuse.linear(function(y) return y:relu() end)
local y = linear(x, weight, bias)
local conv = torch.fuse.conv2d(function(y) return y:sigmoid() end)
```

The BLAS/conv kernel itself is not fused with the epilogue; only the trailing
bias/activation tensors are eliminated.

## Fused multi-output

`torch.fuse` accepts functions returning several tensor expressions. The
kernel writes all outputs in one pass; equal-shaped tensor inputs are required
for the compiled fast path, and the eager fallback still returns every value.

```lua
local fused = torch.fuse(function(a, b)
  return a + b, a * b, (a * b):relu()
end)
local sum, product, activated = fused(a, b)
```

`fused:into(out, ...)` remains single-output. Broadcast inputs compile to a
stride-aware multi-output kernel, and the Lua backend follows the same
protocol; unsupported expressions fall back to eager.

## Devices (CPU-only)

`torch.backends` reports the build: MKL/MKLDNN/OpenMP are available on this
CPU build; CUDA/cuDNN report `is_available()`/`is_built()` false.

`torch.device("cpu")`, `"cpu:0"` and `"cuda"` return structural device objects
(`tostring` round-trips, equality is structural); `torch.device(tensor)` still
returns the tensor's device string. `Tensor:to` accepts CPU device objects or
strings (`"cpu"`/`"cpu:0"`) and rejects CUDA; constructors reject non-CPU
`device` options. `torch.set_default_device`/`get_default_device` track the
default (CPU only). `torch.cuda.is_available()` is false, `device_count()` is 0
and CUDA calls error clearly.

## Installation layout

`cmake --install build --prefix PREFIX` (or `./scripts/install.sh`) installs the
Lua modules under `PREFIX/share/lua/5.1`, the native library under
`PREFIX/share/lua/5.1/torch` and the C header at
`PREFIX/include/luatorch/luatorch.h`.

## Checkpoint parser security

The native checkpoint loader validates the format version, tensor count, header
token count, non-negative integer shapes, expected payload bytes (dtype ×
shape), duplicate keys, truncation and a size ceiling before allocating.  The
test suite includes malformed-header, duplicate-key and deterministic garbage
fuzz cases plus an allocation stress test.

## Version, ABI and build metadata

`torch.version` is the release string; `torch.version_info` exposes numeric
major/minor/patch. `torch.abi_version`/`get_abi_version()` identify the shim ABI;
`torch.check_abi()` compares the Lua constant with the native shim and raises on
mismatch,
and `torch.build_info()` reports backend, CUDA/MKL/OpenMP flags, the CPU
capability, MKL/MKLDNN/OpenMP versions and C++ flags.

## Gradient contexts

`torch.no_grad(fn)` and `torch.inference_mode(fn)` run `fn` with autograd
disabled and restore the previous state even on errors; `torch.enable_grad(fn)`
forces it on inside a disabled region. `torch.set_grad_enabled`/`is_grad_enabled`
remain the primitive pair.

## CPU performance controls

`torch.memory_allocated()`/`max_memory_allocated()`/`memory_stats()` expose the
exact live tensor bytes tracked by the Lua wrapper; `reset_peak_memory_stats()`
resets the peak; `memory_stats()` also reports `tensor_count`, and
`set_gc_threshold_mb`/`get_gc_threshold_mb` control the wrapper's forced-GC
watermark. `torch.cpu.memory_summary()` combines RSS with live tensor bytes, overhead and
fragmentation ratio; `empty_cache()` forces Lua GC and returns freed bytes;
`synchronize()` is a CPU no-op. `Tensor:cpu()` is identity, `Tensor:cuda()`
errors. `torch.cpu.memory_info()` reads `/proc/self/status` and returns resident,
virtual and data bytes; `torch.cpu.memory_usage()` returns RSS.

`torch.set_default_tensor_type("torch.DoubleTensor"|...)` and
`torch.get_default_tensor_type()` configure/query the legacy default tensor
type and update the default dtype accordingly.

`torch.autograd.enable_grad`/`no_grad`/`inference_mode` mirror the top-level
grad-mode helpers. `torch.random` exposes `manual_seed`, `seed`,
`get_rng_state`, `set_rng_state`, and `initial_seed` aliases.
`torch.is_inference_mode_enabled()`,
`torch.autograd.set_detect_anomaly`,
`torch.autograd.is_anomaly_enabled`, and `torch.is_anomaly_enabled` track
inference/anomaly modes.

`torch.set_float32_matmul_precision("highest"|"high"|"medium")` and
`torch.get_float32_matmul_precision()` configure matmul precision;
`torch.use_deterministic_algorithms`, `torch.are_deterministic_algorithms_enabled`,
`torch.is_deterministic_algorithms_warn_only_enabled`, and
`torch.set_deterministic_debug_mode`/`get_deterministic_debug_mode` track
determinism state.

`torch.backends.cudnn` exposes `enabled`, `benchmark`, `benchmark_limit`,
`deterministic`, and `allow_tf32`; `torch.backends.mkl` exposes `verbose` and
`deterministic`; `torch.backends.mkldnn` exposes `enabled`
and `deterministic`; `torch.backends.cuda` exposes `cufft_plan_cache`
(`size`, `max_size`, `clear()`), `preferred_linalg_library`, and
`preferred_blas_library`; `torch.backends.cuda.matmul` exposes `allow_tf32` and
`allow_fp16_reduced_precision_reduction`. `torch.backends.cuda` also exposes
the SDP flags `flash_sdp_enabled()`, `mem_efficient_sdp_enabled()`,
`math_sdp_enabled()` and their `enable_*` setters. These flags are stored for
API compatibility and do not change the CPU backend.

`torch.set_num_threads(n)`/`get_num_threads()` control intra-op parallelism;
`torch.set_num_interop_threads(n)`/`get_num_interop_threads()` control inter-op
parallelism (set interop once, before parallel work); `torch.parallel_info()`
returns the ATen/OpenMP/MKL diagnostic string. `torch.set_flush_denormal(on)`
toggles FTZ/DAZ and returns whether the mode was applied;
`torch.get_flush_denormal()` reports the tracked state.

## `torch.distributions`

`Normal`, `Bernoulli`, `Uniform`, `Categorical`, `Exponential`, `Poisson`,
`Laplace`, `Cauchy`, `Geometric`, `LogNormal`, `HalfNormal`, `Weibull`,
`Gumbel`, `Pareto`, `Gamma`, `Beta`, `Chi2`, `StudentT`, `FisherSnedecor`,
`Binomial`, `NegativeBinomial`, `Dirichlet`, `OneHotCategorical`,
`ContinuousBernoulli`, `Kumaraswamy`, `HalfCauchy`, `Multinomial`,
`RelaxedBernoulli`, `Rademacher`, `VonMises`, `MultivariateNormal`,
`LowRankMultivariateNormal`, `Wishart` and `Independent` expose `sample(shape?)`,
`log_prob(value)`, `entropy()`, `kl_divergence(p, q)`, moments (`mean`,
`variance`/`stddev` where defined) and `cdf` where applicable over tensors
(Normal/Uniform accept numeric parameters; Categorical supports 1-D and 2-D
probability tables with 1-based labels). `Cauchy` and `Rademacher` expose `entropy`; `Binomial`, `NegativeBinomial`,
`Geometric`, `Gamma`, `Chi2`, and `Beta` expose `stddev`; `Dirichlet` exposes
`covariance`; `Wishart` exposes `entropy`. `Beta`, `StudentT`, `FisherSnedecor`,
`ContinuousBernoulli`, `Uniform`, `Exponential`, `Laplace`,
`Gamma`, `Chi2`, `Cauchy`, `LogNormal`, `Weibull`, `Gumbel`, `Pareto`,
`Poisson`, `Geometric`, `HalfNormal`, `HalfCauchy`, `Kumaraswamy`,
`Binomial`, and `NegativeBinomial` expose `cdf`/`icdf` where mathematically
defined; `RelaxedOneHotCategorical`/`ExpRelaxedCategorical` add relaxed
simplex sampling and log-probabilities; `LKJCholesky` samples correlation-matrix Cholesky factors and evaluates their
log density via the Onion method; `Binomial`, `Multinomial`, `Wishart`, `LKJCholesky`, `Poisson`,
`NegativeBinomial`, `Dirichlet`, `ContinuousBernoulli`, and
`MultivariateNormal`, and `LowRankMultivariateNormal` sample methods accept
explicit leading sample shapes; `MultivariateNormal`/`LowRankMultivariateNormal`
expose `covariance`; `nn.utils.skip_init(module_cls, ...)`
replaces initial parameters with uninitialized tensors. `MixtureSameFamily`
combines a Categorical mixture with component
distributions; `Normal` also exposes `variance`; `TransformedDistribution` composes
base distributions with `transforms.AffineTransform`, `ExpTransform`,
`SigmoidTransform`, `SoftplusTransform`, `LogitTransform`, `TanhTransform`,
`PowerTransform`, `LogTransform`, `AbsTransform`, `SoftmaxTransform`,
`IdentityTransform`, and `LowerCholeskyTransform`; `MixtureSameFamily` also
exposes `cdf`; `Multinomial:covariance()` exposes the covariance matrix. `kl_divergence` supports Normal,
Bernoulli, Categorical, Exponential, Laplace, Poisson, Gamma, Beta,
MultivariateNormal, LowRankMultivariateNormal, LogNormal, HalfNormal, Chi2,
Geometric, Dirichlet, Wishart, Weibull, Pareto, Rademacher,
ContinuousBernoulli, Binomial (equal total_count), Multinomial (equal
total_count), OneHotCategorical, Uniform, and Gumbel pairs.
`torch.set_printoptions`/`get_printoptions` manage display settings,
`torch.can_cast` checks dtype promotion, and `torch.is_sparse`/`is_pinned`/
`is_quantized`/`is_meta` (and Tensor methods) report dense CPU tensors.
`nn.init.normal_(tensor, mean?, std?)` fills tensors from a normal
distribution.

```lua
local normal = torch.distributions.Normal(0, 1)
local values = normal:sample({ 4 })
local logp = normal:log_prob(values)
```

## `torch.linalg` namespace

`torch.linalg` re-exports the linear-algebra entry points and fills in missing
ones as guarded wrappers over the Tensor methods: `svd`, `svdvals`, `qr`,
`cholesky`, `solve`, `det`, `slogdet`, `norm`/`vector_norm`/`matrix_norm`,
`lstsq`, `pinv`, `inv`, `inv_ex`, `tensorinv`, `tensorsolve`,
`cholesky_inverse`, `cholesky_ex`, `eigh`, `eigvalsh`, `householder_product`,
`solve_triangular`, `solve_ex`, LU factor/solve/unpack, `matrix_power`, `matrix_rank`, `cond`, LDL factor/solve, `eig`, `eigvals`
and `multi_dot`. Existing specialised
implementations are never overwritten.

## Tensor metadata

| Method | Description |
| --- | --- |
| `t:dim()` / `t:ndimension()` | number of dimensions |
| `t:numel()` | number of elements |
| `t:ravel()` | flatten to one dimension |
| `t:positive()` | unary plus (returns a copy) |
| `t:swapaxes(d0, d1)` / `t:swapdims(d0, d1)` | swap two dimensions |
| `t:size(dim?)` | one dimension, or a table of all sizes |
| `t:sizes()` / `t:shape()` | table of sizes |
| `t:stride(dim?)` | one stride, or a table of all strides, in elements |
| `t:storage_offset()` | 0-based offset into the underlying storage |
| `t:dtype()` | dtype string |
| `t:dtype_id()` | numeric dtype id |
| `t:device()` | `"cpu"` (CUDA is not built yet) |
| `t:is_cuda()` | `false` |
| `t:is_contiguous()` | whether the memory layout is contiguous |
| `t:is_floating_point()` | true for float16/32/64 |
| `t:is_signed()` | true for floats and signed integers; false for uint8/bool/complex |
| `t:is_complex()` | true for complex64/complex128 |
| `t:is_conj()` / `t:is_neg()` | always `false` (no conjugate/negative views) |
| `t:requires_grad()` | autograd flag |
| `t:element_size()` / `t:nbytes()` | element and total byte size |
| `t:type()` | Torch7 type name, e.g. `"torch.FloatTensor"` |

`torch.is_signed`, `torch.is_complex`, `torch.is_conj`, and `torch.is_neg` are
the module-level forms. `is_signed` is false for `uint8`, `bool` and complex;
`is_conj`/`is_neg` remain false (no conjugate/negative view flags).

Complex tensors are experimental: `torch.complex(real, imag)` builds a
complex64/complex128 tensor from two real parts; `torch.real`/`imag`,
`t:conj()`, `t:abs()`, `t:adjoint()` and `t:view_as_real()` work through ATen.
For real tensors `real()` returns the tensor, `imag()` returns zeros, and
`conj()` is the identity.

`get` returns a `{real, imag}` table (also indexed `[1]`/`[2]`); `set` accepts
such a table (or a real number for a zero imaginary part); `totable` returns
nested `{real, imag}` pairs. dtype promotion follows complex64 < complex128,
with complex64 + float64 promoting to complex128 and integer operands keeping
complex64. Complex values print as `real + imagi`; autograd through the real and
imaginary parts works for differentiable real losses (the complex tensor
gradient itself is not exposed yet).

## Dtype conversion and copies

```lua
t:to(dtype_or_device)   -- new tensor; also accepts "cpu"
t:type_as(other)
t:float()  t:double()  t:long()  t:int()  t:half()  t:bool()
t:clone()  t:contiguous()  t:detach()
t:copy_(src)            -- in-place copy with broadcasting
```

## Scalar access and indexing

```lua
t:get(i, j, ...)        -- Lua number / boolean
t:set(i, j, ..., value)
t:item()                -- the single element of a 1-element tensor
t[index]                -- selects dimension 1; t[1] == t:select(1, 1)
t[index] = number       -- 1-d scalar assignment
t[index] = tensor       -- copy into the selected slice
t[mask]                 -- boolean mask indexing -> 1-d tensor
t[mask] = number|tensor -- in-place boolean-mask assignment
```

Shape-preserving selection:

```lua
t:select(dim, index)
t:narrow(dim, start, length)
t:slice(dim, start, stop, step?)   -- start/stop are inclusive, 1-based
t:flip(dim)
t:masked_select(mask)
t:index_select(dim, indices)       -- indices is an integer tensor, 1-based
t:masked_fill(mask, value)         -- value: number or 0-d Tensor
t:masked_scatter(mask, source)     -- fill true positions from source
t:masked_scatter_(mask, source)    -- in-place version
t:masked_fill_(mask, value)        -- in-place, number or 0-d Tensor value
t:index_fill(dim, index, value)    -- fill positions with a scalar
t:index_fill_(dim, index, value)   -- in-place version
t:gather(dim, index)               -- 1-based index tensor
t:index_select_batch(dim, {i1,i2}) -- one C call for several index tensors
t:scatter(dim, index, source)      -- out-of-place, 1-based index tensor
t:scatter_(dim, index, source)     -- in-place; source is a tensor or number
t:scatter_add(dim, index, source)  -- add instead of overwrite
t:scatter_add_(dim, index, source) -- in-place version
t:scatter_reduce(dim, index, source, reduce?, include_self?)
t:index_reduce(dim, index, source, reduce?, include_self?)
t:narrow_copy(dim, start, length)  -- contiguous copy of a narrow view
t:index_add_(dim, index, source, alpha?) -- in-place version
t:put(index, source, accumulate?)   -- flat writes, last duplicate wins
t:put_(index, source, accumulate?)  -- in-place version
t:index_put({i1, i2}, values, accumulate?)  -- advanced assignment
t:index_put_({i1, i2}, values, accumulate?) -- in-place advanced assignment
t:select_scatter(src, dim, index)    -- copy src into one index
t:diagonal_scatter(src, offset?, dim1?, dim2?) -- copy src into a diagonal
t:slice_scatter(src, dim?, start?, stop?, step?) -- copy src into a range
t:nextafter_(other)                -- in-place next representable float
t:index_copy_(dim, index, source)  -- in-place version
t:index_copy(dim, index, source)   -- copy rows/columns from source
t:nonzero()                        -- 1-based coordinates, shape (N, ndim)
t:sort(dim?, descending?)          -- values, 1-based indices
t:argsort(dim?, descending?)       -- 1-based sort indices only
t:topk(k, dim?, largest?, sorted?) -- values, 1-based indices
t:take_along_dim(indices, dim?)    -- gather along a dimension
t:take(index)                      -- flattened 1-based gather; index shape is output
t:unique(sorted?, inverse?, counts?) -- values[, inverse, counts]; inverse is 1-based
t:unique_consecutive(inverse?, counts?) -- collapse adjacent duplicates
t:kthvalue(k, dim?, keepdim?)      -- k-th value and 1-based index
t:mode(dim?, keepdim?)             -- most frequent value and 1-based index
t:median(dim?)                    -- median value or dimension median
t:nanmedian(dim?, keepdim?)       -- median ignoring NaN, optional index
t:quantile(q, dim?, keepdim?)     -- interpolated quantile
t:nanquantile(q, dim?, keepdim?)  -- interpolated quantile ignoring NaN
t:diff(n?, dim?)                  -- n-th discrete difference, default n=1, last dim
```

Examples:

```lua
local m = torch.arange(1, 13):reshape(3, 4)  -- 3x4, values 1..12
m:select(1, 2)          -- tensor([5, 6, 7, 8])
m:slice(2, 2, 3)        -- 3x2, second and third columns
m:slice(1, -2, -1)      -- last two rows
m[m:gt(6)]              -- tensor([7, 8, 9, 10, 11, 12])
```

`argsort` returns only the 1-based sort indices, with the same default
dimension (the last one) and `descending` flag as `sort`. `diff(n?, dim?)`
computes the `n`-th discrete difference along the last dimension by default;
`n = 0` returns a clone, empty or length-1 dimensions produce an empty result,
and subtraction carries autograd.

`index_put({i1, i2, ...}, values, accumulate?)` writes to the coordinates named
by the integer tensors `i1, i2, ...` (one per dimension, 1-based, negative
indices count from the end). Index tensors may have any rank and broadcast
against each other; the indexed region has their broadcast shape followed by
the trailing unindexed dimensions. A single boolean mask is also accepted as
the only index and addresses every `true` element, with the same broadcasting
rules as boolean indexing. `values` may be a number or a Tensor (including a
0-d or 1-element Tensor) broadcast to the indexed region; `accumulate = true`
sums into the selected entries instead of replacing them. Boolean-mask
assignment is available directly as `t[mask] = value`.

The module-level `torch.index_put` / `torch.index_put_` wrappers
and the in-place aliases `torch.index_copy_`, `torch.index_fill_`,
`torch.masked_fill_`, `torch.masked_scatter_`, and `torch.scatter_add_` forward
to the corresponding `Tensor:` methods.

`select_scatter(src, dim, index)`, `diagonal_scatter(src, offset?, dim1?,
dim2?)`, and `slice_scatter(src, dim?, start?, stop?, step?)` return a copy of
the input with `src` written into the selected index, diagonal, or 1-based
inclusive range. `src` must have exactly the shape of the selection (ATen
validates it), which follows `select`, `diagonal`, and `slice` (negative
indices count from the end, `offset = 0` is the main diagonal, an empty range
returns a clone), and gradients flow to both inputs. `torch.select_scatter`,
`torch.diagonal_scatter`, and `torch.slice_scatter` expose the same helpers.

`kthvalue(k, dim?, keepdim?)` sorts along the selected dimension (the last by
default), returns the k-th smallest value and its 1-based index, and requires a
positive `k` within the dimension size. `unique_consecutive(inverse?, counts?)`
collapses only adjacent equal elements of the flattened input and optionally
returns 1-based inverse indices and per-run counts.

`mode(dim?, keepdim?)` returns the most frequent value and its 1-based index
along the last dimension by default. `nanmedian(dim?, keepdim?)` returns the
median ignoring NaNs; without a dimension it returns a single value, and with a
dimension it also returns the 1-based source index. `nanquantile(q, dim?,
keepdim?)` interpolates the requested quantile over the non-NaN entries with
linear interpolation, matching `quantile` but ignoring NaNs.

`torch.searchsorted(sorted_sequence, values, right?)` binary-searches a 1-D
sorted sequence and returns int64 insertion positions. Positions are **1-based**
and range from 1 to `n + 1`; the default is the leftmost position, and `right`
selects after equal elements. `torch.bucketize(input, boundaries, right?)` is
the same search with the arguments reversed and accepts input of any shape.

## Elementwise math

Two-tensor and scalar variants:

```lua
t:add(x)  t:sub(x)  t:mul(x)  t:div(x)  t:pow(x)  t:remainder(x)
t:add_(x) ...                       -- in-place
t:maximum(other)  t:minimum(other)  -- tensors only
t:fmax(other)     t:fmin(other)     -- tensors only, ignore NaNs
t:fmod(x)         t:floor_divide(other)   -- x: Tensor or number
t:fmod_(x)        t:mod_(x)  t:remainder_(x)  -- in-place, return self
t:mod(x)          -- alias of remainder (PyTorch name)
t:divide(x)       t:true_divide(x)  -- aliases of div
t:atan2(other)    t:copysign(other)
t:heaviside(values)                 -- 0 below zero, 1 above, values at 0
```

`fmax`/`fmin` return the other operand when either side is NaN, return NaN
when both are, and otherwise behave like `maximum`/`minimum`; they broadcast
and require matching non-bool dtypes. `torch.fmax`/`torch.fmin` are the
module-level forms.

`fmod` follows C `fmod` (the result takes the dividend's sign) and differs
from `remainder` for mixed signs. `floor_divide` rounds the quotient toward
negative infinity. `atan2` returns the four-quadrant angle of `y/x`,
`copysign` copies the magnitude from the first operand and the sign from the
second (including signed zero), and `heaviside` returns `0` below zero, `1`
above zero, and the supplied number or same-dtype tensor at zero. Each has an
`_` in-place variant and a `torch.*` module form; autograd availability follows
the underlying ATen operation (for example, `heaviside` has no derivative).

Operators: `+ - * / ^` and unary `-`, including scalar-left forms
(`2 - t`, `1 / t`, `2 ^ t`). `cmul`/`cdiv` are Torch7 aliases for
`mul`/`div` (and `cmul_`/`cdiv_`).

Comparisons return Boolean tensors: `eq`, `ne`, `lt`, `le`, `gt`, `ge`
(tensor or scalar argument). Logical: `logical_and`, `logical_or`,
`logical_not`.

Unary methods (each has an `_` in-place version):

`neg abs exp expm1 log log1p log2 log10 erf erfc erfinv i0 i0e i1 i1e lgamma
digamma ndtr log_ndtr ndtri bessel_j0 bessel_j1 bessel_y0 bessel_y1
modified_bessel_k0 modified_bessel_k1 spherical_bessel_j0 sinc sqrt rsqrt
sin cos tan asin acos atan sinh cosh tanh sigmoid relu floor ceil round trunc
sign square reciprocal`

`log2`/`log10` are base-2/base-10 logarithms, `expm1` is `exp(x) - 1` with
preserved precision near zero, `erf`/`erfc` are the error and complementary
error functions, and `sinc` is the normalized `sin(pi x)/(pi x)` with
`sinc(0) = 1`. `erfinv` is the inverse error function, `i0`/`i0e` are the
modified Bessel function of order zero and its exponentially scaled form,
`i1`/`i1e` are order one and its scaled form, and the `bessel_*` family adds
ordinary J0/J1, Y0/Y1, modified K0/K1, and spherical J0. `lgamma` is the
log-gamma function, `digamma` is the psi function, `ndtr`/`log_ndtr` are the
standard normal CDF and its log, and `ndtri` is the inverse normal CDF. Most
are ATen-backed and differentiable; Bessel-family autograd follows ATen and is
not guaranteed. The module-level forms are `torch.log2`, `torch.log10`,
`torch.expm1`, `torch.erf`, `torch.erfc`, `torch.erfinv`, `torch.i0`,
`torch.i0e`, `torch.i1`, `torch.i1e`, `torch.bessel_j0`,
`torch.bessel_j1`, `torch.bessel_y0`, `torch.bessel_y1`,
`torch.modified_bessel_k0`, `torch.modified_bessel_k1`,
`torch.spherical_bessel_j0`, `torch.lgamma`, `torch.digamma`, `torch.ndtr`,
`torch.log_ndtr`, `torch.ndtri`, and
`torch.sinc`.

Plus:

```lua
t:clamp(min, max)     t:clamp_(min, max)   -- bounds: number or Tensor
t:clip(min?, max?)    t:clip_(min?, max?)   -- aliases of clamp; bounds optional
t:absolute()          t:absolute_()         -- aliases of abs
t:addcmul(t1, t2, value?)   -- self + value * (t1 * t2)
t:addcdiv(t1, t2, value?)   -- self + value * (t1 / t2)
t:lerp(end, weight)         -- self + weight * (end - self)
t:logaddexp(other)          -- log(exp(self) + exp(other))
t:logaddexp2(other)         -- log2(2^self + 2^other)
t:hypot(other)              -- sqrt(self^2 + other^2)
t:frac()                    -- self - trunc(self)
t:sinc()                    -- sin(pi*x)/(pi*x), 1 at 0
t:signbit()                 -- true where the value is negative
t:ldexp(exponent)           -- self * 2^exponent
t:frexp()                   -- mantissa, int32 exponent
t:log1p()                   -- log(1 + self)
t:square() / t:reciprocal() / t:neg()
t:erfcx()                   -- exp(self^2) * erfc(self)
t:entr()                    -- -x log(x), 0 at 0, -inf below 0
t:xlogy(other)              -- x log(y), 0 when x == 0
t:xlog1py(other)            -- x log1p(y), 0 when x == 0
t:softplus(beta?, threshold?)  -- log(1 + exp(beta*x)) / beta
t:elu(alpha?)               -- x if x > 0, alpha*(exp(x)-1) otherwise
t:selu()                    -- scaled elu
t:silu()                    -- x * sigmoid(x)
t:gelu(approximate?)        -- "none" (erf) or "tanh" approximation
t:deg2rad()                 -- multiply by pi/180
t:rad2deg()                 -- multiply by 180/pi
t:softsign()                -- x / (1 + |x|)
t:hardsigmoid()             -- clamp(x + 3, 0, 6) / 6
t:hardswish()               -- x * hardsigmoid(x)
t:clamp_min(value)          -- max(self, value), floating dtypes
t:clamp_max(value)          -- min(self, value), floating dtypes
t:logit(eps?)               -- inverse sigmoid; eps clamps to [eps, 1-eps]
t:fill_(value)        t:zero_()
```

`addcmul` and `addcdiv` multiply or divide two tensors, scale the result by
`value` (default `1`), and add it to the input. Broadcasting follows the
ordinary elementwise rules, bool inputs are rejected, and autograd flows to
all operands. `lerp` interpolates between two floating-point tensors; `weight`
may be a number or a broadcastable tensor of the same dtype, and gradients flow
to both endpoints and a tensor weight. `torch.addcmul`, `torch.addcdiv`, and
`torch.lerp` are the module-level forms.

`logaddexp`, `logaddexp2`, and `hypot` take two broadcastable floating-point
tensors of the same dtype and are computed with max/magnitude shifts so large
finite inputs do not overflow. `hypot` returns zero for `hypot(0, 0)` and keeps
infinite inputs infinite. `frac` returns `self - trunc(self)`: the signed
fractional part for floating dtypes and zero for integer dtypes, with
autograd flowing through the subtraction. `torch.logaddexp`,
`torch.logaddexp2`, `torch.hypot`, and `torch.frac` are the module-level
forms.

`torch.sinc` evaluates `sin(pi*x)/(pi*x)` with value `1` at zero.
`torch.signbit` returns a boolean mask for negative entries, `torch.ldexp`
multiplies by powers of two, and `torch.frexp` returns a normalized mantissa
plus an `int32` exponent (`0,0` for zero and non-finite inputs).
`torch.logsumexp(t, dim, keepdim?)` exposes the stable reduction.

`torch.log1p`, `torch.square`, `torch.reciprocal`, and `torch.negative` are
thin module-level wrappers. `torch.erfcx(x)` computes `exp(x^2) * erfc(x)`
and is also exposed as `torch.special.erfcx`.

`entr` is the entropy term `-x log(x)`: it returns `0` at zero, `-inf` for
negative inputs, and NaN for NaN. `xlogy` computes `x log(y)` and `xlog1py`
computes `x log1p(y)`, both returning zero whenever `x == 0`; inputs must share
one floating dtype and broadcasting follows the ordinary rules. Module-level
forms are `torch.entr`, `torch.xlogy`, and `torch.xlog1py`.

The activation helpers accept float16/float32/float64 tensors and are
differentiable. `softplus(beta?, threshold?)` defaults to `beta = 1` and
`threshold = 20`; the stable max-shift form switches to the linear branch above
the threshold. `elu(alpha?)` defaults `alpha = 1`, `selu()` applies the fixed
`alpha`/`scale` constants, and `silu()` is `x * sigmoid(x)`. `gelu()` uses the
exact `erf` form by default and the standard tanh approximation with
`gelu("tanh")`. Module-level forms are `torch.softplus`, `torch.elu`,
`torch.selu`, `torch.silu`, and `torch.gelu`.

`deg2rad` and `rad2deg` convert angles by `pi/180` and `180/pi`. `softsign`
maps `x` to `x / (1 + |x|)`, `hardsigmoid` is
`clamp(x + 3, 0, 6) / 6`, and `hardswish` is `x * hardsigmoid(x)`. They are
differentiable and accept float16/float32/float64; module-level forms are
`torch.deg2rad`, `torch.rad2deg`, `torch.softsign`, `torch.hardsigmoid`, and
`torch.hardswish`.

`clamp_min` and `clamp_max` are one-sided clamps with `_` in-place variants;
they accept float16/float32/float64 inputs and preserve NaN entries.
`clamp`, `clamp_min`, and `clamp_max` also accept Tensor bounds that broadcast
against the input; a bound may be a 0-dim Tensor or any shape that broadcasts.
Numbers may be mixed with Tensor bounds and are converted to the input dtype,
so a fractional number bound on an integer tensor is rejected instead of being
rounded. `clamp` follows ATen's type promotion when bounds are tensors (an
int64 input with float32 bounds yields float32), while `clamp_min` and
`clamp_max` keep their float-only input contract. In-place variants mutate the
input and return it:

```lua
local t = torch.tensor({{-2, -1}, {0, 1}, {2, 3}}, {dtype = torch.float64})
print(t:clamp(torch.tensor({{-1}, {0}, {1}}, {dtype = torch.float64}), 2)
  :totable())                   -- {{-1, -1}, {0, 1}, {2, 2}}
```

`logit(eps?)` is the inverse sigmoid `log(x/(1-x))`; with `eps` in `[0, 0.5)`
the input is clamped to `[eps, 1-eps]` first. Module-level forms are
`torch.clamp_min`, `torch.clamp_max`, and `torch.logit`.

## Special functions

`torch.special` mirrors the PyTorch namespace with the same wrappers:
`zeta(a, b)`, `gammainc(a, b)`, `gammaincc(a, b)` and `multigammaln(t, p)`,
`modified_bessel_i0/i1(t)`, `scaled_modified_bessel_k0/k1(t)` and
`airy_ai(t)`
run through ATen;

```lua
torch.special.erf / erfc / erfinv
torch.special.i0 / i0e / i1 / i1e / bessel_j0
torch.special.bessel_j1 / bessel_y0 / bessel_y1
torch.special.modified_bessel_k0 / modified_bessel_k1 / spherical_bessel_j0
torch.special.lgamma / digamma / psi   -- psi is an alias of digamma
torch.special.polygamma(order, input)
torch.special.mvlgamma(input, order)
torch.special.igamma(a, b) / igammac(a, b)
torch.special.ndtr / log_ndtr / ndtri
torch.special.entr / xlogy / xlog1py
torch.special.chebyshev_polynomial_t / u / v / w
torch.special.hermite_polynomial_h
torch.special.laguerre_polynomial_l / legendre_polynomial_p
torch.special.shifted_chebyshev_polynomial_t / u / v / w
torch.special.expit                    -- alias of sigmoid
torch.special.logit
```

Each entry is the same function as its top-level `torch.*` counterpart.
The Tensor forms are `t:polygamma(order)`, `t:mvlgamma(order)`,
`t:igamma(other)`, and `t:igammac(other)`; `polygamma`/`mvlgamma` require an
integer order and have `_` in-place variants, while the incomplete gamma
functions accept broadcastable tensor operands.

The orthogonal polynomial helpers take a tensor input and a scalar
non-negative integer degree: `torch.chebyshev_polynomial_t`,
`torch.chebyshev_polynomial_u`, `torch.chebyshev_polynomial_v`,
`torch.chebyshev_polynomial_w`, and `torch.hermite_polynomial_h`, also exposed
under `torch.special.*`. `torch.laguerre_polynomial_l` and
`torch.legendre_polynomial_p` add the Laguerre and Legendre families, while
`torch.shifted_chebyshev_polynomial_t`,
`torch.shifted_chebyshev_polynomial_u`,
`torch.shifted_chebyshev_polynomial_v`, and
`torch.shifted_chebyshev_polynomial_w` evaluate Chebyshev polynomials at
`2x - 1`. All use standard recurrences and preserve autograd.

## Linear algebra

```lua
a:matmul(b)     -- batched matmul with broadcasting
a:mm(b)         -- 2-D matrix multiplication
a:bmm(b)        -- batched 3-D matmul
a:dot(b)        -- 1-D dot product
a:mv(v)         -- matrix-vector product
a:outer(v)      -- outer product
a:kron(b)       -- Kronecker product, ranks aligned from the right
a:addmm(m1, m2, beta?, alpha?)    -- beta*a + alpha*(m1 @ m2)
a:baddbmm(m1, m2, beta?, alpha?)  -- batched addmm
```

### Linear algebra

```lua
a:inverse()
a:inv_ex(opts?)        -- inverse plus int32 info; opts.check_errors
a:tensorinv(ind?)   -- inverse of tensordot over the first ind dimensions
a:tensorsolve(b, dims?)  -- solve tensordot(a, x, x:dim()) = b
a:det()
a:slogdet()         -- returns sign, logabsdet; batched and differentiable
a:solve(b, opts?)   -- solve A x = b; opts.left=false solves x A = b
a:solve_ex(b, opts?) -- solve plus int32 info; opts.left/check_errors
a:solve_triangular(b, opts)  -- triangular solve; opts.upper is required
a:lstsq(b, opts?)   -- least squares; returns x, residuals, rank, singular values
a:cholesky(upper?)  -- A = L L^T (or U^T U)
a:cholesky_inverse(upper?)  -- inverse from a Cholesky factor
b:cholesky_solve(factor, upper?)  -- solve A x = b from a Cholesky factor
a:cholesky_ex(opts?)   -- factor plus int32 info; opts.upper/check_errors
a:eigh(uplo?)          -- real symmetric eigenvalues (ascending) and vectors
a:eigvalsh(uplo?)      -- real symmetric eigenvalues only
a:svd(full_matrices?)  -- returns U, S, Vh
a:svdvals()            -- descending singular values, shape (*, min(m, n))
a:qr(mode?)            -- returns Q, R; mode defaults to "reduced"
a:householder_product(tau)  -- Q from compact Householder reflectors
a:lu()                 -- pivoted LU; returns P, L, U with A = P L U
a:lu_factor()          -- packed LU and 1-based pivots; raises if singular
a:lu_factor_ex(opts?)  -- packed LU, pivots, plus int32 info; opts.pivot/check_errors
a:lu_solve(pivots, b, opts?)  -- solve from a packed factorization
a:lu_unpack(pivots, opts?)    -- unpack packed LU into P, L, U
a:ldl_factor(opts?)    -- compact LDL^T factor and 1-based block pivots
a:ldl_factor_ex(opts?) -- factor, pivots, plus int32 info; opts.hermitian/check_errors
ld:ldl_solve(pivots, b, opts?)  -- solve from a compact LDL^T factor
a:pinv(opts?)          -- Moore-Penrose pseudoinverse; opts.atol/rtol
a:matrix_exp()         -- matrix exponential of square/batched matrices
a:matrix_power(n)      -- integer power; negative n inverts (floating only)
a:diagonal(offset?, dim1?, dim2?)  -- diagonal over two dimensions
a:tril(diagonal?)                 -- lower triangle; 0-based diagonal offset
a:triu(diagonal?)                 -- upper triangle; 0-based diagonal offset
a:trace()                         -- sum of the main diagonal of a 2-D matrix
a:diag(diagonal?)                 -- extract from a matrix or build from a vector
a:diag_embed(diagonal?)           -- embed the last dimension on a new diagonal
a:vander(N?, increasing?)          -- Vandermonde powers of the last dimension
a:cross(other, dim?)               -- 3-vector cross product along one dimension
a:vecdot(other, dim?)              -- batched vector dot along one dimension

torch.linalg.matmul(a, b)  -- broadcasting matrix product
torch.linalg.mm(a, b)      -- 2-D matrix product
torch.linalg.mv(a, v)      -- matrix-vector product
torch.linalg.outer(a, b)   -- outer product of two 1-D tensors
torch.kron(a, b)           -- Kronecker product
torch.cartesian_prod(t1, t2, ...)  -- combinations as rows
torch.combinations(t, r?, with_replacement?)  -- r-length combinations of a 1-D tensor
torch.linalg.inv(a)      torch.linalg.inv_ex(a, opts?)
torch.linalg.tensorinv(a, ind?)
torch.linalg.tensorsolve(a, b, dims?)
torch.linalg.det(a)      torch.linalg.slogdet(a)
torch.linalg.solve(a, b, opts?)  torch.linalg.cholesky(a) torch.linalg.svd(a)
torch.linalg.cholesky_inverse(a, upper?)  -- inverse from a Cholesky factor
torch.cholesky_solve(b, factor, upper?)   -- solve from a Cholesky factor
torch.linalg.cholesky_solve(b, factor, upper?)
torch.linalg.solve_ex(a, b, opts?)  -- solution plus int32 info
torch.linalg.cholesky_ex(a, opts?)
torch.linalg.eigh(a, uplo?)  torch.linalg.eigvalsh(a, uplo?)
torch.linalg.svdvals(a)  -- descending singular values
torch.linalg.householder_product(a, tau)  -- Q from Householder reflectors
torch.linalg.solve_triangular(a, b, opts)
torch.linalg.qr(a)       torch.linalg.lstsq(a, b, opts?)  -- aliases
torch.linalg.lu(a)       torch.linalg.lu_factor(a)
torch.linalg.lu_factor_ex(a, opts?)
torch.linalg.lu_solve(lu, pivots, b, opts?)  torch.linalg.matrix_power(a, n)
torch.linalg.ldl_factor(a, opts?)  -- compact LDL^T factor
torch.linalg.ldl_factor_ex(a, opts?)  -- factor plus int32 info
torch.linalg.ldl_solve(ld, pivots, b, opts?)  -- solve from an LDL factor
torch.lu(a, pivot?, check_errors?) / torch.lu_solve(b, LU, pivots, left?, adjoint?)
torch.qr(a, some?) / torch.svd(a, some?, compute_uv?) / torch.block_diag(blocks...)
torch.linear(x, w, b?) / torch.fold(cols, output_size, kernel_size, ...)
torch.conv1d(...) / torch.conv3d(...) / torch.conv_transpose1d(...) / torch.conv_transpose3d(...)
torch.embedding_bag(input, weight, offsets, ...) / torch.max_unpool1d/2d/3d(...)
torch.upsample_linear1d(...) / torch.upsample_trilinear3d(...)
torch.upsample_nearest(...) / torch.upsample_bilinear(...) / torch.upsample_bicubic(...)
torch.adaptive_avg_pool2d(...) / torch.adaptive_max_pool2d(...)
torch.adaptive_avg_pool1d/3d(...) / torch.adaptive_max_pool1d/3d(...) / torch.max_pool3d(...)
torch.batch_norm(...) / torch.group_norm(...) / torch.instance_norm(...)
torch.normalize(...) / torch.grid_sample(...) / torch.affine_grid(...)
torch.local_response_norm(...) / torch.max_pool1d/2d/3d_with_indices(...)
torch.ctc_loss(...) / torch.multi_head_attention_forward(...) / torch.unflatten(...)
torch.softmax2d(t) / torch.hardshrink(t, lambd?) / torch.softshrink(t, lambd?)
torch.tanhshrink(t) / torch.glu(t, dim?)
torch.constant_pad_nd(t, pad, value?) / torch.reflection_pad1d/2d(t, pad)
torch.replication_pad1d/2d/3d(t, pad) / torch.reflection_pad3d(t, pad) / torch.circular_pad(t, pad)
torch.leaky_relu(t, slope?, inplace?) / torch.prelu(t, weight) / torch.rrelu(...)
torch.fractional_max_pool2d(...) / torch.fractional_max_pool3d(...)
torch.avg_pool1d(...) / torch.avg_pool3d(...) / torch.max_pool1d(...)
torch.chain_matmul(a, b, ...) / torch.triangular_solve(b, A, upper?, transpose?, unitriangular?)
torch.lstsq(b, A, opts?) / torch.solve(b, A) / torch.cholesky(A, upper?)
torch.matrix_rank(A, tol?, hermitian?) / torch.pinverse(A, rcond?)
torch.eig(A) / torch.symeig(A, eigenvectors?, upper?) / torch.potrf(A, upper?)
torch.gesv(B, A) / torch.getri(A) / torch.potri(chol, upper?)
torch.arcsin(t) / torch.arccos(t) / torch.arctan(t) / torch.arctan2(a, b)
torch.asarray(value, dtype?) / torch.scalar_tensor(value, opts?) / torch.range(start, end, step?)
torch.gcd(a, b) / torch.lcm(a, b)  -- also Tensor:gcd/lcm
Tensor:ger(v) / Tensor:inner(other) / Tensor:tensordot(other, dims)
Tensor:argwhere() / Tensor:bincount(weights?, minlength?) / Tensor:histc(bins, min, max)
Tensor:matrix_rank(tol?, hermitian?) / Tensor:eig()
Tensor:diagflat(offset?) / Tensor:reshape_as(other) / Tensor:negative()
torch.distributions.transforms includes StickBreaking, CorrCholesky, and
PositiveDefinite transforms; Wishart:covariance and batched
MixtureSameFamily:sample(shape) are supported. LogisticNormal and
OneHotCategoricalStraightThrough add distributions; transformed log-probs
pass both input and output to log_abs_det_jacobian. Uniform, Gumbel,
LogNormal, Independent, TransformedDistribution, Laplace, Cauchy, HalfNormal,
MultivariateNormal, LowRankMultivariateNormal, Exponential, HalfCauchy,
RelaxedBernoulli, RelaxedOneHotCategorical, ExpRelaxedCategorical, Beta,
Dirichlet, Gamma, StudentT, Weibull, FisherSnedecor, Kumaraswamy, VonMises,
Pareto, and ContinuousBernoulli expose rsample. GeneralizedPareto and
InverseGamma add distributions; constraints, transform_to, and biject_to map
constraint regions to transforms; register_kl adds a custom KL registry, and
constraints also provide is_dependent, lower_triangular, cat, stack,
MixtureSameFamilyConstraint, and full lower_cholesky/corr_cholesky/
positive_definite/positive_semidefinite checks. Normal, Uniform, Bernoulli,
Exponential, Laplace, Beta, Gamma, Gumbel, Cauchy, LogNormal, HalfNormal,
HalfCauchy, Weibull, Pareto, StudentT, Chi2, Geometric, NegativeBinomial,
Poisson, ContinuousBernoulli, Binomial, FisherSnedecor, Kumaraswamy, VonMises,
and RelaxedBernoulli expose expand(batch_shape); GeneralizedPareto,
InverseGamma, Multinomial, RelaxedOneHotCategorical, LogisticNormal,
Categorical, OneHotCategorical, OneHotCategoricalStraightThrough, Dirichlet
(batched concentration supported), and ExpRelaxedCategorical also support
expand (preserving event dimensions). Normal, Uniform, Bernoulli, Exponential,
and Gamma expose support/batch_shape/event_shape; Beta, Cauchy, Laplace,
LogNormal, Gumbel, HalfNormal, HalfCauchy, Weibull, Pareto, StudentT, Chi2,
Geometric, Poisson, NegativeBinomial, ContinuousBernoulli, Categorical,
OneHotCategorical, Dirichlet, Multinomial, Binomial, InverseGamma,
RelaxedBernoulli, LKJCholesky, Wishart, LogisticNormal, FisherSnedecor,
Kumaraswamy, VonMises, RelaxedOneHotCategorical, MultivariateNormal,
GeneralizedPareto, LowRankMultivariateNormal, ExpRelaxedCategorical,
Independent, and MixtureSameFamily also expose those metadata methods (with
event shapes for event distributions). batch_shape uses the full parameter
broadcast for Normal/Uniform/Cauchy/Laplace/LogNormal/Gumbel/Beta/Gamma/
Weibull/Pareto. Transforms expose codomain/codomain_event_dim metadata, and
TransformedDistribution provides support/batch_shape/event_shape/expand.
Bernoulli, Binomial, Categorical, and OneHotCategorical expose
enumerate_support; OneHotCategoricalStraightThrough exposes rsample. Normal,
Exponential, Uniform, Cauchy, Laplace, Gamma, Beta, Chi2, LogNormal, Weibull,
Pareto, FisherSnedecor, Kumaraswamy, Gumbel, HalfNormal, HalfCauchy, StudentT,
ContinuousBernoulli, GeneralizedPareto, InverseGamma, Binomial, Poisson,
Geometric, and NegativeBinomial expose survival_function and
log_survival_function; Bernoulli exposes cdf/icdf and survival functions.
StudentT and VonMises expose entropy; Uniform, Dirichlet, GeneralizedPareto,
Bernoulli, Multinomial, and MixtureSameFamily expose stddev; Bernoulli exposes
variance and Independent exposes variance; OneHotCategorical/ContinuousBernoulli/
Wishart expose stddev, and Geometric/OneHotCategorical expose entropy;
FisherSnedecor, Kumaraswamy, LogNormal, Pareto, Weibull, Gumbel, HalfNormal,
HalfCauchy, StudentT, InverseGamma, and Cauchy expose stddev.
Independent, MixtureSameFamily, and LKJCholesky expose expand; Multinomial
exposes entropy (enumeration for homogeneous total_count <= 20).
Tensor:transpose_/t_/flatten_/resize_/resize_as_ mutate shape metadata in place
(resize variants currently require preserved element count). Categorical exposes
mean/variance/stddev (1-based categories), cdf, and icdf; VonMises exposes
stddev; Rademacher supports expand, batch_shape/event_shape, and stddev;
Wishart exposes rsample. Tensor:data_ptr returns the underlying data pointer;
to_dense/record_stream return self; is_sparse_csr/is_nested report false.
Tensor:untyped_storage/storage expose a storage wrapper with
data_ptr/nbytes/size; storage_type maps dtype names; coalesce returns self;
has_names reports false. Categorical cdf/icdf support batched probs and expose
survival/log-survival; LKJCholesky exposes rsample.
`torch.distributions.utils` exposes clamp_probs, probs_to_logits,
logits_to_probs, broadcast_all, tril_indices, tril_matrix_to_vec, and
vec_to_tril_matrix. Tensor:len returns the first dimension and Tensor:set_
adopts another tensor's view; MixtureSameFamily exposes rsample.
Transforms add ComposeTransform, IndependentTransform, ReshapeTransform,
CatTransform, StackTransform, and CumulativeDistributionTransform; utils adds
_sum_rightmost/_standard_normal; transform_to supports positive_definite and
less_than. Normal/Exponential/Categorical/Geometric/Poisson/Gumbel/Laplace/Cauchy/
LogNormal/Pareto/Binomial/Gamma/Beta/Weibull/HalfNormal/Bernoulli/Chi2/
HalfCauchy/StudentT/Dirichlet/GeneralizedPareto/VonMises/NegativeBinomial/
OneHotCategorical/Independent expose mode; MixtureSameFamily exposes cdf;
transforms expose _InverseTransform; Tensor:is_coalesced reports false for dense
tensors. Wishart/MultivariateNormal/LowRankMultivariateNormal/Kumaraswamy/FisherSnedecor
expose mode; Independent allows reinterpreted_batch_ndims=0 and exposes
enumerate_support; FisherSnedecor/InverseGamma expose icdf; Bernoulli and
Categorical expose logits; Binomial/Geometric/NegativeBinomial/RelaxedBernoulli/
OneHotCategorical/ContinuousBernoulli also expose logits; Uniform exposes mode;
LogisticNormal exposes rsample; Binomial exposes entropy; Module exposes
register_backward_hook and compile (no-op). transform_to supports independent/
cat/stack constraints, and Compose/Independent/Reshape transforms expose
codomain metadata. F exposes in-place activation/dropout wrappers (`relu_`,
`leaky_relu_`, `silu_`, `softplus_`, `dropout_`, etc.). Explicit multi-dimensional sample shapes are honored by univariate
samplers, relaxed categoricals, Categorical/OneHotCategorical, and Normal
(which preserves parameter dtype); CorrCholeskyTransform inverse handles
batched matrices. Sample shapes are validated as non-negative integers.
torch.split_with_sizes(t, sizes, dim?) / Tensor:split_with_sizes(sizes, dim?)
torch.matrix_norm(t, ord?, dim1?, dim2?, keepdim?) / Tensor:matrix_norm(...)
torch.linalg.svd_lowrank(A, q?, niter?) / torch.linalg.pca_lowrank(A, q?, center?, niter?)
torch.svd_lowrank(...) / torch.pca_lowrank(...) / Tensor:svd_lowrank(...) / Tensor:pca_lowrank(...)
torch.vector_norm(t, ord?, dim?, keepdim?) / Tensor:vector_norm(...)
torch.linalg.polar(A)  -- returns unitary, positive factors
torch.eigh(A, uplo?) / torch.householder_product(packed, tau) / torch.inv(A) / Tensor:inv()
Tensor:is_inference() / Tensor:detach_()
Tensor:asinh_() / Tensor:acosh_() / Tensor:atanh_() / Tensor:arcsin_()
Tensor:arccos_() / Tensor:arctan_() / Tensor:arcsinh_() / Tensor:arccosh_() / Tensor:arctanh_()
Tensor:erfcx_() / Tensor:expit_() / Tensor:negative_() / Tensor:logaddexp_(other) / Tensor:logaddexp2_(other)
torch.isreal(t) / Tensor:isreal() / Tensor:logical_not_()
Tensor:stft(n_fft, ...) / Tensor:istft(n_fft, ...)
Tensor:bernoulli() / Tensor:cauchy_(median?, scale?) / Tensor:geometric_(p?)
Tensor:log_normal_(mean?, std?) / Tensor:random_(from?, to?)
Tensor:uniform(low?, high?) / Tensor:normal(mean?, std?) / Tensor:exponential(rate?)
Tensor:cauchy(median?, scale?) / Tensor:geometric(probability?)
Tensor:log_normal(mean?, std?) / Tensor:poisson(rate?)
Tensor:is_set_to(other) / Tensor:share_memory_() / Tensor:is_shared()
Tensor:new_tensor(data, opts?) / Tensor:new_empty_strided(sizes, strides, opts?) / Tensor:layout()
Tensor:is_strided() / Tensor:is_distributed() / Tensor:is_non_overlapping_and_dense()
Tensor:fix() / Tensor:char() / Tensor:short() / Tensor:byte()
Tensor:mT() / Tensor:mH() / Tensor:pin_memory()
Tensor:spectrogram(...) / Tensor:mel_spectrogram(...) / Tensor:resample(...) / Tensor:griffin_lim(...)
Tensor:airy_ai() / Tensor:chebyshev_polynomial_t(n) / Tensor:legendre_polynomial_p(n)
Tensor:laguerre_polynomial_l(n) / Tensor:hermite_polynomial_h(n)
Tensor:chebyshev_polynomial_u/v/w(n) / Tensor:shifted_chebyshev_polynomial_t/u/v(n)
Tensor:modified_bessel_i0/i1() / Tensor:scaled_modified_bessel_k0/k1()
Tensor:expit() / Tensor:gammainc(other) / Tensor:gammaincc(other) / Tensor:gammaln() / Tensor:psi()
Tensor:arcsin() / Tensor:arccos() / Tensor:arctan() / Tensor:arctan2(other)
torch.asinh(t) / torch.acosh(t) / torch.atanh(t)
torch.arcsinh(t) / torch.arccosh(t) / torch.arctanh(t) / Tensor:arcsinh/arccosh/arctanh()
Tensor:hypot_(other)
torch.clip(t, min?, max?) / torch.fix(t) / torch.sgn(t) / Tensor:sgn()
torch.truediv(a, b) / Tensor:truediv(other)
Tensor:vdot(other) / Tensor:addmm_ / Tensor:addmv_ / Tensor:addbmm_ / Tensor:baddbmm_
Tensor:truediv_ / Tensor:matmul_ / Tensor:addr_ / Tensor:rsub_ / Tensor:rdiv_
Tensor:asinh() / Tensor:acosh() / Tensor:atanh()
torch.rsub(other, input, alpha?) / torch.radd(input, other) / torch.rmul(input, other) / torch.rdiv(input, other)
torch.logical_and_/logical_or_/logical_xor_/logical_not_(input, ...)
Tensor:shifted_chebyshev_polynomial_w(n)
Tensor:multiply(other) / Tensor:subtract(other) / Tensor:power(n) / Tensor:cbrt() / Tensor:floordiv(other)
Tensor:cov(correction?) / Tensor:corrcoef() / Tensor:cumulative_trapezoid(...) / Tensor:gradient(...)
torch.trapz(y, x?, opts?)  -- alias of torch.trapezoid
torch.multiply(a, b) / torch.subtract(a, b) / torch.power(a, n)
torch.cbrt(a) / torch.floordiv(a, b)
torch.tensorinv(A, ind?) / Tensor:tensorinv(ind?)
torch.bitwise_and/or/xor(a, b) / Tensor:bitwise_and/or/xor(other)
torch.im2col(t, kernel_size, ...) / torch.col2im(t, output_size, ...)
torch.getrf(A) / torch.getrs(b, LU, pivots, ...) / torch.eigvals(A)
torch.geqrf(A) / torch.orgqr(packed, tau) / torch.ormqr(packed, tau, other, left?, transpose?)
torch.solve_triangular(A, b, opts) / torch.ldl_solve(LD, pivots, b)
Tensor:geqrf() / Tensor:orgqr(tau) / Tensor:ormqr(tau, other, left?, transpose?)
torch.lu_factor(A) / torch.ldl_factor(A, hermitian?)
torch.cholesky_ex(A, opts?) / torch.inv_ex(A, opts?) / torch.solve_ex(A, b, opts?)
torch.lu_factor_ex(A, opts?) / torch.ldl_factor_ex(A, opts?)
torch.eigvalsh(A, uplo?) / torch.vdot(a, b) / torch.cond(A, p?)
torch.multi_dot(tensors) / torch.tensorsolve(A, b, dims?)
torch.bitwise_not(t) / Tensor:bitwise_not()
torch.bitwise_left_shift/right_shift(a, b) / Tensor:bitwise_left_shift/right_shift(other)
Tensor:bitwise_and_/or_/xor_/not_/left_shift_/right_shift_(other)
Tensor:searchsorted(sorted, right?) / Tensor:bucketize(boundaries, right?)
Tensor:scatter_reduce_ / Tensor:index_reduce_ / torch.scatter_reduce_ / torch.index_reduce_
torch.unsafe_split / torch.unsafe_chunk / torch.unsafe_split_with_sizes
Tensor:unsafe_split / Tensor:unsafe_chunk / Tensor:unsafe_split_with_sizes
torch.renorm(t, p, dim, maxnorm) / Tensor:renorm(p, dim, maxnorm)
torch.logdet(A) / Tensor:logdet() / Tensor:cond(p?) / Tensor:eigvals() / Tensor:symeig(eigenvectors?, upper?)
torch.cumulative_trapezoid(y, x?, dim?, initial?)
torch.gradient(y, spacing?, dim?, edge_order?)  -- N-D, scalar/coordinate spacing
torch.lapack.{gesv,getri,potri,potrf,syev,syevd} / torch.serialization.{save,load}
torch.testing.assert_close(a, b, rtol?, atol?) / torch.testing.assert_allclose
torch.utils.checkpoint.checkpoint(fn, ...)  -- pass-through in this backend
torch.betainc(a, b, x) / torch.betaincinv(a, b, p) / torch.betaln(a, b)
Tensor:betainc(b, x) / Tensor:betaincinv(b, p) / Tensor:betaln(b)
Tensor:multigammaln(p) / Tensor:zeta(other)
Tensor:dist(other, p?) / Tensor:cdist(other, p?) / Tensor:pdist(p?)
Tensor:pairwise_distance(other, p?, eps?) / Tensor:cosine_similarity(other, dim?, eps?)
Tensor:bilinear(other, weight, bias?) / Tensor:unflatten(dim, sizes)
Tensor:rot90(k?, dims?) / Tensor:movedim(src, dst) / Tensor:flipud() / Tensor:fliplr()
Tensor:rsub(other) / Tensor:rdiv(other) / Tensor:radd(other) / Tensor:rmul(other) / Tensor:softmin(dim?)
Tensor:fft(n?, dim?, norm?) / Tensor:rfft(...) / Tensor:ifft(...) / Tensor:irfft(...) / Tensor:fft2(...)
Tensor:fftn(...) / Tensor:ifftn(...) / Tensor:rfftn(...) / Tensor:irfftn(...) / Tensor:fftshift(dim?)
Tensor:hfft(...) / Tensor:ihfft(...) / Tensor:hfft2(...) / Tensor:ihfft2(...) / Tensor:hfftn(...) / Tensor:ihfftn(...)
Tensor:rfft2(...) / Tensor:irfft2(...) / Tensor:ifft2(...) / Tensor:ifftshift(dim?)
torch.view_as_complex(t) / Tensor:view_as_complex() / torch.angle(t) / Tensor:angle() / torch.polar(abs, angle)
torch.conj(t) / torch.conj_physical(t) / torch.resolve_conj(t) / torch.resolve_neg(t)
Tensor:conj_physical() / Tensor:resolve_conj() / Tensor:resolve_neg()
Tensor:logical_xor(other) / Tensor:addr(vec1, vec2, beta?, alpha?) / Tensor:isin(elements, ...)
Tensor:fold(output_size, kernel_size, ...) / Tensor:nelement() / Tensor:is_same_size(other)
Tensor:addbmm(batch1, batch2, beta?, alpha?) / Tensor:addmv(mat, vec, beta?, alpha?)
Tensor:chain_matmul(...) / Tensor:is_nonzero() / Tensor:triangular_solve(A, upper?, ...)
torch.special.betainc / betaincinv / betaln
torch.syev(A, uplo?) / torch.syevd(A, uplo?)
torch.lu_unpack(lu, pivots, opts?)
torch.linalg.lu_unpack(lu, pivots, opts?)  -- alias of torch.lu_unpack
torch.diagonal(a, offset?, dim1?, dim2?)
torch.tril(a, diagonal?) / torch.triu(a, diagonal?)
torch.trace(a) / torch.diag(a, diagonal?)
torch.diag_embed(a, diagonal?) / torch.diagflat(a, diagonal?)
torch.tril_indices(row, col, diagonal?, opts?)
torch.triu_indices(row, col, diagonal?, opts?)
torch.tensordot(a, b, dims?)
torch.vander(x, N?, increasing?)          -- 1-D, decreasing by default
torch.cross(a, b, dim?)                   -- default dim is the last dimension
torch.linalg.diagonal(a, offset?, dim1?, dim2?)  -- last two dims by default
torch.linalg.vander(x, N?)                -- any rank, increasing by default
torch.linalg.cross(a, b, dim?)            -- last dimension by default
torch.linalg.vecdot(x, y, dim?)           -- last dimension by default
torch.linalg.multi_dot({a, b, c, ...})    -- optimal chain product
torch.linalg.pinv(a, opts?)
torch.linalg.matrix_exp(a)
```

`torch.linalg.matmul`, `torch.linalg.mm`, `torch.linalg.mv`, and
`torch.linalg.outer` mirror `torch.matmul`/`Tensor:matmul`,
`torch.mm`/`Tensor:mm`, `torch.mv`/`Tensor:mv`, and
`torch.outer`/`Tensor:outer`. They keep broadcasting, dtype promotion, and
autograd, and each rejects a non-tensor operand with a Lua error.

`torch.inner(first, second)` contracts the last dimension. `torch.addmv`,
`torch.addbmm`, and `torch.addr` implement the corresponding BLAS-style
updates with optional `beta`/`alpha` scaling. `torch.bilinear(first, second,
weight, bias?)` evaluates the bilinear form for 2-D inputs and a 3-D weight.
All are differentiable and validate their shapes.

`torch.kron` / `Tensor:kron(other)` computes the Kronecker product with shapes
aligned from the right; missing leading dimensions count as 1 and each output
dimension is the product of the corresponding input dimensions. Scalars,
vectors, matrices, and higher-rank inputs are supported, and autograd flows
through the elementwise multiplication. `torch.cartesian_prod(t1, t2, ...)`
takes 1-D tensors and returns a `(total combinations, count)` tensor whose rows
enumerate the product with the first input varying slowest; an empty input
produces zero rows. It is differentiable through `repeat_interleave`, `tile`,
and `stack`.

`tensorinv` inverts a tensor with respect to `torch.tensordot`. Its first
`ind` dimensions (default 2) are grouped into `m` rows and the remaining
dimensions into `n` columns; the products must be equal, so the reshaped
`m x n` matrix is square and invertible. The result has the trailing
dimensions first and the grouped dimensions last:
`X:sizes() == A:sizes()[ind + 1:] + A:sizes()[:ind]`. In particular, a 2-D
matrix with `ind = 1` is an ordinary inverse. Only real float32/float64 inputs
are accepted, and autograd flows through the underlying inverse:

```lua
local a = torch.eye(12, {dtype = torch.float64}):reshape(3, 4, 2, 2, 3)
local inv = torch.linalg.tensorinv(a, 2)
print(inv:sizes())                    -- {2, 2, 3, 3, 4}
```

`tensorsolve` solves `torch.tensordot(A, X, X:dim()) = B`, returning `X`
with shape `A:sizes()[B:dim() + 1:]`. The first `B:dim()` dimensions of `A`
form the `m` equations and the remaining dimensions form the `n` unknowns;
the products must match. `dims` optionally moves the listed dimensions of `A`
to the end before grouping, which lets the contracted dimensions appear
anywhere in `A`. `B` may have any shape as long as it has `m` elements. Only
real float32/float64 inputs are accepted and both operands must share the
dtype; the solution is differentiable with respect to `A` and `B`:

```lua
local a = torch.eye(16, {dtype = torch.float64}):reshape(2, 2, 2, 2)
local b = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
local x = torch.linalg.tensorsolve(a, b)
print(x:sizes())                      -- {2, 2}
```

`householder_product` reconstructs the first `n` columns of a product of
Householder matrices from the compact representation used by LAPACK's `geqrf`:
a matrix `A` of shape `(*, m, n)` with `m >= n` and a `tau` tensor of shape
`(*, k)` with `k <= n`. The batch dimensions of `tau` must equal those of `A`,
the diagonal of `A` is ignored, and each reflector uses an implied leading
one. The result keeps the shape `(*, m, n)`. Only real float32/float64 inputs
are accepted and both operands must share the dtype. The operation is backed
by `at::linalg_householder_product`, so it is differentiable:

```lua
local a = torch.tensor({{9}, {3}, {4}}, {dtype = torch.float64})
local tau = torch.tensor({2 / 26}, {dtype = torch.float64})
print(torch.linalg.householder_product(a, tau):totable())
-- {{0.9230769230769231}, {-0.2307692307692308}, {-0.3076923076923077}}
```

`inv_ex` is the error-returning form of `inverse`. It returns the inverse
and an int32 `info` tensor whose entries are zero on success or positive when
the corresponding batch element is singular. Inputs may be batched square
matrices, `info` has the batch shape, and the inverse is still returned when
`info` is positive, matching PyTorch. Pass `{ check_errors = true }` to raise
on a singular matrix instead. Only float32/float64 are accepted; the inverse
is differentiable and the integer `info` stays detached:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local inverse, info = torch.linalg.inv_ex(a)
print(info:item())                    -- 0
print(a:matmul(inverse):allclose(torch.eye(2, {dtype = torch.float64})))
```

`cholesky_ex` is the error-returning form of `cholesky`. It returns the
factor and an int32 `info` tensor whose entries are zero on success or the
order of the first leading minor that is not positive-definite. Inputs may be
batched square matrices; `info` then has the batch shape. By default the
factor is returned even when `info` is positive, matching PyTorch. Pass
`{ upper = true }` for `A = U^T U` or `{ check_errors = true }` to raise on a
failed factorization instead. Only float32/float64 are accepted, the factor is
differentiable, and the integer `info` stays detached:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local l, info = torch.linalg.cholesky_ex(a)
print(info:item())                    -- 0
print(l:matmul(l:t()):allclose(a))    -- true
```

`cholesky_inverse` recovers the inverse of a real symmetric
positive-definite matrix from its Cholesky factor. Pass the lower factor `L`
from `A = L L^T` by default, or the upper factor `U` with `upper = true` for
`A = U^T U`. Square and batched float32/float64 factors are supported, the
result has the same shape as the factor, and the inverse is differentiable:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local inverse = torch.linalg.cholesky_inverse(a:cholesky())
print(inverse:allclose(a:inverse()))  -- true
```

`torch.cholesky_inverse(a, upper?)` is the top-level alias. Only float32 and
float64 are accepted; sub-2-D, non-square, half, integer, and bool inputs are
rejected by the Lua layer.

`cholesky_solve` solves `A X = B` from a Cholesky factor of `A`. The method is
called on the right-hand side `B`: `B:cholesky_solve(L)` uses the lower factor
of `A = L L^T`, while `B:cholesky_solve(U, true)` uses the upper factor of
`A = U^T U`. `B` has shape `(*, n, k)`, so a single right-hand side is a
column matrix, and its batch dimensions may broadcast over the factor. Both
operands must share float32/float64 dtype, and the solution is differentiable:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local b = torch.tensor({{1}, {2}}, {dtype = torch.float64})
local x = torch.cholesky_solve(b, a:cholesky())
print(x:allclose(a:solve(b)))         -- true
```

`torch.cholesky_solve(b, factor, upper?)` is the top-level alias. CPU LAPACK
has no half-precision kernel, so float16, integer, and bool right-hand sides
or factors are rejected.

`eigh` computes the eigenvalues and eigenvectors of real symmetric matrices
or batches of symmetric matrices. It reads the lower triangle by default;
pass `"U"` (or `"u"`) to read the upper triangle instead. The first result
holds the eigenvalues in ascending order with shape `(*, n)`, and the second
holds orthonormal eigenvectors as columns with shape `(*, n, n)`, so
`V @ diag(w) @ V^T == A`. `eigvalsh` returns only the ascending eigenvalues,
using a path that does not materialize the eigenvectors:

```lua
local a = torch.tensor({{2, 1}, {1, 3}}, {dtype = torch.float64})
local w, v = torch.linalg.eigh(a)
print(w:totable())                   -- {1.3819660112501, 3.6180339887499}
print(torch.linalg.eigvalsh(a):totable())  -- same values
```

Both forms accept batched and empty square matrices, require float32 or
float64, and support autograd through the eigenvalues and eigenvectors.
`UPLO` must be `"L"` or `"U"` (case-insensitive); other values, non-square
inputs, and sub-2-D tensors are rejected by the Lua layer.

`svdvals` returns only the singular values of a matrix or a batch of
matrices, in descending order, with shape `(*, min(m, n))`. It is equivalent
to the `S` returned by `svd(false)` but avoids materializing `U` and `Vh`.
CPU LAPACK only provides the real float32/float64 path, so float16, integer,
and bool inputs are rejected; singular values are differentiable with respect
to the input:

```lua
local a = torch.tensor({{1, 2}, {3, 4}, {5, 6}}, {dtype = torch.float64})
print(torch.linalg.svdvals(a):sizes())  -- {2}
```

`slogdet` computes the signed log-determinant without forming the determinant,
so it stays finite for very large or small magnitudes. `sign` is `-1`, `0`, or
`1`; `logabsdet` is real. For a square matrix `exp(logabsdet) * sign == det`,
and gradients flow through `logabsdet` as `A^{-T}`. Batched inputs return
`sign` and `logabsdet` with the batch dimensions; square matrices are required.

`solve` solves `A X = B` by default. Pass `{ left = false }` to solve
`X A = B`: the right-hand side must then have at least two dimensions with
shape `(*, k, n)`, and the result has the same shape. The right solve is
computed through a transposed left solve, so it stays differentiable with
respect to both the matrix and the right-hand side. Vector right-hand sides are
accepted only for left solves:

```lua
local a = torch.tensor({{2, 0}, {1, 3}}, {dtype = torch.float64})
local b = torch.tensor({{2, 4}}, {dtype = torch.float64})
print(a:solve(b, { left = false }):totable())   -- {{0.3333, 1.3333}}
print(torch.linalg.solve(a, b, { left = false }):allclose(
  a:solve(b, { left = false })))
```

`solve_ex` is the error-reporting form of `solve`. It returns the solution and
an int32 `info` tensor whose entries are zero on success or positive when the
corresponding batch element is singular. `left` defaults to true (`A X = B`)
and false solves `X A = B`; `check_errors` defaults to false, so a singular
system is solved and reported through `info` instead of raising. A 1-D
right-hand side is accepted for a left solve; otherwise `B` has shape
`(*, n, k)` for a left solve and `(*, k, n)` for a right solve. Batch
dimensions broadcast, both operands must share float32/float64 dtype, and the
solution is differentiable:

```lua
local a = torch.tensor({{4, 3}, {2, 1}}, {dtype = torch.float64})
local b = torch.tensor({{1}, {2}}, {dtype = torch.float64})
local x, info = torch.linalg.solve_ex(a, b)
print(info:item(), x:totable())       -- 0, {{2.5}, {-3}}
```

`solve_triangular` solves `A X = B` when `left` is true (the default) and
`X A = B` when it is false, assuming `A` is triangular. It requires an options
table with `upper` set to a boolean, so a lower/upper mix-up cannot silently
produce a wrong answer; `left` defaults to true and `unitriangular` defaults to
false, in which case the stored diagonal is treated as ones. For a left solve,
`B` may be 1-D of length `n` or have shape `(*, n, k)`; for a right solve it
must be at least 2-D with shape `(*, k, n)`. Batch dimensions broadcast. Only
float32 and float64 are accepted because CPU LAPACK has no half-precision
triangular solve, and both operands must share the dtype. The solution is
differentiable with respect to both `A` and `B`, and gradients with respect to
the unused triangle are zero.

```lua
local a = torch.tensor({{2, 0}, {1, 3}}, {dtype = torch.float64})
local b = torch.tensor({2, 4}, {dtype = torch.float64})
print(a:solve_triangular(b, {upper = false}):totable())  -- {1, 1}
```

`lu` computes a pivoted LU factorization `A = P L U` with partial pivoting.
For an input of shape `(*, m, n)`, it returns `P` of shape `(*, m, m)`, `L`
of shape `(*, m, k)`, and `U` of shape `(*, k, n)`, where `k = min(m, n)`.
`P` is a permutation matrix and is detached from autograd; `L` is unit lower
triangular, `U` is upper triangular, and both are differentiable. Square,
rectangular, and batched matrices are supported. Only float32 and float64 are
accepted, because CPU LAPACK does not implement other dtypes, and the
unpivoted variant is not exposed:

```lua
local a = torch.tensor({{0, 1}, {1, 0}}, {dtype = torch.float64})
local p, l, u = a:lu()
print(p:matmul(l):matmul(u):totable())  -- {{0, 1}, {1, 0}}
```

`lu_factor` returns the compact factorization `(LU, pivots)` used by
`lu_solve`. `LU` has the same shape as `A`: `U` occupies the diagonal and
upper triangle, and the strict lower triangle stores the multipliers of `L`.
`pivots` is an int32 tensor of 1-based row interchanges with shape
`(*, min(m, n))` for an input of shape `(*, m, n)`. Singular matrices raise
instead of returning a factorization that would divide by zero later.
Rectangular and batched inputs are supported, but `lu_solve` requires a
square factor.

`lu_factor_ex` is the error-reporting form of `lu_factor`. It returns
`(LU, pivots, info)` with the same packed factor and int32 1-based pivots,
plus an int32 `info` tensor whose entries are zero on success or positive when
the corresponding batch element is singular. `pivot` defaults to true and
`check_errors` defaults to false, matching PyTorch: a singular factorization is
returned by default, and `{ check_errors = true }` raises instead. The CPU
LAPACK path has no unpivoted kernel, so `{ pivot = false }` is rejected
explicitly. Square, rectangular, batched, and empty float32/float64 inputs are
accepted, and the factor is differentiable:

```lua
local a = torch.tensor({{4, 3}, {2, 1}}, {dtype = torch.float64})
local lu, pivots, info = torch.linalg.lu_factor_ex(a)
print(info:item())                    -- 0
print(lu:lu_solve(pivots, torch.tensor({{1}, {2}},
  {dtype = torch.float64})):totable())  -- {{2.5}, {-3}}
```

`lu_solve` solves `A X = B` from the `(LU, pivots)` pair. `left = false`
solves `X A = B`, and `adjoint = true` solves `A^T X = B` (the real-valued
transpose). `B` must be at least 2-D: for a left solve it has shape
`(*, n, k)` with `n` equal to the factor size, and for a right solve its
last dimension must equal the factor size. A single right-hand side is a
column matrix. The pivot batch shape must match the factor exactly, while
`B`'s batch dimensions may broadcast. `LU` and `B` must share the
float32/float64 dtype. The solution is differentiable with respect to `LU`
and `B`; the integer pivots stay detached.

```lua
local a = torch.tensor({{4, 3}, {2, 1}}, {dtype = torch.float64})
local lu, pivots = a:lu_factor()
local b = torch.tensor({{1}, {2}}, {dtype = torch.float64})
print(lu:lu_solve(pivots, b):totable())  -- {{2.5}, {-3}}
```

`lu_unpack` turns the compact `(LU, pivots)` pair back into `P`, `L`, and
`U` with `A = P L U`. It accepts the same square, rectangular, batched, and
empty factors as `lu_factor`; `P` has shape `(*, m, m)`, `L` has shape
`(*, m, k)`, and `U` has shape `(*, k, n)` for an input of shape `(*, m, n)`.
The integer pivots are validated as 1-based row indices, and `P` stays
detached. `L` and `U` are built with differentiable tensor arithmetic, so
gradients flow through the packed factor. `opts.unpack_data = false` returns
empty `L`/`U`, and `opts.unpack_pivots = false` returns an empty `P`.
`torch.linalg.lu_unpack` is an alias of `torch.lu_unpack`:

```lua
local a = torch.tensor({{4, 3}, {2, 1}}, {dtype = torch.float64})
local lu, pivots = a:lu_factor()
local p, l, u = torch.lu_unpack(lu, pivots)
print(p:matmul(l):matmul(u):totable())   -- {{4, 3}, {2, 1}}
```

`ldl_factor` computes a compact LDL^T factorization of a real symmetric matrix
or a batch of symmetric matrices. It returns `LD`, which has the same shape as
`A`, and int32 1-based `pivots` with shape `(*, n)`. Following LAPACK's
`sytrf`, the strict lower triangle of `LD` stores the unit lower-triangular
multipliers and the diagonal stores the 1x1 and 2x2 diagonal blocks of `D`.
For a factorization with only 1x1 pivots, `LD` encodes `A = L D L^T`. A
singular matrix raises; use `ldl_factor_ex` to report failure through `info`
instead. The CPU path accepts float32/float64 only, supports batches and empty
matrices, and has no implemented derivative for the factorization:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local ld, pivots = torch.linalg.ldl_factor(a)
print(ld:totable())     -- {{4, 0}, {0.5, 2}}
print(pivots:totable()) -- {1, 2}
```

`ldl_factor_ex` is the error-reporting form of `ldl_factor`. It returns
`(LD, pivots, info)` where the int32 `info` tensor is zero on success and
positive when the corresponding batch element is singular. `hermitian`
defaults to false and `check_errors` defaults to false, so a singular matrix
is returned with a positive `info` instead of raising; pass
`{ check_errors = true }` to raise. The `LD` and `pivots` outputs match
`ldl_factor` for nonsingular inputs, and batches and empty matrices are
supported:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local ld, pivots, info = torch.linalg.ldl_factor_ex(a)
print(info:item())                    -- 0
```

`ldl_solve` solves `A X = B` from the `(LD, pivots)` pair produced by
`ldl_factor` or `ldl_factor_ex`. `B` has shape `(*, n, k)`, so a single
right-hand side is a column matrix, and its batch dimensions may broadcast
over the factor. The pivots must be int32 and match the factor's batch shape
and length, `LD` must be a square float32/float64 matrix or batch, and both
operands must share the dtype. For real inputs `hermitian` has no effect. The
CPU path does not implement a derivative for this solve:

```lua
local a = torch.tensor({{4, 2}, {2, 3}}, {dtype = torch.float64})
local ld, pivots = torch.linalg.ldl_factor(a)
local b = torch.tensor({{1}, {2}}, {dtype = torch.float64})
print(torch.linalg.ldl_solve(ld, pivots, b):totable())  -- {{-0.125}, {0.75}}
```

`pinv` computes the Moore-Penrose pseudoinverse through ATen's SVD-based
`linalg_pinv`. Unlike `inverse`, it accepts rectangular, rank-deficient,
batched, and empty matrices: for an input of shape `(*, m, n)` the result has
shape `(*, n, m)` and satisfies the four Moore-Penrose identities. Singular
values at or below `max(atol, sigma_1 * rtol)` are treated as zero, where
`sigma_1` is the largest singular value. When `rtol` is omitted it defaults to
`max(m, n) * eps`; supplying a positive `atol` without `rtol` sets `rtol` to
zero, matching PyTorch:

```lua
local a = torch.tensor({{1, 2}, {3, 4}, {5, 7}}, {dtype = torch.float64})
print(a:pinv():sizes())                  -- {2, 3}
print(a:pinv({rtol = 1e-6}):sizes())     -- {2, 3}
```

Only real float32/float64 inputs are accepted because the CPU LAPACK SVD path
has no half-precision kernel; float16,
integer, and bool inputs are rejected with Lua errors. `atol` and `rtol` must
be non-negative numbers. The pseudoinverse is differentiable with respect to
the input, but its derivative diverges at repeated singular values, so
gradients near a rank change can be ill-conditioned.

`matrix_exp` computes the matrix exponential through ATen's scaling-and-squaring
implementation. Unlike an elementwise `exp`, it solves the matrix ODE and
satisfies `exp(A) exp(-A) = I` and `det(exp(A)) = exp(tr A)`. An input of
shape `(*, n, n)` returns the same shape, including empty matrices, and the
result is differentiable with respect to the input:

```lua
local a = torch.tensor({{0, 1}, {0, 0}}, {dtype = torch.float64})
print(a:matrix_exp():totable())          -- {{1, 1}, {0, 1}}
```

Only real float32/float64 inputs are accepted. float16, integer, and bool
inputs are rejected with Lua errors: ATen's CPU half kernel is not numerically
reliable for this operation (small inputs can return NaN or large negative
values), so luatorch does not expose it.

`lstsq` minimizes `||A x - b||` and returns four values: `solution`,
`residuals`, `rank`, and `singular_values`. For a matrix `A` of shape
`(*, m, n)`, `b` may be `(*, m)` (a vector of right-hand sides) or
`(*, m, k)`; the solution is then `(*, n)` or `(*, n, k)`. `residuals` holds
the per-column sum of squared residuals (`(*, k)`), `rank` is an int64 tensor
of shape `(*)`, and `singular_values` has shape `(*, min(m, n))`; the last
three are empty when the chosen driver does not compute them. Options:

```lua
local x, residuals, rank, singular = a:lstsq(b, {
  driver = "gelsd",   -- "gels", "gelsy" (ATen CPU default), "gelsd", "gelss"
  rcond = 1e-10,      -- singular values below rcond * largest are treated as 0
})
```

`"gels"` assumes full rank and returns empty `rank`/`singular_values`;
`"gelsy"` returns empty `singular_values` and empty residuals. Residuals are
also empty for underdetermined or rank-deficient systems. `rcond` must be
non-negative when supplied; it is honored by `gelsy`, `gelsd`, and `gelss`,
and `rcond = 0` uses machine precision. The solution is differentiable. CPU
LAPACK only accepts float32 and float64, so cast float16 inputs first.

`matrix_power` raises a square matrix to an integer power with binary
exponentiation and supports batches of square matrices. Non-negative
exponents accept floating and integer dtypes; negative exponents call
`inverse`, so they require a floating-point tensor. `n = 0` returns a fresh
identity, and `n = 1` returns a clone rather than aliasing the input. The
result is differentiable for floating-point inputs, including negative
exponents. Float16 works for non-negative exponents through `matmul`; negative
powers follow the usual CPU LAPACK float32/float64 restriction.

`diagonal` extracts a diagonal from any two dimensions. The selected diagonal
is appended as the last output dimension, while all other dimensions keep
their order; `offset` is positive above the main diagonal and negative below
it. `torch.diagonal` and `Tensor:diagonal` default to dimensions 1 and 2,
whereas `torch.linalg.diagonal` defaults to the last two dimensions. Integer
and floating dtypes are accepted, but bool is rejected.
The result is differentiable with respect to the selected entries:

```lua
local a = torch.tensor({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
  {dtype = torch.float64})
print(a:diagonal(1):totable())      -- {2, 6}
print(a:diagonal(-1):totable())     -- {4, 8}
```

`tril` and `triu` return the lower or upper triangular part of a matrix or
batch of matrices, zeroing the opposite half. `diagonal` defaults to `0` (the
main diagonal), is positive above it and negative below it. The mask broadcasts
over batch dimensions, every dtype is accepted (integer and bool entries are
zeroed with the dtype's zero), and the result is differentiable with zero
gradient in the zeroed half. Inputs must have at least two dimensions:

```lua
local a = torch.tensor({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
  {dtype = torch.float64})
print(a:tril())       -- [[1, 0, 0], [4, 5, 0], [7, 8, 9]]
print(a:triu(1))      -- [[0, 2, 3], [0, 0, 6], [0, 0, 0]]
print(torch.tril(a):allclose(a:tril()))
```

`trace` sums the main diagonal of a 2-D matrix and returns a 0-dim tensor. It
is differentiable and accepts integer and floating dtypes:

```lua
print(torch.tensor({{1, 2}, {3, 4}}):trace():item())   -- 5
```

`diag` mirrors `torch.diag`. For a 2-D input it extracts a diagonal and returns
a 1-D tensor; for a 1-D input it builds a square matrix with the vector on the
requested diagonal, padding with zeros. The `diagonal` argument uses the same
0-based convention as `tril`/`triu`, and both directions are differentiable.
One-dimensional construction accepts every dtype, including bool; two-
dimensional extraction follows `diagonal` and accepts integer and floating
dtypes:

```lua
local v = torch.tensor({1, 2, 3}, {dtype = torch.float64})
print(v:diag(1))      -- a 4x4 matrix with 1, 2, 3 above the main diagonal
print(v:diag():trace():item())  -- 6
```

`diag_embed` is the batched construction form: for an input of shape `(*, n)`
it returns `(*, size, size)` with `size = n + |offset|`, placing each vector on
the requested diagonal and padding with zeros. The offset is 0-based and the
leading dimensions are treated as batch dimensions; 1-D, 2-D, empty, integer,
and bool inputs are supported, and the result is differentiable. Only the last
two output dimensions are used:

```lua
local batch = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
print(batch:diag_embed())    -- two 2x2 diagonal matrices
print(torch.diag_embed(batch, -1):sizes())  -- {2, 3, 3}
```

`torch.diagflat(a, diagonal?)` flattens its input and builds a 2-D diagonal
matrix from the resulting vector, so `torch.diagflat(batch)` produces one
4x4 matrix for a 2x2 input.

`tril_indices(row, col, diagonal?, opts?)` and
`triu_indices(row, col, diagonal?, opts?)` return the coordinates of the
selected triangle as a `2 x N` integer tensor in row-major order. Coordinates
are **1-based**, matching the rest of the Lua surface (PyTorch returns
0-based coordinates). The offset defaults to 0, and `opts.dtype` selects the
output dtype (default `int64`; `opts.device` must be `"cpu"`):

```lua
print(torch.tril_indices(3, 3):totable())
-- {{1, 2, 2, 3, 3, 3}, {1, 1, 2, 1, 2, 3}}
print(torch.triu_indices(3, 3, 1):totable())
-- {{1, 1, 2}, {2, 3, 3}}
```

`vander` builds a Vandermonde matrix. `torch.linalg.vander(x, N?)` accepts any
rank, uses `N = x:size(-1)` by default, and appends the powers
`x^0 .. x^(N-1)` (increasing order). `torch.vander(x, N?, increasing?)`
requires a 1-D tensor and defaults to the historical decreasing order. Both
forms preserve autograd through the powers. `N` must be a non-negative
integer; `N = 0` returns an empty last dimension.

`cross` computes the cross product of two real 3-vectors along `dim`, which
defaults to the last dimension. The inputs must have the same rank, the same
dtype, and length 3 along `dim`; their other dimensions broadcast. Integer and
floating dtypes are supported, bool is rejected, and autograd flows to both
inputs. `torch.cross` and `torch.linalg.cross` are aliases.

`vecdot` computes the dot product of two batches of vectors along `dim`.
The reduction dimension is resolved against the broadcast rank, so the inputs
follow ordinary NumPy broadcasting before the elementwise product is summed;
the result has the broadcast shape with `dim` removed. Inputs must share one
float16/float32/float64 dtype; integer and bool inputs are rejected. The
operation is built from `mul` and `sum`, so autograd flows to both inputs:

```lua
local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
local y = torch.tensor({{5, 6}, {7, 8}}, {dtype = torch.float64})
print(torch.linalg.vecdot(x, y):totable())   -- {17, 53}
print(x:vecdot(y, 1):totable())              -- {23, 34}
```

`torch.linalg.matrix_norm(a, ord?, dim1?, dim2?, keepdim?)` supports the
matrix orders `"fro"`, `"nuc"`, `1`, `-1`, `2`, `-2`, `math.huge`, and
`-math.huge`, with `"fro"` as the default. Unlike the older 2-D-only form it
accepts batched inputs, reduces any dimension pair (`dim1`/`dim2` default to
the last two dimensions), and keeps the reduced dimensions as size one when
`keepdim` is true. The `2`, `-2`, and `"nuc"` orders use the SVD path and
therefore require float32/float64; the other orders use reductions and accept
float16 as well. For a plain 2-D input with the default dimensions and no
`keepdim`, the historical Lua-number result is preserved:

```lua
local a = torch.tensor({{{1, 2}, {3, 4}}, {{2, 0}, {0, 1}}},
  {dtype = torch.float64})
print(torch.linalg.matrix_norm(a, "fro"):totable())  -- {5.477, 2.236}
print(torch.linalg.matrix_norm(a, "nuc"):totable())  -- {5.831, 3}
local b = torch.arange(1, 25, 1, {dtype = torch.float64}):reshape(2, 3, 4)
print(torch.linalg.matrix_norm(b, 1, 1, 3, true):sizes())  -- {1, 3, 1}
```

`torch.linalg.norm(a, ord?, dim?, keepdim?)` is the umbrella dispatcher that
matches PyTorch's deprecated `linalg.norm` behavior. With no `dim` and no
`ord` it computes the flattened 2-norm (Frobenius for matrices). With no
`dim` but an explicit `ord`, the input must be 1-D or 2-D: 1-D uses a vector
norm and 2-D uses a matrix norm. An integer `dim` always selects a vector
norm, while a one- or two-element table selects a vector or matrix norm over
those dimensions. The vector orders `0`, positive and negative finite
numbers, `math.huge`, and `-math.huge` are supported; matrix orders are those
of `matrix_norm`. The result is a tensor, and `keepdim` keeps every reduced
dimension as size one (including a fully flattened norm):

```lua
local a = torch.arange(1, 7, 1, {dtype = torch.float64}):reshape(2, 3)
print(torch.linalg.norm(a):item())                 -- 9.5393920141695
print(torch.linalg.norm(a, 2):item())              -- spectral norm
print(torch.linalg.norm(a, 1, {1, 2}):item())      -- matrix 1-norm, 9
print(torch.linalg.norm(a, nil, 1):totable())      -- column 2-norms
print(torch.linalg.norm(a, "fro", {1, 2}, true):sizes())  -- {1, 1}
```

`torch.linalg.cond(a, p?)` computes the condition number of a matrix or batch
of matrices. The spectral orders `2` and `-2` use the largest and smallest
singular values and accept rectangular inputs; every other order multiplies a
matrix norm by the same norm of the inverse, so square matrices are required.
Supported orders are `2` (the default), `-2` (smallest/largest singular
value), `1`, `-1`, `math.huge`, `-math.huge`, `"fro"`, and `"nuc"`
(case-insensitive). A plain 2-D input keeps the historical Lua-number result,
while batches return a tensor with the batch shape. Only float32 and float64
are accepted:

```lua
local a = torch.tensor({{{2, 0}, {0, 1}}, {{1, 0}, {0, 1}}},
  {dtype = torch.float64})
print(torch.linalg.cond(a, 2):totable())    -- {2, 1}
print(torch.linalg.cond(a, -2):totable())   -- {0.5, 1}
print(torch.linalg.cond(a, "nuc"):totable()) -- {4.5, 4}
```

`torch.linalg.matrix_rank(a, tol?, hermitian?)` returns the numerical rank of
a matrix or batch of matrices. The default tolerance is
`max(m, n) * eps(dtype) * largest singular value`; a numeric `tol` is used as
an absolute cutoff, so singular values strictly greater than `tol` count.
Alternatively pass an options table:
`torch.linalg.matrix_rank(a, { tol = t, rtol = r, hermitian = h })`. `rtol`
uses the relative cutoff `rtol * largest`; supplying both `tol` and `rtol` is
an error. `hermitian = true` requires square input and uses the absolute
eigenvalues of the real symmetric matrix instead of its singular values. A
plain 2-D input still returns the historical Lua number, while batched inputs
return an `int64` tensor with the batch shape. Only float32 and float64 are
accepted, matching the SVD and symmetric-eigenvalue CPU paths:

```lua
local a = torch.tensor({{{1, 0}, {0, 1}}, {{1, 1}, {1, 1}}},
  {dtype = torch.float64})
print(torch.linalg.matrix_rank(a):totable())          -- {2, 1}
print(torch.linalg.matrix_rank(a, 1e-12, true):totable())  -- {2, 1}
print(torch.linalg.matrix_rank(a, { rtol = 1e-6 }):totable())  -- {2, 1}
```

`torch.linalg.multi_dot({a, b, ...})` multiplies two or more matrices with a
dynamic-programming parenthesization that minimizes scalar multiplications.
The first and last operands may be 1-D vectors (treated as a row and column
respectively); all middle operands must be 2-D, and batched inputs are not
supported. All operands must share a float16/float32/float64 dtype. The result
is the mathematically identical chain product, and autograd flows through every
`matmul`:

```lua
local a = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
local b = torch.tensor({{5, 6}, {7, 8}}, {dtype = torch.float64})
print(torch.linalg.multi_dot({a, b}):totable())  -- {{19, 22}, {43, 50}}
```

`torch.tensordot(a, b, dims?)` contracts tensor dimensions. An integer `dims`
(default 2) contracts the last `dims` dimensions of `a` with the first `dims`
of `b`; a `{a_dims, b_dims}` pair selects arbitrary (including negative)
dimensions. The paired dimensions must have equal sizes, both operands must
share one dtype, and the free dimensions appear in the result in input order:
`a`'s free dimensions followed by `b`'s. The contraction is a
permute/reshape/matmul, so autograd flows to both operands:

```lua
local a = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
local b = torch.tensor({{5, 6}, {7, 8}}, {dtype = torch.float64})
print(torch.tensordot(a, b, 1):totable())   -- {{19, 22}, {43, 50}}
print(torch.tensordot(a, b, 0):sizes())     -- {2, 2, 2, 2} (outer product)
```

### Einstein summation

`torch.einsum(equation, ...)` computes arbitrary products and reductions:

```lua
torch.einsum("ij,jk->ik", a, b)             -- matrix multiply
torch.einsum("ij,jk", a, b)                 -- implicit output
torch.einsum("...ij,...jk->...ik", a, b)    -- batched matmul
torch.einsum("ij->ji", a)                   -- transpose
torch.einsum("ii->i", a)                    -- diagonal
torch.einsum("ij->", a)                     -- sum every element
torch.einsum("i,->i", v, scalar)            -- scalar operand
```

Subscripts are ASCII letters; `...` broadcasts batch dimensions; whitespace is
ignored. Empty subscripts denote 0-dim operands, so `",->"` multiplies two
scalars and a label repeated within one operand takes its diagonal (`"ii->i"`,
`"...ii->..."`). An output may contain `...` even when no input does; it then
covers zero dimensions. The Lua layer validates the equation grammar, operand
count, ellipsis placement, and output labels before calling ATen. Rank and
shape mismatches are reported by ATen, and gradients flow through einsum like
any composite operation. An implicit output (no `->`) keeps labels that appear
exactly once across the inputs, sorted alphabetically, and sums over labels
that repeat -- matching PyTorch.

All operands must share exactly one dtype; mixed dtypes are rejected instead of
implicitly promoted, matching PyTorch's einsum. Boolean operands are rejected
because ATen has no boolean einsum kernels -- cast them to an integer or
floating dtype first.

## Neural-network primitives

These back `torch.nn`; they are also useful when writing custom layers.

```lua
t:softmax(dim?)        t:log_softmax(dim?)     -- any dim; fused via layout move
t:uniform_(low?, high?)                       -- random in-place init
t:normal_(mean?, std?)      t:exponential_(lambda?)
t:bernoulli_(p?)            t:multinomial(n, replacement?)  -- 1-based samples

torch.softmax(t, dim)  torch.log_softmax(t, dim)
torch.conv2d(input, weight, bias, stride?, padding?, dilation?, groups?)
torch.max_pool2d(input, kernel, stride?, padding?, dilation?, ceil_mode?)
torch.avg_pool2d(input, kernel, stride?, padding?, ceil_mode?, count_include_pad?)
torch.embedding(weight, indices)                -- 1-based indices
torch.layer_norm(input, normalized_shape, weight?, bias?, eps?)
torch.cross_entropy(input, target, reduction?)  -- targets are 1-based
torch.cross_entropy(input, target, { weight = w, ignore_index = i,
  label_smoothing = s })                         -- Lua option path
torch.nll_loss(log_probs, target, reduction?)
torch.binary_cross_entropy_with_logits(input, target, reduction?)
torch.nn.functional.scaled_dot_product_attention(q, k, v, {
  attn_mask = m,        -- boolean (true = disallowed) or additive float
  dropout_p = 0,
  is_causal = false,    -- top-left aligned, excludes attn_mask
  scale = nil,          -- default 1 / sqrt(E)
})
torch.nn.MultiheadAttention(embed_dim, num_heads, opts?)  -- (L, N, E) or batch_first
torch.uniform_(t, low, high)
```

`reduction` is `"none"`, `"mean"` (default) or `"sum"`.

## Data loading

`DataLoader` options, iterator lifecycle, worker semantics, and limits are
documented in [docs/data.md](data.md).

```lua
local data = require("torch.utils.data")   -- or torch.utils.data

local dataset = data.TensorDataset(inputs, labels)  -- 1-based get()
local train_set, val_set = data.random_split(dataset, {800, 200}, {seed = 7})
local loader = data.DataLoader(train_set, {
  batch_size = 64,
  shuffle = true,
  drop_last = false,
  num_workers = 2,      -- cooperative coroutine workers (default 0)
  prefetch = 4,         -- batches prepared ahead (default 2*num_workers, or 0)
  seed = 42,            -- optional deterministic shuffle
  sampler = nil,        -- optional sampler; conflicts with shuffle/batch_size
  batch_sampler = nil,  -- optional batch-yielding sampler; conflicts with the above
  collate_fn = nil,     -- optional function(batch) -> anything
})
for batch_inputs, batch_labels in loader:iter() do
  -- ...
end
```

Custom datasets implement `size()` and `get(index)`; an optional `batch(indices)`
can return a whole batch at once. The dataset contract is unchanged by workers
and prefetch.

Datasets, samplers and batching:

```lua
data.Subset(dataset, indices)                -- 1-based view, duplicates allowed
data.random_split(dataset, lengths, { seed = s })  -- array of Subset views

data.SequentialSampler(dataset)              -- 1 .. size, every epoch
data.RandomSampler(dataset, { seed = s })    -- one permutation per epoch
data.SubsetRandomSampler(indices, { seed = s })
data.WeightedRandomSampler(weights, num_samples, { replacement = true, seed = s })
data.BatchSampler(sampler, batch_size, drop_last)  -- yields index lists
sampler:sample()                             -- one epoch, as 1-based indices
batch_sampler:num_batches()                  -- batches per epoch
```

`sampler` and `batch_sampler` take any object exposing `sample()` or a plain
function. Setting `sampler` together with `shuffle`, and setting `batch_sampler`
together with `batch_size`, `drop_last`, `shuffle` or `sampler`, raises an
error. Without `collate_fn`, samples are stacked along a new first dimension
(each sample may be one tensor, a table of tensors, or a table of nesting of
those); `loader:num_batches()` reports batches per epoch, also for a
`batch_sampler`.

`loader:iter()` returns a callable iterator. It is exhausted with `nil`, closes
its workers at the end of the epoch, and can be closed early with
`iterator:close()` (or `loader:close()` for every live iterator). Iterators that
are abandoned without closing are finalized by garbage collection.

### Worker and prefetch model

`num_workers` creates Lua coroutine workers in the current Lua state. These are
**cooperative, not OS threads or processes**: only one Lua coroutine runs at a
time, and a worker is resumed only while the loader is preparing batches. A
worker yields one complete batch per resume, so dataset access remains
single-threaded and needs no locking. This avoids thread/process start-up,
copied Lua states, and IPC, but it also means workers cannot run in parallel
with each other or with training math. In particular, a long-running ATen call
does not yield to Lua, so it does not overlap with prefetching work.

`prefetch` bounds how many batches may be prepared ahead of the batch currently
being consumed. The queue holds at most `prefetch + 1` batches; `0` computes each
batch only when requested. Workers and prefetch change neither the shuffle nor
the batch order: batches are always delivered in the same deterministic order
for a given seed and dataset size.

Without `seed`, shuffling uses the global `torch` RNG (`torch.manual_seed`).
With `seed`, the loader uses a private deterministic PRNG, does not consume the
global RNG, and gives a different order each epoch while replaying exactly from
the seed. Worker failures are re-raised
on the batch that failed, with worker context, and close the iterator. See
[docs/nn.md](nn.md#data-loading) for datasets, modules, losses and optimizers.

## Shape manipulation

```lua
t:reshape(2, 3)         t:reshape({2, 3})      t:reshape(-1)
t:view(2, 3)
t:transpose(dim1, dim2)
t:t()
t:permute(dim1, dim2, ...)
t:squeeze(dim?)         -- no dim: remove all size-1 dims
t:squeeze_(dim?)        -- in-place, returns self
t:unsqueeze(dim)
t:unsqueeze_(dim)       -- in-place, returns self
t:flatten(start_dim?, end_dim?)
t:expand(sizes...)
t:roll(shifts, dims?)           -- circular shift; no dims flattens first
t:tile(reps)                    -- repeat each dimension by reps
t["repeat"](sizes...)           -- PyTorch repeat; also t:repeat_(sizes...)
t:repeat_interleave(repeats, dim?) -- repeat elements or slices
t:split(size_or_sections, dim?)   -- fixed-size or explicit sections
t:chunk(chunks, dim?)             -- at most `chunks` roughly equal parts
t:unbind(dim?)                    -- slices with one dimension removed
t:hsplit(sections)               -- PyTorch split along dim 2 (1 for 1-D)
t:vsplit(sections)               -- split along dim 1
t:dsplit(sections)               -- split along dim 3
t:msort()                        -- sort a 2-D tensor along dim 1
t:broadcast_to(shape)            -- alias of expand with a shape table
t:expand_as(other)               -- alias of expand(other:sizes())
t:view_as(other)                 -- view with other's shape
t:unfold(dim, size, step)        -- sliding window; appends the window size
t:as_strided(sizes, strides, storage_offset?)  -- raw strided view, unchecked
t:swapaxes(dim1, dim2)            -- transpose two dimensions
t:moveaxis(source, destination)   -- move one or more dimensions
torch.atleast_1d(...) / torch.atleast_2d(...) / torch.atleast_3d(...)
torch.hstack({...}) / torch.vstack({...}) / torch.dstack({...})
torch.column_stack({...}) / torch.row_stack({...})
torch.cat({t1, t2}, dim?)      -- default dim = 1
torch.stack({t1, t2}, dim?)    -- default dim = 1
torch.broadcast_shapes({2, 1}, {3})  -- {2, 3}
torch.broadcast_tensors(t1, t2)      -- expanded views, multiple returns
```

`expand` follows PyTorch broadcasting rules (including `-1` to keep a size).
`broadcast_shapes` aligns trailing dimensions and accepts varargs of shape
tables, a single table of shape tables, or no arguments (empty shape).
`broadcast_tensors` computes that common shape and returns one expanded view per
input; it also accepts a single table of tensors.
`roll` accepts an integer shift or equal-length shift/dim lists; without
`dims` it flattens, rolls, and reshapes. `tile` pads missing repeats with 1 and
promotes the input with leading size-1 dimensions when `reps` is longer.
`repeat_interleave` takes a non-negative scalar or a 1-D integer tensor of
repeats; without `dim` it flattens the input first. All three are
differentiable through their underlying views and gathers.

`repeat` follows PyTorch: it right-pads missing sizes with 1, so
`t:repeat(2, 3)` tiles a 1-D tensor into a 2-D one, while `tile` left-pads.
Because `repeat` is a Lua keyword, the method is spelled `t["repeat"](...)` or
`t:repeat_(...)`, both non-mutating (`torch.repeat_` is the module-level form).
`hsplit`, `vsplit`, and `dsplit` take a chunk count or a list of section sizes
and split along the second, first, and third dimension (hsplit falls back to
dim 1 for 1-D input).

`split`, `chunk`, and `unbind` return Lua arrays of views. `split` takes a
positive chunk size or a list of section sizes that must sum to the dimension;
`chunk` computes `ceil(size/chunks)` and may return fewer than `chunks` parts;
`unbind` removes the chosen dimension. `swapaxes` is a transpose alias and
`moveaxis` accepts integer or equal-length source/destination lists (also
available as `torch.movedim`). `atleast_1d`, `atleast_2d`, and `atleast_3d`
return each input at the requested minimum rank, leaving already-large inputs
unchanged; they return multiple values.

`unfold` builds sliding windows along one dimension: it replaces `dim` with the
window count `(size - window) / step + 1` and appends the window size as a new
trailing dimension, so a length-4 vector unfolded with size 2 and step 1 has
shape `{3, 2}`. ATen permits a window size of zero, which yields a zero-length
trailing dimension. It returns a view, so windows alias the input and
participate in autograd. `as_strided` reinterprets the storage with explicit
element strides and an optional storage offset; the offset is 0-based, unlike
dimension indices, and the view is not bounds-checked, so indexing outside the
storage is undefined behavior. `stride` reports per-dimension elements and
`storage_offset` the 0-based element offset used by these APIs.

`hstack` concatenates 1-D inputs along their only axis and higher-rank inputs
along the second dimension. `vstack` promotes each input to at least 2-D and
concatenates rows; `dstack` promotes to at least 3-D and concatenates along the
third dimension; `column_stack` stacks 1-D inputs as columns and otherwise
concatenates along the second dimension; `row_stack` is an alias of `vstack`.

## Reductions

```lua
t:sum(dim?, keepdim?)          -- dim may be an integer or a table
t:mean(dim?, keepdim?)         -- dim may be an integer or a table
t:prod(dim?, keepdim?)         -- dim may be an integer or a table
t:max(dim?, keepdim?)          -- values[, indices] when dim is given
t:min(dim?, keepdim?)          -- values[, indices] when dim is given
t:aminmax(dim?, keepdim?)      -- minimum and maximum values only
t:amin(dim?, keepdim?)         -- min values; dim may be a table
t:amax(dim?, keepdim?)         -- max values; dim may be a table
t:count_nonzero(dim?)          -- number of non-zero entries (int64)
t:nansum(dim?, keepdim?)       -- sum ignoring NaN
t:nanmean(dim?, keepdim?)      -- mean ignoring NaN (floating dtypes)
t:nanvar(dim?, unbiased?, keepdim?)  -- variance ignoring NaN
t:nanstd(dim?, unbiased?, keepdim?)  -- standard deviation ignoring NaN
t:nanprod(dim?, keepdim?)      -- product ignoring NaN
t:nanargmax(dim?, keepdim?)    -- 1-based argmax ignoring NaN
t:nanargmin(dim?, keepdim?)    -- 1-based argmin ignoring NaN
t:nancumsum(dim?)             -- cumulative sum ignoring NaN
t:nancumprod(dim?)            -- cumulative product ignoring NaN
t:argmax(dim?, keepdim?)       -- 1-based indices
t:argmin(dim?, keepdim?)
t:var(dim?, unbiased?, keepdim?)       -- dim may be an integer or a table
t:std(dim?, unbiased?, keepdim?)       -- dim may be an integer or a table
t:var_mean(dim?, unbiased?, keepdim?)  -- variance, mean
t:std_mean(dim?, unbiased?, keepdim?)  -- std, mean
t:remainder(other)             -- Python-style modulo
t:norm(p?, dim?, keepdim?)     -- p defaults to 2; math.huge supported
t:logsumexp(dim?, keepdim?)
t:cumsum(dim?)                 -- dim defaults to 1
t:cumprod(dim?)
t:cummax(dim?)                 -- running maxima and 1-based indices
t:cummin(dim?)                 -- running minima and 1-based indices
t:logcumsumexp(dim?)           -- cumulative log-sum-exp
t:trapezoid(x?, opts?)         -- integrate along a dimension
t:all(dim?, keepdim?)
t:any(dim?, keepdim?)
```

`max`/`min` return two values when `dim` is provided:

```lua
local values, indices = t:max(2)
```

`sum`, `mean`, `prod`, `max`, `min`, `var`, and `std` also accept a non-empty
table of distinct dimensions and reduce all of them at once. Negative
dimensions count from the end, order does not matter, and `keepdim` keeps each
reduced dimension as size one. With a dimension table, `max` and `min` return
only the values (matching `amax`/`amin`); indices are available only with a
single integer dimension. `var_mean` and `std_mean` follow the same rule:

```lua
local t = torch.arange(0, 24, 1, {dtype = torch.float64}):reshape(2, 3, 4)
print(t:sum({1, 3}):totable())        -- {60, 92, 124}
print(t:mean({3, 1}, true):shape())   -- {1, 3, 1}
```

An empty table, a repeated dimension, a non-integer entry, or an
out-of-range dimension is an error.

`aminmax` returns the minimum and maximum values as two tensors without
materializing the indices. With no dimension both results are 0-dim and
`keepdim` is ignored; with an integer dimension (negative counts from the end)
both have the reduced shape, or the kept shape when `keepdim` is true.
`torch.aminmax(t, dim?, keepdim?)` is the module-level form. NaN propagates
through both values, like `min`/`max`.

`amin` and `amax` return only the minimum or maximum values. `dim` may be an
integer, a negative dimension, or a non-empty table of distinct dimensions;
tables are reduced from the highest index down so the remaining dimensions
stay valid when `keepdim` is false. `torch.amin` and `torch.amax` are the
module-level forms:

```lua
local t = torch.tensor({{1, 5, 3}, {4, 2, 6}}, {dtype = torch.float64})
print(t:amin(1):totable())   -- {1, 2, 3}
print(t:amax(2):totable())   -- {5, 6}
print(t:amin({1, 2}):item()) -- 1
```

`count_nonzero` returns an int64 tensor with the number of entries that are
not zero (NaN counts as non-zero, matching PyTorch). With no dimension the
result is 0-dim; `dim` may be an integer or a non-empty table of distinct
dimensions, in which case the reduced dimensions are removed:

```lua
local t = torch.tensor({{1, 0, 3}, {0, 5, 0}})
t:count_nonzero():item()        -- 3
t:count_nonzero(1):totable()    -- {1, 1, 1}
t:count_nonzero({1, 2}):item()  -- 3
```

`nansum` and `nanmean` reduce while treating NaNs as missing. Empty `var`/`std` reductions return NaN (matching ATen), and empty reductions have their usual identities (`sum` 0, `prod` 1, `all` true, `any` false). `nansum` returns
zero for an all-NaN slice and accepts every dtype; `nanmean` divides by the
number of non-NaN entries, returns NaN for an all-NaN slice, and requires a
floating-point dtype. Infinities are ordinary values, and gradients pass only
through non-NaN entries:

```lua
local t = torch.tensor({{0 / 0, 2}, {3, 4}}, {dtype = torch.float64})
print(t:nansum():item())       -- 9
print(t:nanmean():item())      -- 3
print(t:nanmean(2):totable())  -- {2, 3.5}
```

`nanvar` and `nanstd` extend the same missing-data rule to variance and its
square root. The valid count excludes NaNs, `unbiased` defaults to true, and a
slice with too few valid entries (none, or one for the unbiased denominator)
returns NaN. Floating-point dtypes are required, and gradients pass only
through non-NaN entries:

```lua
local t = torch.tensor({1, 0 / 0, 3}, {dtype = torch.float64})
print(t:nanvar():item())                 -- 2
print(t:nanvar(nil, false):item())       -- 1
print(t:nanstd():item())                 -- 1.4142
```

`nanprod` treats NaNs as the multiplicative identity (`1`), while
`nancumsum`/`nancumprod` replace them with `0`/`1` before accumulating.
`nanargmax`/`nanargmin` replace NaNs with infinities and return 1-based
indices; all-NaN slices therefore resolve to the first position. Integer
inputs pass through the non-NaN paths.

`var_mean`/`std_mean` return the reduction and its mean. `remainder` follows
the divisor sign, unlike `fmod`. `torch.cov(x, correction?)` expects a 2-D
`(variables, observations)` tensor and `torch.corrcoef(x)` normalizes it by
the per-variable standard deviations.

`logcumsumexp(dim?)` accumulates `log(sum(exp(...)))` along the selected
dimension (the last by default) using stable `logaddexp` steps, so large
exponents do not overflow. It is differentiable and empty dimensions return an
empty result.

`cummax(dim?)` and `cummin(dim?)` return the running maximum or minimum values
and 1-based indices along the selected dimension (default 1); the value path
carries autograd. `torch.cummax`/`torch.cummin` are the module-level forms.

`trapezoid` applies the trapezoidal rule along one dimension and removes that
dimension from the result. `x` supplies the sample positions either as a 1-D
tensor with one value per sample or as a tensor shaped like `t`; when `x` is
omitted, `opts.dx` sets a uniform spacing (default `1`). `opts.dim` is 1-based
and defaults to the last dimension. Exactly one of `x` and `dx` may be given:

```lua
local y = torch.tensor({1, 2, 3}, {dtype = torch.float64})
torch.trapezoid(y)                              -- 4.0
torch.trapezoid(y, nil, {dx = 0.5})             -- 2.0
torch.trapezoid(y, torch.tensor({0, 1, 3},
  {dtype = torch.float64}))                     -- 6.5
```

The input must be floating point; integer and bool tensors are rejected
instead of being promoted (cast them first, unlike PyTorch). Integral `x` is
cast to the input dtype, but a floating `x` must already match it. The result
is differentiable with respect to both the values and a floating-point `x`. A
dimension with fewer than two samples integrates to zero.

## FFT (real bridge)

FFT works on real tensors (returning a real tensor whose last dimension is
`{real, imag}` for the bridge) and on complex tensors (returning a complex
tensor):

```lua
local x = torch.tensor({1.0, 2.0, 3.0, 4.0})
local spectrum = torch.fft.fft(x)        -- shape [4, 2]
local half = torch.fft.rfft(x)           -- shape [3, 2]
local back = torch.fft.irfft(half)       -- shape [4]
local inverse = torch.fft.ifft(spectrum) -- shape [4, 2]
```

`n` (transform length), `dim` (1-based, default last) and `norm`
(`"backward"`, `"ortho"`, or `"forward"`) follow PyTorch. Complex inputs to `fft`/`ifft` return complex tensors; real tensors with a last
dimension of 2 are accepted by `ifft`/`irfft` as real/imag pairs. `torch.fft.fftfreq(n, d?)`
and `torch.fft.rfftfreq(n, d?)` return frequency tensors. The ATen complex
kernel is used internally; autograd flows through the real view. A true complex
dtype and complex-valued public tensors remain future work.

### Real 2-D FFT

`torch.fft.rfft2`/`rfftn` return the non-redundant half-spectrum of real 2-D or
N-D inputs; `torch.fft.irfft2`/`irfftn` inverse-transform the half-spectrum by
first inverse-transforming the other dimensions, rebuilding the Hermitian last
axis, then running the last 1-D inverse.  The optional `s` table supplies output
sizes (needed for odd original lengths).

### Hermitian FFTs

`torch.fft.hfft`/`ihfft` convert between Hermitian half-spectra and real
signals; `hfft2`/`ihfft2` and `hfftn`/`ihfftn` extend this to 2-D and N-D.
`hfft` returns the time-reversed real signal (matching PyTorch), while `ihfft`
conjugates the half-spectrum produced by `rfft`.

### FFT shifts

`torch.fft.fftshift(input, dims?)` moves the zero-frequency component to the
center; `ifftshift` is its inverse for even and odd lengths. `dims` is a 1-based
number or table (all dimensions by default), and complex tensors are shifted
without changing dtype.

### Griffin-Lim phase reconstruction

`torch.signal.griffin_lim(magnitude, n_fft, hop_length, win_length, window,
n_iter?, momentum?, center?, pad_mode?)` alternates STFT/iSTFT with momentum to
estimate phases from a magnitude spectrogram. It is an approximate iterative
method; results depend on the window/hop and iteration count.

### Spectral resampling

`torch.signal.resample(input, n, dim?)` resamples a real 1-D/2-D signal by
truncating/zero-padding its half-spectrum and inverse-transforming; the output
keeps the sine amplitude at the new length.

### Spectrogram and mel filters

`torch.signal.spectrogram` wraps `stft` and returns power (`power=2`), magnitude
(`1`) or complex (`0`) frames. `torch.signal.melscale_fbanks(n_freqs, f_min,
f_max, n_mels, sample_rate, norm?)` builds triangular mel filters (optionally
Slaney-normalized), and `torch.signal.mel_spectrogram` applies them to a power
spectrogram. `amplitude_to_db`/`power_to_db` convert to dB with `amin` and
`top_db`.

### STFT / inverse STFT

`torch.stft(input, n_fft, hop_length?, win_length?, window?, center?,
pad_mode?, normalized?, onesided?)` accepts 1-D or `[batch, time]` real input and
returns complex `[freq, frames]` / `[batch, freq, frames]`.
`torch.istft(..., length?)` overlap-adds the inverse with the same window and
can crop/pad to `length`. Padding supports `"reflect"` (default) and
`"constant"`.

```lua
local window = torch.signal.windows.hann(64)
local spec = torch.stft(signal, 64, 16, 64, window)
local wave = torch.istft(spec, 64, 16, 64, window, true, false, #signal)
```

### Signal windows

`torch.signal.windows` provides `hann`, `hamming`, `blackman`, `bartlett`,
`cosine`, `gaussian(n, std, opts?)`, `kaiser(n, beta, opts?)`, `tukey(n,
alpha, opts?)` and `nuttall(n, opts?)` as 1-D float32 tensors. Windows are
periodic by default; pass `{ periodic = false }` for the symmetric form.

```lua
local w = torch.signal.windows.hann(1024)
local g = torch.signal.windows.gaussian(1024, 0.4)
```

### Multidimensional FFT

`torch.fft.fft2`/`ifft2` transform the last two dimensions (or a 1-based `dim`
table); `fftn`/`ifftn` transform every dimension by default or the listed
dimensions.  Real inputs produce complex outputs; `ifft2`/`ifftn` require
complex inputs.  `s` optionally supplies one size per transformed dimension.

```lua
local spectrum = torch.fft.fft2(image)
local full = torch.fft.fftn(volume, nil, { 1, 2, 3 })
```

### Forward-mode AD (dual numbers)

```lua
local dual = torch.autograd.forward_ad.make_dual(primal, tangent)
local y = dual * dual + dual:sin()
local value, derivative = torch.autograd.forward_ad.unpack_dual(y)
```

`make_dual` requires same-shape floating tensors and returns an ATen dual
tensor; ordinary tensor operations propagate the tangent. `unpack_dual`
returns `(primal, tangent)`. A process-wide forward-AD level is created lazily
and kept for the lifetime of the process.

### Eigenvalues (real bridge)

`torch.linalg.eig(a)` returns `(values, vectors)` for a real square matrix;
`torch.linalg.eigvals(a)` returns just the values. There is no public complex
dtype yet, so the final dimension is `{real, imag}`:

```lua
local values, vectors = torch.linalg.eig(
  torch.tensor({{0.0, -1.0}, {1.0, 0.0}})) -- rotation
-- values: [2, 2], vectors: [2, 2, 2]
```

The ATen complex kernel runs internally. This complements the real FFT bridge;
full complex tensors remain future work.

## Autograd

```lua
local x = torch.tensor({1, 2, 3}, {requires_grad = true})
local loss = (x * x):sum()
loss:backward()
print(x:grad())                 -- tensor([2., 4., 6.])

x:zero_grad()
x:requires_grad_(true)
x:has_grad()
x:grad()                        -- nil before the first backward
x:detach()
x:backward(gradient?)           -- explicit upstream gradient
```

Global grad mode:

```lua
torch.is_grad_enabled()
torch.set_grad_enabled(false)
local y = torch.no_grad(function()
  return (x * 2):sum()          -- does not build a graph
end)
```

### Backward hooks

```lua
local handle = x:register_hook(function(grad)
  return grad:clamp(-1, 1)      -- replace; return nil to keep the gradient
end)
handle:remove()

x:retain_grad()
x:retains_grad()
```

`register_hook` attaches a pre-hook to the tensor and returns a handle with an
idempotent `remove()` method; keeping the handle alive keeps the tensor alive.
The hook receives the incoming gradient as a `Tensor` when the backward pass
reaches that tensor. Returning `nil` keeps the original gradient; returning a
`Tensor` replaces it, and the replacement continues upstream. Hooks fire in
registration order, each one seeing the previous hook's result.

The tensor must have `requires_grad = true`. Leaves get the hook on their
`AccumulateGrad` node and non-leaf tensors on their `grad_fn`, so both
`x:grad()` and `torch.autograd.grad` see the hooked gradient.

Lua errors raised inside a hook never cross the C++ callback. The backward pass
finishes, then `Tensor:backward` or `torch.autograd.grad` raises
`backward hook failed: <message>`. A hook that returns a non-Tensor, non-nil
value fails the same way.

`retain_grad()` makes `.grad` accumulate on a non-leaf tensor; it is a no-op on
leaves, which already retain. `retains_grad()` reports whether `.grad` is
populated. When both are used on the same tensor, `retain_grad` stores the
gradient after the hooks have processed it.

### Numerical gradient checking

```lua
torch.autograd.gradcheck(fn, { x, y }, { eps = 1e-6, atol = 1e-5,
                                       rtol = 1e-4, raise = true })
torch.gradcheck(fn, inputs, opts)            -- module-level alias
```

`gradcheck` clones the floating inputs, runs the public backward pass for the
analytic gradient, then compares every element with a central finite
difference of `fn`. The function must return a tensor with exactly one element;
inputs are never mutated. `raise = false` returns `false, message` instead of
raising. Use `float64` inputs for the tight defaults; `float32` needs a larger
`eps`/`rtol`. `torch.autograd.gradgradcheck(fn, inputs, opts?)` checks the Hessian: it builds
the first gradient with `create_graph`, differentiates each component a second
time, and compares every entry with a central difference of the first-gradient
function.  It is O(n²) graph evaluations and is intended for small inputs; the
same `eps`/`atol`/`rtol` and `raise=false` options apply.  Both checkers are
designed for `float64`.

### Explicit gradients

```lua
local grads = torch.autograd.grad(loss, { x, y })
torch.autograd.grad(outputs, inputs, grad_outputs?, opts?)
torch.autograd.backward(outputs, grad_outputs?)
```

`grad` runs `torch::autograd::grad` directly (it does not accumulate into
`.grad`) and returns one gradient per input (`nil` when an input was unused);
non-scalar outputs require an explicit `grad_outputs` tensor.  `create_graph`
builds a differentiable graph for higher-order calls and also retains the graph;
`retain_graph` alone keeps it for another backward.  `backward` is the alias for
the output method; `Tensor:backward(gradient?, opts?)` accepts the same two
options.

### Functional products

```lua
local output, grads = torch.autograd.functional.vjp(fn, { x }, v?)
local output, jvp = torch.autograd.functional.jvp(fn, { x }, { v },
                                                  { eps = 1e-6 })
```

`vjp` runs the public backward pass and returns the output plus one gradient per
input (a vector-Jacobian product). `jvp` evaluates a directional derivative with
a central finite difference and returns the base output plus the directional
result; it is a numerical approximation, not a forward-mode AD engine.

### Jacobian and Hessian

```lua
local J = torch.autograd.functional.jacobian(fn, { x })[1]
local H = torch.autograd.functional.hessian(fn, { x })
local blocks = torch.autograd.functional.hessian(fn, { x, y })
local output, Hv = torch.autograd.functional.hvp(fn, { x }, { v })
local output2, vH = torch.autograd.functional.vhp(fn, { x }, { v })
local variable = torch.autograd.Variable(data, true)
torch.autograd.set_grad_enabled(false)
local enabled = torch.autograd.is_grad_enabled()
torch.autograd.set_multithreading_enabled(true)
local level = torch.autograd.forward_ad.enter_dual_level()
torch.autograd.forward_ad.exit_dual_level()
```

`jacobian` returns one `output_numel x input_numel` matrix per input, built by
differentiating each output component through the public backward pass.
`hessian` returns one matrix for a single input and a table of `i, j` blocks for
multiple inputs; it differentiates the first gradient built with
`create_graph`.  Constant outputs and linear first gradients produce zero
blocks instead of requiring a graph.  Both are exact (not finite differences)
and cost one graph traversal per output/input component.

Gradients keep the tensor dtype: a `float16` graph produces `float16`
gradients, and casts promote the gradient back to the source dtype. `float16`
autograd covers elementwise math, reductions, matmul and einsum, `nn.Linear`,
the losses, softmax/log-softmax, and `where`/masked updates. CPU LAPACK
operations (`inverse`, `det`, `slogdet`, `svd`, `pinv`, `cholesky`, `qr`,
`lstsq`) reject `float16` through ATen, and the custom optimizer kernels
require float32 or float64 parameters; cast to float32 for those paths.

`torch.einsum` is differentiable for every equation form -- implicit outputs,
diagonals and traces, ellipses/batches, and scalar operands -- matching ATen's
composite backward. `torch.isnan`, `torch.isinf`, and `torch.isfinite` return
detached bool tensors that cannot be differentiated; use them to build masks
for `where`, `masked_select`, or boolean indexing, where gradients flow only
through the selected values.

`matrix_power` and `trapezoid` are composite operations, so their graphs are
built from differentiable ATen calls: positive matrix powers differentiate
through `matmul` (negative powers also through `inverse`), and `trapezoid`
differentiates with respect to both the values and a floating-point `x`.

## Functional utilities and luafun

```lua
t:iter()                  -- iterator over elements (contiguous order)
t:map(fn)                 -- new tensor, same shape and dtype
t:filter(pred)            -- 1-d tensor of matching values
t:reduce(fn, initial?)    -- fold
t:apply(fn)               -- in-place map
t:fun()                   -- fun.iter(t:totable())
t:totable()               -- nested Lua table (or a scalar for 0-dim)
t:tolist()                -- alias of totable
```

`torch.fun` (alias `torch.luafun`) is the vendored
[luafun](https://github.com/rtsisyk/luafun) module:

```lua
local fun = torch.fun
local total = fun.iter({1, 2, 3, 4}):reduce(function(a, b) return a + b end, 0)
local evens = fun.totable(fun.iter({1, 2, 3, 4}):filter(function(x) return x % 2 == 0 end))
```

## Comparison helpers

```lua
a:equal(b)              -- same shape and exactly equal values
a:isclose(b, rtol?, atol?, equal_nan?)   -- elementwise bool tensor
a:allclose(b, rtol?, atol?, equal_nan?)  -- one bool for the whole tensor
torch.equal(a, b)
torch.is_set_to(a, b)  -- conservative: true for the same Tensor wrapper
torch.greater(a, b) / torch.less(a, b)
torch.greater_equal(a, b) / torch.less_equal(a, b) / torch.not_equal(a, b)
torch.gt(a, b) / torch.lt(a, b) / torch.ge(a, b) / torch.le(a, b) / torch.ne(a, b)
torch.eq(a, b) / torch.logical_and(a, b) / torch.logical_or(a, b)
torch.logical_not(a) / torch.logical_xor(a, b)
t:logical_and_ / t:logical_or_ / t:logical_xor_  -- in-place, self
torch.isclose(a, b, rtol?, atol?, equal_nan?)
torch.allclose(a, b, rtol?, atol?, equal_nan?)
```

`isclose` compares elementwise with `rtol = 1e-5` and `atol = 1e-8` by
default: two finite values are close when `|a - b| <= atol + rtol * |b|`.
Exact equality is also close, so matching infinities compare close while
`+inf` and `-inf` do not. Matching NaNs are close only when `equal_nan = true`.
The result has the broadcast shape and is a detached bool tensor; integer
tensors are accepted, bool tensors are rejected. `allclose` is
`isclose(...):all():item()` and keeps its historical default tolerances.

```lua
local a = torch.tensor({1, 2, 3})
local b = torch.tensor({1, 2.0000001, 4})
print(a:isclose(b))                     -- tensor([true, true, false])
print(a:allclose(b))                    -- false
print(torch.tensor({0/0}):allclose(torch.tensor({0/0}), nil, nil, true))
```

## NaN and Inf predicates

```lua
torch.isnan(t)          -- bool tensor, true where the value is NaN
torch.isinf(t)          -- bool tensor, true where the value is +/-Inf
torch.isposinf(t)       -- bool tensor, true only for +Inf
torch.isneginf(t)       -- bool tensor, true only for -Inf
torch.isfinite(t)       -- bool tensor, true where neither NaN nor +/-Inf
                        -- integer and bool inputs are always finite
t:isnan()               -- method aliases
t:isinf()
t:isposinf()
t:isneginf()
t:isfinite()
```

The result has the same shape as the input and never participates in autograd:
predicates return a detached bool tensor even when the input requires grad.
Float16/32/64 values are checked; integer and bool tensors produce all-true
masks, like PyTorch. `isposinf` and `isneginf` split the infinity mask by sign:
`+Inf` is positive and `-Inf` negative, while NaN and finite values match
neither. `torch.isposinf`/`torch.isneginf` are the module-level forms.

`nan_to_num` replaces `NaN`, `+Inf`, and `-Inf` with finite numbers:

```lua
t:nan_to_num(nan?, posinf?, neginf?)
t:nan_to_num_(nan?, posinf?, neginf?)   -- in-place, returns self
torch.nan_to_num(t, nan?, posinf?, neginf?)
torch.nan_to_num_(t, nan?, posinf?, neginf?)
```

For float16/32/64 the defaults are `nan = 0`, `posinf =` the largest finite
value of the dtype, and `neginf =` the smallest finite value. Supplying a
number overrides one replacement; `nil` keeps the default. The input is not
modified, the dtype is preserved, and integer/bool tensors are returned as a
clone because they cannot hold non-finite values. The operation is
differentiable: gradients pass through finite entries and are zero at replaced
entries, matching PyTorch.

```lua
local t = torch.tensor({1, 0/0, math.huge}, {dtype = torch.float64})
print(t:nan_to_num())                       -- tensor([1., 0., 1.7977e+308])
print(t:nan_to_num(-1, 7, -7))              -- tensor([1., -1., 7.])
```

## Serialization

```lua
t:save("tensor.pt")
torch.save(t, "tensor.pt")
local copy = torch.load("tensor.pt")
torch.print(t)          -- prints t:format()
```

Files use the PyTorch zip archive format (`torch::save` in C++), so tensors (including complex) can
be exchanged with C++/Python tooling that understands that format.

Module state dictionaries can be exchanged as safetensors:

```lua
model:save_safetensors("model.safetensors")
model:load_safetensors("model.safetensors")
model:load_safetensors("model.safetensors", { strip_prefix = "model." })
```


## Module-level aliases

`torch.add`, `sub`, `mul`, `div`, `pow`, `matmul`, `mm`, `bmm`, `dot`, `sum`,
`mean`, `prod`, `max`, `min`, `argmax`, `argmin`, `transpose`, `reshape`,
`clamp`, `clamp_min`, `clamp_max`, `logit`, `relu`, `sigmoid`, `tanh`,
`softplus`, `elu`, `selu`, `silu`, `gelu`, `deg2rad`, `rad2deg`, `softsign`,
`hardsigmoid`, `hardswish`, `exp`, `expm1`, `log`, `log2`, `log10`, `erf`,
`erfc`, `erfinv`, `i0`, `i0e`, `i1`, `i1e`, `bessel_j0`, `bessel_j1`,
`bessel_y0`, `bessel_y1`, `modified_bessel_k0`, `modified_bessel_k1`,
`spherical_bessel_j0`, `lgamma`, `digamma`, `ndtr`, `log_ndtr`, `ndtri`,
`sinc`, `sqrt`, `abs` are thin wrappers around the corresponding tensor
methods. `torch.polygamma`,
`torch.mvlgamma`, `torch.igamma`, and `torch.igammac` have the argument orders
shown in the special-functions section.

Other module helpers:

```lua
torch.is_tensor(x)
torch.is_signed(t) / torch.is_complex(t) / torch.is_conj(t) / torch.is_neg(t)
torch.is_floating_point(t) / torch.is_same_size(a, b) / torch.pi
torch.numel(t) / torch.is_nonzero(t)
torch.argwhere(t) / torch.positive(t) / torch.ravel(t)
torch.swapaxes(t, d0, d1) / torch.swapdims(t, d0, d1)
torch.flatten(t, start_dim?, end_dim?) / torch.squeeze(t, dim?)
torch.unsqueeze(t, dim) / torch.transpose(t, d0, d1)
torch.narrow(t, dim, start, length)  -- 1-based start
torch.unfold(t, dim, size, step) / torch.as_strided(t, sizes, strides, offset?)
torch.stride(t, dim) / torch.storage_offset(t)
torch.retain_grad(t) / torch.register_hook(t, fn) / torch.requires_grad_(t, flag)
torch.pad(t, pad, mode?, value?)     -- nn.functional.pad; see docs/nn.md
torch.interpolate(t, opts)           -- nn.functional.interpolate; see docs/nn.md
torch.pixel_shuffle(t, r) / torch.pixel_unshuffle(t, r) / torch.channel_shuffle(t, groups)
torch.dropout(t, p, training, inplace?) / torch.dropout1d(t, p, training, inplace?)
torch.dropout2d(t, p, training, inplace?) / torch.dropout3d(t, p, training, inplace?)
torch.alpha_dropout(t, p, training, inplace?) / torch.feature_alpha_dropout(...)
torch.permute(t, d1, d2, ...) / torch.select(t, dim, index)
torch.t(t) / torch.msort(t) / torch.isin(a, b, assume_unique?, invert?)
-- isin sorts the test set once and binary-searches each element (O(n log m))
torch.flip(t, dim) / torch.fliplr(t) / torch.flipud(t)
torch.rot90(t, k?, dims?) / torch.broadcast_to(t, shape)
torch.index_select(t, dim, indices) / torch.masked_select(t, mask)
torch.masked_fill(t, mask, value) / torch.masked_scatter(t, mask, source)
torch.index_fill(t, dim, index, value) / torch.take_along_dim(t, indices, dim?)
torch.index_add(t, dim, index, source, alpha?) / torch.index_add_(...)
torch.put(t, index, source, accumulate?) / torch.put_(...)
torch.index_put(t, {i1, i2}, values, accumulate?) / torch.index_put_(...)
torch.select_scatter(t, src, dim, index) / torch.diagonal_scatter(t, src, ...)
torch.slice_scatter(t, src, dim?, start?, stop?, step?)
torch.index_copy_(t, dim, index, source) / torch.index_fill_(t, dim, index, v)
torch.masked_fill_(t, mask, value) / torch.masked_scatter_(t, mask, source)
torch.scatter_(t, dim, index, source_or_number)
torch.scatter_add_(t, dim, index, source)
torch.scatter_reduce(t, dim, index, source, reduce?, include_self?)
torch.index_reduce(t, dim, index, source, reduce?, include_self?)
torch.tensor_split(t, sections_or_points, dim?)  -- 1-based split points
-- returns the requested number of sections, keeping empty chunks for duplicates
torch.nextafter(t, other)
torch.median(t, dim?) / torch.quantile(t, q, dim?, keepdim?)
torch.div(a, b) / torch.divide(a, b) / torch.true_divide(a, b)
torch.add(a, b, alpha?) / torch.sub(a, b, alpha?) / torch.mul(a, b)
torch.pow(a, b) / torch.mod(a, b)
torch.add_(a, b, alpha?) / torch.sub_(a, b, alpha?) / torch.mul_(a, b)
torch.div_(a, b) / torch.pow_(a, b)
torch.fill_(t, v) / torch.zero_(t) / torch.normal_(t, mean, std)
torch.uniform_(t, low, high) / torch.bernoulli_(t, p?)
torch.abs_(t) / torch.neg_(t) / torch.sqrt_(t) / torch.relu_(t) / torch.sigmoid_(t)
torch.exp_(t) / torch.log_(t) / torch.cos_(t) / torch.sin_(t) / torch.tan_(t)
torch.acos_(t) / torch.asin_(t) / torch.atan_(t) / torch.sinh_(t) / torch.cosh_(t)
torch.floor_(t) / torch.ceil_(t) / torch.round_(t) / torch.trunc_(t) / torch.frac_(t)
torch.erf_(t) / torch.erfc_(t) / torch.erfinv_(t) / torch.log2_(t) / torch.log10_(t)
torch.expm1_(t) / torch.log1p_(t) / torch.sinc_(t) / torch.rsqrt_(t) / torch.sign_(t)
torch.softplus_(t, beta?, threshold?) / torch.silu_(t) / torch.gelu_(t, approximate?)
torch.elu_(t, alpha?) / torch.mish_(t)
torch.relu6_(t) / torch.hardsigmoid_(t) / torch.hardswish_(t) / torch.softsign_(t)
torch.selu_(t)
torch.clamp_(t, min?, max?) / torch.clamp_min_(t, v) / torch.clamp_max_(t, v)
torch.nextafter(a, b) / torch.nan_to_num_(t, nan?, posinf?, neginf?)
torch.addcmul_(t, a, b, value?) / torch.addcdiv_(t, a, b, value?)
torch.lerp_(t, end, weight) / torch.copy_(t, src) / torch.fill_diagonal_(t, v)
torch.relu(t) / torch.sigmoid(t) / torch.tanh(t) / torch.exp(t) / torch.log(t)
torch.cos(t) / torch.sin(t) / torch.tan(t) / torch.acos(t) / torch.asin(t)
torch.atan(t) / torch.sinh(t) / torch.cosh(t) / torch.floor(t) / torch.ceil(t)
torch.round(t) / torch.trunc(t) / torch.rsqrt(t) / torch.neg(t)
torch.clamp(t, min?, max?)
torch.softmin(t, dim?) / torch.logsigmoid(t) / torch.threshold(t, th, v)
torch.celu(t, alpha?, inplace?) / torch.hardtanh(t, min?, max?, inplace?)
torch.relu6(t) / torch.mish(t) / torch.row_stack(list)
torch.hsplit(t, sections) / torch.vsplit(t, sections) / torch.dsplit(t, sections)
torch.where(cond, a, b) / torch.where(cond)  -- cond-only form: 1-based nonzero
t:where(cond, other)                       -- elementwise select, broadcast
torch.dist(a, b, p?)                       -- ||a - b||_p, 0-d result
torch.mse_loss(a, b, reduction?) / torch.l1_loss(a, b, reduction?)
torch.smooth_l1_loss(a, b, reduction?, beta?) / torch.huber_loss(a, b, reduction?, delta?)
torch.hinge_embedding_loss(a, b, margin?, reduction?)
torch.margin_ranking_loss(a, b, target, margin?, reduction?)
torch.cosine_embedding_loss(a, b, target, margin?, reduction?)
torch.triplet_margin_loss(a, p, n, margin?, p?, eps?, reduction?)
torch.binary_cross_entropy(a, b, reduction?) / torch.kl_div(a, b, reduction?, log_target?)
torch.poisson_nll_loss(a, b, reduction?, log_input?, full?, eps?)
torch.multi_margin_loss(a, b, p?, margin?, reduction?)
torch.multilabel_margin_loss(a, b, reduction?)
torch.gaussian_nll_loss(a, b, variance, reduction?, full?, eps?)
torch.triplet_margin_with_distance_loss(a, p, n, margin?, distance?, swap?, reduction?)
torch.soft_margin_loss(a, b, reduction?) / torch.multilabel_soft_margin_loss(a, b, reduction?)
torch.dim(t) / torch.dsplit(t, sections)
torch.clone(t) / torch.contiguous(t) / torch.detach(t)
torch.is_contiguous(t) / torch.is_cuda(t)
torch.ndimension(t) / torch.device(t) / torch.dtype(t)
torch.element_size(t) / torch.nbytes(t)
torch.meshgrid(t1, t2, ..., indexing?)
torch.cosine_similarity(x1, x2, dim?, eps?)
torch.pairwise_distance(x1, x2, p?, eps?, keepdim?)
torch.pdist(x, p?) / torch.cdist(x1, x2, p?)
torch.manual_seed(seed) / torch.seed() / torch.initial_seed()
torch.get_rng_state() / torch.set_rng_state(state)
torch.set_default_dtype(dtype)
torch.get_default_dtype()
torch.dtype_name(dtype)
torch.get_num_threads() / torch.set_num_threads(n)
torch.sort / topk / unique / median / quantile / bincount / histc / nonzero / gather / scatter / scatter_add / index_copy / multinomial
torch.histogram(t, bins?, min?, max?, weight?)  -- hist plus bin edges
-- bins may be an integer count or a 1-D tensor of explicit edges
torch.argsort(t, dim?, descending?) / torch.diff(t, n?, dim?)
torch.roll(t, shifts, dims?) / torch.tile(t, reps)
torch["repeat"](t, sizes...) / torch.repeat_(t, sizes...)
torch.concatenate({...}, dim?)   -- alias of torch.cat
torch.msort(t)                   -- sort a 2-D tensor along dim 1
torch.repeat_interleave(t, repeats, dim?)
torch.split(t, size_or_sections, dim?) / torch.chunk(t, chunks, dim?)
torch.unbind(t, dim?)
torch.swapaxes(t, d1, d2) / torch.moveaxis(t, src, dst) / torch.movedim(...)
torch.atleast_1d(...) / torch.atleast_2d(...) / torch.atleast_3d(...)
torch.hstack({...}) / torch.vstack({...}) / torch.dstack({...})
torch.column_stack({...}) / torch.row_stack({...})
torch.take(t, index)             -- flattened 1-based gather
torch.searchsorted(sorted, values, right?)  -- 1-based insertion positions
torch.bucketize(input, boundaries, right?)   -- 1-based bucket indices
torch.aminmax(t, dim?, keepdim?) -- min and max values in one call
torch.amin(t, dim?, keepdim?) / torch.amax(t, dim?, keepdim?)
torch.fmax(a, b) / torch.fmin(a, b)  -- NaN-ignoring extrema
torch.fmod(a, b) / torch.floor_divide(a, b)
torch.atan2(a, b) / torch.copysign(a, b)
torch.heaviside(input, values)
torch.kthvalue(t, k, dim?, keepdim?) / torch.unique_consecutive(t, ...)
torch.mode(t, dim?, keepdim?) / torch.nanmedian(t, dim?, keepdim?)
torch.nanquantile(t, q, dim?, keepdim?)
torch.logcumsumexp(t, dim?)       -- cumulative log-sum-exp
torch.cummax(t, dim?) / torch.cummin(t, dim?)
torch.entr(t) / torch.xlogy(a, b) / torch.xlog1py(a, b)
torch.expit(t) / torch.zeta(t, q) / torch.psi(t) / torch.gammaln(t)
torch.gammainc(a, b) / torch.gammaincc(a, b)
torch.airy_ai(t) / torch.multigammaln(t, d)
torch.modified_bessel_i0(t) / torch.modified_bessel_i1(t)
torch.scaled_modified_bessel_k0(t) / torch.scaled_modified_bessel_k1(t)
torch.count_nonzero(t, dim?)     -- non-zero count (int64; dim int or table)
torch.nansum(t, dim?, keepdim?) / torch.nanmean(t, dim?, keepdim?)
torch.nanvar(t, dim?, unbiased?, keepdim?) / torch.nanstd(...)
torch.nanprod(t, dim?, keepdim?) / torch.nanargmax(t, dim?, keepdim?)
torch.nanargmin(t, dim?, keepdim?) / torch.nancumsum(t, dim?)
torch.nancumprod(t, dim?)
torch.all(t, dim?, keepdim?) / torch.any(t, dim?, keepdim?)
torch.argmax(t, dim?, keepdim?) / torch.argmin(t, dim?, keepdim?)
torch.nanmax(t, dim?, keepdim?) / torch.nanmin(t, dim?, keepdim?)
torch.var_mean(t, dim?, unbiased?, keepdim?) / torch.std_mean(...)
torch.remainder(a, b) / torch.cov(x, correction?) / torch.corrcoef(x)
torch.addcmul(input, t1, t2, value?) / torch.addcdiv(input, t1, t2, value?)
torch.lerp(input, end_tensor, weight)
torch.logaddexp(a, b) / torch.logaddexp2(a, b) / torch.hypot(a, b)
torch.frac(t)
torch.sinc(t) / torch.signbit(t) / torch.ldexp(t, exponent) / torch.frexp(t)
torch.log1p(t) / torch.square(t) / torch.reciprocal(t) / torch.negative(t)
torch.erfcx(t)
torch.logit(t, eps?) / torch.clamp_min(t, v) / torch.clamp_max(t, v)
torch.softplus(t, beta?, threshold?) / torch.elu(t, alpha?)
torch.selu(t) / torch.silu(t) / torch.gelu(t, approximate?)
torch.deg2rad(t) / torch.rad2deg(t) / torch.softsign(t)
torch.hardsigmoid(t) / torch.hardswish(t)
torch.ger(a, b)                  -- outer product of two vectors
torch.kron(a, b) / torch.cartesian_prod(t1, t2, ...)
torch.tril(a, diagonal?) / torch.triu(a, diagonal?)
torch.trace(a) / torch.diag(a, diagonal?)
torch.diag_embed(a, diagonal?) / torch.diagflat(a, diagonal?)
torch.tril_indices(row, col, diagonal?, opts?)
torch.triu_indices(row, col, diagonal?, opts?)
torch.tensordot(a, b, dims?)
torch.broadcast_shapes(...) / torch.broadcast_tensors(...)
torch.einsum(equation, ...)      -- validated Einstein summation
torch.trapezoid(y, x?, opts?)    -- trapezoidal integration along one dim
torch.isnan(t) / torch.isinf(t) / torch.isfinite(t)  -- bool predicates
torch.isposinf(t) / torch.isneginf(t)  -- signed-infinity predicates
torch.nan_to_num(t, nan?, posinf?, neginf?)  -- replace non-finite values
torch.isclose(a, b, rtol?, atol?, equal_nan?)  -- elementwise bool tensor
torch.linalg.matmul(a, b) / mm(a, b) / mv(a, b) / outer(a, b)
torch.linalg.matrix_norm(a, ord?, dim1?, dim2?, keepdim?)
                                  -- fro, nuc, 2, -2, 1, -1, inf, -inf
torch.linalg.norm(a, ord?, dim?, keepdim?)  -- vector/matrix norm dispatcher
torch.linalg.solve(a, b, opts?)  -- solve A x = b; opts.left=false for x A = b
torch.linalg.solve_ex(a, b, opts?)  -- solution plus int32 info
torch.linalg.lu_factor_ex(a, opts?)  -- packed LU, pivots, plus int32 info
torch.linalg.ldl_factor(a, opts?) / torch.linalg.ldl_factor_ex(a, opts?)
torch.linalg.ldl_solve(ld, pivots, b, opts?)  -- solve from an LDL factor
torch.linalg.cholesky_ex(a, opts?)  -- factor plus int32 info
torch.linalg.cholesky_inverse(a, upper?)  -- inverse from a Cholesky factor
torch.cholesky_solve(b, factor, upper?)   -- solve from a Cholesky factor
torch.linalg.eigh(a, uplo?) / torch.linalg.eigvalsh(a, uplo?)
torch.linalg.inv_ex(a, opts?)    -- inverse plus int32 info
torch.linalg.cond(a, p?)         -- 2, -2, 1, -1, inf, -inf, fro, nuc
torch.linalg.matrix_rank(a, tol?, hermitian?)
torch.linalg.matrix_rank(a, { tol = t, rtol = r, hermitian = h })
                                  -- batched int64 ranks; 2-D returns a number
torch.linalg.matrix_power(a, n)  -- integer matrix power
torch.linalg.vector_norm(a, ord?, dim?, keepdim?)
torch.linalg.slogdet(a)          -- returns sign, logabsdet
torch.linalg.lstsq(a, b, opts?)  -- returns x, residuals, rank, singular values
torch.linalg.pinv(a, opts?)      -- Moore-Penrose pseudoinverse
torch.linalg.matrix_exp(a)       -- matrix exponential
torch.lu_unpack(lu, pivots, opts?)  -- P, L, U from a packed factorization
torch.linalg.lu_unpack(lu, pivots, opts?)  -- alias of torch.lu_unpack
torch.diagonal(a, offset?, dim1?, dim2?) / torch.linalg.diagonal(a, ...)
torch.vander(x, N?, increasing?) / torch.linalg.vander(x, N?)
torch.cross(a, b, dim?) / torch.linalg.cross(a, b, dim?)
torch.linalg.multi_dot({a, b, ...})
torch.mv / outer / addmm / baddbmm
torch.ALL_DIMS            -- -1000 sentinel (internal, exposed for clarity)
torch.profiler            -- opt-in tensor-method profiler (see docs/profiler.md)
torch.VERSION             -- luatorch version string ("0.140.0")
torch.version             -- libtorch version string
```
