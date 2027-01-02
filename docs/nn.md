# Neural networks: `torch.nn` and `torch.optim`

Layers are plain Lua objects that call Tensor operations; gradients come from
ATen autograd, so there is no separate `backward()` method on modules. The
training loop is PyTorch's:

```lua
local torch = require("torch")
local nn = require("torch.nn")
local optim = require("torch.optim")

local model = nn.Sequential(
  nn.Linear(2, 32), nn.ReLU(),
  nn.Linear(32, 2))

local criterion = nn.CrossEntropyLoss()
local optimizer = optim.Adam(model:parameters(), { lr = 0.01 })

for epoch = 1, 100 do
  local logits = model(inputs)
  local loss = criterion(logits, labels)

  optimizer:zero_grad()
  loss:backward()
  optimizer:step()
end
```

`torch.nn` and `torch.optim` are also reachable as `torch.nn` / `torch.optim`
(lazy-loaded), but requiring them directly is the clearest style.

## Modules

Use `nn.Module` as the base class:

```lua
local nn = require("torch.nn")

local Scale = nn.Module.class("Scale")

function Scale.new(factor)
  local self = setmetatable(nn.Module.new(), Scale)
  self.factor = factor or 1
  return self
end

function Scale:forward(input)
  return input:mul(self.factor)
end
```

An instance is callable (`module(x)` calls `forward`) and supports:

| Method | Meaning |
| --- | --- |
| `module:forward(x)` | compute the output (autograd records the graph) |
| `module(x)` | same, via `__call` |
| `module:parameters()` | array of parameter tensors (recursive) |
| `module:named_parameters(prefix?)` | table `name -> tensor` |
| `module:named_buffers(prefix?)` | running statistics and other buffers |
| `module:zero_grad()` | zero all parameter gradients |
| `module:train(mode?)` / `module:eval()` | switch training mode (recursive) |
| `module:to(dtype)` | convert parameters/buffers, preserving `requires_grad` |
| `module:state_dict()` | snapshot `name -> tensor` (detached **clones**) |
| `module:load_state_dict(dict, strict?)` | copy values back; strict by default |
| `module:register_parameter(name, t)` | register a trainable tensor |
| `module:register_buffer(name, t)` | register a non-trainable tensor |
| `module:register_module(name, m)` | register a child module |

Parameters are registered with `requires_grad = true` (floating dtypes only).
In-place edits to parameters are rejected while they are leaves with gradients,
exactly like PyTorch; use `torch.no_grad(function() ... end)` for initialisation.

`state_dict` returns **clones**, not live views, so a snapshot is not corrupted
when training continues. This is slightly safer than PyTorch's shallow
references.

### Module hooks

```lua
local pre = module:register_forward_pre_hook(function(module, ...)
  return ...                       -- nil keeps the inputs
end)
local post = module:register_forward_hook(function(module, input, output)
  return output                    -- nil keeps the output
end)
local backward = module:register_full_backward_hook(
  function(module, grad_input, grad_output)
    return grad_input:mul(0.5)     -- nil keeps grad_input
  end)
pre:remove()  post:remove()  backward:remove()
```

`register_backward_hook` is available as an alias of
`register_full_backward_hook` for legacy code. `Module:compile()` is a no-op
returning the module.

Each registration returns a handle with an idempotent `remove()`; the handle
keeps the module alive. Hooks run in registration order, and hooks of the same
kind chain: a forward pre-hook's return value becomes the next one's input.

Forward pre-hooks run before `forward`. They receive the module followed by the
forward arguments: with a single argument that argument is passed directly,
otherwise a 1-based list table (with an `n` field) of all arguments is passed.
Returning `nil` keeps the arguments; returning any other values replaces them.

Forward hooks run after `forward` and before the call returns. They receive
`(module, input, output)` using the same single-versus-list convention, and may
also return multiple values to replace multiple outputs. Returning `nil` keeps
the output.

Full backward hooks run during the backward pass and receive
`(module, grad_input, grad_output)`: `grad_output` is the gradient of the
module's output and `grad_input` the gradient about to flow into its input.
Returning a `Tensor` replaces `grad_input`; `nil` keeps it. Several hooks chain
in registration order. If the module has no differentiable Tensor input,
`grad_input` is `nil` and returning a non-nil value is an error.

Limitations compared with PyTorch:

- Only modules with a single Tensor input and a single Tensor output are
  supported; `forward` raises for any other shape.
- Hooks apply to the most recent forward only, and only when
  `torch.is_grad_enabled()` at call time.
- The internal tensor hooks are released when the backward pass ends, so a
  second backward with `retain_graph` does not fire the module hook again.
- If `forward` does not actually use the Tensor input, the input hook never
  runs and the user hook is not called. PyTorch inserts a dedicated node and
  still calls it.

Modules without hooks call `forward` directly, so no overhead is paid for
modules that do not use hooks.

## Weight initialization

```lua
nn.init.uniform_(t, low?, high?)
nn.init.constant_(t, value)   nn.init.zeros_(t)   nn.init.ones_(t)
nn.init.xavier_uniform_(t, gain?)   nn.init.xavier_normal_(t, gain?)
nn.init.kaiming_uniform_(t, a?, mode?, nonlinearity?)
nn.init.kaiming_normal_(t, a?, mode?, nonlinearity?)
nn.init.orthogonal_(t, gain?)
nn.init.trunc_normal_(t, mean?, std?, a?, b?)
nn.init.dirac_(t, groups?)
nn.init.sparse_(t, sparsity, std?)
nn.init.eye_(t)
nn.init.calculate_gain(nonlinearity, param?)
```

Xavier and kaiming infer `fan_in`/`fan_out` from the first two dimensions and
the remaining receptive field. Kaiming defaults to `fan_in` and
`"leaky_relu"`. Orthogonal initialization uses a reduced QR decomposition and
supports square or rectangular tensors. `trunc_normal_` draws from a normal
distribution truncated to `[a, b]` (`a`/`b` default to `mean ± 2*std`) by
drawing from the truncated range directly rather than by rejection sampling, so
it always terminates; `float16`/`float32`/`float64` tensors are accepted.
`dirac_` fills the center of the first `min(out/groups, in)` channels of every
group with ones on the identity diagonal for 3-D to 5-D weight tensors; the
remaining entries are zeroed. `sparse_` draws values from `N(0, std^2)` and then
zeroes `ceil(sparsity * rows)` random rows in each column of a 2-D tensor.
`eye_` fills a 2-D tensor with the identity. All initializers run under
`torch.no_grad`.

## Built-in modules

| Module | Signature |
| --- | --- |
| `nn.Linear(in, out, bias?)` | affine transform over the last dimension |
| `nn.Conv2d(in, out, kernel, opts?)` | 2-D convolution, NCHW, groups supported |
| `nn.Conv1d(in, out, kernel, opts?)` | 1-D convolution, NCL |
| `nn.Conv3d(in, out, kernel, opts?)` | 3-D convolution, NCDHW |
| `nn.ConvTranspose1d(in, out, kernel, opts?)` | 1-D transposed convolution |
| `nn.ConvTranspose3d(in, out, kernel, opts?)` | 3-D transposed convolution |
| `nn.MaxPool2d(kernel, stride?, padding?, dilation?, ceil_mode?)` | max pooling |
| `nn.AvgPool2d(kernel, stride?, padding?, ceil_mode?, count_include_pad?)` | average pooling |
| `nn.AdaptiveAvgPool2d(1)` | global average pooling |
| `nn.MaxPool1d(kernel, stride?, padding?, dilation?, ceil_mode?)` | max pooling for NCL |
| `nn.AvgPool1d(kernel, stride?, padding?, ceil_mode?, count_include_pad?)` | average pooling for NCL |
| `nn.AdaptiveAvgPool1d(output_size)` | adaptive average pooling for NCL |
| `nn.AdaptiveMaxPool1d(output_size)` | adaptive max pooling for NCL |
| `nn.AdaptiveMaxPool2d(output_size)` | adaptive max pooling for NCHW |
| `nn.AdaptiveAvgPool3d(output_size)` | adaptive average pooling for NCDHW |
| `nn.AdaptiveMaxPool3d(output_size)`
| `nn.FractionalMaxPool2d(kernel_size, output_size, return_indices?, random_samples?)` | fractional max pooling over NCHW |
| `nn.FractionalMaxPool3d(kernel_size, output_size, return_indices?, random_samples?)` | fractional max pooling over NCDHW | | adaptive max pooling for NCDHW |
| `nn.MaxPool3d(kernel, stride?, padding?, dilation?, ceil_mode?)` | max pooling for NCDHW |
| `nn.AvgPool3d(kernel, stride?, padding?, ceil_mode?, count_include_pad?)` | average pooling for NCDHW |
| `nn.LPPool1d(norm_type, kernel, stride?, padding?, ceil_mode?)` | Lp pooling for NCL |
| `nn.LPPool2d(norm_type, kernel, stride?, padding?, ceil_mode?)` | Lp pooling over the kernel |
| `nn.LPPool3d(norm_type, kernel, stride?, padding?, ceil_mode?)` | Lp pooling for NCDHW |
| `nn.Unfold(kernel, dilation?, padding?, stride?)` | sliding NCHW blocks |
| `nn.Fold(output_size, kernel, dilation?, padding?, stride?)` | inverse of unfold |
| `nn.MaxUnpool1d/2d/3d(kernel, stride?, padding?)` | scatter pooled values by indices |
| `nn.MaxPool1d/2d/3d(..., return_indices?)` | return values and flat indices |
| `nn.BatchNorm2d(features, opts?)` | `eps`, `momentum`, `affine`, `track_running_stats` |
| `nn.BatchNorm1d(features, opts?)` | NC/NCL batch normalization |
| `nn.BatchNorm3d(features, opts?)` | NCDHW batch normalization |
| `nn.InstanceNorm2d(features, opts?)` | per-sample/channel normalization; unbatched CHW also accepted |
| `nn.InstanceNorm1d(features, opts?)` | per-sample/channel NC/NCL normalization |
| `nn.InstanceNorm3d(features, opts?)` | per-sample/channel NCDHW normalization |
| `nn.LocalResponseNorm(size?, alpha?, beta?, k?)` | channel-window LRN |
| `nn.CrossMapLRN2d(size?, alpha?, beta?, k?)` | cross-map LRN alias |
| `nn.LayerNorm(normalized_shape, opts?)` | `eps`, `elementwise_affine`; normalizes trailing dims |
| `nn.RMSNorm(normalized_shape, opts?)` | `eps` (default `1e-6`), `elementwise_affine`; `x / rms(x) * weight` on trailing dims |
| `nn.GroupNorm(num_groups, channels, opts?)` | `eps`, `affine`; normalizes channel groups in NCHW |
| `nn.ConvTranspose2d(in, out, kernel, stride, padding, output_padding, groups, bias?)` | transposed convolution; output padding must be smaller than stride |
| `nn.Embedding(num_embeddings, dim, opts?)` | 1-based index lookup; `padding_idx` (table key, negative counts from the end, or a bare number as 3rd argument) zeroes that row and keeps its gradient zero |
| `nn.EmbeddingBag(num_embeddings, dim, opts?)` | bag lookup with `mode = "sum"`/`"mean"`/`"max"`, optional `padding_idx`, `offsets` for 1-D inputs and `include_last_offset` |
| `nn.Dropout(p?, inplace?)` | inverted dropout |
| `nn.Dropout1d(p?, inplace?)` | drops whole CL/NCL channels |
| `nn.Dropout2d(p?, inplace?)` | drops whole CHW/NCHW channels |
| `nn.Dropout3d(p?, inplace?)` | drops whole CDHW/NCDHW channels |
| `nn.AlphaDropout(p?, inplace?)` | SELU-preserving elementwise dropout |
| `nn.FeatureAlphaDropout(p?, inplace?)` | SELU-preserving channel dropout |
| `nn.ReLU(inplace?)` | rectifier |
| `nn.LeakyReLU(slope?, inplace?)` | leaky rectifier |
| `nn.PReLU(num_parameters?, init?)` | learned per-channel slope; default 1 (shared) or the channel count, `init` default `0.25` |
| `nn.GLU(dim?)` | gated linear unit; halves `dim` (default `-1`) into `a * sigmoid(b)` |
| `nn.Sigmoid()` / `nn.Tanh()` | elementwise activations |
| `nn.Softplus(beta?, threshold?)` | default `beta = 1`, `threshold = 20` |
| `nn.ELU(alpha?, inplace?)` | default `alpha = 1` |
| `nn.SELU(inplace?)` | scaled exponential linear unit |
| `nn.SiLU(inplace?)` | `x * sigmoid(x)` |
| `nn.GELU(approximate?)` | exact `erf` form or `"tanh"` approximation |
| `nn.Hardsigmoid(inplace?)` | `clamp(x + 3, 0, 6) / 6` |
| `nn.Hardswish(inplace?)` | `x * hardsigmoid(x)` |
| `nn.Softsign()` | `x / (1 + |x|)` |
| `nn.ReLU6(inplace?)` | `clamp(x, 0, 6)` |
| `nn.Mish(inplace?)` | `x * tanh(softplus(x))` |
| `nn.Hardtanh(min_val?, max_val?, inplace?)` | defaults `-1`, `1` |
| `nn.CELU(alpha?, inplace?)` | `max(0, x) + min(0, alpha*(exp(x/alpha)-1))` |
| `nn.Softmin(dim?)` | softmax of the negated input |
| `nn.LogSigmoid()` | numerically stable `log(sigmoid(x))` |
| `nn.Threshold(threshold?, value?, inplace?)` | replaces values `<= threshold` with `value` |
| `nn.Softmax(dim?)` / `nn.LogSoftmax(dim?)` | default dim is the last one |
| `nn.Softmax2d()` | channel softmax for CHW/NCHW inputs |
| `nn.Bilinear(in1, in2, out, bias?)` | bilinear form on two 2-D inputs |
| `nn.MultiheadAttention(embed_dim, num_heads, opts?)` | PyTorch-compatible multi-head attention; see below |
| `nn.TransformerEncoderLayer(d_model, nhead, opts?)` | self-attention + feed-forward block; see below |
| `nn.TransformerDecoderLayer(d_model, nhead, opts?)` | self-attention, cross-attention and feed-forward block; see below |
| `nn.TransformerEncoder(layer, num_layers, opts?)` | stack of independent encoder layers, optional final norm |
| `nn.TransformerDecoder(layer, num_layers, opts?)` | stack of independent decoder layers, optional final norm |
| `nn.Transformer(opts?)` | encoder + decoder model with PyTorch defaults; see below |
| `nn.Flatten(start_dim?, end_dim?)` | defaults `start_dim = 2`, `end_dim = -1` |
| `nn.Unflatten(dim, sizes)` | inverse of flatten; one `-1` size may be inferred |
| `nn.PixelShuffle(upscale_factor)` | rearranges `C*r^2` channels into `r x r` blocks |
| `nn.PixelUnshuffle(downscale_factor)` | inverse of PixelShuffle |
| `nn.ChannelShuffle(groups)` | interleaves channel groups in NCHW |
| `nn.Upsample(opts?)` | resizes 3-D–5-D inputs; see `F.interpolate` below |
| `nn.ZeroPad1d(padding)` | zero padding on the last dimension |
| `nn.ZeroPad2d(padding)` | zero padding with a number or four values |
| `nn.ZeroPad3d(padding)` | zero padding on the last three dimensions |
| `nn.ConstantPad1d(padding, value?)` | pads the last dimension |
| `nn.ConstantPad2d(padding, value?)` | pads the last two dimensions |
| `nn.ReflectionPad1d(padding)` | reflects the last dimension without repeating the edge |
| `nn.ReflectionPad2d(padding)` | reflects the last two dimensions |
| `nn.ReflectionPad3d(padding)` | reflects the last three dimensions |
| `nn.CircularPad3d(padding)` | circular padding on the last three dimensions |
| `nn.ReplicationPad2d(padding)` | repeats border values on the last two dimensions |
| `nn.ReplicationPad1d(padding)` | repeats border values on the last dimension |
| `nn.CircularPad1d(padding)` | wraps the last dimension |
| `nn.CircularPad2d(padding)` | wraps the last two dimensions |
| `nn.ConstantPad3d(padding, value?)` | pads the last three dimensions |
| `nn.ReplicationPad3d(padding)` | repeats border values on the last three dimensions |
| `nn.Identity()` | pass-through |
| `nn.CosineSimilarity(dim?, eps?)` | cosine similarity along `dim` (default 1) |
| `nn.PairwiseDistance(p?, eps?, keepdim?)` | pairwise p-distance along the last dimension |

The constant padding modules (`ZeroPad2d`, `ConstantPad1d`, `ConstantPad2d`,
`ConstantPad3d`) delegate to `F.pad`. Reflection, replication, and circular
padding keep Lua implementations because they accept low-rank inputs that
ATen's non-constant padding rejects.

Containers:

```lua
local model = nn.Sequential(
  nn.Conv2d(1, 8, 3, { padding = 1 }),
  nn.ReLU(),
  nn.MaxPool2d(2),
  nn.Flatten(),
  nn.Linear(8 * 4 * 4, 10))

model:add(nn.Dropout(0.2))     -- append a module
```

`module:add_module(name, child)` registers a child, `module:get_submodule("a.b")`
walks a dotted path, and `children()`, `modules()`, and `named_modules(prefix?)`
enumerate the tree (root included in `modules()`/`named_modules()`).
`get_parameter("a.weight")`/`get_buffer("a.running")` resolve dotted leaves;
`named_children()` and `buffers()` expose the corresponding collections.
`Module:register_full_backward_pre_hook(fn)` adds a removable hook that runs
with `grad_output` before backward hooks; `Module:share_memory()` is a
single-process compatibility no-op.
`F.rms_norm(x, normalized_shape, weight?, eps?)` normalizes by root mean
square, and `torch.rms_norm` exposes the same operation at top level.
`torch.gumbel_softmax`, `torch.lp_pool1d`/`lp_pool2d`/`lp_pool3d`,
`torch.scaled_dot_product_attention`, and `torch.upsample` alias the
functional helpers. `nn.utils.prune.random_structured` prunes whole
structures along a dimension, and `nn.utils.parametrize.cached(fn)` runs a
callback (eager parametrizations need no cache). `nn.init.normal_(tensor, mean?, std?)` fills with normal samples.
`nn.utils.skip_init(module_cls, ...)` constructs a module and replaces its
parameters with uninitialized tensors (constructors still run first).
`nn.utils.prune` exposes `random_unstructured`, `l1_unstructured`,
`ln_structured`, `global_unstructured`, `custom_from_mask`, `remove`, and
`is_pruned` for in-place weight pruning.
`parametrize.reparametrize(module)` recomputes all parametrized tensors on
demand. `nn.utils.orthogonal(module, name?)`/`remove_orthogonal` install an
eager QR-based orthogonal weight parametrization, and
`nn.utils.parametrizations` exposes `weight_norm`, `spectral_norm`, and
`orthogonal` wrappers. `nn.register_module_forward_pre_hook(fn)` and
`nn.register_module_forward_hook(fn)` attach/remove global hooks that run
for every module call. `nn.register_module_full_backward_hook(fn)` and
`nn.register_module_full_backward_pre_hook(fn)` provide the corresponding
global backward hooks. `Module:extra_repr()` customizes `format()`, and
`Module:set_submodule(target, module)` replaces a nested module by dotted path. `state_dict(destination?, prefix?, keep_vars?)` supports filling an existing
table, key prefixes, and live parameter references.
`load_state_dict(state, strict?, assign?)` can replace parameter/buffer
tensors directly when `assign=true`.
`register_state_dict_pre_hook`, `register_state_dict_post_hook`,
`register_load_state_dict_pre_hook`, and `register_load_state_dict_post_hook`
attach removable state-dict hooks; `nn.utils.stateless.functional_call(module,
parameters, buffers, ...)` evaluates a module with temporary tensors.
`module:double()`, `half()`, `float()`, `type(dtype)`, and the CPU-only
`cpu()` no-op convert parameters and buffers recursively. `register_module`
aliases `add_module`; `_apply(fn)` traverses children before the parent;
`get_extra_state`/`set_extra_state` store auxiliary state; `to_empty(device?)`
is a CPU-only no-op.

`nn.Hardshrink(lambd?)`, `nn.Softshrink(lambd?)`, and `nn.Tanhshrink()` wrap
the corresponding functional shrink operators.

`nn.AdaptiveLogSoftmaxWithLoss(in_features, n_classes, cutoffs, options?)`
computes class log-probabilities through a shortlist head and clustered tail
projections.

`nn.SyncBatchNorm(features, opts?)` aliases single-process batch normalization
and provides `SyncBatchNorm.convert_sync_batchnorm(module)`.
`nn.LazyInstanceNorm1d/2d/3d(options?)` infer channels on first use.

`nn.LazyLinear(out_features, bias?)`, `nn.LazyConv1d/2d/3d(out_channels, ...)`,
`nn.LazyConvTranspose1d/2d/3d(...)`, and `nn.LazyBatchNorm1d/2d/3d(options?)`
infer input features/channels on the first forward and then behave like their
concrete counterparts.

`nn.ModuleList({m1, m2})` stores modules for manual iteration
(`list:get(1)`, `#list:parameters()`); `nn.ModuleDict({name = module, ...})`
does the same by string key (`dict:get("name")`, `dict:set("name", module)`).

`nn.Parameter(tensor, requires_grad?)` clones a tensor and enables gradients,
providing a PyTorch-style entry point for bare parameters.

`nn.ParameterList({p1, p2})` and `nn.ParameterDict({name = p, ...})` register
bare tensors as parameters without defining a `forward`; use them inside a
module that owns the logic:

```lua
local params = nn.ParameterList({ torch.rand(3, 4), torch.rand(4) })
params:append(torch.rand(4))   -- one tensor or a table of tensors
params:size()                  -- number of parameters
params:get(1)                  -- 1-based; negative indices count from the end
params:items()                 -- array of tensors in registration order

local dict = nn.ParameterDict({ weight = torch.rand(2, 2) })
dict:set("bias", torch.rand(2))   -- replaces an existing key or appends
dict:get("bias")                  -- nil for an unknown key
dict:keys()                       -- keys in insertion order
dict:items()                      -- array of {key, tensor} pairs
```

Both are `nn.Module`s, so `parameters()`, `to(dtype)` and `state_dict()` see
them. The tensors sit under a synthetic child module, so state-dict keys look
like `"1.1"`, `"1.2"` … for a parameter list and `"1.<key>"` for a parameter
dictionary (1-based, unlike PyTorch's `"0.…"`). Containers have no `__len` or
`__pairs` metamethods; call `size()`, `items()` and `keys()`.

`Conv2d` options can be a table (`{stride = 2, padding = 1, dilation = 1,
groups = 1, bias = true}`) or positional arguments. Kernel, stride, padding and
dilation accept a number or `{height, width}`.

## Data loading

`torch.utils.data` ships in-memory datasets, index views (`Subset`,
`random_split`), samplers and a batcher. The full option,
iterator-lifecycle, worker, and limit reference is in [docs/data.md](data.md).
A quick example:

```lua
local data = require("torch.utils.data")

local dataset = data.TensorDataset(inputs, labels)   -- same first dimension
local loader = data.DataLoader(dataset, {
  batch_size = 64,
  shuffle = true,
  drop_last = false,
  num_workers = 2,      -- cooperative coroutine workers
  prefetch = 4,         -- prepared batches ahead of the current batch
  seed = 42,            -- optional deterministic shuffle
})

for batch_inputs, batch_labels in loader:iter() do
  local loss = criterion(model(batch_inputs), batch_labels)
  optimizer:zero_grad()
  loss:backward()
  optimizer:step()
end
```

- `dataset:size()` and `dataset:get(index)` (1-based) define a custom dataset.
- Datasets may implement `dataset:batch(indices)` to return a whole batch
  (TensorDataset uses `index_select`, avoiding per-sample overhead).
- Without `seed`, shuffling uses the global RNG; call `torch.manual_seed` for
  reproducibility. With `seed`, shuffling is deterministic per loader, does not
  consume the global RNG, advances to a new order each epoch, and replays the
  same sequence of epochs when given the same seed.
- `drop_last` discards an incomplete final batch; `loader:num_batches()` gives
  the number of batches per epoch, also when a `batch_sampler` is used.
- `num_workers` and `prefetch` do not change batch order. `prefetch` is bounded:
  at most `prefetch + 1` batches are held, and `0` disables look-ahead.
- Optional `sampler`, `batch_sampler` and `collate_fn` replace shuffle/batching
  and the default stacking; `data.Subset` and `data.random_split` carve
  train/validation splits out of one dataset. See
  [docs/data.md](data.md#samplers).
- There are no built-in image/text datasets yet; build tensors and wrap them.

Workers are Lua coroutines, not OS threads or processes. LuaJIT executes one Lua
coroutine at a time, so workers do not run in parallel with each other or with
training. A worker yields exactly one prepared batch per resume; this hides
batch preparation behind the loader's own control flow and avoids locks, copied
Lua states, and IPC, but a long native ATen call cannot overlap with worker
work. Iterators close automatically when an epoch is exhausted or a worker
fails. Call `iterator:close()` (or `loader:close()`) when leaving a loop early.
Worker errors are re-raised in batch order with the failing worker and batch in
the message.

## Losses

| Module | Notes |
| --- | --- |
| `nn.MSELoss(reduction?)` | mean over all elements by default |
| `nn.L1Loss(reduction?)` | |
| `nn.CrossEntropyLoss(options?)` | log-softmax + NLL; targets are **1-based**; supports `weight`, `ignore_index`, `label_smoothing` |
| `nn.NLLLoss(options?)` | input is already log-probabilities; supports `weight`, `ignore_index` |
| `nn.BCEWithLogitsLoss(reduction?)` | numerically stable binary cross entropy |
| `nn.BCELoss(reduction?)` | probabilities, clamped to avoid logs of zero |
| `nn.SmoothL1Loss(reduction?, beta?)` | beta defaults to 1 |
| `nn.HuberLoss(reduction?, delta?)` | delta defaults to 1 |
| `nn.MarginRankingLoss(margin?, reduction?)` | ranking margin, default 0 |
| `nn.CosineEmbeddingLoss(margin?, reduction?)` | 2-D embeddings plus ±1 targets |
| `nn.TripletMarginLoss(margin?, p?, eps?, reduction?)` | anchor/positive/negative distances; defaults 1, 2, 1e-6 |
| `nn.PoissonNLLLoss(reduction?, log_input?, full?, eps?)` | Poisson negative log-likelihood |
| `nn.KLDivLoss(reduction?, log_target?)` | pointwise KL divergence |
| `nn.HingeEmbeddingLoss(margin?, reduction?)` | ±1 pair hinge loss |
| `nn.SoftMarginLoss(reduction?)` | `softplus(-y*x)` |
| `nn.MultiLabelSoftMarginLoss(reduction?)` | per-label binary cross entropy |
| `nn.MultiMarginLoss(p?, margin?, reduction?)` | multi-class margin loss |
| `nn.MultiLabelMarginLoss(reduction?)` | multi-label margin loss |
| `nn.GaussianNLLLoss(reduction?, full?, eps?)` | Gaussian negative log-likelihood |
| `nn.TripletMarginWithDistanceLoss(margin?, distance?, swap?, reduction?)` | triplet loss with a distance callback |
| `nn.CTCLoss(blank?, reduction?, zero_infinity?)` | CTC connectionist temporal classification loss |

`reduction` is `"mean"` (default), `"sum"` or `"none"`. The classification
losses accept `weight` (one value per class), `ignore_index` (a 1-based label to
skip), and `CrossEntropyLoss` also accepts `label_smoothing` in `[0, 1]`.
The weighted/ignore/smoothing path is implemented in Lua on 2-D logits and
log-probabilities; the default path keeps the fused C kernel.

`SmoothL1Loss` and `HuberLoss` operate elementwise on broadcastable inputs.
`MarginRankingLoss` takes two score tensors plus a ±1 target tensor.
`CosineEmbeddingLoss` expects 2-D `(N, D)` embeddings and one ±1 target per
row. `TripletMarginLoss` computes `max(0, d(a,p) - d(a,n) + margin)` along the
last dimension.

`PoissonNLLLoss` defaults to log-input form and optionally adds the Stirling
term; `KLDivLoss` treats zeros specially and supports log-target inputs.
`HingeEmbeddingLoss` uses the supplied margin for negative pairs.
`SoftMarginLoss` is `softplus(-y*x)`, and `MultiLabelSoftMarginLoss` averages
per-label binary cross entropy with logits.

`nn.Softmax` and `nn.LogSoftmax` use fused fast-math kernels (float32/float64)
for any dimension by moving that dimension last, making the layout contiguous,
and moving the result back. The default last-dimension path avoids the copies.
`CrossEntropyLoss` on 2D float32/64 logits with mean/sum reduction uses a fused
fast-math path when the class count is at most 4096; larger classifiers fall
back to ATen.

`MSELoss` and `L1Loss` use the fused one-pass reductions when input and target
have the same shape and float32/float64 dtype (and reduction is not `"none"`).
Broadcasting or unsupported layouts fall back to the ATen loss. This makes the
common regression losses trainable without materialising the elementwise error
tensor.

### Class labels are 1-based

`argmax` returns 1-based indices, and cross entropy expects 1-based labels:

```lua
local target = torch.LongTensor({1, 3, 2})
local loss = nn.CrossEntropyLoss()(logits, target)
local predicted = logits:argmax(2)          -- also 1-based
```

Internally the labels are shifted by one before calling ATen. This matches
Torch7's `ClassNLLCriterion` and keeps Lua code free of off-by-one conversions.

## Functional API

`nn.functional` exposes the stateless versions:

```lua
local F = require("torch.nn").functional

F.linear(x, weight, bias)
F.relu(x, inplace)
F.leaky_relu(x, slope, inplace)
F.sigmoid(x)   F.tanh(x)
F.softplus(x, beta, threshold)
F.elu(x, alpha, inplace)   F.selu(x, inplace)   F.silu(x, inplace)
F.gelu(x, approximate)
F.hardsigmoid(x, inplace)  F.hardswish(x, inplace)  F.softsign(x)
F.hardtanh(x, min_val?, max_val?, inplace?)  F.celu(x, alpha?, inplace?)
F.softmin(x, dim?)  F.logsigmoid(x)  F.threshold(x, threshold?, value?, inplace?)
F.mish(x)  F.relu6(x, inplace?)
F.relu_/relu6_/hardtanh_/leaky_relu_/elu_/selu_/celu_/silu_/hardswish_/
mish_/hardsigmoid_/softplus_/softsign_/tanhshrink_/hardshrink_/softshrink_/
threshold_/logsigmoid_ (in-place variants)
F.prelu(x, weight)  F.rrelu(x, lower?, upper?, training?, inplace?)
F.glu(x, dim?)  F.gumbel_softmax(logits, tau?, hard?, dim?)
F.cosine_similarity(x1, x2, dim?, eps?)  F.pairwise_distance(x1, x2, p?, eps?, keepdim?)
F.pdist(x, p?)  F.cdist(x1, x2, p?)
F.softmax(x, dim)   F.log_softmax(x, dim)
F.conv2d(x, weight, bias, stride, padding, dilation, groups)
F.conv1d(x, weight, bias?, stride?, padding?, dilation?, groups?)
F.conv3d(x, weight, bias?, stride?, padding?, dilation?, groups?)
F.conv_transpose1d(x, weight, bias?, stride?, padding?, output_padding?, groups?, dilation?)
F.conv_transpose3d(x, weight, bias?, stride?, padding?, output_padding?, groups=1, dilation?)
F.max_pool2d(x, kernel, stride, padding, dilation, ceil_mode)
F.max_pool1d(x, kernel, stride?, padding?, dilation?, ceil_mode?)
F.avg_pool1d(x, kernel, stride?, padding?, ceil_mode?, count_include_pad?)
F.adaptive_avg_pool1d(x, output_size)
F.adaptive_max_pool2d(x, output_size)
F.lp_pool2d(x, norm_type, kernel, stride?, padding?, ceil_mode?)
F.lp_pool1d(x, norm_type, kernel, stride?, padding?, ceil_mode?)
F.adaptive_avg_pool3d(x, output_size) / F.adaptive_max_pool3d(x, output_size)
F.max_pool3d(x, kernel, stride?, padding?, dilation?, ceil_mode?)
F.avg_pool3d(x, kernel, stride?, padding?, ceil_mode?, count_include_pad?)
F.lp_pool3d(x, norm_type, kernel, stride?, padding?, ceil_mode?)
F.adaptive_avg_pool2d(x, 1)
F.mse_loss(x, target, reduction)
F.l1_loss(x, target, reduction)
F.cross_entropy(x, target, reduction)
F.nll_loss(x, target, reduction)
F.binary_cross_entropy_with_logits(x, target, reduction)
F.binary_cross_entropy(x, target, reduction)   -- probabilities
F.multi_margin_loss(x, target, p?, margin?, reduction?)
F.multilabel_margin_loss(x, target, reduction?)
F.gaussian_nll_loss(x, target, variance, reduction?, full?, eps?)
F.triplet_margin_with_distance_loss(a, p, n, margin?, distance?, swap?, reduction?)
F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank?, reduction?, zero_infinity?)
F.multi_head_attention_forward(query, key, value, embed_dim, num_heads, in_proj_weight, in_proj_bias?, bias_k?, bias_v?, add_zero_attn?, dropout_p?, out_proj_weight?, out_proj_bias?, training?, key_padding_mask?, need_weights?, attn_mask?, use_separate_proj_weight?, q_proj_weight?, k_proj_weight?, v_proj_weight?, static_k?, static_v?, average_attn_weights?)
-- honors bias_k/bias_v, add_zero_attn, static_k/static_v, and pads masks for extras
F.unfold(x, kernel, dilation?, padding?, stride?)
F.pixel_shuffle(x, r) / F.pixel_unshuffle(x, r) / F.channel_shuffle(x, groups)
F.max_pool1d/2d/3d(..., return_indices?) / F.max_pool1d/2d/3d_with_indices(...)
F.adaptive_max_pool2d/3d(x, output_size, return_indices?)
F.adaptive_max_pool1d/2d/3d_with_indices(x, output_size)
F.assert_int_or_pair(arg, name, message?)
F.linear_cross_entropy(input, weight, target, opts?)
F.max_unpool1d/2d/3d(x, indices, output_size, kernel?, stride?, padding?)
F.layer_norm(x, normalized_shape, weight?, bias?, eps?)
F.group_norm(x, groups, weight?, bias?, eps?)
F.instance_norm(x, running_mean?, running_var?, weight?, bias?, ...)
F.batch_norm(x, running_mean?, running_var?, weight?, bias?, training?, momentum?, eps?)
F.local_response_norm(x, size, alpha?, beta?, k?)
F.softmax2d(x, dim?) / F.normalize(x, p?, dim?, eps?)
F.one_hot(labels, num_classes?) / F.embedding(indices, weight, ...)
F.embedding_bag(indices, weight, offsets?, ..., mode?)
F.upsample(x, size?, scale_factor?, mode?, align_corners?)
F.upsample_nearest(x, size?, scale_factor?) / F.upsample_bilinear(...) / F.upsample_bicubic(...)
F.upsample_linear1d(...) / F.upsample_trilinear3d(...)
F.fractional_max_pool2d(x, output_size, random_samples?) / F.fractional_max_pool3d(...)
F.fractional_max_pool2d_with_indices(x, output_size, random_samples?) / F.fractional_max_pool3d_with_indices(...)
F.reflection_pad3d(x, pad) / F.replication_pad3d(x, pad) / F.circular_pad(x, pad)
F.constant_pad_nd(x, pad, value?) / F.reflection_pad1d/2d(x, pad) / F.replication_pad1d/2d(x, pad)
F.hardshrink(x, lambd?) / F.softshrink(x, lambd?) / F.tanhshrink(x)
F.bilinear(x1, x2, weight, bias?)
F.unflatten(x, dim, sizes)
F.affine_grid(theta, size, align_corners?) / F.grid_sample(x, grid, mode?, padding_mode?, align_corners?)
F.dropout(x, p, training, inplace)
F.dropout1d/2d/3d(x, p, training, inplace)
F.dropout_/dropout1d_/dropout2d_/dropout3d_/alpha_dropout_ (in-place variants)
F.adaptive_max_pool1d(x, output_size, return_indices?)
F.alpha_dropout(x, p, training, inplace) / F.feature_alpha_dropout(...)
F.pad(x, pad, mode?, value?)   -- pad order: last dim first; opts table also
F.interpolate(x, opts)         -- nearest/linear/bilinear/bicubic/trilinear
F.scaled_dot_product_attention(q, k, v, opts?)  -- see below
```

`F.pad` accepts a mode of `"constant"` (default), `"reflect"`, `"replicate"`,
or `"circular"`, plus a value for constant padding. The pad table lists the
last dimension first and may also be passed inside an options table
(`{ mode = ..., value = ... }`). Constant padding works at any rank and with
negative pads that crop. ATen's non-constant padding requires a 2-D–5-D input
with one or two unpadded leading dimensions; the reflection, replication, and
circular modules keep Lua implementations so they still accept low-rank inputs.

`F.interpolate(x, opts)` requires exactly one of `opts.size` or
`opts.scale_factor`, each a number or a table with one entry per spatial
dimension. `opts.mode` is `"nearest"` (3-D–5-D), `"linear"` (3-D),
`"bilinear"` or `"bicubic"` (4-D), or `"trilinear"` (5-D); the default is
`"nearest"`. `opts.align_corners` is accepted only by the linear modes, where
it defaults to `false`, and is an error for `nearest`. With `scale_factor`
the output size is `floor(input_size * scale)`; passing
`recompute_scale_factor = true` drops the user scale so the kernel derives it
from that integer size instead, and combining it with an explicit `size` is an
error. Mode `"area"` is not implemented because ATen has no area upsample
kernel and this repository's `adaptive_avg_pool*` only supports `1x1`
outputs. `antialias` is not supported.

`nn.Upsample(opts)` accepts the same `size`, `scale_factor`, `mode`, and
`align_corners` fields and delegates its forward pass to `F.interpolate`.

### Attention

`F.scaled_dot_product_attention(q, k, v, opts?)` follows PyTorch's composed
implementation. Inputs are `(..., L, E)` and `(..., S, E)` and broadcast on
their leading dimensions; `opts` accepts `attn_mask`, `dropout_p`, `is_causal`
and `scale`. A floating mask is added to the logits; a boolean mask disallows
the `true` positions. `is_causal` cannot be combined with `attn_mask` and is
top-left aligned: query row `i` attends to key columns `j <= i`, so `L == S`
gives the usual triangular mask and unequal lengths keep the triangle anchored
at the top-left. `dropout_p` is applied whenever it is positive — the
functional has no training flag. Fully masked rows produce NaN, unlike fused
kernels that return zero; call `nan_to_num()` when that matters.

`nn.MultiheadAttention(embed_dim, num_heads, opts?)` uses the same weights as
PyTorch: `in_proj_weight` `(3E, E)` and `in_proj_bias` `(3E)`, split into
`q_proj_weight`, `k_proj_weight` and `v_proj_weight` when `kdim` or `vdim`
differs from `embed_dim`, plus `out_proj`. Options are `dropout` (default 0),
`bias` (default `true`), `add_bias_kv`, `add_zero_attn`, `kdim`, `vdim` and
`batch_first` (default `false`). Inputs are `(L, N, E)` by default or
`(N, L, E)` with `batch_first`; only 3-D inputs are accepted. The forward
options are `key_padding_mask` `(N, S)` (boolean, `true` ignores the key for
that sample), `attn_mask` (boolean or additive), `need_weights` (default
`true`) and `average_attn_weights` (default `true`). An `attn_mask` is `(L, S)`
or 3-D `(N*H, L, S)` / `(1, L, S)`; an additive mask is added to the logits
and a boolean mask disallows its `true` positions. Both masks may be passed
together and are applied independently: a key blocked by either mask gets
zero attention weight. It returns `(output, weights)` with
weights `(N, L, S)`, or per head `(N, H, L, S)` when averaging is disabled;
`need_weights = false` returns `nil` for the second result.

```lua
local nn = require("torch.nn")
local F = nn.functional

local mha = nn.MultiheadAttention(8, 2, { batch_first = true })
local query = torch.randn(2, 4, 8)
local key = torch.randn(2, 6, 8)
local value = torch.randn(2, 6, 8)
local padding = torch.zeros(2, 6, { dtype = torch.bool })
padding[1][6] = true                      -- ignore the last key of sample 1
local output, weights = mha(query, key, value, { key_padding_mask = padding })

local attended = F.scaled_dot_product_attention(query, key, value,
  { is_causal = true })                    -- top-left aligned causal mask
```

### Transformer

`nn.TransformerEncoderLayer(d_model, nhead, opts?)` is PyTorch's pre-norm /
post-norm block. Options are `dim_feedforward` (default 2048), `dropout`
(default 0.1), `activation` (default `"relu"`; `"gelu"` or a unary function),
`batch_first` (default `false`), `norm_first` (default `false`) and
`layer_norm_eps` (default `1e-5`). Children are `self_attn` (a
`nn.MultiheadAttention`), `linear1`, `dropout`, `linear2`, `norm1`, `norm2`,
`dropout1` and `dropout2`; the feed-forward path is
`linear2(dropout(activation(linear1(x))))`. Forward is `layer(src, opts?)` with
`src` `(L, N, E)` or `(N, L, E)` and `opts` holding `src_mask` and
`src_key_padding_mask`.

`nn.TransformerDecoderLayer` adds `multihead_attn`, `norm3` and `dropout3`, and
its forward is `layer(tgt, memory, opts?)` with `tgt_mask`,
`memory_mask`, `tgt_key_padding_mask` and `memory_key_padding_mask`.

`nn.TransformerEncoder(layer, num_layers, opts?)` and
`nn.TransformerDecoder(layer, num_layers, opts?)` build `num_layers` independent
copies of `layer` (parameters are cloned, never shared) and register them as
`layers`; `opts.norm` adds a final `nn.LayerNorm(d_model)`. Forward is
`encoder(src, opts?)` with `mask` and `src_key_padding_mask`, and
`decoder(tgt, memory, opts?)` with `tgt_mask`, `memory_mask`,
`tgt_key_padding_mask` and `memory_key_padding_mask`. The stacking containers
have no dropout of their own, matching PyTorch.

`nn.Transformer(opts?)` wires a 6-layer encoder and a 6-layer decoder with
`d_model = 512`, `nhead = 8` and the layer defaults above; any of
`d_model`, `nhead`, `num_encoder_layers`, `num_decoder_layers`,
`dim_feedforward`, `dropout`, `activation`, `batch_first`, `norm_first` and
`layer_norm_eps` may be overridden. It registers `encoder` and `decoder`, and
`nn.Transformer.generate_square_subsequent_mask(sz)` returns a `(sz, sz)`
additive causal mask for `decoder`.

Mask conventions follow `nn.MultiheadAttention`: a boolean mask blocks the
`true` positions, a floating mask is added to the logits (use `-inf` for
hidden positions), `tgt_mask`/`src_mask`/`memory_mask` are `(L, S)`-shaped
attention masks, and padding masks are `(N, S)`. Dimensions are 1-based like
the rest of luatorch: with `nhead = 2` heads 1 and 2 split `d_model`.

Children are reached through the 1-based `_modules` table and the `layers`
`nn.ModuleList`, as in the rest of `torch.nn`; there is no attribute
forwarding, so `model.encoder` is `model._modules.encoder`.

```lua
local nn = require("torch.nn")

local model = nn.Transformer({ d_model = 16, nhead = 2, batch_first = true,
  num_encoder_layers = 2, num_decoder_layers = 2, dim_feedforward = 32 })
  :eval()                                   -- keeps dropout inert

local src = torch.randn(2, 5, 16)           -- (N, L, E)
local tgt = torch.randn(2, 4, 16)
local tgt_mask = nn.Transformer.generate_square_subsequent_mask(4)
local out = model(src, tgt, { tgt_mask = tgt_mask })

local first_encoder_layer = model._modules.encoder.layers[1]
local pre = nn.TransformerEncoderLayer(16, 2,
  { batch_first = true, norm_first = true })
```

Weight initialisation differs from PyTorch: `nn.Linear` uses
`U(±1/sqrt(in_features))` where PyTorch's `Transformer` uses kaiming uniform
with a zeroed output-projection bias, so do not expect identical initial
outputs for the same seed.

## Recurrent layers

Multi-layer, optionally bidirectional RNN, LSTM and GRU layers are available:

```lua
local rnn = nn.RNN(16, 32, { batch_first = true, nonlinearity = "tanh" })
local lstm = nn.LSTM(16, 32, { batch_first = true })
local gru = nn.GRU(16, 32, { batch_first = true, num_layers = 2 })

local output, hidden = rnn(input)
local output2, hidden2, cell2 = lstm(input)
local output3, hidden3 = gru(input)
```

- Input is `[seq, batch, input]` by default or `[batch, seq, input]` with
  `batch_first = true`; a 2-D input is treated as one unbatched sequence.
- `num_layers` stacks cells; `bidirectional = true` runs forward and reverse
  passes and concatenates their outputs.
- `dropout` is applied between layers in training mode and disabled in `eval()`.
- Hidden/cell states are optional; pass `[num_layers * directions, batch,
  hidden]` tensors (or `[batch, hidden]` for a single direction) to continue a
  sequence.
- `GRU` has no cell state and takes the same options; its parameters use the
  PyTorch gate names (`weight_ih_l1`, `weight_hh_l1`, `bias_ih_l1`,
  `bias_hh_l1`, with `_reverse` for the backward direction).
- Parameters use PyTorch names, including `_l1` and `_reverse` suffixes, so
  safetensors state dictionaries map directly.

## Optimizers

All optimizers take `(parameters, options)` and expose `step()` and
`zero_grad()`. Updates run under `torch.no_grad`.

Parameters can also be supplied as PyTorch-style groups:

```lua
local optimizer = optim.Adam({
  { params = encoder:parameters(), lr = 1e-4 },
  { params = head:parameters(), lr = 1e-3, weight_decay = 0.01 },
}, { lr = 1e-3 })

optimizer:add_param_group({ params = extra:parameters(), lr = 5e-4 })
```

Each group carries its own `lr` and optimizer options; `optimizer.lr` mirrors
the first group. Learning-rate schedulers update every group independently.

| Optimizer | Options |
| --- | --- |
| `optim.SGD` | `lr`, `momentum`, `dampening`, `weight_decay`, `nesterov` |
| `optim.Adam` | `lr`, `betas = {b1, b2}`, `eps`, `weight_decay`, `amsgrad` |
| `optim.AdamW` | Adam with decoupled weight decay and optional `amsgrad` |
| `optim.RMSprop` | `lr`, `alpha`, `eps`, `weight_decay`, `momentum`, `centered` |
| `optim.Adagrad` | `lr`, `lr_decay`, `weight_decay`, `eps`, `initial_accumulator_value` |
| `optim.Rprop` | `lr`, `etas`, `step_sizes_min`, `step_sizes_max` |
| `optim.ASGD` | averaged SGD; `lr`, `lambd`, `alpha`, `t0`, `weight_decay` |
| `optim.LBFGS` | limited-memory BFGS; `step(closure)` with `lr`, `max_iter`, `max_eval`, tolerances, `history_size` |
| `optim.RAdam` | rectified Adam; `lr`, `betas`, `eps`, `weight_decay` |

Passing a number as options means `{lr = number}`. Per-parameter state is keyed
by tensor identity. `optimizer:register_step_pre_hook(fn)` and
`optimizer:register_step_post_hook(fn)` attach removable callbacks around
`step()` with signature `fn(optimizer, args, kwargs)` (the pre-hook may return
new `args`, optionally `kwargs`). `register_state_dict_pre_hook(fn)` and
`register_state_dict_post_hook(fn, prepend?)` hook `state_dict()`;
`register_load_state_dict_pre_hook(fn)` and
`register_load_state_dict_post_hook(fn)` hook `load_state_dict()` (pre-hooks
may return a replacement dictionary).

### Checkpointing

Every optimizer has `state_dict()` and `load_state_dict(dict)`, shaped like
PyTorch's:

```lua
local state = optimizer:state_dict()
-- { state = { [position] = { step = 3, exp_avg = Tensor, ... } },
--   param_groups = {
--     { lr = 1e-4, weight_decay = 0, params = { 1, 2 } },   -- 1-based
--     { lr = 1e-3, weight_decay = 0.01, params = { 3 } },
--   } }

local restored = optim.Adam(model:parameters(), { lr = 1e-3 })
restored:load_state_dict(state)
```

- `param_groups[g].params` lists **1-based global positions**: parameters are
  numbered in the order they were added, groups first, then within a group.
  `state` uses the same positions, so the two stay aligned.
- The dict holds copies, not aliases: mutating it later cannot touch the live
  optimizer, and vice versa.
- `load_state_dict` is strict. It errors on a non-table, a missing
  `param_groups`, a different number of groups, a different number of
  parameters in any group, repeated positions, out-of-range positions, and
  state entries for parameters that do not exist. The optimizer is left
  untouched when validation fails.
- Restored state is keyed by the identity of the **current** parameters, so
  load into an optimizer constructed over the same modules, in the same order
  and grouping, after `model:load_state_dict`/`model:load`.
- Restored group options (including `lr`) replace the constructor options.

A full checkpoint therefore looks like:

```lua
local checkpoint = {
  model = model:state_dict(),
  optimizer = optimizer:state_dict(),
  scheduler = scheduler:state_dict(),
  epoch = epoch,
}
```

Every field except the optimizer state is a flat table, or a table of tables
and tensors (`optimizer.state` is `{[position] = {field = value}}`).
`nn.save`/`nn.load` only write a flat `name -> Tensor` mapping, so they cannot
persist `optimizer.state` or a nested `checkpoint`; keep the model dict in the
model file and serialize the optimizer dict with your own writer (or one file
per state entry keyed by position).

### Linear

`nn.Linear` uses a single `addmm` for 2D inputs, folding the bias into the
matrix multiply. Higher-rank inputs are flattened to 2D, projected, and
reshaped back. This avoids a separate bias kernel and temporary.

### Fused update kernels

Adam, AdamW, SGD, RMSprop and Adagrad execute their update in a single C kernel
over contiguous float32/float64 storage, instead of a chain of temporary tensor
ops. The kernel is instantiated once per flag combination (weight decay,
decoupled decay, AMSGrad, momentum, Nesterov, centered), which keeps the inner
loop branch-free and lets it vectorize with fused multiply-adds. Adam/AdamW
with `amsgrad = true` use the fused AMSGrad kernel and track the maximum second
moment per parameter. On a 784→256→10 MLP this reduces the Adam step from ~1.14 ms (PyTorch) to
~0.22 ms, and the complete training step from ~5.1 ms to ~4.0 ms.

Parameters above 20000 elements are spread over OpenMP threads using libtorch's
thread count (`torch.set_num_threads`). Because each element is updated
independently, the parameters and optimizer state are bit-identical to the
single-threaded result; only `optim.clip_grad_norm_` changes at the last bit
(see below).

Parameters, gradients and optimizer state must be contiguous and float32 or
float64; non-contiguous parameters raise an error rather than silently copying.

### Gradient clipping

Gradient-norm and gradient-value clipping use fused C kernels when every
gradient is contiguous float32/float64; other layouts fall back to the Lua
tensor path. Above 20000 elements they run on OpenMP threads, with the L2 norm
accumulated as a parallel reduction. The reduction is reassociated, so the
returned norm can differ from the single-threaded value by a few ULPs and the
scaled gradients inherit that rounding; the infinity norm (a maximum) is exact.

```lua
optim.clip_grad_norm_(model:parameters(), 1.0)        -- global L2 norm
optim.clip_grad_norm_(model:parameters(), 1.0, math.huge)
optim.clip_grad_value_(model:parameters(), 0.5)       -- elementwise clamp
```

### Learning-rate schedulers

Call `scheduler:step()` once per epoch, after `optimizer:step()`:

```lua
local scheduler = optim.lr_scheduler.StepLR(optimizer, 30, 0.5)
local scheduler2 = optim.lr_scheduler.MultiStepLR(optimizer, {30, 60}, 0.1)
local scheduler3 = optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
local scheduler4 = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max)
local scheduler5 = optim.lr_scheduler.LambdaLR(optimizer, function(epoch)
  return 1 / epoch
end)
local scheduler6 = optim.lr_scheduler.ReduceLROnPlateau(optimizer, {
  mode = "min", factor = 0.5, patience = 5, min_lr = 1e-6,
})
local scheduler7 = optim.lr_scheduler.ConstantLR(optimizer, 0.5, 5)
local scheduler8 = optim.lr_scheduler.LinearLR(optimizer, 0.5, 1.5, 10)
local scheduler9 = optim.lr_scheduler.MultiplicativeLR(optimizer, function(epoch)
  return 0.95
end)
local scheduler10 = optim.lr_scheduler.CosineAnnealingWarmRestarts(
  optimizer, 10, 2, 0)
local scheduler11 = optim.lr_scheduler.CyclicLR(optimizer, 1e-3, 1e-2, 10, 10)
```

Schedulers update every parameter group; they do not own parameter state.
`ReduceLROnPlateau:step(metric)` takes the validation metric and reduces the
rate after `patience` non-improving epochs, with optional cooldown and `min_lr`
clamping. `ConstantLR` and `LinearLR` use the captured base rates;
`MultiplicativeLR` applies its lambda every step; `CosineAnnealingWarmRestarts`
restarts with `T_mult`; and `CyclicLR` follows a triangular cycle between
`base_lr` and `max_lr`.

Create the optimizer **after** converting the model dtype, because
`module:to(dtype)` replaces parameter objects:

```lua
model:to(torch.float64)
local optimizer = optim.Adam(model:parameters(), { lr = 1e-3 })
```

#### Scheduler checkpoints

Schedulers also provide `state_dict()` and `load_state_dict(dict)`. The dict
holds every scalar field of the scheduler (`last_epoch`, `step_size`, `gamma`,
`T_max`, `base_lrs`, and so on), the current `param_groups` rates, and a
`name` field identifying the class:

```lua
local saved = scheduler:state_dict()
local resumed = optim.lr_scheduler.StepLR(optimizer, 30, 0.5)
resumed:load_state_dict(saved)   -- restores last_epoch and the rates
```

- Loading a dict into a different scheduler class raises an error
  (`StepLR:load_state_dict: state dict is for scheduler 'CosineAnnealingLR',
  not 'StepLR'`), as does a non-table argument or a missing `name`.
- The optimizer is not serialized. Create the scheduler over the optimizer you
  will resume with, and reload the **optimizer** dict too: a scheduler dict
  alone does not give the optimizer its resumed rate. When the dict records a
  single rate it is applied to every group; otherwise the per-group rates in
  the dict are applied. Both cases work with a freshly constructed optimizer.
- Lambda-based schedulers (`LambdaLR`, `MultiplicativeLR`) do not save their
  closure; pass the same function when rebuilding the scheduler before loading
  the dict.
- `ReduceLROnPlateau` keeps its best metric, patience counter and cooldown in
  the dict, so `scheduler:step(metric)` continues the same decision sequence
  after a resume.

With the model, optimizer and scheduler dicts restored, continued training
reproduces the uninterrupted run bit for bit: the next losses, the per-group
learning rates and the parameters are identical (see
`tests/test_optim_state_dict.lua`).

## Saving and loading models

```lua
model:save("classifier.luatorch")
model:load("classifier.luatorch")

-- functional equivalents
nn.save(model, "classifier.luatorch")
nn.load(model, "classifier.luatorch")
```

The file contains the state dictionary (parameters plus buffers) in a compact
luatorch-specific format: a small text header per tensor followed by contiguous
bytes. Loading requires the same architecture; values are copied with
`load_state_dict`, so dtypes are cast when needed.

For interchange with the PyTorch ecosystem, use the safetensors format:

```lua
model:save_safetensors("classifier.safetensors")
model:load_safetensors("classifier.safetensors")
model:load_safetensors("classifier.safetensors",
  { strip_prefix = "model.", strict = true })
```

State-dict keys are the module parameter/buffer names. A PyTorch model can be
written with `safetensors.torch.save_file(model.state_dict(), path)` and loaded
here directly; the reverse works with `safetensors.torch.load_file`. Optional
`prefix`/`strip_prefix` handle wrapper names such as `model.`. Float16 tensors
are written but cannot currently be loaded (`from_blob` limitation).

## Training recipe

```lua
local loader = data.DataLoader(dataset, {batch_size = 64, shuffle = true})
local scheduler = optim.lr_scheduler.StepLR(optimizer, 30, 0.5)

for epoch = 1, epochs do
  model:train()
  for inputs, targets in loader:iter() do
    local loss = criterion(model(inputs), targets)
    optimizer:zero_grad()
    loss:backward()
    optimizer:step()
  end
  scheduler:step()
end

model:eval()
local accuracy = model(test_inputs):argmax(2):eq(test_targets)
  :to(torch.float32):mean():item()
```

- Call `zero_grad()` before `backward()` each iteration.
- Wrap evaluation in `torch.no_grad(function() ... end)` if you want to skip
  graph construction.
- `BatchNorm2d` uses batch statistics in training mode (updating running
  estimates) and running statistics in `eval()`; `BatchNorm1d` and
  `BatchNorm3d` follow the same rules for NC/NCL and NCDHW inputs.
- `InstanceNorm1d`/`2d`/`3d` normalize each sample and channel independently,
  computing statistics over the spatial dimensions only (never across the
  batch); `InstanceNorm2d` also accepts unbatched CHW input. `RMSNorm` divides
  by the root-mean-square of the trailing `normalized_shape` dimensions.
  `LocalResponseNorm`/`CrossMapLRN2d` use a channel window with
  `(k + alpha/size * sum(x^2))^beta`.
- `Dropout` is identity in `eval()` and scales survivors by `1/(1-p)` in
  training. `Dropout1d`/`2d`/`3d` drop whole channels, while
  `AlphaDropout`/`FeatureAlphaDropout` use the SELU-preserving affine.

## Weight normalisation

`nn.utils.weight_norm(module, name?, dim?)` replaces the selected parameter
(default `weight`, `dim = 0`) with a magnitude `weight_g` and direction
`weight_v`; every forward recomputes `weight = g * v / ||v||` (the norm runs
over every dimension except `dim`). `module.weight` exposes the computed tensor
for the layer's normal path.

```lua
local linear = nn.Linear(16, 32)
nn.utils.weight_norm(linear)
-- parameters: weight_g (32,1), weight_v (32,16)
print(nn.utils.is_weight_norm(linear)) -- true
linear:state_dict()                    -- weight_g / weight_v
nn.utils.remove_weight_norm(linear)    -- restores a normal weight parameter
```

`dim = 0` is supported; `Linear` and convolution layers work. The state dict
stores `weight_g`/`weight_v`, and removing the reparameterisation restores a
plain `weight` parameter.

### Spectral normalisation

`nn.utils.spectral_norm(module, name?, dim?, n_power_iterations?, eps?)`
replaces the parameter with `weight_orig` and keeps `weight_u`/`weight_v`
buffers. Each forward runs power iteration and sets `module.weight` to
`weight_orig / sigma`; `nn.utils.remove_spectral_norm` restores the original
parameter. `dim = 0` is supported; iteration count defaults to 1 and `eps` to
`1e-12`.

```lua
nn.utils.spectral_norm(nn.Linear(16, 32), nil, 0, 5)
nn.utils.is_spectral_norm(module) -- true
nn.utils.remove_spectral_norm(module)
```

## ConcatDataset

`data.ConcatDataset({first, second, ...})` concatenates datasets in order;
indices map to the first child, then the next, and the combined dataset works
with `DataLoader`, `Subset`, samplers and transforms.

```lua
local all = data.ConcatDataset({ train_a, train_b })
for batch in data.DataLoader(all, { batch_size = 32 }):iter() do ... end
```

## Dataset transforms

`data.MapDataset(dataset, transform)` applies a callable to each sample;
`data.Compose({...})` chains transforms left-to-right, and each transform may
return one or several values. `DataLoader` collates transformed samples with
the normal stacking rules.

```lua
local dataset = data.TensorDataset(inputs, targets)
local normalized = data.MapDataset(dataset, function(x, y)
  return x:sub(mean):div(std), y
end)
local composed = data.Compose({ function(x) return x:mul(2) end,
                                function(x) return x:add(1) end })
```

## Native checkpoint format versions

The luatorch-native `nn.save`/`nn.load` format is now `LUATORCH-NN 2`; the loader
also accepts `LUATORCH-NN 1` files and rejects newer/unknown versions with an
explicit error. The tensor layout is unchanged.

## PyTorch `.pt` state-dict checkpoints

`model:save_pytorch(path)` writes the state dict into a torch serialization
archive (a zip `.pt` whose keys are the state-dict names);
`model:load_pytorch(path)` reads those keys with `torch.serialize` and loads
them strictly. This is distinct from `nn.save`/`nn.load`, which use the compact
luatorch-native format.

```lua
model:save_pytorch("model.pt")
model:load_pytorch("model.pt")
```

The archive contains tensors only; optimizer state and arbitrary Lua tables are
not included.

## DataLoader checkpoints

Seeded loaders can checkpoint at epoch boundaries:

```lua
local state = loader:state_dict()   -- { epoch, seed, shuffle, ... }
-- later, in a fresh process:
local loader = data.DataLoader(dataset, { batch_size = 32, shuffle = true,
  seed = 123 })
loader:load_state_dict(state)
```

`load_state_dict` rebuilds the private PRNG from the seed and advances it by the
saved epoch, so the next `iter()` produces the same order as the original run.
`set_epoch(epoch)` does the same without a checkpoint. Resuming requires a
seeded loader and an epoch boundary; unseeded/global-RNG loaders cannot resume
deterministically.

## Classification metrics

`torch.metrics` works on 1-based integer labels and logits:

```lua
local acc = torch.metrics.accuracy(logits, target)          -- scalar
local acc5 = torch.metrics.accuracy(logits, target, { topk = 5 })
local cm = torch.metrics.confusion_matrix(logits, target)   -- rows=true, cols=pred
local scores = torch.metrics.precision_recall_fscore(logits, target,
  { average = "macro" })                                    -- .precision/.recall/.f1
```

`precision_recall_fscore` supports `macro`, `micro`, `weighted` and `none`
(per-class tables), plus `beta` and `num_classes`. `mean_iou` averages the
per-class intersection-over-union from the confusion matrix. `roc_auc` and
`average_precision` operate on binary 0/1 labels and real scores. Targets must be 1-D or
`[N,1]` integer tensors; logits are `[N, C, ...]` with the class dimension
last.

## Module utilities

`model:apply(fn)` visits every child module before the parent;
`nn.utils.get_total_norm(tensors, norm_type?, error_if_nonfinite?)` computes
the global norm and `nn.utils.clip_grads_with_norm_(parameters, max_norm,
total_norm?)` rescales gradients using it.

`nn.utils.clip_grad_norm_(parameters, max_norm, norm_type?)` scales gradients
by their global norm and `nn.utils.clip_grad_value_(parameters, clip_value)`
clamps each gradient; `nn.utils.clip_grad_norm` is the non-underscore alias.

`nn.utils.parameters_to_vector(model:parameters())` flattens parameters into a
detached 1-D vector (useful for optimizers that operate on a single vector), and
`nn.utils.vector_to_parameters(vector, parameters)` copies the values back while
preserving tensor identity and dtypes.

```lua
local flat = nn.utils.parameters_to_vector(model:parameters())
-- ... update flat ...
nn.utils.vector_to_parameters(flat, model:parameters())
```

## Recurrent cells

`nn.RNNCell`, `nn.LSTMCell` and `nn.GRUCell` are the single-step counterparts of
the recurrent layers, with PyTorch parameter names (`weight_ih`, `weight_hh`,
`bias_ih`, `bias_hh`):

```lua
local rnn = nn.RNNCell(16, 32)
local h = rnn(input)                 -- initial hidden state is zero
local h2 = rnn(input, h)

local lstm = nn.LSTMCell(16, 32)
local h, c = lstm(input)
```

Cells accept `[batch, input_size]` (or a 1-D unbatched input), optional
nonlinearity for RNNCell, `bias = false`, and LSTM state tables
(`{ h, c }`). Multi-layer/bidirectional sequence models use `nn.RNN`,
`nn.LSTM` and `nn.GRU`.

## Fold and Unfold

`nn.Unfold(kernel_size, dilation?, padding?, stride?)` and
`nn.Fold(output_size, kernel_size, dilation?, padding?, stride?)` expose the
sliding-window extraction and its inverse (`F.unfold`/`F.fold`). Fold sums
overlapping blocks and accepts the `(N, C*kh*kw, L)` layout returned by
Unfold; a non-overlapping stride round-trips exactly.

```lua
local columns = nn.Unfold(2, 1, 0, 2)(x) -- (N, C*4, L)
local folded = nn.Fold({4, 4}, 2, 1, 0, 2)(columns)
```

### PolynomialLR

`optim.lr_scheduler.PolynomialLR(optimizer, total_iters?, power?)` multiplies
the base rates by `(1 - step/total_iters)^power`, reaching zero at the end.

### OneCycleLR

`optim.lr_scheduler.OneCycleLR(optimizer, {max_lr, total_steps, pct_start?,
div_factor?, final_div_factor?, anneal_strategy?})` warms up from
`max_lr/div_factor` to `max_lr` over the first `pct_start` fraction and anneals
to `max_lr/(div_factor*final_div_factor)` with a cosine (default) or linear
schedule.

### SequentialLR and ChainedScheduler

`optim.lr_scheduler.SequentialLR(optimizer, schedulers, milestones)` activates
one scheduler at a time, switching when the global step reaches each milestone.
`optim.lr_scheduler.ChainedScheduler(optimizer, schedulers)` applies every
scheduler on each step, in order.

### SparseAdam

`optim.SparseAdam(parameters, {lr?, betas?, eps?, weight_decay?})` provides
the SparseAdam API with dense-gradient updates in this CPU backend.

### NAdam

`optim.NAdam(parameters, {lr?, betas?, eps?, weight_decay?,
momentum_decay?})` implements Nesterov-accelerated Adam.

### Parametrizations and uninitialized placeholders

`nn.utils.parametrize.register_parametrization(module, name, fn)` replaces a
parameter with `fn(parameter)`; `is_parametrized` and
`remove_parametrizations` inspect/undo it. `nn.UninitializedParameter()` and
`nn.UninitializedBuffer()` are placeholders with `materialize(shape, opts?)`.

### SWA utilities

`optim.swa_utils.AveragedModel(model, avg_fn?)` keeps a moving average of the
model parameters and uses it during `forward`, restoring the original values
afterwards. `update_bn(loader, model)` runs batches through the model to refresh
batch-norm statistics. The averaging callbacks are
`get_swa_avg_fn`, `get_ema_avg_fn(decay?)`, `get_swa_multi_avg_fn`, and
`get_ema_multi_avg_fn(decay?)`.

### Adamax and Adadelta

`optim.Adamax` and `optim.Adadelta` follow the PyTorch update rules and accept
the usual per-group options: `Adamax({lr, betas, eps, weight_decay})` and
`Adadelta({lr, rho, eps, weight_decay})`. Their state dicts contain the
exponential/maximum or square/delta accumulators and reload through the base
optimizer state-dict logic.

## AMP gradient scaling

`torch.amp.GradScaler(opts?)` implements the usual loss-scaling contract for
low-precision training (CPU autocast is not implemented yet):

```lua
local scaler = torch.amp.GradScaler({ init_scale = 65536 })
optimizer:zero_grad()
scaler:scale(loss):backward()
if scaler:step(optimizer) then
  scaler:update()
end
```

`scale` multiplies the loss, `unscale_` divides parameter gradients and detects
non-finite values, `step` skips the optimizer update when the scale is bad, and
`update` applies growth/backoff (defaults: factor 2, backoff 0.5, interval
2000). `get_scale`/`set_scale` and `enabled = false` are supported.

## Current limitations

- No built-in datasets; `DataLoader` works on in-memory tensors and custom
  dataset objects.
- `nn.save`/`nn.load` use a luatorch-specific format; safetensors provides
  PyTorch state-dict interchange.
- Weighted/ignore-index classification losses currently require 2-D logits.
- Modules are CPU-only until the CUDA libtorch build lands.
