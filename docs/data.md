# Data loading

`torch.utils.data` provides an in-memory dataset interface, index samplers, and a
deterministic batcher. It is deliberately small: there are no built-in image
datasets and no OS-level worker processes.

```lua
local torch = require("torch")
local data = require("torch.utils.data")

local dataset = data.TensorDataset(inputs, labels)   -- 1-based get()
local loader = data.DataLoader(dataset, {
  batch_size = 64,
  shuffle = true,
  drop_last = false,
  num_workers = 2,
  prefetch = 4,
  seed = 42,
})

for batch_inputs, batch_labels in loader:iter() do
  -- batch_inputs is inputs[index_set], stacked along dimension 1
end
```

See [`examples/dataloader.lua`](../examples/dataloader.lua) for a runnable
walkthrough.

## Dataset protocol

A dataset is any table with:

| Method | Contract |
| --- | --- |
| `dataset:size()` | number of samples, a non-negative integer |
| `dataset:get(index)` | sample at 1-based `index`; returns one or more Tensors |

An optional `dataset:batch(indices)` receives a Lua array of 1-based indices and
returns a whole batch. `TensorDataset` implements it with `index_select`, which
avoids per-sample Lua overhead. When `batch` is absent, the loader calls
`get(index)` for every sample, requires every sample to return the same number of
Tensors, and stacks each column along a new first dimension.

`TensorDataset(t1, t2, ...)` accepts Tensors that share a first dimension. It
rejects non-Tensors, scalars, and mismatched sample counts at construction.
`TensorDataset({t1, t2})` is equivalent to the vararg form.

## Options

| Option | Default | Accepted values |
| --- | --- | --- |
| `batch_size` | `1` | positive integer |
| `shuffle` | `false` | any truthy value |
| `drop_last` | `false` | any truthy value |
| `num_workers` | `0` | non-negative integer |
| `prefetch` | `2 * num_workers`, or `0` | non-negative integer |
| `seed` | `nil` | integer |
| `sampler` | `nil` | function or object with `sample()` |
| `batch_sampler` | `nil` | function or object with `sample()` |
| `collate_fn` | `nil` | function |

Invalid numeric options raise at `DataLoader(dataset, options)` time. `shuffle`
and `drop_last` follow Lua truthiness; `shuffle = false` is the default.

`sampler` supplies the epoch order and is mutually exclusive with `shuffle`.
`batch_sampler` supplies the batches themselves and is mutually exclusive with
`batch_size`, `shuffle`, and `drop_last`; put `drop_last` on the
`BatchSampler` instead. Violations raise when the loader is constructed:

```lua
data.DataLoader(dataset, { sampler = s, shuffle = true })   -- error
data.DataLoader(dataset, { batch_sampler = bs, batch_size = 2 })  -- error
```

A sampler is either a function returning one epoch of 1-based indices, or a
table with a `sample()` method. `DataLoader` calls the sampler once per
`loader:iter()`. The indices may repeat, omit samples, or be shorter or longer
than the dataset; each index must lie in `1 .. dataset:size()`. With a sampler,
`num_batches()` counts
`floor(#order / batch_size)` (or `ceil` without `drop_last`), so keep the order
length fixed if you rely on it.

With a custom `batch_sampler`, each batch is an arbitrary list of 1-based
indices: any order, any size, and any number of batches. Invalid batches raise
when the iterator reaches them, with messages that name the batch and the index.

## Subset

`data.Subset(dataset, indices)` is a read-only view whose position `i` is parent
sample `indices[i]`.

```lua
local subset = data.Subset(dataset, { 10, 2, 7 })
subset:size()          -- 3
subset:get(1)          -- dataset:get(10)
subset:batch({ 3, 1 }) -- parent batch of samples 7 and 10
```

`indices` is a Lua array or a 1-D integer Tensor. Entries must be 1-based and
within `1 .. dataset:size()`; the list may be empty. `Subset` forwards `batch()`
to the parent when it has one and otherwise collates through the default path.
Wrapper tensors: a `TensorDataset` sample that comes back as a 0-d scalar is
reshaped to a 1-D row, so `Subset` matches the `TensorDataset` sample shape.

## Parallel data: random_split

`data.random_split(dataset, lengths, { seed = n })` returns one `Subset` per
entry of `lengths`. Lengths must be non-negative integers that sum to
`dataset:size()`.

- Without `seed`, the subsets keep the dataset order.
- With `seed`, the samples are permuted first with a private PRNG, so partitions
  differ per seed and never overlap. The same seed and dataset size give the
  same split.

```lua
local train, test = data.random_split(dataset, { 800, 200 }, { seed = 1 })
local train_loader = data.DataLoader(train, { batch_size = 32, shuffle = true,
  seed = 1 })
```

## Samplers

Each sampler exposes `sample()`, returning one epoch of 1-based indices, and
accepts an optional `{ seed = n }`.

| Sampler | Order |
| --- | --- |
| `data.SequentialSampler(dataset)` | `1 .. size`, ascending |
| `data.RandomSampler(dataset, { seed })` | a permutation of `1 .. size` |
| `data.SubsetRandomSampler(indices, { seed })` | a permutation of the given 1-based indices |
| `data.WeightedRandomSampler(weights, num_samples, opts)` | weighted draws |
| `data.BatchSampler(sampler, batch_size, drop_last)` | the sampler's order cut into groups |

```lua
local loader = data.DataLoader(dataset, {
  batch_size = 16,
  sampler = data.RandomSampler(dataset, { seed = 7 }),
})

local balanced = data.DataLoader(dataset, {
  batch_sampler = data.BatchSampler(
    data.WeightedRandomSampler(class_weights, 64), 8, true),
})
```

`DataLoader` also accepts a bare function in place of any sampler, which is the
easiest way to feed a scripted sequence.

`WeightedRandomSampler` takes non-negative weights as a 1-D float Tensor or Lua
array. `num_samples` defaults to the number of weights. `{ replacement = true }`
is the default; without replacement, `num_samples` may not exceed the weight
count. Weights must have a positive sum.

- Without `seed`, draws use `torch.multinomial` and consume the global `torch`
  RNG.
- With `seed`, draws use the sampler's private PRNG. Sampling with replacement
  is direct inverse-CDF; sampling without replacement uses a Gumbel top-k over
  private exponential noise. The global RNG is untouched, and a seeded sampler
  replays exactly.

`BatchSampler(sampler, batch_size, drop_last)` calls the wrapped sampler once
per `sample()`. `drop_last` discards an incomplete final group.

## Collation

By default the loader calls `dataset:batch(indices)` and otherwise stacks each
sample column along a new first dimension; see
[Dataset protocol](#dataset-protocol). `collate_fn` replaces that path:

```lua
data.DataLoader(dataset, {
  batch_size = 8,
  collate_fn = function(samples)
    -- samples[i] is { dataset:get(index) ... } for one sample
    local xs, ys = {}, {}
    for i = 1, #samples do
      xs[i] = samples[i][1]
      ys[i] = samples[i][2]
    end
    return torch.stack(xs, 1), torch.LongTensor(ys)
  end,
})
```

- `samples` is a Lua array of packed sample results, in batch order.
- Every value the function returns becomes one batch component, exactly like the
  default multi-tensor path. Returning a single tensor yields single values.
- It works with `num_workers` and `prefetch`: collation runs inside the worker
  coroutine that produced the batch, so an error is reported for that batch:
  `DataLoader: worker N failed while preparing batch M: <cause>` (or
  `DataLoader: failed while preparing batch M: <cause>` with `num_workers = 0`).
- Only functions are accepted; anything else raises
  `DataLoader: collate_fn must be a function`.

The default path is untouched: `collate_fn` does not disable
`dataset:batch(indices)`.

`loader:num_batches()` reports the number of batches in one epoch:

- `floor(size / batch_size)` with `drop_last = true`;
- `ceil(size / batch_size)` otherwise;
- with a `sampler`, the same formulas over the first order the sampler
  returned;
- with a `BatchSampler`, the count of the order it sampled when it was built,
  which does not disturb the batches you then iterate;
- with any other `batch_sampler`, the length of one call to it, so a counting
  call must return the same number of batches as a real epoch.

A dataset smaller than `batch_size` therefore produces one partial batch, or no
batches with `drop_last = true`. An empty dataset always produces zero batches,
including with `shuffle = true`; the loader does not build an empty permutation.

## Iteration lifecycle

`loader:iter()` starts a new epoch and returns a **callable iterator**:

```lua
local iterator = loader:iter()
local first = iterator()          -- same as iterator:next()
for batch in iterator do ... end  -- __call makes this work
```

The iterator returns every batch once, in order, then `nil`. It closes itself
automatically when the last batch is returned, when an error is raised, or when
the iterator is garbage-collected. Closing releases queued batches, worker
coroutines, the shuffle order, and the dataset reference.

- `iterator:close()` is idempotent and may be called before the first batch.
- After close, `iterator()` returns `nil` forever.
- `loader:close()` closes every iterator that is still alive for that loader.
- A loader itself remains reusable: the next `loader:iter()` starts a fresh
  epoch, including a fresh shuffle and fresh workers.

Call `iterator:close()` (or `loader:close()`) when leaving a loop early. Lua does
not run finalizers at `break` time, and `__gc` timing is not guaranteed, so
relying on collection can retain a dataset and its worker coroutines longer than
expected.

## Shuffling

Indices are 1-based throughout. The loader builds a permutation of
`1 .. dataset:size()` for every epoch when `shuffle = true`.

- Without `seed`, the permutation comes from `torch.randperm` and consumes the
  global `torch` RNG at `loader:iter()` time. Call `torch.manual_seed` before
  creating the iterator for reproducibility.
- With `seed`, the loader uses a private LCG-based permutation. It neither reads
  nor advances the global RNG. The private state advances once per epoch
  (Fisher-Yates inside `loader:iter()`), so every epoch gets a different order,
  and a fresh loader with the same seed replays the epoch sequence exactly:
  epoch 1, epoch 2, and so on. Interleave `loader:iter()` calls with other work
  freely; only the epoch count matters.

A sampler passed with `sampler =` owns its own order. A seeded sampler (for
example `RandomSampler(dataset, { seed })`) likewise advances once per
`sample()`, so it also varies per epoch and replays exactly.

`num_workers` and `prefetch` never change batch composition or order. The same
seed and dataset size produce the same batches for any worker count.

## Workers and prefetch

`num_workers` creates Lua coroutines in the current Lua state. They are
**cooperative, not OS threads or processes**:

- Only one coroutine runs at a time, and only while the loader is preparing a
  batch. Dataset access stays single-threaded and needs no locking.
- Each worker yields exactly one completed batch per resume. Worker `w` handles
  batch sequences `w, w + num_workers, w + 2 * num_workers, ...`, and the
  iterator reassembles them in order.
- `num_workers` is clamped to the number of batches in the epoch. An empty
  dataset creates no coroutines.
- `prefetch` bounds look-ahead. At most `prefetch + 1` batches are held: the one
  about to be returned plus `prefetch` prepared successors. `prefetch = 0`
  prepares only the requested batch.
- With `num_workers = 0`, preparation happens in the calling coroutine. With
  `prefetch > 0`, that path still computes batches ahead of time, but it cannot
  overlap with training math.

### Error propagation

Dataset and collation errors are re-raised in batch order. Batches that were
already prepared before the failing batch are still delivered; the error appears
when its batch position is reached, and the iterator closes immediately.

- A worker failure is reported as
  `DataLoader: worker N failed while preparing batch M: <cause>`.
- A `num_workers = 0` failure is reported as
  `DataLoader: failed while preparing batch M: <cause>`.

Errors detected while prefetching are remembered but not raised early. If the
caller abandons the iterator before reaching the failing batch, the error is
discarded by `close()`.

## Limits

- **No parallel loading.** Cooperative coroutines cannot overlap with each other,
  with training math, or with a long native ATen call. `num_workers` exists for
  API compatibility and partitions batch preparation across coroutines; it does
  not reduce total work or make loading faster by itself. Prefetch front-loads
  work into `next()` calls.
- **In-memory data only.** The dataset lives in the current Lua state. There is
  no `IterableDataset`, no multiprocessing, no shared memory, no pinned memory,
  no worker initialization hook, and no CUDA transfer.
- **Samplers are single-dataset.** They run in Lua between epochs. Building a
  weighted order for millions of samples each epoch is O(size) Lua work; for a
  static distribution, build the order once and pass it as `sampler`.
- **One sampler sample per epoch.** A custom `sampler` is called once at
  `loader:iter()`; a custom `batch_sampler` also once. `num_batches()` therefore
  adds one extra call to a custom `batch_sampler`, and to a custom `sampler`.
- **Shuffling is O(size) Lua memory** for the permutation, plus the index tensor
  used by `TensorDataset:batch`.
- **Prefetch trades memory for look-ahead.** Each queued batch is a full set of
  Tensors; a large `batch_size * (prefetch + 1)` can be significant.
- **Workers are per-iterator.** A new `loader:iter()` creates new coroutines.
  There are no persistent worker pools.
- **Dataset methods must be safe to call from the loader coroutine.** They run in
  the same Lua state, and a worker is suspended between batches, never
  mid-sample. Avoid relying on global mutable state that changes while an epoch
  is in flight.
- **CPU only.** Tensors and `DataLoader` are CPU-only in this release.

## Custom dataset example

```lua
local Dataset = data.Dataset
local Squares = setmetatable({}, { __index = Dataset })
Squares.__index = Squares

function Squares.new(count)
  local self = setmetatable(Dataset.new(), Squares)
  self.count = count
  return self
end

function Squares:size()
  return self.count
end

function Squares:get(index)
  return torch.tensor({ index, index * index })
end

local loader = data.DataLoader(Squares.new(10), {
  batch_size = 4, shuffle = true, seed = 3, num_workers = 2,
})
assert(loader:num_batches() == 3)
```

## Sampler example

```lua
-- Two epochs of a seeded loader: different order each time, replayed from the
-- seed by a fresh loader.
local loader = data.DataLoader(dataset, { batch_size = 4, shuffle = true, seed = 9 })
local epoch_one = loader:iter()()
local epoch_two = loader:iter()()
assert(not epoch_one:equal(epoch_two))

local replay = data.DataLoader(dataset, { batch_size = 4, shuffle = true, seed = 9 })
assert(replay:iter()():equal(epoch_one))
```

`torch.utils.data` also provides `IterableDataset` and `Sampler` base classes,
`default_collate(batch)` / `default_convert(data)` helpers, and
`get_worker_info()` (returns `nil` in single-process mode).

`DataLoader` accepts both indexable datasets (`size`/`get`) and
`IterableDataset` implementations (`__iter__` returning a sample function).
Iterable datasets support `batch_size`, `drop_last`, `collate_fn`, and
single-process operation (`num_workers=0` only).

`StackDataset`, `ChainDataset`, and `BufferedShuffleDataset` provide dataset
wrappers: stacking equal-size indexable datasets, concatenating iterable
datasets, and buffered shuffling of iterable streams (optionally seeded).
