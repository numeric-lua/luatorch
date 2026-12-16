--
-- torch.utils.data
--
-- Dataset protocol:
--   dataset:size()          number of samples
--   dataset:get(index)      one sample, 1-based index
--
-- Datasets may also implement dataset:batch(indices) to return a whole batch
-- at once (TensorDataset does this with index_select).
--
-- Sampler protocol:
--   sampler:sample()        one epoch of 1-based indices, as a Lua array
--
-- Subset views another dataset; random_split builds Subset views. DataLoader
-- accepts a `sampler` (one index list per epoch) or a `batch_sampler` (one
-- list of index lists per epoch) instead of `shuffle`/`batch_size`, and an
-- optional `collate_fn` that turns a list of samples into a batch.
--
local torch = require("torch")

local unpack = table.unpack or unpack

local function pack(...)
  return { n = select("#", ...), ... }
end

-- Dataset --------------------------------------------------------------------

local Dataset = {}
Dataset.__index = Dataset

function Dataset.new()
  return setmetatable({}, Dataset)
end

function Dataset:size()
  error("Dataset:size() is not implemented", 2)
end

function Dataset:get()
  error("Dataset:get(index) is not implemented", 2)
end

setmetatable(Dataset, {
  __call = function(c, ...)
    return c.new(...)
  end,
})

-- TensorDataset --------------------------------------------------------------

local TensorDataset = setmetatable({}, {
  __index = Dataset,
  __call = function(c, ...)
    return c.new(...)
  end,
})
TensorDataset.__index = TensorDataset
TensorDataset.__typename = "TensorDataset"

function TensorDataset.new(...)
  local tensors = { ... }
  if #tensors == 1 and type(tensors[1]) == "table" and not torch.is_tensor(tensors[1]) then
    tensors = tensors[1]
  end
  if #tensors == 0 then
    error("TensorDataset expects at least one tensor", 3)
  end

  local count
  for i, tensor in ipairs(tensors) do
    if not torch.is_tensor(tensor) then
      error("TensorDataset argument " .. i .. " is not a Tensor", 3)
    end
    if tensor:dim() == 0 then
      error("TensorDataset tensors must have a batch dimension", 3)
    end
    if count == nil then
      count = tensor:size(1)
    elseif tensor:size(1) ~= count then
      error("TensorDataset tensors must share the same first dimension", 3)
    end
  end

  local self = setmetatable(Dataset.new(), TensorDataset)
  self.tensors = tensors
  self.count = count
  return self
end

function TensorDataset:size()
  return self.count
end

function TensorDataset:get(index)
  local values = {}
  for i, tensor in ipairs(self.tensors) do
    values[i] = tensor:select(1, index)
  end
  return unpack(values, 1, #values)
end

function TensorDataset:batch(indices)
  local index_tensor = torch.LongTensor(indices)
  local values = {}
  for i, tensor in ipairs(self.tensors) do
    values[i] = tensor:index_select(1, index_tensor)
  end
  return unpack(values, 1, #values)
end

function TensorDataset:__tostring()
  local parts = {}
  for i, tensor in ipairs(self.tensors) do
    parts[i] = table.concat(tensor:sizes(), "x")
  end
  return "TensorDataset(" .. self.count .. " samples: " ..
    table.concat(parts, ", ") .. ")"
end

-- ConcatDataset --------------------------------------------------------------

-- A read-only concatenation of datasets. Position i maps to the i-th sample of
-- the first child, then the second, and so on.
local ConcatDataset
ConcatDataset = setmetatable({}, {
  __call = function(_, datasets) return ConcatDataset.new(datasets) end,
})
ConcatDataset.__index = ConcatDataset
ConcatDataset.__typename = "ConcatDataset"

function ConcatDataset.new(datasets)
  if type(datasets) ~= "table" or #datasets == 0 then
    error("ConcatDataset expects a non-empty list of datasets", 3)
  end
  local cumulative = {}
  local total = 0
  for index = 1, #datasets do
    local dataset = datasets[index]
    if not (type(dataset) == "table" and dataset.size and dataset.get) then
      error("ConcatDataset entry " .. index .. " is not a Dataset", 3)
    end
    total = total + dataset:size()
    cumulative[index] = total
  end
  local self = setmetatable(Dataset.new(), ConcatDataset)
  self.datasets = datasets
  self.cumulative = cumulative
  self.total = total
  return self
end

function ConcatDataset:size()
  return self.total
end

function ConcatDataset:_locate(index)
  if type(index) ~= "number" or index < 1 or index > self.total or
      index % 1 ~= 0 then
    error(string.format("ConcatDataset index %s is out of range (1..%d)",
      tostring(index), self.total), 3)
  end
  for position = 1, #self.cumulative do
    if index <= self.cumulative[position] then
      local offset = position == 1 and 0 or self.cumulative[position - 1]
      return self.datasets[position], index - offset
    end
  end
  error("ConcatDataset could not locate index", 3)
end

function ConcatDataset:get(index)
  local dataset, local_index = self:_locate(index)
  return dataset:get(local_index)
end

function ConcatDataset:__tostring()
  return "ConcatDataset(" .. self.total .. " samples, " ..
    #self.datasets .. " datasets)"
end

-- Transforms -----------------------------------------------------------------

local function callable(value)
  return type(value) == "function" or
    (type(value) == "table" and getmetatable(value) ~= nil and
      getmetatable(value).__call ~= nil)
end

local function apply_transform(transform, ...)
  local args = pack(...)
  local result = pack(transform(unpack(args, 1, args.n)))
  return unpack(result, 1, result.n)
end

-- Compose applies transforms left-to-right; each transform may return one or
-- several values, which become the next transform's arguments.
local Compose = {}
Compose.__index = Compose
Compose.__typename = "Compose"

function Compose.new(transforms)
  if type(transforms) ~= "table" then
    error("Compose expects a Lua array of transforms", 3)
  end
  for index = 1, #transforms do
    if not callable(transforms[index]) then
      error("Compose entry " .. index .. " is not callable", 3)
    end
  end
  return setmetatable({ transforms = transforms }, Compose)
end

function Compose:__call(...)
  local values = pack(...)
  for index = 1, #self.transforms do
    values = pack(apply_transform(self.transforms[index],
      unpack(values, 1, values.n)))
  end
  return unpack(values, 1, values.n)
end

function Compose:__tostring()
  return "Compose(" .. #self.transforms .. " transforms)"
end

setmetatable(Compose, {
  __call = function(_, transforms) return Compose.new(transforms) end,
})

-- MapDataset applies a transform to every sample of another dataset without
-- copying its storage.
local MapDataset
MapDataset = setmetatable({}, {
  __call = function(_, dataset, transform)
    return MapDataset.new(dataset, transform)
  end,
})
MapDataset.__index = MapDataset
MapDataset.__typename = "MapDataset"

function MapDataset.new(dataset, transform)
  if not (type(dataset) == "table" and dataset.size and dataset.get) then
    error("MapDataset expects a Dataset", 3)
  end
  if not callable(transform) then
    error("MapDataset transform must be callable", 3)
  end
  local self = setmetatable(Dataset.new(), MapDataset)
  self.dataset = dataset
  self.transform = transform
  return self
end

function MapDataset:size()
  return self.dataset:size()
end

function MapDataset:get(index)
  return apply_transform(self.transform, self.dataset:get(index))
end

function MapDataset:__tostring()
  return "MapDataset(" .. self:size() .. " samples)"
end

-- Helpers --------------------------------------------------------------------

local RNG_MODULUS = 4294967296

local function is_integer(value)
  return type(value) == "number" and value == value and value % 1 == 0 and
    value ~= math.huge and value ~= -math.huge
end

-- Accept a Lua array or a 1-D integral Tensor of 1-based indices and return a
-- copy as a Lua array. Error messages are prefixed with `name`.
local function index_list(value, name, allow_empty)
  local list = {}
  if torch.is_tensor(value) then
    if value:dim() ~= 1 then
      error(name .. " must be a 1-D tensor of indices (got " ..
        value:dim() .. " dimensions)", 3)
    end
    local dtype = value:dtype()
    if not (dtype == "int64" or dtype == "int32") then
      error(name .. " must be a 1-D tensor of integer indices (got " ..
        dtype .. ")", 3)
    end
    value = value:totable()
  elseif type(value) ~= "table" then
    error(name .. " must be a Lua array or a 1-D integer Tensor", 3)
  end
  for i = 1, #value do
    local index = value[i]
    if not is_integer(index) or index < 1 then
      error(string.format(
        "%s entries must be 1-based integers (entry %d is %s)",
        name, i, tostring(index)), 3)
    end
    list[i] = index
  end
  if #list == 0 and not allow_empty then
    error(name .. " must not be empty", 3)
  end
  return list
end

-- The default collation for plain lookups: index_select for datasets that
-- implement batch(), otherwise per-sample get() stacked along a new first
-- dimension.
local function default_collate(dataset, indices)
  if dataset.batch then
    return pack(dataset:batch(indices))
  end

  local columns = nil
  for i = 1, #indices do
    local sample = pack(dataset:get(indices[i]))
    if columns == nil then
      columns = {}
      for j = 1, sample.n do
        columns[j] = {}
      end
    elseif sample.n ~= #columns then
      error("DataLoader: dataset returned an inconsistent number of values", 2)
    end
    for j = 1, sample.n do
      columns[j][#columns[j] + 1] = sample[j]
    end
  end

  local result = {}
  for j = 1, #columns do
    if not torch.is_tensor(columns[j][1]) then
      error("DataLoader: dataset values must be Tensors", 2)
    end
    result[j] = torch.stack(columns[j], 1)
  end
  return pack(unpack(result, 1, #result))
end

-- Subset ---------------------------------------------------------------------

-- A read-only view over another dataset. Position i of the view is the parent
-- sample `indices[i]`; indices are 1-based.
local Subset = setmetatable({}, {
  __index = Dataset,
  __call = function(c, ...)
    return c.new(...)
  end,
})
Subset.__index = Subset
Subset.__typename = "Subset"

function Subset.new(dataset, indices)
  if not (type(dataset) == "table" and dataset.size and dataset.get) then
    error("Subset expects a Dataset", 3)
  end
  local self = setmetatable(Dataset.new(), Subset)
  self.dataset = dataset
  self.indices = index_list(indices, "Subset indices", true)
  local parent = dataset:size()
  for i = 1, #self.indices do
    if self.indices[i] > parent then
      error(string.format(
        "Subset index %d is out of range for a dataset with %d samples",
        self.indices[i], parent), 3)
    end
  end
  return self
end

function Subset:size()
  return #self.indices
end

function Subset:get(index)
  return self.dataset:get(self:_map(index))
end

-- TensorDataset:get selects along the batch dimension, so a one-dimensional
-- tensor element arrives as a 0-d scalar where the sample should be a 1-D row.
function Subset:get(index)
  local values = pack(self.dataset:get(self:_map(index)))
  for i = 1, values.n do
    if torch.is_tensor(values[i]) and values[i]:dim() == 0 then
      values[i] = values[i]:unsqueeze(1)
    end
  end
  return unpack(values, 1, values.n)
end

-- Maps view indices to parent indices and delegates the whole batch. Datasets
-- without batch() get the default collation of their samples.
function Subset:batch(indices)
  local mapped = {}
  for i = 1, #indices do
    mapped[i] = self:_map(indices[i])
  end
  if self.dataset.batch then
    return self.dataset:batch(mapped)
  end
  return default_collate(self.dataset, mapped)
end

function Subset:_map(index)
  if not is_integer(index) or index < 1 or index > #self.indices then
    error(string.format(
      "Subset: index out of range (got %s, expected 1..%d)",
      tostring(index), #self.indices), 2)
  end
  return self.indices[index]
end

function Subset:__tostring()
  return string.format("Subset(%d of %d samples)",
    #self.indices, self.dataset:size())
end

-- A random permutation of 1..count taken from the global torch RNG.
local function shuffle_order(count)
  local order = {}
  for i = 1, count do
    order[i] = i
  end
  local values = torch.rand(count):totable()
  table.sort(order, function(a, b)
    return values[a] < values[b]
  end)
  return order
end

-- A small, self-contained LCG keeps seeded orders independent of the global
-- torch RNG. Only the high bits are used so permutations do not inherit the
-- weak low bits of a linear-congruential generator. Every draw advances the
-- state, so a seeded sampler yields a fresh order on every epoch.
local function create_rng(seed)
  local state = seed % RNG_MODULUS
  local rng = {}

  local function uniform()
    state = (1664525 * state + 1013904223) % RNG_MODULUS
    return state / RNG_MODULUS
  end

  function rng:next_int(count)
    state = (1664525 * state + 1013904223) % RNG_MODULUS
    return math.floor((state / RNG_MODULUS) * count) + 1
  end

  -- In-place Fisher-Yates over the first `count` entries of `order`.
  function rng:shuffle(order, count)
    for i = count, 2, -1 do
      local j = self:next_int(i)
      order[i], order[j] = order[j], order[i]
    end
    return order
  end

  -- Fills `key` with the negative log of uniform variates. Shuffling the
  -- resulting exponents descending (equivalent to one backward pass of a
  -- Gumbel-max trick with exponential noise) yields a weighted permutation
  -- without replacement, with inclusion probability proportional to weight.
  function rng:fill_permutation_backward(key)
    for i = 1, key:size(1) do
      local u = uniform()
      if u <= 0 then
        u = 0.5 / RNG_MODULUS
      end
      key:set(i, -math.log(u))
    end
  end

  -- Gumbel top-k over `key` (in place): each step picks the largest score,
  -- divides out its weight and rescales the rest, so chosen categories cannot
  -- repeat. `key[0]` leaves the row.
  function rng:sample_without_replacement(key, count)
    local result = {}
    local row = key:size(1)
    for k = 1, count do
      local best, best_value = 1, key:get(1)
      for i = 1, row do
        local value = key:get(i)
        if value > best_value then
          best, best_value = i, value
        end
      end
      local mass = math.exp(best_value)
      if mass > 1 then
        mass = 1
      end
      result[k] = best
      key:set(best, -math.huge)
      for i = 1, row do
        local value = key:get(i)
        if value ~= -math.huge then
          key:set(i, value - math.log(1 - mass))
        end
      end
    end
    return result
  end

  return rng
end

-- random_split partitions a dataset into non-overlapping Subset views that
-- tile it in order. With `seed` the order of the partition is shuffled.
function random_split(dataset, lengths, options)
  if not (type(dataset) == "table" and dataset.size) then
    error("random_split expects a Dataset", 3)
  end
  if type(lengths) ~= "table" then
    error("random_split lengths must be a Lua array of non-negative integers", 3)
  end
  options = options or {}
  if type(options) ~= "table" then
    error("random_split options must be a table", 3)
  end
  if options.seed ~= nil and not is_integer(options.seed) then
    error("random_split seed must be an integer", 3)
  end

  local total = dataset:size()
  local sum = 0
  for i = 1, #lengths do
    local length = lengths[i]
    if not is_integer(length) or length < 0 then
      error(string.format(
        "random_split lengths must be non-negative integers (entry %d is %s)",
        i, tostring(length)), 3)
    end
    length = math.floor(length)
    lengths = lengths
    sum = sum + length
  end
  if sum ~= total then
    error(string.format(
      "random_split lengths sum to %d but the dataset has %d samples",
      sum, total), 3)
  end

  local order = {}
  for i = 1, total do
    order[i] = i
  end
  if options.seed ~= nil and total > 0 then
    local rng = create_rng(options.seed)
    rng:shuffle(order, total)
  end

  local subsets = {}
  local first = 1
  for i = 1, #lengths do
    local last = first + math.floor(lengths[i]) - 1
    local indices = {}
    for j = first, last do
      indices[#indices + 1] = order[j]
    end
    subsets[i] = Subset(dataset, indices)
    first = last + 1
  end
  return subsets
end


local SequentialSampler = setmetatable({}, {
  __call = function(c, ...)
    return c.new(...)
  end,
})
SequentialSampler.__index = SequentialSampler
SequentialSampler.__typename = "SequentialSampler"

function SequentialSampler.new(dataset)
  if not (type(dataset) == "table" and dataset.size) then
    error("SequentialSampler expects a Dataset", 3)
  end
  return setmetatable({ dataset = dataset }, SequentialSampler)
end

-- 1 .. size in ascending order on every epoch.
function SequentialSampler:sample()
  local order = {}
  for i = 1, self.dataset:size() do
    order[i] = i
  end
  return order
end

function SequentialSampler:__tostring()
  return "SequentialSampler(" .. self.dataset:size() .. " samples)"
end

local RandomSampler = setmetatable({}, {
  __call = function(c, ...)
    return c.new(...)
  end,
})
RandomSampler.__index = RandomSampler
RandomSampler.__typename = "RandomSampler"

function RandomSampler.new(dataset, options)
  if not (type(dataset) == "table" and dataset.size) then
    error("RandomSampler expects a Dataset", 3)
  end
  options = options or {}
  if type(options) ~= "table" then
    error("RandomSampler options must be a table", 3)
  end
  if options.seed ~= nil and not is_integer(options.seed) then
    error("RandomSampler seed must be an integer", 3)
  end
  local self = setmetatable({ dataset = dataset, seed = options.seed }, RandomSampler)
  self.rng = options.seed ~= nil and create_rng(options.seed) or nil
  return self
end

-- A permutation of 1 .. size. Without `seed` it consumes the global torch RNG
-- through torch.rand (UniformSorted permutes with a key draw and a sort); with
-- `seed` it uses a private PRNG.
function RandomSampler:sample()
  local count = self.dataset:size()
  local order = {}
  if count == 0 then
    return order
  end
  if self.rng then
    for i = 1, count do
      order[i] = i
    end
    return self.rng:shuffle(order, count)
  end
  -- shuffle_order permutes 1..count with the global torch RNG.
  return shuffle_order(count)
end

function RandomSampler:__tostring()
  return "RandomSampler(" .. self.dataset:size() .. " samples)"
end

local SubsetRandomSampler = setmetatable({}, {
  __call = function(c, ...)
    return c.new(...)
  end,
})
SubsetRandomSampler.__index = SubsetRandomSampler
SubsetRandomSampler.__typename = "SubsetRandomSampler"

function SubsetRandomSampler.new(indices, options)
  options = options or {}
  if type(options) ~= "table" then
    error("SubsetRandomSampler options must be a table", 3)
  end
  if options.seed ~= nil and not is_integer(options.seed) then
    error("SubsetRandomSampler seed must be an integer", 3)
  end
  local self = setmetatable({
    indices = index_list(indices, "SubsetRandomSampler indices", true),
    seed = options.seed,
  }, SubsetRandomSampler)
  self.rng = options.seed ~= nil and create_rng(options.seed) or nil
  return self
end

-- A permutation of the configured 1-based indices.
function SubsetRandomSampler:sample()
  local count = #self.indices
  local order = {}
  if count == 0 then
    return order
  end
  for i = 1, count do
    order[i] = i
  end
  if self.rng then
    self.rng:shuffle(order, count)
  else
    order = shuffle_order(count)
  end
  for i = 1, count do
    order[i] = self.indices[order[i]]
  end
  return order
end

function SubsetRandomSampler:__tostring()
  return "SubsetRandomSampler(" .. #self.indices .. " indices)"
end

local WeightedRandomSampler = setmetatable({}, {
  __call = function(c, ...)
    return c.new(...)
  end,
})
WeightedRandomSampler.__index = WeightedRandomSampler
WeightedRandomSampler.__typename = "WeightedRandomSampler"

-- Weights are a non-negative 1-D floating-point Tensor (or a Lua array, which
-- is converted to float64). `num_samples` defaults to the number of weights.
-- With `seed`, draws use a private PRNG and are reproducible; without it they
-- use the global torch RNG through torch.multinomial.
function WeightedRandomSampler.new(weights, num_samples, options)
  options = options or {}
  if type(options) ~= "table" then
    error("WeightedRandomSampler options must be a table", 3)
  end
  if not torch.is_tensor(weights) then
    if type(weights) ~= "table" then
      error("WeightedRandomSampler weights must be a Tensor or a Lua array", 3)
    end
    weights = torch.DoubleTensor(weights)
  end
  if weights:dim() ~= 1 then
    error("WeightedRandomSampler weights must be 1-D (got " ..
      weights:dim() .. " dimensions)", 3)
  end
  local count = weights:size(1)
  if count == 0 then
    error("WeightedRandomSampler weights must not be empty", 3)
  end
  local dtype = weights:dtype()
  if dtype ~= "float32" and dtype ~= "float64" then
    error("WeightedRandomSampler weights must be a floating-point Tensor (got " ..
      dtype .. ")", 3)
  end
  if weights:min():item() < 0 then
    error("WeightedRandomSampler weights must be non-negative", 3)
  end
  if not (weights:sum():item() > 0) then
    error("WeightedRandomSampler weights must have a positive sum", 3)
  end

  local replacement = options.replacement
  if replacement == nil then
    replacement = true
  end
  if num_samples == nil then
    num_samples = count
  end
  if not is_integer(num_samples) or num_samples < 1 then
    error("WeightedRandomSampler num_samples must be a positive integer", 3)
  end
  if not replacement and num_samples > count then
    error(string.format(
      "WeightedRandomSampler num_samples (%d) exceeds the number of weights " ..
      "(%d) without replacement", num_samples, count), 3)
  end
  local seed = options.seed
  if seed ~= nil and not is_integer(seed) then
    error("WeightedRandomSampler seed must be an integer", 3)
  end

  local self = setmetatable({}, WeightedRandomSampler)
  self.weights = weights
  self.count = count
  self.num_samples = num_samples
  self.replacement = replacement and true or false
  self.seed = seed
  self.rng = seed ~= nil and create_rng(seed) or nil
  return self
end

-- Draws `num_samples` 1-based indices. With `replacement` indices may repeat;
-- without it every index appears at most once. Like PyTorch, the global-RNG
-- path is single-threaded: torch.multinomial uses the calling state's RNG.
function WeightedRandomSampler:sample()
  if not self.rng then
    return torch.multinomial(self.weights, self.num_samples,
      self.replacement):totable()
  end
  -- Seeded draws use the private Gumbel top-k path instead of
  -- torch.multinomial, whose generator is global and stateful.
  local key = torch.DoubleTensor(self.weights:totable())
  self.rng:fill_permutation_backward(key)
  return self.rng:sample_without_replacement(key, self.num_samples)
end

function WeightedRandomSampler:__tostring()
  return string.format("WeightedRandomSampler(%d weights, num_samples=%d, " ..
    "replacement=%s)", self.count, self.num_samples, tostring(self.replacement))
end

local BatchSampler = setmetatable({}, {
  __call = function(c, ...)
    return c.new(...)
  end,
})
BatchSampler.__index = BatchSampler
BatchSampler.__typename = "BatchSampler"

local function sampler_call(value, label)
  if type(value) == "function" then
    return value
  end
  if type(value) == "table" and value.sample then
    return function(sampler)
      return value:sample()
    end
  end
  error(label .. " must be a function or expose sample()", 3)
end

-- Groups one epoch of a sampler's order into index lists. `drop_last` discards
-- an incomplete final group.
function BatchSampler.new(sampler, batch_size, drop_last)
  local sample = sampler_call(sampler, "BatchSampler sampler")
  if not is_integer(batch_size) or batch_size < 1 then
    error("BatchSampler batch_size must be a positive integer", 3)
  end
  return setmetatable({
    sampler = sampler,
    sampler_sample = sample,
    batch_size = batch_size,
    drop_last = drop_last and true or false,
  }, BatchSampler)
end

-- One epoch of index lists; the wrapped sampler is called exactly once.
function BatchSampler:sample()
  local order = index_list(self.sampler_sample(self.sampler),
    "BatchSampler sampler order", true)
  local batches = {}
  local size = self.batch_size
  for first = 1, #order, size do
    local last = math.min(first + size - 1, #order)
    if last - first + 1 == size or not self.drop_last then
      local batch = {}
      for i = first, last do
        batch[#batch + 1] = order[i]
      end
      batches[#batches + 1] = batch
    end
  end
  return batches
end

function BatchSampler:num_batches()
  local count = #self.sampler_sample(self.sampler)
  if self.drop_last then
    return math.floor(count / self.batch_size)
  end
  return math.ceil(count / self.batch_size)
end

function BatchSampler:__tostring()
  return string.format("BatchSampler(batch_size=%d, drop_last=%s)",
    self.batch_size, tostring(self.drop_last))
end


-- DataLoader -----------------------------------------------------------------

local DataLoader = {}
DataLoader.__index = DataLoader
DataLoader.__typename = "DataLoader"

local STOP = {}

-- Build one batch from its 1-based indices. With a custom `collate_fn` every
-- sample is fetched first and the list of sample results is handed to it; its
-- return values become the batch, mirroring the default multi-tensor path.
local function make_batch(dataset, indices, collate_fn)
  if not collate_fn then
    return default_collate(dataset, indices)
  end
  local samples = {}
  for i = 1, #indices do
    samples[i] = pack(dataset:get(indices[i]))
  end
  return pack(collate_fn(samples))
end

-- Each worker is a Lua coroutine. It yields exactly one prepared batch per
-- resume, so the main iterator can keep an ordered, bounded queue without any
-- OS threads or processes.
local function run_worker(worker_id, num_workers, dataset, total_batches,
  batch_indices, collate_fn)
  for seq = worker_id, total_batches, num_workers do
    local ok, result = pcall(make_batch, dataset, batch_indices[seq], collate_fn)
    local signal
    if ok then
      signal = coroutine.yield(seq, nil, result)
    else
      signal = coroutine.yield(seq, tostring(result))
    end
    if signal == STOP then
      return
    end
  end
end

local Iterator = {}
Iterator.__index = Iterator
Iterator.__typename = "DataLoaderIterator"

Iterator.__call = function(iterator)
  return iterator:next()
end

-- Prepare batches through next_seq + prefetch. The queue therefore holds at
-- most prefetch + 1 batches (the batch about to be returned plus prefetch ahead).
function Iterator:_fill()
  local target = math.min(self.total_batches, self.next_seq + self.prefetch)
  if self.first_error then
    target = math.min(target, self.first_error - 1)
  end
  while self.produce_seq <= target do
    local seq = self.produce_seq

    if self.num_workers == 0 then
      local ok, result = pcall(
        make_batch, self.dataset, self.batch_indices[seq], self.collate_fn)
      if not ok then
        local message = string.format(
          "DataLoader: failed while preparing batch %d: %s",
          seq, tostring(result))
        self.errors[seq] = message
        self.first_error = self.first_error or seq
        self.produce_seq = seq + 1
        break
      end
      self.ready[seq] = result
      self.produce_seq = seq + 1
    else
      local worker_id = (seq - 1) % self.num_workers + 1
      local co = self.coroutines[worker_id]
      local previous_error = self.worker_errors[worker_id]
      if previous_error or coroutine.status(co) ~= "suspended" then
        local message = previous_error or string.format(
          "DataLoader: worker %d exited before preparing batch %d",
          worker_id, seq)
        self.errors[seq] = message
        self.first_error = self.first_error or seq
        self.produce_seq = seq + 1
        break
      end

      self.started[worker_id] = true
      local ok, got_seq, worker_error, result = coroutine.resume(co)
      if not ok then
        local message = string.format(
          "DataLoader: worker %d failed while preparing batch %d: %s",
          worker_id, seq, tostring(got_seq))
        self.worker_errors[worker_id] = message
        self.errors[seq] = message
        self.first_error = self.first_error or seq
        self.produce_seq = seq + 1
        break
      elseif got_seq ~= seq then
        local message = string.format(
          "DataLoader: worker %d returned batch %s while batch %d was expected",
          worker_id, tostring(got_seq), seq)
        self.errors[seq] = message
        self.first_error = self.first_error or seq
        self.produce_seq = seq + 1
        break
      elseif worker_error ~= nil then
        local message = string.format(
          "DataLoader: worker %d failed while preparing batch %d: %s",
          worker_id, seq, worker_error)
        self.errors[seq] = message
        self.first_error = self.first_error or seq
        self.produce_seq = seq + 1
        break
      else
        self.ready[seq] = result
        self.produce_seq = seq + 1
      end
    end
  end
end

function Iterator:next()
  if self.closed then
    return nil
  end

  if self.errors[self.next_seq] then
    local message = self.errors[self.next_seq]
    self:close()
    error(message, 0)
  end

  if self.next_seq > self.total_batches then
    self:close()
    return nil
  end

  local ok, err = pcall(self._fill, self)
  if not ok then
    self:close()
    error(err, 0)
  end

  if self.errors[self.next_seq] then
    local message = self.errors[self.next_seq]
    self:close()
    error(message, 0)
  end

  local result = self.ready[self.next_seq]
  if result == nil then
    local message = string.format(
      "DataLoader: no batch was produced for position %d", self.next_seq)
    self:close()
    error(message, 0)
  end

  self.ready[self.next_seq] = nil
  self.next_seq = self.next_seq + 1
  if self.next_seq > self.total_batches then
    self:close()
  end
  return unpack(result, 1, result.n)
end

-- Stop worker coroutines and release queued tensors. Called automatically when
-- an epoch is exhausted; call it (or loader:close()) when leaving a loop early.
function Iterator:close()
  if self.closed then
    return
  end
  self.closed = true

  if self.loader then
    self.loader._iterators[self] = nil
  end

  for worker_id, co in ipairs(self.coroutines or {}) do
    if self.started[worker_id] and coroutine.status(co) == "suspended" then
      pcall(coroutine.resume, co, STOP)
    end
  end

  self.coroutines = nil
  self.started = nil
  self.worker_errors = nil
  self.ready = nil
  self.errors = nil
  self.first_error = nil
  self.batch_indices = nil
  self.collate_fn = nil
  self.dataset = nil
  self.loader = nil
end

function Iterator:__gc()
  pcall(self.close, self)
end

-- Options:
--   batch_size, shuffle, seed, num_workers, prefetch, drop_last (as before);
--   sampler       function or object with sample(), returning one epoch of
--                 1-based indices; mutually exclusive with `shuffle`;
--   batch_sampler function or object with sample(), returning one epoch as a
--                 list of index lists; exclusive with `batch_size` and
--                 `shuffle`, and supplies its own `drop_last`;
--   collate_fn    function(samples) -> batch, replacing the default collation.
function DataLoader.new(dataset, options)
  local iterable = type(dataset) == "table" and dataset.get == nil and
    (dataset.__iter__ ~= nil or dataset.iter ~= nil)
  if not iterable and not (type(dataset) == "table" and dataset.size and
      dataset.get) then
    error("DataLoader expects a Dataset or IterableDataset", 3)
  end
  options = options or {}
  local self = setmetatable({}, DataLoader)
  self.dataset = dataset
  self.iterable = iterable
  self.seed = options.seed
  self.num_workers = options.num_workers or 0

  if iterable then
    if options.batch_sampler ~= nil or options.sampler ~= nil or
        options.shuffle then
      error("DataLoader: IterableDataset does not support samplers or shuffle", 3)
    end
    if (options.num_workers or 0) > 0 then
      error("DataLoader: IterableDataset requires num_workers=0", 3)
    end
    self.batch_size = options.batch_size or 1
    self.drop_last = options.drop_last and true or false
    self.batch_sampler = nil
    self.sampler = nil
    self.shuffle = false
  elseif options.batch_sampler ~= nil then
    if options.batch_size ~= nil then
      error("DataLoader: batch_sampler is mutually exclusive with batch_size", 3)
    end
    if options.shuffle ~= nil then
      error("DataLoader: batch_sampler is mutually exclusive with shuffle", 3)
    end
    if options.drop_last ~= nil then
      error("DataLoader: batch_sampler determines drop_last; pass it to " ..
        "BatchSampler instead", 3)
    end
    self.batch_sampler = sampler_call(options.batch_sampler, "DataLoader batch_sampler")
    self.sampler = nil
    self.batch_size = nil
    self.drop_last = nil
  else
    self.batch_size = options.batch_size or 1
    self.drop_last = options.drop_last and true or false
    self.batch_sampler = nil
    if options.shuffle and options.sampler ~= nil then
      error("DataLoader: sampler and shuffle are mutually exclusive; use " ..
        "RandomSampler(dataset, { seed = ... }) to shuffle", 3)
    end
    self.sampler = nil
    if options.sampler ~= nil then
      self.sampler = sampler_call(options.sampler, "DataLoader sampler")
      self.shuffle = false
    else
      self.shuffle = options.shuffle and true or false
    end
  end

  if self.batch_size ~= nil and
    (type(self.batch_size) ~= "number" or self.batch_size < 1 or
      self.batch_size % 1 ~= 0) then
    error("DataLoader: batch_size must be a positive integer", 3)
  end
  if type(self.num_workers) ~= "number" or self.num_workers < 0 or
    self.num_workers % 1 ~= 0 then
    error("DataLoader: num_workers must be a non-negative integer", 3)
  end
  if self.seed ~= nil and (type(self.seed) ~= "number" or
    self.seed % 1 ~= 0) then
    error("DataLoader: seed must be an integer", 3)
  end
  self.prefetch = options.prefetch
  if self.prefetch == nil then
    self.prefetch = self.num_workers > 0 and self.num_workers * 2 or 0
  end
  if type(self.prefetch) ~= "number" or self.prefetch < 0 or
    self.prefetch % 1 ~= 0 then
    error("DataLoader: prefetch must be a non-negative integer", 3)
  end
  self.collate_fn = options.collate_fn
  if self.collate_fn ~= nil and type(self.collate_fn) ~= "function" then
    error("DataLoader: collate_fn must be a function", 3)
  end
  -- A seeded loader owns a private PRNG advanced once per epoch, so shuffles
  -- are reproducible from the seed but differ between epochs.
  self.rng = self.seed ~= nil and create_rng(self.seed) or nil
  self.epoch = 0
  self._iterators = setmetatable({}, { __mode = "k" })
  return self
end

setmetatable(DataLoader, {
  __call = function(c, ...)
    return c.new(...)
  end,
})

-- Number of batches in one epoch. A BatchSampler answers from the order it
-- sampled once at construction; any other batch_sampler is called once, so it
-- must return the same batches on every call if its count is to be reliable.
function DataLoader:num_batches()
  if self.batch_size == nil then
    if type(self.batch_sampler) == "table" and self.batch_sampler.num_batches then
      return self.batch_sampler:num_batches()
    end
    return #self:_validate_batch_indices(self.batch_sampler(), self.dataset:size())
  end
  if self.drop_last then
    return math.floor(self.dataset:size() / self.batch_size)
  end
  return math.ceil(self.dataset:size() / self.batch_size)
end

function DataLoader:_validate_batch_indices(batches, total)
  if type(batches) ~= "table" then
    error(string.format(
      "DataLoader: batch_sampler returned %s, expected a Lua array of index " ..
      "lists", type(batches)), 2)
  end
  for seq = 1, #batches do
    local indices = batches[seq]
    if type(indices) ~= "table" then
      error(string.format(
        "DataLoader: batch_sampler returned batch %d as %s, expected a Lua " ..
        "array of indices", seq, type(indices)), 2)
    end
    for j = 1, #indices do
      local index = indices[j]
      if not is_integer(index) or index < 1 or index > total then
        error(string.format(
          "DataLoader: batch_sampler index %s in batch %d is out of range " ..
          "(expected 1..%d)", tostring(index), seq, total), 2)
      end
    end
  end
  return batches
end

-- The order of indices for one epoch, built at iter() time so every epoch gets
-- a fresh draw. With `seed` the loader's private PRNG is advanced; without it
-- the global torch RNG is used.
function DataLoader:_epoch_batches(total)
  self.epoch = self.epoch + 1
  if self.batch_sampler then
    return self:_validate_batch_indices(self.batch_sampler(), total)
  end

  local order
  if self.sampler then
    order = index_list(self.sampler(), "DataLoader sampler order", true)
    for i = 1, #order do
      if order[i] > total then
        error(string.format(
          "DataLoader: sampler index %d is out of range (expected 1..%d)",
          order[i], total), 2)
      end
    end
  elseif self.shuffle and total > 0 then
    if self.rng then
      order = {}
      for i = 1, total do
        order[i] = i
      end
      self.rng:shuffle(order, total)
    else
      order = shuffle_order(total)
    end
  end

  local total_batches
  if order then
    total_batches = self.drop_last and math.floor(#order / self.batch_size) or
      math.ceil(#order / self.batch_size)
  else
    total_batches = self.drop_last and math.floor(total / self.batch_size) or
      math.ceil(total / self.batch_size)
  end

  local count = order and #order or total
  local batches = {}
  local size = self.batch_size
  for seq = 1, total_batches do
    local first = (seq - 1) * size + 1
    local last = math.min(first + size - 1, count)
    local indices = {}
    for position = first, last do
      indices[#indices + 1] = order and order[position] or position
    end
    batches[seq] = indices
  end
  return batches
end

-- Epoch-boundary checkpointing.  Only seeded loaders are resumable: the
-- private PRNG is rebuilt from the seed and advanced by `epoch` shuffles so the
-- next epoch produces the same order as the original run.  Call these methods
-- between epochs, not in the middle of an iterator.
function DataLoader:state_dict()
  return {
    epoch = self.epoch,
    seed = self.seed,
    shuffle = self.shuffle,
    batch_size = self.batch_size,
    drop_last = self.drop_last,
  }
end

function DataLoader:_rebuild_rng(epoch)
  if self.seed == nil then
    error("DataLoader: resuming requires a seeded loader", 3)
  end
  self.rng = create_rng(self.seed)
  if self.shuffle then
    local total = self.dataset:size()
    for _ = 1, epoch do
      local order = {}
      for i = 1, total do order[i] = i end
      self.rng:shuffle(order, total)
    end
  end
end

function DataLoader:load_state_dict(state)
  if type(state) ~= "table" or type(state.epoch) ~= "number" or
      state.epoch < 0 or state.epoch % 1 ~= 0 then
    error("DataLoader: invalid state_dict", 3)
  end
  if state.seed ~= nil and self.seed ~= nil and state.seed ~= self.seed then
    error("DataLoader: state seed does not match the loader", 3)
  end
  self.epoch = state.epoch
  self:_rebuild_rng(state.epoch)
  return self
end

function DataLoader:set_epoch(epoch)
  if type(epoch) ~= "number" or epoch < 0 or epoch % 1 ~= 0 then
    error("DataLoader: set_epoch expects a non-negative integer", 3)
  end
  self.epoch = epoch
  self:_rebuild_rng(epoch)
  return self
end

-- Returns a callable iterator over batches:
--   for inputs, targets in loader:iter() do ...
--   local first = loader:iter()()
function DataLoader:iter()
  if self.iterable then
    return self:_iterable_iter()
  end
  local dataset = self.dataset
  local total = dataset:size()
  local batch_indices = self:_epoch_batches(total)
  local total_batches = #batch_indices

  local num_workers = math.min(self.num_workers, total_batches)
  local iterator = setmetatable({
    loader = self,
    dataset = dataset,
    total = total,
    total_batches = total_batches,
    num_workers = num_workers,
    prefetch = self.prefetch,
    batch_indices = batch_indices,
    collate_fn = self.collate_fn,
    next_seq = 1,
    produce_seq = 1,
    ready = {},
    errors = {},
    first_error = nil,
    coroutines = {},
    started = {},
    worker_errors = {},
    closed = false,
  }, Iterator)

  for worker_id = 1, num_workers do
    iterator.coroutines[worker_id] = coroutine.create(function()
      return run_worker(worker_id, num_workers, dataset, total_batches,
        batch_indices, self.collate_fn)
    end)
  end

  self._iterators[iterator] = true
  return iterator
end

-- Close every live iterator created by this loader. Iterators also close
-- themselves at the end of an epoch or on the first error.
function DataLoader:close()
  local active = {}
  for iterator in pairs(self._iterators) do
    active[#active + 1] = iterator
  end
  for _, iterator in ipairs(active) do
    pcall(iterator.close, iterator)
  end
end

function DataLoader:__tostring()
  if self.iterable then
    return string.format(
      "DataLoader(iterable, batch_size=%s, num_workers=%d)",
      tostring(self.batch_size), self.num_workers)
  end
  return string.format(
    "DataLoader(%d samples, batch_size=%s, shuffle=%s, num_workers=%d, prefetch=%d)",
    self.dataset:size(), tostring(self.batch_size), tostring(self.shuffle),
    self.num_workers, self.prefetch)
end

local IterableDataset = {}
IterableDataset.__index = IterableDataset
IterableDataset.__typename = "IterableDataset"

function IterableDataset.new()
  return setmetatable({}, IterableDataset)
end

function IterableDataset:__iter__()
  error("IterableDataset:__iter__() is not implemented", 2)
end

setmetatable(IterableDataset, {
  __call = function(c, ...) return c.new(...) end,
})

local Sampler = {}
Sampler.__index = Sampler
Sampler.__typename = "Sampler"

function Sampler.new()
  return setmetatable({}, Sampler)
end

function Sampler:sample()
  error("Sampler:sample() is not implemented", 2)
end

setmetatable(Sampler, {
  __call = function(c, ...) return c.new(...) end,
})

local function default_convert(data)
  if torch.is_tensor(data) then return data end
  if type(data) == "number" or type(data) == "boolean" then
    return torch.tensor(data)
  end
  if type(data) == "table" then
    local result = {}
    for key, value in pairs(data) do result[key] = default_convert(value) end
    return result
  end
  return data
end

local function default_collate(batch)
  if type(batch) ~= "table" or #batch == 0 then
    error("default_collate expects a non-empty table of samples", 3)
  end
  local first = batch[1]
  if torch.is_tensor(first) then
    local list = {}
    for i = 1, #batch do list[i] = batch[i] end
    return torch.stack(list, 1)
  end
  if type(first) == "number" or type(first) == "boolean" then
    local list = {}
    for i = 1, #batch do list[i] = batch[i] end
    return torch.tensor(list)
  end
  if type(first) == "table" then
    local result = {}
    for key, value in pairs(first) do
      local values = {}
      for i = 1, #batch do values[i] = batch[i][key] end
      result[key] = default_collate(values)
    end
    return result
  end
  if type(first) == "string" then
    local copy = {}
    for i = 1, #batch do copy[i] = batch[i] end
    return copy
  end
  error("default_collate does not support sample type " .. type(first), 3)
end

local function get_worker_info()
  return nil
end

local StackDataset = {}
StackDataset.__index = StackDataset
StackDataset.__typename = "StackDataset"

function StackDataset.new(datasets)
  if type(datasets) ~= "table" or #datasets == 0 then
    error("StackDataset expects a non-empty table of datasets", 3)
  end
  local length = nil
  for i, dataset in ipairs(datasets) do
    if type(dataset) ~= "table" or dataset.size == nil or dataset.get == nil then
      error("StackDataset entry " .. i .. " is not an indexable Dataset", 3)
    end
    local size = dataset:size()
    if length == nil then
      length = size
    elseif size ~= length then
      error("StackDataset requires datasets of equal size", 3)
    end
  end
  return setmetatable({ datasets = datasets, length = length }, StackDataset)
end

function StackDataset:size()
  return self.length
end

function StackDataset:get(index)
  local result = {}
  for i, dataset in ipairs(self.datasets) do
    result[i] = dataset:get(index)
  end
  return result
end

setmetatable(StackDataset, {
  __call = function(c, ...) return c.new(...) end,
})

local ChainDataset = {}
ChainDataset.__index = ChainDataset
ChainDataset.__typename = "ChainDataset"

function ChainDataset.new(datasets)
  if type(datasets) ~= "table" or #datasets == 0 then
    error("ChainDataset expects a non-empty table of datasets", 3)
  end
  for i, dataset in ipairs(datasets) do
    if type(dataset) ~= "table" or dataset.__iter__ == nil then
      error("ChainDataset entry " .. i .. " is not an IterableDataset", 3)
    end
  end
  return setmetatable({ datasets = datasets }, ChainDataset)
end

function ChainDataset:__iter__()
  local index = 1
  local current = nil
  local datasets = self.datasets
  return function()
    while true do
      if current == nil then
        if index > #datasets then return nil end
        current = datasets[index]:__iter__()
        index = index + 1
      end
      local sample = current()
      if sample ~= nil then return sample end
      current = nil
    end
  end
end

setmetatable(ChainDataset, {
  __call = function(c, ...) return c.new(...) end,
})

local BufferedShuffleDataset = {}
BufferedShuffleDataset.__index = BufferedShuffleDataset
BufferedShuffleDataset.__typename = "BufferedShuffleDataset"

function BufferedShuffleDataset.new(dataset, buffer_size, seed)
  if type(dataset) ~= "table" or dataset.__iter__ == nil then
    error("BufferedShuffleDataset expects an IterableDataset", 3)
  end
  if type(buffer_size) ~= "number" or buffer_size < 1 or
      buffer_size % 1 ~= 0 then
    error("BufferedShuffleDataset buffer_size must be a positive integer", 3)
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("BufferedShuffleDataset seed must be an integer", 3)
  end
  local rng = seed ~= nil and create_rng(seed) or nil
  return setmetatable({ dataset = dataset, buffer_size = buffer_size,
    rng = rng }, BufferedShuffleDataset)
end

function BufferedShuffleDataset:__iter__()
  local source = self.dataset:__iter__()
  local buffer = {}
  local exhausted = false
  local rng = self.rng
  local function refill()
    while not exhausted and #buffer < self.buffer_size do
      local sample = source()
      if sample == nil then
        exhausted = true
      else
        buffer[#buffer + 1] = sample
      end
    end
  end
  refill()
  return function()
    if #buffer == 0 then return nil end
    local pick
    if rng ~= nil then
      pick = rng:next_int(#buffer)
    else
      pick = math.floor(torch.rand(1):item() * #buffer) + 1
    end
    local sample = buffer[pick]
    table.remove(buffer, pick)
    refill()
    return sample
  end
end

setmetatable(BufferedShuffleDataset, {
  __call = function(c, ...) return c.new(...) end,
})

local IterableIterator = {}
IterableIterator.__index = IterableIterator
IterableIterator.__typename = "DataLoaderIterableIterator"

IterableIterator.__call = function(iterator)
  return iterator:next()
end

function DataLoader:_iterable_iter()
  local source
  if self.dataset.__iter__ ~= nil then
    source = self.dataset:__iter__()
  else
    source = self.dataset:iter()
  end
  if type(source) ~= "function" then
    error("DataLoader: IterableDataset:__iter__() must return a function", 2)
  end
  local iterator = setmetatable({
    loader = self,
    next_sample = source,
    batch_size = self.batch_size,
    drop_last = self.drop_last,
    collate_fn = self.collate_fn,
    closed = false,
    exhausted = false,
  }, IterableIterator)
  self._iterators[iterator] = true
  return iterator
end

function IterableIterator:next()
  if self.closed or self.exhausted then
    self:close()
    return nil
  end
  local samples = {}
  local count = 0
  while count < self.batch_size do
    local ok, sample = pcall(self.next_sample)
    if not ok then
      self:close()
      error("DataLoader: iterable failed: " .. tostring(sample), 0)
    end
    if sample == nil then break end
    count = count + 1
    samples[count] = sample
  end
  if count == 0 or (count < self.batch_size and self.drop_last) then
    self:close()
    return nil
  end
  local result
  if self.collate_fn then
    result = pack(self.collate_fn(samples))
  else
    result = pack(default_collate(samples))
  end
  if count < self.batch_size then self.exhausted = true end
  return unpack(result, 1, result.n)
end

function IterableIterator:close()
  if self.closed then return end
  self.closed = true
  if self.loader then self.loader._iterators[self] = nil end
  self.next_sample = nil
  self.collate_fn = nil
end

return {
  Dataset = Dataset,
  IterableDataset = IterableDataset,
  Sampler = Sampler,
  default_collate = default_collate,
  default_convert = default_convert,
  get_worker_info = get_worker_info,
  TensorDataset = TensorDataset,
  Subset = Subset,
  ConcatDataset = ConcatDataset,
  MapDataset = MapDataset,
  Compose = Compose,
  random_split = random_split,
  SequentialSampler = SequentialSampler,
  RandomSampler = RandomSampler,
  SubsetRandomSampler = SubsetRandomSampler,
  WeightedRandomSampler = WeightedRandomSampler,
  BatchSampler = BatchSampler,
  DataLoader = DataLoader,
  StackDataset = StackDataset,
  ChainDataset = ChainDataset,
  BufferedShuffleDataset = BufferedShuffleDataset,
}
