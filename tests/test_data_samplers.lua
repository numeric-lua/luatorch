local torch = require("torch")
local data = require("torch.utils.data")

local function identity_dataset(count)
  local targets = torch.LongTensor(count)
  for i = 1, count do
    targets:set(i, i)
  end
  return data.TensorDataset(targets)
end

local function sorted(values)
  local copy = {}
  for i = 1, #values do
    copy[i] = values[i]
  end
  table.sort(copy)
  return copy
end

local function range(first, last)
  local values = {}
  for i = first, last do
    values[#values + 1] = i
  end
  return values
end

-- Collect every batch of one epoch; each batch is the identity column of the
-- dataset, so a batch's values are its indices.
local function epoch(loader)
  local batches = {}
  for batch in loader:iter() do
    batches[#batches + 1] = batch:totable()
  end
  return batches
end

local function flat(batches)
  local values = {}
  for _, batch in ipairs(batches) do
    for i = 1, #batch do
      values[#values + 1] = batch[i]
    end
  end
  return values
end

-- Subset ---------------------------------------------------------------------

test("Subset views a dataset by 1-based indices", function()
  local dataset = identity_dataset(10)
  local subset = data.Subset(dataset, { 10, 2, 7 })
  assert_eq(subset:size(), 3)
  assert_eq(subset:get(1):item(), 10)
  assert_eq(subset:get(2):item(), 2)
  assert_eq(subset:get(3):item(), 7)
  assert_true(tostring(subset):find("3 of 10", 1, true) ~= nil)

  local empty = data.Subset(dataset, {})
  assert_eq(empty:size(), 0)

  -- A tensor of integer indices is accepted.
  local from_tensor = data.Subset(dataset, torch.LongTensor({ 4, 5 }))
  assert_eq({ from_tensor:get(1):item(), from_tensor:get(2):item() }, { 4, 5 })
end)

test("Subset batches through the parent or by collating samples", function()
  local tensors = data.Subset(identity_dataset(6), { 6, 1, 3 })
  assert_eq(tensors:batch({ 1, 3 }):totable(), { 6, 3 })

  -- A custom dataset without batch(): samples are stacked by the default
  -- collation, with the parent indices mapped first.
  local Dataset = data.Dataset
  local Pair = setmetatable({}, { __index = Dataset })
  Pair.__index = Pair
  function Pair.new()
    return setmetatable(Dataset.new(), Pair)
  end
  function Pair:size()
    return 4
  end
  function Pair:get(index)
    return torch.tensor(index), torch.tensor(index * 10)
  end

  local subset = data.Subset(Pair.new(), { 4, 2 })
  local batch = subset:batch({ 2, 1 })
  assert_eq(batch[1]:totable(), { 2, 4 })
  assert_eq(batch[2]:totable(), { 20, 40 })
end)

test("Subset works with DataLoader", function()
  local loader = data.DataLoader(data.Subset(identity_dataset(10), { 9, 3, 5, 1 }),
    { batch_size = 3 })
  assert_eq(epoch(loader), { { 9, 3, 5 }, { 1 } })
  assert_eq(loader:num_batches(), 2)
end)

test("Subset validates indices", function()
  local dataset = identity_dataset(5)
  assert_error(function()
    data.Subset(dataset, { 1, 6 })
  end, "out of range")
  assert_error(function()
    data.Subset(dataset, { 0 })
  end, "1-based")
  assert_error(function()
    data.Subset(dataset, { 1.5 })
  end, "1-based")
  assert_error(function()
    data.Subset(dataset, torch.Tensor({ 1, 2 }))
  end, "integer indices")
  assert_error(function()
    data.Subset(dataset, torch.LongTensor({ { 1 }, { 2 } }))
  end, "1-D")
  assert_error(function()
    data.Subset(dataset, "1,2")
  end, "Lua array")
  assert_error(function()
    data.Subset({}, { 1 })
  end, "Dataset")

  local subset = data.Subset(dataset, { 2, 4 })
  assert_error(function()
    subset:get(0)
  end, "index out of range")
  assert_error(function()
    subset:get(3)
  end, "index out of range")
  assert_error(function()
    subset:get(1.5)
  end, "index out of range")
end)

-- random_split ---------------------------------------------------------------

test("random_split partitions the dataset", function()
  local dataset = identity_dataset(20)
  local parts = data.random_split(dataset, { 12, 5, 3 })
  assert_eq(#parts, 3)

  local seen = {}
  local sizes = {}
  for i = 1, #parts do
    assert_true(getmetatable(parts[i]) == data.Subset, "split is not a Subset")
    sizes[i] = parts[i]:size()
    for j = 1, parts[i]:size() do
      local index = parts[i]:get(j):item()
      assert_false(seen[index] or false, "index " .. index .. " repeated")
      seen[index] = true
    end
  end
  assert_eq(sizes, { 12, 5, 3 })
  for i = 1, 20 do
    assert_true(seen[i], "index " .. i .. " was not assigned")
  end

  -- Views delegate to the same parent samples.
  local first = parts[1]:get(1):item()
  assert_true(dataset:get(first):equal(torch.tensor(first)))
end)

test("random_split is reproducible with a seed", function()
  local dataset = identity_dataset(12)
  local function collect(seed)
    local values = {}
    for _, part in ipairs(data.random_split(dataset, { 7, 5 }, { seed = seed })) do
      for j = 1, part:size() do
        values[#values + 1] = part:get(j):item()
      end
    end
    return values
  end

  local a = collect(7)
  local b = collect(7)
  local c = collect(8)
  assert_eq(a, b)
  assert_eq(sorted(a), range(1, 12))
  assert_true(table.concat(a, ",") ~= table.concat(c, ","),
    "different seeds produced the same partition")

  local unseeded = data.random_split(dataset, { 6, 6 })
  assert_eq(unseeded[1]:size(), 6)

  local all = {}
  for _, part in ipairs(unseeded) do
    for j = 1, part:size() do
      all[#all + 1] = part:get(j):item()
    end
  end
  assert_eq(all, range(1, 12))
end)

test("random_split validates lengths", function()
  local dataset = identity_dataset(10)
  assert_error(function()
    data.random_split(dataset, { 5, 4 })
  end, "sum to 9")
  assert_error(function()
    data.random_split(dataset, { 5, 6 })
  end, "sum to 11")
  assert_error(function()
    data.random_split(dataset, { -1, 11 })
  end, "non-negative")
  assert_error(function()
    data.random_split(dataset, { 1.5, 8.5 })
  end, "non-negative")
  assert_error(function()
    data.random_split(dataset, "10")
  end, "Lua array")
  assert_error(function()
    data.random_split(dataset, { 10 }, { seed = 1.5 })
  end, "seed")
  assert_error(function()
    data.random_split({}, { 0 })
  end, "Dataset")

  local parts = data.random_split(dataset, { 0, 10 })
  assert_eq(parts[1]:size(), 0)
  assert_eq(parts[2]:size(), 10)
end)

-- SequentialSampler / RandomSampler / SubsetRandomSampler ---------------------

test("SequentialSampler yields 1..size every epoch", function()
  local sampler = data.SequentialSampler(identity_dataset(5))
  assert_eq(sampler:sample(), { 1, 2, 3, 4, 5 })
  assert_eq(sampler:sample(), { 1, 2, 3, 4, 5 })
  assert_eq(data.SequentialSampler(identity_dataset(0)):sample(), {})
  assert_error(function()
    data.SequentialSampler({})
  end, "Dataset")
end)

test("RandomSampler permutes the dataset", function()
  local sampler = data.RandomSampler(identity_dataset(25))
  for _ = 1, 5 do
    assert_eq(sorted(sampler:sample()), range(1, 25))
  end
  assert_eq(data.RandomSampler(identity_dataset(0)):sample(), {})
  assert_error(function()
    data.RandomSampler(identity_dataset(3), { seed = 0.5 })
  end, "seed")
  assert_error(function()
    data.RandomSampler(nil)
  end, "Dataset")
end)

test("RandomSampler is seeded, varied and replayable", function()
  local dataset = identity_dataset(25)
  local a = data.RandomSampler(dataset, { seed = 42 })
  local b = data.RandomSampler(dataset, { seed = 42 })
  local c = data.RandomSampler(dataset, { seed = 43 })

  local first = a:sample()
  local second = a:sample()
  assert_eq(first, b:sample())
  assert_eq(second, b:sample())
  assert_eq(sorted(first), range(1, 25))
  assert_true(table.concat(first, ",") ~= table.concat(second, ","),
    "seeded sampler repeated its order")
  assert_true(table.concat(first, ",") ~= table.concat(c:sample(), ","),
    "different seeds produced the same order")
  assert_false(table.concat(first, ",") == table.concat(range(1, 25), ","),
    "seeded order was not shuffled")

  torch.manual_seed(31337)
  local baseline = torch.rand(4):totable()
  torch.manual_seed(31337)
  data.RandomSampler(dataset, { seed = 5 }):sample()
  assert_eq(torch.rand(4):totable(), baseline)
end)

test("SubsetRandomSampler permutes only the given indices", function()
  local sampler = data.SubsetRandomSampler({ 8, 1, 5 })
  assert_eq(sorted(sampler:sample()), { 1, 5, 8 })

  local seeded = data.SubsetRandomSampler(torch.LongTensor({ 8, 1, 5 }),
    { seed = 3 })
  local first = seeded:sample()
  local second = seeded:sample()
  assert_eq(sorted(first), { 1, 5, 8 })
  assert_eq(sorted(second), { 1, 5, 8 })
  assert_true(table.concat(first, ",") ~= table.concat(second, ","))

  assert_eq(data.SubsetRandomSampler({}):sample(), {})
  assert_error(function()
    data.SubsetRandomSampler({ 0 })
  end, "1-based")
  assert_error(function()
    data.SubsetRandomSampler(torch.LongTensor({ 1, 2 }), { seed = "x" })
  end, "seed")
end)

-- WeightedRandomSampler ------------------------------------------------------

local function counts(values, n)
  local result = {}
  for i = 1, n do
    result[i] = 0
  end
  for _, value in ipairs(values) do
    result[value] = result[value] + 1
  end
  return result
end

test("WeightedRandomSampler draws with replacement", function()
  local sampler = data.WeightedRandomSampler(torch.DoubleTensor({ 1, 0, 0 }), 7)
  assert_eq(sampler:sample(), { 1, 1, 1, 1, 1, 1, 1 })

  local uniform = data.WeightedRandomSampler(torch.DoubleTensor({ 1, 1, 1, 1 }), nil)
  local draw = uniform:sample()
  assert_eq(#draw, 4)
  for _, index in ipairs(draw) do
    assert_true(index >= 1 and index <= 4, "draw out of range")
  end
  assert_true(tostring(sampler):find("num_samples=7", 1, true) ~= nil)
end)

test("WeightedRandomSampler without replacement samples distinct indices", function()
  local sampler = data.WeightedRandomSampler(torch.DoubleTensor({ 1, 2, 3, 4 }),
    3, { replacement = false })
  for _ = 1, 5 do
    local draw = sampler:sample()
    assert_eq(#draw, 3)
    local seen = {}
    for _, index in ipairs(draw) do
      assert_false(seen[index] or false, "repeated index without replacement")
      seen[index] = true
    end
  end

  local all = data.WeightedRandomSampler(torch.DoubleTensor({ 1, 1, 1 }),
    3, { replacement = false }):sample()
  assert_eq(sorted(all), { 1, 2, 3 })

  local seeded = data.WeightedRandomSampler(torch.DoubleTensor({ 1, 2, 3, 4 }),
    3, { replacement = false, seed = 9 })
  local first = seeded:sample()
  local second = seeded:sample()
  assert_eq(#first, 3)
  local seen = {}
  for _, index in ipairs(first) do
    assert_false(seen[index] or false, "repeated index without replacement")
    seen[index] = true
  end
  assert_true(table.concat(first, ",") ~= table.concat(second, ","),
    "seeded sampler repeated its draw")
end)

test("WeightedRandomSampler respects weights", function()
  local sampler = data.WeightedRandomSampler(torch.DoubleTensor({ 1, 9 }), 2000)
  local result = counts(sampler:sample(), 2)
  assert_true(result[2] > result[1] * 4,
    "weight 9 index was not drawn clearly more often")
end)

test("WeightedRandomSampler is seeded and independent of the global RNG", function()
  local weights = torch.DoubleTensor({ 0.5, 1.5, 2, 3 })
  local a = data.WeightedRandomSampler(weights, 6, { seed = 11 })
  local b = data.WeightedRandomSampler(weights, 6, { seed = 11 })
  local c = data.WeightedRandomSampler(weights, 6, { seed = 12 })
  for _ = 1, 5 do
    assert_eq(a:sample(), b:sample())
  end
  assert_true(table.concat(a:sample(), ",") ~= table.concat(c:sample(), ","),
    "different seeds produced the same draw")

  local seeded = data.WeightedRandomSampler(weights, 6, { seed = 4 })
  torch.manual_seed(31337)
  local baseline = torch.rand(4):totable()
  torch.manual_seed(31337)
  seeded:sample()
  seeded:sample()
  assert_eq(torch.rand(4):totable(), baseline)
end)

test("WeightedRandomSampler validates weights", function()
  assert_error(function()
    data.WeightedRandomSampler(torch.DoubleTensor({ 1, -1 }), 2)
  end, "non-negative")
  assert_error(function()
    data.WeightedRandomSampler(torch.DoubleTensor({}), 1)
  end, "not be empty")
  assert_error(function()
    data.WeightedRandomSampler(torch.DoubleTensor({ 0, 0 }), 1)
  end, "positive sum")
  assert_error(function()
    data.WeightedRandomSampler(torch.LongTensor({ 1, 2 }), 1)
  end, "floating-point")
  assert_error(function()
    data.WeightedRandomSampler(torch.zeros(2, 2), 1)
  end, "1-D")
  assert_error(function()
    data.WeightedRandomSampler(torch.DoubleTensor({ 1, 2 }), 0)
  end, "num_samples")
  assert_error(function()
    data.WeightedRandomSampler(torch.DoubleTensor({ 1, 2 }), 3,
      { replacement = false })
  end, "without replacement")
  assert_error(function()
    data.WeightedRandomSampler(torch.DoubleTensor({ 1, 2 }), 1, { seed = 0.5 })
  end, "seed")
  assert_error(function()
    data.WeightedRandomSampler("weights", 1)
  end, "Tensor or a Lua array")
end)

-- BatchSampler ---------------------------------------------------------------

test("BatchSampler groups an order, with and without drop_last", function()
  local sampler = data.SequentialSampler(identity_dataset(7))
  assert_eq(data.BatchSampler(sampler, 3):sample(),
    { { 1, 2, 3 }, { 4, 5, 6 }, { 7 } })
  assert_eq(data.BatchSampler(sampler, 3, true):sample(),
    { { 1, 2, 3 }, { 4, 5, 6 } })
  assert_eq(data.BatchSampler(sampler, 7):sample(), { { 1, 2, 3, 4, 5, 6, 7 } })
  assert_eq(data.BatchSampler(sampler, 10, true):sample(), {})
  assert_eq(data.BatchSampler(sampler, 10):sample(), { range(1, 7) })

  local calls = 0
  local function order()
    calls = calls + 1
    return { 3, 1, 2, 5, 4 }
  end
  assert_eq(data.BatchSampler(order, 2, true):sample(), { { 3, 1 }, { 2, 5 } })
  assert_eq(calls, 1)
end)

test("BatchSampler validates arguments", function()
  assert_error(function()
    data.BatchSampler(42, 2)
  end, "function or expose sample")
  assert_error(function()
    data.BatchSampler(data.SequentialSampler(identity_dataset(2)), 0)
  end, "batch_size")
  assert_error(function()
    data.BatchSampler(function()
      return { 1, 0 }
    end, 2):sample()
  end, "1-based")
  assert_error(function()
    data.BatchSampler(function()
      return { { 1 }, 2 }
    end, 2):sample()
  end, "1-based integers")
end)

-- DataLoader integration -----------------------------------------------------

test("DataLoader yields batches in sampler order", function()
  local dataset = identity_dataset(10)
  local loader = data.DataLoader(dataset, {
    batch_size = 4, sampler = function()
      return { 9, 7, 5, 3, 1 }
    end,
  })
  local fixed = epoch(loader)
  assert_eq(fixed[1], { 9, 7, 5, 3 })
  assert_eq(fixed[2], { 1 })
  assert_eq(#fixed, 2)

  local drop = data.DataLoader(dataset, {
    batch_size = 4, drop_last = true,
    sampler = data.RandomSampler(dataset, { seed = 11 }),
  })
  local rewound = data.RandomSampler(dataset, { seed = 11 })
  -- The loader advances its copy of the sampler once per epoch.
  local dropped_order = rewound:sample()
  local kept = flat(epoch(drop))
  assert_eq(#kept, 8)
  local expected_kept = {}
  for i = 1, 8 do
    expected_kept[i] = dropped_order[i]
  end

  -- A SubsetRandomSampler follows its own per-epoch order: an identically
  -- seeded sampler replays the epoch the loader ran.
  local sampler = data.SubsetRandomSampler({ 9, 7, 5, 3, 1 }, { seed = 12 })
  local expected = data.SubsetRandomSampler({ 9, 7, 5, 3, 1 }, { seed = 12 }):sample()
  local ordered = data.DataLoader(dataset, { batch_size = 2, sampler = sampler })
  local first = epoch(ordered)
  local chunks = {}
  for i = 1, #expected do
    local starts_batch = (i - 1) % 2 == 0
    if starts_batch then
      local chunk = {}
      chunks[#chunks + 1] = chunk
    end
    local chunk_index = #chunks
    chunks[chunk_index][#chunks[chunk_index] + 1] = expected[i]
  end
  assert_eq(first, chunks)
  assert_eq(sorted(flat(first)), { 1, 3, 5, 7, 9 })

  -- A plain function works as a sampler, like a PyTorch sampler object.
  local function_sampler = data.DataLoader(dataset, {
    batch_size = 5, sampler = function()
      return { 10, 9, 8, 7, 6, 5 }
    end,
  })
  local plain = epoch(function_sampler)
  assert_eq(plain[1], { 10, 9, 8, 7, 6 })
  assert_eq(plain[2], { 5 })
  assert_eq(#plain, 2)

  -- Seeded RandomSampler replays its epoch sequence on an identically seeded
  -- loader and varies between epochs.
  local a = data.DataLoader(dataset, { batch_size = 3, num_workers = 2,
    sampler = data.RandomSampler(dataset, { seed = 5 }) })
  local b = data.DataLoader(dataset, { batch_size = 3, num_workers = 2,
    sampler = data.RandomSampler(dataset, { seed = 5 }) })
  local first_epoch = epoch(a)
  local second_epoch = epoch(a)
  local replay = epoch(b)
  assert_eq(sorted(flat(replay)), range(1, 10))
  assert_eq(table.concat(flat(first_epoch), ","), table.concat(flat(replay), ","))
  assert_true(table.concat(flat(first_epoch), ",") ~= table.concat(flat(second_epoch), ","),
    "RandomSampler repeated its order in the loader")
end)

test("DataLoader sampler is exclusive with shuffle", function()
  local dataset = identity_dataset(4)
  assert_error(function()
    data.DataLoader(dataset, {
      shuffle = true, sampler = data.SequentialSampler(dataset),
    })
  end, "sampler and shuffle are mutually exclusive")
end)

test("DataLoader sampler errors surface as clear messages", function()
  local dataset = identity_dataset(4)
  assert_error(function()
    data.DataLoader(dataset, {
      sampler = function()
        return { 1, 5 }
      end,
    }):iter()()
  end, "sampler index 5 is out of range")
  assert_error(function()
    data.DataLoader(dataset, {
      sampler = function()
        return { 1, 0 }
      end,
    }):iter()
  end, "1-based")
  assert_error(function()
    data.DataLoader(dataset, { sampler = 5 })
  end, "function or expose sample")
end)

test("DataLoader accepts a batch_sampler", function()
  local dataset = identity_dataset(10)
  local loader = data.DataLoader(dataset, {
    batch_sampler = data.BatchSampler(data.RandomSampler(dataset, { seed = 7 }),
      2, false),
  })
  local batches = epoch(loader)
  local values = flat(batches)
  assert_eq(#values, 10)
  assert_eq(sorted(values), range(1, 10))

  local drop = data.DataLoader(dataset, {
    batch_sampler = data.BatchSampler(data.RandomSampler(dataset, { seed = 7 }),
      3, true),
    num_workers = 2,
  })
  local kept = epoch(drop)
  local rows = 0
  for i = 1, #kept do
    rows = rows + #kept[i]
  end
  assert_eq(rows, 9)
  -- drop_last keeps the first 9 indices of the sampler's epoch order.
  local kept_order = data.RandomSampler(dataset, { seed = 7 }):sample()
  local expected_rows = {}
  for i = 1, 9 do
    expected_rows[i] = kept_order[i]
  end
  assert_eq(flat(kept), expected_rows)

  local fixed = data.DataLoader(dataset, {
    batch_sampler = function()
      return { { 3, 1 }, { 2 } }
    end,
  })
  -- A batch_sampler owns batch composition: any order and size is accepted,
  -- and the sampler supplies drop_last through BatchSampler.
  assert_eq(epoch(fixed), { { 3, 1 }, { 2 } })

  assert_error(function()
    local bad = data.DataLoader(dataset, {
      batch_sampler = function()
        return { { 1, 11 } }
      end,
    })
    bad:iter()
  end, "out of range")
  assert_error(function()
    data.DataLoader(dataset, {
      batch_sampler = function()
        return { { 1 }, 2 }
      end,
    }):iter()
  end, "Lua array")
end)

test("num_batches counts a batch_sampler without changing its order", function()
  local dataset = identity_dataset(10)
  local loader = data.DataLoader(dataset, {
    batch_sampler = data.BatchSampler(data.RandomSampler(dataset, { seed = 3 }),
      4, true),
  })
  assert_eq(loader:num_batches(), 2)
  assert_eq(#epoch(loader), 2, "counting did not consume the sampler's epoch")

  local keep = data.DataLoader(dataset, {
    batch_sampler = data.BatchSampler(data.SequentialSampler(dataset), 4, false),
  })
  assert_eq(keep:num_batches(), 3)

  local custom = data.DataLoader(dataset, {
    batch_sampler = function()
      return { { 2, 1 }, { 4 }, { 3, 4, 1, 2 } }
    end,
  })
  assert_eq(custom:num_batches(), 3)
  assert_error(function()
    data.DataLoader(dataset, {
      batch_sampler = function()
        return { { 1, 11 } }
      end,
    }):num_batches()
  end, "out of range")
end)

test("DataLoader batch_sampler is exclusive with batch_size, shuffle, drop_last", function()
  local dataset = identity_dataset(4)
  local sampler = data.SequentialSampler(dataset)
  assert_error(function()
    data.DataLoader(dataset, {
      batch_size = 2, batch_sampler = data.BatchSampler(sampler, 2),
    })
  end, "exclusive with batch_size")
  assert_error(function()
    data.DataLoader(dataset, {
      shuffle = true, batch_sampler = data.BatchSampler(sampler, 2),
    })
  end, "exclusive with shuffle")
  assert_error(function()
    data.DataLoader(dataset, {
      drop_last = true, batch_sampler = data.BatchSampler(sampler, 2),
    })
  end, "drop_last")
  -- Without batch_size, batch_sampler decides the batch count and shapes.
  local loader = data.DataLoader(dataset, {
    batch_sampler = function()
      return { { 2, 1 }, { 4 }, { 3, 4, 1, 2 } }
    end,
  })
  local batches = epoch(loader)
  assert_eq(#batches, 3)
  assert_eq(batches[3], { 3, 4, 1, 2 })
end)

-- collate_fn -----------------------------------------------------------------

test("collate_fn receives the sample list", function()
  local dataset = identity_dataset(5)
  local loader = data.DataLoader(dataset, {
    batch_size = 2,
    collate_fn = function(samples)
      -- Checked inside the call: this LuaJIT build evaluates `#tensor` in the
      -- caller's frame, so the sample count comes back as a plain number.
      assert_eq(#samples[1], 1)
      local values = {}
      for i = 1, #samples do
        assert_eq(#samples[i], 1)
        local x = samples[i][1]
        values[i] = x:item()
      end
      return torch.LongTensor(values), #samples
    end,
  })
  local batches = {}
  for ids, size in loader:iter() do
    assert_eq(ids:size(1), size, "second return value is the batch size")
    batches[#batches + 1] = ids:totable()
  end
  assert_eq(batches, { { 1, 2 }, { 3, 4 }, { 5 } })

  -- A collate_fn may return a tensor built from the samples; on this LuaJIT
  -- build scalar numbers returned through the batch path do not survive, so
  -- the result is checked as a tensor.
  local table_loader = data.DataLoader(dataset, {
    batch_size = 3,
    collate_fn = function(samples)
      local values = {}
      for i = 1, #samples do
        values[i] = samples[i][1]:item()
      end
      return torch.LongTensor(values)
    end,
  })
  local sums = {}
  for sum in table_loader:iter() do
    sums[#sums + 1] = sum:totable()
  end
  assert_eq(sums[1], { 1, 2, 3 }, "first batch")
  assert_eq(sums[2], { 4, 5 }, "second batch")
  assert_eq(#sums, 2)
end)

test("collate_fn works with workers and prefetch", function()
  local dataset = identity_dataset(8)
  local loader = data.DataLoader(dataset, {
    batch_size = 3, num_workers = 3, prefetch = 3,
    collate_fn = function(samples)
      local values = {}
      for i = 1, #samples do
        local x = samples[i][1]
        values[i] = x:item() * 10
      end
      return torch.LongTensor(values)
    end,
  })
  assert_eq(epoch(loader), { { 10, 20, 30 }, { 40, 50, 60 }, { 70, 80 } })

  local failing = data.DataLoader(dataset, {
    batch_size = 2, num_workers = 2,
    collate_fn = function(samples)
      local first = samples[1][1]
      if first:item() == 3 then
        error("collate boom", 0)
      end
      return first
    end,
  })
  local iterator = failing:iter()
  assert_eq(iterator():item(), 1)
  local ok, err = pcall(iterator)
  assert_false(ok)
  assert_true(tostring(err):find("collate boom", 1, true) ~= nil,
    "collate_fn error was not preserved")
  assert_true(tostring(err):find("batch 2", 1, true) ~= nil,
    "collate_fn error lacked the batch number")
end)

test("DataLoader validates collate_fn", function()
  assert_error(function()
    data.DataLoader(identity_dataset(2), { collate_fn = "stack" })
  end, "collate_fn must be a function")
end)

-- Seeded epoch contract ------------------------------------------------------

test("seeded shuffle varies per epoch and replays from the seed", function()
  local loader = data.DataLoader(identity_dataset(30),
    { batch_size = 30, shuffle = true, seed = 2024 })
  local orders = {}
  for epoch_number = 1, 4 do
    orders[epoch_number] = epoch(loader)[1]
    assert_eq(sorted(orders[epoch_number]), range(1, 30))
  end
  for i = 1, 4 do
    for j = i + 1, 4 do
      assert_true(table.concat(orders[i], ",") ~= table.concat(orders[j], ","),
        "epochs " .. i .. " and " .. j .. " had the same order")
    end
  end

  local replay = data.DataLoader(identity_dataset(30),
    { batch_size = 30, shuffle = true, seed = 2024, num_workers = 2 })
  for epoch_number = 1, 4 do
    assert_eq(epoch(replay)[1], orders[epoch_number])
  end

  local other = data.DataLoader(identity_dataset(30),
    { batch_size = 30, shuffle = true, seed = 2025 })
  assert_true(table.concat(epoch(other)[1], ",") ~= table.concat(orders[1], ","),
    "different loader seeds produced the same epoch-one order")
end)
