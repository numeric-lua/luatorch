-- StackDataset, ChainDataset, and BufferedShuffleDataset.

local torch = require("torch")
local data = torch.utils.data

local function iterable(values)
  local dataset = data.IterableDataset()
  function dataset:__iter__()
    local index = 0
    return function()
      index = index + 1
      if index <= #values then return torch.tensor(values[index]) end
      return nil
    end
  end
  return dataset
end

test("StackDataset combines indexable datasets", function()
  local a = data.TensorDataset(torch.tensor({1, 2}))
  local b = data.TensorDataset(torch.tensor({30, 40}))
  local stacked = data.StackDataset({ a, b })
  assert_eq(stacked:size(), 2)
  local sample = stacked:get(2)
  assert_eq(sample[1]:item(), 2)
  assert_eq(sample[2]:item(), 40)
end)

test("StackDataset requires equal sizes", function()
  local a = data.TensorDataset(torch.tensor({1}))
  local b = data.TensorDataset(torch.tensor({1, 2}))
  assert_error(function() data.StackDataset({ a, b }) end, "equal size")
end)

test("ChainDataset streams datasets sequentially", function()
  local chained = data.ChainDataset({ iterable({1, 2}), iterable({3}) })
  local output = {}
  for sample in chained:__iter__() do
    output[#output + 1] = sample:item()
  end
  assert_eq(output, {1, 2, 3})
end)

test("BufferedShuffleDataset emits every sample", function()
  local shuffled = data.BufferedShuffleDataset(iterable({1, 2, 3, 4, 5}), 3,
    123)
  local output = {}
  for sample in shuffled:__iter__() do
    output[#output + 1] = sample:item()
  end
  table.sort(output)
  assert_eq(output, {1, 2, 3, 4, 5})
end)

test("BufferedShuffleDataset is deterministic with a seed", function()
  local function collect(seed)
    local shuffled = data.BufferedShuffleDataset(iterable({1, 2, 3, 4, 5}),
      3, seed)
    local output = {}
    for sample in shuffled:__iter__() do output[#output + 1] = sample:item() end
    return output
  end
  assert_eq(collect(7), collect(7))
end)

test("DataLoader consumes chained iterable datasets", function()
  local chained = data.ChainDataset({ iterable({1, 2}), iterable({3, 4}) })
  local loader = data.DataLoader(chained, { batch_size = 3 })
  local batches = {}
  for batch in loader:iter() do batches[#batches + 1] = batch:totable() end
  assert_eq(#batches, 2)
  assert_eq(batches[1], {1, 2, 3})
  assert_eq(batches[2], {4})
end)

test("dataset wrappers validate inputs", function()
  assert_error(function() data.StackDataset({}) end, "non-empty")
  assert_error(function() data.ChainDataset({}) end, "non-empty")
  assert_error(function()
    data.BufferedShuffleDataset(iterable({1}), 0)
  end, "positive")
  assert_error(function()
    data.BufferedShuffleDataset(iterable({1}), 2, "bad")
  end, "integer")
end)
