-- DataLoader support for IterableDataset.

local torch = require("torch")
local data = torch.utils.data

local function make_dataset(count, options)
  local dataset = data.IterableDataset()
  function dataset:__iter__()
    local index = 0
    return function()
      index = index + 1
      if index <= count then return torch.tensor(index) end
      return nil
    end
  end
  return dataset
end

test("IterableDataset batches samples", function()
  local loader = data.DataLoader(make_dataset(5), { batch_size = 2 })
  local batches = {}
  for batch in loader:iter() do
    batches[#batches + 1] = batch
  end
  assert_eq(#batches, 3)
  assert_shape(batches[1], {2})
  assert_shape(batches[3], {1})
end)

test("IterableDataset honors drop_last", function()
  local loader = data.DataLoader(make_dataset(5),
    { batch_size = 2, drop_last = true })
  local count = 0
  for _ in loader:iter() do count = count + 1 end
  assert_eq(count, 2)
end)

test("IterableDataset uses a custom collate_fn", function()
  local loader = data.DataLoader(make_dataset(3), {
    batch_size = 2,
    collate_fn = function(samples)
      local total = 0
      for _, sample in ipairs(samples) do total = total + sample:item() end
      return torch.tensor(total)
    end,
  })
  local batches = {}
  for batch in loader:iter() do batches[#batches + 1] = batch:item() end
  assert_eq(batches[1], 3)
  assert_eq(batches[2], 3)
end)

test("IterableDataset iterator exhausts and closes", function()
  local loader = data.DataLoader(make_dataset(2), { batch_size = 1 })
  local iterator = loader:iter()
  assert_true(iterator() ~= nil)
  assert_true(iterator() ~= nil)
  assert_eq(iterator(), nil)
  assert_eq(iterator(), nil)
end)

test("IterableDataset rejects sampler options", function()
  local dataset = make_dataset(3)
  assert_error(function()
    data.DataLoader(dataset, { sampler = function() return {} end })
  end, "does not support samplers")
  assert_error(function()
    data.DataLoader(dataset, { shuffle = true })
  end, "shuffle")
  assert_error(function()
    data.DataLoader(dataset, { num_workers = 1 })
  end, "num_workers=0")
end)

test("IterableDataset loader tostring", function()
  local loader = data.DataLoader(make_dataset(1), { batch_size = 4 })
  local text = tostring(loader)
  assert_true(text:find("iterable", 1, true) ~= nil)
  assert_true(text:find("batch_size=4", 1, true) ~= nil)
end)

test("IterableDataset errors propagate", function()
  local dataset = data.IterableDataset()
  function dataset:__iter__()
    return function() error("boom") end
  end
  local loader = data.DataLoader(dataset)
  assert_error(function()
    for _ in loader:iter() do end
  end, "boom")
end)
