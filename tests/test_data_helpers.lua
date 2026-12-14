-- Data loader helper APIs: base classes, collate/convert, worker info.

local torch = require("torch")
local data = torch.utils.data

test("IterableDataset base class", function()
  local dataset = data.IterableDataset()
  assert_true(getmetatable(dataset) == data.IterableDataset)
  assert_error(function() dataset:__iter__() end, "not implemented")
end)

test("Sampler base class", function()
  local sampler = data.Sampler()
  assert_true(getmetatable(sampler) == data.Sampler)
  assert_error(function() sampler:sample() end, "not implemented")
end)

test("default_collate stacks tensors and scalars", function()
  local numbers = data.default_collate({1, 2, 3})
  assert_eq(numbers:totable(), {1, 2, 3})
  local tensors = data.default_collate({
    torch.tensor({1, 2}), torch.tensor({3, 4}) })
  assert_shape(tensors, {2, 2})
  assert_eq(tensors:totable(), {{1, 2}, {3, 4}})
end)

test("default_collate handles nested and keyed tables", function()
  local batch = {
    { input = torch.tensor({1}), target = 1 },
    { input = torch.tensor({2}), target = 2 },
  }
  local collated = data.default_collate(batch)
  assert_shape(collated.input, {2, 1})
  assert_eq(collated.target:totable(), {1, 2})
  local nested = data.default_collate({
    { {1, 2}, {3, 4} }, { {5, 6}, {7, 8} } })
  assert_eq(nested[1][1]:totable(), {1, 5})
  assert_eq(nested[2][2]:totable(), {4, 8})
end)

test("default_convert converts scalars recursively", function()
  local converted = data.default_convert({1, true, {2, torch.tensor({3})}})
  assert_true(torch.is_tensor(converted[1]))
  assert_true(torch.is_tensor(converted[2]))
  assert_true(torch.is_tensor(converted[3][1]))
  assert_true(converted[3][2] ~= nil)
  assert_eq(converted[1]:item(), 1)
end)

test("get_worker_info is nil in single-process mode", function()
  assert_eq(data.get_worker_info(), nil)
end)

test("data helpers validate their inputs", function()
  assert_error(function() data.default_collate({}) end, "non-empty")
  assert_error(function()
    data.default_collate({ function() end })
  end, "support")
end)
