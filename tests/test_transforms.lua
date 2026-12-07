local torch = require("torch")
local data = require("torch.utils.data")

test("MapDataset applies a transform per sample", function()
  local dataset = data.TensorDataset(torch.arange(0, 6):reshape(3, 2))
  local mapped = data.MapDataset(dataset, function(sample) return sample:mul(2) end)
  assert_eq(mapped:size(), 3)
  assert_eq(mapped:get(2):totable(), { 4, 6 })
  local loader = data.DataLoader(mapped, { batch_size = 2 })
  local batches = 0
  for batch in loader:iter() do
    batches = batches + 1
    assert_eq(batch:size(2), 2)
    assert_true(batch:size(1) == 1 or batch:size(1) == 2)
  end
  assert_eq(batches, 2)
end)

test("Compose chains transforms left-to-right", function()
  local transform = data.Compose({
    function(value) return value:add(1) end,
    function(value) return value:mul(2) end,
  })
  assert_eq(transform(torch.tensor({ 1.0, 2.0 })):totable(), { 4, 6 })
  local mapped = data.MapDataset(
    data.TensorDataset(torch.tensor({ { 1.0 }, { 2.0 } })), transform)
  assert_eq(mapped:get(1):totable(), { 4 })
end)

test("MapDataset transform may return multiple values", function()
  local dataset = data.TensorDataset(torch.tensor({ { 1.0 }, { 2.0 } }),
    torch.tensor({ { 3.0 }, { 4.0 } }))
  local mapped = data.MapDataset(dataset, function(first, second)
    return first:mul(2), second:add(1)
  end)
  local a, b = mapped:get(1)
  assert_eq(a:totable(), { 2 })
  assert_eq(b:totable(), { 4 })
  local loader = data.DataLoader(mapped, { batch_size = 2 })
  local first, second = loader:iter()()
  assert_eq(first:sizes(), { 2, 1 })
  assert_eq(second:sizes(), { 2, 1 })
end)

test("transforms validate their inputs", function()
  local dataset = data.TensorDataset(torch.tensor({ { 1.0 } }))
  assert_error(function() data.MapDataset(dataset, 1) end, "callable")
  assert_error(function() data.Compose({ function() end, 1 }) end, "callable")
  assert_error(function() data.MapDataset({}, function() end) end, "Dataset")
end)
