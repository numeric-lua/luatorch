local torch = require("torch")
local data = require("torch.utils.data")

test("ConcatDataset maps indices across children", function()
  local first = data.TensorDataset(torch.tensor({ { 1.0 }, { 2.0 } }))
  local second = data.TensorDataset(torch.tensor({ { 3.0 }, { 4.0 }, { 5.0 } }))
  local joined = data.ConcatDataset({ first, second })
  assert_eq(joined:size(), 5)
  for i = 1, 5 do assert_eq(joined:get(i):get(1), i) end
  assert_error(function() joined:get(0) end, "out of range")
  assert_error(function() joined:get(6) end, "out of range")
end)

test("ConcatDataset works with DataLoader", function()
  local first = data.TensorDataset(torch.tensor({ { 1.0 }, { 2.0 } }))
  local second = data.TensorDataset(torch.tensor({ { 3.0 }, { 4.0 } }))
  local loader = data.DataLoader(data.ConcatDataset({ first, second }),
    { batch_size = 2 })
  local seen = 0
  for batch in loader:iter() do
    seen = seen + batch:size(1)
    assert_eq(batch:size(2), 1)
  end
  assert_eq(seen, 4)
end)

test("ConcatDataset validates inputs", function()
  assert_error(function() data.ConcatDataset({}) end, "non-empty")
  assert_error(function() data.ConcatDataset({ {} }) end, "Dataset")
end)
