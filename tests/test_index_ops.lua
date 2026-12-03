-- Indexing helpers: index_select, masked_select, masked_fill,
-- take_along_dim, index_add.

local torch = require("torch")

test("index_select gathers along a dimension", function()
  local x = torch.tensor({{1, 2}, {3, 4}, {5, 6}}, {dtype = torch.float64})
  local indices = torch.tensor({3, 1}, {dtype = torch.int64})
  assert_eq(torch.index_select(x, 1, indices):totable(),
    {{5, 6}, {1, 2}})
end)

test("masked_select keeps true entries", function()
  local x = torch.tensor({1, 2, 3, 4}, {dtype = torch.float64})
  local mask = torch.tensor({true, false, true, false})
  assert_eq(torch.masked_select(x, mask):totable(), {1, 3})
end)

test("masked_fill replaces true entries", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  local mask = torch.tensor({true, false, true})
  assert_eq(torch.masked_fill(x, mask, -1):totable(), {-1, 2, -1})
end)

test("take_along_dim gathers per-position indices", function()
  local x = torch.tensor({{1, 2, 3}, {4, 5, 6}}, {dtype = torch.float64})
  local indices = torch.tensor({{3}, {1}}, {dtype = torch.int64})
  assert_eq(torch.take_along_dim(x, indices, 2):totable(), {{3}, {4}})
end)

test("index_add accumulates sources with duplicates", function()
  local input = torch.zeros(3, 2, {dtype = torch.float64})
  local index = torch.tensor({1, 3, 3}, {dtype = torch.int64})
  local source = torch.tensor({{1, 1}, {2, 2}, {3, 3}},
    {dtype = torch.float64})
  local output = torch.index_add(input, 1, index, source)
  assert_eq(output:totable(), {{1, 1}, {0, 0}, {5, 5}})
  assert_eq(torch.index_add(input, 1, index, source, 2):totable(),
    {{2, 2}, {0, 0}, {10, 10}})
end)

test("index helpers preserve dtypes and gradients", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.index_select(x, 1, torch.tensor({2}, {dtype = torch.int64}))
    :sum():backward()
  assert_shape(x:grad(), {2, 2})

  local source = torch.tensor({{1, 1}}, {dtype = torch.float64,
    requires_grad = true})
  torch.index_add(torch.zeros(2, 2, {dtype = torch.float64}), 1,
    torch.tensor({2}, {dtype = torch.int64}), source):sum():backward()
  assert_shape(source:grad(), {1, 2})
end)

test("index helpers validate tensors and indices", function()
  local x = torch.zeros(2, 2)
  assert_error(function() torch.index_select(1, 1, torch.tensor({1})) end,
    "expects a tensor")
  assert_error(function() torch.masked_select(1, torch.tensor({true})) end,
    "expects a tensor")
  assert_error(function() torch.masked_fill(1, torch.tensor({true}), 0) end,
    "expects a tensor")
  assert_error(function() torch.take_along_dim(1, torch.tensor({1}), 1) end,
    "expects a tensor")
  assert_error(function()
    torch.index_add(x, 1, torch.tensor({3}, {dtype = torch.int64}),
      torch.ones(1, 2))
  end, "out of range")
end)
