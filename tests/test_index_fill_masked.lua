local torch = require("torch")

test("index_fill writes the given positions", function()
  local base = torch.tensor({1, 2, 3, 4})
  local index = torch.tensor({2, 4}, {dtype = torch.int64})
  assert_eq(torch.index_fill(base, 1, index, 9):totable(), {1, 9, 3, 9})
end)

test("index_fill works along the second dimension", function()
  local base = torch.tensor({{1, 2, 3}, {4, 5, 6}})
  local index = torch.tensor({1, 3}, {dtype = torch.int64})
  assert_eq(base:index_fill(2, index, 0):totable(), {{0, 2, 0}, {0, 5, 0}})
end)

test("index_fill keeps the dtype and leaves the input untouched", function()
  local base = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  local index = torch.tensor({1, 1, 3}, {dtype = torch.int64})
  local result = base:index_fill(1, index, 7)
  assert_eq(result:dtype(), "float64")
  assert_near(result:totable(), {7, 2, 7}, 0)
  assert_near(base:totable(), {1, 2, 3}, 0)
end)

test("masked_scatter fills the true positions in order", function()
  local base = torch.tensor({1, 2, 3, 4})
  local mask = torch.tensor({true, false, true, false}, {dtype = torch.bool})
  local source = torch.tensor({9, 8})
  assert_eq(torch.masked_scatter(base, mask, source):totable(), {9, 2, 8, 4})
end)

test("masked_scatter walks 2-D tensors in row-major order", function()
  local base = torch.tensor({{1, 2}, {3, 4}})
  local mask = torch.tensor({{true, false}, {false, true}},
    {dtype = torch.bool})
  local source = torch.tensor({9, 8})
  assert_eq(base:masked_scatter(mask, source):totable(), {{9, 2}, {3, 8}})
end)

test("the new operations reject bad inputs", function()
  local base = torch.tensor({1, 2, 3})
  local float_mask = torch.tensor({1, 0, 1})
  local bool_mask = torch.tensor({true, false, false}, {dtype = torch.bool})
  local source = torch.tensor({9})
  assert_error(function() base:masked_scatter(float_mask, source) end,
    "bool tensor")
  assert_error(function() base:masked_scatter(bool_mask, "nope") end,
    "Tensors")
  assert_error(function() base:masked_scatter(bool_mask,
    torch.tensor({})) end)
  local index = torch.tensor({1}, {dtype = torch.int64})
  assert_error(function() base:index_fill(2, index, 0) end, "dim")
  assert_error(function() base:index_fill(1, "nope", 0) end, "index Tensor")
  assert_error(function() base:index_fill(1, index, "x") end,
    "numeric value")
end)
