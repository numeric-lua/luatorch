local torch = require("torch")

test("index_add accumulates duplicates and scales by alpha", function()
  local input = torch.zeros(3, 2, {dtype = torch.float64})
  local index = torch.tensor({1, 3, 3}, {dtype = torch.int64})
  local source = torch.tensor({{1, 1}, {2, 2}, {3, 3}},
    {dtype = torch.float64})
  assert_eq(input:index_add(1, index, source):totable(),
    {{1, 1}, {0, 0}, {5, 5}})
  assert_eq(input:index_add(1, index, source, 2):totable(),
    {{2, 2}, {0, 0}, {10, 10}})
end)

test("index_add_ mutates and returns the same tensor", function()
  local input = torch.zeros(3, 2, {dtype = torch.float64})
  local index = torch.tensor({1, 3}, {dtype = torch.int64})
  local source = torch.tensor({{1, 1}, {2, 2}}, {dtype = torch.float64})
  local result = input:index_add_(1, index, source)
  assert_true(rawequal(result, input), "index_add_ returns self")
  assert_eq(input:totable(), {{1, 1}, {0, 0}, {2, 2}})
end)

test("index_add validates index, shape and range", function()
  local input = torch.zeros(2, 2)
  local index = torch.tensor({3}, {dtype = torch.int64})
  local source = torch.ones(1, 2)
  assert_error(function() input:index_add(1, index, source) end,
    "out of range")
  assert_error(function() input:index_add(1, torch.tensor({{1}},
    {dtype = torch.int64}), source) end, "1-D")
  assert_error(function() input:index_add(1,
    torch.tensor({1}, {dtype = torch.int64}), torch.ones(2, 2)) end,
    "match the index length")
  assert_error(function() input:index_add(1, "nope", source) end,
    "Tensors")
  assert_error(function() torch.index_add_(1, 1, index, source) end,
    "expects input")
end)

test("nextafter moves one float towards the other operand", function()
  local x = torch.tensor({1.0, 1.0}, {dtype = torch.float64})
  local up = torch.nextafter(x, 2.0)
  local down = torch.nextafter(x, 0.0)
  assert_true(up[1]:item() > 1.0 and up[1]:item() < 1.0000001)
  assert_true(down[1]:item() < 1.0 and down[1]:item() > 0.9999999)
  assert_near(torch.nextafter(x, 1.0):totable(), {1.0, 1.0}, 0)
end)

test("nextafter keeps float32 and supports in-place updates", function()
  local x = torch.tensor({0.0}, {dtype = torch.float32})
  local result = x:nextafter_(1.0)
  assert_true(rawequal(result, x), "nextafter_ returns self")
  assert_true(x:item() > 0 and x:item() < 1e-40)
  assert_eq(x:dtype(), "float32")
end)

test("nextafter promotes integer tensors to float", function()
  local integers = torch.tensor({1, 2})
  local result = integers:nextafter(torch.tensor({2, 3}))
  assert_eq(result:dtype(), "float32")
  assert_true(result[1]:item() > 1 and result[1]:item() < 2)
end)
