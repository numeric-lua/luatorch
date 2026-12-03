local torch = require("torch")

local function f64(values)
  return torch.tensor(values, {dtype = torch.float64})
end

test("comparison wrappers accept tensors and scalars", function()
  local a = f64({1, 2, 3})
  local b = f64({2, 2, 2})
  assert_eq(torch.eq(a, 2):totable(), {false, true, false})
  assert_eq(torch.ne(a, 2):totable(), {true, false, true})
  assert_eq(torch.lt(a, 2):totable(), {true, false, false})
  assert_eq(torch.le(a, b):totable(), {true, true, false})
  assert_eq(torch.gt(a, 2):totable(), {false, false, true})
  assert_eq(torch.ge(a, b):totable(), {false, true, true})
end)

test("logical, maximum and minimum wrappers", function()
  local a = f64({1, 0, 3})
  local b = f64({0, 0, 4})
  assert_eq(torch.logical_and(a, b):totable(), {false, false, true})
  assert_eq(torch.logical_or(a, b):totable(), {true, false, true})
  assert_eq(torch.logical_not(a):totable(), {false, true, false})
  assert_eq(torch.maximum(a, b):totable(), {1, 0, 4})
  assert_eq(torch.minimum(a, b):totable(), {0, 0, 3})
end)

test("clone and detach wrappers", function()
  local input = f64({1, 2, 3})
  local copy = torch.clone(input)
  copy[1] = 99
  assert_eq(input[1]:item(), 1, "clone must copy storage")
  assert_eq(copy[1]:item(), 99)
  local attached = torch.tensor({1, 2},
    {dtype = torch.float64, requires_grad = true})
  assert_false(torch.detach(attached):requires_grad())
end)

test("cumulative and reduction wrappers", function()
  local a = f64({1, 2, 3})
  assert_eq(torch.cumsum(a, 1):totable(), {1, 3, 6})
  assert_eq(torch.cumprod(a, 1):totable(), {1, 2, 6})
  assert_true(torch.all(a):item())
  assert_true(torch.any(a):item())
  local matrix = f64({{1, 0}, {2, 3}})
  assert_eq(torch.all(matrix, 2):totable(), {false, true})
  assert_eq(torch.any(matrix, 2):totable(), {true, true})
  assert_near(torch.std(a):item(), 1.0, 1e-12)
  assert_near(torch.var(a):item(), 1.0, 1e-12)
  assert_near(torch.std(a, 1, false):item(), math.sqrt(2 / 3), 1e-12)
end)

test("functional wrappers reject non-tensors", function()
  for _, name in ipairs({"eq", "logical_and", "maximum", "clone", "detach",
      "logical_not", "cumsum", "cumprod", "all", "any", "std", "var"}) do
    assert_error(function() torch[name](1) end, "expects a tensor")
  end
end)

test("linear algebra functional wrappers", function()
  local matrix = torch.tensor({{4, 7}, {2, 6}}, {dtype = torch.float64})
  assert_near(torch.inverse(matrix):totable(), {{0.6, -0.7}, {-0.2, 0.4}},
    1e-12)
  assert_near(torch.det(matrix):item(), 10, 1e-12)
  local sign, logabsdet = torch.slogdet(matrix)
  assert_near(sign:item(), 1, 1e-12)
  assert_near(logabsdet:item(), math.log(10), 1e-12)

  local diagonal = torch.tensor({{3, 0}, {0, 2}}, {dtype = torch.float64})
  assert_near(torch.svdvals(diagonal):totable(), {3, 2}, 1e-12)
  assert_near(torch.pinv(torch.tensor({{2, 0}, {0, 4}},
    {dtype = torch.float64})):totable(), {{0.5, 0}, {0, 0.25}}, 1e-12)
  assert_near(torch.matrix_power(matrix, 2):totable(), {{30, 70}, {20, 50}},
    1e-12)
  assert_near(torch.vecdot(torch.tensor({1, 2}), torch.tensor({3, 4})):item(),
    11, 1e-12)
  assert_near(torch.norm(torch.tensor({3, 4}), 2):item(), 5, 1e-12)
  assert_eq(torch.select(torch.tensor({{1, 2}, {3, 4}}), 1, 2):totable(),
    {3, 4})
end)

test("linear algebra wrappers reject non-tensors", function()
  for _, name in ipairs({"inverse", "det", "slogdet", "matrix_exp",
      "svdvals", "select", "pinv", "matrix_power", "norm"}) do
    assert_error(function() torch[name](1) end, "expects a tensor")
  end
  assert_error(function() torch.vecdot(1, 2) end, "two tensors")
end)
