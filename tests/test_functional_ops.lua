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
