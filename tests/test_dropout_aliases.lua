-- Top-level dropout aliases.

local torch = require("torch")

local function all(tensor, predicate)
  for _, value in ipairs(tensor:flatten():totable()) do
    if not predicate(value) then return false end
  end
  return true
end

test("torch.dropout delegates to functional dropout", function()
  local input = torch.ones(2, 3, {dtype = torch.float64})
  assert_true(torch.dropout(input, 0, true):equal(input))
  assert_true(torch.dropout(input, 1, true):equal(
    torch.zeros(2, 3, {dtype = torch.float64})))
  assert_true(torch.dropout(input, 1, false):equal(input))
end)

test("channel dropout aliases drop full channels", function()
  local x1 = torch.ones(1, 2, 3, {dtype = torch.float64})
  assert_true(all(torch.dropout1d(x1, 1, true), function(v) return v == 0 end))
  local x2 = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  assert_true(all(torch.dropout2d(x2, 1, true), function(v) return v == 0 end))
  local x3 = torch.ones(1, 2, 1, 1, 2, {dtype = torch.float64})
  assert_true(all(torch.dropout3d(x3, 1, true), function(v) return v == 0 end))
end)

test("torch.alpha_dropout uses the affine constant", function()
  local input = torch.ones(2, 2, {dtype = torch.float64})
  local alpha = -1.7580993408473766 * 1.0507009873554805
  assert_true(all(torch.alpha_dropout(input, 1, true), function(v)
    return math.abs(v - alpha) < 1e-12
  end))
end)

test("torch.feature_alpha_dropout drops whole channels", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  local output = torch.feature_alpha_dropout(input, 0.5, true)
  for channel = 1, 2 do
    local first = output:get(1, channel, 1, 1)
    for i = 1, 2 do
      for j = 1, 2 do
        assert_near(output:get(1, channel, i, j), first, 1e-12)
      end
    end
  end
end)

test("aliases honor inplace and eval mode", function()
  local x = torch.ones(1, 2, 1, 1, {dtype = torch.float64})
  assert_true(torch.dropout2d(x, 0, true, true) == x)
  assert_true(torch.dropout(x, 0.5, false, true) == x)
  assert_true(torch.alpha_dropout(x, 0.5, false, true) == x)
end)

test("aliases preserve dtypes", function()
  local half = torch.ones(1, 2, 1, 1, {dtype = torch.float16})
  assert_eq(torch.dropout(half, 0, true):dtype(), "float16")
  assert_eq(torch.dropout1d(torch.ones(1, 2, 1,
    {dtype = torch.float16}), 0, true):dtype(), "float16")
  assert_eq(torch.dropout2d(half, 0, true):dtype(), "float16")
  assert_eq(torch.dropout3d(torch.ones(1, 2, 1, 1, 1,
    {dtype = torch.float16}), 0, true):dtype(), "float16")
  assert_eq(torch.feature_alpha_dropout(half, 0, true):dtype(), "float16")
end)

test("aliases validate tensors", function()
  assert_error(function() torch.dropout(1, 0.5, true) end,
    "expects a tensor")
  assert_error(function() torch.dropout1d(1, 0.5, true) end,
    "expects a tensor")
  assert_error(function() torch.dropout2d(1, 0.5, true) end,
    "expects a tensor")
  assert_error(function() torch.dropout3d(1, 0.5, true) end,
    "expects a tensor")
  assert_error(function() torch.alpha_dropout(1, 0.5, true) end,
    "expects a tensor")
  assert_error(function() torch.feature_alpha_dropout(1, 0.5, true) end,
    "expects a tensor")
end)
