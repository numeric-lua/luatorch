-- Functional dropout variants: dropout1d/2d/3d, alpha_dropout,
-- feature_alpha_dropout.

local torch = require("torch")
local F = require("torch.nn.functional")

local function all(tensor, predicate)
  for _, value in ipairs(tensor:flatten():totable()) do
    if not predicate(value) then return false end
  end
  return true
end

test("dropout1d drops channels", function()
  local input = torch.ones(1, 2, 3, {dtype = torch.float64})
  assert_true(all(F.dropout1d(input, 1, true), function(v) return v == 0 end))
  assert_true(F.dropout1d(input, 0, true):equal(input))
  assert_true(F.dropout1d(input, 1, false):equal(input))
end)

test("dropout2d drops whole channels", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  assert_true(all(F.dropout2d(input, 1, true), function(v) return v == 0 end))
  local output = F.dropout2d(input, 0.5, true)
  for channel = 1, 2 do
    local first = output:get(1, channel, 1, 1)
    for i = 1, 2 do
      for j = 1, 2 do
        assert_near(output:get(1, channel, i, j), first, 1e-12)
      end
    end
    assert_true(first == 0 or first == 2)
  end
end)

test("dropout3d handles 5-D inputs", function()
  local input = torch.ones(1, 2, 1, 1, 3, {dtype = torch.float64})
  assert_true(all(F.dropout3d(input, 1, true), function(v) return v == 0 end))
  assert_shape(F.dropout3d(input, 0.5, true), {1, 2, 1, 1, 3})
end)

test("alpha_dropout uses the SELU-preserving affine", function()
  local input = torch.ones(2, 2, {dtype = torch.float64})
  assert_true(F.alpha_dropout(input, 0, true):equal(input))
  local alpha = -1.7580993408473766 * 1.0507009873554805
  assert_true(all(F.alpha_dropout(input, 1, true), function(v)
    return math.abs(v - alpha) < 1e-12
  end))
  local mixed = F.alpha_dropout(input, 0.5, true)
  local scale = 1.0507009873554805
  assert_true(all(mixed, function(v)
    return math.abs(v - scale) < 1e-12 or math.abs(v - alpha) < 1e-12
  end))
end)

test("feature_alpha_dropout drops whole channels", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  local output = F.feature_alpha_dropout(input, 0.5, true)
  for channel = 1, 2 do
    local first = output:get(1, channel, 1, 1)
    for i = 1, 2 do
      for j = 1, 2 do
        assert_near(output:get(1, channel, i, j), first, 1e-12)
      end
    end
  end
end)

test("dropout functions preserve dtypes and inplace", function()
  local half = torch.ones(1, 2, 2, {dtype = torch.float16})
  assert_eq(F.dropout1d(half, 0.5, true):dtype(), "float16")
  assert_eq(F.dropout2d(torch.ones(1, 2, 1, 1,
    {dtype = torch.float16}), 0.5, true):dtype(), "float16")
  assert_eq(F.alpha_dropout(half, 0.5, true):dtype(), "float16")
  local x = torch.ones(1, 2, 1, 1, {dtype = torch.float64})
  assert_true(F.dropout2d(x, 0, true, true) == x)
end)

test("dropout functions validate dimensions and probabilities", function()
  assert_error(function() F.dropout1d(torch.zeros(3), 0.5, true) end,
    "dimensions")
  assert_error(function() F.dropout2d(torch.zeros(1, 2), 0.5, true) end,
    "dimensions")
  assert_error(function() F.dropout3d(torch.zeros(1, 2, 2), 0.5, true) end,
    "dimensions")
  assert_error(function() F.alpha_dropout(torch.zeros(2), 1.1, true) end,
    "probability")
  assert_error(function()
    F.feature_alpha_dropout(torch.zeros(2), -0.1, true)
  end, "probability")
end)
