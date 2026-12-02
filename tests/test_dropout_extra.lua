-- Dropout variants: Dropout1d/2d/3d, AlphaDropout, FeatureAlphaDropout.

local torch = require("torch")
local nn = require("torch.nn")

local function all(tensor, predicate)
  for _, value in ipairs(tensor:flatten():totable()) do
    if not predicate(value) then return false end
  end
  return true
end

test("Dropout1d zeroes channels and is identity in eval", function()
  local input = torch.ones(1, 2, 3, {dtype = torch.float64})
  assert_true(all(nn.Dropout1d(1)(input), function(v) return v == 0 end))
  local layer = nn.Dropout1d(0.5)
  layer:eval()
  assert_true(layer(input):equal(input))
  assert_true(nn.Dropout1d(0)(input):equal(input))
  assert_shape(nn.Dropout1d(0.5)(input), {1, 2, 3})
end)

test("Dropout2d drops whole channels", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  assert_true(all(nn.Dropout2d(1)(input), function(v) return v == 0 end))
  local output = nn.Dropout2d(0.5)(input)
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

test("Dropout3d handles 5-D inputs", function()
  local input = torch.ones(1, 2, 1, 1, 3, {dtype = torch.float64})
  assert_true(all(nn.Dropout3d(1)(input), function(v) return v == 0 end))
  assert_shape(nn.Dropout3d(0.5)(input), {1, 2, 1, 1, 3})
end)

test("AlphaDropout uses the SELU-preserving affine", function()
  local input = torch.ones(2, 2, {dtype = torch.float64})
  assert_true(nn.AlphaDropout(0)(input):equal(input))
  local alpha = -1.7580993408473766 * 1.0507009873554805
  assert_true(all(nn.AlphaDropout(1)(input), function(v)
    return math.abs(v - alpha) < 1e-12
  end))
  local mixed = nn.AlphaDropout(0.5)(input)
  local scale = 1.0507009873554805
  assert_true(all(mixed, function(v)
    return math.abs(v - scale) < 1e-12 or math.abs(v - alpha) < 1e-12
  end))
end)

test("FeatureAlphaDropout drops whole channels", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  local output = nn.FeatureAlphaDropout(0.5)(input)
  for channel = 1, 2 do
    local first = output:get(1, channel, 1, 1)
    for i = 1, 2 do
      for j = 1, 2 do
        assert_near(output:get(1, channel, i, j), first, 1e-12)
      end
    end
  end
  assert_true(all(nn.FeatureAlphaDropout(1)(input), function(v)
    return math.abs(v - (-1.7580993408473766 * 1.0507009873554805)) < 1e-12
  end))
end)

test("dropout variants honor inplace and float16", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float16}):reshape(2, 1)
  local layer = nn.Dropout1d(0, true)
  assert_true(layer(input) == input)
  assert_eq(nn.Dropout2d(0.5)(torch.ones(1, 2, 1, 1,
    {dtype = torch.float16})):dtype(), "float16")
  assert_eq(nn.AlphaDropout(0.5)(input):dtype(), "float16")
end)

test("dropout variants validate dimensions and probabilities", function()
  assert_error(function() nn.Dropout1d(-0.1) end, "probability")
  assert_error(function() nn.Dropout2d(1.1) end, "probability")
  assert_error(function() nn.Dropout1d(0.5)(torch.zeros(4)) end, "CL")
  assert_error(function() nn.Dropout2d(0.5)(torch.zeros(2, 2)) end, "CHW")
  assert_error(function() nn.Dropout3d(0.5)(torch.zeros(2, 2, 2)) end,
    "CDHW")
end)
