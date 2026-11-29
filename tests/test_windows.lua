-- Window functions: hann, hamming, bartlett, blackman, kaiser.

local torch = require("torch")

test("hann_window supports periodic and symmetric forms", function()
  assert_tensor(torch.hann_window(5),
    {0, 0.3454915028125263, 0.9045084971874737, 0.9045084971874737,
      0.3454915028125263}, 1e-5)
  assert_tensor(torch.hann_window(5, false), {0, 0.5, 1, 0.5, 0}, 1e-6)
  assert_eq(torch.hann_window(0):numel(), 0)
end)

test("hamming_window uses the standard coefficients", function()
  assert_tensor(torch.hamming_window(5, false),
    {0.08, 0.54, 1, 0.54, 0.08}, 1e-6)
  local expected = {}
  for n = 0, 4 do
    expected[n + 1] = 0.54 - 0.46 * math.cos(2 * math.pi * n / 5)
  end
  assert_tensor(torch.hamming_window(5), expected, 1e-5)
end)

test("bartlett_window forms a triangular window", function()
  assert_tensor(torch.bartlett_window(5, false), {0, 0.5, 1, 0.5, 0}, 1e-6)
  assert_tensor(torch.bartlett_window(5),
    {0, 0.4, 0.8, 0.8, 0.4}, 1e-6)
end)

test("blackman_window follows the three-term cosine formula", function()
  local window = torch.blackman_window(5, false)
  assert_near(window:get(1), 0, 1e-6)
  assert_near(window:get(2), 0.34, 1e-6)
  assert_eq(window:get(3), 1)
  assert_near(window:get(4), 0.34, 1e-6)
  assert_near(window:get(5), 0, 1e-6)
end)

test("kaiser_window handles beta zero and produces a symmetric window", function()
  assert_tensor(torch.kaiser_window(5, false, 0), {1, 1, 1, 1, 1}, 1e-6)
  local window = torch.kaiser_window(5, false, 5)
  local edge = 1 / torch.i0(torch.tensor(5,
    { dtype = torch.float64 })):item()
  assert_near(window:get(1), edge, 1e-5)
  assert_eq(window:get(3), 1)
  assert_near(window:get(5), edge, 1e-5)
  assert_near(window:get(2), window:get(4), 1e-6)
end)

test("window functions accept dtype options and validate arguments", function()
  assert_eq(torch.hann_window(3, { dtype = torch.float64 }):dtype(),
    "float64")
  assert_eq(torch.kaiser_window(3, true, 5, { dtype = torch.float64 }):dtype(),
    "float64")
  assert_error(function() torch.hann_window(-1) end, "non-negative")
  assert_error(function() torch.hann_window(3, "yes") end, "boolean")
  assert_error(function() torch.hann_window(3, { dtype = torch.int64 }) end,
    "floating")
  assert_error(function() torch.kaiser_window(3, false, -1) end,
    "non-negative")
end)
