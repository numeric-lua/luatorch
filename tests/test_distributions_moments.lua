-- Entropy and standard deviation helpers.

local torch = require("torch")
local distributions = require("torch.distributions")

local four = torch.tensor({4}, {dtype = torch.float64})
local half = torch.tensor({0.5}, {dtype = torch.float64})

test("Cauchy entropy", function()
  local dist = distributions.Cauchy(
    torch.tensor({0}, {dtype = torch.float64}),
    torch.tensor({2}, {dtype = torch.float64}))
  assert_near(dist:entropy():item(), math.log(8 * math.pi), 1e-12)
end)

test("Rademacher entropy", function()
  local dist = distributions.Rademacher()
  assert_near(dist:entropy():item(), math.log(2), 1e-6)
end)

test("Binomial standard deviation", function()
  local dist = distributions.Binomial(four, half)
  assert_near(dist:stddev():item(), 1, 1e-12)
  assert_near(dist:stddev():item(), math.sqrt(dist:variance():item()), 1e-12)
end)

test("NegativeBinomial standard deviation", function()
  local dist = distributions.NegativeBinomial(four, half)
  assert_near(dist:stddev():item(), math.sqrt(8), 1e-12)
  assert_near(dist:stddev():item(), math.sqrt(dist:variance():item()), 1e-12)
end)

test("Geometric standard deviation", function()
  local dist = distributions.Geometric(
    torch.tensor({0.5}, {dtype = torch.float64}))
  assert_near(dist:stddev():item(), math.sqrt(2), 1e-12)
  assert_near(dist:stddev():item(), math.sqrt(dist:variance():item()), 1e-12)
end)

test("moments preserve shapes and dtypes", function()
  local probs = torch.tensor({{0.25, 0.5}}, {dtype = torch.float64})
  local counts = torch.tensor({{4, 6}}, {dtype = torch.float64})
  assert_shape(distributions.Binomial(counts, probs):stddev(), {1, 2})
  assert_shape(distributions.NegativeBinomial(counts, probs):stddev(),
    {1, 2})
  assert_eq(distributions.Binomial(counts, probs):stddev():dtype(),
    "float64")
end)

test("entropy helpers validate their distributions", function()
  local dist = distributions.Cauchy(0, 1)
  assert_true(dist:entropy():item() > 0)
  assert_true(distributions.Rademacher():entropy():item() > 0)
end)
