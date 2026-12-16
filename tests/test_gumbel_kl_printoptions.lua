-- Gumbel KL, dtype casting, print options, and sparse predicate.

local torch = require("torch")
local distributions = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Gumbel KL is zero on self and positive otherwise", function()
  local p = distributions.Gumbel(t({0}), t({1}))
  local q = distributions.Gumbel(t({1}), t({2}))
  assert_near(distributions.kl_divergence(p, p):item(), 0, 1e-10)
  assert_true(distributions.kl_divergence(p, q):item() > 0)
end)

test("Gumbel KL follows the closed form", function()
  local p = distributions.Gumbel(0, 1)
  local q = distributions.Gumbel(0, 1)
  assert_near(distributions.kl_divergence(p, q):item(), 0, 1e-9)
  local q2 = distributions.Gumbel(0.5, 2)
  local euler = 0.5772156649015329
  local ratio = 0.5
  local delta = -0.25
  local expected = math.log(2) + delta + (ratio - 1) * euler
    + math.exp(-delta) * math.exp(torch.lgamma(torch.tensor(1.5)):item()) - 1
  assert_near(distributions.kl_divergence(p, q2):item(), expected, 1e-8)
end)

test("can_cast reflects promotion", function()
  assert_eq(torch.can_cast(torch.float32, torch.float64), true)
  assert_eq(torch.can_cast(torch.float64, torch.float32), false)
end)

test("get_printoptions returns defaults", function()
  local options = torch.get_printoptions()
  assert_eq(options.precision, 4)
  assert_eq(options.threshold, 1000)
  assert_eq(options.edgeitems, 3)
  assert_eq(options.linewidth, 80)
end)

test("set_printoptions updates values and get returns a copy", function()
  torch.set_printoptions({ precision = 6, threshold = 50 })
  local options = torch.get_printoptions()
  assert_eq(options.precision, 6)
  assert_eq(options.threshold, 50)
  options.precision = 1
  assert_eq(torch.get_printoptions().precision, 6)
  torch.set_printoptions({ precision = 4, threshold = 1000 })
end)

test("set_printoptions validates its arguments", function()
  assert_error(function() torch.set_printoptions(1) end, "table")
  assert_error(function()
    torch.set_printoptions({ unknown = 1 })
  end, "unknown")
  assert_error(function()
    torch.set_printoptions({ precision = -1 })
  end, "non-negative")
end)

test("is_sparse returns false for dense tensors", function()
  assert_eq(torch.is_sparse(torch.ones(2)), false)
  assert_error(function() torch.is_sparse(1) end, "tensor")
end)
