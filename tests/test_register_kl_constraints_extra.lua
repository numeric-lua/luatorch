-- register_kl registry and additional constraint tokens.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("register_kl handles custom distribution families", function()
  local P = { __name = "CustomP" }
  local Q = { __name = "CustomQ" }
  local p = setmetatable({ value = 2 }, P)
  local q = setmetatable({ value = 3 }, Q)
  d.register_kl("CustomP", "CustomQ", function(left, right)
    return torch.tensor(left.value + right.value,
      { dtype = torch.float64 })
  end)
  assert_near(d.kl_divergence(p, q):item(), 5, 1e-12)
end)

test("register_kl accepts class tables from metatables", function()
  local dist = d.Normal(t(0), t(1))
  local class = getmetatable(dist)
  d.register_kl(class, "CustomTarget", function(p, q)
    return torch.tensor(p.loc:numel() * 2, { dtype = torch.float64 })
  end)
  local target = setmetatable({}, { __name = "CustomTarget" })
  assert_near(d.kl_divergence(dist, target):item(), 2, 1e-12)
end)

test("built-in kl_divergence still works after registration", function()
  local p = d.Normal(t(0), t(1))
  local q = d.Normal(t(0), t(1))
  assert_near(d.kl_divergence(p, q):item(), 0, 1e-12)
end)

test("dependent and dependent_property constraints exist", function()
  assert_eq(d.constraints.dependent:check(t(1)):item(), true)
  assert_true(d.constraints.dependent_property() == d.constraints.dependent)
end)

test("integer and categorical constraints check values", function()
  local c = d.constraints
  assert_eq(c.nonnegative_integer:check(t({0, 1})):totable(), {true, true})
  assert_eq(c.positive_integer:check(t({0, 1})):totable(), {false, true})
  assert_eq(c.one_hot:check(t({{1, 0}, {0, 1}})):totable(),
    {true, true})
  assert_eq(c.multinomial:check(t({{2, 3}, {0, 1}})):totable(),
    {true, true})
end)

test("square and symmetric constraints validate matrices", function()
  local c = d.constraints
  assert_eq(c.square:check(torch.ones(2, 2)):item(), true)
  assert_eq(c.square:check(torch.ones(2, 3)):item(), false)
  assert_eq(c.symmetric:check(t({{1, 2}, {2, 1}})), true)
  assert_eq(c.symmetric:check(t({{1, 2}, {3, 1}})), false)
end)

test("register_kl validates its arguments", function()
  assert_error(function() d.register_kl(1, "CustomQ", function() end) end,
    "classes or family names")
  assert_error(function() d.register_kl("A", "B", 1) end, "function")
end)
