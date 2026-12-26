-- Constraint combinators/checks: is_dependent, lower_triangular, cat, stack,
-- MixtureSameFamilyConstraint.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("constraints.is_dependent identifies dependent constraints", function()
  local c = d.constraints
  assert_eq(c.is_dependent(c.dependent), true)
  assert_eq(c.is_dependent(c.positive), false)
  assert_eq(c.is_dependent(1), false)
end)

test("constraints.lower_triangular checks upper triangle", function()
  local c = d.constraints
  assert_eq(c.lower_triangular:check(t({{1, 0}, {2, 3}})), true)
  assert_eq(c.lower_triangular:check(t({{1, 1}, {2, 3}})), false)
end)

test("constraints.cat checks chunks along a dimension", function()
  local c = d.constraints
  local combined = c.cat({ c.positive, c.positive }, 1, { 1, 1 })
  assert_eq(combined.event_dim, 0)
  assert_eq(combined:check(t({1, 2})):totable(), {true, true})
  assert_error(function()
    c.cat({ c.positive }, 1, { 1, 2 })
  end, "lengths")
end)

test("constraints.stack checks slices along a dimension", function()
  local c = d.constraints
  local stacked = c.stack({ c.positive, c.positive }, 1)
  local result = stacked:check(t({{1, 0}, {2, 3}}))
  assert_shape(result, {2, 2})
  assert_eq(result:get(1, 1), true)
  assert_eq(result:get(1, 2), false)
end)

test("MixtureSameFamilyConstraint delegates to base", function()
  local c = d.constraints
  local mixed = c.MixtureSameFamilyConstraint(c.positive)
  assert_eq(mixed.event_dim, 0)
  assert_eq(mixed:check(t({1, 2})):totable(), {true, true})
  assert_eq(mixed:check(t({1, -2})):totable(), {true, false})
end)

test("constraint combinators validate arguments", function()
  local c = d.constraints
  assert_error(function() c.cat({}, 1) end, "non-empty")
  assert_error(function() c.stack({ c.positive }, 1):check(t(1)) end,
    "out of range")
  assert_error(function() c.MixtureSameFamilyConstraint(1) end,
    "constraint")
end)

test("constraint combinator checks preserve boolean dtype", function()
  local c = d.constraints
  local combined = c.cat({ c.positive, c.positive }, 1, {1, 1})
  assert_eq(combined:check(t({1, 2})):dtype(), "bool")
  local mixed = c.MixtureSameFamilyConstraint(c.positive)
  assert_eq(mixed:check(t({1, 2})):dtype(), "bool")
end)
