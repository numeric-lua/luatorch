-- ComposeTransform, IndependentTransform, ReshapeTransform, CatTransform,
-- StackTransform.

local torch = require("torch")
local d = require("torch.distributions")
local tr = d.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("ComposeTransform composes forward/inverse/logdet", function()
  local compose = tr.ComposeTransform({
    tr.AffineTransform(0, 2),
    tr.AffineTransform(0, 3),
  })
  local x = t({1, 2})
  local y = compose.forward(x)
  assert_near(y:get(1), 6, 1e-12)
  assert_near(compose.inverse(y):get(2), 2, 1e-12)
  local det = compose.log_abs_det_jacobian(x, y)
  assert_near(det:get(1), math.log(6), 1e-12)
end)

test("IndependentTransform sums rightmost logdet dims", function()
  local base = tr.AffineTransform(0, 2)
  local independent = tr.IndependentTransform(base, 1)
  local x = t({{1, 2}, {3, 4}})
  local y = independent.forward(x)
  assert_true(y:allclose(x:mul(2), 1e-12, 1e-12))
  local det = independent.log_abs_det_jacobian(x, y)
  assert_shape(det, {2, 1})
  assert_near(det:get(1, 1), 2 * math.log(2), 1e-12)
end)

test("ReshapeTransform reshapes with unit Jacobian", function()
  local reshape = tr.ReshapeTransform({2, 2}, {4})
  local x = t({{1, 2}, {3, 4}})
  local y = reshape.forward(x)
  assert_shape(y, {4})
  assert_shape(reshape.inverse(y), {2, 2})
  local det = reshape.log_abs_det_jacobian(x)
  assert_eq(det:item(), 0)
end)

test("CatTransform splits by lengths and recombines", function()
  local cat = tr.CatTransform({
    tr.AffineTransform(0, 2),
    tr.IdentityTransform(),
  }, 1, { 2, 2 })
  local x = t({1, 2, 3, 4})
  local y = cat.forward(x)
  assert_near(y:get(1), 2, 1e-12)
  assert_near(y:get(3), 3, 1e-12)
  assert_true(cat.inverse(y):allclose(x, 1e-12, 1e-12))
  local det = cat.log_abs_det_jacobian(x)
  assert_near(det:get(1), math.log(2), 1e-12)
end)

test("CatTransform splits evenly when lengths omitted", function()
  local cat = tr.CatTransform({ tr.IdentityTransform(),
    tr.IdentityTransform() }, 1)
  local x = t({1, 2, 3, 4})
  assert_true(cat.forward(x):allclose(x, 1e-12, 1e-12))
end)

test("StackTransform applies component transforms along dim", function()
  local stack = tr.StackTransform({ tr.AffineTransform(0, 2),
    tr.IdentityTransform() }, 1)
  local x = t({{1, 2}, {3, 4}})
  local y = stack.forward(x)
  assert_near(y:get(1, 1), 2, 1e-12)
  assert_near(y:get(2, 2), 4, 1e-12)
  assert_true(stack.inverse(y):allclose(x, 1e-12, 1e-12))
  local det = stack.log_abs_det_jacobian(x)
  assert_near(det:get(1), math.log(2), 1e-12)
end)

test("new transforms validate construction and inputs", function()
  assert_error(function() tr.ComposeTransform({}) end, "non-empty")
  assert_error(function() tr.IndependentTransform(tr.IdentityTransform(), -1) end, ">= 0")
  assert_error(function() tr.ReshapeTransform({2}, {3}) end, "equal numel")
  assert_error(function()
    tr.CatTransform({ tr.IdentityTransform() }, 1, { 3 }).forward(t({1, 2}))
  end, "sum to input size")
  assert_error(function()
    tr.StackTransform({ tr.IdentityTransform() }, 1).forward(t({1, 2}))
  end, "match transforms")
end)
