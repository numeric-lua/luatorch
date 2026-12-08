-- Top-level Airy and Bessel special aliases.

local torch = require("torch")

test("airy_ai evaluates the Airy function", function()
  local y = torch.airy_ai(torch.tensor({0, 1}, {dtype = torch.float64}))
  assert_near(y:get(1), 0.3550280538878172, 1e-12)
  assert_near(y:get(2), 0.1352924163128814, 1e-12)
end)

test("multigammaln with one dimension matches gammaln", function()
  local x = torch.tensor({2, 5}, {dtype = torch.float64})
  assert_true(torch.multigammaln(x, 1):allclose(torch.gammaln(x)))
end)

test("modified_bessel_i0 and i1 have the expected origin values", function()
  local y0 = torch.modified_bessel_i0(
    torch.tensor({0, 1}, {dtype = torch.float64}))
  assert_near(y0:get(1), 1, 1e-12)
  assert_near(y0:get(2), 1.2660658777520084, 1e-12)
  local y1 = torch.modified_bessel_i1(
    torch.tensor({0, 1}, {dtype = torch.float64}))
  assert_near(y1:get(1), 0, 1e-12)
  assert_near(y1:get(2), 0.5651591039924851, 1e-12)
end)

test("scaled modified Bessel K functions match reference values", function()
  local k0 = torch.scaled_modified_bessel_k0(
    torch.tensor({1}, {dtype = torch.float64}))
  local k1 = torch.scaled_modified_bessel_k1(
    torch.tensor({1}, {dtype = torch.float64}))
  assert_near(k0:get(1), 1.1444630798068947, 1e-12)
  assert_near(k1:get(1), 1.6361534862632584, 1e-12)
end)

test("Bessel aliases preserve float32 and gradients", function()
  local x = torch.tensor({1}, {dtype = torch.float32})
  assert_eq(torch.airy_ai(x):dtype(), "float32")
  assert_eq(torch.modified_bessel_i0(x):dtype(), "float32")
  assert_eq(torch.modified_bessel_i1(x):dtype(), "float32")
  assert_eq(torch.scaled_modified_bessel_k0(x):dtype(), "float32")
  assert_eq(torch.scaled_modified_bessel_k1(x):dtype(), "float32")
end)

test("multigammaln validates the dimension count", function()
  local x = torch.tensor({2}, {dtype = torch.float64})
  assert_error(function() torch.multigammaln(x, 0) end, "positive")
  assert_error(function() torch.multigammaln(x, 1.5) end, "positive")
end)

test("special aliases validate tensors", function()
  assert_error(function() torch.airy_ai(1) end, "expects a tensor")
  assert_error(function() torch.multigammaln(1, 1) end, "expects a tensor")
  assert_error(function() torch.modified_bessel_i0(1) end,
    "expects a tensor")
  assert_error(function() torch.modified_bessel_i1(1) end,
    "expects a tensor")
  assert_error(function() torch.scaled_modified_bessel_k0(1) end,
    "expects a tensor")
  assert_error(function() torch.scaled_modified_bessel_k1(1) end,
    "expects a tensor")
end)
