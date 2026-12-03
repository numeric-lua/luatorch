local torch = require("torch")

test("exp2 computes powers of two", function()
  local input = torch.tensor({0, 1, 3, -1}, {dtype = torch.float64})
  assert_near(torch.exp2(input):totable(), {1, 2, 8, 0.5}, 1e-12)
  assert_eq(torch.exp2(input):dtype(), "float64")
  local inplace = torch.tensor({2.0, 4.0}, {dtype = torch.float64})
  local result = inplace:exp2_()
  assert_true(rawequal(result, inplace), "exp2_ returns self")
  assert_near(inplace:totable(), {4, 16}, 1e-12)
  assert_error(function() torch.exp2(1) end, "tensor")
end)

test("special.gammaln matches lgamma", function()
  local input = torch.tensor({0.5, 1, 5}, {dtype = torch.float64})
  assert_near(torch.special.gammaln(input):totable(),
    torch.lgamma(input):totable(), 0)
  assert_near(torch.special.gammaln(input)[3]:item(), math.log(24), 1e-12)
end)

test("special mirrors logsumexp, sinc, softmax and log_softmax", function()
  local input = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_near(torch.special.logsumexp(input, 1):item(),
    torch.logsumexp(input, 1):item(), 0)
  assert_near(torch.special.sinc(input):totable(),
    torch.sinc(input):totable(), 0)
  assert_near(torch.special.softmax(input, 1):totable(),
    torch.softmax(input, 1):totable(), 0)
  assert_near(torch.special.log_softmax(input, 1):totable(),
    torch.log_softmax(input, 1):totable(), 0)
end)

test("special mirrors exp2, expm1, log1p and round", function()
  local input = torch.tensor({0.5, 1, 2}, {dtype = torch.float64})
  assert_near(torch.special.exp2(input):totable(),
    torch.exp2(input):totable(), 0)
  assert_near(torch.special.expm1(input):totable(),
    torch.expm1(input):totable(), 0)
  assert_near(torch.special.log1p(input):totable(),
    torch.log1p(input):totable(), 0)
  local halves = torch.tensor({0.5, 1.5, 2.5, -0.5}, {dtype = torch.float64})
  assert_near(torch.special.round(halves):totable(),
    torch.round(halves):totable(), 0)
end)

test("special zeta, incomplete gamma and multigammaln", function()
  local s = torch.special
  local two = torch.tensor({2.0}, {dtype = torch.float64})
  local one = torch.tensor({1.0}, {dtype = torch.float64})
  assert_near(s.zeta(two, one)[1]:item(), math.pi ^ 2 / 6, 1e-10)
  assert_near(s.gammainc(one, one)[1]:item(), 1 - math.exp(-1), 1e-10)
  assert_near(s.gammaincc(one, one)[1]:item(), math.exp(-1), 1e-10)
  assert_near(s.multigammaln(two, 2)[1]:item(), math.log(math.pi / 2), 1e-10)
  assert_error(function() s.zeta(one, 1) end, "two tensors")
  assert_error(function() s.multigammaln(one, 1.5) end, "integer")
end)

test("special modified and scaled Bessel functions", function()
  local s = torch.special
  local zero = torch.tensor({0.0}, {dtype = torch.float64})
  local one = torch.tensor({1.0}, {dtype = torch.float64})
  assert_near(s.modified_bessel_i0(zero)[1]:item(), 1, 1e-12)
  assert_near(s.modified_bessel_i1(zero)[1]:item(), 0, 1e-12)
  assert_near(s.modified_bessel_i0(one)[1]:item(), 1.2660658777520084, 1e-12)
  assert_near(s.modified_bessel_i1(one)[1]:item(), 0.5651591039924850, 1e-12)
  assert_near(s.scaled_modified_bessel_k0(one)[1]:item(),
    math.exp(1) * s.modified_bessel_k0(one)[1]:item(), 1e-12)
  assert_near(s.scaled_modified_bessel_k1(one)[1]:item(),
    math.exp(1) * s.modified_bessel_k1(one)[1]:item(), 1e-12)
  assert_error(function() s.modified_bessel_i0(1) end, "expects a tensor")
end)

test("special airy_ai", function()
  local s = torch.special
  local zero = torch.tensor({0.0}, {dtype = torch.float64})
  local one = torch.tensor({1.0}, {dtype = torch.float64})
  assert_near(s.airy_ai(zero)[1]:item(), 0.3550280538878172, 1e-12)
  assert_near(s.airy_ai(one)[1]:item(), 0.1352924163128814, 1e-12)
  assert_error(function() s.airy_ai(1) end, "expects a tensor")
end)
