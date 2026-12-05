local torch = require("torch")

--
-- torch.autograd.gradcheck: finite differences against the public backward.
--

test("gradcheck square sum", function()
  local x = torch.tensor({ 0.5, -1.5, 2.0 }, { dtype = torch.float64 })
  assert_true(torch.autograd.gradcheck(function(input)
    return (input * input):sum()
  end, { x }))
end)

test("gradcheck two inputs", function()
  local a = torch.tensor({ 1.0, 2.0 }, { dtype = torch.float64 })
  local b = torch.tensor({ 3.0, 4.0 }, { dtype = torch.float64 })
  assert_true(torch.autograd.gradcheck(function(x, y)
    return (x * y):sum()
  end, { a, b }))
end)

test("gradcheck reports failures and validates inputs", function()
  local x = torch.tensor({ 1.0 }, { dtype = torch.float64 })
  local ok, err = torch.autograd.gradcheck(function(input)
    return input:sum()
  end, { x }, { raise = false })
  assert_true(ok)
  assert_error(function()
    torch.autograd.gradcheck(function(input) return input end,
      { torch.tensor({ 1.0, 2.0 }, { dtype = torch.float64 }) })
  end, "one element")
  assert_error(function()
    torch.autograd.gradcheck(function(input) return input:sum() end,
      { torch.tensor({ 1 }, { dtype = torch.int64 }) })
  end, "floating")
  assert_error(function()
    torch.autograd.gradcheck(function(input) return input:sum() end, { 1 })
  end, "not a tensor")
  assert_error(function()
    torch.autograd.gradgradcheck()
  end, "non-empty")
end)

test("gradgradcheck cubic hessian", function()
  local x = torch.tensor({ 0.5, 1.0, 1.5 }, { dtype = torch.float64 })
  assert_true(torch.autograd.gradgradcheck(function(input)
    return (input * input * input):sum()
  end, { x }))
end)

test("gradgradcheck validation and non-raising path", function()
  local x = torch.tensor({ 1.0 }, { dtype = torch.float64 })
  local ok, err = torch.autograd.gradgradcheck(function(input)
    return (input * input * input):sum()
  end, { x }, { raise = false })
  assert_true(ok, err)
  assert_error(function()
    torch.autograd.gradgradcheck(function(input) return input end,
      { torch.tensor({ 1.0, 2.0 }, { dtype = torch.float64 }) })
  end, "one element")
end)

test("gradgradcheck mixed hessian", function()
  local x = torch.tensor({ 0.5, 1.0 }, { dtype = torch.float64 })
  assert_true(torch.autograd.gradgradcheck(function(input)
    local a = input:select(1, 1)
    local b = input:select(1, 2)
    return (input * input * input):sum() + a * b
  end, { x }))
end)
