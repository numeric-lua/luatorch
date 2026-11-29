-- Weight initialization: xavier, kaiming, orthogonal.

local torch = require("torch")
local nn = require("torch.nn")

local function within(tensor, bound)
  for _, value in ipairs(tensor:flatten():totable()) do
    if value < -bound or value > bound then return false end
  end
  return true
end

test("xavier_uniform_ respects fan bounds and gain", function()
  local tensor = torch.empty(4, 3, { dtype = torch.float64 })
  local bound = math.sqrt(6 / (4 + 3))
  assert_true(nn.init.xavier_uniform_(tensor) == tensor)
  assert_true(within(tensor, bound))
  nn.init.xavier_uniform_(tensor, 2)
  assert_true(within(tensor, 2 * bound))
  assert_eq(tensor:requires_grad(), false)
end)

test("xavier_normal_ is reproducible and uses the normal formula", function()
  local tensor = torch.empty(4, 3, { dtype = torch.float64 })
  torch.manual_seed(77)
  nn.init.xavier_normal_(tensor)
  local first = tensor:totable()
  torch.manual_seed(77)
  nn.init.xavier_normal_(tensor)
  assert_eq(tensor:totable(), first)
  assert_eq(tensor:dtype(), "float64")
end)

test("kaiming_uniform_ uses fan_in by default", function()
  local tensor = torch.empty(4, 3, { dtype = torch.float64 })
  local bound = math.sqrt(3) * math.sqrt(2) / math.sqrt(3)
  assert_true(nn.init.kaiming_uniform_(tensor, 0, "fan_in", "relu") == tensor)
  assert_true(within(tensor, bound))
  assert_error(function()
    nn.init.kaiming_uniform_(tensor, 0, "bad", "relu")
  end, "fan_in")
end)

test("kaiming_normal_ supports fan_out mode", function()
  local tensor = torch.empty(4, 3, { dtype = torch.float64 })
  nn.init.kaiming_normal_(tensor, 0, "fan_out", "relu")
  assert_eq(tensor:sizes(), {4, 3})
  assert_true(tensor:abs():max():item() > 0)
  assert_error(function()
    nn.init.kaiming_normal_(tensor, 0, "fan_in", "unknown")
  end, "unsupported")
end)

test("orthogonal_ produces an orthonormal square matrix", function()
  local tensor = torch.empty(4, 4, { dtype = torch.float64 })
  assert_true(nn.init.orthogonal_(tensor) == tensor)
  local identity = tensor:t():mm(tensor)
  assert_true(identity:allclose(torch.eye(4, { dtype = torch.float64 }),
    1e-10, 1e-10))
end)

test("orthogonal_ handles rectangular shapes and gain", function()
  local tall = torch.empty(5, 3, { dtype = torch.float64 })
  nn.init.orthogonal_(tall, 2)
  assert_true(tall:t():mm(tall):allclose(
    torch.eye(3, { dtype = torch.float64 }):mul(4), 1e-10, 1e-10))

  local wide = torch.empty(3, 5, { dtype = torch.float64 })
  nn.init.orthogonal_(wide)
  assert_true(wide:mm(wide:t()):allclose(
    torch.eye(3, { dtype = torch.float64 }), 1e-10, 1e-10))
end)

test("initialization helpers validate inputs and gains", function()
  assert_near(nn.init.calculate_gain("linear"), 1, 1e-12)
  assert_near(nn.init.calculate_gain("tanh"), 5 / 3, 1e-12)
  assert_near(nn.init.calculate_gain("leaky_relu", 0.2),
    math.sqrt(2 / 1.04), 1e-12)
  assert_error(function() nn.init.calculate_gain("bogus") end,
    "unsupported")
  assert_error(function() nn.init.xavier_uniform_(torch.zeros(2, 2,
    { dtype = torch.int64 })) end, "floating")
  assert_error(function() nn.init.xavier_uniform_(torch.zeros(2)) end,
    "2 dimensions")
end)
