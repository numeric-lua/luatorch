-- Top-level ctc_loss, multi_head_attention_forward, unflatten, and
-- fractional_max_pool aliases.

local torch = require("torch")

test("torch.unflatten splits dimensions", function()
  local input = torch.zeros(2, 6)
  assert_shape(torch.unflatten(input, 2, {2, 3}), {2, 2, 3})
end)

test("torch.ctc_loss computes a forced alignment", function()
  local log_probs = torch.zeros(3, 1, 3, { dtype = torch.float64 })
    :fill_(-100)
  log_probs:set(1, 1, 1, 0)
  log_probs:set(2, 1, 2, 0)
  log_probs:set(3, 1, 1, 0)
  local loss = torch.ctc_loss(log_probs,
    torch.tensor({{1}}, { dtype = torch.int64 }),
    torch.tensor({3}), torch.tensor({1}))
  assert_near(loss:item(), 0, 1e-9)
end)

test("torch.multi_head_attention_forward returns projected output", function()
  local E, H = 2, 1
  local identity = torch.eye(E, E, { dtype = torch.float64 })
  local in_proj = torch.cat({ identity, identity, identity }, 1)
  local value = torch.tensor({{ {1, 2} }, { {3, 4} }},
    { dtype = torch.float64 })
  local output = torch.multi_head_attention_forward(value, value, value,
    E, H, in_proj, nil, nil, nil, false, 0, identity, nil, true, nil, false,
    nil, false, nil, nil, nil, nil, nil)
  assert_shape(output, {2, 1, 2})
end)

test("torch.fractional_max_pool2d returns output and indices", function()
  local input = torch.arange(1, 17):reshape(1, 1, 4, 4)
  local output, indices = torch.fractional_max_pool2d(input, {2, 2},
    torch.zeros(1, 1, 2))
  assert_shape(output, {1, 1, 2, 2})
  assert_shape(indices, {1, 1, 2, 2})
end)

test("torch.fractional_max_pool3d returns output and indices", function()
  local input = torch.arange(1, 17):reshape(1, 1, 2, 2, 4)
  local output, indices = torch.fractional_max_pool3d(input, {1, 1, 2},
    torch.zeros(1, 1, 3))
  assert_shape(output, {1, 1, 1, 1, 2})
  assert_shape(indices, {1, 1, 1, 1, 2})
end)

test("aliases preserve dtypes", function()
  local input = torch.ones(2, 6, { dtype = torch.float64 })
  assert_eq(torch.unflatten(input, 2, {2, 3}):dtype(), "float64")
  local image = torch.ones(1, 1, 4, 4, { dtype = torch.float64 })
  assert_eq(torch.fractional_max_pool2d(image, {2, 2},
    torch.zeros(1, 1, 2)):dtype(), "float64")
end)

test("aliases validate inputs", function()
  assert_error(function()
    torch.unflatten(torch.zeros(2, 6), 2, {4, 2})
  end, "do not match")
  assert_error(function()
    torch.fractional_max_pool2d(torch.ones(4, 4), {2, 2})
  end, "NCHW")
end)
