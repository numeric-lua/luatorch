-- Functional normalization: layer_norm, group_norm, instance_norm,
-- batch_norm, local_response_norm.

local torch = require("torch")
local F = require("torch.nn.functional")

test("layer_norm normalizes trailing dimensions", function()
  local input = torch.tensor({{{1, 2}, {3, 4}}}, {dtype = torch.float64})
  local output = F.layer_norm(input, {2})
  for row = 1, 2 do
    local mean = (output:get(1, row, 1) + output:get(1, row, 2)) / 2
    assert_near(mean, 0, 1e-12)
  end
  assert_near(output:get(1, 1, 1), -1, 1e-4)
end)

test("layer_norm applies affine parameters", function()
  local input = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local weight = torch.tensor({2, 3}, {dtype = torch.float64})
  local bias = torch.tensor({1, -1}, {dtype = torch.float64})
  local output = F.layer_norm(input, {2}, weight, bias)
  assert_near(output:get(1, 1, 1), -1, 1e-4)
  assert_near(output:get(1, 1, 2), 2, 1e-4)
end)

test("group_norm normalizes groups", function()
  local input = torch.arange(8, {dtype = torch.float64})
    :reshape(1, 4, 1, 2)
  local output = F.group_norm(input, 2)
  assert_shape(output, {1, 4, 1, 2})
  for group = 1, 2 do
    local sum = 0
    for channel = (group - 1) * 2 + 1, group * 2 do
      for j = 1, 2 do sum = sum + output:get(1, channel, 1, j) end
    end
    assert_near(sum, 0, 1e-2)
  end
end)

test("instance_norm normalizes each channel", function()
  local input = torch.arange(8, {dtype = torch.float64})
    :reshape(1, 2, 2, 2)
  local output = F.instance_norm(input)
  assert_shape(output, {1, 2, 2, 2})
  for channel = 1, 2 do
    local sum = 0
    for i = 1, 2 do
      for j = 1, 2 do sum = sum + output:get(1, channel, i, j) end
    end
    assert_near(sum, 0, 1e-9)
  end
end)

test("batch_norm updates running statistics", function()
  local input = torch.arange(8, {dtype = torch.float64})
    :reshape(1, 4, 1, 2)
  local mean = torch.zeros(4, {dtype = torch.float64})
  local variance = torch.ones(4, {dtype = torch.float64})
  local output = F.batch_norm(input, mean, variance, nil, nil, true, 0.1)
  assert_shape(output, {1, 4, 1, 2})
  assert_near(mean:get(1), 0.05, 1e-12)
  assert_near(mean:get(4), 0.65, 1e-12)
  -- Ubuntu's LuaJIT 2.1 has no `!=` operator and rejects the file at compile
  -- time; `~=` is the portable spelling accepted by every target.
  assert_true(variance:get(1) ~= 1)
end)

test("batch_norm in eval mode uses running statistics", function()
  local input = torch.zeros(2, 2, 1, 1, {dtype = torch.float64})
  local mean = torch.tensor({1, -1}, {dtype = torch.float64})
  local variance = torch.ones(2, {dtype = torch.float64})
  local output = F.batch_norm(input, mean, variance, nil, nil, false)
  assert_near(output:get(1, 1, 1, 1), -1, 1e-4)
  assert_near(output:get(1, 2, 1, 1), 1, 1e-4)
end)

test("local_response_norm and validation", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 4, 2, 2)
  local output = F.local_response_norm(input, 3)
  assert_shape(output, {1, 4, 2, 2})
  assert_true(output:get(1, 4, 2, 2) < input:get(1, 4, 2, 2))
  assert_error(function() F.layer_norm(torch.zeros(2), {3}) end, "size")
  assert_error(function() F.group_norm(input, 3) end, "divisible")
  assert_error(function() F.local_response_norm(torch.zeros(2, 2), 3) end,
    "NCHW")
end)
