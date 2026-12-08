-- Functional pixel/channel shuffles.

local torch = require("torch")
local F = require("torch.nn.functional")

test("pixel_shuffle rearranges channels into space", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 4, 2, 2)
  local output = F.pixel_shuffle(input, 2)
  assert_shape(output, {1, 1, 4, 4})
  assert_eq(output:get(1, 1, 1, 1), 0)
  assert_eq(output:get(1, 1, 1, 2), 4)
  assert_eq(output:get(1, 1, 2, 1), 8)
  assert_eq(output:get(1, 1, 4, 4), 15)
end)

test("pixel_unshuffle inverts pixel_shuffle", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 4, 2, 2)
  local shuffled = F.pixel_shuffle(input, 2)
  local restored = F.pixel_unshuffle(shuffled, 2)
  assert_shape(restored, {1, 4, 2, 2})
  assert_true(restored:equal(input))
end)

test("channel_shuffle permutes channel groups", function()
  local input = torch.arange(8, {dtype = torch.float64})
    :reshape(1, 4, 1, 2)
  local output = F.channel_shuffle(input, 2)
  assert_shape(output, {1, 4, 1, 2})
  assert_eq(output:get(1, 1, 1, 1), 0)
  assert_eq(output:get(1, 2, 1, 1), 4)
  assert_eq(output:get(1, 3, 1, 1), 2)
  assert_eq(output:get(1, 4, 1, 1), 6)
end)

test("top-level aliases delegate to the functional forms", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 4, 2, 2)
  assert_true(torch.pixel_shuffle(input, 2):equal(
    F.pixel_shuffle(input, 2)))
  assert_true(torch.pixel_unshuffle(input, 2):equal(
    F.pixel_unshuffle(input, 2)))
  assert_true(torch.channel_shuffle(input, 2):equal(
    F.channel_shuffle(input, 2)))
end)

test("shuffles preserve dtype and gradients", function()
  local input = torch.tensor({0, 1, 2, 3}, {dtype = torch.float64,
    requires_grad = true}):reshape(1, 4, 1, 1)
  input:retain_grad()
  local output = F.pixel_shuffle(input, 2)
  output:sum():backward()
  assert_shape(input:grad(), {1, 4, 1, 1})
  assert_eq(output:dtype(), "float64")
  assert_eq(F.channel_shuffle(torch.zeros(1, 2, 1, 1,
    {dtype = torch.float16}), 2):dtype(), "float16")
end)

test("shuffles support multiple output channels", function()
  local input = torch.zeros(2, 8, 3, 3, {dtype = torch.float64})
  assert_shape(F.pixel_shuffle(input, 2), {2, 2, 6, 6})
  local restored = F.pixel_unshuffle(F.pixel_shuffle(input, 2), 2)
  assert_shape(restored, {2, 8, 3, 3})
end)

test("shuffle functions validate shapes and factors", function()
  local input = torch.zeros(1, 4, 2, 2)
  assert_error(function() F.pixel_shuffle(torch.zeros(2, 2), 2) end,
    "NCHW")
  assert_error(function() F.pixel_shuffle(input, 0) end, "positive")
  assert_error(function() F.pixel_shuffle(input, 3) end, "divisible")
  assert_error(function() F.pixel_unshuffle(input, 3) end, "divisible")
  assert_error(function() F.channel_shuffle(input, 3) end, "divisible")
end)
