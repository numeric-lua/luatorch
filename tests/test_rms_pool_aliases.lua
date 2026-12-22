-- F.rms_norm and top-level rms_pool/gumbel aliases.

local torch = require("torch")
local F = require("torch.nn.functional")

test("F.rms_norm normalizes by RMS", function()
  local input = torch.tensor({{3, 4}}, { dtype = torch.float64 })
  local output = F.rms_norm(input, 2)
  local expected = 1
  local rms = math.sqrt((9 + 16) / 2 + 1e-6)
  assert_near(output:get(1, 1), 3 / rms, 1e-9)
  assert_near(output:get(1, 2), 4 / rms, 1e-9)
end)

test("F.rms_norm applies weight", function()
  local input = torch.ones(2, { dtype = torch.float64 })
  local weight = torch.tensor({2, 3}, { dtype = torch.float64 })
  local output = F.rms_norm(input, 2, weight)
  assert_near(output:get(1), 2 / math.sqrt(1 + 1e-6), 1e-9)
  assert_near(output:get(2), 3 / math.sqrt(1 + 1e-6), 1e-9)
end)

test("torch.rms_norm delegates", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local output = torch.rms_norm(input, {2})
  assert_shape(output, {2, 2})
  assert_eq(output:dtype(), "float64")
end)

test("torch.gumbel_softmax returns probabilities", function()
  local logits = torch.zeros(2, 3, { dtype = torch.float64 })
  local output = torch.gumbel_softmax(logits, 1, false, 2)
  assert_shape(output, {2, 3})
  assert_near(output:sum(2):mean():item(), 1, 1e-6)
end)

test("torch.lp_pool1d", function()
  local input = torch.ones(1, 1, 4, { dtype = torch.float64 })
  assert_shape(torch.lp_pool1d(input, 2, 2, 2), {1, 1, 2})
end)

test("torch.lp_pool2d", function()
  local input = torch.ones(1, 1, 4, 4, { dtype = torch.float64 })
  assert_shape(torch.lp_pool2d(input, 2, 2, 2), {1, 1, 2, 2})
end)

test("rms_norm validates shape and weight", function()
  local input = torch.ones(2, 3, { dtype = torch.float64 })
  assert_error(function() F.rms_norm(input, 2) end, "mismatch")
  assert_error(function() F.rms_norm(input, 3, 1) end, "weight")
end)
