-- torch.distributions.utils helpers.

local torch = require("torch")
local d = require("torch.distributions")
local u = d.utils

local function t(x, dtype)
  return torch.tensor(x, { dtype = dtype or torch.float64 })
end

test("clamp_probs clamps to open interval", function()
  local probs = t({0, 0.5, 1})
  local clamped = u.clamp_probs(probs)
  assert_true(clamped:get(1) > 0)
  assert_true(clamped:get(3) < 1)
  assert_near(clamped:get(2), 0.5, 1e-12)
  local clamped32 = u.clamp_probs(t({0, 1}, torch.float32))
  assert_near(clamped32:get(1), 1.1920928955078125e-7, 1e-12)
end)

test("probs_to_logits binary returns log odds", function()
  local probs = t({0.25, 0.75})
  local logits = u.probs_to_logits(probs, true)
  assert_near(logits:get(1), math.log(0.25 / 0.75), 1e-10)
  assert_near(logits:get(2), math.log(0.75 / 0.25), 1e-10)
end)

test("probs_to_logits multiclass returns log probabilities", function()
  local probs = t({0.2, 0.8})
  local logp = u.probs_to_logits(probs, false)
  assert_near(logp:get(1), math.log(0.2), 1e-12)
  assert_near(logp:get(2), math.log(0.8), 1e-12)
end)

test("logits_to_probs binary applies sigmoid", function()
  local logits = t({0, 1})
  local probs = u.logits_to_probs(logits, true)
  assert_near(probs:get(1), 0.5, 1e-12)
  assert_near(probs:get(2), 1 / (1 + math.exp(-1)), 1e-12)
end)

test("logits_to_probs multiclass applies softmax", function()
  local logits = t({{1, 1}, {0, 0}})
  local probs = u.logits_to_probs(logits, false)
  assert_near(probs:get(1, 1), 0.5, 1e-12)
  assert_near(probs:get(2, 2), 0.5, 1e-12)
  assert_true(probs:sum(2):allclose(t({1, 1}), 1e-12, 1e-12))
end)

test("broadcast_all broadcasts tensors and numbers", function()
  local result = u.broadcast_all(1, t({{2}, {3}}))
  assert_shape(result[1], {2, 1})
  assert_shape(result[2], {2, 1})
  assert_near(result[1]:get(2, 1), 1, 1e-12)
  local combined = u.broadcast_all(t({{1}, {2}}), t({3, 4}))
  assert_shape(combined[1], {2, 2})
end)

test("tril_indices matches torch.tril_indices", function()
  local indices = u.tril_indices(3, 3, 0)
  local expected = torch.tril_indices(3, 3, 0)
  assert_true(indices:eq(expected):all():item())
end)
