-- F.multi_head_attention_forward bias_k/bias_v, add_zero_attn, static_k/static_v,
-- and mask padding for appended key/value positions.

local torch = require("torch")
local F = require("torch.nn.functional")

local function inputs()
  return {
    query = torch.ones(2, 1, 4),
    key = torch.ones(2, 1, 4),
    value = torch.ones(2, 1, 4),
    weight = torch.ones(12, 4) * 0.1,
    out = torch.eye(4),
  }
end

local function call(x, bias_k, bias_v, add_zero, masks, static_k, static_v)
  masks = masks or {}
  return F.multi_head_attention_forward(x.query, x.key, x.value, 4, 1,
    x.weight, nil, bias_k, bias_v, add_zero, 0, x.out, nil, false,
    masks.key_padding_mask, true, masks.attn_mask, false, nil, nil, nil,
    static_k, static_v, true)
end

test("multi_head_attention_forward supports bias_k and bias_v", function()
  local x = inputs()
  local bias_k = torch.zeros(1, 1, 4)
  local bias_v = torch.zeros(1, 1, 4)
  local output, weights = call(x, bias_k, bias_v, false)
  assert_shape(output, {2, 1, 4})
  assert_shape(weights, {1, 2, 3})
end)

test("multi_head_attention_forward supports add_zero_attn", function()
  local x = inputs()
  local output, weights = call(x, nil, nil, true)
  assert_shape(output, {2, 1, 4})
  assert_shape(weights, {1, 2, 3})
end)

test("multi_head_attention_forward supports static_k and static_v", function()
  local x = inputs()
  local head_dim = 4
  local wk = x.weight:narrow(1, 5, 4)
  local wv = x.weight:narrow(1, 9, 4)
  local k = F.linear(x.key, wk):reshape(2, 1, head_dim):transpose(1, 2)
  local v = F.linear(x.value, wv):reshape(2, 1, head_dim):transpose(1, 2)
  local expected, expected_weights = call(x)
  local output, weights = call(x, nil, nil, false, nil, k, v)
  assert_true(output:allclose(expected, 1e-6, 1e-6))
  assert_true(weights:allclose(expected_weights, 1e-6, 1e-6))
end)

test("attn_mask is padded for bias and zero attention columns", function()
  local x = inputs()
  local mask = torch.zeros(2, 2, { dtype = torch.bool })
  mask:set(1, 1, true)
  local bias_k = torch.zeros(1, 1, 4)
  local bias_v = torch.zeros(1, 1, 4)
  local output, weights = call(x, bias_k, bias_v, true, { attn_mask = mask })
  assert_shape(weights, {1, 2, 4})
  assert_near(weights:get(1, 1, 1), 0, 1e-12)
end)

test("key_padding_mask is padded for appended key columns", function()
  local x = inputs()
  local mask = torch.zeros(1, 2, { dtype = torch.bool })
  mask:set(1, 1, true)
  local output, weights = call(x, nil, nil, true,
    { key_padding_mask = mask })
  assert_shape(weights, {1, 2, 3})
  assert_near(weights:get(1, 1, 1), 0, 1e-12)
end)

test("multi_head_attention_forward validates new options", function()
  local x = inputs()
  local bias_k = torch.zeros(1, 1, 4)
  assert_error(function() call(x, bias_k, nil, false) end, "both bias")
  local bad = torch.zeros(1, 1, 3)
  assert_error(function() call(x, nil, nil, false, nil, bad, bad) end,
    "static_k")
end)

test("new options preserve output dtype", function()
  local x = inputs()
  local output = call(x, nil, nil, true)
  assert_eq(output:dtype(), "float32")
end)
