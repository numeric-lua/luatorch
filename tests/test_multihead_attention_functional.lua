-- F.multi_head_attention_forward.

local torch = require("torch")
local F = require("torch.nn.functional")

local function setup()
  local E, H = 2, 1
  local identity = torch.eye(E, E, { dtype = torch.float64 })
  local in_proj = torch.cat({ identity, identity, identity }, 1)
  local value = torch.tensor({{ {1, 2} }, { {3, 4} }},
    { dtype = torch.float64 })
  return E, H, in_proj, identity, value
end

test("multi_head_attention_forward returns projected output", function()
  local E, H, in_proj, out_proj, value = setup()
  local output, weights = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, nil, true, nil, false, nil, nil, nil, nil, nil)
  assert_shape(output, {2, 1, 2})
  assert_shape(weights, {1, 2, 2})
end)

test("multi_head_attention_forward matches manual attention", function()
  local E, H, in_proj, out_proj, value = setup()
  local output = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, nil, false, nil, false, nil, nil, nil, nil, nil)
  local v2 = value:reshape(2, 2)
  local expected = v2:mm(v2:t()):mul(1 / math.sqrt(2)):softmax(2):mm(v2)
  assert_true(output:reshape(2, 2):allclose(expected, 1e-9, 1e-9))
end)

test("multi_head_attention_forward supports attn_mask", function()
  local E, H, in_proj, out_proj, value = setup()
  local mask = torch.zeros(2, 2, { dtype = torch.bool })
  mask:set(1, 2, true)
  mask:set(2, 1, true)
  local output = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, nil, false, mask, false, nil, nil, nil, nil, nil)
  assert_true(output:get(1, 1, 1) == value:get(1, 1, 1))
  assert_true(output:get(2, 1, 1) == value:get(2, 1, 1))
end)

test("multi_head_attention_forward supports key_padding_mask", function()
  local E, H, in_proj, out_proj, value = setup()
  local padding = torch.zeros(1, 2, { dtype = torch.bool })
  padding:set(1, 2, true)
  local output = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, padding, false, nil, false, nil, nil, nil, nil, nil)
  assert_true(output:get(1, 1, 1) == value:get(1, 1, 1))
  assert_true(output:get(2, 1, 1) == value:get(1, 1, 1))
end)

test("multi_head_attention_forward need_weights and average options", function()
  local E, H, in_proj, out_proj, value = setup()
  local output = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, nil, false, nil, false, nil, nil, nil, nil, nil)
  assert_shape(output, {2, 1, 2})
  local _, averaged = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, nil, true, nil, false, nil, nil, nil, nil, nil)
  local _, unaveraged = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0,
    out_proj, nil, true, nil, true, nil, false, nil, nil, nil, nil, nil,
    false)
  assert_shape(averaged, {1, 2, 2})
  assert_shape(unaveraged, {1, 2, 2})
end)

test("multi_head_attention_forward ignores dropout in eval", function()
  local E, H, in_proj, out_proj, value = setup()
  local first = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0.5,
    out_proj, nil, false, nil, false, nil, false, nil, nil, nil, nil, nil)
  local second = F.multi_head_attention_forward(
    value, value, value, E, H, in_proj, nil, nil, nil, false, 0.5,
    out_proj, nil, false, nil, false, nil, false, nil, nil, nil, nil, nil)
  assert_true(first:allclose(second, 1e-9, 1e-9))
end)

test("multi_head_attention_forward validates shapes", function()
  local E, H, in_proj, out_proj, value = setup()
  assert_error(function()
    F.multi_head_attention_forward(torch.ones(2, 1), value, value, E, H,
      in_proj, nil, nil, nil, false, 0, out_proj, nil, true, nil, false, nil,
      false, nil, nil, nil, nil, nil)
  end, "L x N x E")
  assert_error(function()
    F.multi_head_attention_forward(value, value, value, E, 4, in_proj, nil,
      nil, nil, false, 0, out_proj, nil, true, nil, false, nil, false, nil,
      nil, nil, nil, nil)
  end, "divide")
end)
