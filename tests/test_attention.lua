local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")
local BOOL = 7

local function close(actual, expected, tolerance)
  return (actual - expected):abs():max():item() <= (tolerance or 1e-9)
end

local function causal_mask(rows, columns)
  local row_index = torch.arange(1, rows + 1, { dtype = torch.int64 })
    :reshape(rows, 1)
  local column_index = torch.arange(1, columns + 1, { dtype = torch.int64 })
    :reshape(1, columns)
  return column_index:gt(row_index)
end

local function sdpa_reference(q, k, v, opts)
  opts = opts or {}
  local rank = q:dim()
  local scale = opts.scale or 1 / math.sqrt(q:size(rank))
  local scores = q:matmul(k:transpose(rank - 1, rank)):mul(scale)
  if opts.attn_mask ~= nil then
    if opts.attn_mask:dtype_id() == BOOL then
      scores = scores:masked_fill(opts.attn_mask, -math.huge)
    else
      scores = scores:add(opts.attn_mask)
    end
  end
  return scores:softmax(rank):matmul(v)
end

-- (L, N, E) reference for MultiheadAttention without dropout.
local function mha_reference(module, q, k, v, options)
  options = options or {}
  local embed, heads = module.embed_dim, module.num_heads
  local head_dim = module.head_dim
  local bias = module.in_proj_bias
  local qp, kp, vp
  if module.in_proj_weight ~= nil then
    local weight = module.in_proj_weight
    qp = F.linear(q, weight:narrow(1, 1, embed),
      bias and bias:narrow(1, 1, embed))
    kp = F.linear(k, weight:narrow(1, embed + 1, embed),
      bias and bias:narrow(1, embed + 1, embed))
    vp = F.linear(v, weight:narrow(1, 2 * embed + 1, embed),
      bias and bias:narrow(1, 2 * embed + 1, embed))
  else
    qp = F.linear(q, module.q_proj_weight, bias and bias:narrow(1, 1, embed))
    kp = F.linear(k, module.k_proj_weight,
      bias and bias:narrow(1, embed + 1, embed))
    vp = F.linear(v, module.v_proj_weight,
      bias and bias:narrow(1, 2 * embed + 1, embed))
  end
  local batch = q:size(2)
  if module.bias_k ~= nil then
    kp = torch.cat({ kp, module.bias_k:expand(1, batch, embed) }, 1)
    vp = torch.cat({ vp, module.bias_v:expand(1, batch, embed) }, 1)
  end
  if module.add_zero_attn then
    kp = torch.cat({ kp, torch.zeros(1, batch, embed, { dtype = q:dtype() }) }, 1)
    vp = torch.cat({ vp, torch.zeros(1, batch, embed, { dtype = q:dtype() }) }, 1)
  end
  local source = kp:size(1)
  local extras = source - k:size(1)

  local function pad(mask)
    if extras == 0 then
      return mask
    end
    return torch.cat({
      mask,
      torch.zeros(mask:size(1), mask:size(2), extras,
        { dtype = mask:dtype_id() }),
    }, 3)
  end

  local boolean_mask, float_mask
  if options.attn_mask ~= nil then
    if options.attn_mask:dtype_id() == BOOL then
      boolean_mask = pad(options.attn_mask:expand(batch, q:size(1),
        k:size(1)))
    else
      float_mask = pad(options.attn_mask:expand(batch, q:size(1), k:size(1)))
    end
  end
  if options.key_padding_mask ~= nil then
    local padding = options.key_padding_mask:reshape(batch, 1, k:size(1))
    if extras > 0 then
      padding = torch.cat({
        padding,
        torch.zeros(batch, 1, extras, { dtype = torch.bool }),
      }, 3)
    end
    if boolean_mask ~= nil then
      boolean_mask = boolean_mask:logical_or(padding)
    elseif float_mask ~= nil then
      float_mask = float_mask:masked_fill(padding, -math.huge)
    else
      boolean_mask = padding
    end
  end

  local heads_out, weights = {}, {}
  for h = 1, heads do
    local start = (h - 1) * head_dim + 1
    local qh = qp:narrow(3, start, head_dim):transpose(1, 2)
    local kh = kp:narrow(3, start, head_dim):transpose(1, 2)
    local vh = vp:narrow(3, start, head_dim):transpose(1, 2)
    local scores = qh:bmm(kh:transpose(2, 3)):mul(1 / math.sqrt(head_dim))
    if float_mask ~= nil then
      scores = scores:add(float_mask)
    end
    if boolean_mask ~= nil then
      scores = scores:masked_fill(boolean_mask, -math.huge)
    end
    weights[h] = scores:softmax(3)
    heads_out[h] = weights[h]:bmm(vh)
  end
  local output = torch.cat(heads_out, 3):transpose(1, 2)
  output = output:matmul(module.out_proj.weight:t())
  if module.out_proj.bias ~= nil then
    output = output:add(module.out_proj.bias)
  end
  return output, weights
end

local function float_module(embed, heads, options)
  return nn.MultiheadAttention(embed, heads, options):to(torch.float64)
end

-- scaled_dot_product_attention ------------------------------------------------

test("SDPA matches hand-computed softmax", function()
  torch.manual_seed(21)
  local q = torch.randn(2, 3, 4, { dtype = torch.float64 })
  local k = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local v = torch.randn(2, 5, 6, { dtype = torch.float64 })
  local output = F.scaled_dot_product_attention(q, k, v)
  assert_shape(output, { 2, 3, 6 })
  assert_true(close(output, sdpa_reference(q, k, v)))
end)

test("SDPA accepts float and boolean attention masks", function()
  torch.manual_seed(22)
  local q = torch.randn(2, 3, 4, { dtype = torch.float64 })
  local k = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local v = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local float_mask = torch.randn(2, 3, 5, { dtype = torch.float64 })
  local boolean_mask = float_mask:gt(0)
  assert_true(close(
    F.scaled_dot_product_attention(q, k, v, { attn_mask = float_mask }),
    sdpa_reference(q, k, v, { attn_mask = float_mask })))
  assert_true(close(
    F.scaled_dot_product_attention(q, k, v, { attn_mask = boolean_mask }),
    sdpa_reference(q, k, v, { attn_mask = boolean_mask })))
end)

test("SDPA broadcasts leading dimensions and honours scale", function()
  torch.manual_seed(23)
  local q = torch.randn(3, 2, 4, { dtype = torch.float64 })
  local k = torch.randn(1, 5, 4, { dtype = torch.float64 })
  local v = torch.randn(1, 5, 4, { dtype = torch.float64 })
  local output = F.scaled_dot_product_attention(q, k, v, { scale = 0.5 })
  local reference = q:matmul(k:transpose(2, 3)):mul(0.5):softmax(3):matmul(v)
  assert_shape(output, { 3, 2, 4 })
  assert_true(close(output, reference))
end)

test("SDPA causal mask is top-left aligned", function()
  torch.manual_seed(24)
  local q = torch.randn(2, 4, 4, { dtype = torch.float64 })
  local k = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local v = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local mask = causal_mask(4, 5)
  local causal = F.scaled_dot_product_attention(q, k, v, { is_causal = true })
  local explicit = F.scaled_dot_product_attention(q, k, v,
    { attn_mask = mask })
  assert_true(close(causal, explicit))
  -- Row 1 sees only column 1 even though key is longer than query.
  assert_true(close(causal[1][1], v[1][1]))
  local fully_masked = F.scaled_dot_product_attention(q, k, v,
    { attn_mask = torch.ones(4, 5, { dtype = torch.bool }) })
  local unmasked = F.scaled_dot_product_attention(q, k, v, {
    attn_mask = torch.zeros(4, 5, { dtype = torch.bool }),
  })
  assert_true(close(unmasked, sdpa_reference(q, k, v)))
  assert_true(fully_masked:isnan():all():item())
end)

test("SDPA dropout_p=1 zeroes the output", function()
  torch.manual_seed(25)
  local q = torch.randn(2, 3, 4, { dtype = torch.float64 })
  local k = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local v = torch.randn(2, 5, 4, { dtype = torch.float64 })
  local output = F.scaled_dot_product_attention(q, k, v, { dropout_p = 1 })
  assert_eq(output:abs():max():item(), 0)
end)

test("SDPA fully masked rows produce NaN", function()
  torch.manual_seed(26)
  local q = torch.randn(1, 2, 4, { dtype = torch.float64 })
  local k = torch.randn(1, 3, 4, { dtype = torch.float64 })
  local v = torch.randn(1, 3, 4, { dtype = torch.float64 })
  local mask = torch.zeros(2, 3, { dtype = torch.bool })
  mask[1][1] = true
  mask[1][2] = true
  mask[1][3] = true
  local output = F.scaled_dot_product_attention(q, k, v, { attn_mask = mask })
  local value = output[1][1][1]:item()
  assert_true(value ~= value, "expected NaN for the fully masked row")
  -- The second row is untouched and stays finite.
  assert_true(output[1][2][1]:item() == output[1][2][1]:item())
  -- Composed ops differ from fused kernels: nan_to_num gives a zero row.
  local replaced = output:nan_to_num()
  assert_false(replaced:isnan():any():item())
  assert_eq(replaced[1][1]:abs():max():item(), 0)
end)

test("SDPA validates its inputs", function()
  local q = torch.randn(2, 3, 4)
  local k = torch.randn(2, 5, 4)
  local v = torch.randn(2, 5, 4)
  assert_error(function()
    F.scaled_dot_product_attention(q, k, v,
      { is_causal = true, attn_mask = torch.zeros(3, 5) })
  end, "cannot combine")
  assert_error(function()
    F.scaled_dot_product_attention(q, k:transpose(1, 2), v)
  end, "sequence lengths")
  assert_error(function()
    F.scaled_dot_product_attention(q, torch.randn(2, 5, 6), v)
  end, "embedding size")
  assert_error(function()
    F.scaled_dot_product_attention(torch.randn(3, 4), k, v)
  end, "same rank")
  assert_error(function()
    F.scaled_dot_product_attention(torch.randn(4), k, v)
  end, "at least 2 dimensions")
  assert_error(function()
    F.scaled_dot_product_attention(q, k, v,
      { attn_mask = torch.ones(3, 5, { dtype = torch.int64 }) })
  end, "boolean or floating point")
  assert_error(function()
    F.scaled_dot_product_attention(q, k, v, { scale = math.huge })
  end, "finite")
  assert_error(function()
    F.scaled_dot_product_attention(q, k, v, { dropout_p = 1.5 })
  end, "dropout_p")
  assert_error(function()
    F.scaled_dot_product_attention(q, k, v, { attn_mask = 1 })
  end, "must be a Tensor")
  assert_error(function()
    F.scaled_dot_product_attention(torch.ones(2, 3, 4,
      { dtype = torch.int64 }), k, v)
  end, "floating-point")
end)

-- MultiheadAttention ----------------------------------------------------------

test("MultiheadAttention matches a per-head reference", function()
  torch.manual_seed(31)
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local output, weights = module(q, k, v)
  local reference, per_head = mha_reference(module, q, k, v)
  assert_shape(output, { 4, 2, 8 })
  assert_true(close(output, reference))
  assert_shape(weights, { 2, 4, 3 })
  local averaged = per_head[1]:add(per_head[2]):mul(0.5)
  assert_true(close(weights, averaged))
end)

test("MultiheadAttention average_attn_weights and need_weights", function()
  torch.manual_seed(32)
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local output, weights = module(q, q, q,
    { need_weights = false, average_attn_weights = false })
  assert_true(weights == nil)
  assert_shape(output, { 4, 2, 8 })
  local _, per_head = module(q, q, q, { average_attn_weights = false })
  assert_shape(per_head, { 2, 2, 4, 4 })
  local _, averaged = module(q, q, q)
  assert_true(close(averaged, per_head:mean(2)))
end)

test("MultiheadAttention batch_first matches the transposed call", function()
  torch.manual_seed(33)
  local plain = float_module(8, 2)
  local batched = float_module(8, 2, { batch_first = true })
  batched:load_state_dict(plain:state_dict())
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local expected = plain(q, k, v, { need_weights = false })
  local output = batched(q:transpose(1, 2), k:transpose(1, 2),
    v:transpose(1, 2), { need_weights = false })
  assert_shape(output, { 2, 4, 8 })
  assert_true(close(output:transpose(1, 2), expected))
end)

test("MultiheadAttention applies float and boolean attn_mask", function()
  torch.manual_seed(34)
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local float_mask = torch.randn(4, 3, { dtype = torch.float64 })
  local boolean_mask = float_mask:gt(0)
  -- Keep one allowed column per row so no row is fully masked.
  for row = 1, 4 do
    boolean_mask[row][1] = false
  end
  local float_out = module(q, k, v,
    { attn_mask = float_mask, need_weights = false })
  local boolean_out = module(q, k, v,
    { attn_mask = boolean_mask, need_weights = false })
  assert_true(close(float_out, (mha_reference(module, q, k, v,
    { attn_mask = float_mask }))))
  assert_true(close(boolean_out, (mha_reference(module, q, k, v,
    { attn_mask = boolean_mask }))))
end)

test("MultiheadAttention key_padding_mask ignores padded keys", function()
  torch.manual_seed(35)
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local padding = torch.zeros(2, 3, { dtype = torch.bool })
  padding[1][3] = true
  local output, weights = module(q, k, v, { key_padding_mask = padding })
  assert_true(close(output, (mha_reference(module, q, k, v,
    { key_padding_mask = padding }))))
  assert_eq(weights[1][1][3]:item(), 0)
  assert_true(weights[2][1][3]:item() > 0)
  local combined = module(q, k, v, {
    key_padding_mask = padding,
    attn_mask = torch.zeros(4, 3, { dtype = torch.bool }),
    need_weights = false,
  })
  assert_true(combined:equal(output))
end)

-- Explicit loop over heads with 2-D masks, used to check that attn_mask and
-- key_padding_mask compose per head and per batch.
local function mha_per_head_reference(module, q, k, v, options)
  options = options or {}
  local embed, heads = module.embed_dim, module.num_heads
  local head_dim = module.head_dim
  local bias = module.in_proj_bias
  local weight = module.in_proj_weight
  local qp = F.linear(q, weight:narrow(1, 1, embed),
    bias and bias:narrow(1, 1, embed))
  local kp = F.linear(k, weight:narrow(1, embed + 1, embed),
    bias and bias:narrow(1, embed + 1, embed))
  local vp = F.linear(v, weight:narrow(1, 2 * embed + 1, embed),
    bias and bias:narrow(1, 2 * embed + 1, embed))
  local length, batch, source = q:size(1), q:size(2), k:size(1)
  local output = torch.zeros(length, batch, embed, { dtype = q:dtype() })
  local weights = {}
  for b = 1, batch do
    local padding = nil
    if options.key_padding_mask ~= nil then
      padding = options.key_padding_mask[b]
    end
    for h = 1, heads do
      local start = (h - 1) * head_dim + 1
      local qh = qp:narrow(3, start, head_dim):narrow(2, b, 1):squeeze(2)
      local kh = kp:narrow(3, start, head_dim):narrow(2, b, 1):squeeze(2)
      local vh = vp:narrow(3, start, head_dim):narrow(2, b, 1):squeeze(2)
      local scores = qh:matmul(kh:transpose(1, 2)):mul(1 / math.sqrt(head_dim))
      local attn_mask = options.attn_mask
      if attn_mask ~= nil then
        if attn_mask:dtype_id() == BOOL then
          scores = scores:masked_fill(attn_mask, -math.huge)
        else
          scores = scores:add(attn_mask)
        end
      end
      if padding ~= nil then
        scores = scores:masked_fill(padding:reshape(1, source), -math.huge)
      end
      local head_weights = scores:softmax(2)
      weights[#weights + 1] = head_weights
      output:narrow(2, b, 1):narrow(3, start, head_dim)
        :copy_(head_weights:matmul(vh):reshape(length, 1, head_dim))
    end
  end
  output = output:matmul(module.out_proj.weight:t())
  if module.out_proj.bias ~= nil then
    output = output:add(module.out_proj.bias)
  end
  return output, weights
end

test("MultiheadAttention combines attn_mask with key_padding_mask", function()
  torch.manual_seed(37)
  local module = float_module(8, 2)
  local q = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local float_mask = torch.randn(3, 4, { dtype = torch.float64 })
  local boolean_mask = float_mask:gt(0)
  for row = 1, 3 do
    boolean_mask[row][3] = false
  end
  local padding = torch.zeros(2, 4, { dtype = torch.bool })
  padding[1][2] = true
  padding[2][1] = true
  for _, mask in ipairs({ float_mask, boolean_mask }) do
    local output, weights = module(q, k, v,
      { attn_mask = mask, key_padding_mask = padding })
    local reference, per_head = mha_per_head_reference(module, q, k, v,
      { attn_mask = mask, key_padding_mask = padding })
    assert_true(close(output, reference))
    local averaged = torch.zeros(2, 3, 4, { dtype = torch.float64 })
    for b = 1, 2 do
      local head_weights = torch.cat({ per_head[2 * b - 1]:reshape(1, 3, 4),
        per_head[2 * b]:reshape(1, 3, 4) }, 1)
      averaged[b] = head_weights:mean(1)
    end
    assert_shape(weights, { 2, 3, 4 })
    assert_true(close(weights, averaged))
  end
end)

test("MultiheadAttention combined masks apply per head and batch", function()
  torch.manual_seed(38)
  local module = float_module(8, 2)
  local q = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local padding = torch.zeros(2, 4, { dtype = torch.bool })
  padding[1][2] = true
  padding[2][1] = true
  local boolean_mask = torch.zeros(3, 4, { dtype = torch.bool })
  boolean_mask[2][4] = true
  local _, weights = module(q, k, v, {
    attn_mask = boolean_mask,
    key_padding_mask = padding,
    average_attn_weights = false,
  })
  local _, per_head = mha_per_head_reference(module, q, k, v,
    { attn_mask = boolean_mask, key_padding_mask = padding })
  assert_shape(weights, { 2, 2, 3, 4 })
  for b = 1, 2 do
    for h = 1, 2 do
      assert_true(close(weights[b][h], per_head[(b - 1) * 2 + h]))
    end
  end
  -- batch 1 drops column 2, batch 2 drops column 1; row 2 also drops column 4
  for h = 1, 2 do
    assert_eq(weights[1][h][1][2]:item(), 0)
    assert_true(weights[1][h][1][1]:item() > 0)
    assert_eq(weights[2][h][1][1]:item(), 0)
    assert_true(weights[2][h][1][2]:item() > 0)
    assert_eq(weights[1][h][2][4]:item(), 0)
    assert_true(weights[1][h][2][3]:item() > 0)
  end
end)

test("MultiheadAttention accepts a rectangular 2-D attn_mask", function()
  torch.manual_seed(39)
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local float_mask = torch.randn(4, 3, { dtype = torch.float64 })
  local boolean_mask = float_mask:gt(0)
  for row = 1, 4 do
    boolean_mask[row][2] = false
  end
  for _, mask in ipairs({ float_mask, boolean_mask }) do
    local output = module(q, k, v, { attn_mask = mask, need_weights = false })
    assert_shape(output, { 4, 2, 8 })
    assert_true(close(output, (mha_per_head_reference(module, q, k, v,
      { attn_mask = mask }))))
  end
end)

test("MultiheadAttention dropout follows training mode", function()
  torch.manual_seed(36)
  local module = float_module(8, 2, { dropout = 0.5 })
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  module:train(true)
  local training = module(q, q, q, { need_weights = false })
  assert_shape(training, { 4, 2, 8 })
  module:eval()
  local first = module(q, q, q, { need_weights = false })
  local second = module(q, q, q, { need_weights = false })
  assert_true(first:equal(second))
end)

test("MultiheadAttention supports add_bias_kv and add_zero_attn", function()
  torch.manual_seed(37)
  local module = float_module(8, 2,
    { add_bias_kv = true, add_zero_attn = true })
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 8, { dtype = torch.float64 })
  local output, weights = module(q, k, v)
  local reference = mha_reference(module, q, k, v)
  assert_true(close(output, reference))
  assert_shape(weights, { 2, 4, 5 })
  assert_shape(module.bias_k, { 1, 1, 8 })
  local mask = torch.zeros(4, 3, { dtype = torch.bool })
  local masked = module(q, k, v, { attn_mask = mask, need_weights = false })
  assert_true(masked:size(1) == 4 and masked:size(2) == 2)
end)

test("MultiheadAttention supports differing kdim and vdim", function()
  torch.manual_seed(38)
  local module = float_module(8, 2, { kdim = 6, vdim = 10 })
  assert_true(module.in_proj_weight == nil)
  assert_shape(module.q_proj_weight, { 8, 8 })
  assert_shape(module.k_proj_weight, { 8, 6 })
  assert_shape(module.v_proj_weight, { 8, 10 })
  assert_shape(module.in_proj_bias, { 24 })
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local k = torch.randn(3, 2, 6, { dtype = torch.float64 })
  local v = torch.randn(3, 2, 10, { dtype = torch.float64 })
  local output, weights = module(q, k, v)
  assert_shape(output, { 4, 2, 8 })
  assert_shape(weights, { 2, 4, 3 })
  local state = module:state_dict()
  assert_true(state.q_proj_weight ~= nil and state.k_proj_weight ~= nil and
    state.v_proj_weight ~= nil)
  assert_true(state.in_proj_weight == nil)
end)

test("MultiheadAttention state_dict round-trip is exact", function()
  torch.manual_seed(39)
  local original = float_module(8, 2)
  local state = original:state_dict()
  for _, name in ipairs({ "in_proj_weight", "in_proj_bias", "out_proj.weight",
    "out_proj.bias" }) do
    assert_true(state[name] ~= nil, "missing " .. name)
  end
  local restored = float_module(8, 2)
  restored:load_state_dict(state)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local first = original(q, q, q, { need_weights = false })
  local second = restored(q, q, q, { need_weights = false })
  assert_true(first:equal(second))
end)

test("MultiheadAttention propagates gradients", function()
  torch.manual_seed(40)
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local output = module(q, q, q, { need_weights = false })
  output:sum():backward()
  local grad = module.in_proj_weight:grad()
  assert_true(grad ~= nil)
  assert_shape(grad, { 24, 8 })
  assert_true(module.out_proj.weight:grad() ~= nil)
  assert_true(module.in_proj_bias:grad() ~= nil)
end)

test("MultiheadAttention initialises biases to zero", function()
  local module = nn.MultiheadAttention(8, 2)
  assert_eq(module.in_proj_bias:abs():max():item(), 0)
  assert_eq(module.out_proj.bias:abs():max():item(), 0)
  assert_true(tostring(module):find("MultiheadAttention", 1, true) ~= nil)
end)

test("MultiheadAttention validates its inputs", function()
  assert_error(function() nn.MultiheadAttention(8, 3) end, "divisible")
  assert_error(function() nn.MultiheadAttention(0, 2) end, "positive")
  assert_error(function() nn.MultiheadAttention(8, 0) end, "positive")
  assert_error(function() nn.MultiheadAttention(8, 2, { dropout = 2 }) end,
    "dropout")
  assert_error(function() nn.MultiheadAttention(8, 2, { kdim = 0 }) end,
    "kdim")
  local module = float_module(8, 2)
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  assert_error(function() module(torch.randn(4, 8,
    { dtype = torch.float64 }), q, q) end, "3-D")
  assert_error(function() module(q, torch.randn(3, 3, 8,
    { dtype = torch.float64 }), q) end, "batch sizes")
  assert_error(function() module(torch.randn(4, 2, 9,
    { dtype = torch.float64 }), q, q) end, "embed_dim")
  assert_error(function()
    module(q, q, q, { key_padding_mask = torch.zeros(2, 3,
      { dtype = torch.bool }) })
  end, "key_padding_mask")
  assert_error(function()
    module(q, q, q, { key_padding_mask = torch.zeros(2, 4) })
  end, "key_padding_mask")
  assert_error(function()
    module(q, q, q, { attn_mask = torch.zeros(5, 4) })
  end, "attn_mask")
  assert_error(function()
    module(q, q, q, { attn_mask = torch.ones(4, 4, { dtype = torch.int64 }) })
  end, "boolean or floating point")
  assert_error(function()
    module(torch.randn(4, 2, 8), q, q) 
  end, "dtype")
end)

test("MultiheadAttention pads 3-D masks with bias/zero attention", function()
  torch.manual_seed(39)
  local module = float_module(8, 2, { add_bias_kv = true, add_zero_attn = true })
  local q = torch.randn(4, 2, 8, { dtype = torch.float64 })
  local mask = torch.zeros(4, 4, 4, { dtype = torch.float64 })
  local output = module(q, q, q, { attn_mask = mask, need_weights = false })
  assert_shape(output, { 4, 2, 8 })
  local boolean_mask = mask:gt(0)
  local boolean_output = module(q, q, q,
    { attn_mask = boolean_mask, need_weights = false })
  assert_shape(boolean_output, { 4, 2, 8 })
end)
