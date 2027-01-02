--
-- torch.nn.functional
--
-- Stateless neural-network operations.  Modules are thin wrappers around
-- these functions so custom layers can reuse the same code.
--
local torch = require("torch")
local lib = require("torch.lib").lib
local libmod = require("torch.lib")
local ffi = libmod.ffi
local lib = libmod.lib

local F = {}

local reduction_codes = { none = 0, mean = 1, sum = 2 }

local function normalize_reduction(reduction)
  reduction = reduction or "mean"
  if type(reduction) == "number" then
    if reduction == 0 then return "none" end
    if reduction == 1 then return "mean" end
    if reduction == 2 then return "sum" end
    error("invalid reduction code: " .. tostring(reduction), 3)
  end
  if reduction_codes[reduction] == nil then
    error("invalid reduction: " .. tostring(reduction), 3)
  end
  return reduction
end

local function apply_reduction(loss, reduction)
  if reduction == "mean" then
    return loss:mean()
  elseif reduction == "sum" then
    return loss:sum()
  end
  return loss
end

F.normalize_reduction = normalize_reduction
F.apply_reduction = apply_reduction

-- Padding --------------------------------------------------------------------

local pad_modes = {
  constant = true,
  reflect = true,
  replicate = true,
  circular = true,
}

-- `pad` is {left, right[, top, bottom[, front, back]]}, last dimension first.
-- Accepts either `F.pad(x, pad, "reflect")` or `F.pad(x, pad, { mode = ...,
-- value = ... })`; value only applies to constant mode.
function F.pad(input, pad, mode, value)
  if not torch.is_tensor(input) then
    error("pad expects a tensor input", 3)
  end
  if type(pad) ~= "table" then
    error("pad expects a table of integers", 3)
  end
  if type(mode) == "table" then
    local opts = mode
    mode = opts.mode
    value = opts.value
  end
  mode = mode or "constant"
  if type(mode) ~= "string" then
    error("pad mode must be a string", 3)
  end
  if not pad_modes[mode] then
    error("Unrecognised padding mode " .. tostring(mode), 3)
  end
  if mode ~= "constant" and value ~= nil then
    error('Padding mode "' .. mode .. '" doesn\'t take in value argument', 3)
  end
  if value ~= nil and type(value) ~= "number" then
    error("pad value must be a number", 3)
  end
  local npad = #pad
  if npad % 2 ~= 0 then
    error("Padding length must be divisible by 2", 3)
  end
  local ndim = input:dim()
  if npad > 2 * ndim then
    error("Padding length must be less than or equal to two times the "
      .. "input dimension but got padding length " .. npad
      .. " and input of dimension " .. ndim, 3)
  end
  local array = ffi.new("int64_t[?]", math.max(npad, 1))
  for i = 1, npad do
    local p = pad[i]
    if type(p) ~= "number" or p ~= math.floor(p) then
      error("pad expects a table of integers", 3)
    end
    array[i - 1] = p
  end
  return torch.Tensor._wrap(lib.lt_pad(
    input.h, npad, array, mode, value ~= nil and 1 or 0, value or 0))
end

-- Elementwise ----------------------------------------------------------------

function F.relu(input, inplace)
  if inplace then
    return input:relu_()
  end
  return input:relu()
end

function F.leaky_relu(input, negative_slope, inplace)
  negative_slope = negative_slope or 0.01
  local output = input:maximum(input:mul(negative_slope))
  if inplace then
    input:copy_(output)
    return input
  end
  return output
end

function F.sigmoid(input)
  return input:sigmoid()
end

function F.tanh(input)
  return input:tanh()
end

local function activation_inplace(input, output, inplace)
  if inplace then
    input:copy_(output)
    return input
  end
  return output
end

function F.softplus(input, beta, threshold)
  return input:softplus(beta, threshold)
end

function F.elu(input, alpha, inplace)
  return activation_inplace(input, input:elu(alpha), inplace)
end

function F.selu(input, inplace)
  return activation_inplace(input, input:selu(), inplace)
end

function F.silu(input, inplace)
  return activation_inplace(input, input:silu(), inplace)
end

function F.gelu(input, approximate)
  return input:gelu(approximate)
end

function F.hardsigmoid(input, inplace)
  return activation_inplace(input, input:hardsigmoid(), inplace)
end

function F.hardswish(input, inplace)
  return activation_inplace(input, input:hardswish(), inplace)
end

function F.softsign(input)
  return input:softsign()
end

function F.mish(input)
  return input:mul(input:softplus():tanh())
end

function F.relu6(input, inplace)
  return activation_inplace(input, input:clamp(0, 6), inplace)
end

function F.hardtanh(input, min_val, max_val, inplace)
  min_val = min_val == nil and -1 or min_val
  max_val = max_val == nil and 1 or max_val
  if min_val > max_val then
    error("hardtanh requires min_val <= max_val", 3)
  end
  return activation_inplace(input, input:clamp(min_val, max_val), inplace)
end

function F.celu(input, alpha, inplace)
  alpha = alpha or 1.0
  if alpha <= 0 then
    error("celu alpha must be positive", 3)
  end
  local negative = input:div(alpha):exp():sub(1):mul(alpha)
  local output = torch.where(input:gt(0), input, negative)
  return activation_inplace(input, output, inplace)
end

function F.softmin(input, dim)
  return input:neg():softmax(dim)
end

function F.logsigmoid(input)
  return input:neg():softplus():neg()
end

function F.threshold(input, threshold, value, inplace)
  threshold = threshold or 0
  value = value or 0
  local replacement = torch.full_like(input, value)
  local output = torch.where(input:gt(threshold), input, replacement)
  return activation_inplace(input, output, inplace)
end

function F.cosine_similarity(first, second, dim, eps)
  return torch.cosine_similarity(first, second, dim, eps)
end

function F.pairwise_distance(first, second, p, eps, keepdim)
  return torch.pairwise_distance(first, second, p, eps, keepdim)
end

function F.pdist(input, p)
  return torch.pdist(input, p)
end

function F.cdist(first, second, p)
  return torch.cdist(first, second, p)
end

function F.softmax(input, dim)
  return input:softmax(dim)
end

function F.log_softmax(input, dim)
  return input:log_softmax(dim)
end

-- Linear / convolution / pooling --------------------------------------------

function F.bilinear(input1, input2, weight, bias)
  return torch.bilinear(input1, input2, weight, bias)
end

function F.linear(input, weight, bias)
  local output = input:matmul(weight:t())
  if bias ~= nil then
    output = output:add(bias)
  end
  return output
end

-- Attention ------------------------------------------------------------------

local function attention_tensor(value, name)
  if not torch.is_tensor(value) then
    error(name .. " must be a Tensor", 3)
  end
  if not value:is_floating_point() then
    error(name .. " must be a floating-point Tensor", 3)
  end
  return value
end

-- Top-left aligned causal mask, as PyTorch's scaled_dot_product_attention
-- builds it: an (L, S) boolean tensor where `true` means "not allowed". Row i
-- may attend to columns j <= i, which is exact for L == S and keeps the
-- triangle anchored at the top-left corner when L and S differ.
local function causal_mask(rows, columns)
  local row_index = torch.arange(1, rows + 1, { dtype = torch.int64 })
    :reshape(rows, 1)
  local column_index = torch.arange(1, columns + 1, { dtype = torch.int64 })
    :reshape(1, columns)
  return column_index:gt(row_index)
end

function F.constant_pad_nd(input, pad, value)
  return F.pad(input, pad, "constant", value or 0)
end

function F.reflection_pad1d(input, pad)
  return F.pad(input, pad, "reflect")
end

function F.reflection_pad2d(input, pad)
  return F.pad(input, pad, "reflect")
end

function F.replication_pad1d(input, pad)
  return F.pad(input, pad, "replicate")
end

function F.replication_pad2d(input, pad)
  return F.pad(input, pad, "replicate")
end

function F.reflection_pad3d(input, pad)
  return F.pad(input, pad, "reflect")
end

function F.replication_pad3d(input, pad)
  return F.pad(input, pad, "replicate")
end

function F.circular_pad(input, pad)
  return F.pad(input, pad, "circular")
end

function F.scaled_dot_product_attention(query, key, value, opts)
  opts = opts or {}
  if type(opts) ~= "table" then
    error("scaled_dot_product_attention options must be a table", 3)
  end
  attention_tensor(query, "scaled_dot_product_attention query")
  attention_tensor(key, "scaled_dot_product_attention key")
  attention_tensor(value, "scaled_dot_product_attention value")

  local rank = query:dim()
  if rank < 2 then
    error("scaled_dot_product_attention expects tensors with at least 2 dimensions", 3)
  end
  if key:dim() ~= rank or value:dim() ~= rank then
    error("scaled_dot_product_attention query, key and value must have the same rank", 3)
  end
  local embed = query:size(rank)
  if key:size(rank) ~= embed then
    error("scaled_dot_product_attention query and key must share the embedding size", 3)
  end
  if key:size(rank - 1) ~= value:size(rank - 1) then
    error("scaled_dot_product_attention key and value sequence lengths must match", 3)
  end

  local mask = opts.attn_mask
  if opts.is_causal and mask ~= nil then
    error("scaled_dot_product_attention cannot combine is_causal with attn_mask", 3)
  end
  local scale = opts.scale
  if scale == nil then
    scale = 1 / math.sqrt(embed)
  elseif type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("scaled_dot_product_attention scale must be a finite number", 3)
  end

  local scores = query:matmul(key:transpose(rank - 1, rank)):mul(scale)
  if mask ~= nil then
    if not torch.is_tensor(mask) then
      error("scaled_dot_product_attention attn_mask must be a Tensor", 3)
    end
    if mask:is_floating_point() then
      scores = scores:add(mask:to(scores:dtype()))
    elseif mask:dtype_id() == 7 then
      scores = scores:masked_fill(mask, -math.huge)
    else
      error("scaled_dot_product_attention attn_mask must be boolean or floating point", 3)
    end
  elseif opts.is_causal then
    scores = scores:masked_fill(causal_mask(query:size(rank - 1),
      key:size(rank - 1)), -math.huge)
  end

  local weights = scores:softmax(rank)
  local dropout_p = opts.dropout_p or 0
  if type(dropout_p) ~= "number" or dropout_p ~= dropout_p or dropout_p < 0 or
      dropout_p > 1 then
    error("scaled_dot_product_attention dropout_p must be in [0, 1]", 3)
  end
  -- The functional form has no training flag: a positive dropout_p always
  -- drops attention weights.  Modules pass dropout_p only while training.
  if dropout_p > 0 then
    weights = F.dropout(weights, dropout_p, true)
  end
  return weights:matmul(value)
end

function F.multi_head_attention_forward(query, key, value, embed_dim,
    num_heads, in_proj_weight, in_proj_bias, bias_k, bias_v, add_zero_attn,
    dropout_p, out_proj_weight, out_proj_bias, training, key_padding_mask,
    need_weights, attn_mask, use_separate_proj_weight, q_proj_weight,
    k_proj_weight, v_proj_weight, static_k, static_v,
    average_attn_weights)
  if not torch.is_tensor(query) or not torch.is_tensor(key) or
      not torch.is_tensor(value) then
    error("multi_head_attention_forward expects query/key/value tensors", 3)
  end
  if query:dim() ~= 3 or key:dim() ~= 3 or value:dim() ~= 3 then
    error("multi_head_attention_forward expects L x N x E inputs", 3)
  end
  if type(embed_dim) ~= "number" or type(num_heads) ~= "number" or
      num_heads < 1 or embed_dim % num_heads ~= 0 then
    error("multi_head_attention_forward embed_dim must divide by num_heads", 3)
  end
  local L, N, E = query:size(1), query:size(2), query:size(3)
  local S = key:size(1)
  if E ~= embed_dim or key:size(3) ~= embed_dim or
      value:size(3) ~= embed_dim or value:size(2) ~= N or
      key:size(2) ~= N then
    error("multi_head_attention_forward input shape mismatch", 3)
  end
  local head_dim = math.floor(embed_dim / num_heads)
  local wq, wk, wv
  if use_separate_proj_weight then
    wq, wk, wv = q_proj_weight, k_proj_weight, v_proj_weight
  else
    if not torch.is_tensor(in_proj_weight) or
        in_proj_weight:dim() ~= 2 or in_proj_weight:size(1) ~= 3 * embed_dim or
        in_proj_weight:size(2) ~= embed_dim then
      error("multi_head_attention_forward in_proj_weight shape mismatch", 3)
    end
    wq = in_proj_weight:narrow(1, 1, embed_dim)
    wk = in_proj_weight:narrow(1, embed_dim + 1, embed_dim)
    wv = in_proj_weight:narrow(1, 2 * embed_dim + 1, embed_dim)
  end
  local bq, bk, bv = nil, nil, nil
  if in_proj_bias ~= nil then
    bq = in_proj_bias:narrow(1, 1, embed_dim)
    bk = in_proj_bias:narrow(1, embed_dim + 1, embed_dim)
    bv = in_proj_bias:narrow(1, 2 * embed_dim + 1, embed_dim)
  end
  local original_source = S
  local q = F.linear(query, wq, bq):reshape(L, N * num_heads, head_dim)
    :transpose(1, 2)
  local k
  if static_k ~= nil then
    if not torch.is_tensor(static_k) or static_k:dim() ~= 3 or
        static_k:size(1) ~= N * num_heads or
        static_k:size(2) ~= S or static_k:size(3) ~= head_dim then
      error("multi_head_attention_forward static_k shape mismatch", 3)
    end
    k = static_k
  else
    k = F.linear(key, wk, bk):reshape(S, N * num_heads, head_dim)
      :transpose(1, 2)
  end
  local v
  if static_v ~= nil then
    if not torch.is_tensor(static_v) or static_v:dim() ~= 3 or
        static_v:size(1) ~= N * num_heads or
        static_v:size(2) ~= S or static_v:size(3) ~= head_dim then
      error("multi_head_attention_forward static_v shape mismatch", 3)
    end
    v = static_v
  else
    v = F.linear(value, wv, bv):reshape(S, N * num_heads, head_dim)
      :transpose(1, 2)
  end
  local extras = 0
  if (bias_k == nil) ~= (bias_v == nil) then
    error("multi_head_attention_forward requires both bias_k and bias_v",
      3)
  end
  if bias_k ~= nil then
    local function bias_head(bias, name)
      if not torch.is_tensor(bias) or bias:dim() ~= 3 or
          bias:size(1) ~= 1 or bias:size(3) ~= embed_dim or
          (bias:size(2) ~= 1 and bias:size(2) ~= N) then
        error("multi_head_attention_forward " .. name ..
          " must have shape [1, 1 or N, embed_dim]", 3)
      end
      local expanded = bias:size(2) == 1 and bias:expand(1, N, embed_dim)
        or bias
      return expanded:reshape(1, N * num_heads, head_dim):transpose(1, 2)
    end
    k = torch.cat({ k, bias_head(bias_k, "bias_k") }, 2)
    v = torch.cat({ v, bias_head(bias_v, "bias_v") }, 2)
    extras = extras + 1
  end
  if add_zero_attn then
    local zeros = torch.zeros(N * num_heads, 1, head_dim,
      { dtype = k:dtype() })
    k = torch.cat({ k, zeros }, 2)
    v = torch.cat({ v, zeros:to(v:dtype()) }, 2)
    extras = extras + 1
  end
  S = k:size(2)
  if v:size(2) ~= S then
    error("multi_head_attention_forward key/value lengths differ", 3)
  end
  local scale = 1 / math.sqrt(head_dim)
  local scores = q:matmul(k:transpose(2, 3)):mul(scale)
  if attn_mask ~= nil then
    if not torch.is_tensor(attn_mask) then
      error("multi_head_attention_forward attn_mask must be a Tensor", 3)
    end
    local mask_dim = attn_mask:dim()
    if mask_dim ~= 2 and mask_dim ~= 3 then
      error("multi_head_attention_forward attn_mask must be 2-D or 3-D", 3)
    end
    local columns = attn_mask:size(mask_dim)
    if columns == original_source and extras > 0 then
      local pad_shape = {}
      if mask_dim == 3 then pad_shape[1] = attn_mask:size(1) end
      pad_shape[#pad_shape + 1] = attn_mask:size(mask_dim - 1)
      pad_shape[#pad_shape + 1] = extras
      local count = 1
      for _, size in ipairs(pad_shape) do count = count * size end
      local padding = torch.zeros(count, { dtype = attn_mask:dtype() })
        :reshape(unpack(pad_shape))
      attn_mask = torch.cat({ attn_mask, padding }, mask_dim)
    elseif columns ~= S then
      error("multi_head_attention_forward attn_mask shape mismatch", 3)
    end
    if attn_mask:is_floating_point() then
      scores = scores:add(attn_mask:to(scores:dtype()))
    elseif attn_mask:dtype_id() == 7 then
      if attn_mask:dim() == 2 then
        attn_mask = attn_mask:reshape(1, attn_mask:size(1),
          attn_mask:size(2))
      end
      scores = scores:masked_fill(attn_mask, -math.huge)
    else
      error("multi_head_attention_forward attn_mask must be boolean or floating point", 3)
    end
  end
  if key_padding_mask ~= nil then
    if not torch.is_tensor(key_padding_mask) or
        key_padding_mask:size(1) ~= N or
        key_padding_mask:dim() ~= 2 then
      error("multi_head_attention_forward key_padding_mask shape mismatch", 3)
    end
    local columns = key_padding_mask:size(2)
    if columns == original_source and extras > 0 then
      local padding = torch.zeros(N, extras,
        { dtype = key_padding_mask:dtype() })
      key_padding_mask = torch.cat({ key_padding_mask, padding }, 2)
    elseif columns ~= S then
      error("multi_head_attention_forward key_padding_mask shape mismatch", 3)
    end
    local mask = key_padding_mask:reshape(N, 1, 1, S)
      :expand(N, num_heads, L, S):reshape(N * num_heads, L, S)
    if key_padding_mask:dtype_id() == 7 then
      scores = scores:masked_fill(mask, -math.huge)
    else
      scores = scores:add(mask:to(scores:dtype()))
    end
  end
  local weights = scores:softmax(3)
  if dropout_p ~= nil and dropout_p > 0 and training ~= false then
    weights = F.dropout(weights, dropout_p, true)
  end
  local context = weights:matmul(v):transpose(1, 2)
    :reshape(L, N, embed_dim)
  local output = F.linear(context, out_proj_weight, out_proj_bias)
  if need_weights == false then return output end
  local result_weights = weights
  if average_attn_weights ~= false then
    result_weights = weights:reshape(N, num_heads, L, S):mean(2)
  end
  return output, result_weights
end

function F.conv2d(input, weight, bias, stride, padding, dilation, groups)
  return torch.conv2d(input, weight, bias, stride, padding, dilation, groups)
end

function F.conv1d(input, weight, bias, stride, padding, dilation, groups)
  if input:dim() ~= 3 or weight:dim() ~= 3 then
    error("conv1d expects NCL input and OIK weight", 3)
  end
  local output = F.conv2d(input:unsqueeze(3), weight:unsqueeze(3), bias,
    { 1, stride or 1 }, { 0, padding or 0 }, { 1, dilation or 1 }, groups)
  return output:squeeze(3)
end

function F.conv3d(input, weight, bias, stride, padding, dilation, groups)
  if input:dim() ~= 5 or weight:dim() ~= 5 then
    error("conv3d expects NCDHW input and OIDHW weight", 3)
  end
  local sd, sh, sw = 1, 1, 1
  if type(stride) == "table" then sd, sh, sw = stride[1], stride[2], stride[3]
  elseif stride ~= nil then sd, sh, sw = stride, stride, stride end
  local pd, ph, pw = 0, 0, 0
  if type(padding) == "table" then pd, ph, pw = padding[1], padding[2], padding[3]
  elseif padding ~= nil then pd, ph, pw = padding, padding, padding end
  local dd, dh, dw = 1, 1, 1
  if type(dilation) == "table" then dd, dh, dw = dilation[1], dilation[2], dilation[3]
  elseif dilation ~= nil then dd, dh, dw = dilation, dilation, dilation end
  local padded = F.pad(input, { pw, pw, ph, ph, pd, pd }, "constant", 0)
  local depth, height, width = padded:size(3), padded:size(4), padded:size(5)
  local kd = weight:size(3)
  local out_d = math.floor((depth - dd * (kd - 1) - 1) / sd) + 1
  if out_d < 1 then error("conv3d kernel is larger than the input", 3) end
  local total = nil
  for k = 1, kd do
    local depths = {}
    for od = 1, out_d do depths[od] = (od - 1) * sd + (k - 1) * dd + 1 end
    local selected = padded:index_select(3,
      torch.tensor(depths, { dtype = torch.int64 }))
    local batch = input:size(1)
    local flat = selected:reshape(batch * out_d, input:size(2), height, width)
    local partial = F.conv2d(flat, weight:select(3, k), nil, { sh, sw },
      { 0, 0 }, { dh, dw }, groups)
    partial = partial:reshape(batch, out_d, partial:size(2), partial:size(3),
      partial:size(4)):transpose(2, 3)
    total = total == nil and partial or total:add(partial)
  end
  if bias ~= nil then
    total = total:add(bias:reshape(1, bias:numel(), 1, 1, 1))
  end
  return total
end

function F.conv_transpose1d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
  local output = F.conv_transpose2d(input:unsqueeze(3), weight:unsqueeze(3),
    bias, { 1, stride or 1 }, { 0, padding or 0 },
    { 0, output_padding or 0 }, groups, { 1, dilation or 1 })
  return output:squeeze(3)
end

function F.conv_transpose2d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
  return torch.conv_transpose2d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
end

local function conv_triple(value, default)
  if value == nil then return default, default, default end
  if type(value) == "number" then return value, value, value end
  if type(value) == "table" then return value[1], value[2], value[3] end
  error("expected a number or a table of three values", 3)
end

function F.conv_transpose3d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
  if groups ~= nil and groups ~= 1 then
    error("conv_transpose3d currently supports groups=1", 3)
  end
  local sd, sh, sw = conv_triple(stride, 1)
  local pd, ph, pw = conv_triple(padding, 0)
  local opd, oph, opw = conv_triple(output_padding, 0)
  local dd, dh, dw = conv_triple(dilation, 1)
  local batch, in_channels, depth, height, width = input:size(1),
    input:size(2), input:size(3), input:size(4), input:size(5)
  local out_channels = weight:size(2)
  local kd, kh, kw = weight:size(3), weight:size(4), weight:size(5)
  local out_d = (depth - 1) * sd - 2 * pd + dd * (kd - 1) + opd + 1
  local out_h = (height - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
  local out_w = (width - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
  local torch = require("torch")
  local output = torch.zeros(batch, out_channels, out_d, out_h, out_w,
    { dtype = input:dtype() })
  if bias ~= nil then
    for n = 1, batch do
      for c = 1, out_channels do
        for od = 1, out_d do
          for oh = 1, out_h do
            for ow = 1, out_w do output:set(n, c, od, oh, ow, bias:get(c)) end
          end
        end
      end
    end
  end
  for n = 1, batch do
    for cin = 1, in_channels do
      for d = 1, depth do
        for h = 1, height do
          for w = 1, width do
            local value = input:get(n, cin, d, h, w)
            for cout = 1, out_channels do
              for r = 1, kd do
                local od = (d - 1) * sd - pd + (r - 1) * dd + 1
                if od >= 1 and od <= out_d then
                  for q = 1, kh do
                    local oh = (h - 1) * sh - ph + (q - 1) * dh + 1
                    if oh >= 1 and oh <= out_h then
                      for t = 1, kw do
                        local ow = (w - 1) * sw - pw + (t - 1) * dw + 1
                        if ow >= 1 and ow <= out_w then
                          local contribution = value *
                            weight:get(cin, cout, r, q, t)
                          output:set(n, cout, od, oh, ow,
                            output:get(n, cout, od, oh, ow) + contribution)
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
  return output
end

function F.max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode,
    return_indices)
  if return_indices then
    return F.max_pool2d_with_indices(input, kernel_size, stride, padding,
      dilation, ceil_mode)
  end
  return torch.max_pool2d(input, kernel_size, stride, padding, dilation,
    ceil_mode)
end

function F.adaptive_avg_pool2d(input, output_size)
  -- Average-pool to a single value per channel: global average pooling.
  if type(output_size) == "table" then
    if output_size[1] == 1 and output_size[2] == 1 then
      output_size = 1
    else
      error("adaptive_avg_pool2d currently supports output size 1x1", 3)
    end
  end
  if output_size ~= 1 then
    error("adaptive_avg_pool2d currently supports output size 1x1", 3)
  end
  return input:mean(3, true):mean(4, true)
end

function F.max_pool1d(input, kernel_size, stride, padding, dilation,
    ceil_mode, return_indices)
  if return_indices then
    return F.max_pool1d_with_indices(input, kernel_size, stride, padding,
      dilation, ceil_mode)
  end
  if input:dim() ~= 3 then
    error("max_pool1d expects an NCL tensor", 3)
  end
  local output = torch.max_pool2d(input:unsqueeze(3),
    { 1, kernel_size }, { 1, stride or kernel_size }, { 0, padding or 0 },
    { 1, dilation or 1 }, ceil_mode)
  return output:squeeze(3)
end

local function pool_pair(value, default)
  if value == nil then return default, default end
  if type(value) == "table" then return value[1], value[2] end
  return value, value
end

local function pool_triple(value, default)
  if value == nil then return default, default, default end
  if type(value) == "table" then return value[1], value[2], value[3] end
  return value, value, value
end

function F.max_pool1d_with_indices(input, kernel_size, stride, padding,
    dilation, ceil_mode)
  if input:dim() ~= 3 then
    error("max_pool1d_with_indices expects an NCL tensor", 3)
  end
  local output = F.max_pool1d(input, kernel_size, stride, padding, dilation,
    ceil_mode, false)
  local k = kernel_size
  local st = stride or kernel_size
  local pad = padding or 0
  local dil = dilation or 1
  local length = input:size(3)
  local indices = torch.zeros(input:size(1), input:size(2), output:size(3),
    { dtype = torch.int64 })
  for n = 1, input:size(1) do
    for c = 1, input:size(2) do
      for o = 1, output:size(3) do
        local start = (o - 1) * st - pad + 1
        local best, best_index = -math.huge, 0
        for r = 1, k do
          local position = start + (r - 1) * dil
          if position >= 1 and position <= length then
            local value = input:get(n, c, position)
            if value > best then
              best, best_index = value, position
            end
          end
        end
        indices:set(n, c, o, best_index)
      end
    end
  end
  return output, indices
end

function F.max_pool2d_with_indices(input, kernel_size, stride, padding,
    dilation, ceil_mode)
  local output = F.max_pool2d(input, kernel_size, stride, padding, dilation,
    ceil_mode, false)
  local kh, kw = pool_pair(kernel_size, 1)
  local sh, sw = pool_pair(stride, kernel_size)
  local ph, pw = pool_pair(padding, 0)
  local dh, dw = pool_pair(dilation, 1)
  local height, width = input:size(3), input:size(4)
  local indices = torch.zeros(input:size(1), input:size(2), output:size(3),
    output:size(4), { dtype = torch.int64 })
  for n = 1, input:size(1) do
    for c = 1, input:size(2) do
      for oh = 1, output:size(3) do
        for ow = 1, output:size(4) do
          local start_h = (oh - 1) * sh - ph + 1
          local start_w = (ow - 1) * sw - pw + 1
          local best, best_index = -math.huge, 0
          for r = 1, kh do
            local ih = start_h + (r - 1) * dh
            for s = 1, kw do
              local iw = start_w + (s - 1) * dw
              if ih >= 1 and ih <= height and iw >= 1 and iw <= width then
                local value = input:get(n, c, ih, iw)
                if value > best then
                  best = value
                  best_index = (ih - 1) * width + iw
                end
              end
            end
          end
          indices:set(n, c, oh, ow, best_index)
        end
      end
    end
  end
  return output, indices
end

function F.max_pool3d_with_indices(input, kernel_size, stride, padding,
    dilation, ceil_mode)
  local output = F.max_pool3d(input, kernel_size, stride, padding, dilation,
    ceil_mode, false)
  local kd, kh, kw = 1, 1, 1
  if type(kernel_size) == "table" then
    kd, kh, kw = kernel_size[1], kernel_size[2], kernel_size[3]
  else
    kd, kh, kw = kernel_size, kernel_size, kernel_size
  end
  local sd, sh, sw = pool_triple(stride, kernel_size)
  local pd, ph, pw = pool_triple(padding, 0)
  local dd, dh, dw = pool_triple(dilation, 1)
  local depth, height, width = input:size(3), input:size(4), input:size(5)
  local indices = torch.zeros(input:size(1), input:size(2), output:size(3),
    output:size(4), output:size(5), { dtype = torch.int64 })
  for n = 1, input:size(1) do
    for c = 1, input:size(2) do
      for od = 1, output:size(3) do
        for oh = 1, output:size(4) do
          for ow = 1, output:size(5) do
            local start_d = (od - 1) * sd - pd + 1
            local start_h = (oh - 1) * sh - ph + 1
            local start_w = (ow - 1) * sw - pw + 1
            local best, best_index = -math.huge, 0
            for r = 1, kd do
              local id = start_d + (r - 1) * dd
              for q = 1, kh do
                local ih = start_h + (q - 1) * dh
                for t = 1, kw do
                  local iw = start_w + (t - 1) * dw
                  if id >= 1 and id <= depth and ih >= 1 and ih <= height and
                      iw >= 1 and iw <= width then
                    local value = input:get(n, c, id, ih, iw)
                    if value > best then
                      best = value
                      best_index = ((id - 1) * height + ih - 1) * width + iw
                    end
                  end
                end
              end
            end
            indices:set(n, c, od, oh, ow, best_index)
          end
        end
      end
    end
  end
  return output, indices
end

function F.avg_pool1d(input, kernel_size, stride, padding, ceil_mode,
    count_include_pad)
  if input:dim() ~= 3 then
    error("avg_pool1d expects an NCL tensor", 3)
  end
  local output = torch.avg_pool2d(input:unsqueeze(3),
    { 1, kernel_size }, { 1, stride or kernel_size }, { 0, padding or 0 },
    ceil_mode, count_include_pad ~= false)
  return output:squeeze(3)
end

function F.adaptive_avg_pool1d(input, output_size)
  if type(output_size) ~= "number" or output_size < 1 or
      output_size % 1 ~= 0 then
    error("adaptive_avg_pool1d output_size must be a positive integer", 3)
  end
  local dim = input:dim()
  local length = input:size(dim)
  local parts = {}
  for i = 1, output_size do
    local start = math.floor((i - 1) * length / output_size) + 1
    local stop = math.ceil(i * length / output_size)
    parts[i] = input:narrow(dim, start, stop - start + 1)
      :mean(dim, true)
  end
  return torch.cat(parts, dim)
end

function F.adaptive_max_pool2d(input, output_size, return_indices)
  if input:dim() ~= 4 then
    error("adaptive_max_pool2d expects an NCHW tensor", 3)
  end
  local out_h, out_w = output_size, output_size
  if type(output_size) == "table" then
    out_h, out_w = output_size[1], output_size[2]
  end
  if type(out_h) ~= "number" or type(out_w) ~= "number" or out_h < 1 or
      out_w < 1 or out_h % 1 ~= 0 or out_w % 1 ~= 0 then
    error("adaptive_max_pool2d output_size must contain positive integers",
      3)
  end
  local height, width = input:size(3), input:size(4)
  local rows = {}
  for i = 1, out_h do
    local start_h = math.floor((i - 1) * height / out_h) + 1
    local stop_h = math.ceil(i * height / out_h)
    local columns = {}
    for j = 1, out_w do
      local start_w = math.floor((j - 1) * width / out_w) + 1
      local stop_w = math.ceil(j * width / out_w)
      local block = input:narrow(3, start_h, stop_h - start_h + 1)
        :narrow(4, start_w, stop_w - start_w + 1)
      columns[j] = block:max(3, true):max(4, true)
    end
    rows[i] = torch.cat(columns, 4)
  end
  local pooled = torch.cat(rows, 3)
  if not return_indices then return pooled end
  local indices = torch.zeros(input:size(1), input:size(2), out_h, out_w,
    { dtype = torch.int64 })
  for n = 1, input:size(1) do
    for c = 1, input:size(2) do
      for i = 1, out_h do
        local start_h = math.floor((i - 1) * height / out_h) + 1
        local stop_h = math.ceil(i * height / out_h)
        for j = 1, out_w do
          local start_w = math.floor((j - 1) * width / out_w) + 1
          local stop_w = math.ceil(j * width / out_w)
          local best, best_index = -math.huge, 0
          for ih = start_h, stop_h do
            for iw = start_w, stop_w do
              local value = input:get(n, c, ih, iw)
              if value > best then
                best = value
                best_index = (ih - 1) * width + iw
              end
            end
          end
          indices:set(n, c, i, j, best_index)
        end
      end
    end
  end
  return pooled, indices
end

function F.lp_pool2d(input, norm_type, kernel_size, stride, padding,
    ceil_mode)
  if type(norm_type) ~= "number" or norm_type <= 0 or
      norm_type == math.huge then
    error("lp_pool2d norm_type must be positive and finite", 3)
  end
  local powered = input:abs():pow(norm_type)
  local pooled = torch.avg_pool2d(powered, kernel_size, stride, padding,
    ceil_mode, true)
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  return pooled:mul(kernel_h * kernel_w):pow(1 / norm_type)
end

function F.lp_pool1d(input, norm_type, kernel_size, stride, padding,
    ceil_mode)
  if input:dim() ~= 3 then
    error("lp_pool1d expects an NCL tensor", 3)
  end
  if type(norm_type) ~= "number" or norm_type <= 0 or
      norm_type == math.huge then
    error("lp_pool1d norm_type must be positive and finite", 3)
  end
  local powered = input:abs():pow(norm_type)
  local pooled = torch.avg_pool2d(powered:unsqueeze(3),
    { 1, kernel_size }, { 1, stride or kernel_size }, { 0, padding or 0 },
    ceil_mode, true)
  return pooled:squeeze(3):mul(kernel_size):pow(1 / norm_type)
end

local function adaptive3d_size(output_size, name)
  local depth, height, width = output_size, output_size, output_size
  if type(output_size) == "table" then
    depth, height, width = output_size[1], output_size[2], output_size[3]
  end
  if type(depth) ~= "number" or type(height) ~= "number" or
      type(width) ~= "number" or depth < 1 or height < 1 or width < 1 or
      depth % 1 ~= 0 or height % 1 ~= 0 or width % 1 ~= 0 then
    error(name .. " output_size must contain positive integers", 3)
  end
  return depth, height, width
end

local function adaptive_pool3d(input, output_size, reduce, name)
  if input:dim() ~= 5 then
    error(name .. " expects an NCDHW tensor", 3)
  end
  local out_d, out_h, out_w = adaptive3d_size(output_size, name)
  local depth, height, width = input:size(3), input:size(4), input:size(5)
  local depths = {}
  for i = 1, out_d do
    local start_d = math.floor((i - 1) * depth / out_d) + 1
    local stop_d = math.ceil(i * depth / out_d)
    local rows = {}
    for j = 1, out_h do
      local start_h = math.floor((j - 1) * height / out_h) + 1
      local stop_h = math.ceil(j * height / out_h)
      local columns = {}
      for k = 1, out_w do
        local start_w = math.floor((k - 1) * width / out_w) + 1
        local stop_w = math.ceil(k * width / out_w)
        local block = input:narrow(3, start_d, stop_d - start_d + 1)
          :narrow(4, start_h, stop_h - start_h + 1)
          :narrow(5, start_w, stop_w - start_w + 1)
        columns[k] = reduce(block)
      end
      rows[j] = torch.cat(columns, 5)
    end
    depths[i] = torch.cat(rows, 4)
  end
  return torch.cat(depths, 3)
end

function F.adaptive_avg_pool3d(input, output_size)
  return adaptive_pool3d(input, output_size, function(block)
    return block:mean(5, true):mean(4, true):mean(3, true)
  end, "adaptive_avg_pool3d")
end

function F.adaptive_max_pool3d(input, output_size, return_indices)
  local pooled = adaptive_pool3d(input, output_size, function(block)
    return block:max(5, true):max(4, true):max(3, true)
  end, "adaptive_max_pool3d")
  if not return_indices then return pooled end
  local out_d, out_h, out_w = pooled:size(3), pooled:size(4), pooled:size(5)
  local depth, height, width = input:size(3), input:size(4), input:size(5)
  local indices = torch.zeros(input:size(1), input:size(2), out_d, out_h,
    out_w, { dtype = torch.int64 })
  for n = 1, input:size(1) do
    for c = 1, input:size(2) do
      for od = 1, out_d do
        local start_d = math.floor((od - 1) * depth / out_d) + 1
        local stop_d = math.ceil(od * depth / out_d)
        for oh = 1, out_h do
          local start_h = math.floor((oh - 1) * height / out_h) + 1
          local stop_h = math.ceil(oh * height / out_h)
          for ow = 1, out_w do
            local start_w = math.floor((ow - 1) * width / out_w) + 1
            local stop_w = math.ceil(ow * width / out_w)
            local best, best_index = -math.huge, 0
            for id = start_d, stop_d do
              for ih = start_h, stop_h do
                for iw = start_w, stop_w do
                  local value = input:get(n, c, id, ih, iw)
                  if value > best then
                    best = value
                    best_index = ((id - 1) * height + ih - 1) * width + iw
                  end
                end
              end
            end
            indices:set(n, c, od, oh, ow, best_index)
          end
        end
      end
    end
  end
  return pooled, indices
end

local function pool3d_triple(value, default, name)
  if value == nil then return default, default, default end
  if type(value) == "number" then return value, value, value end
  if type(value) == "table" and #value == 3 then
    return value[1], value[2], value[3]
  end
  error(name .. " must be a number or a table of three values", 3)
end

local function pad3d_dim(input, dim, before, after)
  if before == 0 and after == 0 then return input end
  local shape = input:sizes()
  local parts = {}
  if before > 0 then
    shape[dim] = before
    parts[#parts + 1] = torch.zeros(shape, { dtype = input:dtype() })
  end
  parts[#parts + 1] = input
  if after > 0 then
    shape[dim] = after
    parts[#parts + 1] = torch.zeros(shape, { dtype = input:dtype() })
  end
  return torch.cat(parts, dim)
end

local function pool3d_geometry(input, kernel_size, stride, padding, dilation,
    ceil_mode, name)
  local kd, kh, kw = pool3d_triple(kernel_size, nil, name .. " kernel")
  local sd, sh, sw = pool3d_triple(stride, nil, name .. " stride")
  if sd == nil then sd, sh, sw = kd, kh, kw end
  local pd, ph, pw = pool3d_triple(padding, 0, name .. " padding")
  local dd, dh, dw = pool3d_triple(dilation, 1, name .. " dilation")
  if kd < 1 or kh < 1 or kw < 1 or sd < 1 or sh < 1 or sw < 1 or
      dd < 1 or dh < 1 or dw < 1 or pd < 0 or ph < 0 or pw < 0 then
    error(name .. " expects positive kernels/strides and non-negative padding",
      3)
  end
  local padded = pad3d_dim(pad3d_dim(pad3d_dim(input, 3, pd, pd), 4, ph, ph),
    5, pw, pw)
  local depth, height, width = padded:size(3), padded:size(4), padded:size(5)
  local effective_d = dd * (kd - 1) + 1
  local effective_h = dh * (kh - 1) + 1
  local effective_w = dw * (kw - 1) + 1
  local function axis(size, kernel, step, effective)
    local output
    if ceil_mode then
      output = math.ceil((size - effective) / step) + 1
      if (output - 1) * step + effective > size then output = output - 1 end
    else
      output = math.floor((size - effective) / step) + 1
    end
    if output < 1 then
      error(name .. " kernel is larger than the padded input", 3)
    end
    return output
  end
  return padded,
    axis(depth, kd, sd, effective_d),
    axis(height, kh, sh, effective_h),
    axis(width, kw, sw, effective_w),
    kd, kh, kw, sd, sh, sw, dd, dh, dw
end

local function pool3d(input, kernel_size, stride, padding, dilation,
    ceil_mode, name, reduce, mask)
  local padded, out_d, out_h, out_w, kd, kh, kw, sd, sh, sw, dd, dh, dw =
    pool3d_geometry(input, kernel_size, stride, padding, dilation,
      ceil_mode, name)
  local padded_mask = mask
  if padded_mask then
    padded_mask = pad3d_dim(
      pad3d_dim(pad3d_dim(padded_mask, 3, (padded:size(3) - mask:size(3)) / 2,
        (padded:size(3) - mask:size(3)) / 2), 4,
        (padded:size(4) - mask:size(4)) / 2,
        (padded:size(4) - mask:size(4)) / 2), 5,
      (padded:size(5) - mask:size(5)) / 2,
      (padded:size(5) - mask:size(5)) / 2)
  end
  local depths = {}
  for i = 1, out_d do
    local rows = {}
    for j = 1, out_h do
      local columns = {}
      for k = 1, out_w do
        local di, hi, wi = {}, {}, {}
        for r = 0, kd - 1 do di[r + 1] = (i - 1) * sd + r * dd + 1 end
        for r = 0, kh - 1 do hi[r + 1] = (j - 1) * sh + r * dh + 1 end
        for r = 0, kw - 1 do wi[r + 1] = (k - 1) * sw + r * dw + 1 end
        local block = padded:index_select(3, torch.tensor(di,
          { dtype = torch.int64 })):index_select(4, torch.tensor(hi,
          { dtype = torch.int64 })):index_select(5, torch.tensor(wi,
          { dtype = torch.int64 }))
        if mask then
          local count = padded_mask:index_select(3, torch.tensor(di,
            { dtype = torch.int64 })):index_select(4, torch.tensor(hi,
            { dtype = torch.int64 })):index_select(5, torch.tensor(wi,
            { dtype = torch.int64 })):sum(5, true):sum(4, true):sum(3, true)
          columns[k] = block:sum(5, true):sum(4, true):sum(3, true):div(count)
        else
          columns[k] = reduce(block)
        end
      end
      rows[j] = torch.cat(columns, 5)
    end
    depths[i] = torch.cat(rows, 4)
  end
  return torch.cat(depths, 3)
end

function F.max_pool3d(input, kernel_size, stride, padding, dilation,
    ceil_mode, return_indices)
  if return_indices then
    return F.max_pool3d_with_indices(input, kernel_size, stride, padding,
      dilation, ceil_mode)
  end
  if input:dim() ~= 5 then
    error("max_pool3d expects an NCDHW tensor", 3)
  end
  return pool3d(input, kernel_size, stride, padding, dilation, ceil_mode,
    "max_pool3d", function(block)
      return block:max(5, true):max(4, true):max(3, true)
    end)
end

function F.avg_pool3d(input, kernel_size, stride, padding, ceil_mode,
    count_include_pad)
  if input:dim() ~= 5 then
    error("avg_pool3d expects an NCDHW tensor", 3)
  end
  local mask = nil
  if count_include_pad == false then mask = torch.ones_like(input) end
  return pool3d(input, kernel_size, stride, padding, 1, ceil_mode,
    "avg_pool3d", function(block)
      return block:mean(5, true):mean(4, true):mean(3, true)
    end, mask)
end

function F.lp_pool3d(input, norm_type, kernel_size, stride, padding,
    ceil_mode)
  if input:dim() ~= 5 then
    error("lp_pool3d expects an NCDHW tensor", 3)
  end
  if type(norm_type) ~= "number" or norm_type <= 0 or
      norm_type == math.huge then
    error("lp_pool3d norm_type must be positive and finite", 3)
  end
  local kd, kh, kw = pool3d_triple(kernel_size, nil, "lp_pool3d kernel")
  local pooled = F.avg_pool3d(input:abs():pow(norm_type), kernel_size,
    stride, padding, ceil_mode)
  return pooled:mul(kd * kh * kw):pow(1 / norm_type)
end

function F.pixel_shuffle(input, upscale_factor)
  if input:dim() ~= 4 then
    error("pixel_shuffle expects an NCHW tensor", 3)
  end
  if type(upscale_factor) ~= "number" or upscale_factor < 1 or
      upscale_factor % 1 ~= 0 then
    error("pixel_shuffle upscale_factor must be a positive integer", 3)
  end
  local sizes = input:sizes()
  local batch, channels, height, width = sizes[1], sizes[2], sizes[3], sizes[4]
  local factor = upscale_factor
  if channels % (factor * factor) ~= 0 then
    error("pixel_shuffle channels must be divisible by upscale_factor^2", 3)
  end
  local base = channels / (factor * factor)
  return input:reshape(batch, base, factor, factor, height, width)
    :permute(1, 2, 5, 3, 6, 4)
    :reshape(batch, base, height * factor, width * factor)
end

function F.pixel_unshuffle(input, downscale_factor)
  if input:dim() ~= 4 then
    error("pixel_unshuffle expects an NCHW tensor", 3)
  end
  if type(downscale_factor) ~= "number" or downscale_factor < 1 or
      downscale_factor % 1 ~= 0 then
    error("pixel_unshuffle downscale_factor must be a positive integer", 3)
  end
  local sizes = input:sizes()
  local batch, channels, height, width = sizes[1], sizes[2], sizes[3], sizes[4]
  local factor = downscale_factor
  if height % factor ~= 0 or width % factor ~= 0 then
    error("pixel_unshuffle spatial sizes must be divisible by the factor", 3)
  end
  local out_h, out_w = height / factor, width / factor
  return input:reshape(batch, channels, out_h, factor, out_w, factor)
    :permute(1, 2, 4, 6, 3, 5)
    :reshape(batch, channels * factor * factor, out_h, out_w)
end

function F.channel_shuffle(input, groups)
  if input:dim() ~= 4 then
    error("channel_shuffle expects an NCHW tensor", 3)
  end
  if type(groups) ~= "number" or groups < 1 or groups % 1 ~= 0 then
    error("channel_shuffle groups must be a positive integer", 3)
  end
  local sizes = input:sizes()
  local batch, channels, height, width = sizes[1], sizes[2], sizes[3], sizes[4]
  if channels % groups ~= 0 then
    error("channel_shuffle channels must be divisible by groups", 3)
  end
  local per_group = channels / groups
  return input:reshape(batch, groups, per_group, height, width)
    :transpose(2, 3)
    :reshape(batch, channels, height, width)
end

-- Interpolation --------------------------------------------------------------

function F.interpolate(input, opts)
  if not torch.is_tensor(input) then
    error("interpolate expects a tensor", 3)
  end
  opts = opts or {}
  local mode = opts.mode or "nearest"
  local align_corners = opts.align_corners
  local recompute = opts.recompute_scale_factor

  local known = {
    nearest = true, linear = true, bilinear = true,
    bicubic = true, trilinear = true, area = true,
  }
  if not known[mode] then
    error("interpolate: unsupported mode '" .. tostring(mode) .. "'", 3)
  end
  if opts.antialias then
    error("interpolate: antialias is not supported", 3)
  end

  if mode == "nearest" or mode == "area" then
    if align_corners ~= nil then
      error("align_corners option can only be set with the interpolating " ..
        "modes: linear | bilinear | bicubic | trilinear", 3)
    end
  elseif align_corners == nil then
    align_corners = false
  end
  align_corners = align_corners and true or false

  local dim = input:dim() - 2
  local size = opts.size
  local scale_factor = opts.scale_factor
  local output_size
  local scale_factors

  if size ~= nil and scale_factor ~= nil then
    error("only one of size or scale_factor should be defined", 3)
  elseif size ~= nil then
    output_size = {}
    if type(size) == "number" then
      if size ~= math.floor(size) then
        error("interpolate: size entries must be integers", 3)
      end
      for i = 1, dim do output_size[i] = size end
    elseif type(size) == "table" then
      if #size ~= dim then
        error("Input and output must have the same number of spatial " ..
          "dimensions, but got an input with " .. input:dim() .. " dimensions " ..
          "and a size of length " .. #size, 3)
      end
      for i = 1, dim do
        local v = size[i]
        if type(v) ~= "number" or v ~= math.floor(v) then
          error("interpolate: size entries must be integers", 3)
        end
        output_size[i] = v
      end
    else
      error("interpolate: size must be a number or a table of integers", 3)
    end
  elseif scale_factor ~= nil then
    local scales
    if type(scale_factor) == "number" then
      scales = {}
      for i = 1, dim do scales[i] = scale_factor end
    elseif type(scale_factor) == "table" then
      if #scale_factor ~= dim then
        error("Input and scale_factor must have the same number of spatial " ..
          "dimensions, got an input with " .. input:dim() .. " dimensions and " ..
          "a scale_factor of length " .. #scale_factor, 3)
      end
      scales = scale_factor
      for i = 1, dim do
        if type(scales[i]) ~= "number" then
          error("interpolate: scale_factor entries must be numbers", 3)
        end
      end
    else
      error("interpolate: scale_factor must be a number or a table of numbers", 3)
    end
    output_size = {}
    for i = 1, dim do
      output_size[i] = math.floor(input:size(i + 2) * scales[i])
    end
    scale_factors = scales
  else
    error("either size or scale_factor should be defined", 3)
  end

  if recompute and size ~= nil then
    error("recompute_scale_factor is not meaningful with an explicit size", 3)
  end
  if recompute then
    -- Recompute the kernel scale from the integer output size instead of
    -- passing the user's scale factors through unchanged.
    scale_factors = nil
  end

  local has_scales = scale_factors ~= nil and 1 or 0
  local s1 = scale_factors and scale_factors[1] or 0
  local s2 = scale_factors and scale_factors[2] or 0
  local s3 = scale_factors and scale_factors[3] or 0
  local oc = align_corners and 1 or 0

  if mode == "nearest" then
    if dim == 1 then
      return torch.Tensor._wrap(lib.lt_upsample_nearest1d(
        input.h, output_size[1], has_scales, s1))
    elseif dim == 2 then
      return torch.Tensor._wrap(lib.lt_upsample_nearest2d(
        input.h, output_size[1], output_size[2], has_scales, s1, s2))
    elseif dim == 3 then
      return torch.Tensor._wrap(lib.lt_upsample_nearest3d(
        input.h, output_size[1], output_size[2], output_size[3],
        has_scales, s1, s2, s3))
    end
    error("nearest mode expects a 3-D, 4-D or 5-D input, got " ..
      input:dim() .. "-D", 3)
  end

  if mode == "linear" then
    if dim ~= 1 then
      error("linear mode expects a 3-D (N,C,W) input, got " ..
        input:dim() .. "-D", 3)
    end
    return torch.Tensor._wrap(lib.lt_upsample_linear1d(
      input.h, output_size[1], oc, has_scales, s1))
  end

  if mode == "bilinear" or mode == "bicubic" then
    if dim ~= 2 then
      error(mode .. " mode expects a 4-D (N,C,H,W) input, got " ..
        input:dim() .. "-D", 3)
    end
    if mode == "bilinear" then
      return torch.Tensor._wrap(lib.lt_upsample_bilinear2d(
        input.h, output_size[1], output_size[2], oc, has_scales, s1, s2))
    end
    return torch.Tensor._wrap(lib.lt_upsample_bicubic2d(
      input.h, output_size[1], output_size[2], oc, has_scales, s1, s2))
  end

  if mode == "trilinear" then
    if dim ~= 3 then
      error("trilinear mode expects a 5-D (N,C,D,H,W) input, got " ..
        input:dim() .. "-D", 3)
    end
    return torch.Tensor._wrap(lib.lt_upsample_trilinear3d(
      input.h, output_size[1], output_size[2], output_size[3],
      oc, has_scales, s1, s2, s3))
  end

  error("interpolate: 'area' mode is not supported (ATen has no area " ..
    "upsample kernel)", 3)
end

-- Losses ---------------------------------------------------------------------

function F.multi_margin_loss(input, target, p, margin, reduction)
  reduction = normalize_reduction(reduction)
  p = p or 1
  margin = margin or 1
  if input:dim() ~= 2 then
    error("multi_margin_loss expects a 2-D input", 3)
  end
  if target:dim() ~= 1 or target:size(1) ~= input:size(1) then
    error("multi_margin_loss expects one target per sample", 3)
  end
  local count = input:size(1)
  local classes = input:size(2)
  local losses = {}
  for i = 1, count do
    local row = input:select(1, i)
    local label = target:get(i)
    if label < 1 or label > classes then
      error("multi_margin_loss target is out of range", 3)
    end
    local correct = row:select(1, label)
    local terms = row:sub(correct):add(margin):clamp_min(0):pow(p)
    local mask = torch.zeros(classes, { dtype = torch.bool })
    mask:set(label, true)
    losses[i] = torch.where(mask, torch.zeros_like(terms), terms)
      :sum():div(classes)
  end
  return apply_reduction(torch.stack(losses, 1), reduction)
end

function F.multilabel_margin_loss(input, target, reduction)
  reduction = normalize_reduction(reduction)
  if input:dim() ~= 2 or target:dim() ~= 2 then
    error("multilabel_margin_loss expects 2-D input and target", 3)
  end
  local count = input:size(1)
  local classes = input:size(2)
  local losses = {}
  for i = 1, count do
    local row = input:select(1, i)
    local loss = torch.zeros(1, { dtype = input:dtype() })
    local mask = torch.zeros(classes, { dtype = torch.bool })
    for k = 1, target:size(2) do
      local label = target:get(i, k)
      if label < 0 then break end
      if label < 1 or label > classes then
        error("multilabel_margin_loss target is out of range", 3)
      end
      mask:set(label, true)
    end
    for k = 1, target:size(2) do
      local label = target:get(i, k)
      if label < 0 then break end
      local correct = row:select(1, label)
      local terms = row:sub(correct):add(1):clamp_min(0)
      loss = loss:add(torch.where(mask, torch.zeros_like(terms), terms)
        :sum():div(classes))
    end
    losses[i] = loss:reshape(1)
  end
  return apply_reduction(torch.cat(losses, 1), reduction)
end

function F.gaussian_nll_loss(input, target, variance, reduction, full, eps)
  reduction = normalize_reduction(reduction)
  if not torch.is_tensor(variance) then
    error("gaussian_nll_loss variance must be a tensor", 3)
  end
  eps = eps or 1e-6
  local safe = variance:clamp_min(eps)
  local loss = input:sub(target):pow(2):div(safe):add(safe:log())
    :mul(0.5)
  if full then loss = loss:add(0.5 * math.log(2 * math.pi)) end
  return apply_reduction(loss, reduction)
end

function F.triplet_margin_with_distance_loss(anchor, positive, negative,
    margin, distance, swap, reduction)
  reduction = normalize_reduction(reduction)
  margin = margin or 1.0
  if distance == nil then
    distance = function(first, second)
      return first:sub(second):pow(2):sum(-1):add(1e-6):pow(0.5)
    end
  end
  if type(distance) ~= "function" then
    error("triplet_margin_with_distance_loss distance must be a function", 3)
  end
  local positive_distance = distance(anchor, positive)
  local negative_distance = distance(anchor, negative)
  if swap then
    local swapped = distance(positive, negative)
    negative_distance = torch.where(swapped:lt(negative_distance), swapped,
      negative_distance)
  end
  local loss = positive_distance:sub(negative_distance):add(margin)
    :clamp_min(0)
  return apply_reduction(loss, reduction)
end

function F.unfold(input, kernel_size, dilation, padding, stride)
  if input:dim() ~= 4 then
    error("unfold expects an NCHW tensor", 3)
  end
  local kh, kw = kernel_size, kernel_size
  if type(kernel_size) == "table" then kh, kw = kernel_size[1], kernel_size[2] end
  local dh, dw = dilation or 1, dilation or 1
  if type(dilation) == "table" then dh, dw = dilation[1], dilation[2] end
  local ph, pw = padding or 0, padding or 0
  if type(padding) == "table" then ph, pw = padding[1], padding[2] end
  local sh, sw = stride or 1, stride or 1
  if type(stride) == "table" then sh, sw = stride[1], stride[2] end
  local padded = F.pad(input, { pw, pw, ph, ph }, "constant", 0)
  local height, width = padded:size(3), padded:size(4)
  local out_h = math.floor((height - dh * (kh - 1) - 1) / sh) + 1
  local out_w = math.floor((width - dw * (kw - 1) - 1) / sw) + 1
  if out_h < 1 or out_w < 1 then
    error("unfold kernel is larger than the padded input", 3)
  end
  local batch, channels = input:size(1), input:size(2)
  local columns = {}
  for i = 1, out_h do
    for j = 1, out_w do
      local rows, cols = {}, {}
      for r = 1, kh do rows[r] = (i - 1) * sh + (r - 1) * dh + 1 end
      for r = 1, kw do cols[r] = (j - 1) * sw + (r - 1) * dw + 1 end
      local block = padded:index_select(3, torch.tensor(rows,
        { dtype = torch.int64 })):index_select(4, torch.tensor(cols,
        { dtype = torch.int64 }))
      columns[#columns + 1] = block:reshape(batch, channels * kh * kw)
    end
  end
  local matrix = torch.stack(columns, 3)
  return matrix:reshape(batch, channels * kh * kw, out_h * out_w)
end

function F.fold(input, output_size, kernel_size, dilation, padding, stride)
  if input:dim() ~= 3 then
    error("fold expects an (N, C*k*k, L) tensor", 3)
  end
  local oh, ow = output_size, output_size
  if type(output_size) == "table" then oh, ow = output_size[1], output_size[2] end
  if type(oh) ~= "number" or type(ow) ~= "number" or oh < 1 or ow < 1 then
    error("fold output_size must be positive", 3)
  end
  local kh, kw = kernel_size, kernel_size
  if type(kernel_size) == "table" then kh, kw = kernel_size[1], kernel_size[2] end
  local dh, dw = dilation or 1, dilation or 1
  if type(dilation) == "table" then dh, dw = dilation[1], dilation[2] end
  local ph, pw = padding or 0, padding or 0
  if type(padding) == "table" then ph, pw = padding[1], padding[2] end
  local sh, sw = stride or 1, stride or 1
  if type(stride) == "table" then sh, sw = stride[1], stride[2] end
  local out_h = math.floor((oh + 2 * ph - dh * (kh - 1) - 1) / sh) + 1
  local out_w = math.floor((ow + 2 * pw - dw * (kw - 1) - 1) / sw) + 1
  if out_h < 1 or out_w < 1 then
    error("fold output_size is smaller than the kernel", 3)
  end
  if input:size(3) ~= out_h * out_w then
    error("fold input has the wrong number of blocks", 3)
  end
  local channels = input:size(2)
  if channels % (kh * kw) ~= 0 then
    error("fold channels must be divisible by kernel_h*kernel_w", 3)
  end
  return torch.Tensor._wrap_pointer(lib.lt_fold(input.h, oh, ow, kh, kw,
    dh, dw, ph, pw, sh, sw))
end

local function max_unpool(input, indices, output_size, spatial, name)
  if input:dim() ~= spatial + 2 or indices:dim() ~= input:dim() then
    error(name .. " expects matching N,C,spatial tensors", 3)
  end
  if not indices:is_floating_point() then
    -- integer indices are expected
  else
    error(name .. " indices must be integer", 3)
  end
  local sizes = {}
  local total = 1
  if type(output_size) == "number" then
    for i = 1, spatial do sizes[i] = output_size end
  elseif type(output_size) == "table" and #output_size == spatial then
    for i = 1, spatial do sizes[i] = output_size[i] end
  else
    error(name .. " output_size must match the spatial rank", 3)
  end
  for i = 1, spatial do
    if type(sizes[i]) ~= "number" or sizes[i] < 1 or sizes[i] % 1 ~= 0 then
      error(name .. " output_size must contain positive integers", 3)
    end
    total = total * sizes[i]
  end
  local batch, channels = input:size(1), input:size(2)
  local length = input:numel() / (batch * channels)
  if indices:numel() ~= input:numel() then
    error(name .. " indices must match the input shape", 3)
  end
  local output = torch.zeros(batch, channels, total,
    { dtype = input:dtype() })
  output = output:scatter(3, indices:reshape(batch, channels, length),
    input:reshape(batch, channels, length))
  local shape = { batch, channels }
  for i = 1, spatial do shape[#shape + 1] = sizes[i] end
  return output:reshape(shape)
end

function F.max_unpool1d(input, indices, output_size, kernel_size, stride,
    padding)
  return max_unpool(input, indices, output_size, 1, "max_unpool1d")
end

function F.max_unpool2d(input, indices, output_size, kernel_size, stride,
    padding)
  return max_unpool(input, indices, output_size, 2, "max_unpool2d")
end

function F.max_unpool3d(input, indices, output_size, kernel_size, stride,
    padding)
  return max_unpool(input, indices, output_size, 3, "max_unpool3d")
end

local function logsumexp_values(...)
  local values = { ... }
  local best = -math.huge
  for _, value in ipairs(values) do
    if value > best then best = value end
  end
  if best == -math.huge then return -math.huge end
  local sum = 0
  for _, value in ipairs(values) do sum = sum + math.exp(value - best) end
  return best + math.log(sum)
end

local function length_at(value, index)
  if torch.is_tensor(value) then return value:get(index) end
  return value[index]
end

function F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank,
    reduction, zero_infinity)
  reduction = normalize_reduction(reduction)
  blank = blank or 0
  if log_probs:dim() ~= 3 then
    error("ctc_loss expects T x N x C log-probabilities", 3)
  end
  local sizes = log_probs:sizes()
  local time, batch, classes = sizes[1], sizes[2], sizes[3]
  if blank < 0 or blank >= classes then
    error("ctc_loss blank must be a valid class index", 3)
  end
  if targets:dim() ~= 2 then
    error("ctc_loss expects a 2-D padded target", 3)
  end
  local losses = {}
  for n = 1, batch do
    local input_length = length_at(input_lengths, n)
    local target_length = length_at(target_lengths, n)
    if input_length < 1 or input_length > time then
      error("ctc_loss input length is out of range", 3)
    end
    if target_length < 0 or target_length > targets:size(2) then
      error("ctc_loss target length is out of range", 3)
    end
    local labels = {}
    for s = 1, target_length do
      labels[s] = targets:get(n, s)
      if labels[s] < 0 or labels[s] >= classes then
        error("ctc_loss target label is out of range", 3)
      end
    end
    local states = 2 * target_length + 1
    local alpha = {}
    for s = 1, states do alpha[s] = -math.huge end
    alpha[1] = log_probs:get(1, n, blank + 1)
    if target_length > 0 then
      alpha[2] = log_probs:get(1, n, labels[1] + 1)
    end
    for t = 2, input_length do
      local next_alpha = {}
      for s = 1, states do
        local label
        if s % 2 == 1 then
          label = blank
        else
          label = labels[math.floor(s / 2)]
        end
        local candidates = { alpha[s] }
        if s > 1 then candidates[#candidates + 1] = alpha[s - 1] end
        if s > 2 then
          local previous
          if (s - 2) % 2 == 1 then previous = blank else
            previous = labels[math.floor((s - 2) / 2)]
          end
          if label ~= blank and label ~= previous then
            candidates[#candidates + 1] = alpha[s - 2]
          end
        end
        next_alpha[s] = log_probs:get(t, n, label + 1) +
          logsumexp_values(unpack(candidates))
      end
      alpha = next_alpha
    end
    local loss
    if target_length == 0 then
      loss = -alpha[1]
    else
      loss = -logsumexp_values(alpha[states], alpha[states - 1])
    end
    if zero_infinity and (loss == math.huge or loss ~= loss) then
      loss = 0
    end
    losses[n] = loss
  end
  if reduction == "none" then
    return torch.tensor(losses, { dtype = log_probs:dtype() })
  elseif reduction == "sum" then
    local sum = 0
    for _, loss in ipairs(losses) do sum = sum + loss end
    return torch.tensor(sum, { dtype = log_probs:dtype() })
  end
  local sum = 0
  for _, loss in ipairs(losses) do sum = sum + loss end
  return torch.tensor(sum / #losses, { dtype = log_probs:dtype() })
end

function F.mse_loss(input, target, reduction)
  reduction = normalize_reduction(reduction)
  local squared = input:sub(target):pow(2)
  return apply_reduction(squared, reduction)
end

function F.l1_loss(input, target, reduction)
  reduction = normalize_reduction(reduction)
  local absolute = input:sub(target):abs()
  return apply_reduction(absolute, reduction)
end

function F.poisson_nll_loss(input, target, reduction, log_input, full, eps)
  reduction = normalize_reduction(reduction)
  log_input = log_input ~= false
  full = full and true or false
  eps = eps or 1e-8
  local loss
  if log_input then
    loss = input:exp():sub(target:mul(input))
  else
    loss = input:sub(target:mul(input:add(eps):log()))
  end
  if full then
    local safe = target:clamp_min(1):log()
    local stirling = target:mul(safe):sub(target):add(
      target:mul(2 * math.pi):clamp_min(1):log():mul(0.5))
    loss = loss:add(torch.where(target:gt(1), stirling,
      torch.zeros_like(loss)))
  end
  return apply_reduction(loss, reduction)
end

function F.kl_div(input, target, reduction, log_target)
  reduction = normalize_reduction(reduction)
  local loss
  if log_target then
    loss = target:exp():mul(target:sub(input))
  else
    local safe_log = target:clamp_min(1e-12):log()
    local pointwise = target:mul(safe_log:sub(input))
    loss = torch.where(target:gt(0), pointwise, torch.zeros_like(pointwise))
  end
  return apply_reduction(loss, reduction)
end

function F.hinge_embedding_loss(input, target, margin, reduction)
  reduction = normalize_reduction(reduction)
  margin = margin or 1.0
  local penalty = margin - input
  local loss = torch.where(target:eq(1), input, penalty:clamp_min(0))
  return apply_reduction(loss, reduction)
end

function F.soft_margin_loss(input, target, reduction)
  reduction = normalize_reduction(reduction)
  local loss = target:mul(input):neg():softplus()
  return apply_reduction(loss, reduction)
end

function F.multilabel_soft_margin_loss(input, target, reduction)
  reduction = normalize_reduction(reduction)
  local log_positive = input:neg():softplus():neg()
  local log_negative = input:softplus():neg()
  local ones = torch.ones_like(target)
  local loss = target:mul(log_positive):add(
    ones:sub(target):mul(log_negative)):neg()
  return apply_reduction(loss, reduction)
end

function F.smooth_l1_loss(input, target, reduction, beta)
  reduction = normalize_reduction(reduction)
  beta = beta or 1.0
  if type(beta) ~= "number" or beta ~= beta or beta <= 0 or
      beta == math.huge then
    error("smooth_l1_loss beta must be positive and finite", 3)
  end
  local difference = input:sub(target)
  local absolute = difference:abs()
  local quadratic = difference:mul(difference):mul(0.5 / beta)
  local linear = absolute:sub(0.5 * beta)
  local loss = torch.where(absolute:lt(beta), quadratic, linear)
  return apply_reduction(loss, reduction)
end

function F.huber_loss(input, target, reduction, delta)
  reduction = normalize_reduction(reduction)
  delta = delta or 1.0
  if type(delta) ~= "number" or delta ~= delta or delta <= 0 or
      delta == math.huge then
    error("huber_loss delta must be positive and finite", 3)
  end
  local difference = input:sub(target)
  local absolute = difference:abs()
  local quadratic = difference:mul(difference):mul(0.5)
  local linear = absolute:sub(0.5 * delta):mul(delta)
  local loss = torch.where(absolute:le(delta), quadratic, linear)
  return apply_reduction(loss, reduction)
end

function F.margin_ranking_loss(first, second, target, margin, reduction)
  reduction = normalize_reduction(reduction)
  margin = margin or 0
  if type(margin) ~= "number" or margin ~= margin or
      margin == math.huge then
    error("margin_ranking_loss margin must be finite", 3)
  end
  if not torch.is_tensor(target) then
    error("margin_ranking_loss target must be a tensor", 3)
  end
  local loss = first:sub(second):mul(target):neg():add(margin):clamp_min(0)
  return apply_reduction(loss, reduction)
end

function F.cosine_embedding_loss(first, second, target, margin, reduction)
  reduction = normalize_reduction(reduction)
  margin = margin or 0
  if type(margin) ~= "number" or margin ~= margin or
      margin == math.huge then
    error("cosine_embedding_loss margin must be finite", 3)
  end
  if not torch.is_tensor(target) then
    error("cosine_embedding_loss target must be a tensor", 3)
  end
  if first:dim() ~= 2 or second:dim() ~= 2 then
    error("cosine_embedding_loss expects 2-D inputs", 3)
  end
  if first:sizes()[1] ~= second:sizes()[1] then
    error("cosine_embedding_loss inputs must have the same batch size", 3)
  end
  if target:dim() ~= 1 or target:sizes()[1] ~= first:sizes()[1] then
    error("cosine_embedding_loss target must have one value per row", 3)
  end
  local dot = first:mul(second):sum(2)
  local norm_first = first:mul(first):sum(2):sqrt()
  local norm_second = second:mul(second):sum(2):sqrt()
  local cosine = dot:div(norm_first:mul(norm_second):clamp_min(1e-8))
  local column = target:reshape({ target:sizes()[1], 1 })
  local positive = torch.ones(column:sizes(), { dtype = column:dtype() })
  local reward = positive:sub(cosine)
  local penalty = cosine:sub(margin):clamp_min(0)
  local loss = torch.where(column:eq(1), reward, penalty)
  return apply_reduction(loss, reduction)
end

function F.triplet_margin_loss(anchor, positive, negative, margin, p, eps,
    reduction)
  reduction = normalize_reduction(reduction)
  margin = margin or 1.0
  p = p or 2
  eps = eps or 1e-6
  if type(margin) ~= "number" or margin ~= margin or
      margin == math.huge then
    error("triplet_margin_loss margin must be finite", 3)
  end
  if type(p) ~= "number" or p <= 0 or p == math.huge then
    error("triplet_margin_loss p must be positive and finite", 3)
  end
  if type(eps) ~= "number" or eps <= 0 or eps == math.huge then
    error("triplet_margin_loss eps must be positive and finite", 3)
  end
  local function distance(first, second)
    local difference = first:sub(second):abs():pow(p)
    return difference:sum(-1):add(eps):pow(1 / p)
  end
  local loss = distance(anchor, positive):sub(distance(anchor, negative))
    :add(margin):clamp_min(0)
  return apply_reduction(loss, reduction)
end

local function classification_options(value)
  if type(value) == "table" then return value end
  return { reduction = value }
end

local function classification_loss(input, target, values, options, name)
  if not torch.is_tensor(input) or not torch.is_tensor(target) then
    error(name .. " expects input and target tensors", 3)
  end
  if input:dim() ~= 2 then
    error(name .. " with weight/ignore_index/label_smoothing supports 2-D input", 3)
  end
  local classes = input:sizes()[2]
  local count = input:sizes()[1]
  if target:dim() ~= 1 or target:sizes()[1] ~= count then
    error(name .. " target must be a 1-D tensor with one label per row", 3)
  end
  local labels = target:to(torch.int64)
  local ignore = options.ignore_index
  local valid = nil
  if ignore ~= nil then
    if type(ignore) ~= "number" then error(name .. " ignore_index must be a number", 3) end
    valid = labels:ne(ignore)
  end
  local log_probs = values
  local picked = log_probs:gather(2, labels:reshape(count, 1)):reshape(count):neg()
  local weights = nil
  if options.weight ~= nil then
    weights = options.weight
    if not torch.is_tensor(weights) or weights:dim() ~= 1 or
        weights:sizes()[1] ~= classes then
      error(name .. " weight must be a 1-D tensor with one value per class", 3)
    end
    weights = weights:index_select(1, labels)
  end
  local smoothing = options.label_smoothing or 0
  if type(smoothing) ~= "number" or smoothing < 0 or smoothing > 1 then
    error(name .. " label_smoothing must be in [0, 1]", 3)
  end
  if smoothing > 0 then
    local uniform = log_probs:neg():mean(2):reshape(count)
    picked = picked:mul(1 - smoothing):add(uniform:mul(smoothing))
  end
  if weights ~= nil then picked = picked:mul(weights) end
  if valid ~= nil then picked = picked:masked_fill(valid:logical_not(), 0) end
  local reduction = normalize_reduction(options.reduction)
  if reduction == "none" then return picked end
  if reduction == "sum" then return picked:sum() end
  if options.weight ~= nil then
    local denominator = weights
    if valid ~= nil then denominator = denominator:masked_fill(valid:logical_not(), 0) end
    local total = denominator:sum()
    if total:item() == 0 then return picked:sum() end
    return picked:sum():div(total)
  end
  local denominator = count
  if valid ~= nil then denominator = valid:sum():item() end
  if denominator == 0 then return picked:sum() end
  return picked:sum():div(denominator)
end

function F.cross_entropy(input, target, reduction)
  local options = classification_options(reduction)
  if options.weight == nil and options.ignore_index == nil and
      (options.label_smoothing == nil or options.label_smoothing == 0) then
    return torch.cross_entropy(input, target, options.reduction)
  end
  if not torch.is_tensor(input) or input:dim() ~= 2 then
    error("cross_entropy options require 2-D logits", 3)
  end
  return classification_loss(input, target, input:log_softmax(2), options,
    "cross_entropy")
end

function F.nll_loss(input, target, reduction)
  local options = classification_options(reduction)
  if options.weight == nil and options.ignore_index == nil then
    return torch.nll_loss(input, target, options.reduction)
  end
  if not torch.is_tensor(input) or input:dim() ~= 2 then
    error("nll_loss options require 2-D log-probabilities", 3)
  end
  return classification_loss(input, target, input, options, "nll_loss")
end

function F.binary_cross_entropy_with_logits(input, target, reduction)
  reduction = normalize_reduction(reduction)
  return torch.binary_cross_entropy_with_logits(input, target, reduction)
end

function F.binary_cross_entropy(input, target, reduction)
  reduction = normalize_reduction(reduction)
  local epsilon = 1e-12
  local probabilities = input:clamp(epsilon, 1 - epsilon)
  local one_minus_target = target:neg():add(1)
  local one_minus_probability = probabilities:neg():add(1)
  local loss = target:mul(probabilities:log())
    :add(one_minus_target:mul(one_minus_probability:log()))
    :neg()
  return apply_reduction(loss, reduction)
end

-- Dropout --------------------------------------------------------------------

function F.dropout(input, p, training, inplace)
  p = p or 0.5
  if p < 0 or p > 1 then
    error("dropout probability has to be between 0 and 1", 3)
  end
  if not training or p == 0 then
    return input
  end
  if p == 1 then
    if inplace then
      return input:zero_()
    end
    return torch.zeros_like(input)
  end

  local sizes = input:sizes()
  local mask
  if #sizes == 0 then
    mask = torch.rand(1, { dtype = input:dtype() }):ge(1 - p):reshape({})
  else
    mask = torch.rand(sizes, { dtype = input:dtype() }):ge(1 - p)
  end
  local scaled_mask = mask:to(input:dtype()):mul(1 / (1 - p))

  if inplace then
    input:mul_(scaled_mask)
    return input
  end
  return input:mul(scaled_mask)
end

local function channel_dropout_scale(input, p)
  local sizes = input:sizes()
  local shape
  if #sizes == 2 then
    shape = { sizes[1], 1 }
  else
    shape = { sizes[1], sizes[2] }
    for i = 3, #sizes do shape[i] = 1 end
  end
  return torch.rand(shape, { dtype = input:dtype() }):ge(1 - p)
    :to(input:dtype()):mul(1 / (1 - p))
end

local function channel_dropout(input, p, training, inplace, name, min_rank)
  p = p or 0.5
  if type(p) ~= "number" or p < 0 or p > 1 or p ~= p then
    error(name .. " probability has to be between 0 and 1", 3)
  end
  if input:dim() < min_rank then
    error(name .. " received too few dimensions", 3)
  end
  if not training or p == 0 then return input end
  if p == 1 then
    if inplace then return input:zero_() end
    return torch.zeros_like(input)
  end
  local scale = channel_dropout_scale(input, p)
  if inplace then
    input:mul_(scale)
    return input
  end
  return input:mul(scale)
end

function F.dropout1d(input, p, training, inplace)
  return channel_dropout(input, p, training, inplace, "dropout1d", 2)
end

function F.dropout2d(input, p, training, inplace)
  return channel_dropout(input, p, training, inplace, "dropout2d", 3)
end

function F.dropout3d(input, p, training, inplace)
  return channel_dropout(input, p, training, inplace, "dropout3d", 4)
end

local function alpha_dropout(input, p, training, inplace, channelwise, name)
  p = p or 0.5
  if type(p) ~= "number" or p < 0 or p > 1 or p ~= p then
    error(name .. " probability has to be between 0 and 1", 3)
  end
  if not training or p == 0 then return input end
  local alpha_prime = -1.7580993408473766
  local scale = 1.0507009873554805
  if p == 1 then
    local output = torch.full_like(input, alpha_prime * scale)
    if inplace then input:copy_(output); return input end
    return output
  end
  local mask
  if channelwise then
    local sizes = input:sizes()
    local shape
    if #sizes == 2 then
      shape = { sizes[1], 1 }
    else
      shape = { sizes[1], sizes[2] }
      for i = 3, #sizes do shape[i] = 1 end
    end
    mask = torch.rand(shape, { dtype = input:dtype() }):ge(1 - p)
      :to(input:dtype())
  else
    mask = torch.rand(input:sizes(), { dtype = input:dtype() }):ge(1 - p)
      :to(input:dtype())
  end
  local output = input:mul(mask):add(mask:neg():add(1):mul(alpha_prime))
    :mul(scale)
  if inplace then
    input:copy_(output)
    return input
  end
  return output
end

function F.alpha_dropout(input, p, training, inplace)
  return alpha_dropout(input, p, training, inplace, false, "alpha_dropout")
end

function F.feature_alpha_dropout(input, p, training, inplace)
  return alpha_dropout(input, p, training, inplace, true,
    "feature_alpha_dropout")
end

function F.prelu(input, weight)
  if not torch.is_tensor(weight) then
    error("prelu expects a tensor weight", 3)
  end
  local dims = input:dim()
  if dims == 0 then error("prelu expects at least 1 dimension", 3) end
  local channels = input:size(dims == 1 and 1 or 2)
  if weight:numel() ~= 1 and weight:numel() ~= channels then
    error("prelu weight must have one value or one per channel", 3)
  end
  local shape = { 1 }
  if dims > 1 then
    shape[2] = weight:numel()
    for i = 3, dims do shape[i] = 1 end
  end
  local w = weight:reshape(shape)
  return torch.maximum(input, torch.zeros_like(input))
    :add(torch.minimum(input, torch.zeros_like(input)):mul(w))
end

function F.rrelu(input, lower, upper, training, inplace)
  lower = lower or (1 / 8)
  upper = upper or (1 / 3)
  if lower < 0 or upper < lower then
    error("rrelu expects 0 <= lower <= upper", 3)
  end
  local slope
  if training then
    slope = torch.rand(input:sizes(), { dtype = input:dtype() })
      :mul(upper - lower):add(lower)
  else
    slope = torch.full_like(input, (lower + upper) / 2)
  end
  local negative = input:lt(0):to(input:dtype())
  local output = input:mul(negative:mul(slope):add(negative:neg():add(1)))
  if inplace then input:copy_(output); return input end
  return output
end

function F.glu(input, dim)
  dim = dim or -1
  if dim < 0 then dim = input:dim() + dim + 1 end
  local size = input:size(dim)
  if size % 2 ~= 0 then
    error("glu expects an even size along the split dimension", 3)
  end
  local half = size / 2
  local first = input:narrow(dim, 1, half)
  local second = input:narrow(dim, half + 1, half)
  return first:mul(second:sigmoid())
end

function F.rms_norm(input, normalized_shape, weight, eps)
  if not torch.is_tensor(input) then
    error("rms_norm expects a Tensor input", 3)
  end
  local shape
  if type(normalized_shape) == "number" then
    shape = { normalized_shape }
  elseif type(normalized_shape) == "table" and #normalized_shape > 0 then
    shape = normalized_shape
  else
    error("rms_norm expects a number or non-empty shape table", 3)
  end
  local rank = input:dim()
  if rank < #shape then
    error("rms_norm: input has fewer dimensions than normalized_shape", 3)
  end
  for i = 1, #shape do
    local actual = input:size(rank - #shape + i)
    if actual ~= shape[i] then
      error(string.format(
        "rms_norm: input trailing shape mismatch (%d vs %d)", actual,
        shape[i]), 3)
    end
  end
  if weight ~= nil and not torch.is_tensor(weight) then
    error("rms_norm weight must be a Tensor", 3)
  end
  eps = eps or 1e-6
  local squares = input:pow(2)
  for d = rank, rank - #shape + 1, -1 do
    squares = squares:mean(d, true)
  end
  local normalized = input:div(squares:add(eps):sqrt())
  if weight ~= nil then normalized = normalized:mul(weight) end
  return normalized
end

function F.gumbel_softmax(logits, tau, hard, dim)
  tau = tau or 1
  dim = dim or -1
  if tau <= 0 then error("gumbel_softmax tau must be positive", 3) end
  local uniform = torch.rand(logits:sizes(), { dtype = logits:dtype() })
    :clamp_min(1e-20)
  local noise = uniform:log():neg():log():neg()
  local sample = logits:add(noise):div(tau):softmax(dim)
  if hard then
    local index = sample:argmax(dim, true)
    local one_hot = torch.zeros_like(sample)
    one_hot:scatter_(dim, index, torch.ones_like(index):to(sample:dtype()))
    return one_hot
  end
  return sample
end

function F.adaptive_max_pool1d(input, output_size, return_indices)
  if input:dim() ~= 2 and input:dim() ~= 3 then
    error("adaptive_max_pool1d expects CL or NCL input", 3)
  end
  local out = type(output_size) == "table" and output_size[1] or output_size
  if type(out) ~= "number" or out < 1 or out % 1 ~= 0 then
    error("adaptive_max_pool1d output_size must be a positive integer", 3)
  end
  local length = input:size(input:dim())
  if out > length then
    error("adaptive_max_pool1d output_size exceeds the input length", 3)
  end
  local last = input:dim()
  local values, indices = {}, {}
  for i = 1, out do
    local start = math.floor((i - 1) * length / out) + 1
    local finish = math.ceil(i * length / out)
    local segment = input:narrow(last, start, finish - start + 1)
    local value, index = segment:max(last)
    values[i] = value
    if return_indices then
      indices[i] = index:add(start - 1)
    end
  end
  local pooled = torch.stack(values, last)
  if return_indices then
    return pooled, torch.stack(indices, last)
  end
  return pooled
end

local function affine_shape(weight, dims, channel_dim)
  local shape = {}
  for i = 1, dims do shape[i] = 1 end
  if channel_dim ~= nil then
    shape[channel_dim] = weight:numel()
  else
    shape[dims] = weight:numel()
  end
  return weight:reshape(shape)
end

local function moments_over(input, first_dim)
  local mean = input
  for dim = input:dim(), first_dim, -1 do
    mean = mean:mean(dim, true)
  end
  local centered = input:sub(mean)
  local variance = centered
  for dim = input:dim(), first_dim, -1 do
    variance = variance:pow(2):mean(dim, true)
  end
  return mean, variance
end

function F.layer_norm(input, normalized_shape, weight, bias, eps)
  eps = eps or 1e-5
  local shape = normalized_shape
  if type(shape) == "number" then shape = { shape } end
  local first = input:dim() - #shape + 1
  if first < 1 then
    error("layer_norm normalized_shape size exceeds the input rank", 3)
  end
  for index = 1, #shape do
    if input:size(first + index - 1) ~= shape[index] then
      error("layer_norm normalized_shape size mismatch", 3)
    end
  end
  local mean, variance = moments_over(input, first)
  local output = input:sub(mean):div(variance:add(eps):sqrt())
  if weight ~= nil then output = output:mul(weight) end
  if bias ~= nil then output = output:add(bias) end
  return output
end

function F.group_norm(input, num_groups, weight, bias, eps)
  eps = eps or 1e-5
  if input:dim() < 2 then error("group_norm expects at least 2 dimensions", 3) end
  local batch, channels = input:size(1), input:size(2)
  if num_groups < 1 or channels % num_groups ~= 0 then
    error("group_norm expects channels divisible by num_groups", 3)
  end
  local shape = { batch, num_groups, channels / num_groups }
  for i = 3, input:dim() do shape[#shape + 1] = input:size(i) end
  local grouped = input:reshape(shape)
  local mean, variance = moments_over(grouped, 2)
  local output = grouped:sub(mean):div(variance:add(eps):sqrt())
  output = output:reshape(input:sizes())
  if weight ~= nil then output = output:mul(affine_shape(weight, input:dim(), 2)) end
  if bias ~= nil then output = output:add(affine_shape(bias, input:dim(), 2)) end
  return output
end

function F.instance_norm(input, running_mean, running_var, weight, bias,
    use_input_stats, momentum, eps)
  eps = eps or 1e-5
  if input:dim() < 3 then error("instance_norm expects at least 3 dimensions", 3) end
  local mean, variance = moments_over(input, 3)
  local output = input:sub(mean):div(variance:add(eps):sqrt())
  if weight ~= nil then output = output:mul(affine_shape(weight, input:dim(), 2)) end
  if bias ~= nil then output = output:add(affine_shape(bias, input:dim(), 2)) end
  return output
end

function F.batch_norm(input, running_mean, running_var, weight, bias,
    training, momentum, eps)
  eps = eps or 1e-5
  momentum = momentum or 0.1
  if input:dim() < 2 then error("batch_norm expects at least 2 dimensions", 3) end
  training = training ~= false
  local output
  if training or running_mean == nil or running_var == nil then
    local mean = input
    for dim = input:dim(), 3, -1 do mean = mean:mean(dim, true) end
    mean = mean:mean(1, true)
    local centered = input:sub(mean)
    local variance = centered
    for dim = input:dim(), 3, -1 do
      variance = variance:pow(2):mean(dim, true)
    end
    variance = variance:mean(1, true)
    output = centered:div(variance:add(eps):sqrt())
    if running_mean ~= nil then
      local count = input:numel() / input:size(2)
      torch.no_grad(function()
        running_mean:mul_(1 - momentum):add_(mean:reshape(-1):mul(momentum))
        running_var:mul_(1 - momentum):add_(
          variance:reshape(-1):mul(count / math.max(count - 1, 1))
            :mul(momentum))
      end)
    end
  else
    local shape = { 1, input:size(2) }
    for i = 3, input:dim() do shape[i] = 1 end
    local mean = running_mean:reshape(shape)
    local variance = running_var:reshape(shape)
    output = input:sub(mean):div(variance:add(eps):sqrt())
  end
  if weight ~= nil then output = output:mul(affine_shape(weight, input:dim(), 2)) end
  if bias ~= nil then output = output:add(affine_shape(bias, input:dim(), 2)) end
  return output
end

function F.local_response_norm(input, size, alpha, beta, k)
  alpha = alpha or 0.0001
  beta = beta or 0.75
  k = k or 1
  if input:dim() ~= 4 then
    error("local_response_norm expects an NCHW tensor", 3)
  end
  local channels = input:size(2)
  local half = math.floor(size / 2)
  local squared = input:pow(2)
  local accumulated = torch.zeros_like(squared)
  for offset = -half, half do
    local source_start = math.max(1, 1 - offset)
    local source_stop = math.min(channels, channels - offset)
    if source_start <= source_stop then
      local length = source_stop - source_start + 1
      local parts = {}
      local destination_start = source_start + offset
      if destination_start > 1 then
        local shape = input:sizes()
        shape[2] = destination_start - 1
        parts[#parts + 1] = torch.zeros(shape, { dtype = input:dtype() })
      end
      parts[#parts + 1] = squared:narrow(2, source_start, length)
      if destination_start + length - 1 < channels then
        local shape = input:sizes()
        shape[2] = channels - (destination_start + length - 1)
        parts[#parts + 1] = torch.zeros(shape, { dtype = input:dtype() })
      end
      accumulated = accumulated:add(torch.cat(parts, 2))
    end
  end
  local denominator = accumulated:div(size):mul(alpha):add(k):pow(beta)
  return input:div(denominator)
end

function F.softmax2d(input, dim)
  if input:dim() ~= 3 and input:dim() ~= 4 then
    error("softmax2d expects a 3-D or 4-D tensor", 3)
  end
  dim = dim or (input:dim() == 4 and 2 or 1)
  return input:softmax(dim)
end

function F.normalize(input, p, dim, eps)
  p = p or 2
  dim = dim or 1
  eps = eps or 1e-12
  local norm = input:norm(p, dim, true):clamp_min(eps)
  return input:div(norm)
end

function F.one_hot(input, num_classes)
  if not torch.is_tensor(input) then
    error("one_hot expects a tensor of labels", 3)
  end
  if num_classes == nil or num_classes == -1 then
    num_classes = input:max():item() + 1
  end
  local shape = input:sizes()
  local result_shape = {}
  for i = 1, #shape do result_shape[i] = shape[i] end
  result_shape[#result_shape + 1] = num_classes
  local result = torch.zeros(result_shape, { dtype = torch.int64 })
  local flat = result:reshape(-1, num_classes)
  local labels = input:flatten()
  for i = 1, labels:numel() do
    local label = labels:get(i)
    if label < 1 or label > num_classes then
      error("one_hot label out of range", 3)
    end
    flat:set(i, label, 1)
  end
  return result
end

function F.embedding(input, weight, padding_idx, max_norm, norm_type,
    scale_grad_by_freq, sparse)
  if input:dim() ~= 1 and input:dim() ~= 2 then
    error("embedding expects a 1-D or 2-D index tensor", 3)
  end
  if weight:dim() ~= 2 then
    error("embedding expects a 2-D weight matrix", 3)
  end
  local flat = input:reshape(-1)
  if flat:min():item() < 1 or flat:max():item() > weight:size(1) then
    error("embedding index out of range", 3)
  end
  local rows = weight:index_select(1, flat)
  if max_norm ~= nil then
    local norm = rows:norm(norm_type or 2, 2, true)
    local scale = norm:clamp_min(max_norm):div(max_norm):reciprocal()
    rows = rows:mul(scale)
  end
  if padding_idx ~= nil then
    for i = 1, flat:numel() do
      if flat:get(i) == padding_idx then
        rows:select(1, i):zero_()
      end
    end
  end
  local shape = {}
  for i = 1, input:dim() do shape[i] = input:size(i) end
  shape[#shape + 1] = weight:size(2)
  return rows:reshape(shape)
end

function F.embedding_bag(input, weight, offsets, max_norm, norm_type,
    scale_grad_by_freq, mode, sparse, per_sample_weights, include_last_offset,
    padding_idx)
  if input:dim() ~= 1 then
    error("embedding_bag expects a 1-D index tensor", 3)
  end
  mode = mode or "mean"
  if mode ~= "sum" and mode ~= "mean" and mode ~= "max" then
    error("embedding_bag mode must be sum, mean, or max", 3)
  end
  local starts = offsets
  if starts == nil then
    starts = torch.tensor({ 1 }, { dtype = torch.int64 })
  end
  if torch.is_tensor(starts) then starts = starts:totable() end
  local bags = {}
  for bag = 1, #starts do
    local first = starts[bag]
    local last = (starts[bag + 1] or (input:numel() + 1)) - 1
    if first > last then
      bags[bag] = torch.zeros(weight:size(2), { dtype = weight:dtype() })
    else
      local indices = input:narrow(1, first, last - first + 1)
      local rows = F.embedding(indices, weight, padding_idx, max_norm,
        norm_type)
      if mode == "sum" then
        bags[bag] = rows:sum(1)
      elseif mode == "mean" then
        bags[bag] = rows:mean(1)
      else
        bags[bag] = rows:max(1)
      end
    end
  end
  return torch.stack(bags, 1)
end

function F.upsample(input, size, scale_factor, mode, align_corners)
  return F.interpolate(input, {
    size = size,
    scale_factor = scale_factor,
    mode = mode or "nearest",
    align_corners = align_corners,
  })
end

function F.affine_grid(theta, size, align_corners)
  if theta:dim() ~= 3 or theta:size(2) ~= 2 or theta:size(3) ~= 3 then
    error("affine_grid expects an N x 2 x 3 theta", 3)
  end
  if type(size) ~= "table" or #size ~= 4 then
    error("affine_grid expects a 4-D size table", 3)
  end
  local batch, height, width = size[1], size[3], size[4]
  if theta:size(1) ~= batch then
    error("affine_grid theta batch does not match size", 3)
  end
  local torch = require("torch")
  local grid = torch.zeros(batch, height, width, 2,
    { dtype = theta:dtype() })
  for n = 1, batch do
    for h = 1, height do
      local y
      if align_corners then
        y = height > 1 and (2 * (h - 1) / (height - 1) - 1) or 0
      else
        y = (2 * h - 1) / height - 1
      end
      for w = 1, width do
        local x
        if align_corners then
          x = width > 1 and (2 * (w - 1) / (width - 1) - 1) or 0
        else
          x = (2 * w - 1) / width - 1
        end
        local gx = theta:get(n, 1, 1) * x + theta:get(n, 1, 2) * y +
          theta:get(n, 1, 3)
        local gy = theta:get(n, 2, 1) * x + theta:get(n, 2, 2) * y +
          theta:get(n, 2, 3)
        grid:set(n, h, w, 1, gx)
        grid:set(n, h, w, 2, gy)
      end
    end
  end
  return grid
end

local function reflect_coordinate(value, size)
  if size <= 1 then return 0 end
  local span = size - 1
  local doubled = span * 2
  value = math.abs(value) % doubled
  if value > span then value = doubled - value end
  return value
end

function F.grid_sample(input, grid, mode, padding_mode, align_corners)
  if input:dim() ~= 4 or grid:dim() ~= 4 or grid:size(4) ~= 2 then
    error("grid_sample expects NCHW input and N x H x W x 2 grid", 3)
  end
  mode = mode or "bilinear"
  padding_mode = padding_mode or "zeros"
  if mode ~= "bilinear" and mode ~= "nearest" then
    error("grid_sample mode must be bilinear or nearest", 3)
  end
  if padding_mode ~= "zeros" and padding_mode ~= "border" and
      padding_mode ~= "reflection" then
    error("grid_sample padding_mode must be zeros, border, or reflection", 3)
  end
  local sizes = input:sizes()
  local batch, channels, height, width = sizes[1], sizes[2], sizes[3], sizes[4]
  local out_h, out_w = grid:size(2), grid:size(3)
  local torch = require("torch")
  local output = torch.zeros(batch, channels, out_h, out_w,
    { dtype = input:dtype() })
  local function coordinate(value, size)
    if align_corners then
      return (value + 1) / 2 * (size - 1)
    end
    return ((value + 1) * size - 1) / 2
  end
  local function sample(n, c, iy, ix)
    if padding_mode == "border" then
      iy = math.max(0, math.min(height - 1, iy))
      ix = math.max(0, math.min(width - 1, ix))
    elseif padding_mode == "reflection" then
      iy = reflect_coordinate(iy, height)
      ix = reflect_coordinate(ix, width)
    elseif iy < 0 or iy > height - 1 or ix < 0 or ix > width - 1 then
      return 0
    end
    return input:get(n, c, math.floor(iy) + 1, math.floor(ix) + 1)
  end
  for n = 1, batch do
    for h = 1, out_h do
      for w = 1, out_w do
        local gx = coordinate(grid:get(n, h, w, 1), width)
        local gy = coordinate(grid:get(n, h, w, 2), height)
        for c = 1, channels do
          local value
          if mode == "nearest" then
            value = sample(n, c, math.floor(gy + 0.5), math.floor(gx + 0.5))
          else
            local x0, y0 = math.floor(gx), math.floor(gy)
            local x1, y1 = x0 + 1, y0 + 1
            local wx, wy = gx - x0, gy - y0
            local top = sample(n, c, y0, x0) * (1 - wx) +
              sample(n, c, y0, x1) * wx
            local bottom = sample(n, c, y1, x0) * (1 - wx) +
              sample(n, c, y1, x1) * wx
            value = top * (1 - wy) + bottom * wy
          end
          output:set(n, c, h, w, value)
        end
      end
    end
  end
  return output
end

function F.hardshrink(input, lambd)
  lambd = lambd or 0.5
  return torch.where(input:abs():gt(lambd), input, torch.zeros_like(input))
end

function F.softshrink(input, lambd)
  lambd = lambd or 0.5
  local positive = input:sub(lambd)
  local negative = input:add(lambd)
  return torch.where(input:gt(lambd), positive,
    torch.where(input:lt(-lambd), negative, torch.zeros_like(input)))
end

function F.tanhshrink(input)
  return input:sub(input:tanh())
end

function F.unflatten(input, dim, sizes)
  if type(sizes) ~= "table" then
    error("unflatten expects a table of sizes", 3)
  end
  if dim < 0 then dim = input:dim() + dim + 1 end
  if dim < 1 or dim > input:dim() then
    error("unflatten dimension is out of range", 3)
  end
  local shape = {}
  local product = 1
  local inferred = nil
  for i = 1, input:dim() do
    if i == dim then
      for j = 1, #sizes do
        if sizes[j] == -1 then inferred = #shape + 1 end
        shape[#shape + 1] = sizes[j]
        if sizes[j] ~= -1 then product = product * sizes[j] end
      end
    else
      shape[#shape + 1] = input:size(i)
    end
  end
  local target = input:size(dim)
  if inferred ~= nil then
    shape[inferred] = target / product
    if shape[inferred] % 1 ~= 0 then
      error("unflatten cannot infer the size", 3)
    end
  end
  local check = 1
  for i = 1, #shape do check = check * shape[i] end
  if check ~= input:numel() then
    error("unflatten sizes do not match the input", 3)
  end
  return input:reshape(shape)
end

function F.upsample_nearest(input, size, scale_factor)
  return F.interpolate(input, {
    size = size, scale_factor = scale_factor, mode = "nearest",
  })
end

function F.upsample_bilinear(input, size, scale_factor, align_corners)
  return F.interpolate(input, {
    size = size, scale_factor = scale_factor, mode = "bilinear",
    align_corners = align_corners,
  })
end

function F.upsample_bicubic(input, size, scale_factor, align_corners)
  return F.interpolate(input, {
    size = size, scale_factor = scale_factor, mode = "bicubic",
    align_corners = align_corners,
  })
end

function F.upsample_linear1d(input, size, scale_factor, align_corners)
  return F.interpolate(input, {
    size = size, scale_factor = scale_factor, mode = "linear",
    align_corners = align_corners,
  })
end

function F.upsample_trilinear3d(input, size, scale_factor, align_corners)
  return F.interpolate(input, {
    size = size, scale_factor = scale_factor, mode = "trilinear",
    align_corners = align_corners,
  })
end

local function fractional_output_shape(input, output_size, rank)
  local shape = {}
  for i = 1, rank do
    local out_dim = output_size[i]
    if out_dim == nil then
      error("fractional_max_pool expects output_size for every spatial dim", 3)
    end
    shape[i] = out_dim
  end
  return shape
end

function F.fractional_max_pool2d(input, output_size, random_samples)
  if input:dim() ~= 4 then
    error("fractional_max_pool2d expects NCHW input", 3)
  end
  local N, C, H, W = input:sizes()[1], input:sizes()[2], input:sizes()[3],
    input:sizes()[4]
  local out_h, out_w = fractional_output_shape(input, output_size, 2)[1],
    fractional_output_shape(input, output_size, 2)[2]
  if out_h < 1 or out_w < 1 then
    error("fractional_max_pool2d output_size must be positive", 3)
  end
  local samples = random_samples
  if samples == nil then
    samples = torch.rand(N, C, 2)
  else
    if samples:dim() ~= 3 or samples:size(1) ~= N or samples:size(2) ~= C or
        samples:size(3) < 2 then
      error("fractional_max_pool2d random_samples shape mismatch", 3)
    end
  end
  local output = torch.zeros(N, C, out_h, out_w, { dtype = input:dtype() })
  local indices = torch.zeros(N, C, out_h, out_w, { dtype = torch.int64 })
  for n = 1, N do
    for c = 1, C do
      for oh = 1, out_h do
        local cell_h = H / out_h
        local win_h = math.min(H, math.ceil(cell_h))
        local start_h = math.floor((oh - 1 + samples:get(n, c, 1)) * cell_h)
        if start_h + win_h > H then start_h = H - win_h end
        if start_h < 0 then start_h = 0 end
        for ow = 1, out_w do
          local cell_w = W / out_w
          local win_w = math.min(W, math.ceil(cell_w))
          local start_w = math.floor((ow - 1 + samples:get(n, c, 2)) * cell_w)
          if start_w + win_w > W then start_w = W - win_w end
          if start_w < 0 then start_w = 0 end
          local best, best_index = nil, nil
          for i = 0, win_h - 1 do
            for j = 0, win_w - 1 do
              local h = start_h + i + 1
              local w = start_w + j + 1
              local value = input:get(n, c, h, w)
              local index = ((n - 1) * C + (c - 1)) * H * W +
                (h - 1) * W + w
              if best == nil or value > best then
                best = value
                best_index = index
              end
            end
          end
          output:set(n, c, oh, ow, best)
          indices:set(n, c, oh, ow, best_index)
        end
      end
    end
  end
  return output, indices
end

function F.fractional_max_pool3d(input, output_size, random_samples)
  if input:dim() ~= 5 then
    error("fractional_max_pool3d expects NCDHW input", 3)
  end
  local sizes = input:sizes()
  local N, C, D, H, W = sizes[1], sizes[2], sizes[3], sizes[4], sizes[5]
  local shape = fractional_output_shape(input, output_size, 3)
  local out_d, out_h, out_w = shape[1], shape[2], shape[3]
  if out_d < 1 or out_h < 1 or out_w < 1 then
    error("fractional_max_pool3d output_size must be positive", 3)
  end
  local samples = random_samples
  if samples == nil then
    samples = torch.rand(N, C, 3)
  else
    if samples:dim() ~= 3 or samples:size(1) ~= N or samples:size(2) ~= C or
        samples:size(3) < 3 then
      error("fractional_max_pool3d random_samples shape mismatch", 3)
    end
  end
  local output = torch.zeros(N, C, out_d, out_h, out_w,
    { dtype = input:dtype() })
  local indices = torch.zeros(N, C, out_d, out_h, out_w,
    { dtype = torch.int64 })
  for n = 1, N do
    for c = 1, C do
      for od = 1, out_d do
        local cell_d = D / out_d
        local win_d = math.min(D, math.ceil(cell_d))
        local start_d = math.floor((od - 1 + samples:get(n, c, 1)) * cell_d)
        if start_d + win_d > D then start_d = D - win_d end
        if start_d < 0 then start_d = 0 end
        for oh = 1, out_h do
          local cell_h = H / out_h
          local win_h = math.min(H, math.ceil(cell_h))
          local start_h = math.floor((oh - 1 + samples:get(n, c, 2)) * cell_h)
          if start_h + win_h > H then start_h = H - win_h end
          if start_h < 0 then start_h = 0 end
          for ow = 1, out_w do
            local cell_w = W / out_w
            local win_w = math.min(W, math.ceil(cell_w))
            local start_w = math.floor((ow - 1 + samples:get(n, c, 3)) * cell_w)
            if start_w + win_w > W then start_w = W - win_w end
            if start_w < 0 then start_w = 0 end
            local best, best_index = nil, nil
            for i = 0, win_d - 1 do
              for j = 0, win_h - 1 do
                for k = 0, win_w - 1 do
                  local d = start_d + i + 1
                  local h = start_h + j + 1
                  local w = start_w + k + 1
                  local value = input:get(n, c, d, h, w)
                  local index = (((n - 1) * C + (c - 1)) * D + (d - 1)) * H * W
                    + (h - 1) * W + w
                  if best == nil or value > best then
                    best = value
                    best_index = index
                  end
                end
              end
            end
            output:set(n, c, od, oh, ow, best)
            indices:set(n, c, od, oh, ow, best_index)
          end
        end
      end
    end
  end
  return output, indices
end

function F.adaptive_max_pool1d_with_indices(input, output_size)
  return F.adaptive_max_pool1d(input, output_size, true)
end

function F.adaptive_max_pool2d_with_indices(input, output_size)
  return F.adaptive_max_pool2d(input, output_size, true)
end

function F.adaptive_max_pool3d_with_indices(input, output_size)
  return F.adaptive_max_pool3d(input, output_size, true)
end

function F.fractional_max_pool2d_with_indices(input, output_size,
    random_samples)
  return F.fractional_max_pool2d(input, output_size, random_samples)
end

function F.fractional_max_pool3d_with_indices(input, output_size,
    random_samples)
  return F.fractional_max_pool3d(input, output_size, random_samples)
end

function F.relu_(input)
  return F.relu(input, true)
end
function F.relu6_(input)
  return F.relu6(input, true)
end
function F.hardtanh_(input, min_val, max_val)
  return F.hardtanh(input, min_val, max_val, true)
end

function F.leaky_relu_(input, negative_slope)
  return F.leaky_relu(input, negative_slope, true)
end
function F.elu_(input, alpha)
  return F.elu(input, alpha, true)
end
function F.selu_(input)
  return F.selu(input, true)
end
function F.celu_(input, alpha)
  return F.celu(input, alpha, true)
end

function F.silu_(input)
  return F.silu(input, true)
end
function F.hardswish_(input)
  return F.hardswish(input, true)
end
function F.mish_(input)
  return activation_inplace(input, F.mish(input), true)
end
function F.hardsigmoid_(input)
  return F.hardsigmoid(input, true)
end

function F.softplus_(input, beta, threshold)
  return activation_inplace(input, F.softplus(input, beta, threshold), true)
end
function F.softsign_(input)
  return activation_inplace(input, F.softsign(input), true)
end
function F.tanhshrink_(input)
  return activation_inplace(input, F.tanhshrink(input), true)
end
function F.hardshrink_(input, lambd)
  return activation_inplace(input, F.hardshrink(input, lambd), true)
end
function F.softshrink_(input, lambd)
  return activation_inplace(input, F.softshrink(input, lambd), true)
end
function F.threshold_(input, threshold, value)
  return F.threshold(input, threshold, value, true)
end
function F.logsigmoid_(input)
  return activation_inplace(input, F.logsigmoid(input), true)
end

function F.dropout_(input, p, training)
  p = p or 0.5
  if training == nil then training = true end
  return F.dropout(input, p, training, true)
end
function F.dropout1d_(input, p, training)
  p = p or 0.5
  if training == nil then training = true end
  return F.dropout1d(input, p, training, true)
end
function F.dropout2d_(input, p, training)
  p = p or 0.5
  if training == nil then training = true end
  return F.dropout2d(input, p, training, true)
end
function F.dropout3d_(input, p, training)
  p = p or 0.5
  if training == nil then training = true end
  return F.dropout3d(input, p, training, true)
end
function F.alpha_dropout_(input, p, training)
  p = p or 0.5
  if training == nil then training = true end
  return F.alpha_dropout(input, p, training, true)
end

function F.assert_int_or_pair(arg, arg_name, message)
  if type(arg) == "number" then return arg end
  if type(arg) == "table" and #arg == 2 then return arg end
  local name = arg_name or "arg"
  local text = message or "{} must be an int or pair"
  text = string.gsub(text, "{}", name)
  text = string.gsub(text, "{arg_name}", name)
  error(text, 3)
end

function F.linear_cross_entropy(input, linear_weight, target, options)
  options = options or {}
  if type(options) ~= "table" then
    error("linear_cross_entropy options must be a table", 3)
  end
  local logits = F.linear(input, linear_weight, options.linear_bias)
  return F.cross_entropy(logits, target, {
    weight = options.weight,
    reduction = options.reduction,
    ignore_index = options.ignore_index,
    label_smoothing = options.label_smoothing,
  })
end

return F
