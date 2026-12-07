--
-- Attention modules.
--
-- MultiheadAttention follows PyTorch's parameter layout and mask semantics so
-- checkpoints and callers port over directly: (L, N, E) inputs by default,
-- (N, L, E) with batch_first, boolean masks where `true` means "do not
-- attend", and per-head attention weights averaged over heads by default.
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")
local Linear = require("torch.nn.basic").Linear

-- torch.bool dtype id; the Lua surface has no dedicated predicate for it.
local BOOL = 7

local function positive_integer(value)
  return type(value) == "number" and value % 1 == 0 and value >= 1
end

local function boolean_option(options, name, default)
  local value = options[name]
  if value == nil then
    return default
  end
  if type(value) ~= "boolean" then
    error("MultiheadAttention " .. name .. " must be a boolean", 3)
  end
  return value
end

local function as_mask_tensor(value, name)
  if not torch.is_tensor(value) then
    error(name .. " must be a Tensor", 3)
  end
  if value:dtype_id() ~= BOOL and not value:is_floating_point() then
    error(name .. " must be boolean or floating point", 3)
  end
  return value
end

local MultiheadAttention = Module.class("MultiheadAttention")

function MultiheadAttention.new(embed_dim, num_heads, options)
  options = options or {}
  if type(options) ~= "table" then
    error("MultiheadAttention options must be a table", 3)
  end
  if not positive_integer(embed_dim) then
    error("MultiheadAttention embed_dim must be a positive integer", 3)
  end
  if not positive_integer(num_heads) then
    error("MultiheadAttention num_heads must be a positive integer", 3)
  end
  if embed_dim % num_heads ~= 0 then
    error("embed_dim must be divisible by num_heads", 3)
  end
  local kdim = options.kdim or embed_dim
  local vdim = options.vdim or embed_dim
  if not positive_integer(kdim) or not positive_integer(vdim) then
    error("MultiheadAttention kdim and vdim must be positive integers", 3)
  end
  local dropout = options.dropout or 0
  if type(dropout) ~= "number" or dropout ~= dropout or
      dropout < 0 or dropout > 1 then
    error("MultiheadAttention dropout must be in [0, 1]", 3)
  end
  local bias = boolean_option(options, "bias", true)
  local add_bias_kv = boolean_option(options, "add_bias_kv", false)
  local add_zero_attn = boolean_option(options, "add_zero_attn", false)
  local batch_first = boolean_option(options, "batch_first", false)

  local self = setmetatable(Module.new(), MultiheadAttention)
  self.embed_dim = embed_dim
  self.kdim = kdim
  self.vdim = vdim
  self.num_heads = num_heads
  self.head_dim = math.floor(embed_dim / num_heads)
  self.dropout = dropout
  self.batch_first = batch_first
  self.add_zero_attn = add_zero_attn
  self._qkv_same_embed_dim = kdim == embed_dim and vdim == embed_dim

  -- nn.init lives on the torch.nn table; require it lazily so this module can
  -- be required by torch.nn itself without a circular load.
  local nn = require("torch.nn")
  local init = nn.init

  if self._qkv_same_embed_dim then
    self:register_parameter("in_proj_weight",
      torch.zeros(3 * embed_dim, embed_dim))
    init.xavier_uniform_(self._parameters["in_proj_weight"])
  else
    self:register_parameter("q_proj_weight", torch.zeros(embed_dim, embed_dim))
    self:register_parameter("k_proj_weight", torch.zeros(embed_dim, kdim))
    self:register_parameter("v_proj_weight", torch.zeros(embed_dim, vdim))
    init.xavier_uniform_(self._parameters["q_proj_weight"])
    init.xavier_uniform_(self._parameters["k_proj_weight"])
    init.xavier_uniform_(self._parameters["v_proj_weight"])
  end
  if bias then
    self:register_parameter("in_proj_bias", torch.zeros(3 * embed_dim))
    init.zeros_(self._parameters["in_proj_bias"])
  end
  if add_bias_kv then
    self:register_parameter("bias_k", torch.zeros(1, 1, embed_dim))
    self:register_parameter("bias_v", torch.zeros(1, 1, embed_dim))
    init.xavier_normal_(self._parameters["bias_k"])
    init.xavier_normal_(self._parameters["bias_v"])
  end

  local out_proj = Linear(embed_dim, embed_dim, bias)
  init.xavier_uniform_(out_proj._parameters["weight"])
  if bias then
    init.zeros_(out_proj._parameters["bias"])
  end
  self:register_module("out_proj", out_proj)
  self.out_proj = out_proj

  self:_refresh_aliases()
  return self
end

function MultiheadAttention:_refresh_aliases()
  self.in_proj_weight = self._parameters["in_proj_weight"]
  self.q_proj_weight = self._parameters["q_proj_weight"]
  self.k_proj_weight = self._parameters["k_proj_weight"]
  self.v_proj_weight = self._parameters["v_proj_weight"]
  self.in_proj_bias = self._parameters["in_proj_bias"]
  self.bias_k = self._parameters["bias_k"]
  self.bias_v = self._parameters["bias_v"]
end

function MultiheadAttention:format()
  return string.format(
    "MultiheadAttention(embed_dim=%d, num_heads=%d, dropout=%g, batch_first=%s)",
    self.embed_dim, self.num_heads, self.dropout,
    tostring(self.batch_first))
end

-- Project query/key/value to (L, N, E) with the packed or split weights.
local function project(self, query, key, value)
  local bias = self.in_proj_bias
  if self._qkv_same_embed_dim then
    local weight = self.in_proj_weight
    local embed = self.embed_dim
    local q_bias, k_bias, v_bias
    if bias ~= nil then
      q_bias = bias:narrow(1, 1, embed)
      k_bias = bias:narrow(1, embed + 1, embed)
      v_bias = bias:narrow(1, 2 * embed + 1, embed)
    end
    return F.linear(query, weight:narrow(1, 1, embed), q_bias),
      F.linear(key, weight:narrow(1, embed + 1, embed), k_bias),
      F.linear(value, weight:narrow(1, 2 * embed + 1, embed), v_bias)
  end
  local embed = self.embed_dim
  local q_bias, k_bias, v_bias
  if bias ~= nil then
    q_bias = bias:narrow(1, 1, embed)
    k_bias = bias:narrow(1, embed + 1, embed)
    v_bias = bias:narrow(1, 2 * embed + 1, embed)
  end
  return F.linear(query, self.q_proj_weight, q_bias),
    F.linear(key, self.k_proj_weight, k_bias),
    F.linear(value, self.v_proj_weight, v_bias)
end

-- Expand a user attn_mask so its last dimension covers the bias_kv / zero
-- attention columns that were appended to key and value.
local function pad_attn_mask(mask, extras, rows)
  if extras == 0 then
    return mask
  end
  -- Keep the leading slice count: a 3-D mask can have one slice per
  -- batch*head, not just one.  Padding with a leading size of 1 only worked
  -- for the broadcast form and failed for the common (N*H, L, S) shape.
  local leading = mask:dim() == 3 and mask:size(1) or 1
  if mask:dtype_id() == BOOL then
    return torch.cat({
      mask,
      torch.zeros(leading, rows, extras, { dtype = torch.bool }),
    }, 3)
  end
  return torch.cat({
    mask,
    torch.zeros(leading, rows, extras, { dtype = mask:dtype() }),
  }, 3)
end

function MultiheadAttention:forward(query, key, value, options)
  options = options or {}
  if type(options) ~= "table" then
    error("MultiheadAttention forward options must be a table", 2)
  end
  if not torch.is_tensor(query) or not torch.is_tensor(key) or
      not torch.is_tensor(value) then
    error("MultiheadAttention expects query, key and value Tensors", 2)
  end
  if not query:is_floating_point() or not key:is_floating_point() or
      not value:is_floating_point() then
    error("MultiheadAttention expects floating-point Tensors", 2)
  end
  if query:dtype_id() ~= key:dtype_id() or
      query:dtype_id() ~= value:dtype_id() then
    error("MultiheadAttention query, key and value must share a dtype", 2)
  end
  if query:dim() ~= 3 or key:dim() ~= 3 or value:dim() ~= 3 then
    error("MultiheadAttention expects 3-D query, key and value", 2)
  end

  if self.batch_first then
    query, key, value = query:transpose(1, 2), key:transpose(1, 2),
      value:transpose(1, 2)
  end
  local length, batch = query:size(1), query:size(2)
  if key:size(2) ~= batch or value:size(2) ~= batch then
    error("MultiheadAttention batch sizes must match", 2)
  end
  if query:size(3) ~= self.embed_dim then
    error("MultiheadAttention query embedding size must equal embed_dim", 2)
  end
  if key:size(3) ~= self.kdim then
    error("MultiheadAttention key embedding size must equal kdim", 2)
  end
  if value:size(3) ~= self.vdim then
    error("MultiheadAttention value embedding size must equal vdim", 2)
  end

  local original_source = key:size(1)
  local q, k, v = project(self, query, key, value)
  if self.bias_k ~= nil then
    k = torch.cat({ k, self.bias_k:expand(1, batch, self.embed_dim) }, 1)
    v = torch.cat({ v, self.bias_v:expand(1, batch, self.embed_dim) }, 1)
  end
  if self.add_zero_attn then
    k = torch.cat({
      k, torch.zeros(1, batch, self.embed_dim, { dtype = query:dtype() }),
    }, 1)
    v = torch.cat({
      v, torch.zeros(1, batch, self.embed_dim, { dtype = query:dtype() }),
    }, 1)
  end
  local source = k:size(1)
  local extras = source - original_source
  local heads, head_dim = self.num_heads, self.head_dim

  local key_padding_mask = nil
  if options.key_padding_mask ~= nil then
    key_padding_mask = as_mask_tensor(options.key_padding_mask,
      "key_padding_mask")
    if key_padding_mask:dtype_id() ~= BOOL then
      error("MultiheadAttention key_padding_mask must be boolean", 2)
    end
    if key_padding_mask:dim() ~= 2 or key_padding_mask:size(1) ~= batch or
        key_padding_mask:size(2) ~= original_source then
      error(string.format(
        "MultiheadAttention key_padding_mask must have shape [%d, %d]",
        batch, original_source), 2)
    end
    if extras > 0 then
      key_padding_mask = torch.cat({
        key_padding_mask,
        torch.zeros(batch, extras, { dtype = torch.bool }),
      }, 2)
    end
    -- A padding mask blocks whole keys, so its columns are the same for every
    -- query position: they are applied to the scores below once both masks
    -- are known.
    key_padding_mask = key_padding_mask:reshape(batch, 1, 1, source)
      :expand(batch, heads, length, source)
      :reshape(batch * heads, length, source)
  end

  local attention_mask = nil
  if options.attn_mask ~= nil then
    attention_mask = as_mask_tensor(options.attn_mask, "attn_mask")
    local mask_dim = attention_mask:dim()
    if mask_dim ~= 2 and mask_dim ~= 3 then
      error("MultiheadAttention attn_mask must be 2-D or 3-D", 2)
    end
    -- Last two dimensions are always (L, S); a 3-D mask may broadcast over
    -- the leading (N*H) slice or use size 1 there.
    local rows = attention_mask:size(mask_dim - 1)
    local columns = attention_mask:size(mask_dim)
    if rows ~= length or columns ~= original_source then
      error(string.format(
        "MultiheadAttention attn_mask must have shape [%d, %d] or a " ..
        "broadcastable 3-D shape", length, original_source), 2)
    end
    if mask_dim == 2 then
      attention_mask = attention_mask:reshape(1, length, original_source)
    else
      local leading = attention_mask:size(1)
      if leading ~= 1 and leading ~= batch * heads then
        error(string.format(
          "MultiheadAttention 3-D attn_mask must have %d or 1 leading slices",
          batch * heads), 2)
      end
    end
    attention_mask = pad_attn_mask(attention_mask, extras, length)
    if mask_dim == 2 or attention_mask:size(1) == 1 then
      attention_mask = attention_mask:expand(batch * heads, length, source)
    end
  end

  q = q:reshape(length, batch * heads, head_dim):transpose(1, 2)
  k = k:reshape(source, batch * heads, head_dim):transpose(1, 2)
  v = v:reshape(source, batch * heads, head_dim):transpose(1, 2)

  -- Scores are (batch*heads, L, S). PyTorch semantics: a float attn_mask is
  -- added, a bool attn_mask disallows its true positions, and a true
  -- key_padding_mask disallows that key for its batch. Both masks are applied
  -- independently so every combination composes instead of one dropping the
  -- other.
  local scores = q:bmm(k:transpose(2, 3)):mul(1 / math.sqrt(head_dim))
  local blocked = nil
  local has_float_mask = false
  if attention_mask ~= nil then
    if attention_mask:dtype_id() == BOOL then
      blocked = attention_mask
    else
      has_float_mask = true
      scores = scores:add(attention_mask:to(scores:dtype()))
    end
  end
  if key_padding_mask ~= nil then
    if blocked == nil then
      blocked = key_padding_mask
    else
      blocked = blocked:logical_or(key_padding_mask)
    end
  end
  if blocked ~= nil then
    if has_float_mask then
      -- Masked positions may hold finite mask values, whose exponentials would
      -- underflow only by luck; zero them before the softmax normalises.
      if blocked:dtype_id() ~= BOOL then
        error("MultiheadAttention masked positions must be boolean", 2)
      end
      scores = scores:mul(blocked:logical_not():to(scores:dtype()))
      scores = scores:masked_fill(blocked, -math.huge)
    else
      scores = scores:masked_fill(blocked, -math.huge)
    end
  end

  local weights = scores:softmax(3)
  if self.training and self.dropout > 0 then
    weights = F.dropout(weights, self.dropout, true)
  end
  local output = weights:bmm(v)
  output = output:transpose(1, 2):reshape(length, batch, self.embed_dim)
  output = self.out_proj(output)
  if self.batch_first then
    output = output:transpose(1, 2)
  end

  local attn_weights = nil
  local need_weights = options.need_weights
  if need_weights == nil then
    need_weights = true
  end
  if need_weights then
    local average = options.average_attn_weights
    if average == nil then
      average = true
    end
    local per_head = weights:reshape(batch, heads, length, source)
    if average then
      attn_weights = per_head:mean(2)
    else
      attn_weights = per_head
    end
  end
  return output, attn_weights
end

return { MultiheadAttention = MultiheadAttention }
