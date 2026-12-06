--
-- Transformer building blocks.
--
-- The layout follows PyTorch's nn.Transformer: (L, N, E) sequences by default
-- and (N, L, E) with batch_first, pre-norm or post-norm residual ordering, and
-- masks where `true` (boolean) or `-inf` (additive) means "do not attend".
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")
local Linear = require("torch.nn.basic").Linear
local MultiheadAttention = require("torch.nn.attention").MultiheadAttention
local LayerNorm = require("torch.nn.normalization").LayerNorm
local Dropout = require("torch.nn.dropout").Dropout
local ModuleList = require("torch.nn.basic").ModuleList

local ACTIVATIONS = {
  relu = F.relu,
  gelu = F.gelu,
}

local function positive_integer(value)
  return type(value) == "number" and value % 1 == 0 and value >= 1
end

local function boolean_option(options, name, default, owner)
  local value = options[name]
  if value == nil then
    return default
  end
  if type(value) ~= "boolean" then
    error(owner .. " " .. name .. " must be a boolean", 3)
  end
  return value
end

-- Returns a function `f(x)`; strings name a built-in activation, functions are
-- used as given.
local function resolve_activation(activation, owner)
  if type(activation) == "function" then
    return activation
  end
  if type(activation) == "string" then
    local fn = ACTIVATIONS[activation]
    if fn ~= nil then
      return fn
    end
  end
  error(owner .. " activation must be \"relu\" or \"gelu\", got " ..
    tostring(activation), 3)
end

-- Shared constructor argument handling for the encoder and decoder layers.
local function layer_options(d_model, nhead, options, owner)
  options = options or {}
  if type(options) ~= "table" then
    error(owner .. " options must be a table", 3)
  end
  local dim_feedforward = options.dim_feedforward or 2048
  if not positive_integer(dim_feedforward) then
    error(owner .. " dim_feedforward must be a positive integer", 3)
  end
  local dropout = options.dropout or 0.1
  if type(dropout) ~= "number" or dropout ~= dropout or
      dropout < 0 or dropout > 1 then
    error(owner .. " dropout must be in [0, 1]", 3)
  end
  local layer_norm_eps = options.layer_norm_eps or 1e-5
  if type(layer_norm_eps) ~= "number" or layer_norm_eps ~= layer_norm_eps or
      layer_norm_eps < 0 then
    error(owner .. " layer_norm_eps must be a non-negative number", 3)
  end
  return {
    dim_feedforward = dim_feedforward,
    dropout = dropout,
    batch_first = boolean_option(options, "batch_first", false, owner),
    norm_first = boolean_option(options, "norm_first", false, owner),
    layer_norm_eps = layer_norm_eps,
    activation = resolve_activation(options.activation or "relu", owner),
    activation_value = options.activation or "relu",
  }
end

-- A fresh module of the same class, built from the stored constructor args and
-- given the source's parameter values. Every copy owns its own tensors.
local function clone_layer(source)
  local class = getmetatable(source)
  local constructor = source._constructor
  if class == nil or type(class.new) ~= "function" or constructor == nil or
      type(source.forward) ~= "function" then
    error("expected a TransformerEncoderLayer or TransformerDecoderLayer", 3)
  end
  local copy = class.new(constructor[1], constructor[2], constructor[3])
  copy:load_state_dict(source:state_dict())
  copy:train(source.training)
  return copy
end

local function forward_options(options, owner, names)
  options = options or {}
  if type(options) ~= "table" then
    error(owner .. " forward options must be a table", 2)
  end
  local result = {}
  for _, name in ipairs(names) do
    local value = options[name]
    if value ~= nil and not torch.is_tensor(value) then
      error(owner .. " " .. name .. " must be a Tensor", 2)
    end
    result[name] = value
  end
  return result
end

local function attn_options(key_padding_mask, attn_mask)
  return {
    key_padding_mask = key_padding_mask,
    attn_mask = attn_mask,
    need_weights = false,
  }
end

local function self_attention(attn, x, options)
  return (attn(x, x, x, options))
end

local function cross_attention(attn, tgt, memory, options)
  return (attn(tgt, memory, memory, options))
end

-- Clone a layer `num_layers` times, registering the copies as "layers".
local function build_layers(container, layer, num_layers)
  if layer == nil and num_layers == 0 then
    error("num_layers must be at least 1", 3)
  end
  if type(num_layers) ~= "number" or num_layers % 1 ~= 0 or num_layers < 1 then
    error("num_layers must be a positive integer", 3)
  end
  if type(layer) ~= "table" then
    error("expected a TransformerEncoderLayer or TransformerDecoderLayer", 3)
  end
  local members = layer._modules
  if type(members) ~= "table" then
    error("expected a TransformerEncoderLayer or TransformerDecoderLayer", 3)
  end
  local layers = {}
  for index = 1, num_layers do
    local copy
    if index == 1 then
      -- The first layer is copied too, so the caller's module stays unused
      -- and every stack layer is independent of it.
      copy = clone_layer(layer)
    else
      copy = clone_layer(layers[1])
    end
    layers[index] = copy
  end
  -- A ModuleList registers the copies, which keeps the layers in the
  -- container's state_dict under names like `layers.1.linear1.weight`.
  container:register_module("layers", ModuleList(layers))
  container.num_layers = num_layers
  container.training = layer.training
  return layers
end

-- ---------------------------------------------------------------------------
-- TransformerEncoderLayer
-- ---------------------------------------------------------------------------

local TransformerEncoderLayer = Module.class("TransformerEncoderLayer")

function TransformerEncoderLayer.new(d_model, nhead, options)
  local owner = "TransformerEncoderLayer"
  if not positive_integer(d_model) then
    error(owner .. " d_model must be a positive integer", 3)
  end
  local opts = layer_options(d_model, nhead, options, owner)
  local self = setmetatable(Module.new(), TransformerEncoderLayer)
  self.d_model = d_model
  self.nhead = nhead
  self.dim_feedforward = opts.dim_feedforward
  self.dropout = opts.dropout
  self.batch_first = opts.batch_first
  self.norm_first = opts.norm_first
  self.layer_norm_eps = opts.layer_norm_eps
  self.activation = opts.activation
  self._activation_label = type(opts.activation_value) == "string" and
    opts.activation_value or "<function>"
  -- Stored so TransformerEncoder can build independent copies.
  self._constructor = { d_model, nhead, options }

  self:register_module("self_attn", MultiheadAttention(d_model, nhead, {
    dropout = opts.dropout,
    batch_first = opts.batch_first,
  }))
  local ffn = opts.dim_feedforward
  self:register_module("linear1", Linear(d_model, ffn))
  self:register_module("dropout", Dropout(opts.dropout))
  self:register_module("linear2", Linear(ffn, d_model))
  local eps = { eps = opts.layer_norm_eps }
  self:register_module("norm1", LayerNorm(d_model, eps))
  self:register_module("norm2", LayerNorm(d_model, eps))
  self:register_module("dropout1", Dropout(opts.dropout))
  self:register_module("dropout2", Dropout(opts.dropout))
  return self
end

-- Linear -> activation -> dropout -> Linear, as in PyTorch's _ff_block.
function TransformerEncoderLayer:_ff_block(x)
  local modules = self._modules
  return modules.linear2(modules.dropout(self.activation(modules.linear1(x))))
end

function TransformerEncoderLayer:forward(src, options)
  if not torch.is_tensor(src) then
    error("TransformerEncoderLayer expects a src Tensor", 2)
  end
  local opts = forward_options(options, "TransformerEncoderLayer",
    { "src_mask", "src_key_padding_mask" })
  local sa = attn_options(opts.src_key_padding_mask, opts.src_mask)
  local modules = self._modules
  if self.norm_first then
    src = src:add(modules.dropout1(
      self_attention(modules.self_attn, modules.norm1(src), sa)))
    src = src:add(modules.dropout2(self:_ff_block(modules.norm2(src))))
  else
    src = modules.norm1(src:add(
      modules.dropout1(self_attention(modules.self_attn, src, sa))))
    src = modules.norm2(src:add(modules.dropout2(self:_ff_block(src))))
  end
  return src
end

function TransformerEncoderLayer:format()
  return string.format(
    "TransformerEncoderLayer(d_model=%d, nhead=%d, dim_feedforward=%d, " ..
    "dropout=%g, activation=%s, batch_first=%s, norm_first=%s)",
    self.d_model, self.nhead, self.dim_feedforward, self.dropout,
    self._activation_label, tostring(self.batch_first),
    tostring(self.norm_first))
end

-- ---------------------------------------------------------------------------
-- TransformerDecoderLayer
-- ---------------------------------------------------------------------------

local TransformerDecoderLayer = Module.class("TransformerDecoderLayer")

function TransformerDecoderLayer.new(d_model, nhead, options)
  local owner = "TransformerDecoderLayer"
  if not positive_integer(d_model) then
    error(owner .. " d_model must be a positive integer", 3)
  end
  local opts = layer_options(d_model, nhead, options, owner)
  local self = setmetatable(Module.new(), TransformerDecoderLayer)
  self.d_model = d_model
  self.nhead = nhead
  self.dim_feedforward = opts.dim_feedforward
  self.dropout = opts.dropout
  self.batch_first = opts.batch_first
  self.norm_first = opts.norm_first
  self.layer_norm_eps = opts.layer_norm_eps
  self.activation = opts.activation
  self._activation_label = type(opts.activation_value) == "string" and
    opts.activation_value or "<function>"
  self._constructor = { d_model, nhead, options }

  local mha = { dropout = opts.dropout, batch_first = opts.batch_first }
  self:register_module("self_attn", MultiheadAttention(d_model, nhead, mha))
  self:register_module("multihead_attn",
    MultiheadAttention(d_model, nhead, mha))
  local ffn = opts.dim_feedforward
  self:register_module("linear1", Linear(d_model, ffn))
  self:register_module("dropout", Dropout(opts.dropout))
  self:register_module("linear2", Linear(ffn, d_model))
  for index = 1, 3 do
    self:register_module("norm" .. index,
      LayerNorm(d_model, { eps = opts.layer_norm_eps }))
    self:register_module("dropout" .. index, Dropout(opts.dropout))
  end
  return self
end

function TransformerDecoderLayer:_ff_block(x)
  local modules = self._modules
  return modules.linear2(modules.dropout(self.activation(modules.linear1(x))))
end

function TransformerDecoderLayer:forward(tgt, memory, options)
  if not torch.is_tensor(tgt) then
    error("TransformerDecoderLayer expects a tgt Tensor", 2)
  end
  if not torch.is_tensor(memory) then
    error("TransformerDecoderLayer expects a memory Tensor", 2)
  end
  local opts = forward_options(options, "TransformerDecoderLayer", {
    "tgt_mask", "memory_mask", "tgt_key_padding_mask",
    "memory_key_padding_mask",
  })
  local sa = attn_options(opts.tgt_key_padding_mask, opts.tgt_mask)
  local mha = attn_options(opts.memory_key_padding_mask, opts.memory_mask)
  local modules = self._modules

  if self.norm_first then
    tgt = tgt:add(modules.dropout1(
      self_attention(modules.self_attn, modules.norm1(tgt), sa)))
    tgt = tgt:add(modules.dropout2(
      cross_attention(modules.multihead_attn, modules.norm2(tgt), memory, mha)))
    tgt = tgt:add(modules.dropout3(self:_ff_block(modules.norm3(tgt))))
  else
    tgt = modules.norm1(tgt:add(
      modules.dropout1(self_attention(modules.self_attn, tgt, sa))))
    tgt = modules.norm2(tgt:add(modules.dropout2(
      cross_attention(modules.multihead_attn, tgt, memory, mha))))
    tgt = modules.norm3(tgt:add(modules.dropout3(self:_ff_block(tgt))))
  end
  return tgt
end

function TransformerDecoderLayer:format()
  return string.format(
    "TransformerDecoderLayer(d_model=%d, nhead=%d, dim_feedforward=%d, " ..
    "dropout=%g, activation=%s, batch_first=%s, norm_first=%s)",
    self.d_model, self.nhead, self.dim_feedforward, self.dropout,
    self._activation_label, tostring(self.batch_first),
    tostring(self.norm_first))
end

-- ---------------------------------------------------------------------------
-- shared attention plumbing
-- ---------------------------------------------------------------------------

-- Batch-first inputs are transposed to (L, N, E) only when the attention
-- module itself expects that layout; regular inputs pass through untouched so
-- views and graphs are shared with the caller.
local function is_batch_first_layer(layer)
  return layer._modules.self_attn.batch_first
end

local function with_sequence_layout(layer, tensor, fn)
  if is_batch_first_layer(layer) then
    return fn(tensor)
  end
  return fn(tensor:transpose(1, 2)):transpose(1, 2)
end

-- ---------------------------------------------------------------------------
-- TransformerEncoder
-- ---------------------------------------------------------------------------

local TransformerEncoder = Module.class("TransformerEncoder")

function TransformerEncoder.new(encoder_layer, num_layers, options)
  options = options or {}
  if type(options) ~= "table" then
    error("TransformerEncoder options must be a table", 3)
  end
  local self = setmetatable(Module.new(), TransformerEncoder)
  local layers = build_layers(self, encoder_layer, num_layers)
  if options.norm ~= nil then
    self:register_module("norm", options.norm)
  end
  self.layers = layers
  self:train(self.training)
  return self
end

function TransformerEncoder:forward(src, options)
  if not torch.is_tensor(src) then
    error("TransformerEncoder expects a src Tensor", 2)
  end
  local opts = forward_options(options, "TransformerEncoder",
    { "mask", "src_key_padding_mask" })
  local layers = self.layers
  for index = 1, self.num_layers do
    src = layers[index](src, {
      src_mask = opts.mask,
      src_key_padding_mask = opts.src_key_padding_mask,
    })
  end
  if self._modules.norm ~= nil then
    src = with_sequence_layout(self.layers[1], src, self._modules.norm)
  end
  return src
end

function TransformerEncoder:format()
  return string.format("TransformerEncoder(num_layers=%d)", self.num_layers)
end

-- ---------------------------------------------------------------------------
-- TransformerDecoder
-- ---------------------------------------------------------------------------

local TransformerDecoder = Module.class("TransformerDecoder")

function TransformerDecoder.new(decoder_layer, num_layers, options)
  options = options or {}
  if type(options) ~= "table" then
    error("TransformerDecoder options must be a table", 3)
  end
  local self = setmetatable(Module.new(), TransformerDecoder)
  local layers = build_layers(self, decoder_layer, num_layers)
  if options.norm ~= nil then
    self:register_module("norm", options.norm)
  end
  self.layers = layers
  self:train(self.training)
  return self
end

function TransformerDecoder:forward(tgt, memory, options)
  if not torch.is_tensor(tgt) then
    error("TransformerDecoder expects a tgt Tensor", 2)
  end
  if not torch.is_tensor(memory) then
    error("TransformerDecoder expects a memory Tensor", 2)
  end
  local opts = forward_options(options, "TransformerDecoder", {
    "tgt_mask", "memory_mask", "tgt_key_padding_mask",
    "memory_key_padding_mask",
  })
  local layers = self.layers
  for index = 1, self.num_layers do
    tgt = layers[index](tgt, memory, {
      tgt_mask = opts.tgt_mask,
      memory_mask = opts.memory_mask,
      tgt_key_padding_mask = opts.tgt_key_padding_mask,
      memory_key_padding_mask = opts.memory_key_padding_mask,
    })
  end
  if self._modules.norm ~= nil then
    tgt = with_sequence_layout(self.layers[1], tgt, self._modules.norm)
  end
  return tgt
end

function TransformerDecoder:format()
  return string.format("TransformerDecoder(num_layers=%d)", self.num_layers)
end

-- ---------------------------------------------------------------------------
-- Transformer
-- ---------------------------------------------------------------------------

local Transformer = Module.class("Transformer")

function Transformer.new(options)
  options = options or {}
  if type(options) ~= "table" then
    error("Transformer options must be a table", 3)
  end
  local d_model = options.d_model or 512
  local nhead = options.nhead or 8
  local num_encoder_layers = options.num_encoder_layers or 6
  local num_decoder_layers = options.num_decoder_layers or 6
  local layer_options_for = {
    dim_feedforward = options.dim_feedforward or 2048,
    dropout = options.dropout or 0.1,
    activation = options.activation or "relu",
    batch_first = boolean_option(options, "batch_first", false, "Transformer"),
    norm_first = boolean_option(options, "norm_first", false, "Transformer"),
    layer_norm_eps = options.layer_norm_eps or 1e-5,
  }
  local self = setmetatable(Module.new(), Transformer)
  self.d_model = d_model
  self.nhead = nhead
  self.batch_first = layer_options_for.batch_first

  self:register_module("encoder", TransformerEncoder(
    TransformerEncoderLayer(d_model, nhead, layer_options_for),
    num_encoder_layers))
  self:register_module("decoder", TransformerDecoder(
    TransformerDecoderLayer(d_model, nhead, layer_options_for),
    num_decoder_layers))
  return self
end

function Transformer:forward(src, tgt, options)
  if not torch.is_tensor(src) then
    error("Transformer expects a src Tensor", 2)
  end
  if not torch.is_tensor(tgt) then
    error("Transformer expects a tgt Tensor", 2)
  end
  local opts = forward_options(options, "Transformer", {
    "src_mask", "tgt_mask", "memory_mask", "src_key_padding_mask",
    "tgt_key_padding_mask", "memory_key_padding_mask",
  })
  local memory = self._modules.encoder(src, {
    mask = opts.src_mask,
    src_key_padding_mask = opts.src_key_padding_mask,
  })
  return self._modules.decoder(tgt, memory, {
    tgt_mask = opts.tgt_mask,
    memory_mask = opts.memory_mask,
    tgt_key_padding_mask = opts.tgt_key_padding_mask,
    memory_key_padding_mask = opts.memory_key_padding_mask,
  })
end

-- Additive (sz, sz) causal mask: 0 on and below the diagonal, -inf above, so
-- position i may attend to positions j <= i.
function Transformer.generate_square_subsequent_mask(sz, dtype)
  if not positive_integer(sz) then
    error("Transformer.generate_square_subsequent_mask expects a positive " ..
      "integer size", 2)
  end
  local rows = torch.arange(1, sz + 1, { dtype = torch.int64 }):reshape(sz, 1)
  local columns = torch.arange(1, sz + 1, { dtype = torch.int64 })
    :reshape(1, sz)
  local mask = torch.zeros(sz, sz, { dtype = dtype or torch.get_default_dtype() })
  return mask:masked_fill(columns:gt(rows), -math.huge)
end

function Transformer:format()
  return string.format(
    "Transformer(d_model=%d, nhead=%d, encoder_layers=%d, " ..
    "decoder_layers=%d, batch_first=%s)",
    self.d_model, self.nhead, self._modules.encoder.num_layers,
    self._modules.decoder.num_layers, tostring(self.batch_first))
end

return {
  TransformerEncoderLayer = TransformerEncoderLayer,
  TransformerEncoder = TransformerEncoder,
  TransformerDecoderLayer = TransformerDecoderLayer,
  TransformerDecoder = TransformerDecoder,
  Transformer = Transformer,
}
