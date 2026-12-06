-- Transformer building blocks: encoder/decoder layers, stacks, and the full
-- encoder-decoder model.

local torch = require("torch")
local nn = require("torch.nn")
local F = nn.functional

local function sizes(tensor)
  local parts = {}
  for i = 1, tensor:dim() do
    parts[i] = tostring(tensor:size(i))
  end
  return table.concat(parts, ",")
end

local function assert_shape(tensor, expected, message)
  assert_eq(sizes(tensor), expected, message or "unexpected shape")
end

local function max_abs_diff(a, b)
  return (a - b):abs():max():item()
end

local function bool_mask(rows, columns)
  return torch.zeros(rows, columns, { dtype = torch.bool })
end

local function encoder_layer(overrides)
  local options = { dim_feedforward = 16, dropout = 0 }
  for key, value in pairs(overrides or {}) do
    options[key] = value
  end
  return nn.TransformerEncoderLayer(8, 2, options)
end

local function decoder_layer(overrides)
  local options = { dim_feedforward = 16, dropout = 0 }
  for key, value in pairs(overrides or {}) do
    options[key] = value
  end
  return nn.TransformerDecoderLayer(8, 2, options)
end

test("TransformerEncoderLayer forwards (L, N, E) inputs in both modes", function()
  torch.manual_seed(101)
  local x = torch.randn(5, 3, 8)
  local layer = encoder_layer():eval()
  assert_shape(layer(x), "5,3,8", "post-norm output")
  assert_shape(encoder_layer({ norm_first = true }):eval()(x), "5,3,8",
    "pre-norm output")
end)

test("TransformerEncoderLayer honors batch_first", function()
  torch.manual_seed(102)
  local layer = encoder_layer({ batch_first = true }):eval()
  local output = layer(torch.randn(3, 5, 8))
  assert_shape(output, "3,5,8")
  local pre = encoder_layer({ batch_first = true, norm_first = true }):eval()
  assert_shape(pre(torch.randn(3, 5, 8)), "3,5,8")
end)

test("TransformerEncoderLayer rejects 2-D inputs", function()
  -- The self-attention underneath needs (L, N, E); a single (L, E) sequence
  -- is not accepted rather than silently reinterpreted.
  local layer = encoder_layer():eval()
  assert_error(function()
    layer(torch.randn(5, 8))
  end, "3-D")
end)

test("TransformerEncoderLayer eval mode is deterministic", function()
  torch.manual_seed(104)
  local layer = encoder_layer({ dropout = 0.5 }):eval()
  local x = torch.randn(5, 3, 8)
  assert_true(layer(x):equal(layer(x)), "eval mode must not sample dropout")
end)

test("TransformerEncoderLayer training mode applies dropout", function()
  torch.manual_seed(105)
  local layer = encoder_layer({ dropout = 0.5 }):train()
  local x = torch.randn(5, 3, 8)
  assert_false(layer(x):equal(layer(x)), "training mode should drop units")
  layer:eval()
  assert_true(layer(x):equal(layer(x)))
end)

test("TransformerEncoderLayer post-norm and pre-norm differ", function()
  torch.manual_seed(106)
  local options = { dim_feedforward = 16, dropout = 0 }
  local post = nn.TransformerEncoderLayer(8, 2, options)
  local pre = nn.TransformerEncoderLayer(8, 2, { dim_feedforward = 16,
    dropout = 0, norm_first = true })
  pre:load_state_dict(post:state_dict())
  post:eval()
  pre:eval()
  local x = torch.randn(5, 3, 8)
  assert_true(max_abs_diff(post(x), pre(x)) > 1e-4)
end)

test("TransformerEncoderLayer matches a hand-written post-norm step", function()
  torch.manual_seed(107)
  local layer = nn.TransformerEncoderLayer(4, 2,
    { dim_feedforward = 6, dropout = 0, activation = "gelu" }):eval()
  local x = torch.randn(5, 3, 4)
  local modules = layer._modules

  local expected = x + modules.self_attn(x, x, x, { need_weights = false })
  expected = modules.norm1(expected)
  local ffn = modules.linear2(F.gelu(modules.linear1(expected)))
  expected = modules.norm2(expected + ffn)

  assert_true(max_abs_diff(layer(x), expected) < 1e-5)
end)

test("TransformerEncoderLayer matches a hand-written pre-norm step", function()
  torch.manual_seed(108)
  local layer = nn.TransformerEncoderLayer(4, 2,
    { dim_feedforward = 6, dropout = 0, norm_first = true }):eval()
  local x = torch.randn(5, 3, 4)
  local modules = layer._modules

  local normalized = modules.norm1(x)
  local expected = x + modules.self_attn(normalized, normalized, normalized,
    { need_weights = false })
  local ffn = modules.linear2(F.relu(modules.linear1(modules.norm2(expected))))
  expected = expected + ffn

  assert_true(max_abs_diff(layer(x), expected) < 1e-5)
end)

test("TransformerEncoderLayer exposes PyTorch child names", function()
  local layer = encoder_layer()
  local names = { "self_attn", "linear1", "dropout", "linear2", "norm1",
    "norm2", "dropout1", "dropout2" }
  for _, name in ipairs(names) do
    assert_true(layer._modules[name] ~= nil, "missing child " .. name)
  end
  local state = layer:state_dict()
  assert_true(state["norm1.weight"] ~= nil)
  assert_true(state["self_attn.in_proj_weight"] ~= nil)
  assert_eq(state["linear1.weight"]:size(1), 16)
  assert_eq(state["linear2.weight"]:size(1), 8)
end)

test("TransformerEncoderLayer applies src_key_padding_mask", function()
  torch.manual_seed(109)
  local layer = encoder_layer():eval()
  local x = torch.randn(5, 3, 8)
  local padding = bool_mask(3, 5)
  -- Sample 1 attends to every position, sample 2 hides 4..5, sample 3 hides
  -- 3..5.
  for j = 4, 5 do
    padding[2][j] = true
  end
  for j = 3, 5 do
    padding[3][j] = true
  end

  local layers = layer._modules
  local padded = layer(x, { src_key_padding_mask = padding })
  assert_shape(padded, "5,3,8")
  assert_true(max_abs_diff(padded, layer(x)) > 1e-5,
    "the padding mask should change the output")

  -- The same layer seen through an attention that cannot hide anything must
  -- reproduce the first sample, which has no padded position.
  layers.self_attn.key_padding_mask = nil
  local reference = layer(x, { src_key_padding_mask = bool_mask(3, 5) })
  assert_true(max_abs_diff(padded:narrow(2, 1, 1), reference:narrow(2, 1, 1))
    < 1e-5, "unpadded samples must be unaffected by other samples' padding")
  assert_true(max_abs_diff(padded:narrow(2, 2, 1), reference:narrow(2, 2, 1))
    > 1e-5, "padded samples must hide the padded keys")
end)

test("TransformerEncoderLayer accepts an additive attn mask", function()
  torch.manual_seed(110)
  local layer = encoder_layer():eval()
  local x = torch.randn(5, 3, 8)
  local mask = nn.Transformer.generate_square_subsequent_mask(5)
  local output = layer(x, { src_mask = mask })
  assert_shape(output, "5,3,8")

  -- With a causal mask, position 1 cannot see position 2: changing the second
  -- token leaves the first output untouched.
  local changed = x:clone()
  changed[2] = changed[2] + 1
  local moved = layer(changed, { src_mask = mask })
  assert_true(max_abs_diff(output:narrow(1, 1, 1), moved:narrow(1, 1, 1)) < 1e-6)
  assert_true(max_abs_diff(output:narrow(1, 2, 1), moved:narrow(1, 2, 1)) > 1e-5)
end)

test("TransformerEncoderLayer rejects malformed inputs", function()
  local layer = encoder_layer():eval()
  assert_error(function()
    layer(1)
  end, "src Tensor")
  assert_error(function()
    layer(torch.randn(5, 3, 8), "mask")
  end, "forward options must be a table")
  assert_error(function()
    layer(torch.randn(5, 3, 8), { src_mask = 1 })
  end, "src_mask must be a Tensor")
end)

test("TransformerEncoder builds independent layer copies", function()
  torch.manual_seed(111)
  local source = encoder_layer()
  local encoder = nn.TransformerEncoder(source, 3):eval()
  assert_eq(encoder.num_layers, 3)
  local list = encoder._modules.layers
  assert_eq(#list._module_order, 3)
  -- The first copy starts from the source layer's weights.
  local source_state = source:state_dict()
  local first_state = list:get(1):state_dict()
  for key, value in pairs(source_state) do
    assert_true(first_state[key]:equal(value), "copy differs at " .. key)
  end

  local input = torch.randn(5, 3, 8)
  assert_shape(encoder(input), "5,3,8")

  local weight1 = list:get(1)._modules.linear1._parameters.weight
  local weight2 = list:get(2)._modules.linear1._parameters.weight
  local snapshot = weight2:clone()
  torch.no_grad(function()
    weight1:add_(1)
  end)
  assert_true(weight2:equal(snapshot), "layers must not share parameters")

  encoder:train()
  assert_true(list:get(1).training)
  assert_true(list:get(3).training)
end)

test("TransformerEncoder applies its layers in order", function()
  torch.manual_seed(112)
  local source = encoder_layer()
  local encoder = nn.TransformerEncoder(source, 2):eval()
  local layers = encoder._modules.layers
  local x = torch.randn(5, 3, 8)
  local expected = layers:get(2)(layers:get(1)(x))
  assert_true(max_abs_diff(encoder(x), expected) < 1e-6)
end)

test("TransformerEncoder passes masks to every layer", function()
  torch.manual_seed(113)
  local encoder = nn.TransformerEncoder(encoder_layer(), 2):eval()
  local x = torch.randn(5, 3, 8)
  local mask = nn.Transformer.generate_square_subsequent_mask(5)
  assert_shape(encoder(x, { mask = mask }), "5,3,8")
  local padding = bool_mask(3, 5)
  padding[1][5] = true
  assert_shape(encoder(x, { mask = mask, src_key_padding_mask = padding }),
    "5,3,8")
  assert_error(function()
    encoder(x, { mask = 1 })
  end, "mask must be a Tensor")
end)

test("TransformerEncoder accepts a trailing norm and batch_first layers",
  function()
  torch.manual_seed(114)
  local layer = encoder_layer()
  local norm = nn.LayerNorm(8)
  local encoder = nn.TransformerEncoder(layer, 2, { norm = norm }):eval()
  local x = torch.randn(5, 3, 8)
  local stack = encoder._modules.layers
  local expected = norm(stack:get(2)(stack:get(1)(x)))
  assert_true(max_abs_diff(encoder(x), expected) < 1e-6)
  assert_true(encoder._modules.norm == norm)
  assert_true(encoder:state_dict()["norm.weight"] ~= nil)

  torch.manual_seed(115)
  local batch_encoder = nn.TransformerEncoder(encoder_layer({ batch_first = true }),
    2, { norm = nn.LayerNorm(8) }):eval()
  local b = torch.randn(3, 5, 8)
  local transposed = b:transpose(1, 2):contiguous()
  assert_shape(transposed, "5,3,8")
  assert_shape(batch_encoder(b), "3,5,8")
  assert_shape(batch_encoder(transposed), "5,3,8")
end)

test("TransformerEncoder validates its layer and layer count", function()
  assert_error(function()
    nn.TransformerEncoder(encoder_layer(), 0)
  end, "positive integer")
  assert_error(function()
    nn.TransformerEncoder(encoder_layer(), 1.5)
  end, "positive integer")
  assert_error(function()
    nn.TransformerEncoder(nn.Linear(4, 4), 2)
  end, "TransformerEncoderLayer")
  assert_error(function()
    nn.TransformerEncoder(encoder_layer(), 2, { norm = "norm" })
  end, "Module")
end)

test("TransformerDecoderLayer forwards tgt and memory", function()
  torch.manual_seed(116)
  local layer = decoder_layer():eval()
  local tgt = torch.randn(4, 3, 8)
  local memory = torch.randn(5, 3, 8)
  assert_shape(layer(tgt, memory), "4,3,8", "post-norm output")
  local pre = decoder_layer({ norm_first = true }):eval()
  assert_shape(pre(tgt, memory), "4,3,8", "pre-norm output")
  for _, name in ipairs({ "self_attn", "multihead_attn", "linear1", "dropout",
    "linear2", "norm1", "norm2", "norm3", "dropout1", "dropout2", "dropout3" }) do
    assert_true(layer._modules[name] ~= nil, "missing child " .. name)
  end
end)

test("TransformerDecoderLayer honors batch_first", function()
  torch.manual_seed(117)
  local layer = decoder_layer({ batch_first = true }):eval()
  assert_shape(layer(torch.randn(3, 4, 8), torch.randn(3, 5, 8)), "3,4,8")
end)

test("TransformerDecoderLayer applies the causal mask", function()
  torch.manual_seed(118)
  local layer = decoder_layer():eval()
  local tgt = torch.randn(4, 3, 8)
  local memory = torch.randn(5, 3, 8)
  local mask = nn.Transformer.generate_square_subsequent_mask(4)
  local output = layer(tgt, memory, { tgt_mask = mask })
  local changed = tgt:clone()
  changed[4] = changed[4] + 1
  local moved = layer(changed, memory, { tgt_mask = mask })
  -- Position 1 attends only to itself; position 2 does not see position 4.
  assert_true(max_abs_diff(output:narrow(1, 1, 1), moved:narrow(1, 1, 1)) < 1e-6)
  assert_true(max_abs_diff(output:narrow(1, 2, 1), moved:narrow(1, 2, 1)) < 1e-6)
  assert_true(max_abs_diff(output:narrow(1, 4, 1), moved:narrow(1, 4, 1)) > 1e-5)
end)

test("TransformerDecoderLayer depends on the memory", function()
  torch.manual_seed(119)
  local layer = decoder_layer():eval()
  local tgt = torch.randn(4, 3, 8)
  local memory = torch.randn(5, 3, 8)
  local first = layer(tgt, memory)
  local second = layer(tgt, torch.randn(5, 3, 8))
  assert_true(max_abs_diff(first, second) > 1e-5)

  -- Swapping the memory time steps without changing the set of keys is a
  -- permutation, so attention outputs must stay the same.
  local permutation = torch.tensor({ 5, 1, 2, 3, 4 },
    { dtype = torch.int64 })
  local shuffled = memory:index_select(1, permutation)
  assert_true(max_abs_diff(shuffled, memory) > 1e-5)
  assert_true(max_abs_diff(layer(tgt, shuffled), first) < 1e-5,
    "attention must be permutation invariant over the memory")

  -- A memory-only padding mask hides the padded keys from the cross
  -- attention. Masking every memory position leaves a softmax of all -inf,
  -- whose NaN weights poison the output; PyTorch behaves the same way.
  local padding = bool_mask(3, 5)
  padding[1][5] = true
  local masked = layer(tgt, memory, { memory_key_padding_mask = padding })
  assert_shape(masked, "4,3,8")
  assert_true(max_abs_diff(masked, first) > 1e-5,
    "the memory padding mask should change the output")
  local hidden = layer(tgt, memory,
    { memory_key_padding_mask = torch.ones(3, 5, { dtype = torch.bool }) })
  local hidden_total = hidden:sum():item()
  assert_false(hidden_total == hidden_total,
    "an all-padded memory leaves NaN attention weights")
end)

test("TransformerDecoderLayer rejects malformed inputs", function()
  local layer = decoder_layer():eval()
  assert_error(function()
    layer(torch.randn(4, 3, 8), 1)
  end, "memory Tensor")
  assert_error(function()
    layer(torch.randn(4, 3, 8), torch.randn(5, 3, 8), { memory_mask = true })
  end, "memory_mask must be a Tensor")
end)

test("TransformerDecoder stacks independent layers", function()
  torch.manual_seed(120)
  local source = decoder_layer()
  local decoder = nn.TransformerDecoder(source, 3):eval()
  assert_eq(decoder.num_layers, 3)
  local layers = decoder._modules.layers
  assert_eq(#layers._module_order, 3)
  local tgt = torch.randn(4, 3, 8)
  local memory = torch.randn(5, 3, 8)
  assert_shape(decoder(tgt, memory), "4,3,8")
  local expected = layers:get(1)(tgt, memory)
  expected = layers:get(2)(expected, memory)
  expected = layers:get(3)(expected, memory)
  assert_true(max_abs_diff(decoder(tgt, memory), expected) < 1e-6)

  local weight1 = layers:get(1)._modules.multihead_attn._parameters.in_proj_weight
  local weight2 = layers:get(2)._modules.multihead_attn._parameters.in_proj_weight
  local snapshot = weight2:clone()
  torch.no_grad(function()
    weight1:add_(1)
  end)
  assert_true(weight2:equal(snapshot))
  assert_error(function()
    nn.TransformerDecoder(decoder_layer(), 0)
  end, "positive integer")
end)

test("Transformer stacks the encoder and decoder", function()
  torch.manual_seed(121)
  local model = nn.Transformer({
    d_model = 8,
    nhead = 2,
    num_encoder_layers = 2,
    num_decoder_layers = 3,
    dim_feedforward = 16,
    dropout = 0,
  }):eval()
  assert_eq(model._modules.encoder.num_layers, 2)
  assert_eq(model._modules.decoder.num_layers, 3)
  local src = torch.randn(5, 3, 8)
  local tgt = torch.randn(4, 3, 8)
  local mask = nn.Transformer.generate_square_subsequent_mask(4)
  local output = model(src, tgt, { tgt_mask = mask })
  assert_shape(output, "4,3,8")

  local memory = model._modules.encoder(src)
  local expected = model._modules.decoder(tgt, memory, { tgt_mask = mask })
  assert_true(max_abs_diff(output, expected) < 1e-6)
  assert_true(#model:parameters() > 0)
end)

test("Transformer honors batch_first", function()
  torch.manual_seed(122)
  local model = nn.Transformer({
    d_model = 8,
    nhead = 2,
    num_encoder_layers = 1,
    num_decoder_layers = 1,
    dim_feedforward = 16,
    dropout = 0,
    batch_first = true,
  }):eval()
  assert_true(model.batch_first)
  assert_shape(model(torch.randn(3, 5, 8), torch.randn(3, 4, 8)), "3,4,8")
end)

test("Transformer validates its options", function()
  assert_error(function()
    nn.Transformer({ d_model = 8, nhead = 3 })
  end, "divisible")
  assert_error(function()
    nn.Transformer({ d_model = 8, nhead = 2, num_encoder_layers = 0 })
  end, "positive integer")
  assert_error(function()
    nn.Transformer("model")
  end, "options must be a table")
end)

test("generate_square_subsequent_mask is causal", function()
  local mask = nn.Transformer.generate_square_subsequent_mask(4)
  assert_shape(mask, "4,4")
  assert_true(mask:is_floating_point())
  for i = 1, 4 do
    for j = 1, 4 do
      local value = mask[i][j]:item()
      if j > i then
        assert_eq(value, -math.huge, "above the diagonal")
      else
        assert_eq(value, 0, "on or below the diagonal")
      end
    end
  end
  assert_error(function()
    nn.Transformer.generate_square_subsequent_mask(0)
  end, "positive integer")
end)

test("Transformer activation accepts relu, gelu, and functions", function()
  local relu = nn.TransformerEncoderLayer(8, 2, { activation = "relu" })
  local gelu = nn.TransformerEncoderLayer(8, 2, { activation = "gelu" })
  assert_true(relu.activation == F.relu)
  assert_true(gelu.activation == F.gelu)
  local custom = function(x) return x end
  local layer = nn.TransformerEncoderLayer(8, 2, { activation = custom })
  assert_true(layer.activation == custom)
  assert_error(function()
    nn.TransformerEncoderLayer(8, 2, { activation = "swish" })
  end, 'activation must be "relu" or "gelu"')
  assert_error(function()
    nn.TransformerDecoderLayer(8, 2, { activation = 1 })
  end, "activation")
end)

test("Transformer option defaults match PyTorch", function()
  local layer = nn.TransformerEncoderLayer(8, 2)
  assert_eq(layer.dim_feedforward, 2048)
  assert_near(layer.dropout, 0.1)
  assert_eq(layer.batch_first, false)
  assert_eq(layer.norm_first, false)
  assert_near(layer.layer_norm_eps, 1e-5)
  assert_true(layer.training)

  local model = nn.Transformer()
  assert_eq(model.d_model, 512)
  assert_eq(model.nhead, 8)
  assert_eq(model._modules.encoder.num_layers, 6)
  assert_eq(model._modules.decoder.num_layers, 6)
  local params = model:parameters()
  -- 6 encoder layers of 12 parameters and 6 decoder layers of 18; the stacks
  -- own no parameters of their own.
  assert_eq(#params, 180)
end)

test("Transformer layers validate d_model, nhead, and numeric options",
  function()
  assert_error(function()
    nn.TransformerEncoderLayer(0, 2)
  end, "d_model must be a positive integer")
  assert_error(function()
    nn.TransformerEncoderLayer(8, 3)
  end, "divisible")
  assert_error(function()
    nn.TransformerEncoderLayer(8, 2, { dropout = 1.5 })
  end, "dropout must be in [0, 1]")
  assert_error(function()
    nn.TransformerEncoderLayer(8, 2, { dim_feedforward = 0 })
  end, "dim_feedforward must be a positive integer")
  assert_error(function()
    nn.TransformerEncoderLayer(8, 2, { batch_first = "yes" })
  end, "batch_first must be a boolean")
  assert_error(function()
    nn.TransformerDecoderLayer(8, 2, { norm_first = 1 })
  end, "norm_first must be a boolean")
  assert_error(function()
    nn.TransformerDecoderLayer(8, 2, { layer_norm_eps = -1 })
  end, "layer_norm_eps")
  assert_error(function()
    nn.TransformerDecoderLayer(8, 2, 5)
  end, "options must be a table")
end)

test("Transformer module state_dict round-trips", function()
  torch.manual_seed(123)
  local options = {
    d_model = 4,
    nhead = 2,
    num_encoder_layers = 2,
    num_decoder_layers = 2,
    dim_feedforward = 8,
    dropout = 0,
  }
  local model = nn.Transformer(options):eval()
  local src = torch.randn(3, 2, 4)
  local tgt = torch.randn(2, 2, 4)
  local before = model(src, tgt)

  local copy = nn.Transformer(options):eval()
  assert_false(copy(src, tgt):equal(before))
  copy:load_state_dict(model:state_dict())
  copy:eval()
  assert_true(max_abs_diff(copy(src, tgt), before) < 1e-6)

  local state = model:state_dict()
  assert_true(state["encoder.layers.1.self_attn.in_proj_weight"] ~= nil,
    "encoder layers are named layers.1 ...")
  assert_true(state["decoder.layers.2.linear2.weight"] ~= nil,
    "decoder layers are named layers.1 ...")
  assert_true(state["encoder.layers.2.norm2.weight"] ~= nil)
  assert_true(state["decoder.layers.1.multihead_attn.out_proj.weight"] ~= nil)
end)

test("Transformer layers format themselves", function()
  local layer = nn.TransformerEncoderLayer(8, 2)
  assert_true(tostring(layer):find("TransformerEncoderLayer(d_model=8,", 1, true)
    == 1)
  local decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(8, 2), 2)
  assert_eq(tostring(decoder), "TransformerDecoder(num_layers=2)")
  assert_eq(tostring(nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2), 2)),
    "TransformerEncoder(num_layers=2)")
end)
