-- GRU, PReLU, GLU, RMSNorm, InstanceNorm1d/3d, parameter containers,
-- Embedding padding_idx and the newer nn.init helpers.

local torch = require("torch")
local nn = require("torch.nn")

local function flat(tensor)
  local parts = {}
  for i, value in ipairs(tensor:flatten():totable()) do
    parts[i] = value
  end
  return parts
end

local function count(t)
  local n = 0
  for _ in pairs(t) do n = n + 1 end
  return n
end

local function names(module)
  local list = {}
  for name in pairs(module:named_parameters()) do list[#list + 1] = name end
  table.sort(list)
  return list
end

local function to_double(module)
  for name, value in pairs(module._parameters) do
    module._parameters[name] = value:to(torch.float64)
  end
  module:_refresh_aliases()
end

-- Embedding padding_idx -------------------------------------------------------

test("Embedding zeroes the padding row and its gradient", function()
  local embedding = nn.Embedding(5, 3, { padding_idx = 2 })
  assert_eq(flat(embedding.weight:select(1, 2)), { 0, 0, 0 })
  local indices = torch.tensor({ { 1, 2 }, { 2, 5 } }, { dtype = torch.int64 })
  local output = embedding(indices)
  assert_shape(output, { 2, 2, 3 })
  assert_eq(flat(output:select(1, 1):select(1, 2)), { 0, 0, 0 })
  assert_eq(flat(output:select(1, 2):select(1, 1)), { 0, 0, 0 })
  assert_near(flat(output:select(1, 1):select(1, 1)),
    flat(embedding.weight:select(1, 1)))
  local loss = output:sum()
  loss:backward()
  assert_eq(flat(embedding.weight:grad():select(1, 2)), { 0, 0, 0 })
  assert_eq(flat(embedding.weight:grad():select(1, 1)), { 1, 1, 1 })
end)

test("Embedding accepts negative and bare padding_idx", function()
  local negative = nn.Embedding(4, 2, { padding_idx = -1 })
  assert_eq(negative.padding_idx, 4)
  assert_eq(flat(negative.weight:select(1, 4)), { 0, 0 })
  local bare = nn.Embedding(4, 2, 3)
  assert_eq(bare.padding_idx, 3)
  assert_eq(flat(bare.weight:select(1, 3)), { 0, 0 })
  local flat_output = negative(torch.tensor({ 1, 4 }, { dtype = torch.int64 }))
  assert_shape(flat_output, { 2, 2 })
  assert_eq(flat(flat_output:select(1, 2)), { 0, 0 })
end)

test("Embedding validates padding_idx", function()
  assert_error(function() nn.Embedding(4, 2, { padding_idx = 5 }) end,
    "out of range")
  assert_error(function() nn.Embedding(4, 2, { padding_idx = 0 }) end,
    "out of range")
  assert_error(function() nn.Embedding(4, 2, { padding_idx = -5 }) end,
    "out of range")
  assert_error(function() nn.Embedding(4, 2, { padding_idx = 1.5 }) end,
    "integer")
end)

-- GRU -------------------------------------------------------------------------

test("GRU follows PyTorch gate equations", function()
  local input = torch.tensor({
    { { 0.1, -0.2, 0.3 }, { -0.4, 0.5, 0.6 } },
    { { 0.7, 0.8, -0.9 }, { 0.2, 0.1, -0.3 } },
    { { -0.5, 0.4, 0.2 }, { 0.3, -0.6, 0.1 } },
    { { 0.9, -0.1, 0.5 }, { -0.2, 0.3, 0.4 } },
    { { 0.1, 0.2, 0.3 }, { 0.4, 0.5, 0.6 } },
  }, { dtype = torch.float64 })
  local gru = nn.GRU(3, 4)
  to_double(gru)
  local output, hidden = gru(input)
  assert_shape(output, { 5, 2, 4 })
  assert_shape(hidden, { 1, 2, 4 })

  local hidden_size = 4
  local weight_ih = gru._parameters.weight_ih_l0
  local weight_hh = gru._parameters.weight_hh_l0
  local bias_ih = gru._parameters.bias_ih_l0
  local bias_hh = gru._parameters.bias_hh_l0
  local h = torch.zeros(2, hidden_size, { dtype = torch.float64 })
  for t = 1, 5 do
    local x = input:select(1, t)
    local input_part = x:matmul(weight_ih:t()):add(bias_ih)
    local hidden_part = h:matmul(weight_hh:t()):add(bias_hh)
    local function slice(gate)
      local offset = (gate - 1) * hidden_size
      return input_part:narrow(2, offset + 1, hidden_size),
        hidden_part:narrow(2, offset + 1, hidden_size)
    end
    local reset_input, reset_hidden = slice(1)
    local update_input, update_hidden = slice(2)
    local new_input, new_hidden = slice(3)
    local reset = reset_input:add(reset_hidden):sigmoid()
    local update = update_input:add(update_hidden):sigmoid()
    local candidate = new_input:add(reset:mul(new_hidden)):tanh()
    h = candidate:mul(update:neg():add(1)):add(update:mul(h))
  end
  assert_near(flat(output:select(1, 5):select(1, 1)), flat(h:select(1, 1)), 1e-9)
  assert_near(flat(hidden:select(1, 1):select(1, 1)), flat(h:select(1, 1)), 1e-9)
end)

test("GRU supports layers, directions, batch_first and dropout", function()
  local gru = nn.GRU(3, 2, {
    num_layers = 2, bidirectional = true, batch_first = true, dropout = 0.1,
  })
  assert_eq(gru.num_layers, 2)
  local expected = {}
  for _, suffix in ipairs({ "l0", "l0_reverse", "l1", "l1_reverse" }) do
    expected[#expected + 1] = "bias_hh_" .. suffix
    expected[#expected + 1] = "bias_ih_" .. suffix
    expected[#expected + 1] = "weight_hh_" .. suffix
    expected[#expected + 1] = "weight_ih_" .. suffix
  end
  table.sort(expected)
  assert_eq(names(gru), expected)
  local state = {}
  for key in pairs(gru:state_dict()) do state[#state + 1] = key end
  table.sort(state)
  assert_eq(state, expected)

  local input = torch.randn(4, 5, 3, { requires_grad = true })
  local output, hidden = gru(input)
  assert_shape(output, { 4, 5, 4 })
  assert_shape(hidden, { 4, 4, 2 })
  local loss = output:sum()
  loss:backward()
  assert_shape(input:grad(), { 4, 5, 3 })
  assert_shape(gru._parameters.weight_ih_l1_reverse:grad(), { 6, 4 })
  assert_shape(gru._parameters.weight_ih_l0:grad(), { 6, 3 })

  -- Unbatched input: sequence first when batch_first is true.
  local single = gru(torch.randn(5, 3))
  assert_shape(single, { 1, 4 })

  local without_bias = nn.GRU(3, 4, { bias = false })
  assert_true(without_bias._parameters.bias_ih_l0 == nil)
  assert_eq(names(without_bias),
    { "weight_hh_l0", "weight_ih_l0" })
  assert_true(tostring(gru):find("GRU(3 -> 2", 1, true) ~= nil)
end)

test("GRU validates its arguments", function()
  assert_error(function() nn.GRU(0, 2) end, "positive")
  assert_error(function() nn.GRU(2, 2, { num_layers = 0 }) end, "num_layers")
end)

-- RMSNorm ---------------------------------------------------------------------

test("RMSNorm divides by the root mean square", function()
  local rms = nn.RMSNorm({ 3 })
  local input = torch.tensor({ { 1, 3, 5 } }, { dtype = torch.float64 })
  local output = rms(input)
  local den = math.sqrt((1 + 9 + 25) / 3 + 1e-6)
  assert_near(flat(output), { 1 / den, 3 / den, 5 / den }, 1e-6)
  -- No mean subtraction: the output keeps the sign of the input.
  assert_true(output:get(1, 1) > 0)
  assert_eq(flat(rms.weight), { 1, 1, 1 })
  assert_eq(tostring(rms), "RMSNorm(3)")

  local multi = nn.RMSNorm({ 2, 2 }, { eps = 1e-9 })
  local shaped = torch.tensor({ { { 3, 4 }, { 0, 0 } } }, { dtype = torch.float64 })
  local scaled = multi(shaped)
  local expected_den = math.sqrt((9 + 16) / 4 + 1e-9)
  assert_near(flat(scaled), { 3 / expected_den, 4 / expected_den, 0, 0 }, 1e-6)
end)

test("RMSNorm supports affine weights and gradients", function()
  -- The affine weight starts at ones; overwrite it without touching the graph.
  local rms = nn.RMSNorm(2)
  torch.no_grad(function()
    rms.weight:copy_(torch.tensor({ 2, 3 }, { dtype = torch.float64 }))
  end)
  local input = torch.tensor({ { 1, 1 } }, { dtype = torch.float64,
    requires_grad = true })
  local output = rms(input)
  local den = math.sqrt(1 + 1e-6)
  assert_near(flat(output), { 2 / den, 3 / den }, 1e-9)
  local loss = output:sum()
  loss:backward()
  assert_shape(input:grad(), { 1, 2 })
  local weight_grad = flat(rms.weight:grad())
  assert_near({ weight_grad[1] * den, weight_grad[2] * den }, { 1, 1 }, 1e-6)

  local plain = nn.RMSNorm(2, { elementwise_affine = false })
  assert_eq(count(plain:parameters()), 0)
  assert_true(plain.weight == nil)
end)

test("RMSNorm validates shapes", function()
  assert_error(function() nn.RMSNorm({}) end, "shape")
  assert_error(function() nn.RMSNorm("3") end, "shape")
  assert_error(function() nn.RMSNorm({ 0 }) end, "shape")
  local rms = nn.RMSNorm({ 2, 3 })
  assert_error(function() rms(torch.ones(2, 4)) end, "RMSNorm: input trailing")
  assert_error(function() rms(torch.ones(3)) end, "RMSNorm: input has fewer")
end)

-- InstanceNorm ----------------------------------------------------------------

test("InstanceNorm1d normalizes each sample and channel", function()
  local input = torch.tensor({ { { 1, 2, 3 }, { 5, 5, 5 } } },
    { dtype = torch.float64 })
  local output = nn.InstanceNorm1d(2)(input)
  assert_shape(output, { 1, 2, 3 })
  -- Channel 1 is {1, 2, 3}: variance 2/3, so the outputs are (+-1)/den.
  local den = math.sqrt(2 / 3 + 1e-5)
  assert_near(flat(output:select(2, 1)),
    { -1 / den, 0, 1 / den }, 1e-6)
  assert_near(flat(output:select(2, 2)), { 0, 0, 0 }, 1e-6)
  -- Unbatched NCL input.
  local single = nn.InstanceNorm1d(2)(torch.tensor({ { 1, 2, 3 }, { 5, 5, 5 } },
    { dtype = torch.float64 }))
  assert_shape(single, { 2, 3 })
end)

test("InstanceNorm3d normalizes each sample and channel", function()
  local values = {}
  for i = 1, 8 do values[i] = i end
  local input = torch.tensor({ { values } }, { dtype = torch.float64 })
  input = input:reshape(1, 1, 2, 2, 2)
  local output = nn.InstanceNorm3d(1)(input)
  assert_shape(output, { 1, 1, 2, 2, 2 })
  assert_near(output:mean():item(), 0, 1e-9)
  -- Values 1..8 have mean 4.5 and variance 5.25, so the second moment of the
  -- normalized output is var / (var + eps).
  assert_near(output:pow(2):mean():item(), 5.25 / (5.25 + 1e-5), 1e-6)
end)

test("InstanceNorm affine, state_dict and errors", function()
  local layer = nn.InstanceNorm1d(2, { affine = true })
  assert_eq(#names(layer), 2)
  assert_shape(layer.weight, { 2 })
  local state = layer:state_dict()
  assert_true(state.bias ~= nil and state.weight ~= nil)
  assert_true(tostring(layer):find("affine=true", 1, true) ~= nil)
  assert_error(function() nn.InstanceNorm3d(2)(torch.zeros(2, 2, 2)) end,
    "InstanceNorm3d expects")
  assert_error(function() nn.InstanceNorm1d(2)(torch.zeros(1, 3, 2)) end,
    "expected 2 channels")
  assert_error(function() nn.InstanceNorm1d(0) end, "positive integer")
end)

-- PReLU -----------------------------------------------------------------------

test("PReLU scales negative inputs by its learned slope", function()
  local prelu = nn.PReLU()
  assert_near(flat(prelu.weight), { 0.25 })
  local input = torch.tensor({ -1, 2 }, { dtype = torch.float64,
    requires_grad = true })
  local output = prelu(input)
  assert_near(flat(output), { -0.25, 2 })
  local loss = output:sum()
  loss:backward()
  assert_near(flat(input:grad()), { 0.25, 1 })
  assert_near(flat(prelu.weight:grad()), { -1 })
  assert_near(flat(nn.PReLU(1, 0.5).weight), { 0.5 })
end)

test("PReLU applies per-channel slopes", function()
  local prelu = nn.PReLU(3, 0.1)
  local input = torch.tensor({
    { { -1, 1 }, { -2, 3 }, { 4, -5 } },
  }, { dtype = torch.float64 })
  local output = prelu(input)
  assert_near(flat(output), { -0.1, 1, -0.2, 3, 4, -0.5 })
  local loss = output:sum()
  loss:backward()
  assert_near(flat(prelu.weight:grad()), { -1, -2, -5 })
end)

test("PReLU validates its arguments", function()
  assert_error(function() nn.PReLU(0) end, "positive integer")
  assert_error(function() nn.PReLU(1.5) end, "positive integer")
  local prelu = nn.PReLU(3)
  assert_error(function() prelu(torch.zeros(1, 2, 2)) end, "channel dim")
end)

-- GLU -------------------------------------------------------------------------

test("GLU multiplies the first half by sigmoid of the second", function()
  -- GLU() splits the last axis, GLU(2) the axis of length 6 in `wide`.
  local input = torch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } },
    { dtype = torch.float64 })
  local output = nn.GLU()(input)
  assert_shape(output, { 3, 1 })
  local expected = {
    1 * torch.sigmoid(torch.tensor(2.0)):item(),
    3 * torch.sigmoid(torch.tensor(4.0)):item(),
    5 * torch.sigmoid(torch.tensor(6.0)):item(),
  }
  assert_near(flat(output), expected, 1e-6)

  local wide = torch.tensor({ { 1, 2, 3, 4, 5, 6 } },
    { dtype = torch.float64 })
  local wide_expected = {
    1 * torch.sigmoid(torch.tensor(4.0)):item(),
    2 * torch.sigmoid(torch.tensor(5.0)):item(),
    3 * torch.sigmoid(torch.tensor(6.0)):item(),
  }
  assert_near(flat(nn.GLU()(wide)), wide_expected, 1e-6)

  -- The same value is reachable by naming the split axis explicitly, and
  -- negative dims count from the end.
  local explicit = nn.GLU(2)(wide)
  assert_near(flat(explicit), wide_expected, 1e-6)
  local negative = nn.GLU(-1)(wide)
  assert_near(flat(negative), wide_expected, 1e-6)
  assert_eq(tostring(nn.GLU()), "GLU(dim=-1)")
end)

test("GLU validates the split dimension", function()
  assert_error(function() nn.GLU()(torch.zeros(1, 3)) end, "even")
  assert_error(function() nn.GLU(3)(torch.zeros(1, 4)) end, "out of range")
  assert_error(function() nn.GLU(0)(torch.zeros(1, 4)) end, "out of range")
end)

-- Parameter containers ---------------------------------------------------------

test("ParameterList exposes parameters recursively", function()
  local list = nn.ParameterList({ torch.randn(2, 3), torch.randn(4) })
  assert_eq(list:size(), 2)
  assert_shape(list:get(1), { 2, 3 })
  assert_shape(list:get(-1), { 4 })
  assert_eq(count(list:parameters()), 2)
  assert_eq(names(list), { "1.1", "1.2" })
  assert_shape(list:state_dict()["1.2"], { 4 })
  list:append(torch.randn(5))
  assert_eq(list:size(), 3)
  assert_shape(list:get(3), { 5 })
  assert_eq(count(list:parameters()), 3)
  assert_eq(count(list:items()), 3)
  assert_true(tostring(list):find("ParameterList(3", 1, true) ~= nil)

  local wrapped = nn.Sequential(nn.Linear(3, 4), list)
  assert_eq(count(wrapped:parameters()), 5)
  local state = wrapped:state_dict()
  assert_true(state["2.1.1"] ~= nil)
  assert_true(state["2.1.3"] ~= nil)
end)

test("ParameterList validates its arguments", function()
  assert_error(function() nn.ParameterList({ torch.randn(2), 3 }) end,
    "expected a Tensor")
  local list = nn.ParameterList()
  assert_error(function() list:get(1) end, "out of range")
  assert_error(function() list:get(1.5) end, "integer")
end)

test("ParameterDict stores parameters by key", function()
  local dict = nn.ParameterDict({ a = torch.randn(2), b = torch.randn(3) })
  assert_eq(dict:size(), 2)
  assert_shape(dict:get("a"), { 2 })
  assert_true(dict:get("missing") == nil)
  local keys = dict:keys()
  table.sort(keys)
  assert_eq(keys, { "a", "b" })
  dict:set("c", torch.randn(4))
  assert_eq(dict:size(), 3)
  local replacement = torch.randn(2)
  dict:set("a", replacement)
  assert_eq(dict:size(), 3)
  assert_true(dict:get("a") == replacement)
  assert_eq(count(dict:parameters()), 3)
  assert_eq(count(dict:state_dict()), 3)
  local items = dict:items()
  assert_eq(items[3][1], "c")
  assert_eq(flat(items[1][2]), flat(replacement))
  assert_true(tostring(dict):find("ParameterDict(3", 1, true) ~= nil)

  assert_true(count(dict:items()) == 3)
  assert_error(function() dict:set("bad", 3) end, "must be Tensors")
  assert_error(function() dict:set(1, torch.randn(2)) end, "strings")
  assert_error(function() nn.ParameterDict({ k = 3 }) end, "must be Tensors")
end)

test("Module:requires_grad_ freezes every parameter", function()
  local model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
  model:requires_grad_(false)
  for _, parameter in pairs(model:parameters()) do
    assert_false(parameter:requires_grad())
  end
  model:requires_grad_(true)
  for _, parameter in pairs(model:parameters()) do
    assert_true(parameter:requires_grad())
  end
end)

-- nn.init ---------------------------------------------------------------------

test("trunc_normal_ stays inside its bounds", function()
  local tensor = torch.empty(200, 10, { dtype = torch.float64 })
  assert_true(nn.init.trunc_normal_(tensor) == tensor)
  for _, value in ipairs(flat(tensor)) do
    assert_true(value >= -2 and value <= 2)
  end
  nn.init.trunc_normal_(tensor, 0.5, 0.1, -0.2, 0.2)
  for _, value in ipairs(flat(tensor)) do
    assert_true(value >= -0.2 and value <= 0.2)
  end
  assert_error(function() nn.init.trunc_normal_(tensor, 0, -1) end, "std")
  assert_error(function()
    nn.init.trunc_normal_(tensor, 0, 1, 2, 1)
  end, "a")
  local integers = torch.ones(2, { dtype = torch.int64 })
  assert_error(function() nn.init.trunc_normal_(integers, 0, 1) end, "float")
end)

test("dirac_ fills identity diagonals for 3, 4 and 5-D tensors", function()
  local conv3 = torch.empty({ 4, 3, 3, 3 }, { dtype = torch.float64 })
  nn.init.dirac_(conv3)
  local total = 0
  for d = 1, 3 do
    assert_near(conv3:get(d, d, 2, 2), 1)
    total = total + conv3:get(d, d, 2, 2)
  end
  assert_near(conv3:pow(2):sum():item(), 3)
  assert_near(conv3:get(4, 1, 1, 1), 0)

  local conv4 = torch.empty({ 2, 2, 2, 2, 2 }, { dtype = torch.float64 })
  nn.init.dirac_(conv4)
  assert_near(conv4:sum():item(), 2)
  local conv5 = torch.empty({ 2, 3, 2, 2, 2 }, { dtype = torch.float64 })
  nn.init.dirac_(conv5)
  assert_near(conv5:sum():item(), 2)
  assert_near(conv5:get(1, 1, 2, 2, 2), 1)
  assert_near(conv5:get(2, 2, 2, 2, 2), 1)
  assert_near(conv5:get(1, 2, 2, 2, 2), 0)

  local grouped = torch.empty({ 6, 3, 3, 3 }, { dtype = torch.float64 })
  nn.init.dirac_(grouped, 2)
  local grouped_total = 0
  for _, value in ipairs(flat(grouped)) do grouped_total = grouped_total + value end
  assert_near(grouped_total, 6)

  assert_error(function() nn.init.dirac_(torch.empty({ 6, 3, 3, 3 }), 4) end,
    "groups")
  assert_error(function() nn.init.dirac_(torch.empty({ 3, 3 })) end, "3, 4, or 5")
end)

test("eye_ fills a 2-D identity", function()
  local tensor = torch.zeros({ 3, 5 }, { dtype = torch.float64 })
  assert_true(nn.init.eye_(tensor) == tensor)
  assert_tensor(tensor, {
    { 1, 0, 0, 0, 0 },
    { 0, 1, 0, 0, 0 },
    { 0, 0, 1, 0, 0 },
  })
  assert_error(function() nn.init.eye_(torch.zeros({ 2, 2, 2 })) end, "2-D")
end)

test("sparse_ zeroes whole rows in each column", function()
  local tensor = torch.empty(10, 4, { dtype = torch.float64 })
  torch.manual_seed(5)
  assert_true(nn.init.sparse_(tensor, 0.5) == tensor)
  for column = 1, 4 do
    local zeros = 0
    for row = 1, 10 do
      if tensor:get(row, column) == 0 then zeros = zeros + 1 end
    end
    assert_eq(zeros, 5)
  end
  assert_error(function() nn.init.sparse_(tensor, 1.5) end, "sparsity")
  assert_error(function() nn.init.sparse_(torch.ones(3), 0.5) end, "2-D")
end)
