--
-- torch.nn.embedding
--
local torch = require("torch")
local Module = require("torch.nn.module")

local Embedding = Module.class("Embedding")

-- Embedding(num_embeddings, embedding_dim, { padding_idx = n }) with a plain
-- number in place of the options table is accepted as the padding index.
function Embedding.new(num_embeddings, embedding_dim, options)
  if type(options) == "number" then options = { padding_idx = options } end
  options = options or {}
  if type(num_embeddings) ~= "number" or type(embedding_dim) ~= "number" then
    error("Embedding(num_embeddings, embedding_dim)", 3)
  end
  if type(num_embeddings) ~= "number" or num_embeddings % 1 ~= 0 or
      num_embeddings < 1 then
    error("Embedding: num_embeddings must be a positive integer", 3)
  end
  if type(embedding_dim) ~= "number" or embedding_dim % 1 ~= 0 or
      embedding_dim < 1 then
    error("Embedding: embedding_dim must be a positive integer", 3)
  end

  local padding_idx = options.padding_idx
  if padding_idx ~= nil then
    if type(padding_idx) ~= "number" or padding_idx % 1 ~= 0 then
      error("Embedding: padding_idx must be an integer", 3)
    end
    -- PyTorch accepts negatives counting from the end of the table.
    if padding_idx < 0 then padding_idx = padding_idx + num_embeddings + 1 end
    if padding_idx < 1 or padding_idx > num_embeddings then
      error(string.format(
        "Embedding: padding_idx %s is out of range for %d embeddings",
        tostring(options.padding_idx), num_embeddings), 3)
    end
  end

  local self = setmetatable(Module.new(), Embedding)
  self.num_embeddings = num_embeddings
  self.embedding_dim = embedding_dim
  self.padding_idx = padding_idx

  -- PyTorch initialises embeddings from N(0, 1).
  self:register_parameter("weight", torch.randn(num_embeddings, embedding_dim))
  self["weight"] = self._parameters["weight"]
  if padding_idx ~= nil then
    torch.no_grad(function()
      self.weight:select(1, padding_idx):zero_()
    end)
  end
  return self
end

-- The mask is true away from the padding index and false at it. It is built
-- from the index shape and expanded to the gathered output, whose trailing
-- axis is embedding_dim.
function Embedding:_mask_for(indices, output)
  if self.padding_idx == nil then return nil end
  local mask = torch.no_grad(function()
    return indices:ne(self.padding_idx)
  end)
  -- A fresh size-1 axis (rather than expand) keeps the mask's own shape, so
  -- where() broadcasts it against the gathered values.
  if mask:dim() < output:dim() then
    mask = mask:unsqueeze(mask:dim() + 1)
  end
  return mask:contiguous()
end

-- Rows gathered at the padding index are replaced by zeros. A where() keeps
-- the gradient of that row at exactly zero; a multiply would leave NaN for
-- inf weights (0 * inf).
function Embedding:forward(indices)
  local output = torch.embedding(self.weight, indices)
  local mask = self:_mask_for(indices, output)
  if mask ~= nil then
    output = torch.where(mask, output, torch.zeros_like(output))
  end
  return output
end

function Embedding:_refresh_aliases()
  self["weight"] = self._parameters["weight"]
end

function Embedding:format()
  return string.format("Embedding(%d -> %d)", self.num_embeddings, self.embedding_dim)
end

-- EmbeddingBag --------------------------------------------------------------

local EmbeddingBag = Module.class("EmbeddingBag")

local function bag_mode(value)
  if value ~= "sum" and value ~= "mean" and value ~= "max" then
    error("EmbeddingBag mode must be sum, mean or max", 3)
  end
  return value
end

function EmbeddingBag.new(num_embeddings, embedding_dim, options)
  if type(options) == "string" then options = { mode = options } end
  options = options or {}
  local self = setmetatable(Module.new(), EmbeddingBag)
  self.num_embeddings = num_embeddings
  self.embedding_dim = embedding_dim
  self.mode = bag_mode(options.mode or "mean")
  self.padding_idx = options.padding_idx
  self.include_last_offset = options.include_last_offset and true or false
  self:register_parameter("weight",
    torch.randn(num_embeddings, embedding_dim))
  self.weight = self._parameters.weight
  if self.padding_idx ~= nil then
    torch.no_grad(function()
      self.weight:select(1, self.padding_idx):zero_()
    end)
  end
  return self
end

function EmbeddingBag:_refresh_aliases()
  self.weight = self._parameters.weight
end

local function bag_rows(self, indices, weights)
  if indices:numel() == 0 then return nil end
  local rows = torch.embedding(self.weight, indices)
  if weights ~= nil then
    rows = rows:mul(weights:reshape(weights:numel(), 1))
  end
  return rows
end

function EmbeddingBag:_reduce(rows)
  if rows == nil then
    return torch.zeros(self.embedding_dim, { dtype = self.weight:dtype() })
  end
  if self.mode == "sum" then
    return rows:sum(1)
  elseif self.mode == "mean" then
    return rows:mean(1)
  end
  return rows:max(1)
end

local function index_vector(value, name)
  if not torch.is_tensor(value) or value:dim() ~= 1 then
    error(name .. " must be a 1-D tensor", 3)
  end
  if value:dtype() ~= "int64" and value:dtype() ~= "int32" then
    error(name .. " must be an integer tensor", 3)
  end
  return value
end

function EmbeddingBag:forward(input, offsets, per_sample_weights)
  if not torch.is_tensor(input) then
    error("EmbeddingBag expects an index tensor", 3)
  end
  if input:dtype() ~= "int64" and input:dtype() ~= "int32" then
    error("EmbeddingBag indices must be integral", 3)
  end
  local bags = {}
  local bags_weights = {}
  if input:dim() == 2 then
    if offsets ~= nil then
      error("EmbeddingBag: 2-D input does not take offsets", 3)
    end
    for row = 1, input:size(1) do
      bags[#bags + 1] = input:select(1, row)
      if per_sample_weights ~= nil then
        if per_sample_weights:sizes()[1] ~= input:size(1) or
            per_sample_weights:sizes()[2] ~= input:size(2) then
          error("EmbeddingBag per_sample_weights shape mismatch", 3)
        end
        bags_weights[#bags_weights + 1] = per_sample_weights:select(1, row)
      end
    end
  elseif input:dim() == 1 then
    if offsets == nil then
      bags[1] = input
      if per_sample_weights ~= nil then bags_weights[1] = per_sample_weights end
    else
      index_vector(offsets, "EmbeddingBag offsets")
      local starts = offsets:totable()
      local last = #starts
      if self.include_last_offset then last = last - 1 end
      for bag = 1, last do
        local first = starts[bag]
        local stop
        if bag < #starts then stop = starts[bag + 1] - 1 else stop = input:numel() end
        if first == nil or stop > input:numel() or first > stop + 1 then
          error("EmbeddingBag offsets are out of range", 3)
        end
        bags[bag] = first <= stop and input:narrow(1, first, stop - first + 1)
          or input:narrow(1, 1, 0)
        if per_sample_weights ~= nil then
          bags_weights[bag] = first <= stop and
            per_sample_weights:narrow(1, first, stop - first + 1)
            or per_sample_weights:narrow(1, 1, 0)
        end
      end
    end
  else
    error("EmbeddingBag expects a 1-D or 2-D index tensor", 3)
  end

  local outputs = {}
  for bag = 1, #bags do
    local indices = bags[bag]
    local weights = bags_weights[bag]
    local keep = {}
    local keep_weights = {}
    for position = 1, indices:numel() do
      local index = indices:get(position)
      if self.padding_idx == nil or index ~= self.padding_idx then
        keep[#keep + 1] = index
        if weights ~= nil then keep_weights[#keep_weights + 1] = weights:get(position) end
      end
    end
    local rows
    if #keep > 0 then
      local index_tensor = torch.LongTensor(keep)
      rows = torch.embedding(self.weight, index_tensor)
      if weights ~= nil then
        rows = rows:mul(torch.tensor(keep_weights):reshape(#keep, 1))
      end
    end
    outputs[bag] = self:_reduce(rows)
  end
  return torch.stack(outputs, 1)
end

function EmbeddingBag:format()
  return string.format("EmbeddingBag(%d -> %d, mode=%s)", self.num_embeddings,
    self.embedding_dim, self.mode)
end

return {
  Embedding = Embedding,
  EmbeddingBag = EmbeddingBag,
}
