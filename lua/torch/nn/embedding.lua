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

return {
  Embedding = Embedding,
}
