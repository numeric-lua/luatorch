--
-- nn.AdaptiveLogSoftmaxWithLoss
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")
local basic = require("torch.nn.basic")

local Linear = basic.Linear
local Sequential = basic.Sequential
local ModuleList = basic.ModuleList

local AdaptiveLogSoftmaxWithLoss = Module.class("AdaptiveLogSoftmaxWithLoss")

function AdaptiveLogSoftmaxWithLoss.new(in_features, n_classes, cutoffs, options)
  if type(in_features) ~= "number" or in_features < 1 or
      in_features % 1 ~= 0 then
    error("AdaptiveLogSoftmaxWithLoss: in_features must be a positive integer", 3)
  end
  if type(n_classes) ~= "number" or n_classes < 1 or n_classes % 1 ~= 0 then
    error("AdaptiveLogSoftmaxWithLoss: n_classes must be a positive integer", 3)
  end
  if type(cutoffs) ~= "table" or #cutoffs == 0 then
    error("AdaptiveLogSoftmaxWithLoss: cutoffs must be a non-empty table", 3)
  end
  options = options or {}
  local div_value = options.div_value or 4
  if type(div_value) ~= "number" or div_value <= 0 then
    error("AdaptiveLogSoftmaxWithLoss: div_value must be positive", 3)
  end
  local previous = 0
  for i = 1, #cutoffs do
    local cutoff = cutoffs[i]
    if type(cutoff) ~= "number" or cutoff % 1 ~= 0 or cutoff <= previous or
        cutoff >= n_classes then
      error("AdaptiveLogSoftmaxWithLoss: cutoffs must be increasing and " ..
        "smaller than n_classes", 3)
    end
    previous = cutoff
  end
  local all_cutoffs = {}
  for i = 1, #cutoffs do all_cutoffs[i] = cutoffs[i] end
  all_cutoffs[#all_cutoffs + 1] = n_classes
  local shortlist = all_cutoffs[1]
  local n_clusters = #all_cutoffs - 1
  local self = setmetatable(Module.new(), AdaptiveLogSoftmaxWithLoss)
  self.in_features = in_features
  self.n_classes = n_classes
  self.cutoffs = all_cutoffs
  self.div_value = div_value
  self.head_bias = options.head_bias and true or false
  self.shortlist_size = shortlist
  self.n_clusters = n_clusters
  self.head_size = shortlist + n_clusters
  self.head = Linear.new(in_features, self.head_size, self.head_bias)
  self.tail = ModuleList.new({})
  for i = 1, n_clusters do
    local hidden = math.floor(in_features / (div_value ^ i))
    if hidden < 1 then hidden = 1 end
    local out_size = all_cutoffs[i + 1] - all_cutoffs[i]
    local block = Sequential.new({
      Linear.new(in_features, hidden, false),
      Linear.new(hidden, out_size, false),
    })
    self.tail:add(block)
  end
  self:register_module("head", self.head)
  self:register_module("tail", self.tail)
  return self
end

function AdaptiveLogSoftmaxWithLoss:forward(input)
  if not torch.is_tensor(input) or input:dim() ~= 2 then
    error("AdaptiveLogSoftmaxWithLoss expects a 2-D input", 3)
  end
  if input:size(2) ~= self.in_features then
    error("AdaptiveLogSoftmaxWithLoss: input feature mismatch", 3)
  end
  local head_output = self.head(input)
  local head_log = F.log_softmax(head_output, 2)
  local shortlist = head_log:narrow(2, 1, self.shortlist_size)
  local cluster = head_log:narrow(2, self.shortlist_size + 1,
    self.n_clusters)
  local pieces = { shortlist }
  for i = 1, self.n_clusters do
    local block = self.tail:get(i)
    local block_output = block(input)
    local block_log = F.log_softmax(block_output, 2)
    local cluster_column = cluster:narrow(2, i, 1)
    pieces[#pieces + 1] = block_log:add(cluster_column)
  end
  return torch.cat(pieces, 2)
end

return { AdaptiveLogSoftmaxWithLoss = AdaptiveLogSoftmaxWithLoss }
