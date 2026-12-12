--
-- torch.nn.loss
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")

local function class(name)
  return Module.class(name)
end

local function can_fuse_elementwise_loss(input, target, reduction)
  if reduction == "none" then
    return false
  end
  if not input or not target or not input.sizes or not target.sizes then
    return false
  end
  local input_dtype = input:dtype_id()
  local target_dtype = target:dtype_id()
  if input_dtype ~= target_dtype or
    (input_dtype ~= 0 and input_dtype ~= 1) then
    return false
  end
  local input_sizes = input:sizes()
  local target_sizes = target:sizes()
  if #input_sizes ~= #target_sizes then
    return false
  end
  for index = 1, #input_sizes do
    if input_sizes[index] ~= target_sizes[index] then
      return false
    end
  end
  return input:numel() > 0
end

local MSELoss = class("MSELoss")

function MSELoss.new(reduction)
  local self = setmetatable(Module.new(), MSELoss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function MSELoss:forward(input, target)
  if can_fuse_elementwise_loss(input, target, self.reduction) then
    self._fused = self._fused or torch.fuse_reduce(function(a, b)
      return (a - b) ^ 2
    end, self.reduction)
    return self._fused(input, target)
  end
  return F.mse_loss(input, target, self.reduction)
end

local L1Loss = class("L1Loss")

function L1Loss.new(reduction)
  local self = setmetatable(Module.new(), L1Loss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function L1Loss:forward(input, target)
  if can_fuse_elementwise_loss(input, target, self.reduction) then
    self._fused = self._fused or torch.fuse_reduce(function(a, b)
      return (a - b):abs()
    end, self.reduction)
    return self._fused(input, target)
  end
  return F.l1_loss(input, target, self.reduction)
end

local CrossEntropyLoss = class("CrossEntropyLoss")

function CrossEntropyLoss.new(options)
  local self = setmetatable(Module.new(), CrossEntropyLoss)
  if type(options) == "string" then
    options = { reduction = options }
  end
  options = options or {}
  self.reduction = F.normalize_reduction(options.reduction)
  self.weight = options.weight
  self.ignore_index = options.ignore_index
  self.label_smoothing = options.label_smoothing
  return self
end

function CrossEntropyLoss:forward(input, target)
  return F.cross_entropy(input, target, {
    reduction = self.reduction,
    weight = self.weight,
    ignore_index = self.ignore_index,
    label_smoothing = self.label_smoothing,
  })
end

local NLLLoss = class("NLLLoss")

function NLLLoss.new(options)
  local self = setmetatable(Module.new(), NLLLoss)
  if type(options) == "string" then
    options = { reduction = options }
  end
  options = options or {}
  self.reduction = F.normalize_reduction(options.reduction)
  self.weight = options.weight
  self.ignore_index = options.ignore_index
  return self
end

function NLLLoss:forward(input, target)
  return F.nll_loss(input, target, {
    reduction = self.reduction,
    weight = self.weight,
    ignore_index = self.ignore_index,
  })
end

local BCEWithLogitsLoss = class("BCEWithLogitsLoss")

function BCEWithLogitsLoss.new(reduction)
  local self = setmetatable(Module.new(), BCEWithLogitsLoss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function BCEWithLogitsLoss:forward(input, target)
  return F.binary_cross_entropy_with_logits(input, target, self.reduction)
end

local BCELoss = class("BCELoss")

function BCELoss.new(reduction)
  local self = setmetatable(Module.new(), BCELoss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function BCELoss:forward(input, target)
  return F.binary_cross_entropy(input, target, self.reduction)
end

local SmoothL1Loss = class("SmoothL1Loss")

function SmoothL1Loss.new(reduction, beta)
  local self = setmetatable(Module.new(), SmoothL1Loss)
  self.reduction = F.normalize_reduction(reduction)
  self.beta = beta or 1.0
  return self
end

function SmoothL1Loss:forward(input, target)
  return F.smooth_l1_loss(input, target, self.reduction, self.beta)
end

local HuberLoss = class("HuberLoss")

function HuberLoss.new(reduction, delta)
  local self = setmetatable(Module.new(), HuberLoss)
  self.reduction = F.normalize_reduction(reduction)
  self.delta = delta or 1.0
  return self
end

function HuberLoss:forward(input, target)
  return F.huber_loss(input, target, self.reduction, self.delta)
end

local MarginRankingLoss = class("MarginRankingLoss")

function MarginRankingLoss.new(margin, reduction)
  local self = setmetatable(Module.new(), MarginRankingLoss)
  self.margin = margin or 0
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function MarginRankingLoss:forward(first, second, target)
  return F.margin_ranking_loss(first, second, target, self.margin,
    self.reduction)
end

local CosineEmbeddingLoss = class("CosineEmbeddingLoss")

function CosineEmbeddingLoss.new(margin, reduction)
  local self = setmetatable(Module.new(), CosineEmbeddingLoss)
  self.margin = margin or 0
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function CosineEmbeddingLoss:forward(first, second, target)
  return F.cosine_embedding_loss(first, second, target, self.margin,
    self.reduction)
end

local TripletMarginLoss = class("TripletMarginLoss")

function TripletMarginLoss.new(margin, p, eps, reduction)
  local self = setmetatable(Module.new(), TripletMarginLoss)
  self.margin = margin or 1.0
  self.p = p or 2
  self.eps = eps or 1e-6
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function TripletMarginLoss:forward(anchor, positive, negative)
  return F.triplet_margin_loss(anchor, positive, negative, self.margin,
    self.p, self.eps, self.reduction)
end

local PoissonNLLLoss = class("PoissonNLLLoss")

function PoissonNLLLoss.new(reduction, log_input, full, eps)
  local self = setmetatable(Module.new(), PoissonNLLLoss)
  self.reduction = F.normalize_reduction(reduction)
  self.log_input = log_input ~= false
  self.full = full and true or false
  self.eps = eps or 1e-8
  return self
end

function PoissonNLLLoss:forward(input, target)
  return F.poisson_nll_loss(input, target, self.reduction, self.log_input,
    self.full, self.eps)
end

local KLDivLoss = class("KLDivLoss")

function KLDivLoss.new(reduction, log_target)
  local self = setmetatable(Module.new(), KLDivLoss)
  self.reduction = F.normalize_reduction(reduction)
  self.log_target = log_target and true or false
  return self
end

function KLDivLoss:forward(input, target)
  return F.kl_div(input, target, self.reduction, self.log_target)
end

local HingeEmbeddingLoss = class("HingeEmbeddingLoss")

function HingeEmbeddingLoss.new(margin, reduction)
  local self = setmetatable(Module.new(), HingeEmbeddingLoss)
  self.margin = margin or 1.0
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function HingeEmbeddingLoss:forward(input, target)
  return F.hinge_embedding_loss(input, target, self.margin, self.reduction)
end

local SoftMarginLoss = class("SoftMarginLoss")

function SoftMarginLoss.new(reduction)
  local self = setmetatable(Module.new(), SoftMarginLoss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function SoftMarginLoss:forward(input, target)
  return F.soft_margin_loss(input, target, self.reduction)
end

local MultiLabelSoftMarginLoss = class("MultiLabelSoftMarginLoss")

function MultiLabelSoftMarginLoss.new(reduction)
  local self = setmetatable(Module.new(), MultiLabelSoftMarginLoss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function MultiLabelSoftMarginLoss:forward(input, target)
  return F.multilabel_soft_margin_loss(input, target, self.reduction)
end

local MultiMarginLoss = class("MultiMarginLoss")

function MultiMarginLoss.new(p, margin, reduction)
  local self = setmetatable(Module.new(), MultiMarginLoss)
  self.p = p or 1
  self.margin = margin or 1
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function MultiMarginLoss:forward(input, target)
  return F.multi_margin_loss(input, target, self.p, self.margin,
    self.reduction)
end

local MultiLabelMarginLoss = class("MultiLabelMarginLoss")

function MultiLabelMarginLoss.new(reduction)
  local self = setmetatable(Module.new(), MultiLabelMarginLoss)
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function MultiLabelMarginLoss:forward(input, target)
  return F.multilabel_margin_loss(input, target, self.reduction)
end

local GaussianNLLLoss = class("GaussianNLLLoss")

function GaussianNLLLoss.new(reduction, full, eps)
  local self = setmetatable(Module.new(), GaussianNLLLoss)
  self.reduction = F.normalize_reduction(reduction)
  self.full = full and true or false
  self.eps = eps or 1e-6
  return self
end

function GaussianNLLLoss:forward(input, target, variance)
  return F.gaussian_nll_loss(input, target, variance, self.reduction,
    self.full, self.eps)
end

local TripletMarginWithDistanceLoss = class("TripletMarginWithDistanceLoss")

function TripletMarginWithDistanceLoss.new(margin, distance, swap, reduction)
  local self = setmetatable(Module.new(), TripletMarginWithDistanceLoss)
  self.margin = margin or 1.0
  self.distance = distance
  self.swap = swap and true or false
  self.reduction = F.normalize_reduction(reduction)
  return self
end

function TripletMarginWithDistanceLoss:forward(anchor, positive, negative)
  return F.triplet_margin_with_distance_loss(anchor, positive, negative,
    self.margin, self.distance, self.swap, self.reduction)
end

local CTCLoss = class("CTCLoss")

function CTCLoss.new(blank, reduction, zero_infinity)
  local self = setmetatable(Module.new(), CTCLoss)
  self.blank = blank or 0
  self.reduction = F.normalize_reduction(reduction)
  self.zero_infinity = zero_infinity and true or false
  return self
end

function CTCLoss:forward(log_probs, targets, input_lengths, target_lengths)
  return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
    self.blank, self.reduction, self.zero_infinity)
end

return {
  MSELoss = MSELoss,
  L1Loss = L1Loss,
  CrossEntropyLoss = CrossEntropyLoss,
  NLLLoss = NLLLoss,
  BCEWithLogitsLoss = BCEWithLogitsLoss,
  BCELoss = BCELoss,
  SmoothL1Loss = SmoothL1Loss,
  HuberLoss = HuberLoss,
  MarginRankingLoss = MarginRankingLoss,
  CosineEmbeddingLoss = CosineEmbeddingLoss,
  TripletMarginLoss = TripletMarginLoss,
  PoissonNLLLoss = PoissonNLLLoss,
  KLDivLoss = KLDivLoss,
  HingeEmbeddingLoss = HingeEmbeddingLoss,
  SoftMarginLoss = SoftMarginLoss,
  MultiLabelSoftMarginLoss = MultiLabelSoftMarginLoss,
  CTCLoss = CTCLoss,
  MultiMarginLoss = MultiMarginLoss,
  MultiLabelMarginLoss = MultiLabelMarginLoss,
  GaussianNLLLoss = GaussianNLLLoss,
  TripletMarginWithDistanceLoss = TripletMarginWithDistanceLoss,
}
