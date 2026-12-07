--
-- torch.metrics: classification metrics for 1-based label tensors.
--
-- Lazy proxy: torch.metrics is loaded from torch/init.lua, so requiring torch
-- here at load time would recurse before the module table is populated.
local torch = setmetatable({}, {
  __index = function(self, key)
    local module = require("torch")
    local value = module[key]
    rawset(self, key, value)
    return value
  end,
})

local M = {}

local function check_targets(output, target)
  if not torch.is_tensor(output) or not torch.is_tensor(target) then
    error("metrics expect Tensor output and target", 3)
  end
  if output:dim() < 2 then
    error("metrics output must have at least 2 dimensions", 3)
  end
  if target:dim() > 2 then
    error("metrics target must be 1-D or [N, 1]", 3)
  end
  local batch = output:size(1)
  if target:numel() ~= batch then
    error("metrics batch size mismatch", 3)
  end
  local dtype = target:dtype()
  if dtype ~= "int64" and dtype ~= "int32" then
    error("metrics target must be an integer tensor", 3)
  end
  return batch
end

local function target_vector(target, batch)
  return target:reshape(batch)
end

function M.accuracy(output, target, options)
  options = options or {}
  local batch = check_targets(output, target)
  if batch == 0 then
    error("metrics accuracy requires at least one sample", 3)
  end
  local topk = options.topk or 1
  if type(topk) ~= "number" or topk < 1 or topk % 1 ~= 0 or
      topk > output:size(-1) then
    error("metrics accuracy topk must be in 1..num_classes", 3)
  end
  local labels = target_vector(target, batch)
  local correct = 0
  if topk == 1 then
    local predicted = output:argmax(output:dim())
    for index = 1, batch do
      if predicted:get(index) == labels:get(index) then
        correct = correct + 1
      end
    end
  else
    local _, predicted = output:topk(topk, output:dim())
    for index = 1, batch do
      local label = labels:get(index)
      for rank = 1, topk do
        if predicted:get(index, rank) == label then
          correct = correct + 1
          break
        end
      end
    end
  end
  return correct / batch
end

function M.confusion_matrix(output, target, options)
  options = options or {}
  local batch = check_targets(output, target)
  local labels = target_vector(target, batch)
  local classes = options.num_classes or output:size(-1)
  if type(classes) ~= "number" or classes < 1 or classes % 1 ~= 0 then
    error("metrics confusion_matrix num_classes must be positive", 3)
  end
  local predicted = output:argmax(output:dim())
  local matrix = torch.zeros(classes, classes, { dtype = torch.int64 })
  for index = 1, batch do
    local actual = labels:get(index)
    local guess = predicted:get(index)
    if actual < 1 or actual > classes or guess < 1 or guess > classes then
      error("metrics label is outside 1..num_classes", 3)
    end
    matrix:set(actual, guess, matrix:get(actual, guess) + 1)
  end
  return matrix
end

function M.precision_recall_fscore(output, target, options)
  options = options or {}
  local average = options.average or "macro"
  if average ~= "macro" and average ~= "micro" and average ~= "weighted" and
      average ~= "none" then
    error("metrics average must be macro, micro, weighted or none", 3)
  end
  local beta = options.beta or 1
  local matrix = M.confusion_matrix(output, target, options)
  local classes = matrix:size(1)
  local precision, recall, f1, support = {}, {}, {}, {}
  local total_correct, total = 0, 0
  for label = 1, classes do
    local true_positive = matrix:get(label, label)
    local predicted = 0
    local actual = 0
    for other = 1, classes do
      predicted = predicted + matrix:get(other, label)
      actual = actual + matrix:get(label, other)
    end
    precision[label] = predicted > 0 and true_positive / predicted or 0
    recall[label] = actual > 0 and true_positive / actual or 0
    local beta2 = beta * beta
    local denominator = beta2 * precision[label] + recall[label]
    f1[label] = denominator > 0 and
      (1 + beta2) * precision[label] * recall[label] / denominator or 0
    support[label] = actual
    total_correct = total_correct + true_positive
    total = total + actual
  end
  if average == "none" then
    return { precision = precision, recall = recall, f1 = f1,
      support = support, confusion_matrix = matrix }
  end
  if average == "micro" then
    local p = total > 0 and total_correct / total or 0
    local r = p
    local beta2 = beta * beta
    local f = (p + r) > 0 and (1 + beta2) * p * r / (beta2 * p + r) or 0
    return { precision = p, recall = r, f1 = f,
      support = total, confusion_matrix = matrix }
  end
  local sum_p, sum_r, sum_f, sum_support = 0, 0, 0, 0
  for label = 1, classes do
    local weight = average == "weighted" and support[label] or 1
    sum_p = sum_p + precision[label] * weight
    sum_r = sum_r + recall[label] * weight
    sum_f = sum_f + f1[label] * weight
    sum_support = sum_support + weight
  end
  if sum_support == 0 then
    return { precision = 0, recall = 0, f1 = 0, support = 0,
      confusion_matrix = matrix }
  end
  return { precision = sum_p / sum_support, recall = sum_r / sum_support,
    f1 = sum_f / sum_support, support = sum_support,
    confusion_matrix = matrix }
end

function M.mean_iou(output, target, options)
  options = options or {}
  local matrix = M.confusion_matrix(output, target, options)
  local classes = matrix:size(1)
  local total, count = 0, 0
  for label = 1, classes do
    local intersection = matrix:get(label, label)
    local union = 0
    for other = 1, classes do
      union = union + matrix:get(label, other) + matrix:get(other, label)
    end
    union = union - intersection
    if union > 0 then
      total = total + intersection / union
      count = count + 1
    end
  end
  return count > 0 and total / count or 0
end

local function ranked_pairs(scores, target)
  if not torch.is_tensor(scores) or not torch.is_tensor(target) then
    error("ranking metrics expect Tensor scores and target", 3)
  end
  if scores:numel() ~= target:numel() then
    error("ranking metrics score/label size mismatch", 3)
  end
  local score_values = scores:flatten():totable()
  local label_values = target:flatten():totable()
  local pairs = {}
  for index = 1, #score_values do
    local label = label_values[index]
    if label ~= 0 and label ~= 1 then
      error("ranking metrics target labels must be 0 or 1", 3)
    end
    pairs[index] = { score = score_values[index], label = label }
  end
  table.sort(pairs, function(a, b) return a.score > b.score end)
  return pairs
end

function M.roc_auc(scores, target)
  local pairs = ranked_pairs(scores, target)
  local positives, negatives = 0, 0
  for _, pair in ipairs(pairs) do
    if pair.label == 1 then positives = positives + 1 else negatives = negatives + 1 end
  end
  if positives == 0 or negatives == 0 then
    error("roc_auc requires both positive and negative labels", 3)
  end
  local true_positive, false_positive = 0, 0
  local previous_tpr, previous_fpr = 0, 0
  local area = 0
  local index = 1
  while index <= #pairs do
    local threshold = pairs[index].score
    while index <= #pairs and pairs[index].score == threshold do
      if pairs[index].label == 1 then true_positive = true_positive + 1
      else false_positive = false_positive + 1 end
      index = index + 1
    end
    local tpr = true_positive / positives
    local fpr = false_positive / negatives
    area = area + (fpr - previous_fpr) * (tpr + previous_tpr) / 2
    previous_tpr, previous_fpr = tpr, fpr
  end
  return area
end

function M.average_precision(scores, target)
  local pairs = ranked_pairs(scores, target)
  local positives = 0
  for _, pair in ipairs(pairs) do
    if pair.label == 1 then positives = positives + 1 end
  end
  if positives == 0 then
    error("average_precision requires at least one positive label", 3)
  end
  local true_positive = 0
  local total = 0
  for index = 1, #pairs do
    if pairs[index].label == 1 then
      true_positive = true_positive + 1
      total = total + true_positive / index
    end
  end
  return total / positives
end

return M
