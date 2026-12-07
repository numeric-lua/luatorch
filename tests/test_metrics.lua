local torch = require("torch")
local metrics = require("torch.metrics")

local logits = torch.tensor({
  { 4.0, 1.0, 0.0 },
  { 0.0, 3.0, 1.0 },
  { 1.0, 0.0, 2.0 },
  { 0.0, 1.0, 3.0 },
})
local target = torch.tensor({ 1, 2, 1, 3 }, { dtype = torch.int64 })

test("accuracy top-1 and top-k", function()
  assert_near(metrics.accuracy(logits, target), 0.75, 0)
  assert_near(metrics.accuracy(logits, target, { topk = 2 }), 1.0, 0)
  assert_error(function() metrics.accuracy(logits, { 1 }) end, "Tensor")
end)

test("confusion matrix uses true rows and predicted columns", function()
  local matrix = metrics.confusion_matrix(logits, target)
  assert_eq(matrix:sizes(), { 3, 3 })
  assert_eq(matrix:get(1, 1), 1)
  assert_eq(matrix:get(1, 3), 1)
  assert_eq(matrix:get(2, 2), 1)
  assert_eq(matrix:get(3, 3), 1)
  assert_eq(matrix:sum():item(), 4)
end)

test("precision/recall/f1 averages", function()
  local macro = metrics.precision_recall_fscore(logits, target)
  assert_near(macro.precision, (1 + 1 + 0.5) / 3, 1e-6)
  assert_near(macro.recall, (0.5 + 1 + 1) / 3, 1e-6)
  local micro = metrics.precision_recall_fscore(logits, target,
    { average = "micro" })
  assert_near(micro.precision, 0.75, 1e-6)
  local none = metrics.precision_recall_fscore(logits, target,
    { average = "none" })
  assert_eq(#none.precision, 3)
  assert_near(none.precision[3], 0.5, 1e-6)
  assert_near(none.recall[1], 0.5, 1e-6)
end)

test("metrics validate shapes and classes", function()
  assert_error(function()
    metrics.accuracy(torch.zeros(2, 3), torch.tensor({ 1 }))
  end, "mismatch")
  assert_error(function()
    metrics.confusion_matrix(logits, target, { num_classes = 2 })
  end, "outside")
end)

test("mean IoU over the confusion matrix", function()
  local target = torch.tensor({ 1, 2 }, { dtype = torch.int64 })
  local perfect = metrics.mean_iou(
    torch.tensor({ { 2.0, 0.0 }, { 0.0, 2.0 } }), target,
    { num_classes = 2 })
  assert_near(perfect, 1, 1e-6)
  local bad = metrics.mean_iou(
    torch.tensor({ { 2.0, 0.0 }, { 2.0, 0.0 } }), target,
    { num_classes = 2 })
  assert_near(bad, 0.25, 1e-6)
end)
