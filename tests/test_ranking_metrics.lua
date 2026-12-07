local torch = require("torch")
local metrics = torch.metrics

test("roc_auc perfect, reversed and tied scores", function()
  local target = torch.tensor({ 0, 0, 1, 1 }, { dtype = torch.int64 })
  assert_near(metrics.roc_auc(torch.tensor({ 0.1, 0.2, 0.8, 0.9 }), target),
    1, 1e-6)
  assert_near(metrics.roc_auc(torch.tensor({ 0.9, 0.8, 0.2, 0.1 }), target),
    0, 1e-6)
  local tied = metrics.roc_auc(torch.tensor({ 0.5, 0.5, 0.5, 0.5 }), target)
  assert_near(tied, 0.5, 1e-6)
end)

test("average_precision rewards early positives", function()
  local target = torch.tensor({ 1, 0, 1, 0 }, { dtype = torch.int64 })
  local ap = metrics.average_precision(torch.tensor({ 0.9, 0.8, 0.7, 0.6 }),
    target)
  assert_near(ap, (1 + 2 / 3) / 2, 1e-6)
  assert_error(function()
    metrics.roc_auc(torch.tensor({ 0.1, 0.2 }),
      torch.tensor({ 1, 1 }, { dtype = torch.int64 }))
  end, "both")
end)
