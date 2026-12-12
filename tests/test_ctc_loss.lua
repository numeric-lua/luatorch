-- CTC loss.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

local function log_probs(rows)
  local time = #rows
  local channels = 3
  local tensor = torch.zeros(time, 1, channels, {dtype = torch.float64})
    :fill_(-100)
  for t = 1, time do
    tensor:set(t, 1, rows[t], 0)
  end
  return tensor
end

test("ctc_loss accepts a forced alignment", function()
  local logp = log_probs({1, 2, 1})
  local loss = F.ctc_loss(logp, torch.tensor({{1}}, {dtype = torch.int64}),
    torch.tensor({3}), torch.tensor({1}))
  assert_near(loss:item(), 0, 1e-9)
end)

test("ctc_loss requires blanks between repeated labels", function()
  local logp = log_probs({1, 2, 1, 2})
  local loss = F.ctc_loss(logp,
    torch.tensor({{1, 1}}, {dtype = torch.int64}),
    torch.tensor({4}), torch.tensor({2}))
  assert_near(loss:item(), 0, 1e-9)
  local collapsed = log_probs({1, 2, 2, 1})
  local bad = F.ctc_loss(collapsed,
    torch.tensor({{1, 1}}, {dtype = torch.int64}),
    torch.tensor({4}), torch.tensor({2}))
  assert_true(bad:item() > 0)
end)

test("ctc_loss reductions", function()
  local logp = log_probs({1, 2, 1})
  local targets = torch.tensor({{1}, {1}}, {dtype = torch.int64})
  local lengths = torch.tensor({3, 3})
  local target_lengths = torch.tensor({1, 1})
  local none = F.ctc_loss(logp, targets, lengths, target_lengths, 0, "none")
  assert_shape(none, {1})
end)

test("nn.CTCLoss delegates to the functional form", function()
  local logp = log_probs({1, 2, 1})
  local module = nn.CTCLoss(0, "mean", false)
  local loss = module(logp, torch.tensor({{1}}, {dtype = torch.int64}),
    torch.tensor({3}), torch.tensor({1}))
  assert_near(loss:item(), 0, 1e-9)
end)

test("ctc_loss supports empty targets", function()
  local logp = log_probs({1, 1, 1})
  local loss = F.ctc_loss(logp, torch.zeros(1, 0, {dtype = torch.int64}),
    torch.tensor({3}), torch.tensor({0}))
  assert_near(loss:item(), 0, 1e-9)
end)

test("ctc_loss zero_infinity replaces impossible alignments", function()
  local logp = log_probs({1, 1, 1})
  local targets = torch.tensor({{1, 2, 1}}, {dtype = torch.int64})
  local loss = F.ctc_loss(logp, targets, torch.tensor({3}),
    torch.tensor({3}), 0, "mean", true)
  assert_true(loss:item() >= 0)
  assert_true(loss:item() ~= math.huge)
end)

test("ctc_loss validates shapes and lengths", function()
  local logp = log_probs({1, 2, 1})
  assert_error(function()
    F.ctc_loss(torch.zeros(3, 3), torch.tensor({{1}}), torch.tensor({3}),
      torch.tensor({1}))
  end, "T x N x C")
  assert_error(function()
    F.ctc_loss(logp, torch.tensor({{5}}, {dtype = torch.int64}),
      torch.tensor({3}), torch.tensor({1}))
  end, "label")
  assert_error(function()
    F.ctc_loss(logp, torch.tensor({{1}}, {dtype = torch.int64}),
      torch.tensor({4}), torch.tensor({1}))
  end, "input length")
end)
