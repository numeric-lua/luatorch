--
-- torch.optim
--
--   local optim = require("torch.optim")
--   local optimizer = optim.Adam(model:parameters(), {lr = 1e-3})
--   optimizer:zero_grad()
--   loss:backward()
--   optimizer:step()
--
local Optimizer = require("torch.optim.optimizer")
local clip = require("torch.optim.clip")

local optim = {
  Optimizer = Optimizer,
  SGD = require("torch.optim.sgd"),
  Adam = require("torch.optim.adam"),
  AdamW = require("torch.optim.adamw"),
  RMSprop = require("torch.optim.rmsprop"),
  Adagrad = require("torch.optim.adagrad"),
  ASGD = require("torch.optim.asgd"),
  LBFGS = require("torch.optim.lbfgs"),
  RAdam = require("torch.optim.radam"),
  Adamax = require("torch.optim.adamax"),
  Adadelta = require("torch.optim.adadelta"),
  Rprop = require("torch.optim.rprop"),
  NAdam = require("torch.optim.nadam"),
  SparseAdam = require("torch.optim.sparse_adam"),
  lr_scheduler = require("torch.optim.lr_scheduler"),
  swa_utils = require("torch.optim.swa_utils"),
  clip_grad_norm_ = clip.clip_grad_norm_,
  clip_grad_value_ = clip.clip_grad_value_,
}

return optim
