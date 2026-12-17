--
-- SparseAdam optimizer (dense-gradient fallback in this CPU backend).
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local SparseAdam = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
SparseAdam.__index = SparseAdam
SparseAdam.__name = "SparseAdam"
SparseAdam.__tostring = function(self) return self:format() end

function SparseAdam.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), SparseAdam)
  self.lr = options.lr or 1e-3
  local betas = options.betas or { 0.9, 0.999 }
  self.beta1 = betas[1]
  self.beta2 = betas[2]
  self.eps = options.eps or 1e-8
  self.weight_decay = options.weight_decay or 0
  return self
end

function SparseAdam:step()
  for _, group in ipairs(self.param_groups) do
    local lr = group.lr or self.lr
    local betas = group.betas or { self.beta1, self.beta2 }
    local beta1 = betas[1] or self.beta1
    local beta2 = betas[2] or self.beta2
    local eps = group.eps or self.eps
    local weight_decay = group.weight_decay or self.weight_decay
    for _, parameter in ipairs(group.params) do
      local gradient = parameter:grad()
      if gradient then
        local state = self:state_for(parameter)
        if state.step == nil then
          state.step = 0
          state.exp_avg = torch.zeros_like(parameter)
          state.exp_avg_sq = torch.zeros_like(parameter)
        end
        state.step = state.step + 1
        if weight_decay ~= 0 then
          gradient = gradient:add(parameter:mul(weight_decay))
        end
        state.exp_avg:mul_(beta1):add_(gradient:mul(1 - beta1))
        state.exp_avg_sq:mul_(beta2)
          :add_(gradient:pow(2):mul(1 - beta2))
        local bias_correction1 = 1 - beta1 ^ state.step
        local bias_correction2 = 1 - beta2 ^ state.step
        local denominator = state.exp_avg_sq:div(bias_correction2):sqrt()
          :add(eps)
        local update = state.exp_avg:div(bias_correction1):div(denominator)
        torch.no_grad(function()
          parameter:sub_(update:mul(lr))
        end)
      end
    end
  end
  self:sync_lr()
  return self
end

return SparseAdam
