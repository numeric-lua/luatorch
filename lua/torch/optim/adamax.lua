--
-- torch.optim.adamax
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local Adamax = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
Adamax.__index = Adamax
Adamax.__name = "Adamax"
Adamax.__tostring = function(self) return self:format() end

function Adamax.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), Adamax)
  self.lr = options.lr or 2e-3
  local betas = options.betas or { 0.9, 0.999 }
  self.beta1, self.beta2 = betas[1], betas[2]
  self.eps = options.eps or 1e-8
  self.weight_decay = options.weight_decay or 0
  return self
end

function Adamax:step()
  torch.no_grad(function()
    for _, group in ipairs(self.param_groups) do
      local lr = group.lr or self.lr
      local betas = group.betas or { self.beta1, self.beta2 }
      local beta1, beta2 = betas[1], betas[2]
      local eps = group.eps or self.eps
      local weight_decay = group.weight_decay or self.weight_decay
      for _, parameter in ipairs(group.params) do
        local gradient = parameter:grad()
        if gradient then
          local state = self:state_for(parameter)
          if state.step == nil then
            state.step = 0
            state.exp_avg = torch.zeros_like(parameter)
            state.exp_inf = torch.zeros_like(parameter)
          end
          state.step = state.step + 1
          state.exp_avg:mul_(beta1):add_(gradient:mul(1 - beta1))
          local abs_grad = gradient:abs():add(eps)
          state.exp_inf = torch.where(abs_grad:gt(state.exp_inf:mul(beta2)),
            abs_grad, state.exp_inf:mul(beta2))
          local step_size = lr / (1 - beta1 ^ state.step)
          local update = state.exp_avg:div(state.exp_inf):mul(step_size)
          if weight_decay ~= 0 then
            parameter:add_(parameter:mul(-lr * weight_decay))
          end
          parameter:sub_(update)
        end
      end
    end
  end)
  self:sync_lr()
  return self
end

return Adamax
