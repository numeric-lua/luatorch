--
-- NAdam optimizer (Nesterov-accelerated Adam).
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local NAdam = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
NAdam.__index = NAdam
NAdam.__name = "NAdam"
NAdam.__tostring = function(self) return self:format() end

function NAdam.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), NAdam)
  self.lr = options.lr or 2e-3
  local betas = options.betas or { 0.9, 0.999 }
  self.beta1 = betas[1]
  self.beta2 = betas[2]
  self.eps = options.eps or 1e-8
  self.weight_decay = options.weight_decay or 0
  self.momentum_decay = options.momentum_decay or 0.004
  return self
end

function NAdam:step()
  for _, group in ipairs(self.param_groups) do
    local lr = group.lr or self.lr
    local betas = group.betas or { self.beta1, self.beta2 }
    local beta1 = betas[1] or self.beta1
    local beta2 = betas[2] or self.beta2
    local eps = group.eps or self.eps
    local weight_decay = group.weight_decay or self.weight_decay
    local decay = group.momentum_decay or self.momentum_decay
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
        local step = state.step
        if weight_decay ~= 0 then
          gradient = gradient:add(parameter:mul(weight_decay))
        end
        state.exp_avg:mul_(beta1):add_(gradient:mul(1 - beta1))
        state.exp_avg_sq:mul_(beta2)
          :add_(gradient:pow(2):mul(1 - beta2))
        local mu_t = beta1 * (1 - 0.5 * 0.96 ^ (step * decay))
        local mu_next = beta1 * (1 - 0.5 * 0.96 ^ ((step + 1) * decay))
        local m_hat = state.exp_avg:mul(mu_next / (1 - beta1 ^ (step + 1)))
          :add(gradient:mul((1 - mu_t) / (1 - beta1 ^ step)))
        local v_hat = state.exp_avg_sq:div(1 - beta2 ^ step)
        torch.no_grad(function()
          parameter:sub_(m_hat:div(v_hat:sqrt():add(eps)):mul(lr))
        end)
      end
    end
  end
  self:sync_lr()
  return self
end

return NAdam
