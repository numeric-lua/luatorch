--
-- torch.optim.radam: rectified Adam.
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local RAdam = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
RAdam.__index = RAdam
RAdam.__name = "RAdam"
RAdam.__tostring = function(self) return self:format() end

function RAdam.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), RAdam)
  self.lr = options.lr or 1e-3
  local betas = options.betas or { 0.9, 0.999 }
  self.beta1, self.beta2 = betas[1], betas[2]
  self.eps = options.eps or 1e-8
  self.weight_decay = options.weight_decay or 0
  return self
end

function RAdam:step()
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
            state.exp_avg_sq = torch.zeros_like(parameter)
          end
          state.step = state.step + 1
          if weight_decay ~= 0 then
            gradient = gradient:add(parameter, weight_decay)
          end
          state.exp_avg:mul_(beta1):add_(gradient:mul(1 - beta1))
          state.exp_avg_sq:mul_(beta2):addcmul_(gradient, gradient, 1 - beta2)
          local rectification = 1 - beta2 ^ state.step
          local step_size = lr / (1 - beta1 ^ state.step)
          local update
          if rectification > 0 then
            local denominator = state.exp_avg_sq:sqrt()
              :div(math.sqrt(rectification)):add(eps)
            update = state.exp_avg:div(denominator):mul(step_size)
          else
            local denominator = state.exp_avg_sq:sqrt():add(eps)
            update = state.exp_avg:div(denominator):mul(lr)
          end
          parameter:sub_(update)
        end
      end
    end
  end)
  self:sync_lr()
  return self
end

return RAdam
