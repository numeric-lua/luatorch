--
-- torch.optim.asgd: averaged stochastic gradient descent.
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local ASGD = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
ASGD.__index = ASGD
ASGD.__name = "ASGD"
ASGD.__tostring = function(self) return self:format() end

function ASGD.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), ASGD)
  self.lr = options.lr or 1e-2
  self.lambd = options.lambd or 1e-4
  self.alpha = options.alpha or 0.75
  self.t0 = options.t0 or 1e6
  self.weight_decay = options.weight_decay or 0
  return self
end

function ASGD:step()
  torch.no_grad(function()
    for _, group in ipairs(self.param_groups) do
      local lr = group.lr or self.lr
      local lambd = group.lambd or self.lambd
      local alpha = group.alpha or self.alpha
      local t0 = group.t0 or self.t0
      local weight_decay = group.weight_decay or self.weight_decay
      for _, parameter in ipairs(group.params) do
        local gradient = parameter:grad()
        if gradient then
          local state = self:state_for(parameter)
          if state.step == nil then
            state.step = 0
            state.ax = parameter:clone()
            state.eta = lr
            state.mu = 1
          end
          state.step = state.step + 1
          if weight_decay ~= 0 then
            gradient = gradient:add(parameter, weight_decay)
          end
          state.eta = lr / (1 + lambd * lr * state.step) ^ alpha
          parameter:sub_(gradient:mul(state.eta))
          state.mu = 1 / math.max(1, state.step - t0)
          state.ax:mul_(1 - state.mu):add_(parameter:mul(state.mu))
        end
      end
    end
  end)
  self:sync_lr()
  return self
end

return ASGD
