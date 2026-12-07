--
-- torch.optim.adadelta
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local Adadelta = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
Adadelta.__index = Adadelta
Adadelta.__name = "Adadelta"
Adadelta.__tostring = function(self) return self:format() end

function Adadelta.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), Adadelta)
  self.lr = options.lr or 1.0
  self.rho = options.rho or 0.9
  self.eps = options.eps or 1e-6
  self.weight_decay = options.weight_decay or 0
  return self
end

function Adadelta:step()
  torch.no_grad(function()
    for _, group in ipairs(self.param_groups) do
      local lr = group.lr or self.lr
      local rho = group.rho or self.rho
      local eps = group.eps or self.eps
      local weight_decay = group.weight_decay or self.weight_decay
      for _, parameter in ipairs(group.params) do
        local gradient = parameter:grad()
        if gradient then
          local state = self:state_for(parameter)
          if state.step == nil then
            state.step = 0
            state.square_avg = torch.zeros_like(parameter)
            state.acc_delta = torch.zeros_like(parameter)
          end
          state.step = state.step + 1
          local grad = gradient
          if weight_decay ~= 0 then
            grad = gradient:add(parameter, weight_decay)
          end
          state.square_avg:mul_(rho):addcmul_(grad, grad, 1 - rho)
          local delta = state.acc_delta:add(eps):sqrt()
            :div(state.square_avg:add(eps):sqrt()):mul(grad)
          state.acc_delta:mul_(rho):addcmul_(delta, delta, 1 - rho)
          parameter:sub_(delta:mul(lr))
        end
      end
    end
  end)
  self:sync_lr()
  return self
end

return Adadelta
