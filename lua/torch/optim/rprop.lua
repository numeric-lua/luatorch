--
-- torch.optim.rprop
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local Rprop = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
Rprop.__index = Rprop
Rprop.__name = "Rprop"
Rprop.__tostring = function(self) return self:format() end

function Rprop.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), Rprop)
  self.lr = options.lr or 1e-2
  self.etas = options.etas or { 0.5, 1.2 }
  self.step_sizes_min = options.step_sizes_min or 1e-6
  self.step_sizes_max = options.step_sizes_max or 50
  return self
end

function Rprop:step()
  torch.no_grad(function()
    for _, group in ipairs(self.param_groups) do
      local lr = group.lr or self.lr
      local etas = group.etas or self.etas
      local eta_minus, eta_plus = etas[1], etas[2]
      local minimum = group.step_sizes_min or self.step_sizes_min
      local maximum = group.step_sizes_max or self.step_sizes_max
      for _, parameter in ipairs(group.params) do
        local gradient = parameter:grad()
        if gradient then
          local state = self:state_for(parameter)
          if state.step_sizes == nil then
            state.step_sizes = torch.full_like(parameter, lr)
            state.prev_grad = torch.zeros_like(parameter)
          end
          local product = gradient:mul(state.prev_grad)
          local positive = product:gt(0)
          local negative = product:lt(0)
          state.step_sizes = torch.where(positive,
            state.step_sizes:mul(eta_plus):clamp_max(maximum),
            state.step_sizes)
          state.step_sizes = torch.where(negative,
            state.step_sizes:mul(eta_minus):clamp_min(minimum),
            state.step_sizes)
          local direction = torch.where(negative,
            torch.zeros_like(gradient), gradient)
          state.prev_grad = direction:clone()
          parameter:sub_(direction:sign():mul(state.step_sizes))
        end
      end
    end
  end)
  self:sync_lr()
  return self
end

return Rprop
