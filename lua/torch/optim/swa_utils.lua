--
-- Stochastic weight averaging utilities.
--
local torch = require("torch")
local Module = require("torch.nn.module")

local M = {}

function M.get_swa_avg_fn()
  return function(averaged, new_value, count)
    return averaged:mul(count - 1):add(new_value):div(count)
  end
end

function M.get_ema_avg_fn(decay)
  decay = decay or 0.999
  return function(averaged, new_value)
    return averaged:mul(decay):add(new_value:mul(1 - decay))
  end
end

function M.get_swa_multi_avg_fn()
  return function(averaged, new_value, count)
    local result = averaged:clone()
    result:mul_(count - 1):add_(new_value):div_(count)
    return result
  end
end

function M.get_ema_multi_avg_fn(decay)
  decay = decay or 0.999
  return function(averaged, new_value)
    return averaged:mul(decay):add(new_value:mul(1 - decay))
  end
end

local AveragedModel = Module.class("AveragedModel")

function AveragedModel.new(model, avg_fn)
  local self = setmetatable(Module.new(), AveragedModel)
  self.module = model
  self.avg_fn = avg_fn or M.get_swa_avg_fn()
  self.n_averaged = 0
  self._average = nil
  return self
end

function AveragedModel:update_parameters(model)
  local named = model:named_parameters()
  self.n_averaged = self.n_averaged + 1
  if self._average == nil then self._average = {} end
  for name, parameter in pairs(named) do
    local current = self._average[name]
    if current == nil then
      self._average[name] = parameter:detach():clone()
    else
      self._average[name] = self.avg_fn(current, parameter:detach(),
        self.n_averaged)
    end
  end
  return self
end

function AveragedModel:forward(...)
  if self._average == nil then return self.module(...) end
  local saved = {}
  for name, value in pairs(self._average) do
    local parameter = self.module:get_parameter(name)
    saved[name] = parameter:detach():clone()
    torch.no_grad(function() parameter:copy_(value) end)
  end
  local ok, result = pcall(function(...) return self.module(...) end, ...)
  for name, value in pairs(saved) do
    local parameter = self.module:get_parameter(name)
    torch.no_grad(function() parameter:copy_(value) end)
  end
  if not ok then error(result, 2) end
  return result
end

function M.update_bn(loader, model)
  model:train()
  local function run(batch)
    local input = torch.is_tensor(batch) and batch or batch[1]
    model(input)
  end
  if type(loader) == "function" then
    loader(run)
  else
    for _, batch in ipairs(loader) do run(batch) end
  end
  return model
end

M.AveragedModel = AveragedModel

return M
