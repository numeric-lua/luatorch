--
-- torch.optim.LBFGS: limited-memory BFGS with a backtracking line search.
--
local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")

local LBFGS = setmetatable({}, {
  __index = Optimizer,
  __call = function(c, ...) return c.new(...) end,
})
LBFGS.__index = LBFGS
LBFGS.__name = "LBFGS"
LBFGS.__tostring = function(self) return self:format() end

local function flatten(parameters)
  local pieces = {}
  for index = 1, #parameters do
    pieces[index] = parameters[index]:reshape(parameters[index]:numel())
  end
  return torch.cat(pieces)
end

local function set_flat(parameters, vector)
  torch.no_grad(function()
    local offset = 0
    for index = 1, #parameters do
      local parameter = parameters[index]
      local count = parameter:numel()
      if count > 0 then
        parameter:copy_(vector:narrow(1, offset + 1, count)
          :reshape(parameter:sizes()))
      end
      offset = offset + count
    end
  end)
end

local function dot(first, second)
  return first:mul(second):sum():item()
end

function LBFGS.new(params, options)
  if type(options) == "number" then options = { lr = options } end
  options = options or {}
  local self = setmetatable(Optimizer.new(params, options), LBFGS)
  self.lr = options.lr or 1
  self.max_iter = options.max_iter or 20
  self.max_eval = options.max_eval or 1.25 * self.max_iter
  self.tolerance_grad = options.tolerance_grad or 1e-7
  self.tolerance_change = options.tolerance_change or 1e-9
  self.history_size = options.history_size or 10
  self.history = { s = {}, y = {}, rho = {} }
  return self
end

function LBFGS:step(closure)
  if type(closure) ~= "function" then
    error("LBFGS:step expects a closure returning the loss", 2)
  end
  local loss = closure()
  if not torch.is_tensor(loss) or loss:numel() ~= 1 then
    error("LBFGS closure must return a scalar Tensor loss", 2)
  end
  local parameters = self.params
  local old_loss = loss:item()
  local old_flat = flatten(parameters)
  local gradient_parts = {}
  for index = 1, #parameters do
    local gradient = parameters[index]:grad()
    gradient_parts[index] = gradient and gradient:reshape(parameters[index]:numel())
      or torch.zeros(parameters[index]:numel())
  end
  local gradient = torch.cat(gradient_parts)
  local gradient_norm = math.sqrt(dot(gradient, gradient))
  if gradient_norm <= self.tolerance_grad then return loss end

  local direction
  local s_history, y_history, rho_history = self.history.s, self.history.y,
    self.history.rho
  if #s_history == 0 then
    direction = gradient:mul(-1)
  else
    local q = gradient:clone()
    local alphas = {}
    for index = #s_history, 1, -1 do
      alphas[index] = rho_history[index] * dot(s_history[index], q)
      q:sub_(y_history[index]:mul(alphas[index]))
    end
    local scale = dot(s_history[#s_history], y_history[#y_history]) /
      math.max(dot(y_history[#y_history], y_history[#y_history]), 1e-12)
    local r = q:mul(scale)
    for index = 1, #s_history do
      local beta = rho_history[index] * dot(y_history[index], r)
      r:add_(s_history[index]:mul(alphas[index] - beta))
    end
    direction = r:mul(-1)
  end

  local slope = dot(gradient, direction)
  if slope >= 0 then direction = gradient:mul(-1); slope = -gradient_norm ^ 2 end

  local step = self.lr
  local accepted = false
  local new_flat, new_gradient, new_loss
  for _ = 1, math.max(1, math.floor(self.max_eval)) do
    local candidate = old_flat:add(direction:mul(step))
    set_flat(parameters, candidate)
    local candidate_loss = closure()
    if torch.is_tensor(candidate_loss) then
      local value = candidate_loss:item()
      local parts = {}
      for index = 1, #parameters do
        local g = parameters[index]:grad()
        parts[index] = g and g:reshape(parameters[index]:numel())
          or torch.zeros(parameters[index]:numel())
      end
      local candidate_gradient = torch.cat(parts)
      if value <= old_loss + 1e-4 * step * slope then
        accepted = true
        new_flat, new_gradient, new_loss = candidate, candidate_gradient, value
        break
      end
    end
    step = step * 0.5
  end
  if not accepted then
    set_flat(parameters, old_flat)
    return loss
  end

  local s = new_flat:sub(old_flat)
  local y = new_gradient:sub(gradient)
  local curvature = dot(s, y)
  if curvature > 1e-12 then
    table.insert(s_history, s)
    table.insert(y_history, y)
    table.insert(rho_history, 1 / curvature)
    while #s_history > self.history_size do
      table.remove(s_history, 1)
      table.remove(y_history, 1)
      table.remove(rho_history, 1)
    end
  end
  self.last_loss = new_loss
  return torch.tensor(new_loss)
end

return LBFGS
