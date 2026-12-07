--
-- torch.signal: window functions for spectral analysis.
--
-- Loaded from torch/init.lua; require torch only when a window is built.
local function get_torch() return require("torch") end

local M = { windows = {} }

local function check_length(n)
  if type(n) ~= "number" or n % 1 ~= 0 or n < 1 then
    error("window length must be a positive integer", 3)
  end
  return n
end

local function build(n, fn, periodic)
  if periodic == nil then periodic = true end
  local denominator = periodic and n or math.max(n - 1, 1)
  local values = {}
  for index = 1, n do
    local position = index - 1
    values[index] = fn(position, denominator, n)
  end
  return get_torch().tensor(values, { dtype = 0 })
end

function M.windows.hann(n, options)
  check_length(n)
  options = options or {}
  return build(n, function(i, denominator)
    return 0.5 - 0.5 * math.cos(2 * math.pi * i / denominator)
  end, options.periodic)
end

function M.windows.hamming(n, options)
  check_length(n)
  options = options or {}
  return build(n, function(i, denominator)
    return 0.54 - 0.46 * math.cos(2 * math.pi * i / denominator)
  end, options.periodic)
end

function M.windows.blackman(n, options)
  check_length(n)
  options = options or {}
  return build(n, function(i, denominator)
    return 0.42 - 0.5 * math.cos(2 * math.pi * i / denominator) +
      0.08 * math.cos(4 * math.pi * i / denominator)
  end, options.periodic)
end

function M.windows.bartlett(n, options)
  check_length(n)
  options = options or {}
  return build(n, function(i, denominator)
    return 1 - math.abs(2 * i / denominator - 1)
  end, options.periodic)
end

function M.windows.cosine(n, options)
  check_length(n)
  options = options or {}
  return build(n, function(i, denominator)
    return math.sin(math.pi * i / denominator)
  end, options.periodic)
end

function M.windows.gaussian(n, std, options)
  check_length(n)
  if type(std) ~= "number" or std <= 0 then
    error("gaussian window std must be positive", 3)
  end
  options = options or {}
  local centered = options.sym == true
  local denominator = (options.periodic == false or centered) and
    math.max(n - 1, 1) or n
  local center = (n - 1) / 2
  return build(n, function(i)
    return math.exp(-0.5 * ((i - center) / (std * center)) ^ 2)
  end, options.periodic)
end

return M
