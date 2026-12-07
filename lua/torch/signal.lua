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

local function bessel_i0(x)
  local sum, term = 1, 1
  for order = 1, 30 do
    term = term * (x / (2 * order)) ^ 2
    sum = sum + term
    if term < 1e-16 * sum then break end
  end
  return sum
end

function M.windows.kaiser(n, beta, options)
  check_length(n)
  if type(beta) ~= "number" or beta < 0 then
    error("kaiser beta must be non-negative", 3)
  end
  options = options or {}
  local denominator = options.periodic == false and math.max(n - 1, 1) or n
  local normalizer = bessel_i0(beta)
  return build(n, function(i)
    local ratio = 2 * i / denominator - 1
    return bessel_i0(beta * math.sqrt(math.max(1 - ratio * ratio, 0))) /
      normalizer
  end, options.periodic)
end

function M.windows.tukey(n, alpha, options)
  check_length(n)
  alpha = alpha or 0.5
  if type(alpha) ~= "number" or alpha < 0 or alpha > 1 then
    error("tukey alpha must be in [0, 1]", 3)
  end
  options = options or {}
  local denominator = options.periodic == false and math.max(n - 1, 1) or n
  return build(n, function(i)
    local position = i / denominator
    if alpha == 0 then return 1 end
    if position < alpha / 2 then
      return 0.5 * (1 + math.cos(math.pi * (2 * position / alpha - 1)))
    elseif position > 1 - alpha / 2 then
      return 0.5 * (1 + math.cos(math.pi * (2 * position / alpha - 2 / alpha + 1)))
    end
    return 1
  end, options.periodic)
end

function M.windows.nuttall(n, options)
  check_length(n)
  options = options or {}
  return build(n, function(i, denominator)
    local angle = 2 * math.pi * i / denominator
    return 0.355768 - 0.487396 * math.cos(angle) +
      0.144232 * math.cos(2 * angle) - 0.012604 * math.cos(3 * angle)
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

-- Short-time Fourier transform ------------------------------------------------

local function check_stft_args(n_fft, hop_length, win_length)
  check_length(n_fft)
  hop_length = hop_length or math.floor(n_fft / 4)
  win_length = win_length or n_fft
  if type(hop_length) ~= "number" or hop_length < 1 or hop_length % 1 ~= 0 then
    error("stft hop_length must be a positive integer", 3)
  end
  if type(win_length) ~= "number" or win_length < 1 or win_length % 1 ~= 0 or
      win_length > n_fft then
    error("stft win_length must be in 1..n_fft", 3)
  end
  return hop_length, win_length
end

local function pad_signal(input, pad, mode)
  if pad == 0 then return input end
  local last = input:dim()
  local n = input:size(last)
  local torch = get_torch()
  if mode == "constant" then
    local left = input:narrow(last, 1, pad):clone():zero_()
    local right = input:narrow(last, 1, pad):clone():zero_()
    return torch.cat({ left, input, right }, last)
  end
  if mode ~= "reflect" then
    error("stft pad_mode must be 'reflect' or 'constant'", 3)
  end
  if pad >= n then
    error("stft input is too short for reflect padding", 3)
  end
  local left = input:narrow(last, 2, pad):flip(last)
  local right = input:narrow(last, n - pad, pad):flip(last)
  return torch.cat({ left, input, right }, last)
end

local function make_window(n_fft, win_length, window)
  local torch = get_torch()
  local result
  if window == nil then
    result = torch.ones(n_fft)
  else
    if not torch.is_tensor(window) or window:dim() ~= 1 then
      error("stft window must be a 1-D Tensor", 3)
    end
    if window:numel() ~= win_length then
      error("stft window length must match win_length", 3)
    end
    if win_length == n_fft then
      result = window:clone()
    else
      result = torch.zeros(n_fft)
      local offset = math.floor((n_fft - win_length) / 2)
      result:narrow(1, offset + 1, win_length):copy_(window)
    end
  end
  return result
end

local function pair_to_complex(pair)
  local torch = get_torch()
  local last = pair:dim()
  return torch.complex(pair:select(last, 1), pair:select(last, 2))
end

function M.stft(input, n_fft, hop_length, win_length, window, center,
    pad_mode, normalized, onesided)
  local torch = get_torch()
  if not torch.is_tensor(input) or (input:dim() ~= 1 and input:dim() ~= 2) then
    error("stft expects a 1-D or [batch, time] Tensor", 3)
  end
  if not input:is_floating_point() or input:is_complex() then
    error("stft expects a real floating-point Tensor", 3)
  end
  hop_length, win_length = check_stft_args(n_fft, hop_length, win_length)
  window = make_window(n_fft, win_length, window)
  local pad = center == false and 0 or math.floor(n_fft / 2)
  if input:size(input:dim()) + 2 * pad < n_fft then
    error("stft input is shorter than n_fft", 3)
  end
  local mode = pad_mode or "reflect"
  local padded = pad_signal(input, pad, mode)
  local frames = {}
  local count = math.floor((padded:size(padded:dim()) - n_fft) / hop_length) + 1
  if count < 1 then error("stft input is shorter than n_fft", 3) end
  local norm = normalized and "ortho" or nil
  for frame = 1, count do
    local start = (frame - 1) * hop_length + 1
    local slice = padded:narrow(padded:dim(), start, n_fft):mul(window)
    local pair
    if onesided == false then
      pair = torch.fft.fft(slice, n_fft, slice:dim(), norm)
    else
      pair = torch.fft.rfft(slice, n_fft, slice:dim(), norm)
    end
    frames[#frames + 1] = pair_to_complex(pair)
  end
  return torch.stack(frames, input:dim() + 1)
end

function M.istft(input, n_fft, hop_length, win_length, window, center,
    normalized, length)
  local torch = get_torch()
  if not torch.is_tensor(input) or not input:is_complex() then
    error("istft expects a complex Tensor", 3)
  end
  if input:dim() ~= 2 and input:dim() ~= 3 then
    error("istft expects [freq, frames] or [batch, freq, frames]", 3)
  end
  hop_length, win_length = check_stft_args(n_fft, hop_length, win_length)
  window = make_window(n_fft, win_length, window)
  local pad = center == false and 0 or math.floor(n_fft / 2)
  local frames = input:size(input:dim())
  local total = (frames - 1) * hop_length + n_fft
  local norm = normalized and "ortho" or nil
  local function reconstruct(batch)
    local signal = torch.zeros(total)
    local weights = torch.zeros(total)
    for frame = 1, frames do
      local spectrum = batch == nil and input:select(2, frame)
        or input:select(1, batch):select(2, frame)
      local value = torch.fft.irfft(spectrum, n_fft, 1, norm)
      local start = (frame - 1) * hop_length + 1
      signal:narrow(1, start, n_fft):add_(value:mul(window))
      weights:narrow(1, start, n_fft):add_(window:pow(2))
    end
    signal:div_(weights:clamp_min(1e-8))
    if pad > 0 then
      signal = signal:narrow(1, pad + 1, total - 2 * pad)
    end
    if length ~= nil then
      if type(length) ~= "number" or length < 1 or length % 1 ~= 0 then
        error("istft length must be a positive integer", 3)
      end
      if length <= signal:numel() then
        signal = signal:narrow(1, 1, length)
      else
        signal = torch.cat({ signal, torch.zeros(length - signal:numel()) })
      end
    end
    return signal
  end
  if input:dim() == 2 then return reconstruct(nil) end
  local results = {}
  for batch = 1, input:size(1) do results[batch] = reconstruct(batch) end
  return torch.stack(results, 1)
end

-- Spectrogram / mel -----------------------------------------------------------

function M.spectrogram(input, n_fft, hop_length, win_length, window, center,
    pad_mode, normalized, onesided, power)
  local spectrum = M.stft(input, n_fft, hop_length, win_length, window,
    center, pad_mode, normalized, onesided)
  if power == nil then power = 2 end
  if power == 0 then return spectrum end
  local real, imag = spectrum:real(), spectrum:imag()
  local magnitude = real:mul(real):add(imag:mul(imag))
  if power == 1 then return magnitude:sqrt() end
  if power ~= 2 then
    error("spectrogram power must be 0, 1 or 2", 3)
  end
  return magnitude
end

local function hz_to_mel(hz) return 2595 * math.log10(1 + hz / 700) end
local function mel_to_hz(mel) return 700 * (10 ^ (mel / 2595) - 1) end

function M.melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm)
  local torch = get_torch()
  if type(n_freqs) ~= "number" or n_freqs < 1 or n_freqs % 1 ~= 0 then
    error("melscale_fbanks n_freqs must be a positive integer", 3)
  end
  if type(n_mels) ~= "number" or n_mels < 1 or n_mels % 1 ~= 0 then
    error("melscale_fbanks n_mels must be a positive integer", 3)
  end
  if type(sample_rate) ~= "number" or sample_rate <= 0 then
    error("melscale_fbanks sample_rate must be positive", 3)
  end
  f_min = f_min or 0
  f_max = f_max or sample_rate / 2
  if f_max <= f_min then
    error("melscale_fbanks f_max must exceed f_min", 3)
  end
  local mel_min, mel_max = hz_to_mel(f_min), hz_to_mel(f_max)
  local points = {}
  for index = 1, n_mels + 2 do
    local mel = mel_min + (mel_max - mel_min) * (index - 1) / (n_mels + 1)
    points[index] = hz_to_mel(mel_to_hz(mel))
  end
  local filters = torch.zeros(n_freqs, n_mels)
  for bin = 1, n_freqs do
    local hz = (bin - 1) * (sample_rate / 2) / math.max(n_freqs - 1, 1)
    local mel = hz_to_mel(hz)
    for filter = 1, n_mels do
      local left, center, right = points[filter], points[filter + 1],
        points[filter + 2]
      local weight = 0
      if mel >= left and mel <= center then
        weight = (mel - left) / math.max(center - left, 1e-12)
      elseif mel > center and mel <= right then
        weight = (right - mel) / math.max(right - center, 1e-12)
      end
      filters:set(bin, filter, weight)
    end
  end
  if norm == "slaney" then
    for filter = 1, n_mels do
      local area = 0
      for bin = 1, n_freqs do area = area + filters:get(bin, filter) end
      if area > 0 then
        for bin = 1, n_freqs do
          filters:set(bin, filter, filters:get(bin, filter) * 2 / area)
        end
      end
    end
  end
  return filters
end

function M.mel_spectrogram(input, n_mels, n_fft, hop_length, win_length,
    window, center, pad_mode, normalized, onesided, sample_rate, f_min, f_max)
  local torch = get_torch()
  local spectrum = M.spectrogram(input, n_fft, hop_length, win_length, window,
    center, pad_mode, normalized, onesided, 2)
  sample_rate = sample_rate or 16000
  local freq_dim = spectrum:dim() - 1
  local filters = M.melscale_fbanks(spectrum:size(freq_dim), f_min, f_max,
    n_mels, sample_rate)
  if spectrum:dim() == 2 then
    return filters:t():matmul(spectrum)
  end
  return spectrum:matmul(filters):transpose(spectrum:dim() - 1, spectrum:dim())
end

function M.amplitude_to_db(input, multiplier, amin, top_db)
  local torch = get_torch()
  if not torch.is_tensor(input) then
    error("amplitude_to_db expects a Tensor", 3)
  end
  multiplier = multiplier or 10
  amin = amin or 1e-10
  local result = input:clamp_min(amin):log():mul(multiplier / math.log(10))
  if top_db ~= nil then
    result = result:clamp_min(result:max():item() - top_db)
  end
  return result
end

function M.resample(input, n, dim)
  local torch = get_torch()
  if not torch.is_tensor(input) then
    error("resample expects a Tensor", 3)
  end
  if input:is_complex() or not input:is_floating_point() then
    error("resample expects a real floating-point Tensor", 3)
  end
  if input:dim() ~= 1 and input:dim() ~= 2 then
    error("resample currently supports 1-D and 2-D tensors", 3)
  end
  if type(n) ~= "number" or n < 1 or n % 1 ~= 0 then
    error("resample length must be a positive integer", 3)
  end
  dim = dim or input:dim()
  if dim < 0 then dim = input:dim() + dim + 1 end
  if dim < 1 or dim > input:dim() then
    error("resample dimension out of range", 3)
  end
  local m = input:size(dim)
  local half_in = math.floor(m / 2) + 1
  local half_out = math.floor(n / 2) + 1
  local pair = torch.fft.rfft(input, m, dim, "backward")
  local shape = {}
  for index = 1, pair:dim() - 1 do shape[index] = pair:size(index) end
  shape[#shape] = half_out
  shape[#shape + 1] = 2
  local out = torch.zeros(shape, { dtype = pair:dtype() })
  local keep = math.min(half_in, half_out)
  out:narrow(pair:dim() - 1, 1, keep):copy_(
    pair:narrow(pair:dim() - 1, 1, keep))
  local complex = torch.complex(out:select(pair:dim(), 1),
    out:select(pair:dim(), 2))
  local result = torch.fft.irfft(complex, n, dim, "backward")
  return result:mul(n / m)
end

function M.griffin_lim(magnitude, n_fft, hop_length, win_length, window,
    n_iter, momentum, center, pad_mode)
  local torch = get_torch()
  if not torch.is_tensor(magnitude) or magnitude:is_complex() then
    error("griffin_lim expects a real magnitude Tensor", 3)
  end
  if magnitude:dim() ~= 2 and magnitude:dim() ~= 3 then
    error("griffin_lim expects [freq, frames] or [batch, freq, frames]", 3)
  end
  if magnitude:min():item() < 0 then
    error("griffin_lim magnitude must be non-negative", 3)
  end
  n_iter = n_iter or 32
  momentum = momentum or 0.99
  if type(n_iter) ~= "number" or n_iter < 1 or n_iter % 1 ~= 0 then
    error("griffin_lim n_iter must be a positive integer", 3)
  end
  if type(momentum) ~= "number" or momentum < 0 or momentum >= 1 then
    error("griffin_lim momentum must be in [0, 1)", 3)
  end
  local phase = torch.zeros_like(magnitude)
  local previous = torch.zeros_like(magnitude)
  local waveform
  for _ = 1, n_iter do
    local real = magnitude:mul(phase:cos())
    local imag = magnitude:mul(phase:sin())
    local complex = torch.complex(real, imag)
    waveform = M.istft(complex, n_fft, hop_length, win_length, window, center)
    local rebuilt = M.stft(waveform, n_fft, hop_length, win_length, window,
      center, pad_mode)
    local next_phase = torch.atan2(rebuilt:imag(), rebuilt:real())
    next_phase = next_phase:sub(next_phase:sub(phase):mul(momentum))
    previous, phase = phase, next_phase
  end
  local real = magnitude:mul(phase:cos())
  local imag = magnitude:mul(phase:sin())
  return M.istft(torch.complex(real, imag), n_fft, hop_length, win_length,
    window, center)
end

M.power_to_db = M.amplitude_to_db

return M
