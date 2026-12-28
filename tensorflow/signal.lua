local Signal = {}

local function bessel_i0(x)
  local sum = 1
  local term = 1
  local k = 1
  while k <= 100 do
    term = term * (x * x / 4) / (k * k)
    sum = sum + term
    if math.abs(term) < 1e-12 * math.abs(sum) then break end
    k = k + 1
  end
  return sum
end

local function check_options(length, periodic, beta)
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 then
    error("window length must be a positive integer", 3)
  end
  if periodic ~= nil and type(periodic) ~= "boolean" then
    error("window periodic must be a boolean", 3)
  end
  if beta ~= nil and (type(beta) ~= "number" or beta < 0) then
    error("window beta must be a non-negative number", 3)
  end
end

function Signal.window_values(kind, length, periodic, beta, param)
  check_options(length, periodic, beta)
  if kind == "gaussian" and
      (type(param) ~= "number" or param <= 0) then
    error("gaussian window stddev must be positive", 3)
  end
  local values = {}
  if length == 1 then return { 1 } end
  local denominator = periodic and length or (length - 1)
  local scale = 2 * math.pi / denominator
  local kaiser_denominator
  if kind == "kaiser" then
    beta = beta or 0
    kaiser_denominator = bessel_i0(beta)
  end
  local gaussian_center = (length - 1) / 2
  local gaussian_sigma = (param or 0.5) * gaussian_center
  for i = 0, length - 1 do
    local value
    if kind == "hann" then
      value = 0.5 - 0.5 * math.cos(scale * i)
    elseif kind == "hamming" then
      value = 0.54 - 0.46 * math.cos(scale * i)
    elseif kind == "bartlett" then
      value = 1 - math.abs(2 * i / (length - 1) - 1)
    elseif kind == "blackman" then
      value = 0.42 - 0.5 * math.cos(scale * i) +
        0.08 * math.cos(2 * scale * i)
    elseif kind == "bartlett_hann" then
      value = 0.62 - 0.48 * math.abs(i / (length - 1) - 0.5) -
        0.38 * math.cos(scale * i)
    elseif kind == "bohman" then
      local ratio = math.abs(2 * i / (length - 1) - 1)
      value = (1 - ratio) * math.cos(math.pi * ratio) +
        math.sin(math.pi * ratio) / math.pi
    elseif kind == "nuttall" then
      value = 0.355768 - 0.487396 * math.cos(scale * i) +
        0.144232 * math.cos(2 * scale * i) -
        0.012604 * math.cos(3 * scale * i)
    elseif kind == "flat_top" then
      value = 0.21557895 - 0.41663158 * math.cos(scale * i) +
        0.277263158 * math.cos(2 * scale * i) -
        0.083578947 * math.cos(3 * scale * i) +
        0.006947368 * math.cos(4 * scale * i)
    elseif kind == "kaiser" then
      local ratio = 2 * i / (length - 1) - 1
      value = bessel_i0(beta * math.sqrt(math.max(0, 1 - ratio * ratio))) /
        kaiser_denominator
    elseif kind == "gaussian" then
      local offset = (i - gaussian_center) / gaussian_sigma
      value = math.exp(-0.5 * offset * offset)
    elseif kind == "vorbis" then
      value = math.sin(math.pi / 2 *
        math.sin(math.pi * (i + 0.5) / length) ^ 2)
    else
      error("unknown window kind: " .. tostring(kind), 3)
    end
    values[i + 1] = value
  end
  return values
end

local function non_negative_number(value, label)
  if type(value) ~= "number" or value < 0 then
    error(label .. " must be a non-negative number", 3)
  end
  return value
end

function Signal.hz_to_mel(frequency)
  non_negative_number(frequency, "hz_to_mel frequency")
  return 2595 * math.log(1 + frequency / 700) / math.log(10)
end

function Signal.mel_to_hz(mel)
  non_negative_number(mel, "mel_to_hz mel")
  return 700 * (10 ^ (mel / 2595) - 1)
end

function Signal.hz_to_mels(frequencies)
  if type(frequencies) ~= "table" then
    error("hz_to_mels expects a table of frequencies", 3)
  end
  local result = {}
  for index, frequency in ipairs(frequencies) do
    result[index] = Signal.hz_to_mel(frequency)
  end
  return result
end

function Signal.mels_to_hz(mels)
  if type(mels) ~= "table" then
    error("mels_to_hz expects a table of mel values", 3)
  end
  local result = {}
  for index, mel in ipairs(mels) do
    result[index] = Signal.mel_to_hz(mel)
  end
  return result
end

return Signal
