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

function Signal.window_values(kind, length, periodic, beta)
  check_options(length, periodic, beta)
  local values = {}
  if length == 1 then return { 1 } end
  local denominator = periodic and length or (length - 1)
  local scale = 2 * math.pi / denominator
  local kaiser_denominator
  if kind == "kaiser" then
    beta = beta or 0
    kaiser_denominator = bessel_i0(beta)
  end
  for i = 0, length - 1 do
    local value
    if kind == "hann" then
      value = 0.5 - 0.5 * math.cos(scale * i)
    elseif kind == "hamming" then
      value = 0.54 - 0.46 * math.cos(scale * i)
    elseif kind == "kaiser" then
      local ratio = 2 * i / (length - 1) - 1
      value = bessel_i0(beta * math.sqrt(math.max(0, 1 - ratio * ratio))) /
        kaiser_denominator
    else
      error("unknown window kind: " .. tostring(kind), 3)
    end
    values[i + 1] = value
  end
  return values
end

return Signal
