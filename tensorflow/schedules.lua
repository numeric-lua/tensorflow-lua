--
-- Pure Lua learning-rate schedules.  Each factory returns a function of the
-- zero-based step/epoch and never touches a graph.
--
local Schedules = {}

local function positive(value, name)
  if type(value) ~= "number" or value <= 0 then
    error("schedules." .. name .. " must be positive", 3)
  end
  return value
end

function Schedules.exponential_decay(initial_rate, decay_steps, decay_rate,
    staircase)
  positive(initial_rate, "exponential_decay initial_rate")
  positive(decay_steps, "exponential_decay decay_steps")
  positive(decay_rate, "exponential_decay decay_rate")
  return function(step)
    local exponent = (step or 0) / decay_steps
    if staircase then exponent = math.floor(exponent) end
    return initial_rate * (decay_rate ^ exponent)
  end
end

function Schedules.cosine_decay(initial_rate, decay_steps, alpha)
  positive(initial_rate, "cosine_decay initial_rate")
  positive(decay_steps, "cosine_decay decay_steps")
  alpha = alpha or 0
  if type(alpha) ~= "number" or alpha < 0 or alpha > 1 then
    error("schedules.cosine_decay alpha must be in [0, 1]", 3)
  end
  return function(step)
    local progress = math.min(1, (step or 0) / decay_steps)
    local cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return (initial_rate - alpha * initial_rate) * cosine + alpha * initial_rate
  end
end

function Schedules.polynomial_decay(initial_rate, decay_steps, final_rate,
    power)
  positive(initial_rate, "polynomial_decay initial_rate")
  positive(decay_steps, "polynomial_decay decay_steps")
  final_rate = final_rate or 0
  if type(final_rate) ~= "number" or final_rate < 0 then
    error("schedules.polynomial_decay final_rate must be non-negative", 3)
  end
  power = power or 1
  positive(power, "polynomial_decay power")
  return function(step)
    local progress = math.min(1, (step or 0) / decay_steps)
    return (initial_rate - final_rate) * ((1 - progress) ^ power) + final_rate
  end
end

function Schedules.piecewise_constant(initial_rate, boundaries, values)
  positive(initial_rate, "piecewise_constant initial_rate")
  if type(boundaries) ~= "table" or type(values) ~= "table" then
    error("schedules.piecewise_constant expects boundary and value tables", 3)
  end
  if #values ~= #boundaries + 1 then
    error("schedules.piecewise_constant needs one more value than boundary", 3)
  end
  for index = 1, #boundaries do
    if type(boundaries[index]) ~= "number" or boundaries[index] < 0 or
        (index > 1 and boundaries[index] <= boundaries[index - 1]) then
      error("schedules.piecewise_constant boundaries must increase", 3)
    end
  end
  for index = 1, #values do
    if type(values[index]) ~= "number" or values[index] < 0 then
      error("schedules.piecewise_constant values must be non-negative", 3)
    end
  end
  return function(step)
    step = step or 0
    for index = 1, #boundaries do
      if step < boundaries[index] then return values[index] end
    end
    return values[#values]
  end
end

function Schedules.constant(rate)
  positive(rate, "constant")
  return function() return rate end
end

local function non_negative(value, name)
  if type(value) ~= "number" or value < 0 then
    error("schedules." .. name .. " must be non-negative", 3)
  end
  return value
end

function Schedules.inverse_time_decay(initial_rate, decay_steps, decay_rate,
    staircase)
  positive(initial_rate, "inverse_time_decay initial_rate")
  positive(decay_steps, "inverse_time_decay decay_steps")
  positive(decay_rate, "inverse_time_decay decay_rate")
  return function(step)
    local progress = (step or 0) / decay_steps
    if staircase then progress = math.floor(progress) end
    return initial_rate / (1 + decay_rate * progress)
  end
end

function Schedules.natural_exp_decay(initial_rate, decay_steps, decay_rate,
    staircase)
  positive(initial_rate, "natural_exp_decay initial_rate")
  positive(decay_steps, "natural_exp_decay decay_steps")
  positive(decay_rate, "natural_exp_decay decay_rate")
  return function(step)
    local progress = (step or 0) / decay_steps
    if staircase then progress = math.floor(progress) end
    return initial_rate * math.exp(-decay_rate * progress)
  end
end

function Schedules.cosine_decay_restarts(initial_rate, first_decay_steps,
    t_mul, m_mul, alpha)
  positive(initial_rate, "cosine_decay_restarts initial_rate")
  positive(first_decay_steps, "cosine_decay_restarts first_decay_steps")
  t_mul = t_mul or 2
  m_mul = m_mul or 1
  positive(t_mul, "cosine_decay_restarts t_mul")
  positive(m_mul, "cosine_decay_restarts m_mul")
  alpha = alpha or 0
  if type(alpha) ~= "number" or alpha < 0 or alpha > 1 then
    error("schedules.cosine_decay_restarts alpha must be in [0, 1]", 3)
  end
  if t_mul < 1 then
    error("schedules.cosine_decay_restarts t_mul must be >= 1", 3)
  end
  return function(step)
    step = step or 0
    local start, length, rate = 0, first_decay_steps, initial_rate
    while step >= start + length do
      start = start + length
      length = length * t_mul
      rate = rate * m_mul
    end
    local progress = math.min(1, (step - start) / length)
    local cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return (rate - alpha * rate) * cosine + alpha * rate
  end
end

function Schedules.linear_cosine_decay(initial_rate, decay_steps, num_periods,
    alpha, beta)
  positive(initial_rate, "linear_cosine_decay initial_rate")
  positive(decay_steps, "linear_cosine_decay decay_steps")
  num_periods = num_periods or 0.5
  positive(num_periods, "linear_cosine_decay num_periods")
  alpha = non_negative(alpha or 0, "linear_cosine_decay alpha")
  beta = non_negative(beta or 0, "linear_cosine_decay beta")
  return function(step)
    local progress = math.min(1, (step or 0) / decay_steps)
    local cosine = 0.5 * (1 + math.cos(2 * math.pi * num_periods * progress))
    return initial_rate * ((1 - alpha) * (1 - progress) * cosine +
      beta * progress + alpha)
  end
end

function Schedules.cosine_decay_with_warmup(initial_rate, warmup_steps,
    decay_steps, alpha)
  positive(initial_rate, "cosine_decay_with_warmup initial_rate")
  non_negative(warmup_steps, "cosine_decay_with_warmup warmup_steps")
  positive(decay_steps, "cosine_decay_with_warmup decay_steps")
  if warmup_steps >= decay_steps then
    error("schedules.cosine_decay_with_warmup needs decay_steps > warmup_steps",
      3)
  end
  alpha = alpha or 0
  if type(alpha) ~= "number" or alpha < 0 or alpha > 1 then
    error("schedules.cosine_decay_with_warmup alpha must be in [0, 1]", 3)
  end
  local decay = Schedules.cosine_decay(initial_rate,
    decay_steps - warmup_steps, alpha)
  return function(step)
    step = step or 0
    if step < warmup_steps then
      if warmup_steps == 0 then return initial_rate end
      return initial_rate * step / warmup_steps
    end
    return decay(step - warmup_steps)
  end
end

return Schedules
