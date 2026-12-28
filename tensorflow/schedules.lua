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

function Schedules.step_decay(initial_rate, step_size, gamma)
  positive(initial_rate, "step_decay initial_rate")
  positive(step_size, "step_decay step_size")
  positive(gamma, "step_decay gamma")
  return function(step)
    return initial_rate * (gamma ^ math.floor((step or 0) / step_size))
  end
end

function Schedules.multi_step_decay(initial_rate, milestones, gamma)
  positive(initial_rate, "multi_step_decay initial_rate")
  positive(gamma, "multi_step_decay gamma")
  if type(milestones) ~= "table" or #milestones == 0 then
    error("multi_step_decay requires milestones", 3)
  end
  for i = 1, #milestones do
    if type(milestones[i]) ~= "number" or milestones[i] < 0 or
        (i > 1 and milestones[i] <= milestones[i - 1]) then
      error("multi_step_decay milestones must increase", 3)
    end
  end
  return function(step)
    step = step or 0
    local drops = 0
    for i = 1, #milestones do
      if step >= milestones[i] then drops = drops + 1 end
    end
    return initial_rate * (gamma ^ drops)
  end
end

function Schedules.cyclic_learning_rate(initial_rate, max_rate, step_size)
  positive(initial_rate, "cyclic_learning_rate initial_rate")
  positive(max_rate, "cyclic_learning_rate max_rate")
  positive(step_size, "cyclic_learning_rate step_size")
  if max_rate < initial_rate then
    error("cyclic_learning_rate max_rate must be >= initial_rate", 3)
  end
  return function(step)
    local position = (step or 0) / step_size
    local triangle = 1 - math.abs(position - 2 * math.floor(position / 2) - 1)
    return initial_rate + (max_rate - initial_rate) * triangle
  end
end

function Schedules.one_cycle(max_rate, total_steps, start_rate, end_rate)
  positive(max_rate, "one_cycle max_rate")
  positive(total_steps, "one_cycle total_steps")
  start_rate = start_rate or max_rate * 0.1
  end_rate = end_rate or max_rate * 0.01
  non_negative(start_rate, "one_cycle start_rate")
  non_negative(end_rate, "one_cycle end_rate")
  if start_rate > max_rate or end_rate > max_rate then
    error("one_cycle rates must not exceed max_rate", 3)
  end
  local midpoint = total_steps / 2
  return function(step)
    step = math.min(total_steps, math.max(0, step or 0))
    if step <= midpoint then
      return start_rate + (max_rate - start_rate) * (step / midpoint)
    end
    local progress = (step - midpoint) / (total_steps - midpoint)
    local cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return end_rate + (max_rate - end_rate) * cosine
  end
end

function Schedules.warmup_linear(initial_rate, warmup_steps, decay_steps)
  positive(initial_rate, "warmup_linear initial_rate")
  non_negative(warmup_steps, "warmup_linear warmup_steps")
  positive(decay_steps, "warmup_linear decay_steps")
  if warmup_steps >= decay_steps then
    error("warmup_linear needs decay_steps > warmup_steps", 3)
  end
  return function(step)
    step = step or 0
    if step < warmup_steps then
      if warmup_steps == 0 then return initial_rate end
      return initial_rate * step / warmup_steps
    end
    local progress = math.min(1, (step - warmup_steps) /
      (decay_steps - warmup_steps))
    return initial_rate * (1 - progress)
  end
end

function Schedules.linear_decay(initial_rate, decay_steps, final_rate)
  positive(initial_rate, "linear_decay initial_rate")
  positive(decay_steps, "linear_decay decay_steps")
  final_rate = final_rate or 0
  if type(final_rate) ~= "number" or final_rate < 0 then
    error("linear_decay final_rate must be non-negative", 3)
  end
  return function(step)
    local progress = math.min(1, math.max(0, (step or 0) / decay_steps))
    return initial_rate + (final_rate - initial_rate) * progress
  end
end

function Schedules.triangular_learning_rate(max_rate, cycle_size, min_rate)
  positive(max_rate, "triangular_learning_rate max_rate")
  positive(cycle_size, "triangular_learning_rate cycle_size")
  min_rate = min_rate or 0
  non_negative(min_rate, "triangular_learning_rate min_rate")
  if min_rate > max_rate then
    error("triangular_learning_rate min_rate cannot exceed max_rate", 3)
  end
  return function(step)
    local position = (step or 0) % cycle_size
    local fraction = position / cycle_size
    local scale = fraction <= 0.5 and 2 * fraction or 2 * (1 - fraction)
    return min_rate + (max_rate - min_rate) * scale
  end
end

function Schedules.triangular2_learning_rate(max_rate, cycle_size, min_rate)
  positive(max_rate, "triangular2_learning_rate max_rate")
  positive(cycle_size, "triangular2_learning_rate cycle_size")
  min_rate = min_rate or 0
  non_negative(min_rate, "triangular2_learning_rate min_rate")
  if min_rate > max_rate then
    error("triangular2_learning_rate min_rate cannot exceed max_rate", 3)
  end
  return function(step)
    step = step or 0
    local cycle = math.floor(step / cycle_size)
    local peak = max_rate / (2 ^ cycle)
    local fraction = (step % cycle_size) / cycle_size
    local scale = fraction <= 0.5 and 2 * fraction or 2 * (1 - fraction)
    return min_rate + (peak - min_rate) * scale
  end
end

function Schedules.warmup_constant(initial_rate, warmup_steps)
  positive(initial_rate, "warmup_constant initial_rate")
  non_negative(warmup_steps, "warmup_constant warmup_steps")
  return function(step)
    step = step or 0
    if step >= warmup_steps then return initial_rate end
    if warmup_steps == 0 then return initial_rate end
    return initial_rate * step / warmup_steps
  end
end

function Schedules.exponential_decay_with_warmup(initial_rate, warmup_steps,
    decay_steps, decay_rate)
  positive(initial_rate, "exponential_decay_with_warmup initial_rate")
  non_negative(warmup_steps, "exponential_decay_with_warmup warmup_steps")
  positive(decay_steps, "exponential_decay_with_warmup decay_steps")
  positive(decay_rate, "exponential_decay_with_warmup decay_rate")
  return function(step)
    step = step or 0
    if step < warmup_steps then
      if warmup_steps == 0 then return initial_rate end
      return initial_rate * step / warmup_steps
    end
    return initial_rate *
      (decay_rate ^ ((step - warmup_steps) / decay_steps))
  end
end

function Schedules.r_sqrt_decay(initial_rate, decay_steps)
  positive(initial_rate, "r_sqrt_decay initial_rate")
  positive(decay_steps, "r_sqrt_decay decay_steps")
  return function(step)
    return initial_rate / math.sqrt(1 + (step or 0) / decay_steps)
  end
end

function Schedules.noam_schedule(model_dim, warmup_steps, scale)
  positive(model_dim, "noam_schedule model_dim")
  positive(warmup_steps, "noam_schedule warmup_steps")
  scale = scale or 1
  positive(scale, "noam_schedule scale")
  return function(step)
    local position = math.max(1, step or 0)
    local inv_sqrt = position ^ -0.5
    local linear = position * (warmup_steps ^ -1.5)
    return scale * (model_dim ^ -0.5) * math.min(inv_sqrt, linear)
  end
end

function Schedules.polynomial_decay_with_warmup(initial_rate, warmup_steps,
    decay_steps, final_rate, power)
  positive(initial_rate, "polynomial_decay_with_warmup initial_rate")
  non_negative(warmup_steps, "polynomial_decay_with_warmup warmup_steps")
  positive(decay_steps, "polynomial_decay_with_warmup decay_steps")
  final_rate = final_rate or 0
  non_negative(final_rate, "polynomial_decay_with_warmup final_rate")
  power = power or 1
  positive(power, "polynomial_decay_with_warmup power")
  if warmup_steps >= decay_steps then
    error("polynomial_decay_with_warmup needs decay_steps > warmup_steps", 3)
  end
  return function(step)
    step = step or 0
    if step < warmup_steps then
      if warmup_steps == 0 then return initial_rate end
      return initial_rate * step / warmup_steps
    end
    local progress = math.min(1, (step - warmup_steps) /
      (decay_steps - warmup_steps))
    return (initial_rate - final_rate) * ((1 - progress) ^ power) + final_rate
  end
end

function Schedules.exponential_decay_restarts(initial_rate, first_decay_steps,
    t_mul, m_mul, decay_rate)
  positive(initial_rate, "exponential_decay_restarts initial_rate")
  positive(first_decay_steps, "exponential_decay_restarts first_decay_steps")
  t_mul = t_mul or 2
  m_mul = m_mul or 1
  decay_rate = decay_rate or 0.5
  if t_mul < 1 then
    error("exponential_decay_restarts t_mul must be >= 1", 3)
  end
  positive(m_mul, "exponential_decay_restarts m_mul")
  positive(decay_rate, "exponential_decay_restarts decay_rate")
  return function(step)
    step = step or 0
    local start, length, rate = 0, first_decay_steps, initial_rate
    while step >= start + length do
      start = start + length
      length = length * t_mul
      rate = rate * m_mul
    end
    local progress = (step - start) / length
    return rate * (decay_rate ^ progress)
  end
end

return Schedules
