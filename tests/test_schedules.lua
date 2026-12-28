local tf = require("tensorflow")

test("exposes exponential, cosine, polynomial, and piecewise schedules", function()
  local exponential = tf.schedules.exponential_decay(1, 10, 0.5)
  assert_true(math.abs((exponential(0)) - (1)) <= (0))
  assert_true(math.abs((exponential(10)) - (0.5)) <= (1e-9))
  local staircase = tf.schedules.exponential_decay(1, 10, 0.5, true)
  assert_true(math.abs((staircase(9)) - (1)) <= (0))
  assert_true(math.abs((staircase(10)) - (0.5)) <= (0))

  local cosine = tf.schedules.cosine_decay(1, 10)
  assert_true(math.abs((cosine(0)) - (1)) <= (1e-9))
  assert_true(math.abs((cosine(10)) - (0)) <= (1e-9))

  local polynomial = tf.schedules.polynomial_decay(1, 10, 0, 2)
  assert_true(math.abs((polynomial(0)) - (1)) <= (0))
  assert_true(math.abs((polynomial(10)) - (0)) <= (0))

  local piecewise = tf.schedules.piecewise_constant(1, { 5, 10 }, { 1, 0.5, 0.1 })
  assert_true(math.abs((piecewise(4)) - (1)) <= (0))
  assert_true(math.abs((piecewise(5)) - (0.5)) <= (0))
  assert_true(math.abs((piecewise(20)) - (0.1)) <= (0))
end)

test("Sequential accepts a schedule as its learning rate", function()
  local model = tf.Sequential.new({ input_shape = { 1 } })
  model:add({ units = 1 })
  model:compile({
    optimizer = { type = "sgd",
      learning_rate = tf.schedules.exponential_decay(0.1, 2, 0.5) },
    loss = "mse",
  })
  local x = tf.tensor({ { 1 }, { 2 }, { 3 } })
  local y = tf.tensor({ { 2 }, { 4 }, { 6 } })
  local history = model:fit_tensor(x, y, { epochs = 3, batch_size = 2 })
  assert_eq(#history.loss, 3)
  x:destroy(); y:destroy(); model:close()
end)

test("exposes inverse, natural, restart, and warmup schedules", function()
  local inverse = tf.schedules.inverse_time_decay(1, 10, 0.5)
  assert_true(math.abs(inverse(0) - 1) < 1e-9)
  assert_true(math.abs(inverse(10) - 1 / 1.5) < 1e-9)

  local natural = tf.schedules.natural_exp_decay(1, 10, math.log(2))
  assert_true(math.abs(natural(0) - 1) < 1e-9)
  assert_true(math.abs(natural(10) - 0.5) < 1e-9)

  local restarts = tf.schedules.cosine_decay_restarts(1, 10, 2, 1)
  assert_true(math.abs(restarts(0) - 1) < 1e-9)
  assert_true(math.abs(restarts(10) - 1) < 1e-9)
  assert_true(math.abs(restarts(30) - 1) < 1e-9)

  local linear = tf.schedules.linear_cosine_decay(1, 10, 0.5)
  assert_true(math.abs(linear(0) - 1) < 1e-9)
  assert_true(math.abs(linear(10)) < 1e-9)

  local warmup = tf.schedules.cosine_decay_with_warmup(1, 5, 15)
  assert_true(math.abs(warmup(0)) < 1e-9)
  assert_true(math.abs(warmup(5) - 1) < 1e-9)
  assert_true(math.abs(warmup(15)) < 1e-9)
end)

test("exposes step, cyclic, one-cycle, and warmup schedules", function()
  local step = tf.schedules.step_decay(1, 10, 0.5)
  assert_true(math.abs(step(0) - 1) < 1e-9)
  assert_true(math.abs(step(10) - 0.5) < 1e-9)
  assert_true(math.abs(step(20) - 0.25) < 1e-9)

  local multi = tf.schedules.multi_step_decay(1, { 5, 10 }, 0.5)
  assert_true(math.abs(multi(4) - 1) < 1e-9)
  assert_true(math.abs(multi(5) - 0.5) < 1e-9)
  assert_true(math.abs(multi(10) - 0.25) < 1e-9)

  local cyclic = tf.schedules.cyclic_learning_rate(0.1, 0.2, 10)
  assert_true(math.abs(cyclic(0) - 0.1) < 1e-9)
  assert_true(math.abs(cyclic(10) - 0.2) < 1e-9)
  assert_true(math.abs(cyclic(20) - 0.1) < 1e-9)

  local one = tf.schedules.one_cycle(1, 10, 0.1, 0.01)
  assert_true(math.abs(one(0) - 0.1) < 1e-9)
  assert_true(math.abs(one(5) - 1) < 1e-9)
  assert_true(math.abs(one(10) - 0.01) < 1e-9)

  local warmup = tf.schedules.warmup_linear(1, 5, 15)
  assert_true(math.abs(warmup(0)) < 1e-9)
  assert_true(math.abs(warmup(5) - 1) < 1e-9)
  assert_true(math.abs(warmup(15)) < 1e-9)
end)

test("exposes linear, triangular, and warmup decays", function()
  local linear = tf.schedules.linear_decay(1, 10, 0)
  assert_true(math.abs(linear(0) - 1) < 1e-9)
  assert_true(math.abs(linear(5) - 0.5) < 1e-9)
  assert_true(math.abs(linear(10) - 0) < 1e-9)

  local triangular = tf.schedules.triangular_learning_rate(1, 10, 0)
  assert_true(math.abs(triangular(0) - 0) < 1e-9)
  assert_true(math.abs(triangular(5) - 1) < 1e-9)
  assert_true(math.abs(triangular(10) - 0) < 1e-9)
  assert_true(math.abs(triangular(15) - 1) < 1e-9)

  local triangular2 = tf.schedules.triangular2_learning_rate(1, 10, 0)
  assert_true(math.abs(triangular2(5) - 1) < 1e-9)
  assert_true(math.abs(triangular2(15) - 0.5) < 1e-9)

  local warmup = tf.schedules.warmup_constant(1, 4)
  assert_true(math.abs(warmup(0) - 0) < 1e-9)
  assert_true(math.abs(warmup(2) - 0.5) < 1e-9)
  assert_true(math.abs(warmup(8) - 1) < 1e-9)

  local decay = tf.schedules.exponential_decay_with_warmup(1, 4, 10, 0.5)
  assert_true(math.abs(decay(2) - 0.5) < 1e-9)
  assert_true(math.abs(decay(4) - 1) < 1e-9)
  assert_true(math.abs(decay(14) - 0.5) < 1e-9)
end)

test("exposes r-sqrt and Noam schedules", function()
  local decay = tf.schedules.r_sqrt_decay(1, 3)
  assert_true(math.abs(decay(0) - 1) < 1e-9)
  assert_true(math.abs(decay(3) - 1 / math.sqrt(2)) < 1e-9)
  local noam = tf.schedules.noam_schedule(4, 4)
  local peak = noam(4)
  assert_true(math.abs(peak - 4 ^ -0.5 * 4 ^ -0.5) < 1e-9)
  assert_true(noam(2) < peak)
  assert_true(noam(8) < peak)
end)
