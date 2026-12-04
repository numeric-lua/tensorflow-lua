local tf = require("tensorflow")

test("trains a linear regression graph end to end", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", nil, "x")
  local target = tf.placeholder(graph, "float32", nil, "target")
  local w = tf.variable(graph, 0, "w")
  local b = tf.variable(graph, 0, "b")
  local prediction = tf.add(graph, tf.mul(graph, x, w.read, "wx"), b.read,
    "prediction")
  local error = tf.sub(graph, prediction, target, "error")
  local squared = tf.square(graph, error, "squared")
  local axis = tf.constant(graph, { 0 }, "axis", "int32")
  local mean = graph:new_operation("Mean", "loss")
  mean:add_input(squared)
  mean:add_input(axis)
  mean:set_type("T", "float32")
  mean:set_type("Tidx", "int32")
  mean:set_bool("keep_dims", false)
  local loss = mean:finish()
  local updates = tf.train.gradient_descent(graph, loss, { w, b }, 0.05,
    "train")
  local session = tf.Session.new(graph)
  session:run({}, {}, { w.initializer, b.initializer })
  local xs = { 0, 1, 2, 3 }
  local ys = { 1, 3, 5, 7 }
  for _ = 1, 300 do session:run({ [x] = xs, [target] = ys }, {}, updates) end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.15,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.2,
    tostring(result[2]:totable()))
  session:close()
end)

test("trains linear regression with Adam", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", nil, "ax")
  local target = tf.placeholder(graph, "float32", nil, "atarget")
  local w = tf.variable(graph, 0, "aw")
  local b = tf.variable(graph, 0, "ab")
  local prediction = tf.add(graph, tf.mul(graph, x, w.read, "awx"), b.read,
    "aprediction")
  local error = tf.sub(graph, prediction, target, "aerror")
  local squared = tf.square(graph, error, "asquared")
  local axis = tf.constant(graph, { 0 }, "aaxis", "int32")
  local mean = graph:new_operation("Mean", "aloss")
  mean:add_input(squared); mean:add_input(axis)
  mean:set_type("T", "float32"); mean:set_type("Tidx", "int32")
  mean:set_bool("keep_dims", false)
  local loss = mean:finish()
  local updates, _, state = tf.train.adam(graph, loss, { w, b },
    { learning_rate = 0.1 })
  local session = tf.Session.new(graph)
  session:run({}, {}, { w.initializer, b.initializer, state.initializers[1],
    state.initializers[2], state.initializers[3], state.initializers[4],
    state.initializers[5], state.initializers[6] })
  local xs = { 0, 1, 2, 3 }
  local ys = { 1, 3, 5, 7 }
  for _ = 1, 250 do session:run({ [x] = xs, [target] = ys }, {}, updates) end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.2,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.25,
    tostring(result[2]:totable()))
  session:close()
end)

test("supports Adam Nesterov momentum and clipping", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, 5, "an_v")
  local square = graph:new_operation("Square", "an_loss")
  square:add_input(variable.read)
  square:set_type("T", "float32")
  local loss = square:finish()
  local updates, _, state = tf.train.adam(graph, loss, { variable },
    { learning_rate = 0.1, nesterov = true, clipvalue = 1, name = "AN" })
  assert_eq(graph:attribute("AN/update_1", "use_nesterov"), true)
  local session = tf.Session.new(graph)
  local init = { variable.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  session:run({}, {}, updates)
  local result = session:run({}, { variable.read })[1]:totable()
  assert_true(math.abs(result - 4.81) < 1e-3, tostring(result))
  assert_error(function()
    tf.train.adam(graph, loss, { variable }, { nesterov = "yes" })
  end, "boolean")
  assert_error(function()
    tf.train.adam(graph, loss, { variable }, { clipvalue = 0 })
  end, "positive")
  session:close()
end)

local function weight_decay_problem(name)
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, 5, name .. "_v")
  local zero = tf.constant(graph, 0, name .. "_zero", "float32")
  local loss = tf.mul(graph, variable.read, zero, name .. "_loss")
  return graph, variable, loss
end

test("applies decoupled weight decay to SGD and momentum", function()
  local graph, variable, loss = weight_decay_problem("sgdw")
  local updates = tf.train.gradient_descent(graph, loss, { variable }, 0.1,
    "SGDW", { weight_decay = 0.1 })
  assert_eq(graph:attribute("SGDW/wd_1/weight_decay", "T"), "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  session:run({}, {}, updates)
  local value = session:run({}, { variable.read })[1]:totable()
  assert_true(math.abs(value - 4.95) < 1e-5, tostring(value))
  session:close()

  local graph2, variable2, loss2 = weight_decay_problem("momentumw")
  local updates2, _, state2 = tf.train.momentum(graph2, loss2, { variable2 },
    { learning_rate = 0.1, momentum = 0, weight_decay = 0.2, name = "MW" })
  assert_eq(graph2:attribute("MW/wd_1/weight_decay", "T"), "float32")
  local session2 = tf.Session.new(graph2)
  local init = { variable2.initializer }
  for _, initializer in ipairs(state2.initializers) do
    init[#init + 1] = initializer
  end
  session2:run({}, {}, init)
  session2:run({}, {}, updates2)
  local value2 = session2:run({}, { variable2.read })[1]:totable()
  assert_true(math.abs(value2 - 4.9) < 1e-5, tostring(value2))
  session2:close()

  local graph3, variable3, loss3 = weight_decay_problem("bad_decay")
  assert_error(function()
    tf.train.gradient_descent(graph3, loss3, { variable3 }, 0.1, "BadDecay",
      { weight_decay = -1 })
  end, "non-negative")
end)

test("applies decoupled weight decay to adaptive optimizers", function()
  local optimizers = {
    { "adamax", "AXW" },
    { "rmsprop", "RPW" },
    { "centered_rmsprop", "CRPW" },
  }
  for _, optimizer in ipairs(optimizers) do
    local graph, variable, loss = weight_decay_problem("wd_" .. optimizer[1])
    local updates, _, state = tf.train[optimizer[1]](graph, loss, { variable },
      { learning_rate = 0.01, weight_decay = 0.1, name = optimizer[2] })
    assert_eq(graph:attribute(optimizer[2] .. "/wd_1/weight_decay", "T"),
      "float32")
    local session = tf.Session.new(graph)
    local init = { variable.initializer }
    for _, initializer in ipairs(state.initializers) do
      init[#init + 1] = initializer
    end
    session:run({}, {}, init)
    session:run({}, {}, updates)
    local value = session:run({}, { variable.read })[1]:totable()
    assert_true(math.abs(value - 4.995) < 1e-5, tostring(value))
    session:close()
  end
end)

test("applies exponential moving averages", function()
  local graph, variable = weight_decay_problem("ema")
  local state = tf.train.exponential_moving_average(graph, { variable }, 0.5,
    { name = "EMA" })
  local ten = tf.constant(graph, 10, "ema_ten", "float32")
  local set_desc = graph:new_operation("Assign", "ema_set")
  set_desc:add_input(variable.ref)
  set_desc:add_input(ten)
  set_desc:set_type("T", "float32")
  set_desc:set_bool("use_locking", true)
  local set = set_desc:finish()
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  session:run({}, {}, state.initializers)
  assert_eq(state.averages[1].read.oper ~= nil, true)
  assert_eq(session:run({}, { state.averages[1].read })[1]:totable(), 5)
  session:run({}, {}, { set })
  session:run({}, {}, state.updates)
  local average = session:run({}, { state.averages[1].read })[1]:totable()
  assert_true(math.abs(average - 7.5) < 1e-6, tostring(average))
  assert_error(function()
    tf.train.exponential_moving_average(graph, { variable }, 1.5)
  end, "between 0 and 1")
  session:close()
end)

test("accumulates and averages gradients over steps", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { 0, 0 }, "acc_v")
  local gradient = tf.constant(graph, { 2, 4 }, "acc_grad", "float32")
  local state = tf.train.gradient_accumulation(graph, { variable },
    { gradient }, 2, { name = "ACC" })
  local session = tf.Session.new(graph)
  local init = { variable.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  session:run({}, {}, state.accumulate)
  assert_eq(table.concat(session:run({}, { state.gradients[1] })[1]:totable(),
    ","), "1,2")
  session:run({}, {}, state.accumulate)
  assert_eq(table.concat(session:run({}, { state.gradients[1] })[1]:totable(),
    ","), "2,4")
  session:run({}, {}, state.reset)
  assert_eq(table.concat(session:run({}, { state.gradients[1] })[1]:totable(),
    ","), "0,0")
  assert_error(function()
    tf.train.gradient_accumulation(graph, { variable }, { gradient }, 0)
  end, "positive")
  assert_error(function()
    tf.train.gradient_accumulation(graph, { variable }, {}, 1)
  end, "match")
  session:close()
end)

test("applies precomputed gradients through named optimizers", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { 0, 0 }, "ag_v")
  local gradient = tf.constant(graph, { 1, 2 }, "ag_grad", "float32")
  local updates = tf.train.apply_gradients("sgd", graph, { variable },
    { gradient }, { learning_rate = 0.5, name = "AG" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  session:run({}, {}, updates)
  assert_eq(table.concat(session:run({}, { variable.read })[1]:totable(), ","),
    "-0.5,-1")
  assert_error(function()
    tf.train.apply_gradients("sgd", graph, { variable }, {}, {})
  end, "non-empty")
  assert_error(function()
    tf.train.apply_gradients("sgd", graph, { variable }, { 1 }, {})
  end, "graph output")
  session:close()
end)

test("applies decoupled weight decay to accumulator optimizers", function()
  local optimizers = {
    { "adagrad", "AGW" },
    { "adadelta", "ADW" },
    { "proximal_adagrad", "PAW" },
    { "ftrl", "FTRLW" },
  }
  for _, optimizer in ipairs(optimizers) do
    local graph = tf.Graph.new()
    local variable = tf.variable(graph, 5, "wd2_" .. optimizer[1])
    local loss = tf.square(graph, variable.read, "wd2_loss_" .. optimizer[1])
    local updates, _, state = tf.train[optimizer[1]](graph, loss, { variable },
      { learning_rate = 0.01, weight_decay = 0.1, name = optimizer[2] })
    assert_eq(graph:attribute(optimizer[2] .. "/wd_1/weight_decay", "T"),
      "float32")
    local session = tf.Session.new(graph)
    local init = { variable.initializer }
    for _, initializer in ipairs(state.initializers) do
      init[#init + 1] = initializer
    end
    session:run({}, {}, init)
    session:run({}, {}, updates)
    local value = session:run({}, { variable.read })[1]:totable()
    assert_true(value == value and value < 5 and value > 4.9,
      tostring(value))
    session:close()
  end
end)

test("saves and restores variable values", function()
  local path = os.tmpname()
  local graph = tf.Graph.new()
  local v = tf.variable(graph, 3.5, "ckpt_v")
  local session = tf.Session.new(graph)
  session:run({}, {}, { v.initializer })
  tf.save_checkpoint(session, path, { { name = "ckpt_v", variable = v } })
  session:close()

  local graph2 = tf.Graph.new()
  local v2 = tf.variable(graph2, 0, "ckpt_v")
  local restore = tf.load_checkpoint(graph2, path, { { name = "ckpt_v",
    variable = v2 } })
  local session2 = tf.Session.new(graph2)
  session2:run({}, {}, restore)
  assert_eq(session2:run({}, { v2.read })[1]:totable(), 3.5)
  session2:close()
  os.remove(path)
end)

test("reads portable checkpoint metadata", function()
  local path = os.tmpname()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { 1, 2, 3 }, "meta_v")
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  tf.save_checkpoint(session, path, { { name = "meta_v",
    variable = variable } })
  session:close()
  local metadata = tf.checkpoint_metadata(path)
  assert_eq(metadata.meta_v.dtype, "float32")
  assert_eq(table.concat(metadata.meta_v.shape, ","), "3")
  assert_eq(metadata.meta_v.bytes, 12)
  assert_error(function() tf.checkpoint_metadata(path .. ".missing") end,
    "cannot open")
  os.remove(path)
end)

test("rejects portable checkpoint shape mismatches", function()
  local path = os.tmpname()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { 1, 2, 3 }, "shape_v")
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  tf.save_checkpoint(session, path, { { name = "shape_v",
    variable = variable } })
  session:close()
  local graph2 = tf.Graph.new()
  local wrong = tf.variable(graph2, { 1, 2 }, "shape_v")
  assert_error(function()
    tf.load_checkpoint(graph2, path, { { name = "shape_v",
      variable = wrong } })
  end, "shape mismatch")
  os.remove(path)
end)

test("writes and restores a native TensorFlow V2 checkpoint", function()
  local prefix = "/tmp/tf-lua-save-v2/ckpt"
  os.execute("rm -rf /tmp/tf-lua-save-v2")
  local graph = tf.Graph.new()
  local v = tf.variable(graph, 4.25, "native_v")
  local session = tf.Session.new(graph)
  session:run({}, {}, { v.initializer })
  local save = tf.save_v2(graph, prefix, { { name = "native_v",
    variable = v } })
  session:run({}, {}, { save })
  session:close()
  local reader = tf.CheckpointReader.new(prefix)
  local names = reader:variables()
  local name
  for _, candidate in ipairs(names) do
    if candidate:find("native_v", 1, true) then name = candidate end
  end
  assert_true(name ~= nil, "native checkpoint variable missing")
  local saved = reader:tensor(name):totable()
  if type(saved) == "table" then saved = saved[1] end
  assert_eq(saved, 4.25)
  reader:close()

  local graph2 = tf.Graph.new()
  local v2 = tf.variable(graph2, 0, "native_v")
  local restore = tf.restore_v2(graph2, prefix,
    { { name = "native_v", variable = v2 } })
  local session2 = tf.Session.new(graph2)
  session2:run({}, {}, restore)
  assert_eq(session2:run({}, { v2.read })[1]:totable(), 4.25)
  session2:close()
  os.execute("rm -rf /tmp/tf-lua-save-v2")
end)

test("trains linear regression with RMSProp", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", nil, "rx")
  local target = tf.placeholder(graph, "float32", nil, "rtarget")
  local w = tf.variable(graph, 0, "rw")
  local b = tf.variable(graph, 0, "rb")
  local prediction = tf.add(graph, tf.mul(graph, x, w.read, "rwx"), b.read,
    "rprediction")
  local loss = tf.reduce_mean(graph,
    tf.square(graph, tf.sub(graph, prediction, target, "rerror"), "rsquared"),
    { 0 }, "rloss")
  local updates, _, state = tf.train.rmsprop(graph, loss, { w, b },
    { learning_rate = 0.05 })
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  local xs = { 0, 1, 2, 3 }
  local ys = { 1, 3, 5, 7 }
  for _ = 1, 500 do session:run({ [x] = xs, [target] = ys }, {}, updates) end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.25,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  session:close()
end)

local function linear_problem()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", nil, "lx")
  local target = tf.placeholder(graph, "float32", nil, "ltarget")
  local w = tf.variable(graph, 0, "lw")
  local b = tf.variable(graph, 0, "lb")
  local prediction = tf.add(graph, tf.mul(graph, x, w.read, "lwx"), b.read,
    "lprediction")
  local loss = tf.reduce_mean(graph,
    tf.square(graph, tf.sub(graph, prediction, target, "lerror"), "lsquared"),
    { 0 }, "lloss")
  return graph, x, target, w, b, loss
end

test("routes rmsprop centered option to centered rmsprop", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.rmsprop(graph, loss, { w, b },
    { learning_rate = 0.01, centered = true, name = "CR" })
  assert_eq(graph:operation_info("CR/update_1").op_type,
    "ApplyCenteredRMSProp")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  local value = session:run({}, { w.read })[1]:totable()
  assert_true(value == value, tostring(value))
  assert_error(function()
    tf.train.rmsprop(graph, loss, { w, b }, { centered = "yes" })
  end, "boolean")
  session:close()
end)

test("trains linear regression with AMSGrad", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.amsgrad(graph, loss, { w, b },
    { learning_rate = 0.05, name = "AMS" })
  assert_eq(graph:operation_info("AMS/update_1").op_type, "Assign")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 500 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  assert_error(function()
    tf.train.amsgrad(graph, loss, { w, b }, { beta1 = 1.5 })
  end, "beta1")
  assert_error(function()
    tf.train.amsgrad(graph, loss, { w, b }, { epsilon = 0 })
  end, "epsilon")
  session:close()
end)

test("trains linear regression with NAdam", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.nadam(graph, loss, { w, b },
    { learning_rate = 0.05, name = "NAD" })
  assert_eq(graph:operation_info("NAD/update_1").op_type, "Assign")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 500 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  assert_error(function()
    tf.train.nadam(graph, loss, { w, b }, { beta2 = 1.5 })
  end, "beta2")
  assert_error(function()
    tf.train.nadam(graph, loss, { w, b }, { epsilon = 0 })
  end, "epsilon")
  session:close()
end)

test("trains linear regression with RAdam", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.radam(graph, loss, { w, b },
    { learning_rate = 0.05, name = "RAD" })
  assert_eq(graph:operation_info("RAD/update_1").op_type, "Assign")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 500 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  assert_error(function()
    tf.train.radam(graph, loss, { w, b }, { beta1 = 1.5 })
  end, "beta1")
  assert_error(function()
    tf.train.radam(graph, loss, { w, b }, { epsilon = 0 })
  end, "epsilon")
  session:close()
end)

test("trains linear regression with Lion", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.lion(graph, loss, { w, b },
    { learning_rate = 0.01, name = "LION" })
  assert_eq(graph:operation_info("LION/update_1").op_type, "Assign")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 1000 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  assert_error(function()
    tf.train.lion(graph, loss, { w, b }, { beta1 = 1.5 })
  end, "beta1")
  session:close()
end)

test("trains linear regression with Yogi", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.yogi(graph, loss, { w, b },
    { learning_rate = 0.05, name = "YOGI" })
  assert_eq(graph:operation_info("YOGI/update_1").op_type, "Assign")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 500 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  assert_error(function()
    tf.train.yogi(graph, loss, { w, b }, { beta2 = 1.5 })
  end, "beta2")
  assert_error(function()
    tf.train.yogi(graph, loss, { w, b }, { epsilon = 0 })
  end, "epsilon")
  session:close()
end)

test("trains linear regression with LAMB", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", nil, "lamb_x")
  local target = tf.placeholder(graph, "float32", nil, "lamb_target")
  local w = tf.variable(graph, 0.5, "lamb_w")
  local b = tf.variable(graph, 0.5, "lamb_b")
  local prediction = tf.add(graph,
    tf.mul(graph, x, w.read, "lamb_wx"), b.read, "lamb_prediction")
  local loss = tf.reduce_mean(graph,
    tf.square(graph, tf.sub(graph, prediction, target, "lamb_error"),
      "lamb_squared"), { 0 }, "lamb_loss")
  local updates, _, state = tf.train.lamb(graph, loss, { w, b },
    { learning_rate = 0.05, name = "LAMB" })
  assert_eq(graph:operation_info("LAMB/update_1").op_type, "Assign")
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 1000 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  assert_error(function()
    tf.train.lamb(graph, loss, { w, b }, { beta1 = 1.5 })
  end, "beta1")
  assert_error(function()
    tf.train.lamb(graph, loss, { w, b }, { epsilon = 0 })
  end, "epsilon")
  session:close()
end)

test("synchronizes lookahead variables", function()
  local graph = tf.Graph.new()
  local fast = tf.variable(graph, 2, "lookahead_fast")
  local slow = tf.variable(graph, 0, "lookahead_slow")
  local targets = tf.train.lookahead(graph, { fast }, { slow }, 0.5,
    "LOOKAHEAD")
  local session = tf.Session.new(graph)
  session:run({}, {}, { fast.initializer, slow.initializer })
  session:run({}, {}, targets)
  local result = session:run({}, { fast.read, slow.read })
  assert_true(math.abs(result[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 1) < 1e-6)
  assert_error(function()
    tf.train.lookahead(graph, { fast }, {}, 0.5)
  end, "matching")
  session:close()
end)

test("applies weight decay in adaptive optimizers", function()
  for _, kind in ipairs({ "lion", "yogi", "nadam", "radam", "amsgrad" }) do
    local graph = tf.Graph.new()
    local variable = tf.variable(graph, 10, "wd_v_" .. kind)
    local zero = tf.constant(graph, 0, "wd_zero_" .. kind, "float32")
    local updates, _, state = tf.train[kind](graph, nil, { variable }, {
      gradients = { zero },
      learning_rate = 0.1,
      weight_decay = 0.5,
      name = "WD_" .. kind,
    })
    local session = tf.Session.new(graph)
    local init = { variable.initializer }
    for _, initializer in ipairs(state.initializers) do
      init[#init + 1] = initializer
    end
    session:run({}, {}, init)
    session:run({}, {}, updates)
    local value = session:run({}, { variable.read })[1]:totable()
    assert_true(math.abs(value - 9.5) < 1e-6, tostring(value))
    session:close()
  end
  for _, kind in ipairs({ "lion", "yogi", "nadam", "radam", "amsgrad" }) do
    assert_error(function()
      local graph = tf.Graph.new()
      local variable = tf.variable(graph, 1, "wd_bad_" .. kind)
      tf.train[kind](graph, nil, { variable }, {
        gradients = { tf.constant(graph, 0, "wd_bad_zero_" .. kind) },
        weight_decay = -1,
      })
    end, "non-negative")
  end
end)

test("trains with named optimizer entrypoints", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates = tf.train.sgd(graph, loss, { w, b },
    { learning_rate = 0.05 })
  local session = tf.Session.new(graph)
  session:run({}, {}, { w.initializer, b.initializer })
  for _ = 1, 200 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read })[1]:totable()
  assert_true(math.abs(result - 2) < 0.4, tostring(result))
  session:close()

  local graph2, x2, target2, w2, b2, loss2 = linear_problem()
  local updates2, _, state2 = tf.train.optimizer("adam", graph2, loss2,
    { w2, b2 }, { learning_rate = 0.05 })
  local init = { w2.initializer, b2.initializer }
  for _, initializer in ipairs(state2.initializers) do
    init[#init + 1] = initializer
  end
  local session2 = tf.Session.new(graph2)
  session2:run({}, {}, init)
  session2:run({ [x2] = { 0, 1, 2, 3 }, [target2] = { 1, 3, 5, 7 } }, {},
    updates2)
  local value = session2:run({}, { w2.read })[1]:totable()
  assert_true(value == value and value < 1)
  assert_error(function()
    tf.train.optimizer("not_an_optimizer", graph2, loss2, { w2 }, {})
  end, "unknown optimizer")
  session2:close()
end)

test("trains sgd with momentum and nesterov", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.sgd(graph, loss, { w, b },
    { learning_rate = 0.05, momentum = 0.9, nesterov = true,
      name = "SGDN" })
  assert_eq(graph:attribute("SGDN/update_1", "use_nesterov"), true)
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, initializer in ipairs(state.initializers) do
    init[#init + 1] = initializer
  end
  session:run({}, {}, init)
  for _ = 1, 300 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read })[1]:totable()
  assert_true(math.abs(result - 2) < 0.4, tostring(result))
  session:close()
end)

test("trains linear regression with Adagrad", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.adagrad(graph, loss, { w, b },
    { learning_rate = 0.5 })
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  for _ = 1, 500 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  session:close()
end)

test("trains linear regression with momentum", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.momentum(graph, loss, { w, b },
    { learning_rate = 0.05, momentum = 0.9 })
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  for _ = 1, 500 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.3,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  session:close()
end)

test("supports Nesterov momentum and value clipping", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, 5, "nm_v")
  local square = graph:new_operation("Square", "nm_loss")
  square:add_input(variable.read)
  square:set_type("T", "float32")
  local loss = square:finish()
  local updates, gradients, state = tf.train.momentum(graph, loss, { variable },
    { learning_rate = 0.1, momentum = 0, nesterov = true, clipvalue = 1,
      name = "NM" })
  assert_eq(#updates, 1)
  assert_eq(#gradients, 1)
  assert_eq(graph:attribute("NM/update_1", "use_nesterov"), true)
  local session = tf.Session.new(graph)
  local init = { variable.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  session:run({}, {}, updates)
  local result = session:run({}, { variable.read })[1]:totable()
  assert_true(math.abs(result - 4.9) < 1e-5, tostring(result))
  assert_error(function()
    tf.train.momentum(graph, loss, { variable }, { nesterov = "yes" })
  end, "boolean")
  assert_error(function()
    tf.train.momentum(graph, loss, { variable }, { clipvalue = 0 })
  end, "positive")
  session:close()
end)

test("rejects corrupt or incomplete checkpoints", function()
  local path = os.tmpname()
  local file = assert(io.open(path, "wb"))
  file:write("not a checkpoint")
  file:close()
  assert_error(function() tf.load_checkpoint(tf.Graph.new(), path, {}) end)
  os.remove(path)

  local graph = tf.Graph.new()
  local v = tf.variable(graph, 0, "missing_v")
  local session = tf.Session.new(graph)
  session:run({}, {}, { v.initializer })
  local good = os.tmpname()
  tf.save_checkpoint(session, good, { { name = "missing_v", variable = v } })
  session:close()
  local graph2 = tf.Graph.new()
  local other = tf.variable(graph2, 0, "other_v")
  assert_error(function()
    tf.load_checkpoint(graph2, good, { { name = "other_v", variable = other } })
  end, "no variable")
  os.remove(good)
end)

test("writes and reads multiple native checkpoint dtypes", function()
  local prefix = "/tmp/tf-lua-multi-v2/ckpt"
  os.execute("rm -rf /tmp/tf-lua-multi-v2")
  local graph = tf.Graph.new()
  local a = tf.variable(graph, 1.5, "a", { dtype = "float32" })
  local b = tf.variable(graph, 7, "b", { dtype = "int32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { a.initializer, b.initializer })
  session:run({}, {}, { tf.save_v2(graph, prefix, {
    { name = "a", variable = a }, { name = "b", variable = b } }) })
  session:close()
  local reader = tf.CheckpointReader.new(prefix)
  local float_value = reader:tensor("a"):totable()
  local int_value = reader:tensor("b"):totable()
  assert_eq(float_value, 1.5)
  assert_eq(int_value, 7)
  reader:close()
  os.execute("rm -rf /tmp/tf-lua-multi-v2")
end)

test("uses a reusable native Saver", function()
  local prefix = "/tmp/tf-lua-saver/ckpt"
  os.execute("rm -rf /tmp/tf-lua-saver")
  local graph = tf.Graph.new()
  local w = tf.variable(graph, 2.5, "saved_w")
  local saver = tf.train.Saver.new(graph, { { name = "saved_w",
    variable = w } })
  assert_eq(saver:names()[1], "saved_w")
  local session = tf.Session.new(graph)
  session:run({}, {}, { w.initializer })
  saver:save(session, prefix)
  assert_eq(tf.train.Saver.exists(prefix), true)
  assert_eq(tf.train.Saver.exists(prefix .. "-missing"), false)
  assert_error(function() tf.train.Saver.exists("") end, "non-empty")
  session:close()

  local graph2 = tf.Graph.new()
  local w2 = tf.variable(graph2, 0, "saved_w")
  local saver2 = tf.train.Saver.new(graph2, { { name = "saved_w",
    variable = w2 } })
  local session2 = tf.Session.new(graph2)
  saver2:restore(session2, prefix)
  assert_eq(session2:run({}, { w2.read })[1]:totable(), 2.5)
  session2:close()
  os.execute("rm -rf /tmp/tf-lua-saver")
end)

test("validates reusable Saver entries", function()
  local graph = tf.Graph.new()
  local v = tf.variable(graph, 1, "saver_meta_v")
  local saver = tf.train.Saver.new(graph, {
    { name = "left", variable = v },
    { name = "right", variable = v },
  })
  assert_eq(saver:size(), 2)
  assert_eq(table.concat(saver:names(), ","), "left,right")
  local metadata = saver:metadata()
  assert_eq(#metadata, 2)
  assert_eq(metadata[1].name, "left")
  assert_eq(metadata[1].dtype, "float32")
  assert_eq(#metadata[1].shape, 0)
  assert_eq(saver:has("right"), true)
  assert_eq(saver:has("missing"), false)
  assert_eq(saver:entry("left").name, "left")
  assert_eq(saver:entry("missing"), nil)
  assert_eq(saver:variable("left").name, "saver_meta_v")
  assert_eq(saver:variable("missing"), nil)
  assert_error(function()
    tf.train.Saver.new(graph, {
      { name = "same", variable = v },
      { name = "same", variable = v },
    })
  end, "duplicated")
  assert_error(function()
    tf.train.Saver.new(graph, { { name = "", variable = v } })
  end, "missing a name")
end)

test("trains with Adam weight decay", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.adamw(graph, loss, { w, b },
    { learning_rate = 0.05, weight_decay = 0.01, clipvalue = 0.5 })
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  for _ = 1, 300 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.4)
  session:close()
end)

test("trains linear regression with Adadelta", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.adadelta(graph, loss, { w, b },
    { learning_rate = 10.0 })
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  for _ = 1, 2000 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.2,
    tostring(result[1]:totable()))
  session:close()
end)

test("applies a finite Ftrl update", function()
  local graph = tf.Graph.new()
  local v = tf.variable(graph, 1, "ftrl_v")
  local square = graph:new_operation("Square", "ftrl_loss")
  square:add_input(v.read)
  square:set_type("T", "float32")
  local loss = square:finish()
  local updates, _, state = tf.train.ftrl(graph, loss, { v },
    { learning_rate = 0.1 })
  local session = tf.Session.new(graph)
  local init = { v.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  session:run({}, {}, updates)
  local value = session:run({}, { v.read })[1]:totable()
  assert_true(type(value) == "number" and value > 0 and value < 1,
    tostring(value))
  session:close()
end)

test("applies a finite ProximalAdagrad update", function()
  local graph = tf.Graph.new()
  local v = tf.variable(graph, 1, "prox_v")
  local square = graph:new_operation("Square", "prox_loss")
  square:add_input(v.read); square:set_type("T", "float32")
  local loss = square:finish()
  local updates, _, state = tf.train.proximal_adagrad(graph, loss, { v },
    { learning_rate = 0.1 })
  local session = tf.Session.new(graph)
  local init = { v.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  session:run({}, {}, updates)
  local value = session:run({}, { v.read })[1]:totable()
  assert_true(type(value) == "number" and value > 0 and value < 1,
    tostring(value))
  session:close()
end)

test("applies a finite CenteredRMSProp update", function()
  local graph = tf.Graph.new()
  local v = tf.variable(graph, 1, "crms_v")
  local square = graph:new_operation("Square", "crms_loss")
  square:add_input(v.read); square:set_type("T", "float32")
  local loss = square:finish()
  local updates, _, state = tf.train.centered_rmsprop(graph, loss, { v },
    { learning_rate = 0.01 })
  local session = tf.Session.new(graph)
  local init = { v.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  session:run({}, {}, updates)
  local value = session:run({}, { v.read })[1]:totable()
  assert_true(type(value) == "number" and value > 0 and value < 1,
    tostring(value))
  session:close()
end)

local function clipping_problem(name)
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, 0, name, { dtype = "float32" })
  local ten = tf.constant(graph, 10, name .. "/ten", "float32")
  local shifted = tf.sub(graph, variable.read, ten, name .. "/shift")
  local loss = tf.square(graph, shifted, name .. "/loss")
  return graph, variable, loss
end

test("clips gradients for adaptive optimizers", function()
  local optimizers = {
    "rmsprop", "centered_rmsprop", "adagrad", "adadelta",
    "proximal_adagrad", "ftrl",
  }
  for _, optimizer in ipairs(optimizers) do
    local graph, variable, loss = clipping_problem("clip_" .. optimizer)
    local name = "C_" .. optimizer
    local updates, gradients, state = tf.train[optimizer](graph, loss,
      { variable }, { name = name, clipvalue = 1, learning_rate = 0.01 })
    assert_eq(#updates, 1)
    assert_eq(#gradients, 1)
    assert_eq(graph:operation_info(name .. "/clipvalue_1").op_type,
      "ClipByValue")
    local session = tf.Session.new(graph)
    local init = { variable.initializer }
    for _, value in ipairs(state.initializers) do init[#init + 1] = value end
    session:run({}, {}, init)
    session:run({}, {}, updates)
    local value = session:run({}, { variable.read })[1]:totable()
    assert_true(type(value) == "number", tostring(value))
    session:close()
  end
  local graph, variable, loss = clipping_problem("clip_invalid")
  assert_error(function()
    tf.train.rmsprop(graph, loss, { variable }, { clipvalue = 0 })
  end, "positive")
end)

test("clips gradient descent by norm and value", function()
  local graph, variable, loss = clipping_problem("clip_norm_v")
  local updates, gradients = tf.train.gradient_descent(graph, loss,
    { variable }, 1, "clip_norm", { clipnorm = 1 })
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  local gradient = session:run({}, { gradients[1] })[1]:totable()
  assert_true(math.abs(gradient + 1) < 1e-5, tostring(gradient))
  session:run({}, {}, updates)
  local value = session:run({}, { variable.read })[1]:totable()
  assert_true(math.abs(value - 1) < 1e-5, tostring(value))
  session:close()

  graph, variable, loss = clipping_problem("clip_value_v")
  updates, gradients = tf.train.gradient_descent(graph, loss, { variable }, 1,
    "clip_value", { clipvalue = 2 })
  session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  gradient = session:run({}, { gradients[1] })[1]:totable()
  assert_true(math.abs(gradient + 2) < 1e-5, tostring(gradient))
  session:run({}, {}, updates)
  value = session:run({}, { variable.read })[1]:totable()
  assert_true(math.abs(value - 2) < 1e-5, tostring(value))
  session:close()
end)

test("rejects invalid gradient descent clipping options", function()
  local function expect_error(options, message)
    local graph, variable, loss = clipping_problem("bad_clip")
    assert_error(function()
      tf.train.gradient_descent(graph, loss, { variable }, 0.1, "bad", options)
    end, message)
  end
  expect_error({ clipnorm = 0 }, "clipnorm")
  expect_error({ clipvalue = -1 }, "clipvalue")
end)

test("combines gradients from multiple outputs", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 1 }, "multi_x")
  local squared = tf.square(graph, x, "multi_square")
  local scaled = tf.mul(graph, x, tf.constant(graph, 3, "multi_three",
    "float32"), "multi_scaled")
  local gradient = tf.gradients(graph, { squared, scaled }, { x })[1]
  local session = tf.Session.new(graph)
  local value = session:run({ [x] = { 2 } }, { gradient })[1]:totable()[1]
  assert_true(math.abs(value - 7) < 1e-6, tostring(value))
  session:close()
end)

test("supplies custom upstream gradients", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 1 }, "up_x")
  local squared = tf.square(graph, x, "up_square")
  local upstream = tf.constant(graph, { 2 }, "up_dy", "float32")
  local gradient = tf.gradients(graph, { squared }, { x }, { upstream })[1]
  local session = tf.Session.new(graph)
  local value = session:run({ [x] = { 3 } }, { gradient })[1]:totable()[1]
  assert_true(math.abs(value - 12) < 1e-6, tostring(value))
  session:close()

  local graph2 = tf.Graph.new()
  local y = tf.placeholder(graph2, "float32", { 1 }, "up2_x")
  local y2 = tf.square(graph2, y, "up2_square")
  local y3 = tf.mul(graph2, y, tf.constant(graph2, 3, "up2_three",
    "float32"), "up2_scaled")
  local dy1 = tf.constant(graph2, { 1 }, "up2_dy1", "float32")
  local dy2 = tf.constant(graph2, { 2 }, "up2_dy2", "float32")
  local combined = tf.gradients(graph2, { y2, y3 }, { y },
    { dy1, dy2 })[1]
  local session2 = tf.Session.new(graph2)
  local combined_value = session2:run({ [y] = { 2 } },
    { combined })[1]:totable()[1]
  assert_true(math.abs(combined_value - 10) < 1e-6,
    tostring(combined_value))
  session2:close()

  assert_error(function()
    tf.gradients(graph, { squared }, { x }, {})
  end, "grad_ys")
  assert_error(function()
    tf.gradients(graph, { squared }, { x }, { upstream, upstream })
  end, "grad_ys")
  assert_error(function()
    tf.gradients(graph, squared, { x })
  end, "lists")
end)

test("trains linear regression with AdaMax", function()
  local graph, x, target, w, b, loss = linear_problem()
  local updates, _, state = tf.train.adamax(graph, loss, { w, b },
    { learning_rate = 0.1 })
  assert_true(state.beta1_power ~= nil)
  local session = tf.Session.new(graph)
  local init = { w.initializer, b.initializer }
  for _, value in ipairs(state.initializers) do init[#init + 1] = value end
  session:run({}, {}, init)
  for _ = 1, 400 do
    session:run({ [x] = { 0, 1, 2, 3 }, [target] = { 1, 3, 5, 7 } }, {}, updates)
  end
  local result = session:run({}, { w.read, b.read })
  assert_true(math.abs(result[1]:totable() - 2) < 0.25,
    tostring(result[1]:totable()))
  assert_true(math.abs(result[2]:totable() - 1) < 0.3,
    tostring(result[2]:totable()))
  session:close()
end)

test("rejects invalid AdaMax inputs and clipping", function()
  local graph, _, _, w, b, loss = linear_problem()
  assert_error(function()
    tf.train.adamax(graph, loss, {})
  end, "non-empty")
  assert_error(function()
    tf.train.adamax(graph, loss, { w, b }, { clipvalue = 0 })
  end, "clipvalue")
end)

test("clips gradients by norm and global norm", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 2 }, "clip_x")
  local clipped, norm = tf.train.clip_by_norm(graph, x, 1, "clip_norm")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { 3, 4 } }, { clipped, norm })
  assert_true(math.abs(result[2]:totable() - 5) < 1e-6)
  assert_true(math.abs(result[1]:totable()[1] - 0.6) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 0.8) < 1e-6)
  session:close()

  local graph2 = tf.Graph.new()
  local a = tf.placeholder(graph2, "float32", { 2 }, "global_a")
  local b = tf.placeholder(graph2, "float32", { 2 }, "global_b")
  local gradients, global_norm = tf.train.clip_by_global_norm(graph2,
    { a, b }, 6.5, "global_clip")
  local session2 = tf.Session.new(graph2)
  local result2 = session2:run({ [a] = { 3, 4 }, [b] = { 0, 12 } },
    { gradients[1], gradients[2], global_norm })
  assert_true(math.abs(result2[3]:totable() - 13) < 1e-6)
  assert_true(math.abs(result2[1]:totable()[1] - 1.5) < 1e-6)
  assert_true(math.abs(result2[1]:totable()[2] - 2) < 1e-6)
  assert_true(math.abs(result2[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result2[2]:totable()[2] - 6) < 1e-6)

  assert_error(function() tf.train.clip_by_norm(graph2, a, 0) end, "positive")
  assert_error(function()
    tf.train.clip_by_global_norm(graph2, {}, 1)
  end, "non-empty")
  assert_error(function()
    tf.train.clip_by_global_norm(graph2, { 42 }, 1)
  end, "graph output")
  session2:close()
end)

test("clips, normalizes, and averages gradients", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { -2, 0, 3 }, "clip_values", "float32")
  local clipped = tf.train.clip_by_value(graph, values, -1, 1)
  local average = tf.train.clip_by_average_norm(graph,
    tf.constant(graph, { 3, 4 }, "average_values", "float32"), 1)
  local norms = tf.train.global_norm(graph, {
    tf.constant(graph, { 3, 4 }, "norm_a", "float32"),
    tf.constant(graph, { 0, 12 }, "norm_b", "float32"),
  })
  local averaged = tf.train.average_gradients(graph, {
    { tf.constant(graph, { 1, 2 }, "grad_a1", "float32"),
      tf.constant(graph, { 3, 4 }, "grad_b1", "float32") },
    { tf.constant(graph, { 3, 4 }, "grad_a2", "float32"),
      tf.constant(graph, { 5, 6 }, "grad_b2", "float32") },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { clipped, average, norms, averaged[1],
    averaged[2] })
  assert_eq(table.concat(result[1]:totable(), ","), "-1,0,1")
  assert_true(math.abs(result[2]:totable()[1] - 1.2) < 1e-5)
  assert_true(math.abs(result[2]:totable()[2] - 1.6) < 1e-5)
  assert_true(math.abs(result[3]:totable() - 13) < 1e-5)
  assert_eq(table.concat(result[4]:totable(), ","), "2,3")
  assert_eq(table.concat(result[5]:totable(), ","), "4,5")
  session:close()

  local graph2 = tf.Graph.new()
  local weight = tf.variable(graph2, 2, "grad_weight")
  local loss = tf.mul(graph2, weight.read, weight.read, "square")
  local gradients = tf.train.compute_gradients(graph2, loss, { weight })
  local session2 = tf.Session.new(graph2)
  session2:run({}, {}, { weight.initializer })
  local value = session2:run({}, { gradients[1] })[1]:totable()
  assert_true(math.abs(value - 4) < 1e-6)
  session2:close()
end)
