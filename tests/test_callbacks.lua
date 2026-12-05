local tf = require("tensorflow")

local function linear_model()
  math.randomseed(21)
  local model = tf.Sequential.new({ input_shape = { 1 } })
  model:add({ units = 1 })
  model:compile({ optimizer = { type = "sgd", learning_rate = 0.05 } })
  return model
end

test("early stopping ends training", function()
  local model = linear_model()
  local callback = tf.callbacks.EarlyStopping({ monitor = "val_loss",
    patience = 0, min_delta = 1e9 })
  local history = model:fit({ { 0 }, { 1 }, { 2 } }, { { 1 }, { 3 }, { 5 } },
    { epochs = 10, callbacks = { callback },
      validation_data = { { { 3 } }, { { 7 } } } })
  assert_eq(#history.loss, 2)
  assert_eq(history.stop_training, true)
  assert_eq(callback.stopped_epoch, 2)
  model:close()
end)

test("model checkpoint writes a file", function()
  local path = os.tmpname()
  local model = linear_model()
  local callback = tf.callbacks.ModelCheckpoint(path)
  model:fit({ { 0 }, { 1 } }, { { 1 }, { 3 } },
    { epochs = 1, validation_data = { { { 2 } }, { { 5 } } },
      callbacks = { callback } })
  local file = io.open(path, "rb")
  assert_true(file ~= nil)
  if file then file:close() end
  os.remove(path)
  model:close()
end)

test("restore_best_weights restores the best checkpoint", function()
  local model = linear_model()
  local callback = tf.callbacks.EarlyStopping({ monitor = "val_loss",
    patience = 0, min_delta = 1e9, restore_best_weights = true })
  model:fit({ { 0 }, { 1 }, { 2 } }, { { 1 }, { 3 }, { 5 } },
    { epochs = 5, callbacks = { callback },
      validation_data = { { { 3 } }, { { 7 } } } })
  assert_eq(callback.stopped_epoch, 2)
  model:close()
end)

test("reduces learning rate on a plateau", function()
  local callback = tf.callbacks.ReduceLROnPlateau({ monitor = "loss",
    factor = 0.5, patience = 0, min_lr = 0.01 })
  local model = { _current_lr = 0.1 }
  local history = { loss = { 1, 2, 3, 4, 5 } }
  callback.on_train_begin(history, model)
  callback.on_epoch_end({ loss = { 1 } }, 1, model)
  assert_eq(model._current_lr, 0.1)
  callback.on_epoch_end({ loss = { 2 } }, 2, model)
  assert_eq(model._current_lr, 0.05)
  callback.on_epoch_end({ loss = { 3 } }, 3, model)
  assert_eq(model._current_lr, 0.025)
  callback.on_epoch_end({ loss = { 4 } }, 4, model)
  assert_true(math.abs(model._current_lr - 0.0125) < 1e-12)
  callback.on_epoch_end({ loss = { 5 } }, 5, model)
  assert_eq(model._current_lr, 0.01)
end)

test("ModelCheckpoint can save training state", function()
  local saved
  local model = {
    save = function() error("unexpected weights-only save") end,
    save_training = function(_, path) saved = path end,
  }
  local callback = tf.callbacks.ModelCheckpoint("/tmp/tf-model-{epoch}",
    { monitor = "loss", save_training = true })
  callback.on_epoch_end({ loss = { 1 } }, 4, model)
  assert_eq(saved, "/tmp/tf-model-4")
end)

test("runs NaN, lambda, CSV, and learning-rate callbacks", function()
  local nan = tf.callbacks.TerminateOnNaN()
  local history = { loss = { 1, 0 / 0 } }
  nan.on_epoch_end(history, 2)
  assert_eq(history.stop_training, true)
  assert_eq(nan.stopped_epoch, 2)

  local called = false
  local lambda = tf.callbacks.LambdaCallback({
    on_epoch_end = function() called = true end,
  })
  lambda.on_epoch_end({}, 1)
  assert_true(called)

  local path = os.tmpname()
  local logger = tf.callbacks.CSVLogger(path)
  logger.on_epoch_end({ loss = { 0.5 } })
  logger.on_train_end()
  local file = assert(io.open(path, "rb"))
  local contents = file:read("*a")
  file:close()
  os.remove(path)
  assert_true(contents:find("loss") ~= nil)
  assert_true(contents:find("0.5") ~= nil)

  local scheduler = tf.callbacks.LearningRateScheduler(function(step)
    return 0.1 / (step + 1)
  end)
  local model = { _current_lr = 1 }
  scheduler.on_epoch_begin({}, 2, model)
  assert_true(math.abs(model._current_lr - 0.05) < 1e-9)
end)

test("calls on_epoch_begin during fit", function()
  local model = linear_model()
  local seen = 0
  local callback = tf.callbacks.LambdaCallback({
    on_epoch_begin = function(_, epoch) seen = epoch end,
  })
  model:fit({ { 0 }, { 1 } }, { { 1 }, { 3 } },
    { epochs = 2, callbacks = { callback } })
  assert_eq(seen, 2)
  model:close()
end)

test("stops by step and time", function()
  local history = {}
  local step = tf.callbacks.StopAtStep(3)
  step.on_epoch_end(history, 2)
  assert_eq(history.stop_training, nil)
  step.on_epoch_end(history, 3)
  assert_eq(history.stop_training, true)

  local timed_history = {}
  local time = tf.callbacks.TimeStopping(0)
  time.on_train_begin()
  time.on_epoch_end(timed_history, 1)
  assert_eq(timed_history.stop_training, true)
  assert_eq(time.stopped_epoch, 1)
end)

test("logs progress and backs up a model", function()
  local logger = tf.callbacks.ProgbarLogger({ verbose = false })
  assert_eq(type(logger.on_epoch_end), "function")
  logger.on_epoch_end({ loss = { 1 } }, 1)

  local saves, loads = 0, 0
  local model = {
    save = function() saves = saves + 1 end,
    load = function() loads = loads + 1 end,
  }
  local backup = tf.callbacks.BackupAndRestore("unused")
  backup.on_train_begin({}, model)
  backup.on_epoch_end({}, 1, model)
  backup.on_train_end({}, model)
  assert_eq(saves, 2)
  assert_eq(loads, 1)
end)
