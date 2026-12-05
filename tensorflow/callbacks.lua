--
-- Training callbacks for tf.Sequential.
--
local Callbacks = {}

local function monitored(history, monitor)
  local values = history[monitor]
  if values == nil or #values == 0 then
    error("callback monitor '" .. monitor .. "' is missing from history", 3)
  end
  return values[#values]
end

local function improved(mode, value, best, min_delta)
  if best == nil then return true end
  if mode == "max" then return value > best + min_delta end
  return value < best - min_delta
end

function Callbacks.EarlyStopping(options)
  options = options or {}
  local monitor = options.monitor or "val_loss"
  local callback = {
    monitor = monitor,
    mode = options.mode or (monitor:find("loss") and "min" or "max"),
    patience = options.patience or 0,
    min_delta = options.min_delta or 0,
    restore_best_weights = options.restore_best_weights or false,
    best = nil,
    wait = 0,
    best_weights = nil,
    stopped_epoch = nil,
  }
  function callback.on_train_begin(_, model)
    callback.best = nil
    callback.wait = 0
    callback.stopped_epoch = nil
    callback.best_weights = nil
    if callback.restore_best_weights then
      if model == nil or type(model.get_weights) ~= "function" or
          type(model.set_weights) ~= "function" then
        error("restore_best_weights requires get_weights/set_weights", 3)
      end
    end
  end
  function callback.on_epoch_end(history, epoch, model)
    local value = monitored(history, callback.monitor)
    if improved(callback.mode, value, callback.best, callback.min_delta) then
      callback.best = value
      callback.wait = 0
      if callback.restore_best_weights then
        callback.best_weights = model:get_weights()
      end
    else
      callback.wait = callback.wait + 1
      if callback.wait > callback.patience then
        history.stop_training = true
        callback.stopped_epoch = epoch
        if callback.restore_best_weights and callback.best_weights ~= nil then
          model:set_weights(callback.best_weights)
        end
      end
    end
  end
  function callback.on_train_end()
    callback.best_weights = nil
  end
  return callback
end

function Callbacks.ReduceLROnPlateau(options)
  options = options or {}
  local monitor = options.monitor or "val_loss"
  local callback = {
    monitor = monitor,
    mode = options.mode or (monitor:find("loss") and "min" or "max"),
    factor = options.factor or 0.1,
    patience = options.patience or 10,
    min_delta = options.min_delta or 0,
    min_lr = options.min_lr or 0,
    cooldown = options.cooldown or 0,
    best = nil,
    wait = 0,
    cooldown_left = 0,
    learning_rate = nil,
  }
  if callback.factor <= 0 or callback.factor >= 1 then
    error("ReduceLROnPlateau factor must be in (0, 1)", 3)
  end
  function callback.on_train_begin()
    callback.best = nil
    callback.wait = 0
    callback.cooldown_left = 0
    callback.learning_rate = nil
  end
  function callback.on_epoch_end(history, _, model)
    if model == nil or model._current_lr == nil then
      error("ReduceLROnPlateau requires a model with _current_lr", 3)
    end
    local value = monitored(history, callback.monitor)
    if improved(callback.mode, value, callback.best, callback.min_delta) then
      callback.best = value
      callback.wait = 0
      if callback.cooldown_left > 0 then
        callback.cooldown_left = callback.cooldown_left - 1
      end
      return
    end
    callback.wait = callback.wait + 1
    if callback.cooldown_left > 0 then
      callback.cooldown_left = callback.cooldown_left - 1
      return
    end
    if callback.wait > callback.patience then
      local next_lr = math.max(model._current_lr * callback.factor,
        callback.min_lr)
      model._current_lr = next_lr
      callback.learning_rate = next_lr
      callback.wait = 0
      callback.cooldown_left = callback.cooldown
    end
  end
  return callback
end

function Callbacks.ModelCheckpoint(path, options)
  options = options or {}
  if type(path) ~= "string" or path == "" then
    error("ModelCheckpoint requires a path", 2)
  end
  local monitor = options.monitor or "val_loss"
  local callback = {
    path = path,
    monitor = monitor,
    mode = options.mode or (monitor:find("loss") and "min" or "max"),
    save_best_only = options.save_best_only or false,
    save_training = options.save_training or false,
    min_delta = options.min_delta or 0,
    best = nil,
  }
  function callback.on_epoch_end(history, epoch, model)
    local value = monitored(history, callback.monitor)
    if callback.save_best_only and
        not improved(callback.mode, value, callback.best,
          callback.min_delta) then
      return
    end
    callback.best = value
    local resolved = callback.path:gsub("{epoch}", tostring(epoch))
    if callback.save_training then
      if type(model.save_training) ~= "function" then
        error("save_training checkpoint requires model:save_training", 3)
      end
      model:save_training(resolved)
    else
      model:save(resolved)
    end
  end
  return callback
end


function Callbacks.TerminateOnNaN(options)
  options = options or {}
  local monitor = options.monitor or "loss"
  local callback = { monitor = monitor, stopped_epoch = nil }
  function callback.on_epoch_end(history, epoch)
    local values = history[monitor]
    if values ~= nil and #values > 0 then
      local value = values[#values]
      if value ~= value then
        history.stop_training = true
        callback.stopped_epoch = epoch
      end
    end
  end
  return callback
end

function Callbacks.LambdaCallback(options)
  options = options or {}
  local callback = {}
  for _, name in ipairs({ "on_train_begin", "on_train_end", "on_epoch_begin",
      "on_epoch_end", "on_batch_begin", "on_batch_end" }) do
    if type(options[name]) == "function" then callback[name] = options[name] end
  end
  return callback
end

function Callbacks.CSVLogger(path, options)
  options = options or {}
  if type(path) ~= "string" or path == "" then
    error("CSVLogger requires a path", 3)
  end
  local separator = options.separator or ","
  local append = options.append == true
  local callback = { path = path, file = nil, keys = nil }
  local function open_file(history)
    callback.file = assert(io.open(path, append and "a" or "w"))
    local keys = {}
    for key in pairs(history) do
      if type(history[key]) == "table" and type(key) == "string" then
        keys[#keys + 1] = key
      end
    end
    table.sort(keys)
    callback.keys = keys
    if not append then callback.file:write(table.concat(keys, separator), "\n") end
  end
  function callback.on_epoch_end(history)
    if callback.file == nil then open_file(history) end
    local values = {}
    for i, key in ipairs(callback.keys) do
      local list = history[key]
      values[i] = tostring(list[#list])
    end
    callback.file:write(table.concat(values, separator), "\n")
    callback.file:flush()
  end
  function callback.on_train_end()
    if callback.file ~= nil then
      callback.file:close()
      callback.file = nil
    end
  end
  return callback
end

function Callbacks.LearningRateScheduler(schedule, options)
  options = options or {}
  if type(schedule) ~= "function" then
    error("LearningRateScheduler requires a schedule function", 3)
  end
  local callback = { schedule = schedule }
  function callback.on_epoch_begin(_history, epoch, model)
    if model == nil then
      error("LearningRateScheduler requires a model", 3)
    end
    local rate = schedule(epoch - 1)
    if type(rate) ~= "number" or rate < 0 then
      error("LearningRateScheduler returned an invalid rate", 3)
    end
    model._current_lr = rate
    if options.verbose then
      print(string.format("Epoch %d: learning rate %.8f", epoch, rate))
    end
  end
  return callback
end

function Callbacks.StopAtStep(stop_step, _options)
  if type(stop_step) ~= "number" or stop_step % 1 ~= 0 or stop_step < 1 then
    error("StopAtStep requires a positive integer step", 3)
  end
  local callback = { stop_step = stop_step }
  function callback.on_epoch_end(history, epoch)
    if epoch >= stop_step then history.stop_training = true end
  end
  return callback
end

function Callbacks.TimeStopping(seconds, _options)
  if type(seconds) ~= "number" or seconds < 0 then
    error("TimeStopping seconds must be non-negative", 3)
  end
  local callback = { seconds = seconds, started = nil, stopped_epoch = nil }
  function callback.on_train_begin()
    callback.started = os.time()
  end
  function callback.on_epoch_end(history, epoch)
    if callback.started ~= nil and
        os.time() - callback.started >= callback.seconds then
      history.stop_training = true
      callback.stopped_epoch = epoch
    end
  end
  return callback
end

function Callbacks.ProgbarLogger(options)
  options = options or {}
  local callback = { verbose = options.verbose ~= false,
    monitor = options.monitor or "loss" }
  function callback.on_epoch_end(history, epoch)
    if not callback.verbose then return end
    local values = history[callback.monitor]
    local value = values and values[#values] or 0
    print(string.format("Epoch %d - %s: %.4f", epoch, callback.monitor, value))
  end
  return callback
end

function Callbacks.BackupAndRestore(path, options)
  options = options or {}
  if type(path) ~= "string" or path == "" then
    error("BackupAndRestore requires a path", 3)
  end
  local callback = { path = path, restore = options.restore ~= false }
  function callback.on_train_begin(_, model)
    if callback.restore and model ~= nil and model.load ~= nil then
      pcall(model.load, model, path)
    end
  end
  function callback.on_epoch_end(_, _, model)
    if model ~= nil and model.save ~= nil then model:save(path) end
  end
  function callback.on_train_end(_, model)
    if model ~= nil and model.save ~= nil then model:save(path) end
  end
  return callback
end

return Callbacks
