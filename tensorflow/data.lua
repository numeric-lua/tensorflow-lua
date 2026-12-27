--
-- Minimal dependency-free dataset batching.
--
local Dataset = {}
Dataset.__index = Dataset

function Dataset.new(x, y)
  if type(x) ~= "table" then error("Dataset.new expects a table", 2) end
  if y ~= nil and (#x ~= #y) then
    error("Dataset x and y must have the same length", 2)
  end
  return setmetatable({ _x = x, _y = y, _batch_size = nil, _shuffle = false },
    Dataset)
end

function Dataset:data()
  return self._x, self._y, self._batch_size, self._shuffle, self._seed
end

function Dataset:map(fn)
  if type(fn) ~= "function" then error("map expects a function", 2) end
  local mapped_x, mapped_y = {}, {}
  for i = 1, #self._x do
    local x, y = fn(self._x[i], self._y and self._y[i] or nil)
    mapped_x[i] = x
    if self._y ~= nil then mapped_y[i] = y end
  end
  return Dataset.new(mapped_x, self._y ~= nil and mapped_y or nil)
end

function Dataset:filter(fn)
  if type(fn) ~= "function" then error("filter expects a function", 2) end
  local filtered_x, filtered_y = {}, {}
  for i = 1, #self._x do
    local y = self._y and self._y[i] or nil
    if fn(self._x[i], y) then
      filtered_x[#filtered_x + 1] = self._x[i]
      if self._y ~= nil then filtered_y[#filtered_y + 1] = y end
    end
  end
  return Dataset.new(filtered_x, self._y ~= nil and filtered_y or nil)
end

function Dataset:split(fraction)
  if type(fraction) ~= "number" or fraction <= 0 or fraction >= 1 then
    error("split fraction must be between 0 and 1", 2)
  end
  local cut = math.floor(#self._x * fraction)
  if cut < 1 or cut >= #self._x then
    error("split fraction produces an empty partition", 2)
  end
  local train_x, train_y, validation_x, validation_y = {}, {}, {}, {}
  for i = 1, cut do
    train_x[i] = self._x[i]
    if self._y ~= nil then train_y[i] = self._y[i] end
  end
  for i = cut + 1, #self._x do
    validation_x[#validation_x + 1] = self._x[i]
    if self._y ~= nil then
      validation_y[#validation_y + 1] = self._y[i]
    end
  end
  return Dataset.new(train_x, self._y ~= nil and train_y or nil),
    Dataset.new(validation_x, self._y ~= nil and validation_y or nil)
end

function Dataset:size()
  return #self._x
end

function Dataset:repeat_times(count)
  if count ~= nil and (type(count) ~= "number" or count < 1) then
    error("repeat count must be positive or nil", 2)
  end
  self._repeats = count
  return self
end

function Dataset:take(count)
  if type(count) ~= "number" or count < 0 then
    error("take count must be non-negative", 2)
  end
  self._take = count
  return self
end

function Dataset:batch(size, options)
  if type(size) ~= "number" or size < 1 then
    error("batch size must be positive", 2)
  end
  options = options or {}
  self._batch_size = size
  self._drop_last = options.drop_last or false
  return self
end

function Dataset:skip(count)
  if type(count) ~= "number" or count < 0 then
    error("skip count must be non-negative", 2)
  end
  self._skip = count
  return self
end

function Dataset:cache()
  return self
end

function Dataset:prefetch(_count)
  return self
end

function Dataset:concatenate(other)
  if getmetatable(other) ~= Dataset then
    error("concatenate expects a Dataset", 2)
  end
  if (self._y == nil) ~= (other._y == nil) then
    error("concatenate datasets must both have labels or neither", 2)
  end
  local x, y = {}, {}
  for _, value in ipairs(self._x) do x[#x + 1] = value end
  for _, value in ipairs(other._x) do x[#x + 1] = value end
  if self._y ~= nil then
    for _, value in ipairs(self._y) do y[#y + 1] = value end
    for _, value in ipairs(other._y) do y[#y + 1] = value end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:flat_map(fn)
  if type(fn) ~= "function" then error("flat_map expects a function", 2) end
  local x, y = {}, {}
  local has_labels = false
  for i = 1, #self._x do
    local mapped = fn(self._x[i], self._y and self._y[i] or nil)
    if getmetatable(mapped) ~= Dataset then
      error("flat_map callback must return a Dataset", 2)
    end
    if mapped._y ~= nil then has_labels = true end
    for _, value in ipairs(mapped._x) do x[#x + 1] = value end
    if mapped._y ~= nil then
      for _, value in ipairs(mapped._y) do y[#y + 1] = value end
    end
  end
  return Dataset.new(x, has_labels and y or nil)
end

function Dataset:shard(index, count)
  if type(index) ~= "number" or type(count) ~= "number" or index % 1 ~= 0 or
      count % 1 ~= 0 or count < 1 or index < 0 or index >= count then
    error("shard expects 0 <= index < count", 2)
  end
  local x, y = {}, {}
  for i = 1, #self._x do
    if (i - 1) % count == index then
      x[#x + 1] = self._x[i]
      if self._y ~= nil then y[#y + 1] = self._y[i] end
    end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:take_while(fn)
  if type(fn) ~= "function" then error("take_while expects a function", 2) end
  local x, y = {}, {}
  for i = 1, #self._x do
    local value = self._y and self._y[i] or nil
    if not fn(self._x[i], value) then break end
    x[#x + 1] = self._x[i]
    if self._y ~= nil then y[#y + 1] = value end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:skip_while(fn)
  if type(fn) ~= "function" then error("skip_while expects a function", 2) end
  local skipping = true
  local x, y = {}, {}
  for i = 1, #self._x do
    local value = self._y and self._y[i] or nil
    if skipping then
      if not fn(self._x[i], value) then skipping = false end
    end
    if not skipping then
      x[#x + 1] = self._x[i]
      if self._y ~= nil then y[#y + 1] = value end
    end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset.from_generator(fn, label_fn)
  if type(fn) ~= "function" then
    error("from_generator expects a function", 2)
  end
  if label_fn ~= nil and type(label_fn) ~= "function" then
    error("from_generator label function must be callable", 2)
  end
  local x, y = {}, {}
  for i = 1, math.huge do
    local value = fn(i)
    if value == nil then break end
    x[#x + 1] = value
    if label_fn ~= nil then y[#y + 1] = label_fn(i) end
  end
  return Dataset.new(x, label_fn ~= nil and y or nil)
end

function Dataset:enumerate()
  local x, y = {}, {}
  for i = 1, #self._x do
    x[#x + 1] = { index = i, value = self._x[i] }
    if self._y ~= nil then y[#y + 1] = self._y[i] end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:unbatch()
  self._batch_size = 1
  self._drop_last = false
  return self
end

function Dataset:zip(other)
  if getmetatable(other) ~= Dataset then error("zip expects a Dataset", 2) end
  if #self._x ~= #other._x then
    error("zip datasets must have the same length", 2)
  end
  if (self._y == nil) ~= (other._y == nil) then
    error("zip datasets must both have labels or neither", 2)
  end
  local x, y = {}, {}
  for i = 1, #self._x do
    x[i] = { left = self._x[i], right = other._x[i] }
    if self._y ~= nil then
      y[i] = { left = self._y[i], right = other._y[i] }
    end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:window(size)
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("window size must be a positive integer", 2)
  end
  local x, y = {}, {}
  for i = 1, #self._x - size + 1 do
    local window = {}
    for j = 1, size do window[j] = self._x[i + j - 1] end
    x[#x + 1] = window
    if self._y ~= nil then y[#y + 1] = self._y[i + size - 1] end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset.from_table(x, y)
  return Dataset.new(x, y)
end

function Dataset:padded_batch(size, options)
  options = options or {}
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("padded_batch size must be a positive integer", 2)
  end
  local padding = options.padding or 0
  local drop_last = options.drop_last or false
  local x, y = {}, {}
  for first = 1, #self._x, size do
    local last = math.min(first + size - 1, #self._x)
    if drop_last and last - first + 1 < size then break end
    local max_width = 0
    for i = first, last do
      local row = self._x[i]
      if type(row) ~= "table" then
        error("padded_batch expects table rows", 2)
      end
      max_width = math.max(max_width, #row)
    end
    for i = first, last do
      local padded = {}
      for j = 1, max_width do padded[j] = self._x[i][j] or padding end
      x[#x + 1] = padded
      if self._y ~= nil then
        local label = self._y[i]
        if type(label) == "table" then
          local label_width = 0
          for j = first, last do
            if type(self._y[j]) == "table" then
              label_width = math.max(label_width, #self._y[j])
            end
          end
          local padded_label = {}
          for j = 1, label_width do padded_label[j] = label[j] or padding end
          y[#y + 1] = padded_label
        else
          y[#y + 1] = label
        end
      end
    end
  end
  local dataset = Dataset.new(x, self._y ~= nil and y or nil)
  dataset._batch_size = size
  dataset._drop_last = drop_last
  return dataset
end

function Dataset:cardinality()
  return #self._x
end

function Dataset:assert_cardinality(expected)
  if type(expected) ~= "number" or expected % 1 ~= 0 or expected < 0 then
    error("assert_cardinality expects a non-negative integer", 2)
  end
  if #self._x ~= expected then
    error("dataset cardinality mismatch: expected " .. expected .. ", got " ..
      #self._x, 2)
  end
  return self
end

function Dataset:prepend(other)
  if getmetatable(other) ~= Dataset then
    error("prepend expects a Dataset", 2)
  end
  return other:concatenate(self)
end

function Dataset:interleave(fn)
  return self:flat_map(fn)
end

function Dataset:filter_map(fn)
  if type(fn) ~= "function" then error("filter_map expects a function", 2) end
  local x, y = {}, {}
  for i = 1, #self._x do
    local value = self._y and self._y[i] or nil
    local mapped = fn(self._x[i], value)
    if mapped ~= nil then
      if type(mapped) == "table" and mapped.x ~= nil then
        x[#x + 1] = mapped.x
        if mapped.y ~= nil then y[#y + 1] = mapped.y end
      else
        x[#x + 1] = mapped
        if self._y ~= nil then y[#y + 1] = value end
      end
    end
  end
  return Dataset.new(x, #y > 0 and y or nil)
end

function Dataset:map_batches(fn)
  if type(fn) ~= "function" then error("map_batches expects a function", 2) end
  local x, y = {}, {}
  for batch in self:each() do
    local mapped = fn(batch)
    if mapped ~= nil then
      for _, value in ipairs(mapped.x or {}) do x[#x + 1] = value end
      for _, value in ipairs(mapped.y or {}) do y[#y + 1] = value end
    end
  end
  return Dataset.new(x, #y > 0 and y or nil)
end

function Dataset:split_at(index)
  if type(index) ~= "number" or index % 1 ~= 0 or index < 0 or
      index > #self._x then
    error("split_at index is out of range", 2)
  end
  local left_x, left_y, right_x, right_y = {}, {}, {}, {}
  for i = 1, #self._x do
    if i <= index then
      left_x[#left_x + 1] = self._x[i]
      if self._y ~= nil then left_y[#left_y + 1] = self._y[i] end
    else
      right_x[#right_x + 1] = self._x[i]
      if self._y ~= nil then right_y[#right_y + 1] = self._y[i] end
    end
  end
  return Dataset.new(left_x, self._y ~= nil and left_y or nil),
    Dataset.new(right_x, self._y ~= nil and right_y or nil)
end

function Dataset:head(count)
  if type(count) ~= "number" or count < 0 then
    error("head count must be non-negative", 2)
  end
  local x, y = {}, {}
  for i = 1, math.min(count, #self._x) do
    x[#x + 1] = self._x[i]
    if self._y ~= nil then y[#y + 1] = self._y[i] end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:tail(count)
  if type(count) ~= "number" or count < 0 then
    error("tail count must be non-negative", 2)
  end
  local first = math.max(1, #self._x - count + 1)
  local x, y = {}, {}
  for i = first, #self._x do
    x[#x + 1] = self._x[i]
    if self._y ~= nil then y[#y + 1] = self._y[i] end
  end
  return Dataset.new(x, self._y ~= nil and y or nil)
end

function Dataset:shuffle(seed)
  self._seed = seed
  self._shuffle = true
  return self
end

function Dataset:each()
  local size = self._batch_size or #self._x
  local repeats = self._repeats or 1
  local order = {}
  for _ = 1, repeats do
    if self._shuffle then
      if self._seed ~= nil then math.randomseed(self._seed) end
      local pass = {}
      for i = 1, #self._x do pass[i] = i end
      for i = #pass, 2, -1 do
        local j = math.random(i)
        pass[i], pass[j] = pass[j], pass[i]
      end
      for _, index in ipairs(pass) do order[#order + 1] = index end
    else
      for i = 1, #self._x do order[#order + 1] = i end
    end
  end
  if self._skip ~= nil and self._skip > 0 then
    for _ = 1, math.min(self._skip, #order) do table.remove(order, 1) end
  end
  if self._take ~= nil and #order > self._take then
    for i = #order, self._take + 1, -1 do order[i] = nil end
  end
  local position = 1
  return function()
    if position > #order then return nil end
    local batch_last = math.min(position + size - 1, #order)
    local batch_x, batch_y = {}, {}
    for i = position, batch_last do
      local index = order[i]
      batch_x[#batch_x + 1] = self._x[index]
      if self._y ~= nil then batch_y[#batch_y + 1] = self._y[index] end
    end
    position = batch_last + 1
    if self._drop_last and #batch_x < size then return nil end
    return { x = batch_x, y = self._y ~= nil and batch_y or nil }
  end
end

-- Tensor-backed dataset.  Batches are produced without converting the full
-- tensors to Lua tables.
local TensorDataset = {}
TensorDataset.__index = TensorDataset

function Dataset.from_tensor(x, y)
  local Tensor = require("tensorflow.tensor")
  if getmetatable(x) ~= Tensor then
    error("Dataset.from_tensor expects a Tensor input", 2)
  end
  if y ~= nil and getmetatable(y) ~= Tensor then
    error("Dataset.from_tensor target must be a Tensor", 2)
  end
  if y ~= nil and x:shape()[1] ~= y:shape()[1] then
    error("Dataset tensor batch sizes differ", 2)
  end
  return setmetatable({
    _x = x, _y = y, _tensor_dataset = true, _batch_size = nil,
    _shuffle = false,
  }, TensorDataset)
end

function TensorDataset:tensor_data()
  return self._x, self._y, self._batch_size, self._shuffle, self._seed
end

function TensorDataset:size()
  return self._x:shape()[1]
end

function TensorDataset:batch(size, options)
  if type(size) ~= "number" or size < 1 then
    error("batch size must be positive", 2)
  end
  options = options or {}
  self._batch_size = size
  self._drop_last = options.drop_last or false
  return self
end

function TensorDataset:shuffle(seed)
  self._shuffle = true
  self._seed = seed
  return self
end

function TensorDataset:take(count)
  self._take = count
  return self
end

function TensorDataset:repeat_times(count)
  if count ~= nil and (type(count) ~= "number" or count < 1) then
    error("repeat count must be positive or nil", 2)
  end
  self._repeats = count
  return self
end

function TensorDataset:skip(count)
  if type(count) ~= "number" or count < 0 then
    error("skip count must be non-negative", 2)
  end
  self._skip = count
  return self
end

function TensorDataset:head(count)
  if type(count) ~= "number" or count < 0 then
    error("head count must be non-negative", 2)
  end
  self._take = count
  return self
end

function TensorDataset:tail(count)
  if type(count) ~= "number" or count < 0 then
    error("tail count must be non-negative", 2)
  end
  local size = self:size()
  self._start = math.max(1, size - count + 1)
  self._take = count
  return self
end

function TensorDataset:split(fraction)
  if type(fraction) ~= "number" or fraction <= 0 or fraction >= 1 then
    error("split fraction must be between 0 and 1", 2)
  end
  local cut = math.floor(self:size() * fraction)
  if cut < 1 or cut >= self:size() then
    error("split fraction produces an empty partition", 2)
  end
  local TableDataset = require("tensorflow.data").Dataset
  local x = self._x:totable()
  local y = self._y ~= nil and self._y:totable() or nil
  local train_x, train_y, validation_x, validation_y = {}, {}, {}, {}
  for i = 1, cut do
    train_x[i] = x[i]
    if y ~= nil then train_y[i] = y[i] end
  end
  for i = cut + 1, #x do
    validation_x[#validation_x + 1] = x[i]
    if y ~= nil then validation_y[#validation_y + 1] = y[i] end
  end
  return TableDataset.new(train_x, y ~= nil and train_y or nil),
    TableDataset.new(validation_x, y ~= nil and validation_y or nil)
end

function TensorDataset:each()
  local count = self:size()
  local size = self._batch_size or count
  local first = self._start or 1
  local last = math.min(count, first + (self._take or count) - 1)
  local base = {}
  for index = first, last do base[#base + 1] = index end
  if self._skip ~= nil and self._skip > 0 then
    for _ = 1, math.min(self._skip, #base) do table.remove(base, 1) end
  end
  local order = {}
  for _ = 1, self._repeats or 1 do
    local pass = {}
    for i, index in ipairs(base) do pass[i] = index end
    if self._shuffle then
      if self._seed ~= nil then math.randomseed(self._seed) end
      for index = #pass, 2, -1 do
        local swap = math.random(index)
        pass[index], pass[swap] = pass[swap], pass[index]
      end
    end
    for _, index in ipairs(pass) do order[#order + 1] = index end
  end
  local position = 1
  return function()
    if position > #order then return nil end
    local batch_last = math.min(position + size - 1, #order)
    local indices = {}
    for index = position, batch_last do
      indices[#indices + 1] = order[index]
    end
    local batch_x = self._x:take_rows(indices)
    local batch_y = self._y and self._y:take_rows(indices) or nil
    position = batch_last + 1
    if self._drop_last and #indices < size then
      batch_x:destroy(); if batch_y then batch_y:destroy() end
      return nil
    end
    return { x = batch_x, y = batch_y }
  end
end

Dataset.TensorDataset = TensorDataset

Dataset.Dataset = Dataset

function Dataset:get(index)
  if type(index) ~= "number" or index % 1 ~= 0 or index < 1 or
      index > #self._x then
    error("Dataset:get index out of range", 2)
  end
  return { x = self._x[index], y = self._y ~= nil and self._y[index] or nil }
end

function Dataset:first()
  if #self._x == 0 then error("Dataset:first on empty dataset", 2) end
  return self:get(1)
end

function Dataset:last()
  if #self._x == 0 then error("Dataset:last on empty dataset", 2) end
  return self:get(#self._x)
end

function Dataset:for_each(fn)
  if type(fn) ~= "function" then
    error("Dataset:for_each expects a function", 2)
  end
  local count = 0
  for batch in self:each() do
    count = count + 1
    fn(batch, count)
  end
  return count
end

function Dataset:reduce(fn, initial)
  if type(fn) ~= "function" then
    error("Dataset:reduce expects a function", 2)
  end
  local accumulator = initial
  for batch in self:each() do
    accumulator = fn(accumulator, batch)
  end
  return accumulator
end

function Dataset:collect()
  local xs, ys = {}, {}
  local has_y = false
  for batch in self:each() do
    for index = 1, #batch.x do
      xs[#xs + 1] = batch.x[index]
      if batch.y ~= nil then
        has_y = true
        ys[#ys + 1] = batch.y[index]
      end
    end
  end
  return xs, has_y and ys or nil
end

function Dataset:any(fn)
  if type(fn) ~= "function" then
    error("Dataset:any expects a predicate function", 2)
  end
  local xs, ys = self:collect()
  for index = 1, #xs do
    if fn(xs[index], ys and ys[index] or nil) then return true end
  end
  return false
end

function Dataset:all(fn)
  if type(fn) ~= "function" then
    error("Dataset:all expects a predicate function", 2)
  end
  local xs, ys = self:collect()
  for index = 1, #xs do
    if not fn(xs[index], ys and ys[index] or nil) then return false end
  end
  return true
end

function Dataset:find(fn)
  if type(fn) ~= "function" then
    error("Dataset:find expects a predicate function", 2)
  end
  local position = 0
  for batch in self:each() do
    for index = 1, #batch.x do
      position = position + 1
      local y = batch.y and batch.y[index] or nil
      if fn(batch.x[index], y) then
        return batch.x[index], y, position
      end
    end
  end
  return nil
end

function Dataset:count(fn)
  if type(fn) ~= "function" then
    error("Dataset:count expects a predicate function", 2)
  end
  local total = 0
  local xs, ys = self:collect()
  for index = 1, #xs do
    if fn(xs[index], ys and ys[index] or nil) then total = total + 1 end
  end
  return total
end

return Dataset
