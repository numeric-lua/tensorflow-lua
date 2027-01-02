--
-- Experimental eager execution over TensorFlow's TFE C API.
--
local ffi = require("ffi")
local capi = require("tensorflow.capi")
local Tensor = require("tensorflow.tensor")
local Signal = require("tensorflow.signal")

local Eager = {}
local Context = {}
Context.__index = Context

local function context_handle(context)
  if context._handle == nil then error("eager context is closed", 3) end
  return context._handle
end

local function wrap_handle(handle, context)
  local keepalive = context:handle()
  context._refs = context._refs + 1
  local owner = ffi.gc(handle, function(value)
    local _ = keepalive
    capi.load().TFE_DeleteTensorHandle(value)
    capi.released.eager_tensors = capi.released.eager_tensors + 1
    context:_release()
  end)
  return setmetatable({ _handle = owner, _context = context }, Eager.Tensor)
end

local ETensor = {}
ETensor.__index = ETensor
Eager.Tensor = ETensor

function ETensor:handle()
  if self._handle == nil then error("eager tensor has been released", 2) end
  return self._handle
end

function ETensor:destroy()
  if self._handle == nil then return end
  local handle = self._handle
  local context = self._context
  self._handle = nil
  self._source = nil
  ffi.gc(handle, nil)
  capi.load().TFE_DeleteTensorHandle(handle)
  capi.released.eager_tensors = capi.released.eager_tensors + 1
  if context ~= nil then context:_release() end
end

function ETensor:dtype()
  local lib = capi.load()
  local code = lib.TFE_TensorHandleDataType(self:handle())
  local name
  for _, info in pairs(Tensor._dtypes()) do
    if type(info) == "table" and info.code == code then name = info.name end
  end
  return name
end

function ETensor:shape()
  local lib = capi.load()
  local status = capi.status()
  local ndim = lib.TFE_TensorHandleNumDims(self:handle(), status)
  capi.check(status, "eager tensor rank")
  local shape = {}
  for i = 0, ndim - 1 do
    status = capi.status()
    shape[#shape + 1] = tonumber(lib.TFE_TensorHandleDim(self:handle(), i,
      status))
    capi.check(status, "eager tensor shape")
  end
  return shape
end

function ETensor:tensor()
  local status = capi.status()
  local pointer = capi.load().TFE_TensorHandleResolve(self:handle(), status)
  capi.check(status, "eager tensor resolve")
  if pointer == nil then error("TFE_TensorHandleResolve failed", 2) end
  return Tensor.wrap(pointer)
end

function ETensor:totable()
  local tensor = self:tensor()
  local value = tensor:totable()
  tensor:destroy()
  return value
end

function ETensor:format()
  return string.format("tf.eager.Tensor(shape=[%s], dtype=%s)",
    table.concat(self:shape(), ", "), tostring(self:dtype()))
end
ETensor.__tostring = ETensor.format

function Context.new(options)
  options = options or {}
  local lib = capi.load()
  local opts = capi.require(lib.TFE_NewContextOptions(), "TFE_NewContextOptions")
  lib.TFE_ContextOptionsSetAsync(opts, options.async and 1 or 0)
  local status = capi.status()
  local pointer = lib.TFE_NewContext(opts, status)
  local ok, err = pcall(capi.check, status, "eager context")
  lib.TFE_DeleteContextOptions(opts)
  if not ok or pointer == nil then
    error(err or "TFE_NewContext failed", 2)
  end
  local state = { deleted = false }
  local handle = ffi.gc(pointer, function(value)
    if not state.deleted then
      state.deleted = true
      capi.load().TFE_DeleteContext(value)
      capi.released.contexts = capi.released.contexts + 1
    end
  end)
  return setmetatable({ _refs = 0, _closed = false, _state = state,
    _handle = handle }, Context)
end

function Context:handle()
  if self._closed then error("eager context is closed", 2) end
  return context_handle(self)
end

function Context:_destroy()
  if self._handle ~= nil and not self._state.deleted then
    local handle = self._handle
    self._handle = nil
    ffi.gc(handle, nil)
    self._state.deleted = true
    capi.load().TFE_DeleteContext(handle)
    capi.released.contexts = capi.released.contexts + 1
  end
end

function Context:_release()
  self._refs = self._refs - 1
  if self._closed and self._refs <= 0 then self:_destroy() end
end

function Context:constant(value, dtype)
  local tensor = Tensor.new(value, { dtype = dtype })
  local status = capi.status()
  local handle = capi.load().TFE_NewTensorHandle(tensor:handle(), status)
  capi.check(status, "eager tensor handle")
  if handle == nil then error("TFE_NewTensorHandle failed", 2) end
  local wrapped = wrap_handle(handle, self)
  wrapped._source = tensor
  return wrapped
end

function Context:execute(op_type, inputs, options)
  options = options or {}
  local capacity = options.num_outputs or 8
  if type(capacity) ~= "number" or capacity % 1 ~= 0 or capacity < 1 then
    error("eager num_outputs must be a positive integer", 2)
  end
  local lib = capi.load()
  local status = capi.status()
  local op = lib.TFE_NewOp(self:handle(), op_type, status)
  capi.check(status, "eager op: " .. op_type)
  if op == nil then error("TFE_NewOp failed", 2) end
  local ok, err = pcall(function()
    local input_status = capi.status()
    for _, input in ipairs(inputs or {}) do
      lib.TFE_OpAddInput(op, input:handle(), input_status)
    end
    for _, list in ipairs(options.input_lists or {}) do
      local handles = ffi.new("TFE_TensorHandle*[?]", #list)
      for i, input in ipairs(list) do handles[i - 1] = input:handle() end
      lib.TFE_OpAddInputList(op, handles, #list, input_status)
    end
    capi.check(input_status, "eager op input")
    for name, value in pairs(options.attrs or {}) do
      if type(value) == "boolean" then
        lib.TFE_OpSetAttrBool(op, name, value and 1 or 0)
      elseif type(value) == "number" then
        lib.TFE_OpSetAttrFloat(op, name, value)
      elseif type(value) == "string" then
        local _, info = Tensor.dtype_info(value)
        lib.TFE_OpSetAttrType(op, name, info.code)
      elseif type(value) == "table" then
        if value.string ~= nil then
          if type(value.string) ~= "string" then
            error("eager string attribute " .. name .. " must be a string", 2)
          end
          lib.TFE_OpSetAttrString(op, name, value.string, #value.string)
        elseif value.int ~= nil then
          lib.TFE_OpSetAttrInt(op, name, value.int)
        elseif value.float ~= nil then
          lib.TFE_OpSetAttrFloat(op, name, value.float)
        elseif value.bool ~= nil then
          lib.TFE_OpSetAttrBool(op, name, value.bool and 1 or 0)
        elseif value.floats ~= nil then
          local floats = ffi.new("float[?]", #value.floats)
          for i, number in ipairs(value.floats) do floats[i - 1] = number end
          lib.TFE_OpSetAttrFloatList(op, name, floats, #value.floats)
        elseif value.types ~= nil then
          local types = ffi.new("TF_DataType[?]", #value.types)
          for i, dtype in ipairs(value.types) do
            local _, info = Tensor.dtype_info(dtype)
            types[i - 1] = info.code
          end
          lib.TFE_OpSetAttrTypeList(op, name, types, #value.types)
        elseif value.type ~= nil then
          local _, info = Tensor.dtype_info(value.type)
          lib.TFE_OpSetAttrType(op, name, info.code)
        elseif value.ints ~= nil then
          local ints = ffi.new("int64_t[?]", #value.ints)
          for i, integer in ipairs(value.ints) do ints[i - 1] = integer end
          lib.TFE_OpSetAttrIntList(op, name, ints, #value.ints)
        elseif value.shape ~= nil then
          local dims = ffi.new("int64_t[?]", #value.shape)
          for i, dimension in ipairs(value.shape) do dims[i - 1] = dimension end
          local shape_status = capi.status()
          lib.TFE_OpSetAttrShape(op, name, dims, #value.shape, shape_status)
          capi.check(shape_status, "eager shape attribute")
        else
          error("unsupported eager attribute table " .. name, 2)
        end
      else
        error("unsupported eager attribute " .. name, 2)
      end
    end
    local outputs = ffi.new("TFE_TensorHandle*[?]", capacity)
    local count = ffi.new("int[1]", capacity)
    local execute_status = capi.status()
    lib.TFE_Execute(op, outputs, count, execute_status)
    capi.check(execute_status, "eager execute: " .. op_type)
    if count[0] > capacity then
      error("eager op " .. op_type .. " returned " .. tostring(count[0]) ..
        " outputs, expected at most " .. tostring(capacity), 2)
    end
    local result = {}
    for i = 1, count[0] do result[i] = wrap_handle(outputs[i - 1], self) end
    return result
  end)
  lib.TFE_DeleteOp(op)
  if not ok then error(err, 2) end
  return err
end

local function unary(context, op_type, input)
  return context:execute(op_type, { input }, { attrs = { T = input:dtype() } })[1]
end

function Context:add(a, b)
  return self:execute("AddV2", { a, b }, { attrs = { T = a:dtype() } })[1]
end

function Context:sub(a, b)
  return self:execute("Sub", { a, b }, { attrs = { T = a:dtype() } })[1]
end

function Context:mul(a, b)
  return self:execute("Mul", { a, b }, { attrs = { T = a:dtype() } })[1]
end

local function comparison(context, op_type, a, b)
  return context:execute(op_type, { a, b },
    { attrs = { T = a:dtype() } })[1]
end

function Context:equal(a, b)
  return comparison(self, "Equal", a, b)
end

function Context:not_equal(a, b)
  return comparison(self, "NotEqual", a, b)
end

function Context:greater(a, b)
  return comparison(self, "Greater", a, b)
end

function Context:greater_equal(a, b)
  return comparison(self, "GreaterEqual", a, b)
end

function Context:less(a, b)
  return comparison(self, "Less", a, b)
end

function Context:less_equal(a, b)
  return comparison(self, "LessEqual", a, b)
end

local function logical_binary(context, op_type, a, b)
  return context:execute(op_type, { a, b })[1]
end

function Context:logical_and(a, b)
  return logical_binary(self, "LogicalAnd", a, b)
end

function Context:logical_or(a, b)
  return logical_binary(self, "LogicalOr", a, b)
end

function Context:logical_xor(a, b)
  return comparison(self, "NotEqual", a, b)
end

function Context:logical_not(a)
  return self:execute("LogicalNot", { a })[1]
end

function Context:maximum(a, b)
  return self:execute("Maximum", { a, b },
    { attrs = { T = a:dtype() } })[1]
end

function Context:minimum(a, b)
  return self:execute("Minimum", { a, b },
    { attrs = { T = a:dtype() } })[1]
end

function Context:matmul(a, b, options)
  options = options or {}
  return self:execute("MatMul", { a, b },
    { attrs = { T = a:dtype(), transpose_a = options.transpose_a == true,
      transpose_b = options.transpose_b == true } })[1]
end

function Context:matvec(matrix, vector)
  local column = self:expand_dims(vector, 1)
  return self:squeeze(self:matmul(matrix, column), 1)
end

function Context:vecmat(vector, matrix)
  local row = self:expand_dims(vector, 0)
  return self:squeeze(self:matmul(row, matrix), 0)
end

function Context:outer(a, b)
  return self:matmul(self:expand_dims(a, 1), self:expand_dims(b, 0))
end

local function tensordot_axes(axes, a_shape, b_shape)
  local a_axes, b_axes
  if type(axes) == "number" then
    if axes % 1 ~= 0 or axes < 0 then
      error("eager tensordot axes count must be a non-negative integer", 2)
    end
    a_axes, b_axes = {}, {}
    for i = 1, axes do
      a_axes[i] = #a_shape - axes + i - 1
      b_axes[i] = i - 1
    end
  elseif type(axes) == "table" and #axes == 2 then
    a_axes, b_axes = axes[1], axes[2]
  else
    error("eager tensordot axes must be a number or {a_axes, b_axes}", 2)
  end
  if type(a_axes) ~= "table" or type(b_axes) ~= "table" or
      #a_axes ~= #b_axes then
    error("eager tensordot axis lists must have matching lengths", 2)
  end
  for i, axis in ipairs(a_axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 or axis < 0 or
        axis >= #a_shape then
      error("eager tensordot a axis is out of range", 2)
    end
    if type(b_axes[i]) ~= "number" or b_axes[i] % 1 ~= 0 or b_axes[i] < 0 or
        b_axes[i] >= #b_shape then
      error("eager tensordot b axis is out of range", 2)
    end
    if a_shape[axis + 1] ~= b_shape[b_axes[i] + 1] then
      error("eager tensordot contracted dimensions do not match", 2)
    end
  end
  return a_axes, b_axes
end

function Context:tensordot(a, b, axes)
  local a_shape, b_shape = a:shape(), b:shape()
  local a_axes, b_axes = tensordot_axes(axes or 1, a_shape, b_shape)
  local a_marks, b_marks = {}, {}
  for _, axis in ipairs(a_axes) do a_marks[axis] = true end
  for _, axis in ipairs(b_axes) do b_marks[axis] = true end
  local a_free, b_free, a_contract, b_contract = {}, {}, {}, {}
  for axis = 0, #a_shape - 1 do
    if a_marks[axis] then a_contract[#a_contract + 1] = axis
    else a_free[#a_free + 1] = axis end
  end
  for axis = 0, #b_shape - 1 do
    if b_marks[axis] then b_contract[#b_contract + 1] = axis
    else b_free[#b_free + 1] = axis end
  end
  if #a_free == 0 or #b_free == 0 then
    error("eager tensordot requires at least one free axis in each input", 2)
  end
  local a_perm, b_perm = {}, {}
  for _, axis in ipairs(a_free) do a_perm[#a_perm + 1] = axis end
  for _, axis in ipairs(a_contract) do a_perm[#a_perm + 1] = axis end
  for _, axis in ipairs(b_contract) do b_perm[#b_perm + 1] = axis end
  for _, axis in ipairs(b_free) do b_perm[#b_perm + 1] = axis end
  local rows, contract, cols = 1, 1, 1
  local output_shape = {}
  for _, axis in ipairs(a_free) do
    rows = rows * a_shape[axis + 1]
    output_shape[#output_shape + 1] = a_shape[axis + 1]
  end
  for _, axis in ipairs(a_contract) do
    contract = contract * a_shape[axis + 1]
  end
  for _, axis in ipairs(b_free) do
    cols = cols * b_shape[axis + 1]
    output_shape[#output_shape + 1] = b_shape[axis + 1]
  end
  local a_matrix = self:reshape(self:transpose(a, a_perm), { rows, contract })
  local b_matrix = self:reshape(self:transpose(b, b_perm), { contract, cols })
  return self:reshape(self:matmul(a_matrix, b_matrix), output_shape)
end

function Context:batch_matmul(a, b, options)
  options = options or {}
  local adj_x = options.adj_x
  if adj_x == nil then adj_x = options.transpose_a end
  local adj_y = options.adj_y
  if adj_y == nil then adj_y = options.transpose_b end
  if adj_x ~= nil and type(adj_x) ~= "boolean" then
    error("eager batch_matmul adj_x must be a boolean", 2)
  end
  if adj_y ~= nil and type(adj_y) ~= "boolean" then
    error("eager batch_matmul adj_y must be a boolean", 2)
  end
  return self:execute("BatchMatMulV2", { a, b },
    { attrs = { T = a:dtype(), adj_x = adj_x == true,
      adj_y = adj_y == true } })[1]
end

function Context:fill(dims, value, dtype)
  if type(dims) ~= "table" then
    error("eager fill expects a dims table", 2)
  end
  for i, dimension in ipairs(dims) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("eager fill dimensions must be non-negative integers (dimension " ..
        tostring(i) .. ")", 2)
    end
  end
  local dims_tensor = self:constant(dims, "int32")
  local value_tensor
  if getmetatable(value) == ETensor then
    value_tensor = value
  else
    value_tensor = self:constant(value, dtype or "float32")
  end
  return self:execute("Fill", { dims_tensor, value_tensor },
    { attrs = { T = value_tensor:dtype(), index_type = "int32" } })[1]
end

function Context:zeros(shape, dtype)
  return self:fill(shape, 0, dtype)
end

function Context:ones(shape, dtype)
  return self:fill(shape, 1, dtype)
end

local function random_tensor(context, op_type, shape, dtype, seed)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager " .. op_type:lower() .. " expects a non-empty shape table", 2)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("eager " .. op_type:lower() ..
        " dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 2)
    end
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("eager " .. op_type:lower() .. " seed must be an integer", 2)
  end
  local shape_tensor = context:constant(shape, "int32")
  return context:execute(op_type, { shape_tensor },
    { attrs = { T = "int32", dtype = dtype or "float32",
      seed = { int = seed or 0 }, seed2 = { int = 0 } } })[1]
end

function Context:random_uniform(shape, dtype, seed)
  return random_tensor(self, "RandomUniform", shape, dtype, seed)
end

function Context:random_uniform_int(shape, minval, maxval, dtype, seed)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager random_uniform_int expects a non-empty shape table", 2)
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("eager random_uniform_int seed must be an integer", 2)
  end
  local value_dtype = dtype or "int32"
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("eager random_uniform_int dtype must be int32 or int64", 2)
  end
  local function bound(value)
    if type(value) == "table" and value._source ~= nil then return value end
    return self:constant(value, value_dtype)
  end
  return self:execute("RandomUniformInt", {
    self:constant(shape, "int32"), bound(minval), bound(maxval),
  }, {
    attrs = {
      T = "int32",
      Tout = value_dtype,
      seed = { int = seed or 0 },
      seed2 = { int = 0 },
    },
  })[1]
end

function Context:stateless_random_uniform_int(shape, seed, minval, maxval,
    dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager stateless_random_uniform_int expects a shape table", 2)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("eager stateless_random_uniform_int seed must contain two integers",
      2)
  end
  local value_dtype = dtype or "int32"
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("eager stateless_random_uniform_int dtype must be int32 or int64", 2)
  end
  local function bound(value)
    if type(value) == "table" and value._source ~= nil then return value end
    return self:constant(value, value_dtype)
  end
  return self:execute("StatelessRandomUniformInt", {
    self:constant(shape, "int32"),
    self:constant(seed, "int32"),
    bound(minval), bound(maxval),
  }, {
    attrs = {
      T = "int32",
      Tseed = "int32",
      dtype = value_dtype,
    },
  })[1]
end

function Context:random_normal(shape, dtype, seed)
  return random_tensor(self, "RandomStandardNormal", shape, dtype, seed)
end

local function stateless_random(context, op_type, shape, seed, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager " .. op_type:lower() .. " expects a non-empty shape table", 2)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("eager " .. op_type:lower() ..
        " dimensions must be non-negative integers (index " .. tostring(i) ..
        ")", 2)
    end
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("eager " .. op_type:lower() .. " seed must contain two integers", 2)
  end
  for i, value in ipairs(seed) do
    if type(value) ~= "number" or value % 1 ~= 0 then
      error("eager " .. op_type:lower() ..
        " seed values must be integers (index " .. tostring(i) .. ")", 2)
    end
  end
  local value_dtype = dtype or "float32"
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("eager " .. op_type:lower() .. " dtype must be float32 or float64",
      2)
  end
  return context:execute(op_type, {
    context:constant(shape, "int32"),
    context:constant(seed, "int32"),
  }, { attrs = { dtype = value_dtype } })[1]
end

function Context:stateless_uniform(shape, seed, dtype)
  return stateless_random(self, "StatelessRandomUniform", shape, seed, dtype)
end

function Context:stateless_normal(shape, seed, dtype, mean, stddev)
  local output = stateless_random(self, "StatelessRandomNormal", shape, seed,
    dtype)
  mean = mean or 0
  stddev = stddev or 1
  if type(mean) ~= "number" or type(stddev) ~= "number" then
    error("eager stateless_normal mean and stddev must be numbers", 2)
  end
  if mean ~= 0 or stddev ~= 1 then
    local scale = self:constant(stddev, output:dtype())
    local shift = self:constant(mean, output:dtype())
    output = self:add(self:mul(output, scale), shift)
  end
  return output
end

function Context:random_gamma_grad(alpha, sample)
  if alpha:dtype() ~= "float32" and alpha:dtype() ~= "float64" then
    error("eager random_gamma_grad alpha must be float32 or float64", 2)
  end
  if sample:dtype() ~= alpha:dtype() then
    error("eager random_gamma_grad sample dtype must match alpha", 2)
  end
  return self:execute("RandomGammaGrad", { alpha, sample }, {
    attrs = { T = alpha:dtype() },
  })[1]
end

function Context:stateless_multinomial(logits, num_samples, seed,
    output_dtype)
  if type(seed) ~= "table" or #seed ~= 2 then
    error("eager stateless_multinomial seed must contain two integers", 2)
  end
  local result_dtype = output_dtype or "int64"
  if result_dtype ~= "int32" and result_dtype ~= "int64" then
    error("eager stateless_multinomial output_dtype must be int32 or int64", 2)
  end
  return self:execute("StatelessMultinomial", {
    logits, self:constant(num_samples, "int32"),
    self:constant(seed, "int32"),
  }, {
    attrs = {
      T = logits:dtype(),
      Tseed = "int32",
      output_dtype = result_dtype,
    },
  })[1]
end

local function eager_stateless_random_v2_op(context, op_type, shape, key,
    counter, alg, dtype, alpha)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager " .. op_type:lower() .. " expects a shape table", 2)
  end
  local key_tensor = key
  if type(key) ~= "table" or
      (key._source == nil and key._handle == nil) then
    key_tensor = context:constant(type(key) == "table" and key or { key },
      "uint64")
  end
  local counter_tensor = counter
  if type(counter) ~= "table" or
      (counter._source == nil and counter._handle == nil) then
    counter_tensor = context:constant(type(counter) == "table" and counter or
      { counter }, "uint64")
  end
  local alg_tensor = alg
  if type(alg) ~= "table" or (alg._source == nil and alg._handle == nil) then
    alg_tensor = context:constant(alg or 1, "int32")
  end
  local inputs = {
    context:constant(shape, "int32"), key_tensor, counter_tensor, alg_tensor,
  }
  local attrs
  if alpha ~= nil then
    inputs[#inputs + 1] = alpha
    attrs = { dtype = alpha:dtype(), shape_dtype = "int32" }
  else
    attrs = { dtype = dtype or "float32", Tshape = "int32" }
  end
  return context:execute(op_type, inputs, { attrs = attrs })[1]
end

function Context:stateless_random_uniform_v2(shape, key, counter, alg, dtype)
  return eager_stateless_random_v2_op(self, "StatelessRandomUniformV2",
    shape, key, counter, alg, dtype)
end

function Context:stateless_random_normal_v2(shape, key, counter, alg, dtype)
  return eager_stateless_random_v2_op(self, "StatelessRandomNormalV2",
    shape, key, counter, alg, dtype)
end

function Context:stateless_random_truncated_normal_v2(shape, key, counter, alg,
    dtype)
  return eager_stateless_random_v2_op(self, "StatelessTruncatedNormalV2",
    shape, key, counter, alg, dtype)
end

function Context:stateless_random_uniform_full_int_v2(shape, key, counter, alg,
    dtype)
  return eager_stateless_random_v2_op(self, "StatelessRandomUniformFullIntV2",
    shape, key, counter, alg, dtype or "uint64")
end

function Context:stateless_random_gamma_v3(shape, key, counter, alg, alpha)
  return eager_stateless_random_v2_op(self, "StatelessRandomGammaV3", shape,
    key, counter, alg, nil, alpha)
end

function Context:stateless_random_uniform_full_int(shape, seed, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager stateless_random_uniform_full_int expects a shape table", 2)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("eager stateless_random_uniform_full_int seed needs two integers", 2)
  end
  local value_dtype = dtype or "uint32"
  if value_dtype ~= "uint32" and value_dtype ~= "uint64" and
      value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("eager stateless_random_uniform_full_int dtype is unsupported", 2)
  end
  return self:execute("StatelessRandomUniformFullInt", {
    self:constant(shape, "int32"), self:constant(seed, "int32"),
  }, { attrs = { dtype = value_dtype, T = "int32", Tseed = "int32" } })[1]
end

function Context:stateless_random_gamma(shape, seed, alpha, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager stateless_random_gamma expects a shape table", 2)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("eager stateless_random_gamma seed needs two integers", 2)
  end
  if alpha:dtype() ~= "float32" and alpha:dtype() ~= "float64" then
    error("eager stateless_random_gamma alpha must be float32 or float64", 2)
  end
  local value_dtype = dtype or alpha:dtype()
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("eager stateless_random_gamma dtype must be float32 or float64", 2)
  end
  return self:execute("StatelessRandomGammaV2", {
    self:constant(shape, "int32"), self:constant(seed, "int32"), alpha,
  }, { attrs = { dtype = value_dtype, Tseed = "int32" } })[1]
end

function Context:stateless_random_poisson(shape, seed, lam, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager stateless_random_poisson expects a shape table", 2)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("eager stateless_random_poisson seed needs two integers", 2)
  end
  if lam:dtype() ~= "float32" and lam:dtype() ~= "float64" then
    error("eager stateless_random_poisson lam must be float32 or float64", 2)
  end
  local value_dtype = dtype or "int32"
  if value_dtype ~= "int32" and value_dtype ~= "int64" and
      value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("eager stateless_random_poisson dtype is unsupported", 2)
  end
  return self:execute("StatelessRandomPoisson", {
    self:constant(shape, "int32"), self:constant(seed, "int32"), lam,
  }, { attrs = { Rtype = lam:dtype(), dtype = value_dtype, T = "int32",
    Tseed = "int32" } })[1]
end

local function random_distribution(context, op_type, shape, parameter, dtype,
    seed)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager " .. op_type:lower() .. " expects a non-empty shape table", 2)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("eager " .. op_type:lower() ..
        " dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 2)
    end
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("eager " .. op_type:lower() .. " seed must be an integer", 2)
  end
  local shape_tensor = context:constant(shape, "int32")
  local parameter_tensor
  if getmetatable(parameter) == ETensor then
    parameter_tensor = parameter
  else
    parameter_tensor = context:constant(parameter, "float32")
  end
  local value_dtype = dtype or
    (op_type == "RandomPoissonV2" and "int32" or "float32")
  local attrs = {
    S = "int32",
    dtype = value_dtype,
    seed = { int = seed or 0 },
    seed2 = { int = 0 },
  }
  attrs[op_type == "RandomPoissonV2" and "R" or "T"] =
    parameter_tensor:dtype()
  return context:execute(op_type, { shape_tensor, parameter_tensor },
    { attrs = attrs })[1]
end

function Context:random_poisson(shape, rate, dtype, seed)
  return random_distribution(self, "RandomPoissonV2", shape, rate, dtype, seed)
end

function Context:random_gamma(shape, alpha, dtype, seed)
  return random_distribution(self, "RandomGamma", shape, alpha, dtype, seed)
end

local function cumulative(context, op_type, a, axis, exclusive, reverse)
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("eager " .. op_type:lower() .. " expects an integer axis", 2)
  end
  local axis_tensor = context:constant(axis, "int32")
  return context:execute(op_type, { a, axis_tensor },
    { attrs = { T = a:dtype(), Tidx = "int32", exclusive = exclusive == true,
      reverse = reverse == true } })[1]
end

function Context:cumsum(a, axis, exclusive, reverse)
  return cumulative(self, "Cumsum", a, axis, exclusive, reverse)
end

function Context:cumprod(a, axis, exclusive, reverse)
  return cumulative(self, "Cumprod", a, axis, exclusive, reverse)
end

function Context:cumulative_logsumexp(a, axis, exclusive, reverse)
  return cumulative(self, "CumulativeLogsumexp", a, axis, exclusive, reverse)
end

function Context:random_shuffle(a, seed)
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("eager random_shuffle seed must be an integer", 2)
  end
  return self:execute("RandomShuffle", { a },
    { attrs = { T = a:dtype(), seed = { int = seed or 0 },
      seed2 = { int = 0 } } })[1]
end

function Context:einsum(equation, inputs)
  if type(equation) ~= "string" or equation == "" then
    error("eager einsum expects a non-empty equation", 2)
  end
  if type(inputs) ~= "table" or #inputs == 0 then
    error("eager einsum expects a non-empty input list", 2)
  end
  for i, input in ipairs(inputs) do
    if getmetatable(input) ~= ETensor then
      error("eager einsum input " .. i .. " must be a tensor", 2)
    end
  end
  return self:execute("Einsum", { }, {
    input_lists = { inputs },
    attrs = { N = { int = #inputs }, T = inputs[1]:dtype(),
      equation = { string = equation } },
  })[1]
end

function Context:range(start, limit, delta, dtype)
  local value_dtype = dtype or "float32"
  local start_tensor = self:constant(start, value_dtype)
  local limit_tensor = self:constant(limit, value_dtype)
  local delta_tensor = self:constant(delta, value_dtype)
  return self:execute("Range", { start_tensor, limit_tensor, delta_tensor },
    { attrs = { Tidx = value_dtype } })[1]
end

function Context:linspace(start, stop, num, dtype)
  local value_dtype = dtype or "float32"
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("eager linspace dtype must be float32 or float64", 2)
  end
  if type(num) ~= "number" or num % 1 ~= 0 or num < 1 then
    error("eager linspace num must be a positive integer", 2)
  end
  local start_tensor = self:constant(start, value_dtype)
  local stop_tensor = self:constant(stop, value_dtype)
  local num_tensor = self:constant(num, "int32")
  return self:execute("LinSpace", { start_tensor, stop_tensor, num_tensor },
    { attrs = { T = value_dtype, Tidx = "int32" } })[1]
end

function Context:div(a, b)
  return self:execute("RealDiv", { a, b }, { attrs = { T = a:dtype() } })[1]
end

local function eager_bitwise_binary(context, op_type, a, b)
  return context:execute(op_type, { a, b }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:bitwise_and(a, b)
  return eager_bitwise_binary(self, "BitwiseAnd", a, b)
end

function Context:bitwise_or(a, b)
  return eager_bitwise_binary(self, "BitwiseOr", a, b)
end

function Context:bitwise_xor(a, b)
  return eager_bitwise_binary(self, "BitwiseXor", a, b)
end

function Context:left_shift(a, b)
  return eager_bitwise_binary(self, "LeftShift", a, b)
end

function Context:invert(a)
  return self:execute("Invert", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:right_shift(a, b)
  return eager_bitwise_binary(self, "RightShift", a, b)
end

function Context:tensor_strided_slice_update(a, begin_values, end_values,
    strides, value, options)
  options = options or {}
  return self:execute("TensorStridedSliceUpdate", {
    a, self:constant(begin_values, "int32"),
    self:constant(end_values, "int32"),
    self:constant(strides or { 1 }, "int32"), value,
  }, {
    attrs = {
      T = a:dtype(),
      Index = "int32",
      begin_mask = { int = options.begin_mask or 0 },
      end_mask = { int = options.end_mask or 0 },
      ellipsis_mask = { int = options.ellipsis_mask or 0 },
      new_axis_mask = { int = options.new_axis_mask or 0 },
      shrink_axis_mask = { int = options.shrink_axis_mask or 0 },
    },
  })[1]
end

local function eager_dilation2d(context, op_type, net, filter, out_backprop,
    strides, rates, padding)
  local inputs = { net, filter }
  if out_backprop ~= nil then inputs[#inputs + 1] = out_backprop end
  return context:execute(op_type, inputs, {
    attrs = {
      T = net:dtype(),
      strides = { ints = strides or { 1, 1, 1, 1 } },
      rates = { ints = rates or { 1, 1, 1, 1 } },
      padding = { string = string.upper(padding or "VALID") },
    },
  })[1]
end

function Context:dilation2d(input, filter, strides, rates, padding)
  return eager_dilation2d(self, "Dilation2D", input, filter, nil, strides,
    rates, padding)
end

function Context:dilation2d_backprop_input(input, filter, out_backprop,
    strides, rates, padding)
  return eager_dilation2d(self, "Dilation2DBackpropInput", input, filter,
    out_backprop, strides, rates, padding)
end

function Context:dilation2d_backprop_filter(input, filter, out_backprop,
    strides, rates, padding)
  return eager_dilation2d(self, "Dilation2DBackpropFilter", input, filter,
    out_backprop, strides, rates, padding)
end

function Context:accumulate_n_v2(inputs, shape)
  if type(inputs) ~= "table" or #inputs == 0 or type(shape) ~= "table" then
    error("eager accumulate_n_v2 expects inputs/shape", 2)
  end
  local total = inputs[1]
  for index = 2, #inputs do total = self:add(total, inputs[index]) end
  return total
end

function Context:mfcc(spectrogram, sample_rate, options)
  options = options or {}
  if spectrogram:dtype() ~= "float32" then
    error("eager mfcc expects a float32 spectrogram", 2)
  end
  local rate_tensor = type(sample_rate) == "table" and
    sample_rate._source ~= nil and sample_rate or
    self:constant(sample_rate, "int32")
  return self:execute("Mfcc", { spectrogram, rate_tensor }, {
    attrs = {
      upper_frequency_limit = { float = options.upper_frequency_limit or 4000 },
      lower_frequency_limit = { float = options.lower_frequency_limit or 20 },
      filterbank_channel_count = { int =
        options.filterbank_channel_count or 40 },
      dct_coefficient_count = { int = options.dct_coefficient_count or 13 },
    },
  })[1]
end

function Context:data_format_dim_map(a, src_format, dst_format)
  return self:execute("DataFormatDimMap", { a }, {
    attrs = {
      T = a:dtype(),
      src_format = { string = src_format or "NHWC" },
      dst_format = { string = dst_format or "NCHW" },
    },
  })[1]
end

function Context:data_format_vec_permute(a, src_format, dst_format)
  return self:execute("DataFormatVecPermute", { a }, {
    attrs = {
      T = a:dtype(),
      src_format = { string = src_format or "NHWC" },
      dst_format = { string = dst_format or "NCHW" },
    },
  })[1]
end

function Context:euclidean_norm(a, axes, keep_dims)
  local axes_tensor = type(axes) == "table" and axes._source == nil and
    self:constant(axes, "int32") or axes
  return self:execute("EuclideanNorm", { a, axes_tensor }, {
    attrs = { T = a:dtype(), Tidx = "int32", keep_dims = keep_dims == true },
  })[1]
end

function Context:tile_grad(a, multiples)
  local shape = a:shape()
  if shape == nil or #shape == 0 then
    error("eager tile_grad expects a static ranked input", 2)
  end
  local rank = #shape
  local factors = {}
  if type(multiples) == "number" then
    for dimension = 1, rank do factors[dimension] = multiples end
  elseif type(multiples) == "table" then
    if #multiples ~= rank then
      error("eager tile_grad multiples length must match rank", 2)
    end
    for dimension = 1, rank do factors[dimension] = multiples[dimension] end
  else
    error("eager tile_grad expects multiples table or number", 2)
  end
  local reshape_shape, reduce_axes = {}, {}
  for dimension = 1, rank do
    local factor = factors[dimension]
    if type(factor) ~= "number" or factor % 1 ~= 0 or factor < 1 then
      error("eager tile_grad multiples must be positive integers", 2)
    end
    local size = shape[dimension]
    if size < 0 or size % factor ~= 0 then
      error("eager tile_grad dimensions must divide multiples", 2)
    end
    reshape_shape[#reshape_shape + 1] = factor
    reshape_shape[#reshape_shape + 1] = size / factor
    reduce_axes[#reduce_axes + 1] = (dimension - 1) * 2
  end
  local reshaped = self:reshape(a, reshape_shape)
  return self:reduce_sum(reshaped, reduce_axes)
end

function Context:check_numerics_v2(a, message)
  return self:execute("CheckNumericsV2", { a }, {
    attrs = { T = a:dtype(),
      message = { string = message or "check numerics v2" } },
  })[1]
end

function Context:decode_compressed(a, compression_type)
  if a:dtype() ~= "string" then
    error("eager decode_compressed expects a string input", 2)
  end
  return self:execute("DecodeCompressed", { a }, {
    attrs = { compression_type = { string = compression_type or "" } },
  })[1]
end

function Context:decode_json_example(a)
  if a:dtype() ~= "string" then
    error("eager decode_json_example expects a string input", 2)
  end
  return self:execute("DecodeJSONExample", { a }, {
    attrs = {},
  })[1]
end

function Context:decode_padded_raw(a, fixed_length, out_type, little_endian)
  if a:dtype() ~= "string" then
    error("eager decode_padded_raw expects a string input", 2)
  end
  if type(fixed_length) ~= "number" or fixed_length % 1 ~= 0 or
      fixed_length < 1 then
    error("eager decode_padded_raw fixed_length must be positive", 2)
  end
  return self:execute("DecodePaddedRaw", {
    a, self:constant(fixed_length, "int32"),
  }, {
    attrs = {
      out_type = out_type or "float32",
      little_endian = little_endian ~= false,
    },
  })[1]
end

function Context:strided_slice(a, begin_values, end_values, strides, options)
  options = options or {}
  return self:execute("StridedSlice", {
    a, self:constant(begin_values, "int32"),
    self:constant(end_values, "int32"),
    self:constant(strides or { 1 }, "int32"),
  }, {
    attrs = {
      T = a:dtype(),
      Index = "int32",
      begin_mask = { int = options.begin_mask or 0 },
      end_mask = { int = options.end_mask or 0 },
      ellipsis_mask = { int = options.ellipsis_mask or 0 },
      new_axis_mask = { int = options.new_axis_mask or 0 },
      shrink_axis_mask = { int = options.shrink_axis_mask or 0 },
    },
  })[1]
end

function Context:complex_abs(a, out_dtype)
  return self:execute("ComplexAbs", { a }, {
    attrs = {
      T = a:dtype(),
      Tout = out_dtype or (a:dtype() == "complex128" and "float64" or
        "float32"),
    },
  })[1]
end

function Context:atan2(y, x)
  return self:execute("Atan2", { y, x }, {
    attrs = { T = y:dtype() },
  })[1]
end

function Context:squared_difference(a, b)
  return self:execute("SquaredDifference", { a, b }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:relu_grad(gradients, features)
  return self:execute("ReluGrad", { gradients, features }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:relu6_grad(gradients, features)
  return self:execute("Relu6Grad", { gradients, features }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:elu_grad(gradients, features)
  return self:execute("EluGrad", { gradients, features }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:softplus_grad(gradients, features)
  return self:execute("SoftplusGrad", { gradients, features }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:sigmoid_grad(gradients, features)
  return self:execute("SigmoidGrad", { features, gradients }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:softsign_grad(gradients, features)
  return self:execute("SoftsignGrad", { gradients, features }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:rsqrt_grad(gradients, features)
  return self:execute("RsqrtGrad", { features, gradients }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:sqrt_grad(gradients, features)
  return self:execute("SqrtGrad", { features, gradients }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:reciprocal_grad(gradients, features)
  return self:execute("ReciprocalGrad", { features, gradients }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:tanh_grad(gradients, features)
  return self:execute("TanhGrad", { features, gradients }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

function Context:bias_add_grad(a, data_format)
  return self:execute("BiasAddGrad", { a }, {
    attrs = { T = a:dtype(), data_format = { string = string.upper(
      data_format or "NHWC") } },
  })[1]
end

function Context:leaky_relu_grad(gradients, features, alpha)
  return self:execute("LeakyReluGrad", { gradients, features }, {
    attrs = { T = gradients:dtype(), alpha = { float = alpha or 0.2 } },
  })[1]
end

function Context:selu_grad(gradients, features)
  return self:execute("SeluGrad", { gradients, features }, {
    attrs = { T = gradients:dtype() },
  })[1]
end

local function eager_unary(context, op_type, a)
  return context:execute(op_type, { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:sin(a)
  return eager_unary(self, "Sin", a)
end

function Context:cos(a)
  return eager_unary(self, "Cos", a)
end

function Context:acos(a)
  return eager_unary(self, "Acos", a)
end

function Context:asin(a)
  return eager_unary(self, "Asin", a)
end

function Context:atan(a)
  return eager_unary(self, "Atan", a)
end

function Context:tan(a)
  return eager_unary(self, "Tan", a)
end

function Context:stateless_shuffle(a, key, counter, alg)
  return self:execute("StatelessShuffle", {
    a,
    self:constant({ key or 0 }, "uint64"),
    self:constant({ counter or 0 }, "uint64"),
    self:constant(alg or 1, "int32"),
  }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:bucketize(a, boundaries)
  return self:execute("Bucketize", { a }, {
    attrs = { T = a:dtype(), boundaries = { floats = boundaries } },
  })[1]
end

function Context:decode_bmp(contents, channels)
  return self:execute("DecodeBmp", { contents }, {
    attrs = { channels = { int = channels or 0 } },
  })[1]
end

function Context:decode_gif(contents)
  return self:execute("DecodeGif", { contents }, {})[1]
end

function Context:extract_jpeg_shape(contents, out_dtype)
  return self:execute("ExtractJpegShape", { contents }, {
    attrs = { output_type = out_dtype or "int32" },
  })[1]
end

function Context:string_to_hash_bucket(a, num_buckets)
  return self:execute("StringToHashBucket", { a }, {
    attrs = { num_buckets = { int = num_buckets } },
  })[1]
end

function Context:decode_and_crop_jpeg(contents, crop_window, channels)
  return self:execute("DecodeAndCropJpeg", {
    contents,
    self:constant(crop_window, "int32"),
  }, {
    attrs = { channels = { int = channels or 0 } },
  })[1]
end

function Context:complex_tensor(real, imaginary, out_dtype)
  return self:complex(real, imaginary, out_dtype)
end

function Context:serialize_tensor(a)
  return self:execute("SerializeTensor", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:parse_tensor(a, dtype)
  return self:execute("ParseTensor", { a }, {
    attrs = { out_type = dtype or "float32" },
  })[1]
end

function Context:bitcast(a, out_dtype)
  return self:execute("Bitcast", { a }, {
    attrs = { T = a:dtype(), type = out_dtype },
  })[1]
end

function Context:approximate_equal(a, b, tolerance)
  return self:execute("ApproximateEqual", { a, b }, {
    attrs = { T = a:dtype(), tolerance = { float = tolerance or 1e-5 } },
  })[1]
end

function Context:identity_n(inputs)
  local types = {}
  for i, input in ipairs(inputs) do types[i] = input:dtype() end
  return self:execute("IdentityN", inputs, {
    attrs = { T = { types = types } },
  })
end

function Context:prevent_gradient(a, message)
  return self:execute("PreventGradient", { a }, {
    attrs = { T = a:dtype(), message = { string = message or "prevent" } },
  })[1]
end

function Context:eigvalsh(a)
  return self:execute("SelfAdjointEigV2", { a }, {
    attrs = { T = a:dtype(), compute_v = false },
    num_outputs = 2,
  })[1]
end

function Context:eigh(a)
  return self:execute("SelfAdjointEigV2", { a }, {
    attrs = { T = a:dtype(), compute_v = true },
  })
end

function Context:truncated_normal(shape, dtype, seed)
  local seed1, seed2 = 0, 0
  if type(seed) == "table" then seed1, seed2 = seed[1] or 0, seed[2] or 0 end
  return self:execute("TruncatedNormal", {
    self:constant(shape, "int32"),
  }, {
    attrs = {
      T = "int32",
      dtype = dtype or "float32",
      seed = { int = seed1 },
      seed2 = { int = seed2 },
    },
  })[1]
end

function Context:parameterized_truncated_normal(shape, means, stdevs, minvals,
    maxvals, dtype, seed)
  local seed1, seed2 = 0, 0
  if type(seed) == "table" then seed1, seed2 = seed[1] or 0, seed[2] or 0 end
  return self:execute("ParameterizedTruncatedNormal", {
    self:constant(shape, "int32"), means, stdevs, minvals, maxvals,
  }, {
    attrs = {
      T = "int32",
      dtype = dtype or "float32",
      seed = { int = seed1 },
      seed2 = { int = seed2 },
    },
  })[1]
end

function Context:searchsorted(sorted_sequence, values, side, out_dtype)
  side = string.lower(side or "left")
  local operation = side == "right" and "UpperBound" or "LowerBound"
  local attrs = { T = sorted_sequence:dtype(), out_type = out_dtype or "int32" }
  local sequence = sorted_sequence
  local query = values
  local squeeze = false
  if #sequence:shape() == 1 then
    sequence = self:expand_dims(sorted_sequence, 0)
    squeeze = true
  end
  if #query:shape() == 1 then query = self:expand_dims(values, 0) end
  local result = self:execute(operation, { sequence, query }, {
    attrs = attrs,
  })[1]
  if squeeze then result = self:squeeze(result, 0) end
  return result
end

function Context:lower_bound(sorted_inputs, values, out_dtype)
  return self:execute("LowerBound", { sorted_inputs, values }, {
    attrs = { T = sorted_inputs:dtype(), out_type = out_dtype or "int32" },
  })[1]
end

function Context:upper_bound(sorted_inputs, values, out_dtype)
  return self:execute("UpperBound", { sorted_inputs, values }, {
    attrs = { T = sorted_inputs:dtype(), out_type = out_dtype or "int32" },
  })[1]
end

function Context:meshgrid(inputs, indexing)
  indexing = indexing or "xy"
  local sizes = {}
  local output_shape = {}
  for index, input in ipairs(inputs) do
    local shape = input:shape()
    if #shape ~= 1 then error("eager meshgrid expects rank-1 inputs", 2) end
    sizes[index] = shape[1]
    output_shape[index] = shape[1]
  end
  if indexing == "xy" and #inputs >= 2 then
    output_shape[1], output_shape[2] = output_shape[2], output_shape[1]
  end
  local outputs = {}
  for index, input in ipairs(inputs) do
    local axis = index
    if indexing == "xy" and index == 1 then axis = 2
    elseif indexing == "xy" and index == 2 then axis = 1 end
    local shape = {}
    local multiples = {}
    for dim = 1, #inputs do
      shape[dim] = dim == axis and sizes[index] or 1
      multiples[dim] = dim == axis and 1 or output_shape[dim]
    end
    outputs[index] = self:tile(self:reshape(input, shape), multiples)
  end
  return outputs
end

function Context:unravel_index(indices, dims, out_dtype)
  return self:execute("UnravelIndex", {
    indices, self:constant(dims, "int32"),
  }, {
    attrs = { Tidx = out_dtype or indices:dtype() },
  })[1]
end

function Context:count_nonzero(a, axes, dtype, keep_dims)
  local value_dtype = a:dtype()
  local zero = self:constant(value_dtype == "bool" and false or 0, value_dtype)
  local mask = self:not_equal(a, zero)
  local casted = self:cast(mask, dtype or "int64")
  local reduction_axes = axes
  if reduction_axes == nil then
    reduction_axes = {}
    for axis = 1, #a:shape() do reduction_axes[axis] = axis - 1 end
  end
  return self:reduce_sum(casted, reduction_axes, keep_dims)
end

function Context:zero_fraction(a)
  local value_dtype = a:dtype()
  local zero = self:constant(value_dtype == "bool" and false or 0, value_dtype)
  local mask = self:equal(a, zero)
  local casted = self:cast(mask, "float32")
  local axes = {}
  for axis = 1, #a:shape() do axes[axis] = axis - 1 end
  return self:reduce_mean(casted, axes, false)
end

function Context:broadcast_args(shape_a, shape_b)
  local left = shape_a
  if type(shape_a) == "table" and shape_a.dtype == nil then
    left = self:constant(shape_a, "int32")
  end
  local right = shape_b
  if type(shape_b) == "table" and shape_b.dtype == nil then
    right = self:constant(shape_b, "int32")
  end
  return self:execute("BroadcastArgs", { left, right }, {
    attrs = { T = left:dtype() },
  })[1]
end

function Context:broadcast_dynamic_shape(shape_a, shape_b)
  return self:broadcast_args(shape_a, shape_b)
end

function Context:stateless_random_get_key_counter(seed)
  local seed_tensor = seed
  if type(seed) == "table" and seed.dtype == nil then
    seed_tensor = self:constant(seed, "int32")
  end
  return self:execute("StatelessRandomGetKeyCounter", { seed_tensor }, {
    attrs = { Tseed = seed_tensor:dtype() },
    num_outputs = 2,
  })
end

function Context:stateless_random_get_key_counter_alg(seed)
  local seed_tensor = seed
  if type(seed) == "table" and seed.dtype == nil then
    seed_tensor = self:constant(seed, "int32")
  end
  return self:execute("StatelessRandomGetKeyCounterAlg", { seed_tensor }, {
    attrs = { Tseed = seed_tensor:dtype() },
    num_outputs = 3,
  })
end

function Context:stateless_random_get_alg()
  return self:execute("StatelessRandomGetAlg", {}, {
    attrs = {},
  })[1]
end

function Context:pad_constant(a, paddings, constant_value)
  local value = constant_value
  if type(constant_value) ~= "table" or constant_value.dtype == nil then
    value = self:constant(constant_value, a:dtype())
  end
  return self:execute("PadV2", {
    a, self:constant(paddings, "int32"), value,
  }, {
    attrs = { T = a:dtype(), Tpaddings = "int32" },
  })[1]
end

local function eager_special_unary(context, op_type, input)
  return context:execute(op_type, { input }, {
    attrs = { T = input:dtype() },
  })[1]
end

function Context:quantize_and_dequantize_v2(input, input_min, input_max,
    options)
  options = options or {}
  local round_mode = string.upper(options.round_mode or "HALF_TO_EVEN")
  if round_mode ~= "HALF_TO_EVEN" and round_mode ~= "HALF_UP" then
    error("eager quantize_and_dequantize_v2 invalid round_mode", 2)
  end
  return self:execute("QuantizeAndDequantizeV2", {
    input, input_min, input_max,
  }, {
    attrs = {
      T = input:dtype(),
      signed_input = options.signed_input ~= false,
      num_bits = { int = options.num_bits or 8 },
      range_given = options.range_given == true,
      round_mode = { string = round_mode },
      narrow_range = options.narrow_range == true,
      axis = { int = options.axis or -1 },
    },
  })[1]
end

function Context:quantize_and_dequantize_v3(input, input_min, input_max,
    num_bits, options)
  options = options or {}
  local bits_tensor = type(num_bits) == "table" and num_bits._source ~= nil and
    num_bits or self:constant(num_bits or 8, "int32")
  return self:execute("QuantizeAndDequantizeV3", {
    input, input_min, input_max, bits_tensor,
  }, {
    attrs = {
      T = input:dtype(),
      signed_input = options.signed_input ~= false,
      range_given = options.range_given ~= false,
      narrow_range = options.narrow_range == true,
      axis = { int = options.axis or -1 },
    },
  })[1]
end

function Context:fake_quant_with_min_max_args_gradient(gradients, inputs,
    options)
  options = options or {}
  return self:execute("FakeQuantWithMinMaxArgsGradient",
    { gradients, inputs }, {
      attrs = {
        min = { float = options.min or -6 },
        max = { float = options.max or 6 },
        num_bits = { int = options.num_bits or 8 },
        narrow_range = options.narrow_range == true,
      },
    })[1]
end

local function eager_fake_quant_grad_vars(context, op_type, gradients,
    inputs, min, max, options)
  options = options or {}
  return context:execute(op_type, { gradients, inputs, min, max }, {
    attrs = {
      num_bits = { int = options.num_bits or 8 },
      narrow_range = options.narrow_range == true,
    },
    num_outputs = 3,
  })
end

function Context:fake_quant_with_min_max_vars_gradient(gradients, inputs,
    min, max, options)
  return eager_fake_quant_grad_vars(self, "FakeQuantWithMinMaxVarsGradient",
    gradients, inputs, min, max, options)
end

function Context:fake_quant_with_min_max_vars_per_channel_gradient(gradients,
    inputs, min, max, options)
  return eager_fake_quant_grad_vars(self,
    "FakeQuantWithMinMaxVarsPerChannelGradient", gradients, inputs, min, max,
    options)
end

function Context:quantize_and_dequantize_v4(input, input_min, input_max,
    options)
  options = options or {}
  local round_mode = string.upper(options.round_mode or "HALF_TO_EVEN")
  if round_mode ~= "HALF_TO_EVEN" and round_mode ~= "HALF_UP" then
    error("eager quantize_and_dequantize_v4 invalid round_mode", 2)
  end
  return self:execute("QuantizeAndDequantizeV4", {
    input, input_min, input_max,
  }, {
    attrs = {
      T = input:dtype(),
      signed_input = options.signed_input ~= false,
      num_bits = { int = options.num_bits or 8 },
      range_given = options.range_given == true,
      round_mode = { string = round_mode },
      narrow_range = options.narrow_range == true,
      axis = { int = options.axis or -1 },
    },
  })[1]
end

function Context:quantize_and_dequantize_v4_grad(gradients, input, input_min,
    input_max, options)
  options = options or {}
  return self:execute("QuantizeAndDequantizeV4Grad", {
    gradients, input, input_min, input_max,
  }, {
    attrs = {
      T = input:dtype(),
      axis = { int = options.axis or -1 },
    },
    num_outputs = 3,
  })
end

function Context:expint(input)
  return eager_special_unary(self, "Expint", input)
end

function Context:fresnel_cos(input)
  return eager_special_unary(self, "FresnelCos", input)
end

function Context:fresnel_sin(input)
  return eager_special_unary(self, "FresnelSin", input)
end

function Context:spence(input)
  return eager_special_unary(self, "Spence", input)
end

function Context:lrn_grad(input_grads, input_image, output_image, options)
  options = options or {}
  return self:execute("LRNGrad", { input_grads, input_image, output_image },
    {
      attrs = {
        T = input_image:dtype(),
        depth_radius = { int = options.depth_radius or 5 },
        bias = { float = options.bias or 1 },
        alpha = { float = options.alpha or 1 },
        beta = { float = options.beta or 0.5 },
      },
    })[1]
end

function Context:dynamic_partition(data, partitions, num_partitions)
  return self:execute("DynamicPartition", { data, partitions }, {
    attrs = { T = data:dtype(), num_partitions = { int = num_partitions } },
    num_outputs = num_partitions,
  })
end

function Context:dynamic_stitch(indices, data)
  if type(indices) ~= "table" or type(data) ~= "table" or
      #indices ~= #data or #indices == 0 then
    error("eager dynamic_stitch expects matching lists", 2)
  end
  local inputs = {}
  for i = 1, #indices do inputs[#inputs + 1] = indices[i] end
  for i = 1, #data do inputs[#inputs + 1] = data[i] end
  return self:execute("DynamicStitch", inputs, {
    attrs = { T = data[1]:dtype(), N = { int = #indices } },
  })[1]
end

function Context:parallel_concat(values, shape)
  if type(values) ~= "table" or #values == 0 or type(shape) ~= "table" then
    error("eager parallel_concat expects values/shape", 2)
  end
  return self:concat(values, 0)
end

function Context:fingerprint(data, method)
  return self:execute("Fingerprint", {
    data, self:constant(method or "farmhash64", "string"),
  }, {
    attrs = { T = data:dtype() },
  })[1]
end

function Context:conjugate_transpose(a, perm)
  return self:execute("ConjugateTranspose", {
    a, self:constant(perm, "int32"),
  }, {
    attrs = { T = a:dtype(), Tperm = "int32" },
  })[1]
end

function Context:population_count(a)
  return self:execute("PopulationCount", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:list_diff(x, y, out_idx)
  if y:dtype() ~= x:dtype() then
    error("eager list_diff dtypes must match", 2)
  end
  return self:execute("ListDiff", { x, y }, {
    attrs = { T = x:dtype(), out_idx = out_idx or "int32" },
    num_outputs = 2,
  })
end

function Context:igamma_grad_a(a, x)
  if x:dtype() ~= a:dtype() then
    error("eager igamma_grad_a dtypes must match", 2)
  end
  return self:execute("IgammaGradA", { a, x }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:dawsn(a)
  return self:execute("Dawsn", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:mirror_pad_grad(a, paddings, mode)
  return self:execute("MirrorPadGrad", {
    a, self:constant(paddings, "int32"),
  }, {
    attrs = {
      T = a:dtype(),
      Tpaddings = "int32",
      mode = { string = string.upper(mode or "REFLECT") },
    },
  })[1]
end

function Context:inv_grad(y, dy)
  if dy:dtype() ~= y:dtype() then
    error("eager inv_grad dy dtype must match y", 2)
  end
  return self:execute("InvGrad", { y, dy }, {
    attrs = { T = y:dtype() },
  })[1]
end

function Context:mirror_pad(a, paddings, mode)
  return self:execute("MirrorPad", {
    a, self:constant(paddings, "int32"),
  }, {
    attrs = {
      T = a:dtype(),
      Tpaddings = "int32",
      mode = { string = string.upper(mode or "REFLECT") },
    },
  })[1]
end

function Context:sparse_to_dense(indices, output_shape, sparse_values,
    default_value)
  local value_dtype = sparse_values:dtype()
  local index_dtype = indices:dtype()
  local shape_tensor = type(output_shape) == "table" and
    self:constant(output_shape, index_dtype) or output_shape
  local default_tensor = default_value
  if type(default_value) ~= "table" or default_value.dtype == nil then
    default_tensor = self:constant(default_value, value_dtype)
  end
  return self:execute("SparseToDense", {
    indices, shape_tensor, sparse_values, default_tensor,
  }, {
    attrs = {
      Tindices = index_dtype,
      T = value_dtype,
      validate_indices = true,
    },
  })[1]
end

function Context:sparse_reduce_sum(indices, values, shape, reduction_axes,
    keep_dims)
  if indices:dtype() == "int32" then
    indices = self:cast(indices, "int64")
  end
  local axes_tensor = type(reduction_axes) == "table" and
    self:constant(reduction_axes, "int32") or reduction_axes
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  return self:execute("SparseReduceSum", {
    indices, values, shape_tensor, axes_tensor,
  }, {
    attrs = { T = values:dtype(), keep_dims = keep_dims == true },
  })[1]
end

function Context:sparse_reduce_max(indices, values, shape, reduction_axes,
    keep_dims)
  if indices:dtype() == "int32" then
    indices = self:cast(indices, "int64")
  end
  local axes_tensor = type(reduction_axes) == "table" and
    self:constant(reduction_axes, "int32") or reduction_axes
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  return self:execute("SparseReduceMax", {
    indices, values, shape_tensor, axes_tensor,
  }, {
    attrs = { T = values:dtype(), keep_dims = keep_dims == true },
  })[1]
end

function Context:sparse_fill_empty_rows(indices, values, dense_shape,
    default_value)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(dense_shape) == "table" and
    dense_shape._source == nil and
    self:constant(dense_shape, "int64") or dense_shape
  local value_dtype = values:dtype()
  local default_tensor = default_value
  if type(default_value) ~= "table" or default_value.dtype == nil then
    default_tensor = self:constant(default_value, value_dtype)
  end
  return self:execute("SparseFillEmptyRows", {
    indices, values, shape_tensor, default_tensor,
  }, {
    attrs = { T = value_dtype },
    num_outputs = 4,
  })
end

local function eager_sparse_reduce_sparse(context, op_type, indices, values,
    shape, reduction_axes, keep_dims)
  if indices:dtype() == "int32" then indices = context:cast(indices, "int64") end
  local axes_tensor = type(reduction_axes) == "table" and
    context:constant(reduction_axes, "int32") or reduction_axes
  local shape_tensor = type(shape) == "table" and
    context:constant(shape, "int64") or shape
  return context:execute(op_type, {
    indices, values, shape_tensor, axes_tensor,
  }, {
    attrs = { T = values:dtype(), keep_dims = keep_dims == true },
    num_outputs = 3,
  })
end

local function eager_sparse_dense_cwise(context, op_type, indices, values,
    shape, dense)
  if indices:dtype() == "int32" then indices = context:cast(indices, "int64") end
  local shape_tensor = type(shape) == "table" and
    context:constant(shape, "int64") or shape
  return context:execute(op_type, {
    indices, values, shape_tensor, dense,
  }, {
    attrs = { T = values:dtype() },
  })[1]
end

function Context:sparse_matmul(a, b, options)
  options = options or {}
  return self:execute("SparseMatMul", { a, b }, {
    attrs = {
      Ta = a:dtype(),
      Tb = b:dtype(),
      transpose_a = options.transpose_a == true,
      transpose_b = options.transpose_b == true,
      a_is_sparse = options.a_is_sparse == true,
      b_is_sparse = options.b_is_sparse == true,
    },
  })[1]
end

function Context:sparse_slice_grad(backprop_val_grad, input_indices,
    input_start, output_indices)
  if input_indices:dtype() == "int32" then
    input_indices = self:cast(input_indices, "int64")
  end
  if output_indices:dtype() == "int32" then
    output_indices = self:cast(output_indices, "int64")
  end
  local start_tensor = type(input_start) == "table" and
    self:constant(input_start, "int64") or input_start
  return self:execute("SparseSliceGrad", {
    backprop_val_grad, input_indices, start_tensor, output_indices,
  }, {
    attrs = { T = backprop_val_grad:dtype() },
  })[1]
end

function Context:sparse_concat(indices, values, shapes, concat_dim)
  local casted_indices, casted_shapes = {}, {}
  for index = 1, #indices do
    local idx = indices[index]
    if idx:dtype() == "int32" then idx = self:cast(idx, "int64") end
    casted_indices[index] = idx
    local shape = shapes[index]
    casted_shapes[index] = type(shape) == "table" and
      self:constant(shape, "int64") or shape
  end
  local inputs = {}
  for index = 1, #casted_indices do inputs[#inputs + 1] = casted_indices[index] end
  for index = 1, #values do inputs[#inputs + 1] = values[index] end
  for index = 1, #casted_shapes do inputs[#inputs + 1] = casted_shapes[index] end
  return self:execute("SparseConcat", inputs, {
    attrs = {
      T = values[1]:dtype(),
      concat_dim = { int = concat_dim or 0 },
      N = { int = #indices },
    },
    num_outputs = 3,
  })
end

function Context:sparse_tensor_dense_matmul(indices, values, shape, b,
    options)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  options = options or {}
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  return self:execute("SparseTensorDenseMatMul", {
    indices, values, shape_tensor, b,
  }, {
    attrs = {
      T = values:dtype(),
      Tindices = "int64",
      adjoint_a = options.adjoint_a == true,
      adjoint_b = options.adjoint_b == true,
    },
  })[1]
end

function Context:sparse_tensor_dense_add(indices, values, shape, b)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  return self:execute("SparseTensorDenseAdd", {
    indices, values, shape_tensor, b,
  }, {
    attrs = { T = values:dtype(), Tindices = "int64" },
  })[1]
end

function Context:sparse_dense_cwise_add(indices, values, shape, dense)
  return eager_sparse_dense_cwise(self, "SparseDenseCwiseAdd", indices,
    values, shape, dense)
end

function Context:sparse_dense_cwise_div(indices, values, shape, dense)
  return eager_sparse_dense_cwise(self, "SparseDenseCwiseDiv", indices,
    values, shape, dense)
end

function Context:sparse_dense_cwise_mul(indices, values, shape, dense)
  return eager_sparse_dense_cwise(self, "SparseDenseCwiseMul", indices,
    values, shape, dense)
end

function Context:sparse_slice(indices, values, shape, start, size)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local function int64_op(value)
    return type(value) == "table" and self:constant(value, "int64") or value
  end
  return self:execute("SparseSlice", {
    indices, values, int64_op(shape), int64_op(start), int64_op(size),
  }, {
    attrs = { T = values:dtype() },
    num_outputs = 3,
  })
end

local function eager_sparse_segment_grad_v2(context, op_type, grad, indices,
    segment_ids, output_dim0)
  return context:execute(op_type, {
    grad, indices, segment_ids,
    context:constant(output_dim0, "int32"),
  }, {
    attrs = {
      T = grad:dtype(),
      Tidx = indices:dtype(),
      Tsegmentids = segment_ids:dtype(),
    },
    num_outputs = 2,
  })
end

function Context:sparse_segment_sum_grad_v2(grad, indices, segment_ids,
    output_dim0)
  return eager_sparse_segment_grad_v2(self, "SparseSegmentSumGradV2", grad,
    indices, segment_ids, output_dim0)
end

function Context:sparse_segment_mean_grad_v2(grad, indices, segment_ids,
    output_dim0)
  return eager_sparse_segment_grad_v2(self, "SparseSegmentMeanGradV2", grad,
    indices, segment_ids, output_dim0)
end

function Context:sparse_segment_sqrt_n_grad_v2(grad, indices, segment_ids,
    output_dim0)
  return eager_sparse_segment_grad_v2(self, "SparseSegmentSqrtNGradV2", grad,
    indices, segment_ids, output_dim0)
end

local function eager_sparse_sparse(context, op_type, a_indices, a_values,
    a_shape, b_indices, b_values, b_shape)
  if a_indices:dtype() == "int32" then a_indices = context:cast(a_indices, "int64") end
  if b_indices:dtype() == "int32" then b_indices = context:cast(b_indices, "int64") end
  local function shape_tensor(value)
    return type(value) == "table" and value._source == nil and
      context:constant(value, "int64") or value
  end
  return context:execute(op_type, {
    a_indices, a_values, shape_tensor(a_shape),
    b_indices, b_values, shape_tensor(b_shape),
  }, {
    attrs = { T = a_values:dtype() },
    num_outputs = 2,
  })
end

function Context:sparse_sparse_minimum(a_indices, a_values, a_shape,
    b_indices, b_values, b_shape)
  return eager_sparse_sparse(self, "SparseSparseMinimum", a_indices, a_values,
    a_shape, b_indices, b_values, b_shape)
end

function Context:sparse_sparse_maximum(a_indices, a_values, a_shape,
    b_indices, b_values, b_shape)
  return eager_sparse_sparse(self, "SparseSparseMaximum", a_indices, a_values,
    a_shape, b_indices, b_values, b_shape)
end

function Context:dense_count_sparse_output(values, weights, options)
  options = options or {}
  local output_dtype = options.output_type or "int64"
  local weights_tensor = weights
  if type(weights) ~= "table" or weights._source == nil then
    weights_tensor = self:constant(weights or 1, output_dtype)
  end
  return self:execute("DenseCountSparseOutput", { values, weights_tensor }, {
    attrs = {
      T = values:dtype(),
      output_type = output_dtype,
      minlength = { int = options.minlength or -1 },
      maxlength = { int = options.maxlength or -1 },
      binary_output = options.binary_output == true,
    },
    num_outputs = 3,
  })
end

function Context:random_index_shuffle(index, seed, max_index, options)
  options = options or {}
  local index_dtype = index:dtype()
  local seed_tensor = seed
  if type(seed) ~= "table" or seed._source == nil then
    seed_tensor = type(seed) == "table" and self:constant(seed, "int64") or
      self:constant(seed, "int64")
  end
  local max_tensor = max_index
  if type(max_index) ~= "table" or max_index._source == nil then
    max_tensor = self:constant(max_index, index_dtype)
  end
  return self:execute("RandomIndexShuffle", {
    index, seed_tensor, max_tensor,
  }, {
    attrs = {
      dtype = index_dtype,
      Tseed = seed_tensor:dtype(),
      rounds = { int = options.rounds or 4 },
    },
  })[1]
end

function Context:sparse_bincount(indices, values, dense_shape, size, weights,
    options)
  options = options or {}
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(dense_shape) == "table" and
    dense_shape._source == nil and
    self:constant(dense_shape, "int64") or dense_shape
  local size_tensor = type(size) == "table" and
    self:constant(size, values:dtype()) or self:constant(size, values:dtype())
  local weights_tensor = weights
  if type(weights) ~= "table" or weights._source == nil then
    weights_tensor = self:constant(weights or 1, "int32")
  end
  return self:execute("SparseBincount", {
    indices, values, shape_tensor, size_tensor, weights_tensor,
  }, {
    attrs = {
      Tidx = values:dtype(),
      T = weights_tensor:dtype(),
      binary_output = options.binary_output == true,
    },
  })[1]
end

function Context:sparse_count_sparse_output(indices, values, dense_shape,
    weights, options)
  options = options or {}
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(dense_shape) == "table" and
    dense_shape._source == nil and
    self:constant(dense_shape, "int64") or dense_shape
  local output_dtype = options.output_type or "int64"
  local weights_tensor = weights
  if type(weights) ~= "table" or weights._source == nil then
    weights_tensor = self:constant(weights or 1, output_dtype)
  end
  return self:execute("SparseCountSparseOutput", {
    indices, values, shape_tensor, weights_tensor,
  }, {
    attrs = {
      T = values:dtype(),
      output_type = output_dtype,
      minlength = { int = options.minlength or -1 },
      maxlength = { int = options.maxlength or -1 },
      binary_output = options.binary_output == true,
    },
    num_outputs = 3,
  })
end

function Context:sparse_add_grad(backprop_val_grad, a_indices, b_indices,
    sum_indices)
  if a_indices:dtype() == "int32" then a_indices = self:cast(a_indices, "int64") end
  if b_indices:dtype() == "int32" then b_indices = self:cast(b_indices, "int64") end
  if sum_indices:dtype() == "int32" then
    sum_indices = self:cast(sum_indices, "int64")
  end
  return self:execute("SparseAddGrad", {
    backprop_val_grad, a_indices, b_indices, sum_indices,
  }, {
    attrs = { T = backprop_val_grad:dtype() },
    num_outputs = 2,
  })
end

function Context:sparse_fill_empty_rows_grad(reverse_index_map, grad_values)
  if reverse_index_map:dtype() == "int32" then
    reverse_index_map = self:cast(reverse_index_map, "int64")
  end
  return self:execute("SparseFillEmptyRowsGrad", {
    reverse_index_map, grad_values,
  }, {
    attrs = { T = grad_values:dtype() },
    num_outputs = 2,
  })
end

local function eager_sparse_segment_grad(context, op_type, grad, indices,
    segment_ids, output_dim0)
  return context:execute(op_type, {
    grad, indices, segment_ids,
    context:constant(output_dim0, "int32"),
  }, {
    attrs = {
      T = grad:dtype(),
      Tidx = indices:dtype(),
      Tsegmentids = segment_ids:dtype(),
    },
  })[1]
end

function Context:sparse_segment_sum_grad(grad, indices, segment_ids,
    output_dim0)
  return eager_sparse_segment_grad(self, "SparseSegmentSumGrad", grad,
    indices, segment_ids, output_dim0)
end

function Context:sparse_segment_mean_grad(grad, indices, segment_ids,
    output_dim0)
  return eager_sparse_segment_grad(self, "SparseSegmentMeanGrad", grad,
    indices, segment_ids, output_dim0)
end

function Context:sparse_segment_sqrt_n_grad(grad, indices, segment_ids,
    output_dim0)
  return eager_sparse_segment_grad(self, "SparseSegmentSqrtNGrad", grad,
    indices, segment_ids, output_dim0)
end

function Context:sparse_add(a_indices, a_values, a_shape, b_indices,
    b_values, b_shape, threshold)
  if a_indices:dtype() == "int32" then a_indices = self:cast(a_indices, "int64") end
  if b_indices:dtype() == "int32" then b_indices = self:cast(b_indices, "int64") end
  local function as_shape(value)
    return type(value) == "table" and self:constant(value, "int64") or value
  end
  local threshold_tensor = type(threshold) == "table" and
    threshold.dtype ~= nil and threshold or
    self:constant(threshold or 0, a_values:dtype())
  return self:execute("SparseAdd", {
    a_indices, a_values, as_shape(a_shape),
    b_indices, b_values, as_shape(b_shape), threshold_tensor,
  }, {
    attrs = { T = a_values:dtype(), Treal = a_values:dtype() },
    num_outputs = 3,
  })
end

function Context:sparse_reorder(indices, values, shape)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  return self:execute("SparseReorder", {
    indices, values, shape_tensor,
  }, {
    attrs = { T = values:dtype() },
    num_outputs = 2,
  })
end

function Context:sparse_softmax(indices, values, shape)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  return self:execute("SparseSoftmax", {
    indices, values, shape_tensor,
  }, {
    attrs = { T = values:dtype() },
  })[1]
end

function Context:sparse_reshape(indices, shape, new_shape)
  if indices:dtype() == "int32" then indices = self:cast(indices, "int64") end
  local shape_tensor = type(shape) == "table" and
    self:constant(shape, "int64") or shape
  local new_shape_tensor = type(new_shape) == "table" and
    self:constant(new_shape, "int64") or new_shape
  return self:execute("SparseReshape", {
    indices, shape_tensor, new_shape_tensor,
  }, {
    attrs = {},
    num_outputs = 2,
  })
end

function Context:sparse_reduce_sum_sparse(indices, values, shape,
    reduction_axes, keep_dims)
  return eager_sparse_reduce_sparse(self, "SparseReduceSumSparse", indices,
    values, shape, reduction_axes, keep_dims)
end

function Context:sparse_reduce_max_sparse(indices, values, shape,
    reduction_axes, keep_dims)
  return eager_sparse_reduce_sparse(self, "SparseReduceMaxSparse", indices,
    values, shape, reduction_axes, keep_dims)
end

function Context:histogram_fixed_width(values, value_range, nbins, dtype)
  local value_dtype = values:dtype()
  local range_tensor = type(value_range) == "table" and
    self:constant(value_range, value_dtype) or value_range
  return self:execute("HistogramFixedWidth", {
    values, range_tensor, self:constant(nbins, "int32"),
  }, {
    attrs = { T = value_dtype, dtype = dtype or "int32" },
  })[1]
end

function Context:dense_bincount(input, size, weights, options)
  options = options or {}
  local weights_tensor = weights
  if type(weights) ~= "table" or weights._source == nil then
    weights_tensor = self:constant(weights or 1, "float32")
  end
  return self:execute("DenseBincount", {
    input, self:constant(size, "int32"), weights_tensor,
  }, {
    attrs = {
      Tidx = input:dtype(),
      T = weights_tensor:dtype(),
      binary_output = options.binary_output == true,
    },
  })[1]
end

function Context:unique_v2(input, axis, out_idx)
  return self:execute("UniqueV2", {
    input, self:constant({ axis or 0 }, "int64"),
  }, {
    attrs = { T = input:dtype(), Taxis = "int64", out_idx = out_idx or "int32" },
    num_outputs = 2,
  })
end

function Context:unique_with_counts_v2(input, axis, out_idx)
  return self:execute("UniqueWithCountsV2", {
    input, self:constant({ axis or 0 }, "int64"),
  }, {
    attrs = { T = input:dtype(), Taxis = "int64", out_idx = out_idx or "int32" },
    num_outputs = 3,
  })
end

function Context:fused_batch_norm_grad(y_backprop, x, scale, mean, variance,
    options)
  options = options or {}
  return self:execute("FusedBatchNormGrad", {
    y_backprop, x, scale, mean, variance,
  }, {
    attrs = {
      T = x:dtype(),
      epsilon = { float = options.epsilon or 1e-4 },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      is_training = options.training ~= false,
    },
    num_outputs = 5,
  })
end

function Context:pow(a, exponent)
  local exponent_tensor = type(exponent) == "number" and
    self:constant(exponent, a:dtype()) or exponent
  return self:execute("Pow", { a, exponent_tensor },
    { attrs = { T = a:dtype() } })[1]
end

local function eager_random_scalar(context, dtype, seed, minimum, maximum)
  local uniform = context:random_uniform({ 1 }, dtype, seed)
  local value = context:squeeze(uniform, 0)
  return context:add(context:mul(value, context:constant(maximum - minimum,
    dtype)), context:constant(minimum, dtype))
end

function Context:random_flip_left_right(a, seed)
  local condition = self:greater(self:random_uniform({ 1 }, a:dtype(), seed),
    self:constant(0.5, a:dtype()))
  condition = self:squeeze(condition, 0)
  return self:where(condition, self:flip_left_right(a), a)
end

function Context:random_flip_up_down(a, seed)
  local condition = self:greater(self:random_uniform({ 1 }, a:dtype(), seed),
    self:constant(0.5, a:dtype()))
  condition = self:squeeze(condition, 0)
  return self:where(condition, self:flip_up_down(a), a)
end

function Context:random_brightness(a, max_delta, seed)
  return self:add(a, eager_random_scalar(self, a:dtype(), seed, -max_delta,
    max_delta))
end

function Context:random_contrast(a, lower, upper, seed)
  local factor = eager_random_scalar(self, "float32", seed, lower, upper)
  return self:execute("AdjustContrastv2", { a, factor },
    { attrs = { T = a:dtype() } })[1]
end

function Context:random_saturation(a, lower, upper, seed)
  local factor = eager_random_scalar(self, "float32", seed, lower, upper)
  return self:execute("AdjustSaturation", { a, factor },
    { attrs = { T = a:dtype() } })[1]
end

function Context:adjust_hue(a, delta)
  return self:execute("AdjustHue", { a, self:constant(delta, "float32") }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:adjust_contrast(a, factor)
  return self:execute("AdjustContrastv2",
    { a, self:constant(factor, "float32") }, { attrs = { T = a:dtype() } })[1]
end

function Context:adjust_saturation(a, factor)
  return self:execute("AdjustSaturation",
    { a, self:constant(factor, "float32") }, { attrs = { T = a:dtype() } })[1]
end

function Context:adjust_gamma(a, gamma)
  if type(gamma) ~= "number" or gamma <= 0 then
    error("eager adjust_gamma gamma must be positive", 2)
  end
  return self:pow(a, gamma)
end

function Context:adjust_brightness(a, delta)
  if type(delta) ~= "number" then
    error("eager adjust_brightness delta must be a number", 2)
  end
  return self:add(a, self:constant(delta, a:dtype()))
end

local COLOR_MATRICES = {
  rgb_to_yiq = {
    { 0.299, 0.587, 0.114 },
    { 0.595716, -0.274453, -0.321263 },
    { 0.211456, -0.522591, 0.311135 },
  },
  yiq_to_rgb = {
    { 1, 0.9563, 0.6210 },
    { 1, -0.2721, -0.6474 },
    { 1, -1.1070, 1.7046 },
  },
  rgb_to_yuv = {
    { 0.299, 0.587, 0.114 },
    { -0.14713, -0.28886, 0.436 },
    { 0.615, -0.51499, -0.10001 },
  },
  yuv_to_rgb = {
    { 1, 0, 1.13983 },
    { 1, -0.39465, -0.58060 },
    { 1, 2.03211, 0 },
  },
}

function Context:rgba_to_rgb(a)
  local shape = a:shape()
  if shape == nil or #shape < 1 or shape[#shape] ~= 4 then
    error("eager rgba_to_rgb expects trailing channel dimension 4", 2)
  end
  local begin, size = {}, {}
  for dimension = 1, #shape do
    begin[dimension] = 0
    size[dimension] = shape[dimension]
  end
  size[#shape] = 3
  return self:slice(a, begin, size)
end

function Context:rgb_to_rgba(a)
  local shape = a:shape()
  if shape == nil or #shape < 1 or shape[#shape] ~= 3 then
    error("eager rgb_to_rgba expects trailing channel dimension 3", 2)
  end
  local alpha_shape = {}
  for dimension = 1, #shape do alpha_shape[dimension] = shape[dimension] end
  alpha_shape[#shape] = 1
  local alpha = self:ones(alpha_shape, a:dtype())
  return self:concat({ a, alpha }, #shape - 1)
end

local IMAGE_DTYPE_MAX = {
  uint8 = 255, uint16 = 65535, int32 = 2147483647,
  int64 = 9223372036854775807, int16 = 32767,
}

local function eager_image_float(dtype)
  return dtype == "float16" or dtype == "float32" or dtype == "float64" or
    dtype == "bfloat16"
end

function Context:convert_image_dtype(a, dst_dtype)
  local source_dtype = a:dtype()
  if source_dtype == dst_dtype then return self:cast(a, dst_dtype) end
  local source_integer = IMAGE_DTYPE_MAX[source_dtype] ~= nil
  local target_integer = IMAGE_DTYPE_MAX[dst_dtype] ~= nil
  local output
  if eager_image_float(source_dtype) and target_integer then
    output = self:cast(self:mul(a, self:constant(IMAGE_DTYPE_MAX[dst_dtype],
      source_dtype)), dst_dtype)
  elseif source_integer and eager_image_float(dst_dtype) then
    output = self:mul(self:cast(a, dst_dtype),
      self:constant(1 / IMAGE_DTYPE_MAX[source_dtype], dst_dtype))
  elseif eager_image_float(source_dtype) and eager_image_float(dst_dtype) then
    output = self:cast(a, dst_dtype)
  elseif source_integer and target_integer then
    local ratio = self:cast(a, "float64")
    ratio = self:div(ratio, self:constant(IMAGE_DTYPE_MAX[source_dtype],
      "float64"))
    ratio = self:mul(ratio, self:constant(IMAGE_DTYPE_MAX[dst_dtype],
      "float64"))
    output = self:cast(ratio, dst_dtype)
  else
    error("eager convert_image_dtype does not support " ..
      tostring(source_dtype) .. " -> " .. tostring(dst_dtype), 2)
  end
  return output
end

local function eager_color_matrix_convert(context, input, key)
  local shape = input:shape()
  if shape == nil or #shape < 1 or shape[#shape] ~= 3 then
    error("eager " .. key .. " expects trailing channel dimension 3", 2)
  end
  local flat = context:reshape(input, { -1, 3 })
  local matrix = context:constant(COLOR_MATRICES[key], input:dtype())
  local matrix_t = context:transpose(matrix, { 1, 0 })
  local product = context:matmul(flat, matrix_t)
  return context:reshape(product, shape)
end

function Context:rgb_to_yiq(a)
  return eager_color_matrix_convert(self, a, "rgb_to_yiq")
end

function Context:yiq_to_rgb(a)
  return eager_color_matrix_convert(self, a, "yiq_to_rgb")
end

function Context:rgb_to_yuv(a)
  return eager_color_matrix_convert(self, a, "rgb_to_yuv")
end

function Context:yuv_to_rgb(a)
  return eager_color_matrix_convert(self, a, "yuv_to_rgb")
end

function Context:rgb_to_hsv(a)
  return unary(self, "RGBToHSV", a)
end

function Context:hsv_to_rgb(a)
  return unary(self, "HSVToRGB", a)
end

local function patch_list(values, label)
  if type(values) ~= "table" or #values ~= 4 then
    error("eager extract_image_patches " .. label ..
      " must contain four integers", 2)
  end
  for i, value in ipairs(values) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager extract_image_patches " .. label ..
        " values must be positive integers (index " .. tostring(i) .. ")", 2)
    end
  end
  return values
end

function Context:extract_image_patches(images, ksizes, strides, rates, padding)
  padding = padding or "VALID"
  if padding ~= "VALID" and padding ~= "SAME" then
    error("eager extract_image_patches padding must be VALID or SAME", 2)
  end
  return self:execute("ExtractImagePatches", { images },
    { attrs = { T = images:dtype(),
      ksizes = { ints = patch_list(ksizes, "ksizes") },
      strides = { ints = patch_list(strides, "strides") },
      rates = { ints = patch_list(rates, "rates") },
      padding = { string = padding } } })[1]
end

local function glimpse_size(size)
  if type(size) ~= "table" or #size ~= 2 then
    error("eager extract_glimpse size must contain height and width", 2)
  end
  for i, value in ipairs(size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager extract_glimpse size values must be positive integers " ..
        "(index " .. tostring(i) .. ")", 2)
    end
  end
  return size
end

function Context:extract_glimpse(image, size, offsets, options)
  options = options or {}
  local noise = options.noise or "uniform"
  if noise ~= "uniform" and noise ~= "gaussian" and noise ~= "zero" then
    error("eager extract_glimpse noise must be uniform, gaussian, or zero", 2)
  end
  return self:execute("ExtractGlimpse", {
    image, self:constant(glimpse_size(size), "int32"), offsets,
  }, { attrs = { T = image:dtype(),
    centered = options.centered ~= false,
    normalized = options.normalized ~= false,
    uniform_noise = options.uniform_noise ~= false,
    noise = { string = noise } } })[1]
end

function Context:draw_bounding_boxes(images, boxes)
  return self:execute("DrawBoundingBoxes", { images, boxes },
    { attrs = { T = images:dtype() } })[1]
end

function Context:rgb_to_grayscale(a)
  local weights = self:constant({ 0.2989, 0.587, 0.114 }, a:dtype())
  return self:reduce_sum(self:mul(a, weights), { -1 }, true)
end

function Context:grayscale_to_rgb(a)
  return self:tile(a, { 1, 1, 1, 3 })
end

function Context:cast(a, dst_dtype)
  local dtype = Tensor.dtype_info(dst_dtype)
  return self:execute("Cast", { a },
    { attrs = { SrcT = a:dtype(), DstT = dtype } })[1]
end

function Context:transpose(a, perm)
  if type(perm) ~= "table" or #perm == 0 then
    error("eager transpose expects a non-empty permutation table", 2)
  end
  local permutation = self:constant(perm, "int32")
  return self:execute("Transpose", { a, permutation },
    { attrs = { T = a:dtype(), Tperm = "int32" } })[1]
end

function Context:matrix_transpose(a)
  local shape = a:shape()
  if #shape < 2 then
    error("eager matrix_transpose expects rank at least 2", 2)
  end
  local perm = {}
  for axis = 0, #shape - 1 do perm[#perm + 1] = axis end
  local last = #perm
  perm[last], perm[last - 1] = perm[last - 1], perm[last]
  return self:transpose(a, perm)
end

function Context:expand_dims(a, axis)
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("eager expand_dims expects an integer axis", 2)
  end
  local dimension = self:constant(axis, "int32")
  return self:execute("ExpandDims", { a, dimension },
    { attrs = { T = a:dtype(), Tdim = "int32" } })[1]
end

function Context:squeeze(a, axis)
  local attrs = { T = a:dtype() }
  if axis ~= nil then
    if type(axis) == "number" then axis = { axis } end
    if type(axis) ~= "table" then
      error("eager squeeze expects an integer axis or table", 2)
    end
    attrs.squeeze_dims = { ints = axis }
  end
  return self:execute("Squeeze", { a }, { attrs = attrs })[1]
end

local function reduction(context, op_type, input, axes, keep_dims)
  if type(axes) ~= "table" then
    error("eager " .. op_type:lower() .. " expects an axes table", 3)
  end
  for _, axis in ipairs(axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("eager reduction axes must be integers", 3)
    end
  end
  local axis_tensor = context:constant(axes, "int32")
  return context:execute(op_type, { input, axis_tensor },
    { attrs = { T = input:dtype(), Tidx = "int32",
      keep_dims = keep_dims and true or false } })[1]
end

function Context:reduce_sum(a, axes, keep_dims)
  return reduction(self, "Sum", a, axes, keep_dims)
end

function Context:reduce_mean(a, axes, keep_dims)
  return reduction(self, "Mean", a, axes, keep_dims)
end

function Context:reduce_max(a, axes, keep_dims)
  return reduction(self, "Max", a, axes, keep_dims)
end

function Context:reduce_min(a, axes, keep_dims)
  return reduction(self, "Min", a, axes, keep_dims)
end

function Context:reduce_prod(a, axes, keep_dims)
  return reduction(self, "Prod", a, axes, keep_dims)
end

function Context:reduce_all(a, axes, keep_dims)
  return reduction(self, "All", a, axes, keep_dims)
end

function Context:reduce_any(a, axes, keep_dims)
  return reduction(self, "Any", a, axes, keep_dims)
end

function Context:reduce_variance(a, axes, keep_dims)
  if type(axes) ~= "table" then
    error("eager reduce_variance expects an axes table", 2)
  end
  local mean = self:reduce_mean(a, axes, true)
  local centered = self:sub(a, mean)
  local squared = self:mul(centered, centered)
  return self:reduce_mean(squared, axes, keep_dims)
end

function Context:reduce_stddev(a, axes, keep_dims)
  if type(axes) ~= "table" then
    error("eager reduce_stddev expects an axes table", 2)
  end
  return self:sqrt(self:reduce_variance(a, axes, keep_dims))
end

function Context:norm(a, axes, ord, keep_dims)
  if type(axes) ~= "table" then
    error("eager norm expects an axes table", 2)
  end
  ord = string.lower(ord or "l2")
  if ord == "l1" or ord == "manhattan" then
    return self:reduce_sum(self:abs(a), axes, keep_dims)
  elseif ord == "l2" or ord == "euclidean" or ord == "fro" then
    return self:sqrt(self:reduce_sum(self:square(a), axes, keep_dims))
  end
  error("eager norm ord must be l1, l2, euclidean, manhattan, or fro", 2)
end

function Context:l2_normalize(a, axis, epsilon)
  axis = axis or { 0 }
  if type(axis) == "number" then axis = { axis } end
  if type(axis) ~= "table" then
    error("eager l2_normalize expects an axis or axes table", 2)
  end
  local norm = self:norm(a, axis, "l2", true)
  local eps = self:constant(epsilon or 1e-12, a:dtype())
  return self:div(a, self:maximum(norm, eps))
end

function Context:global_norm(tensors)
  if type(tensors) ~= "table" or #tensors == 0 then
    error("eager global_norm expects a non-empty tensor list", 2)
  end
  local total
  for _, tensor in ipairs(tensors) do
    local shape = tensor:shape()
    local axes = {}
    for axis = 1, #shape do axes[axis] = axis - 1 end
    local squared = self:square(tensor)
    local sum = #axes == 0 and squared or
      self:reduce_sum(squared, axes)
    total = total == nil and sum or self:add(total, sum)
  end
  return self:sqrt(total)
end

function Context:reduce_logsumexp(a, axes, keep_dims)
  if type(axes) ~= "table" then
    error("eager reduce_logsumexp expects an axes table", 2)
  end
  local maximum = self:reduce_max(a, axes, true)
  local centered = self:sub(a, maximum)
  local total = self:reduce_sum(self:exp(centered), axes, keep_dims)
  local logarithm = self:log(total)
  local reduced_max = keep_dims and maximum or self:reduce_max(a, axes, false)
  return self:add(logarithm, reduced_max)
end

function Context:add_n(inputs)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("eager add_n expects a non-empty input list", 2)
  end
  return self:execute("AddN", inputs,
    { attrs = { T = inputs[1]:dtype(), N = { int = #inputs } } })[1]
end

local function arg_reduction(context, op_type, a, axis, output_dtype)
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("eager " .. op_type:lower() .. " expects an integer axis", 3)
  end
  local dtype = Tensor.dtype_info(output_dtype or "int64")
  local dimension = context:constant(axis, "int32")
  return context:execute(op_type, { a, dimension },
    { attrs = { T = a:dtype(), Tidx = "int32", output_type = dtype } })[1]
end

function Context:argmax(a, axis, output_dtype)
  return arg_reduction(self, "ArgMax", a, axis, output_dtype)
end

function Context:argmin(a, axis, output_dtype)
  return arg_reduction(self, "ArgMin", a, axis, output_dtype)
end

function Context:top_k(a, k, sorted)
  if type(k) ~= "number" or k % 1 ~= 0 or k < 1 then
    error("eager top_k expects a positive integer k", 2)
  end
  local k_tensor = self:constant(k, "int32")
  return self:execute("TopKV2", { a, k_tensor },
    { attrs = { T = a:dtype(), sorted = sorted ~= false }, num_outputs = 2 })
end

local function sorted_top_k(context, a, length, descending)
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 then
    error("eager sort length must be a positive integer", 2)
  end
  local outputs = context:top_k(a, length, true)
  if descending == true then return outputs[1], outputs[2] end
  return context:reverse(outputs[1], { 0 }),
    context:reverse(outputs[2], { 0 })
end

function Context:sort(a, length, descending)
  return (sorted_top_k(self, a, length, descending))
end

function Context:argsort(a, length, descending)
  local _, indices = sorted_top_k(self, a, length, descending)
  return indices
end

function Context:in_top_k(predictions, targets, k)
  if type(k) ~= "number" or k % 1 ~= 0 or k < 1 then
    error("eager in_top_k expects a positive integer k", 2)
  end
  return self:execute("InTopK", { predictions, targets },
    { attrs = { T = targets:dtype(), k = { int = k } } })[1]
end

function Context:relu(a)
  return unary(self, "Relu", a)
end

function Context:relu6(a)
  return unary(self, "Relu6", a)
end

function Context:gelu(a)
  local scaled = self:div(a, self:constant(math.sqrt(2)))
  local cdf = self:add(self:constant(1), self:erf(scaled))
  return self:mul(self:mul(a, cdf), self:constant(0.5))
end

function Context:swish(a)
  return self:mul(a, self:sigmoid(a))
end

function Context:mish(a)
  return self:mul(a, self:tanh(self:softplus(a)))
end

function Context:hard_sigmoid(a)
  local shifted = self:add(self:mul(a, self:constant(0.2)),
    self:constant(0.5))
  return self:minimum(self:maximum(shifted, self:constant(0)),
    self:constant(1))
end

function Context:hard_swish(a)
  return self:mul(a, self:hard_sigmoid(a))
end

local function eager_four_values(value, default)
  if value == nil then value = default end
  if type(value) == "number" then return { 1, value, value, 1 } end
  if type(value) ~= "table" or #value ~= 4 then
    error("eager convolution parameter must be a number or four values", 3)
  end
  return value
end

function Context:conv2d(a, filter, strides, padding, options)
  options = options or {}
  return self:execute("Conv2D", { a, filter }, {
    attrs = {
      T = a:dtype(),
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      dilations = { ints = eager_four_values(options.dilations, 1) },
      use_cudnn_on_gpu = false,
    },
  })[1]
end

function Context:depthwise_conv2d(a, filter, strides, padding, options)
  options = options or {}
  return self:execute("DepthwiseConv2dNative", { a, filter }, {
    attrs = {
      T = a:dtype(),
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      dilations = { ints = eager_four_values(options.dilations, 1) },
    },
  })[1]
end

local function eager_five_values(value, default)
  if value == nil then value = default end
  if type(value) == "number" then return { 1, value, value, value, 1 } end
  if type(value) ~= "table" or #value ~= 5 then
    error("eager 3-D parameter must be a number or five values", 3)
  end
  return value
end

function Context:conv2d_transpose(input, filter, output_shape, strides, padding,
    options)
  return self:conv2d_backprop_input(output_shape, filter, input, strides,
    padding, options)
end

function Context:conv2d_backprop_input(output_shape, filter, out_backprop,
    strides, padding, options)
  options = options or {}
  return self:execute("Conv2DBackpropInput", {
    self:constant(output_shape, "int32"), filter, out_backprop,
  }, {
    attrs = {
      T = out_backprop:dtype(),
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      dilations = { ints = eager_four_values(options.dilations, 1) },
    },
  })[1]
end

function Context:conv2d_backprop_filter(input, filter_sizes, out_backprop,
    strides, padding, options)
  options = options or {}
  return self:execute("Conv2DBackpropFilter", {
    input, self:constant(filter_sizes, "int32"), out_backprop,
  }, {
    attrs = {
      T = input:dtype(),
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      dilations = { ints = eager_four_values(options.dilations, 1) },
    },
  })[1]
end

function Context:depthwise_conv2d_backprop_input(input_sizes, filter,
    out_backprop, strides, padding, options)
  options = options or {}
  return self:execute("DepthwiseConv2dNativeBackpropInput", {
    self:constant(input_sizes, "int32"), filter, out_backprop,
  }, {
    attrs = {
      T = out_backprop:dtype(),
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      dilations = { ints = eager_four_values(options.dilations, 1) },
    },
  })[1]
end

function Context:depthwise_conv2d_backprop_filter(input, filter_sizes,
    out_backprop, strides, padding, options)
  options = options or {}
  return self:execute("DepthwiseConv2dNativeBackpropFilter", {
    input, self:constant(filter_sizes, "int32"), out_backprop,
  }, {
    attrs = {
      T = input:dtype(),
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      dilations = { ints = eager_four_values(options.dilations, 1) },
    },
  })[1]
end

function Context:max_pool_with_argmax(a, ksize, strides, padding, options)
  options = options or {}
  return self:execute("MaxPoolWithArgmax", { a }, {
    attrs = {
      T = a:dtype(),
      ksize = { ints = eager_four_values(ksize, 1) },
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      Targmax = options.argmax_dtype or "int64",
      include_batch_in_index = options.include_batch_in_index == true,
    },
    num_outputs = 2,
  })
end

function Context:conv3d_backprop_filter(input, filter_sizes, out_backprop,
    strides, padding, options)
  options = options or {}
  return self:execute("Conv3DBackpropFilterV2", {
    input, self:constant(filter_sizes, "int32"), out_backprop,
  }, {
    attrs = {
      T = input:dtype(),
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
      dilations = { ints = eager_five_values(options.dilations, 1) },
    },
  })[1]
end

function Context:avg_pool3d_grad(orig_input_shape, grad, ksize, strides,
    padding, options)
  options = options or {}
  return self:execute("AvgPool3DGrad", {
    self:constant(orig_input_shape, "int32"), grad,
  }, {
    attrs = {
      T = grad:dtype(),
      ksize = { ints = eager_five_values(ksize, 1) },
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
    },
  })[1]
end

function Context:max_pool3d_grad_grad(orig_input, orig_output, grad, ksize,
    strides, padding, options)
  options = options or {}
  return self:execute("MaxPool3DGradGrad", { orig_input, orig_output, grad }, {
    attrs = {
      T = grad:dtype(),
      ksize = { ints = eager_five_values(ksize, 1) },
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
    },
  })[1]
end

function Context:max_pool_grad_grad_v2(orig_input, orig_output, grad, ksize,
    strides, padding, options)
  options = options or {}
  local ksize_tensor = type(ksize) == "table" and
    self:constant(ksize, "int32") or ksize
  local strides_tensor = type(strides) == "table" and
    self:constant(strides, "int32") or strides
  return self:execute("MaxPoolGradGradV2", {
    orig_input, orig_output, grad, ksize_tensor, strides_tensor,
  }, {
    attrs = {
      T = grad:dtype(),
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
    },
  })[1]
end

function Context:max_pool3d_grad(orig_input, orig_output, grad, ksize, strides,
    padding, options)
  options = options or {}
  return self:execute("MaxPool3DGrad", { orig_input, orig_output, grad }, {
    attrs = {
      T = grad:dtype(),
      TInput = orig_input:dtype(),
      ksize = { ints = eager_five_values(ksize, 1) },
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
    },
  })[1]
end

function Context:avg_pool_grad(orig_input_shape, grad, ksize, strides, padding,
    options)
  options = options or {}
  return self:execute("AvgPoolGrad", {
    self:constant(orig_input_shape, "int32"), grad,
  }, {
    attrs = {
      T = grad:dtype(),
      ksize = { ints = eager_four_values(ksize, 1) },
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
    },
  })[1]
end

function Context:max_pool_grad_grad(orig_input, orig_output, grad, ksize,
    strides, padding, options)
  options = options or {}
  return self:execute("MaxPoolGradGrad", { orig_input, orig_output, grad }, {
    attrs = {
      T = grad:dtype(),
      ksize = { ints = eager_four_values(ksize, 1) },
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
    },
  })[1]
end

function Context:max_pool_grad(orig_input, orig_output, grad, ksize, strides,
    padding, options)
  options = options or {}
  return self:execute("MaxPoolGrad", { orig_input, orig_output, grad }, {
    attrs = {
      T = grad:dtype(),
      ksize = { ints = eager_four_values(ksize, 1) },
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
    },
  })[1]
end

function Context:conv1d(a, filter, stride, padding, options)
  local lifted = self:expand_dims(a, 1)
  local convolved = self:conv2d(lifted, filter, { 1, 1, stride or 1, 1 },
    padding, options)
  return self:squeeze(convolved, 1)
end

function Context:conv3d(a, filter, strides, padding, options)
  options = options or {}
  return self:execute("Conv3D", { a, filter }, {
    attrs = {
      T = a:dtype(),
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
      dilations = { ints = eager_five_values(options.dilations, 1) },
    },
  })[1]
end

function Context:conv3d_transpose(a, filter, output_shape, strides, padding,
    options)
  options = options or {}
  return self:execute("Conv3DBackpropInputV2", {
    self:constant(output_shape, "int32"), filter, a,
  }, {
    attrs = {
      T = a:dtype(),
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "SAME") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
      dilations = { ints = eager_five_values(options.dilations, 1) },
    },
  })[1]
end

function Context:max_pool3d(a, ksize, strides, padding, options)
  options = options or {}
  return self:execute("MaxPool3D", { a }, {
    attrs = {
      T = a:dtype(),
      ksize = { ints = eager_five_values(ksize, 1) },
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
    },
  })[1]
end

function Context:avg_pool3d(a, ksize, strides, padding, options)
  options = options or {}
  return self:execute("AvgPool3D", { a }, {
    attrs = {
      T = a:dtype(),
      ksize = { ints = eager_five_values(ksize, 1) },
      strides = { ints = eager_five_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NDHWC") },
    },
  })[1]
end

function Context:depthwise_conv1d(a, filter, strides, padding, options)
  local lifted = self:expand_dims(a, 1)
  local convolved = self:depthwise_conv2d(lifted, filter,
    { 1, 1, strides or 1, 1 }, padding, options)
  return self:squeeze(convolved, 1)
end

function Context:separable_conv1d(a, depthwise_filter, pointwise_filter, strides,
    padding, options)
  local depthwise = self:depthwise_conv1d(a, depthwise_filter, strides,
    padding, options)
  local lifted = self:expand_dims(depthwise, 1)
  local convolved = self:conv2d(lifted, pointwise_filter, 1, padding, options)
  return self:squeeze(convolved, 1)
end

function Context:separable_conv2d(a, depthwise_filter, pointwise_filter, strides,
    padding, options)
  options = options or {}
  local depthwise = self:depthwise_conv2d(a, depthwise_filter, strides,
    padding, options)
  return self:conv2d(depthwise, pointwise_filter, 1, padding, options)
end

function Context:avg_pool(a, ksize, strides, padding, options)
  options = options or {}
  return self:execute("AvgPool", { a }, {
    attrs = {
      T = a:dtype(),
      ksize = { ints = eager_four_values(ksize, 1) },
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
    },
  })[1]
end

function Context:max_pool(a, ksize, strides, padding, options)
  options = options or {}
  return self:execute("MaxPool", { a }, {
    attrs = {
      T = a:dtype(),
      ksize = { ints = eager_four_values(ksize, 1) },
      strides = { ints = eager_four_values(strides, 1) },
      padding = { string = string.upper(padding or "VALID") },
      data_format = { string = string.upper(options.data_format or "NHWC") },
    },
  })[1]
end

function Context:lrn(a, options)
  options = options or {}
  return self:execute("LRN", { a }, {
    attrs = {
      T = a:dtype(),
      depth_radius = { int = options.depth_radius or 5 },
      bias = { float = options.bias or 1 },
      alpha = { float = options.alpha or 1 },
      beta = { float = options.beta or 0.5 },
    },
  })[1]
end

function Context:embedding_lookup(params, ids)
  return self:gather(params, ids, 0)
end

function Context:softmax_cross_entropy_with_logits(logits, labels)
  local log_probabilities = self:log_softmax(logits)
  local weighted = self:mul(labels, log_probabilities)
  local axes = { #logits:shape() - 1 }
  return self:mul(self:reduce_sum(weighted, axes, false),
    self:constant(-1))
end

function Context:adjust_jpeg_quality(image, quality, options)
  options = options or {}
  local encoded = self:encode_jpeg(image, { quality = quality })
  return self:decode_jpeg(encoded, options)
end

function Context:random_crop(image, crop_height, crop_width, seed)
  local shape = image:shape()
  if #shape ~= 3 then error("eager random_crop expects a 3-D image", 2) end
  local height, width = shape[1], shape[2]
  local offset_height = self:cast(self:mul(self:squeeze(
    self:random_uniform({ 1 }, "float32", seed), 0),
    self:constant(height - crop_height)), "int32")
  local offset_width = self:cast(self:mul(self:squeeze(
    self:random_uniform({ 1 }, "float32", seed), 0),
    self:constant(width - crop_width)), "int32")
  local begin = self:stack({ offset_height, offset_width,
    self:constant(0, "int32") })
  local size = self:constant({ crop_height, crop_width, shape[3] }, "int32")
  return self:execute("Slice", { image, begin, size }, {
    attrs = { T = image:dtype(), Index = "int32" },
  })[1]
end

function Context:moments(a, axes, keep_dims)
  local mean = self:reduce_mean(a, axes, true)
  local centered = self:sub(a, mean)
  local variance = self:reduce_mean(self:square(centered), axes, keep_dims)
  return { mean, variance }
end

function Context:sigmoid_cross_entropy_with_logits(logits, labels)
  local relu = self:relu(logits)
  local weighted = self:mul(logits, labels)
  local softplus = self:softplus(self:mul(logits, self:constant(-1)))
  return self:add(self:sub(relu, weighted), softplus)
end

function Context:sparse_softmax_cross_entropy_with_logits(logits, labels)
  return self:execute("SparseSoftmaxCrossEntropyWithLogits", { logits, labels }, {
    attrs = { T = logits:dtype(), Tlabels = "int32" },
  })[1]
end

function Context:log_poisson_loss(logits, targets)
  local rate = self:exp(logits)
  local factorial = self:execute("Lgamma", {
    self:add(targets, self:constant(1)),
  }, { attrs = { T = targets:dtype() } })[1]
  return self:add(self:sub(rate, self:mul(targets, logits)), factorial)
end

function Context:compute_average_loss(loss, global_batch_size)
  local axes = {}
  local shape = loss:shape()
  for i = 1, #shape do axes[i] = i - 1 end
  return self:div(self:reduce_sum(loss, axes, false),
    self:constant(global_batch_size))
end

function Context:ctc_loss(inputs, labels_indices, labels_values, sequence_length,
    options)
  options = options or {}
  return self:execute("CTCLoss", {
    inputs, labels_indices, labels_values, sequence_length,
  }, {
    attrs = {
      T = inputs:dtype(),
      preprocess_collapse_repeated =
        options.preprocess_collapse_repeated == true,
      ctc_merge_repeated = options.ctc_merge_repeated ~= false,
      ignore_longer_outputs_than_inputs =
        options.ignore_longer_outputs_than_inputs == true,
    },
    num_outputs = 2,
  })
end

function Context:ctc_greedy_decoder(inputs, sequence_length, options)
  options = options or {}
  return self:execute("CTCGreedyDecoder", { inputs, sequence_length }, {
    attrs = {
      T = inputs:dtype(),
      merge_repeated = options.merge_repeated ~= false,
      blank_index = { int = options.blank_index or -1 },
    },
    num_outputs = 4,
  })
end

function Context:ctc_beam_search_decoder(inputs, sequence_length, beam_width,
    top_paths, options)
  options = options or {}
  return self:execute("CTCBeamSearchDecoder", { inputs, sequence_length }, {
    attrs = {
      T = inputs:dtype(),
      beam_width = { int = beam_width },
      top_paths = { int = top_paths },
      merge_repeated = options.merge_repeated ~= false,
    },
    num_outputs = top_paths * 3 + 1,
  })
end

function Context:nce_loss(inputs, weights, biases, labels, num_sampled)
  local classes = weights:shape()[1]
  local sampled = self:cast(self:mul(self:random_uniform({ num_sampled },
    "float32"), self:constant(classes)), "int32")
  local flat_labels = self:squeeze(labels, 1)
  local true_weight = self:gather(weights, flat_labels)
  local true_bias = self:gather(biases, flat_labels)
  local sampled_weight = self:gather(weights, sampled)
  local sampled_bias = self:gather(biases, sampled)
  local true_logits = self:add(self:reduce_sum(self:mul(inputs, true_weight),
    { 1 }, false), true_bias)
  local sampled_logits = self:add(self:matmul(inputs,
    self:matrix_transpose(sampled_weight)), sampled_bias)
  local true_loss = self:sigmoid_cross_entropy_with_logits(true_logits,
    self:constant(1))
  local sampled_loss = self:sigmoid_cross_entropy_with_logits(sampled_logits,
    self:constant(0))
  return self:mul(self:reduce_sum(self:add(true_loss, sampled_loss),
    { 0, 1 }, false), self:constant(1 / 1))
end

function Context:sampled_softmax_loss(inputs, weights, biases, labels,
    num_sampled)
  local classes = weights:shape()[1]
  local sampled = self:cast(self:mul(self:random_uniform({ num_sampled },
    "float32"), self:constant(classes)), "int32")
  local flat_labels = self:squeeze(labels, 1)
  local true_weight = self:gather(weights, flat_labels)
  local true_bias = self:gather(biases, flat_labels)
  local sampled_weight = self:gather(weights, sampled)
  local sampled_bias = self:gather(biases, sampled)
  local true_logits = self:add(self:reduce_sum(self:mul(inputs, true_weight),
    { 1 }, true), true_bias)
  local sampled_logits = self:add(self:matmul(inputs,
    self:matrix_transpose(sampled_weight)), sampled_bias)
  local logits = self:concat({ true_logits, sampled_logits }, 1)
  local logsumexp = self:reduce_logsumexp(logits, { 1 }, false)
  return self:reduce_mean(self:sub(logsumexp, self:squeeze(true_logits, 1)),
    { 0 }, false)
end

function Context:fused_batch_norm(a, scale, offset, mean, variance, options)
  options = options or {}
  return self:execute("FusedBatchNorm", { a, scale, offset, mean, variance }, {
    attrs = {
      T = a:dtype(),
      epsilon = { float = options.epsilon or 1e-4 },
      data_format = { string = string.upper(options.data_format or "NHWC") },
      is_training = options.training ~= false,
    },
    num_outputs = 5,
  })
end

function Context:fused_batch_norm_v3(a, scale, offset, mean, variance, options)
  options = options or {}
  return self:execute("FusedBatchNormV3",
    { a, scale, offset, mean, variance }, {
      attrs = {
        T = a:dtype(),
        epsilon = { float = options.epsilon or 1e-4 },
        data_format = { string = string.upper(options.data_format or "NHWC") },
        is_training = options.training ~= false,
      },
      num_outputs = 6,
    })
end

function Context:batch_normalization(a, mean, variance, offset, scale, options)
  options = options or {}
  local epsilon = self:constant(options.epsilon or 1e-3)
  local denominator = self:sqrt(self:add(variance, epsilon))
  local normalized = self:div(self:sub(a, mean), denominator)
  return self:add(self:mul(normalized, scale), offset)
end

function Context:bias_add(a, bias, data_format)
  return self:execute("BiasAdd", { a, bias }, {
    attrs = { T = a:dtype(), data_format = { string = data_format or "NHWC" } },
  })[1]
end

function Context:l2_loss(a)
  local shape = a:shape()
  local axes = {}
  for i = 1, #shape do axes[i] = i - 1 end
  local squared = self:mul(a, a)
  return self:mul(self:reduce_sum(squared, axes, false), self:constant(0.5))
end

function Context:crelu(a)
  local negative = self:relu(self:mul(a, self:constant(-1)))
  return self:concat({ self:relu(a), negative }, #a:shape() - 1)
end

function Context:dropout(a, rate, options)
  options = options or {}
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error("eager dropout rate must be in [0, 1)", 2)
  end
  if options.training == false or rate == 0 then return a end
  local shape = a:shape()
  local uniform = self:random_uniform(shape, a:dtype(), options.seed)
  local keep = self:greater(uniform, self:constant(rate, a:dtype()))
  local mask = self:cast(keep, a:dtype())
  local scale = self:constant(1 / (1 - rate), a:dtype())
  return self:mul(self:mul(a, mask), scale)
end

function Context:weighted_cross_entropy_with_logits(logits, targets, pos_weight)
  local one = self:constant(1)
  if type(pos_weight) == "number" then
    pos_weight = self:constant(pos_weight)
  end
  local softplus = self:softplus(self:mul(logits, self:constant(-1)))
  local unweighted = self:mul(self:sub(one, targets), logits)
  local weight = self:add(one,
    self:mul(self:sub(pos_weight, one), targets))
  return self:add(unweighted, self:mul(weight, softplus))
end

function Context:sigmoid(a)
  return unary(self, "Sigmoid", a)
end

function Context:square(a)
  return unary(self, "Square", a)
end

function Context:exp(a)
  return unary(self, "Exp", a)
end

function Context:log(a)
  return unary(self, "Log", a)
end

function Context:sqrt(a)
  return unary(self, "Sqrt", a)
end

function Context:floor(a)
  return unary(self, "Floor", a)
end

function Context:ceil(a)
  return unary(self, "Ceil", a)
end

function Context:round(a)
  return unary(self, "Round", a)
end

function Context:sign(a)
  return unary(self, "Sign", a)
end

function Context:rsqrt(a)
  return unary(self, "Rsqrt", a)
end

function Context:reciprocal(a)
  return unary(self, "Reciprocal", a)
end

function Context:shape(a, out_dtype)
  return self:execute("Shape", { a }, {
    attrs = { T = a:dtype(), out_type = out_dtype or "int32" },
  })[1]
end

function Context:rank(a, out_dtype)
  return self:execute("Rank", { a }, {
    attrs = { T = a:dtype(), out_type = out_dtype or "int32" },
  })[1]
end

function Context:size(a, out_dtype)
  return self:execute("Size", { a }, {
    attrs = { T = a:dtype(), out_type = out_dtype or "int32" },
  })[1]
end

function Context:ensure_shape(a, shape)
  return self:execute("EnsureShape", { a }, {
    attrs = { T = a:dtype(), shape = { shape = shape } },
  })[1]
end

function Context:shape_n(inputs, out_dtype)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("shape_n expects a non-empty input list", 2)
  end
  return self:execute("ShapeN", {}, {
    input_lists = { inputs },
    attrs = { N = #inputs, T = inputs[1]:dtype(),
      out_type = out_dtype or "int32" },
    num_outputs = #inputs,
  })
end

function Context:zeros_like(a)
  return unary(self, "ZerosLike", a)
end

function Context:ones_like(a)
  return unary(self, "OnesLike", a)
end

function Context:identity(a)
  return unary(self, "Identity", a)
end

local function complex_part(context, op_type, a, out_dtype)
  local dtype = out_dtype or
    (a:dtype() == "complex128" and "float64" or "float32")
  return context:execute(op_type, { a },
    { attrs = { T = a:dtype(), Tout = dtype } })[1]
end

function Context:complex(real, imaginary, out_dtype)
  local component_dtype = real:dtype()
  return self:execute("Complex", { real, imaginary }, {
    attrs = {
      T = component_dtype,
      Tout = out_dtype or (component_dtype == "float64" and "complex128" or
        "complex64"),
    },
  })[1]
end

function Context:conj(a)
  return self:execute("Conj", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:real(a, out_dtype)
  return complex_part(self, "Real", a, out_dtype)
end

function Context:imag(a, out_dtype)
  return complex_part(self, "Imag", a, out_dtype)
end

function Context:angle(a, out_dtype)
  return complex_part(self, "Angle", a, out_dtype)
end

local function complex_transform(context, op_type, a)
  return context:execute(op_type, { a },
    { attrs = { Tcomplex = a:dtype() } })[1]
end

function Context:fft(a)
  return complex_transform(self, "FFT", a)
end

function Context:ifft(a)
  return complex_transform(self, "IFFT", a)
end

function Context:fft2d(a)
  return complex_transform(self, "FFT2D", a)
end

function Context:ifft2d(a)
  return complex_transform(self, "IFFT2D", a)
end

function Context:fft3d(a)
  return complex_transform(self, "FFT3D", a)
end

function Context:ifft3d(a)
  return complex_transform(self, "IFFT3D", a)
end

local function fft_shift(context, a, axes, ifft)
  local shape = a:shape()
  if type(axes) == "number" then axes = { axes } end
  if axes == nil then
    axes = {}
    for i = 1, #shape do axes[i] = i - 1 end
  end
  if type(axes) ~= "table" or #axes == 0 then
    error("eager fft shift expects an axis or non-empty axes table", 2)
  end
  local shifts = {}
  for i, axis in ipairs(axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("eager fft shift axes must be integers", 2)
    end
    local dimension = shape[axis + 1]
    if dimension == nil or dimension <= 0 then
      error("eager fft shift requires a static dimension for axis " ..
        tostring(axis), 2)
    end
    shifts[i] = ifft and math.floor((dimension + 1) / 2) or
      math.floor(dimension / 2)
  end
  return context:roll(a, shifts, axes)
end

function Context:fftshift(a, axes)
  return fft_shift(self, a, axes, false)
end

function Context:ifftshift(a, axes)
  return fft_shift(self, a, axes, true)
end

local function fft_length_table(length, label)
  if type(length) ~= "table" or #length == 0 then
    error("eager " .. label .. " expects a non-empty fft_length table", 2)
  end
  for i, dimension in ipairs(length) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error("eager " .. label ..
        " fft_length must contain positive integers (index " ..
        tostring(i) .. ")", 2)
    end
  end
  return length
end

function Context:rfft(a, fft_length, dtype)
  local real_dtype = a:dtype()
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("eager rfft expects float32 or float64 input", 2)
  end
  if dtype ~= nil and dtype ~= "complex64" and dtype ~= "complex128" then
    error("eager rfft dtype must be complex64 or complex128", 2)
  end
  local complex_dtype = dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  local length = self:constant(fft_length_table(fft_length, "rfft"), "int32")
  return self:execute("RFFT", { a, length },
    { attrs = { Treal = real_dtype, Tcomplex = complex_dtype } })[1]
end

function Context:irfft(a, fft_length, dtype)
  local complex_dtype = a:dtype()
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("eager irfft expects complex64 or complex128 input", 2)
  end
  if dtype ~= nil and dtype ~= "float32" and dtype ~= "float64" then
    error("eager irfft dtype must be float32 or float64", 2)
  end
  local real_dtype = dtype or
    (complex_dtype == "complex128" and "float64" or "float32")
  local length = self:constant(fft_length_table(fft_length, "irfft"), "int32")
  return self:execute("IRFFT", { a, length },
    { attrs = { Treal = real_dtype, Tcomplex = complex_dtype } })[1]
end

function Context:rfft2d(a, fft_length, dtype)
  local real_dtype = a:dtype()
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("eager rfft2d expects float32 or float64 input", 2)
  end
  if dtype ~= nil and dtype ~= "complex64" and dtype ~= "complex128" then
    error("eager rfft2d dtype must be complex64 or complex128", 2)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 2 then
    error("eager rfft2d expects a two-element fft_length", 2)
  end
  local complex_dtype = dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  local length = self:constant(fft_length_table(fft_length, "rfft2d"), "int32")
  return self:execute("RFFT2D", { a, length },
    { attrs = { Treal = real_dtype, Tcomplex = complex_dtype } })[1]
end

function Context:irfft2d(a, fft_length, dtype)
  local complex_dtype = a:dtype()
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("eager irfft2d expects complex64 or complex128 input", 2)
  end
  if dtype ~= nil and dtype ~= "float32" and dtype ~= "float64" then
    error("eager irfft2d dtype must be float32 or float64", 2)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 2 then
    error("eager irfft2d expects a two-element fft_length", 2)
  end
  local real_dtype = dtype or
    (complex_dtype == "complex128" and "float64" or "float32")
  local length = self:constant(fft_length_table(fft_length, "irfft2d"), "int32")
  return self:execute("IRFFT2D", { a, length },
    { attrs = { Treal = real_dtype, Tcomplex = complex_dtype } })[1]
end

local function eager_fftnd(context, op_type, input, fft_length, axes, dtype)
  local complex_dtype = input:dtype()
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("eager " .. op_type:lower() ..
      " expects complex64 or complex128 input", 2)
  end
  if dtype ~= nil and dtype ~= complex_dtype then
    error("eager " .. op_type:lower() .. " dtype must match input dtype", 2)
  end
  local lengths = fft_length_table(fft_length, op_type:lower())
  if type(axes) ~= "table" or #axes ~= #lengths then
    error("eager " .. op_type:lower() .. " axes must match fft_length", 2)
  end
  local shape = input:shape()
  if shape == nil or #shape == 0 then
    error("eager " .. op_type:lower() .. " expects a ranked input", 2)
  end
  local rank = #shape
  local output = input
  local inverse = op_type == "IFFTND"
  for index, raw_axis in ipairs(axes) do
    if type(raw_axis) ~= "number" or raw_axis % 1 ~= 0 then
      error("eager " .. op_type:lower() .. " axes must be integers", 2)
    end
    local axis = raw_axis < 0 and raw_axis + rank or raw_axis
    if axis < 0 or axis >= rank then
      error("eager " .. op_type:lower() .. " axis out of range", 2)
    end
    if shape[axis + 1] > 0 and lengths[index] ~= shape[axis + 1] then
      error("eager " .. op_type:lower() ..
        " fft_length must match input dimension", 2)
    end
    local perm, inverse_perm = {}, {}
    for dimension = 0, rank - 1 do
      if dimension ~= axis then perm[#perm + 1] = dimension end
    end
    perm[#perm + 1] = axis
    for position, dimension in ipairs(perm) do
      inverse_perm[dimension + 1] = position - 1
    end
    local transformed = output
    if axis ~= rank - 1 then transformed = context:transpose(output, perm) end
    transformed = inverse and context:ifft(transformed) or
      context:fft(transformed)
    if axis ~= rank - 1 then
      output = context:transpose(transformed, inverse_perm)
    else
      output = transformed
    end
  end
  return output
end

function Context:fftnd(input, fft_length, axes, dtype)
  return eager_fftnd(self, "FFTND", input, fft_length, axes, dtype)
end

function Context:ifftnd(input, fft_length, axes, dtype)
  return eager_fftnd(self, "IFFTND", input, fft_length, axes, dtype)
end

local function eager_stft_settings(signal, frame_length, frame_step,
    fft_length)
  if type(frame_length) ~= "number" or frame_length % 1 ~= 0 or
      frame_length < 1 then
    error("eager stft frame_length must be a positive integer", 2)
  end
  if type(frame_step) ~= "number" or frame_step % 1 ~= 0 or
      frame_step < 1 then
    error("eager stft frame_step must be a positive integer", 2)
  end
  local shape = signal:shape()
  if shape == nil or #shape ~= 2 then
    error("eager stft expects a rank-2 [batch, samples] signal", 2)
  end
  local batch, samples = shape[1], shape[2]
  if batch < 1 or samples < frame_length then
    error("eager stft requires static batch and enough samples", 2)
  end
  fft_length = fft_length or frame_length
  if fft_length < frame_length then
    error("eager stft fft_length must be >= frame_length", 2)
  end
  return batch, samples, math.floor((samples - frame_length) /
    frame_step) + 1, fft_length
end

local function eager_stft_window(context, dtype, frame_length, options)
  options = options or {}
  local values = require("tensorflow.signal").window_values(
    options.window or "hann", frame_length, options.periodic ~= false,
    options.window_parameter)
  return context:constant(values, dtype)
end

function Context:stft(signal, frame_length, frame_step, fft_length, options)
  local _, _, frames, fft = eager_stft_settings(signal,
    frame_length, frame_step, fft_length)
  local indices = {}
  for frame = 0, frames - 1 do
    local row = {}
    for offset = 0, frame_length - 1 do
      row[#row + 1] = frame * frame_step + offset
    end
    indices[#indices + 1] = row
  end
  local gathered = self:gather(signal,
    self:constant(indices, "int32"), 1)
  local window = eager_stft_window(self, signal:dtype(), frame_length,
    options)
  window = self:reshape(window, { 1, 1, frame_length })
  local windowed = self:mul(gathered, window)
  local pad = fft - frame_length
  if pad > 0 then
    windowed = self:pad(windowed, { { 0, 0 }, { 0, 0 }, { 0, pad } },
      "CONSTANT")
  end
  return self:rfft(windowed, { fft })
end

function Context:inverse_stft(stft, frame_length, frame_step, fft_length,
    options)
  local shape = stft:shape()
  if shape == nil or #shape ~= 3 then
    error("eager inverse_stft expects a rank-3 stft", 2)
  end
  local batch, frames, bins = shape[1], shape[2], shape[3]
  if batch < 1 or frames < 1 or bins < 2 then
    error("eager inverse_stft requires static batch/frames/bins", 2)
  end
  fft_length = fft_length or (2 * (bins - 1))
  if fft_length < frame_length or math.floor(fft_length / 2) + 1 ~= bins then
    error("eager inverse_stft fft_length is incompatible", 2)
  end
  local real_dtype = stft:dtype() == "complex128" and "float64" or "float32"
  local restored = self:irfft(stft, { fft_length })
  if fft_length > frame_length then
    restored = self:slice(restored, { 0, 0, 0 },
      { batch, frames, frame_length })
  end
  local output_length = (frames - 1) * frame_step + frame_length
  local window = eager_stft_window(self, real_dtype, frame_length, options)
  local window2 = self:reshape(window, { 1, frame_length })
  local window_sq_values = {}
  local values = require("tensorflow.signal").window_values(
    (options or {}).window or "hann", frame_length,
    (options or {}).periodic ~= false, (options or {}).window_parameter)
  for index = 1, #values do
    window_sq_values[index] = values[index] * values[index]
  end
  local window_sq = self:constant(window_sq_values, real_dtype)
  local sum, envelope
  for frame = 0, frames - 1 do
    local piece = self:slice(restored, { 0, frame, 0 },
      { batch, 1, frame_length })
    piece = self:reshape(piece, { batch, frame_length })
    piece = self:mul(piece, window2)
    local top = frame * frame_step
    local bottom = output_length - top - frame_length
    local padded = self:pad(piece, { { 0, 0 }, { top, bottom } },
      "CONSTANT")
    local env_piece = self:pad(window_sq, { { top, bottom } }, "CONSTANT")
    sum = sum == nil and padded or self:add(sum, padded)
    envelope = envelope == nil and env_piece or self:add(envelope,
      env_piece)
  end
  envelope = self:reshape(envelope, { 1, output_length })
  envelope = self:maximum(envelope, self:constant(1e-8, real_dtype))
  return self:div(sum, envelope)
end

function Context:rfft3d(a, fft_length, dtype)
  local real_dtype = a:dtype()
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("eager rfft3d expects float32 or float64 input", 2)
  end
  if dtype ~= nil and dtype ~= "complex64" and dtype ~= "complex128" then
    error("eager rfft3d dtype must be complex64 or complex128", 2)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 3 then
    error("eager rfft3d expects a three-element fft_length", 2)
  end
  local complex_dtype = dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  local length = self:constant(fft_length_table(fft_length, "rfft3d"), "int32")
  return self:execute("RFFT3D", { a, length },
    { attrs = { Treal = real_dtype, Tcomplex = complex_dtype } })[1]
end

function Context:irfft3d(a, fft_length, dtype)
  local complex_dtype = a:dtype()
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("eager irfft3d expects complex64 or complex128 input", 2)
  end
  if dtype ~= nil and dtype ~= "float32" and dtype ~= "float64" then
    error("eager irfft3d dtype must be float32 or float64", 2)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 3 then
    error("eager irfft3d expects a three-element fft_length", 2)
  end
  local real_dtype = dtype or
    (complex_dtype == "complex128" and "float64" or "float32")
  local length = self:constant(fft_length_table(fft_length, "irfft3d"), "int32")
  return self:execute("IRFFT3D", { a, length },
    { attrs = { Treal = real_dtype, Tcomplex = complex_dtype } })[1]
end

function Context:diag(a)
  return unary(self, "Diag", a)
end

function Context:diag_part(a)
  return unary(self, "DiagPart", a)
end

function Context:matrix_diag(a)
  return unary(self, "MatrixDiag", a)
end

function Context:matrix_diag_part(a)
  return unary(self, "MatrixDiagPart", a)
end

function Context:trace(a)
  return self:reduce_sum(self:matrix_diag_part(a), { -1 })
end

function Context:eye(size, dtype)
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("eager eye expects a positive integer size", 2)
  end
  return self:matrix_diag(self:ones({ size }, dtype))
end

function Context:hann_window(length, periodic)
  return self:constant(Signal.window_values("hann", length, periodic, nil),
    "float32")
end

function Context:hamming_window(length, periodic)
  return self:constant(Signal.window_values("hamming", length, periodic, nil),
    "float32")
end

function Context:kaiser_window(length, beta, periodic)
  return self:constant(Signal.window_values("kaiser", length, periodic,
    beta or 0), "float32")
end

function Context:bartlett_window(length, periodic)
  return self:constant(Signal.window_values("bartlett", length, periodic, nil),
    "float32")
end

function Context:blackman_window(length, periodic)
  return self:constant(Signal.window_values("blackman", length, periodic, nil),
    "float32")
end

function Context:gaussian_window(length, stddev)
  return self:constant(Signal.window_values("gaussian", length, false, nil,
    stddev or 0.5), "float32")
end

function Context:bartlett_hann_window(length, periodic)
  return self:constant(Signal.window_values("bartlett_hann", length, periodic,
    nil), "float32")
end

function Context:bohman_window(length, periodic)
  return self:constant(Signal.window_values("bohman", length, periodic, nil),
    "float32")
end

function Context:nuttall_window(length, periodic)
  return self:constant(Signal.window_values("nuttall", length, periodic, nil),
    "float32")
end

function Context:flat_top_window(length, periodic)
  return self:constant(Signal.window_values("flat_top", length, periodic, nil),
    "float32")
end

function Context:vorbis_window(length)
  return self:constant(Signal.window_values("vorbis", length, false, nil),
    "float32")
end

function Context:quantize(a, min_range, max_range, options)
  options = options or {}
  local out_dtype = options.out_dtype or "qint8"
  return self:execute("QuantizeV2", { a, min_range, max_range }, {
    attrs = {
      T = out_dtype,
      mode = { string = string.upper(options.mode or "MIN_COMBINED") },
      round_mode = { string = options.round_mode or "HALF_AWAY_FROM_ZERO" },
      narrow_range = options.narrow_range == true,
      ensure_minimum_range = { float = options.ensure_minimum_range or 0.01 },
    },
  })
end

function Context:dequantize(a, min_range, max_range, options)
  options = options or {}
  return self:execute("Dequantize", { a, min_range, max_range }, {
    attrs = {
      T = a:dtype(),
      dtype = options.out_dtype or "float32",
      mode = { string = string.upper(options.mode or "MIN_COMBINED") },
      narrow_range = options.narrow_range == true,
    },
  })[1]
end

function Context:fake_quant_with_min_max_args(a, options)
  options = options or {}
  return self:execute("FakeQuantWithMinMaxArgs", { a }, {
    attrs = {
      min = { float = options.min or -6 },
      max = { float = options.max or 6 },
      num_bits = { int = options.num_bits or 8 },
      narrow_range = options.narrow_range == true,
    },
  })[1]
end

function Context:fake_quant_with_min_max_vars(a, min_range, max_range, options)
  options = options or {}
  return self:execute("FakeQuantWithMinMaxVars", { a, min_range, max_range }, {
    attrs = {
      num_bits = { int = options.num_bits or 8 },
      narrow_range = options.narrow_range == true,
    },
  })[1]
end

function Context:fake_quant_with_min_max_vars_per_channel(a, min_range, max_range,
    options)
  options = options or {}
  return self:execute("FakeQuantWithMinMaxVarsPerChannel",
    { a, min_range, max_range }, {
      attrs = {
        num_bits = { int = options.num_bits or 8 },
        narrow_range = options.narrow_range == true,
      },
    })[1]
end

function Context:spectrogram(a, window_size, stride)
  return self:audio_spectrogram(a, window_size, stride, true)
end

local function eager_db_scale(context, a, multiplier, ref, amin)
  local floor = context:constant(amin or 1e-10)
  local clipped = context:maximum(a, floor)
  local reference = context:maximum(context:constant(ref or 1), floor)
  local ratio = context:div(clipped, reference)
  return context:mul(context:log(ratio),
    context:constant(multiplier / math.log(10)))
end

function Context:power_to_db(a, ref, amin)
  return eager_db_scale(self, a, 10, ref, amin)
end

function Context:amplitude_to_db(a, ref, amin)
  return eager_db_scale(self, a, 20, ref, amin)
end

function Context:log_mel_spectrogram(a, num_mel_bins, sample_rate,
    lower_edge_hertz, upper_edge_hertz)
  local shape = a:shape()
  local bins = shape[#shape]
  local mel = self:linear_to_mel_weight_matrix(num_mel_bins, bins, sample_rate,
    lower_edge_hertz, upper_edge_hertz)
  local flat = self:reshape(a, { -1, bins })
  local product = self:matmul(flat, mel)
  return self:log(self:maximum(product, self:constant(1e-10)))
end

function Context:mfccs(a, num_mel_bins, num_mfccs, sample_rate, lower_edge_hertz,
    upper_edge_hertz)
  return self:mfccs_from_log_mel_spectrograms(
    self:log_mel_spectrogram(a, num_mel_bins, sample_rate, lower_edge_hertz,
      upper_edge_hertz), num_mfccs)
end

function Context:audio_spectrogram(a, window_size, stride, magnitude_squared)
  for label, value in pairs({ window_size = window_size, stride = stride }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager audio_spectrogram " .. label ..
        " must be a positive integer", 2)
    end
  end
  return self:execute("AudioSpectrogram", { a },
    { attrs = { window_size = { int = window_size },
      stride = { int = stride },
      magnitude_squared = magnitude_squared == true } })[1]
end

function Context:linear_to_mel_weight_matrix(num_mel_bins,
    num_spectrogram_bins, sample_rate, lower_edge_hertz, upper_edge_hertz,
    dtype)
  for label, value in pairs({ num_mel_bins = num_mel_bins,
      num_spectrogram_bins = num_spectrogram_bins }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager linear_to_mel_weight_matrix " .. label ..
        " must be a positive integer", 2)
    end
  end
  if type(sample_rate) ~= "number" or sample_rate <= 0 then
    error("eager linear_to_mel_weight_matrix sample_rate must be positive", 2)
  end
  if type(lower_edge_hertz) ~= "number" or
      type(upper_edge_hertz) ~= "number" or lower_edge_hertz < 0 or
      upper_edge_hertz <= lower_edge_hertz or
      upper_edge_hertz > sample_rate / 2 then
    error("eager linear_to_mel_weight_matrix frequency range is invalid", 2)
  end
  local function hz_to_mel(hz)
    return 2595 * math.log(1 + hz / 700) / math.log(10)
  end
  local band_points = {}
  local lower_mel = hz_to_mel(lower_edge_hertz)
  local upper_mel = hz_to_mel(upper_edge_hertz)
  for i = 0, num_mel_bins + 1 do
    band_points[i + 1] = lower_mel + (upper_mel - lower_mel) * i /
      (num_mel_bins + 1)
  end
  local matrix = {}
  for bin = 0, num_spectrogram_bins - 1 do
    local hz = sample_rate / 2 * bin / math.max(1, num_spectrogram_bins - 1)
    local mel = hz_to_mel(hz)
    matrix[bin + 1] = {}
    for band = 0, num_mel_bins - 1 do
      local left, center, right = band_points[band + 1],
        band_points[band + 2], band_points[band + 3]
      local weight = 0
      if mel >= left and mel <= center and center > left then
        weight = (mel - left) / (center - left)
      elseif mel > center and mel <= right and right > center then
        weight = (right - mel) / (right - center)
      end
      matrix[bin + 1][band + 1] = weight
    end
  end
  return self:constant(matrix, dtype or "float32")
end

function Context:mfccs_from_log_mel_spectrograms(log_mel, num_mfccs)
  if type(num_mfccs) ~= "number" or num_mfccs % 1 ~= 0 or num_mfccs < 1 then
    error("eager mfccs num_mfccs must be a positive integer", 2)
  end
  local shape = log_mel:shape()
  local bins = shape[#shape]
  if num_mfccs > bins then
    error("eager mfccs num_mfccs cannot exceed the mel bin count", 2)
  end
  if log_mel:dtype() ~= "float32" and log_mel:dtype() ~= "float64" then
    error("eager mfccs expects float32 or float64 input", 2)
  end
  local matrix = {}
  for n = 0, bins - 1 do
    matrix[n + 1] = {}
    for k = 0, num_mfccs - 1 do
      local alpha = k == 0 and math.sqrt(1 / bins) or math.sqrt(2 / bins)
      matrix[n + 1][k + 1] = alpha *
        math.cos(math.pi * k * (2 * n + 1) / (2 * bins))
    end
  end
  local rows = 1
  local output_shape = {}
  for i = 1, #shape - 1 do
    rows = rows * shape[i]
    output_shape[#output_shape + 1] = shape[i]
  end
  output_shape[#output_shape + 1] = num_mfccs
  local flat = self:reshape(log_mel, { rows, bins })
  local product = self:matmul(flat, self:constant(matrix, log_mel:dtype()))
  return self:reshape(product, output_shape)
end

function Context:encode_wav(audio, sample_rate)
  if audio:dtype() ~= "float32" then
    error("eager encode_wav expects float32 audio", 2)
  end
  if type(sample_rate) ~= "number" or sample_rate % 1 ~= 0 or
      sample_rate < 1 then
    error("eager encode_wav sample_rate must be a positive integer", 2)
  end
  return self:execute("EncodeWav", {
    audio, self:constant(sample_rate, "int32"),
  })[1]
end

function Context:decode_wav(contents, options)
  if contents:dtype() ~= "string" then
    error("eager decode_wav expects string contents", 2)
  end
  options = options or {}
  return self:execute("DecodeWav", { contents },
    { attrs = { desired_channels = { int = options.desired_channels or -1 },
      desired_samples = { int = options.desired_samples or -1 } },
      num_outputs = 2 })
end

local function resize_size(size, label)
  if type(size) ~= "table" or #size ~= 2 then
    error("eager " .. label .. " size must contain height and width", 2)
  end
  for i, dimension in ipairs(size) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error("eager " .. label ..
        " dimensions must be positive integers (index " .. tostring(i) .. ")",
        2)
    end
  end
  return size
end

function Context:crop_and_resize_grad_image(grads, boxes, box_ind, image_size,
    options)
  options = options or {}
  local size_tensor = type(image_size) == "table" and
    self:constant(image_size, "int32") or image_size
  return self:execute("CropAndResizeGradImage", {
    grads, boxes, box_ind, size_tensor,
  }, {
    attrs = {
      T = options.dtype or "float32",
      method = { string = options.method or "bilinear" },
    },
  })[1]
end

function Context:crop_and_resize_grad_boxes(grads, image, boxes, box_ind,
    options)
  options = options or {}
  return self:execute("CropAndResizeGradBoxes", {
    grads, image, boxes, box_ind,
  }, {
    attrs = {
      T = image:dtype(),
      method = { string = (options or {}).method or "bilinear" },
    },
  })[1]
end

function Context:resize_bicubic_grad(grads, original_image, options)
  options = options or {}
  if grads:dtype() ~= "float32" then
    error("eager resize_bicubic_grad grads must be float32", 2)
  end
  if original_image:dtype() ~= "float32" and
      original_image:dtype() ~= "float64" then
    error("eager resize_bicubic_grad original_image dtype must be float", 2)
  end
  return self:execute("ResizeBicubicGrad", { grads, original_image }, {
    attrs = {
      T = original_image:dtype(),
      align_corners = options.align_corners == true,
      half_pixel_centers = options.half_pixel_centers == true,
    },
  })[1]
end

function Context:scale_and_translate_grad(grads, original_image, scale,
    translation, options)
  options = options or {}
  if original_image:dtype() ~= "float32" then
    error("eager scale_and_translate_grad supports float32 only", 2)
  end
  if type(scale) ~= "table" or #scale ~= 2 or type(translation) ~= "table" or
      #translation ~= 2 then
    error("eager scale_and_translate_grad expects scale/translation pairs", 2)
  end
  local kernel = options.kernel_type or "lanczos3"
  local allowed = {
    lanczos1 = true, lanczos3 = true, lanczos5 = true, gaussian = true,
    box = true, triangle = true, keyscubic = true, mitchellcubic = true,
  }
  if not allowed[kernel] then
    error("eager scale_and_translate_grad kernel_type is unsupported", 2)
  end
  return self:execute("ScaleAndTranslateGrad", {
    grads, original_image, self:constant(scale, "float32"),
    self:constant(translation, "float32"),
  }, {
    attrs = {
      T = "float32",
      kernel_type = { string = kernel },
      antialias = options.antialias ~= false,
    },
  })[1]
end

function Context:resize_bilinear_grad(grads, original_image, options)
  options = options or {}
  return self:execute("ResizeBilinearGrad", { grads, original_image }, {
    attrs = {
      T = grads:dtype(),
      align_corners = options.align_corners == true,
      half_pixel_centers = options.half_pixel_centers == true,
    },
  })[1]
end

function Context:resize_nearest_neighbor_grad(grads, size, options)
  options = options or {}
  local size_tensor = type(size) == "table" and
    self:constant(size, "int32") or size
  return self:execute("ResizeNearestNeighborGrad", { grads, size_tensor }, {
    attrs = {
      T = grads:dtype(),
      align_corners = options.align_corners == true,
      half_pixel_centers = options.half_pixel_centers == true,
    },
  })[1]
end

function Context:resize_bilinear(a, size, options)
  options = options or {}
  local size_tensor = self:constant(resize_size(size, "resize_bilinear"),
    "int32")
  return self:execute("ResizeBilinear", { a, size_tensor },
    { attrs = { T = a:dtype(), align_corners = options.align_corners == true,
      half_pixel_centers = options.half_pixel_centers == true } })[1]
end

function Context:resize_nearest_neighbor(a, size, options)
  options = options or {}
  local size_tensor = self:constant(
    resize_size(size, "resize_nearest_neighbor"), "int32")
  return self:execute("ResizeNearestNeighbor", { a, size_tensor },
    { attrs = { T = a:dtype(), align_corners = options.align_corners == true } })[1]
end

function Context:resize_bicubic(a, size, options)
  options = options or {}
  local size_tensor = self:constant(resize_size(size, "resize_bicubic"),
    "int32")
  return self:execute("ResizeBicubic", { a, size_tensor },
    { attrs = { T = a:dtype(), align_corners = options.align_corners == true,
      half_pixel_centers = options.half_pixel_centers == true } })[1]
end

function Context:resize_area(a, size, options)
  options = options or {}
  local size_tensor = self:constant(resize_size(size, "resize_area"), "int32")
  return self:execute("ResizeArea", { a, size_tensor },
    { attrs = { T = a:dtype(), align_corners = options.align_corners == true } })[1]
end

function Context:image_transform(a, transforms, output_shape, options)
  options = options or {}
  if type(output_shape) ~= "table" or #output_shape ~= 2 then
    error("eager image_transform output_shape must contain height and width",
      2)
  end
  local interpolation = options.interpolation or "BILINEAR"
  if interpolation ~= "BILINEAR" and interpolation ~= "NEAREST" then
    error("eager image_transform interpolation must be BILINEAR or NEAREST", 2)
  end
  local fill_mode = options.fill_mode or "CONSTANT"
  if fill_mode ~= "CONSTANT" and fill_mode ~= "REFLECT" and
      fill_mode ~= "WRAP" then
    error("eager image_transform fill_mode is unsupported", 2)
  end
  return self:execute("ImageProjectiveTransformV3", {
    a, transforms, self:constant(output_shape, "int32"),
    self:constant(options.fill_value or 0, a:dtype()),
  }, { attrs = { T = a:dtype(), interpolation = { string = interpolation },
    fill_mode = { string = fill_mode } } })[1]
end

function Context:image_scale(a, sx, sy, output_shape, options)
  if type(sx) ~= "number" or type(sy) ~= "number" or sx == 0 or sy == 0 then
    error("eager image_scale sx and sy must be non-zero numbers", 2)
  end
  local shape = a:shape()
  if #shape ~= 4 then
    error("eager image_scale expects a 4-D image tensor", 2)
  end
  local transforms = self:constant({ { sx, 0, 0, 0, sy, 0, 0, 0 } })
  if shape[1] > 1 then transforms = self:tile(transforms, { shape[1], 1 }) end
  return self:image_transform(a, transforms, output_shape, options)
end

function Context:image_rotate(a, angle, output_shape, options)
  if type(angle) ~= "number" then
    error("eager image_rotate angle must be a number", 2)
  end
  local shape = a:shape()
  if #shape ~= 4 then
    error("eager image_rotate expects a 4-D image tensor", 2)
  end
  local height, width = shape[2], shape[3]
  local cx, cy = (width - 1) / 2, (height - 1) / 2
  local cos, sin = math.cos(angle), math.sin(angle)
  local transforms = self:constant({ {
    cos, sin, cx - cos * cx - sin * cy,
    -sin, cos, cy + sin * cx - cos * cy,
    0, 0,
  } })
  if shape[1] > 1 then transforms = self:tile(transforms, { shape[1], 1 }) end
  return self:image_transform(a, transforms, output_shape, options)
end

function Context:image_translate(a, dx, dy, output_shape, options)
  if type(dx) ~= "number" or type(dy) ~= "number" then
    error("eager image_translate dx and dy must be numbers", 2)
  end
  local shape = a:shape()
  if #shape ~= 4 then
    error("eager image_translate expects a 4-D image tensor", 2)
  end
  local transforms = self:constant({ { 1, 0, dx, 0, 1, dy, 0, 0 } })
  if shape[1] > 1 then transforms = self:tile(transforms, { shape[1], 1 }) end
  return self:image_transform(a, transforms, output_shape, options)
end

function Context:scale_and_translate(a, size, scale, translation, options)
  options = options or {}
  for label, values in pairs({ scale = scale, translation = translation }) do
    if type(values) ~= "table" or #values ~= 2 then
      error("eager scale_and_translate " .. label ..
        " must contain two numbers", 2)
    end
    for i, value in ipairs(values) do
      if type(value) ~= "number" then
        error("eager scale_and_translate " .. label ..
          " values must be numbers (index " .. tostring(i) .. ")", 2)
      end
    end
  end
  local kernel = options.kernel_type or "lanczos3"
  if kernel ~= "lanczos1" and kernel ~= "lanczos3" and kernel ~= "lanczos5" and
      kernel ~= "gaussian" and kernel ~= "box" and kernel ~= "triangle" and
      kernel ~= "keyscubic" and kernel ~= "mitchellcubic" then
    error("eager scale_and_translate kernel_type is unsupported", 2)
  end
  return self:execute("ScaleAndTranslate", {
    a, self:constant(resize_size(size, "scale_and_translate"), "int32"),
    self:constant(scale, a:dtype()), self:constant(translation, a:dtype()),
  }, { attrs = { T = a:dtype(), kernel_type = { string = kernel },
    antialias = options.antialias ~= false } })[1]
end

function Context:crop_and_resize(image, boxes, box_ind, crop_size, options)
  options = options or {}
  local method = options.method or "bilinear"
  if method ~= "bilinear" and method ~= "nearest" then
    error("eager crop_and_resize method must be bilinear or nearest", 2)
  end
  local extrapolation = options.extrapolation_value or 0
  if type(extrapolation) ~= "number" then
    error("eager crop_and_resize extrapolation_value must be a number", 2)
  end
  local size = self:constant(resize_size(crop_size, "crop_and_resize"),
    "int32")
  return self:execute("CropAndResize", { image, boxes, box_ind, size },
    { attrs = { T = image:dtype(), method = { string = method },
      extrapolation_value = { float = extrapolation } } })[1]
end

local function image_shape4(a, label)
  local shape = a:shape()
  if #shape ~= 4 or shape[2] <= 0 or shape[3] <= 0 then
    error("eager " .. label ..
      " expects a 4-D image with static height and width", 2)
  end
  return shape
end

function Context:encode_png(image, compression)
  if image:dtype() ~= "uint8" and image:dtype() ~= "uint16" then
    error("eager encode_png expects uint8 or uint16 input", 2)
  end
  if compression == nil then compression = -1 end
  if type(compression) ~= "number" or compression % 1 ~= 0 then
    error("eager encode_png compression must be an integer", 2)
  end
  return self:execute("EncodePng", { image },
    { attrs = { compression = { int = compression }, T = image:dtype() } })[1]
end

function Context:decode_png(contents, channels, dtype)
  if contents:dtype() ~= "string" then
    error("eager decode_png expects string contents", 2)
  end
  if channels == nil then channels = 0 end
  if type(channels) ~= "number" or channels % 1 ~= 0 then
    error("eager decode_png channels must be an integer", 2)
  end
  local value_dtype = dtype or "uint8"
  if value_dtype ~= "uint8" and value_dtype ~= "uint16" then
    error("eager decode_png dtype must be uint8 or uint16", 2)
  end
  return self:execute("DecodePng", { contents },
    { attrs = { channels = { int = channels }, dtype = value_dtype } })[1]
end

function Context:encode_jpeg(image, options)
  if image:dtype() ~= "uint8" then
    error("eager encode_jpeg expects uint8 input", 2)
  end
  options = options or {}
  local format = options.format or ""
  if format ~= "" and format ~= "grayscale" and format ~= "rgb" then
    error("eager encode_jpeg format must be empty, grayscale, or rgb", 2)
  end
  local quality = options.quality or 95
  if type(quality) ~= "number" or quality % 1 ~= 0 or quality < 0 or
      quality > 100 then
    error("eager encode_jpeg quality must be an integer between 0 and 100", 2)
  end
  local density_unit = options.density_unit or "in"
  if density_unit ~= "in" and density_unit ~= "cm" then
    error("eager encode_jpeg density_unit must be in or cm", 2)
  end
  return self:execute("EncodeJpeg", { image },
    { attrs = { format = { string = format }, quality = { int = quality },
      progressive = options.progressive == true,
      optimize_size = options.optimize_size == true,
      chroma_downsampling = options.chroma_downsampling ~= false,
      density_unit = { string = density_unit },
      x_density = { int = options.x_density or 300 },
      y_density = { int = options.y_density or 300 },
      xmp_metadata = { string = options.xmp_metadata or "" } } })[1]
end

function Context:decode_jpeg(contents, options)
  if contents:dtype() ~= "string" then
    error("eager decode_jpeg expects string contents", 2)
  end
  options = options or {}
  return self:execute("DecodeJpeg", { contents },
    { attrs = { channels = { int = options.channels or 0 },
      ratio = { int = options.ratio or 1 },
      fancy_upscaling = options.fancy_upscaling ~= false,
      try_recover_truncated = options.try_recover_truncated == true,
      acceptable_fraction = options.acceptable_fraction or 1,
      dct_method = { string = options.dct_method or "" } } })[1]
end

function Context:decode_image(contents, options)
  if contents:dtype() ~= "string" then
    error("eager decode_image expects string contents", 2)
  end
  options = options or {}
  local value_dtype = options.dtype or "uint8"
  if value_dtype ~= "uint8" and value_dtype ~= "uint16" and
      value_dtype ~= "float32" then
    error("eager decode_image dtype must be uint8, uint16, or float32", 2)
  end
  local channels = options.channels or 0
  if type(channels) ~= "number" or channels % 1 ~= 0 then
    error("eager decode_image channels must be an integer", 2)
  end
  return self:execute("DecodeImage", { contents },
    { attrs = { channels = { int = channels }, dtype = value_dtype,
      expand_animations = options.expand_animations ~= false } })[1]
end

function Context:central_crop(a, fraction)
  if type(fraction) ~= "number" or fraction <= 0 or fraction > 1 then
    error("eager central_crop fraction must be greater than 0 and at most 1",
      2)
  end
  local shape = image_shape4(a, "central_crop")
  local crop_height = math.max(1, math.floor(shape[2] * fraction))
  local crop_width = math.max(1, math.floor(shape[3] * fraction))
  local top = math.floor((shape[2] - crop_height) / 2)
  local left = math.floor((shape[3] - crop_width) / 2)
  return self:slice(a, { 0, top, left, 0 },
    { -1, crop_height, crop_width, -1 })
end

function Context:pad_to_bounding_box(a, top, left, target_height, target_width)
  for label, value in pairs({ top = top, left = left,
      target_height = target_height, target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error("eager pad_to_bounding_box " .. label ..
        " must be a non-negative integer", 2)
    end
  end
  local shape = image_shape4(a, "pad_to_bounding_box")
  if target_height < shape[2] + top or target_width < shape[3] + left then
    error("eager pad_to_bounding_box target is smaller than the image", 2)
  end
  return self:pad(a, {
    { 0, 0 },
    { top, target_height - shape[2] - top },
    { left, target_width - shape[3] - left },
    { 0, 0 },
  }, "CONSTANT")
end

function Context:crop_to_bounding_box(a, offset_height, offset_width,
    target_height, target_width)
  for label, value in pairs({ offset_height = offset_height,
      offset_width = offset_width, target_height = target_height,
      target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or
        (label:find("target") and value < 1) or
        (label:find("offset") and value < 0) then
      error("eager crop_to_bounding_box " .. label .. " is invalid", 2)
    end
  end
  local shape = image_shape4(a, "crop_to_bounding_box")
  if offset_height + target_height > shape[2] or
      offset_width + target_width > shape[3] then
    error("eager crop_to_bounding_box target exceeds bounds", 2)
  end
  return self:slice(a, { 0, offset_height, offset_width, 0 },
    { -1, target_height, target_width, -1 })
end

function Context:flip_left_right(a)
  return self:reverse(a, { #a:shape() == 4 and 2 or 1 })
end

function Context:resize_with_crop_or_pad(a, target_height, target_width)
  for label, value in pairs({ target_height = target_height,
      target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager resize_with_crop_or_pad " .. label ..
        " must be a positive integer", 2)
    end
  end
  local shape = image_shape4(a, "resize_with_crop_or_pad")
  local height, width = shape[2], shape[3]
  if target_height >= height and target_width >= width then
    return self:pad_to_bounding_box(a, 0, 0, target_height, target_width)
  end
  if target_height <= height and target_width <= width then
    return self:crop_to_bounding_box(a,
      math.floor((height - target_height) / 2),
      math.floor((width - target_width) / 2), target_height, target_width)
  end
  local padded = self:pad_to_bounding_box(a, 0, 0,
    math.max(height, target_height), math.max(width, target_width))
  return self:crop_to_bounding_box(padded,
    math.floor((math.max(height, target_height) - target_height) / 2),
    math.floor((math.max(width, target_width) - target_width) / 2),
    target_height, target_width)
end

function Context:flip_up_down(a)
  return self:reverse(a, { #a:shape() == 4 and 1 or 0 })
end

function Context:transpose_image(a)
  return self:transpose(a, { 0, 2, 1, 3 })
end

function Context:resize_with_pad(a, target_height, target_width, options)
  for label, value in pairs({ target_height = target_height,
      target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager resize_with_pad " .. label ..
        " must be a positive integer", 2)
    end
  end
  local shape = image_shape4(a, "resize_with_pad")
  local height, width = shape[2], shape[3]
  local scale = math.min(target_height / height, target_width / width)
  local new_height = math.max(1, math.floor(height * scale))
  local new_width = math.max(1, math.floor(width * scale))
  local resized = self:resize_bilinear(a, { new_height, new_width }, options)
  return self:pad_to_bounding_box(resized,
    math.floor((target_height - new_height) / 2),
    math.floor((target_width - new_width) / 2), target_height, target_width)
end

function Context:rot90(a, k)
  if type(k) ~= "number" or k % 1 ~= 0 then
    error("eager rot90 k must be an integer", 2)
  end
  image_shape4(a, "rot90")
  k = k % 4
  if k == 0 then return a end
  if k == 2 then return self:reverse(a, { 1, 2 }) end
  local transposed = self:transpose(a, { 0, 2, 1, 3 })
  return self:reverse(transposed, k == 1 and 1 or 2)
end

function Context:adjust_saturation(a, factor)
  if type(factor) ~= "number" then
    error("eager adjust_saturation factor must be a number", 2)
  end
  local factor_tensor = self:constant(factor, "float32")
  return self:execute("AdjustSaturation", { a, factor_tensor },
    { attrs = { T = a:dtype() } })[1]
end

function Context:adjust_hue(a, delta)
  if type(delta) ~= "number" then
    error("eager adjust_hue delta must be a number", 2)
  end
  local delta_tensor = self:constant(delta, "float32")
  return self:execute("AdjustHue", { a, delta_tensor },
    { attrs = { T = a:dtype() } })[1]
end

function Context:adjust_contrast(a, factor)
  if type(factor) ~= "number" then
    error("eager adjust_contrast factor must be a number", 2)
  end
  return self:execute("AdjustContrastv2", {
    a, self:constant(factor, "float32"),
  }, { attrs = { T = a:dtype() } })[1]
end

function Context:per_image_standardization(a, epsilon)
  epsilon = epsilon or 1e-8
  if type(epsilon) ~= "number" or epsilon <= 0 then
    error("eager per_image_standardization epsilon must be positive", 2)
  end
  if #a:shape() ~= 4 then
    error("eager per_image_standardization expects a 4-D image tensor", 2)
  end
  local mean = self:reduce_mean(a, { 1, 2, 3 }, true)
  local centered = self:sub(a, mean)
  local variance = self:reduce_mean(self:square(centered), { 1, 2, 3 }, true)
  local stddev = self:sqrt(variance)
  local denominator = self:maximum(stddev,
    self:constant(epsilon, a:dtype()))
  return self:div(centered, denominator)
end

function Context:check_numerics(a, message)
  if type(message) ~= "string" then
    error("eager check_numerics message must be a string", 2)
  end
  return self:execute("CheckNumerics", { a },
    { attrs = { T = a:dtype(), message = { string = message } } })[1]
end

local function nms_max(context, max_output_size, name)
  if type(max_output_size) ~= "number" or max_output_size % 1 ~= 0 or
      max_output_size < 1 then
    error("eager " .. name .. " max_output_size must be a positive integer", 2)
  end
  return context:constant(max_output_size, "int32")
end

function Context:non_max_suppression(boxes, scores, max_output_size,
    iou_threshold, score_threshold, pad_to_max_output_size)
  if type(iou_threshold) ~= "number" or type(score_threshold) ~= "number" then
    error("eager non_max_suppression thresholds must be numbers", 2)
  end
  local max_op = nms_max(self, max_output_size, "non_max_suppression")
  return self:execute("NonMaxSuppressionV4", {
    boxes, scores, max_op,
    self:constant(iou_threshold, boxes:dtype()),
    self:constant(score_threshold, boxes:dtype()),
  }, { attrs = { T = boxes:dtype(), T_threshold = boxes:dtype(),
    pad_to_max_output_size = pad_to_max_output_size == true },
    num_outputs = 2 })
end

function Context:non_max_suppression_padded(boxes, scores, max_output_size,
    iou_threshold, score_threshold)
  return self:non_max_suppression(boxes, scores, max_output_size, iou_threshold,
    score_threshold, true)
end

function Context:sample_distorted_bounding_box(image_size, bounding_boxes,
    min_object_covered, options)
  if type(image_size) ~= "table" or #image_size ~= 3 then
    error("eager sample_distorted_bounding_box image_size needs three integers",
      2)
  end
  if type(min_object_covered) ~= "number" or min_object_covered < 0 or
      min_object_covered > 1 then
    error("eager sample_distorted_bounding_box min_object_covered must be " ..
      "in [0,1]", 2)
  end
  options = options or {}
  return self:execute("SampleDistortedBoundingBoxV2", {
    self:constant(image_size, "int32"), bounding_boxes,
    self:constant(min_object_covered, "float32"),
  }, { attrs = { T = "int32", seed = { int = options.seed or 0 },
    seed2 = { int = options.seed2 or 0 },
    max_attempts = { int = options.max_attempts or 100 },
    use_image_if_no_bounding_boxes =
      options.use_image_if_no_bounding_boxes == true }, num_outputs = 3 })
end

function Context:non_max_suppression_with_scores(boxes, scores,
    max_output_size, iou_threshold, score_threshold, soft_nms_sigma,
    pad_to_max_output_size)
  for label, value in pairs({ iou_threshold = iou_threshold,
      score_threshold = score_threshold, soft_nms_sigma = soft_nms_sigma }) do
    if type(value) ~= "number" then
      error("eager non_max_suppression_with_scores " .. label ..
        " must be a number", 2)
    end
  end
  local max_op = nms_max(self, max_output_size,
    "non_max_suppression_with_scores")
  return self:execute("NonMaxSuppressionV5", {
    boxes, scores, max_op,
    self:constant(iou_threshold, boxes:dtype()),
    self:constant(score_threshold, boxes:dtype()),
    self:constant(soft_nms_sigma, boxes:dtype()),
  }, { attrs = { T = boxes:dtype(),
    pad_to_max_output_size = pad_to_max_output_size == true },
    num_outputs = 3 })
end

function Context:non_max_suppression_overlaps(overlaps, scores,
    max_output_size, overlap_threshold, score_threshold)
  if type(overlap_threshold) ~= "number" or
      type(score_threshold) ~= "number" then
    error("eager non_max_suppression_overlaps thresholds must be numbers", 2)
  end
  local max_op = nms_max(self, max_output_size,
    "non_max_suppression_overlaps")
  return self:execute("NonMaxSuppressionWithOverlaps", {
    overlaps, scores, max_op,
    self:constant(overlap_threshold, "float32"),
    self:constant(score_threshold, "float32"),
  })[1]
end

function Context:combined_non_max_suppression(boxes, scores,
    max_output_size_per_class, max_total_size, iou_threshold, score_threshold,
    options)
  for label, value in pairs({
      max_output_size_per_class = max_output_size_per_class,
      max_total_size = max_total_size }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager combined_non_max_suppression " .. label ..
        " must be a positive integer", 2)
    end
  end
  if type(iou_threshold) ~= "number" or type(score_threshold) ~= "number" then
    error("eager combined_non_max_suppression thresholds must be numbers", 2)
  end
  options = options or {}
  return self:execute("CombinedNonMaxSuppression", {
    boxes, scores,
    self:constant(max_output_size_per_class, "int32"),
    self:constant(max_total_size, "int32"),
    self:constant(iou_threshold, boxes:dtype()),
    self:constant(score_threshold, boxes:dtype()),
  }, { attrs = { T = boxes:dtype(),
    pad_per_class = options.pad_per_class == true,
    clip_boxes = options.clip_boxes ~= false }, num_outputs = 4 })
end

function Context:matrix_band_part(a, num_lower, num_upper)
  if type(num_lower) ~= "number" or num_lower % 1 ~= 0 or num_lower < -1 then
    error("eager matrix_band_part num_lower must be an integer >= -1", 2)
  end
  if type(num_upper) ~= "number" or num_upper % 1 ~= 0 or num_upper < -1 then
    error("eager matrix_band_part num_upper must be an integer >= -1", 2)
  end
  local lower = self:constant(num_lower, "int32")
  local upper = self:constant(num_upper, "int32")
  return self:execute("MatrixBandPart", { a, lower, upper },
    { attrs = { T = a:dtype(), Tindex = "int32" } })[1]
end

function Context:matrix_set_diag(a, diagonal)
  return self:execute("MatrixSetDiag", { a, diagonal },
    { attrs = { T = a:dtype() } })[1]
end

function Context:matrix_inverse(a, adjoint)
  return self:execute("MatrixInverse", { a },
    { attrs = { T = a:dtype(), adjoint = adjoint == true } })[1]
end

function Context:matrix_square_root(a)
  return unary(self, "MatrixSquareRoot", a)
end

function Context:matrix_logarithm(a)
  if a:dtype() ~= "complex64" and a:dtype() ~= "complex128" then
    error("eager matrix_logarithm expects complex64 or complex128 input", 2)
  end
  return unary(self, "MatrixLogarithm", a)
end

function Context:matrix_power(a, power)
  if type(power) ~= "number" or power % 1 ~= 0 or power < 0 then
    error("eager matrix_power power must be a non-negative integer", 2)
  end
  if power == 0 then
    local shape = a:shape()
    if #shape ~= 2 or shape[1] ~= shape[2] then
      error("eager matrix_power 0 requires a square matrix", 2)
    end
    return self:eye(shape[1], a:dtype())
  end
  local result = a
  for _ = 2, power do result = self:matmul(result, a) end
  return result
end

function Context:matrix_exponential(a, options)
  options = options or {}
  local terms = options.terms or 10
  local squarings = options.squarings or 4
  for label, value in pairs({ terms = terms, squarings = squarings }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("eager matrix_exponential " .. label ..
        " must be a positive integer", 2)
    end
  end
  local shape = a:shape()
  if #shape ~= 2 or shape[1] ~= shape[2] then
    error("eager matrix_exponential expects a square matrix", 2)
  end
  if a:dtype() ~= "float32" and a:dtype() ~= "float64" then
    error("eager matrix_exponential expects float32 or float64 input", 2)
  end
  local scaled = self:div(a, self:constant(2 ^ squarings, a:dtype()))
  local result = self:eye(shape[1], a:dtype())
  local term = self:eye(shape[1], a:dtype())
  for k = 1, terms do
    term = self:div(self:matmul(term, scaled),
      self:constant(k, a:dtype()))
    result = self:add(result, term)
  end
  for _ = 1, squarings do result = self:matmul(result, result) end
  return result
end

function Context:matrix_rank(a, tol)
  tol = tol or 1e-6
  if type(tol) ~= "number" or tol < 0 then
    error("eager matrix_rank tol must be a non-negative number", 2)
  end
  local singular = self:svd(a, true, false)[1]
  local mask = self:greater(singular, self:constant(tol, a:dtype()))
  return self:reduce_sum(self:cast(mask, "int32"), { -1 })
end

function Context:matrix_determinant(a)
  return unary(self, "MatrixDeterminant", a)
end

function Context:log_matrix_determinant(a)
  return self:execute("LogMatrixDeterminant", { a },
    { attrs = { T = a:dtype() }, num_outputs = 2 })
end

function Context:logdet(a)
  return self:log_matrix_determinant(a)[2]
end

function Context:slogdet(a)
  return self:log_matrix_determinant(a)
end

function Context:matrix_solve(matrix, rhs, adjoint)
  return self:execute("MatrixSolve", { matrix, rhs },
    { attrs = { T = matrix:dtype(), adjoint = adjoint == true } })[1]
end

function Context:matrix_solve_ls(matrix, rhs, l2_regularizer, fast)
  l2_regularizer = l2_regularizer or 0
  if type(l2_regularizer) ~= "number" or l2_regularizer < 0 then
    error("eager matrix_solve_ls l2_regularizer must be non-negative", 2)
  end
  local regularizer = self:constant(l2_regularizer, "float64")
  return self:execute("MatrixSolveLs", { matrix, rhs, regularizer },
    { attrs = { T = matrix:dtype(), fast = fast ~= false } })[1]
end

function Context:cholesky_grad(cholesky, grad)
  return self:execute("CholeskyGrad", { cholesky, grad }, {
    attrs = { T = cholesky:dtype() },
  })[1]
end

function Context:cholesky(a)
  return unary(self, "Cholesky", a)
end

function Context:cholesky_solve(cholesky, rhs)
  local y = self:matrix_triangular_solve(cholesky, rhs, true, false)
  return self:matrix_triangular_solve(cholesky, y, true, true)
end

function Context:matrix_triangular_solve(matrix, rhs, lower, adjoint)
  return self:execute("MatrixTriangularSolve", { matrix, rhs },
    { attrs = { T = matrix:dtype(), lower = lower ~= false,
      adjoint = adjoint == true } })[1]
end

function Context:tridiagonal_matmul(superdiag, diag, subdiag, rhs)
  return self:execute("TridiagonalMatMul", { superdiag, diag, subdiag, rhs },
    { attrs = { T = rhs:dtype() } })[1]
end

function Context:banded_triangular_solve(matrix, rhs, options)
  options = options or {}
  return self:execute("BandedTriangularSolve", { matrix, rhs }, {
    attrs = {
      T = matrix:dtype(),
      lower = options.lower ~= false,
      adjoint = options.adjoint == true,
    },
  })[1]
end

function Context:tridiagonal_solve(diagonals, rhs, options)
  options = options or {}
  return self:execute("TridiagonalSolve", { diagonals, rhs },
    { attrs = { T = diagonals:dtype(),
      partial_pivoting = options.partial_pivoting ~= false,
      perturb_singular = options.perturb_singular == true } })[1]
end

function Context:qr(a, full_matrices)
  return self:execute("Qr", { a },
    { attrs = { T = a:dtype(), full_matrices = full_matrices ~= false },
      num_outputs = 2 })
end

function Context:lu(a, output_idx_dtype)
  local index_dtype = output_idx_dtype or "int32"
  if index_dtype ~= "int32" and index_dtype ~= "int64" then
    error("eager lu output_idx_dtype must be int32 or int64", 2)
  end
  return self:execute("Lu", { a },
    { attrs = { T = a:dtype(), output_idx_type = index_dtype },
      num_outputs = 2 })
end

function Context:self_adjoint_eig(a, compute_v)
  return self:execute("SelfAdjointEigV2", { a },
    { attrs = { T = a:dtype(), compute_v = compute_v ~= false },
      num_outputs = 2 })
end

function Context:eig(a)
  local real_dtype = a:dtype()
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("eager eig expects float32 or float64 input", 2)
  end
  local complex_dtype = real_dtype == "float64" and "complex128" or
    "complex64"
  return self:execute("Eig", { a },
    { attrs = { T = real_dtype, Tout = complex_dtype }, num_outputs = 2 })
end

function Context:eigvals(a)
  return self:eig(a)[1]
end

function Context:svd(a, compute_uv, full_matrices)
  local count = compute_uv ~= false and 3 or 1
  return self:execute("Svd", { a },
    { attrs = { T = a:dtype(), compute_uv = compute_uv ~= false,
      full_matrices = full_matrices == true }, num_outputs = count })
end

function Context:pinv(a, tol)
  tol = tol or 1e-6
  if type(tol) ~= "number" or tol < 0 then
    error("eager pinv tol must be a non-negative number", 2)
  end
  if #a:shape() ~= 2 then
    error("eager pinv expects a 2-D matrix", 2)
  end
  local svd = self:svd(a, true, false)
  local s, u, v = svd[1], svd[2], svd[3]
  local reciprocal = self:divide_no_nan(self:ones_like(s), s)
  local condition = self:greater(s, self:constant(tol, a:dtype()))
  local s_inv = self:where(condition, reciprocal, self:zeros_like(s))
  local diagonal = self:matrix_diag(s_inv)
  return self:matmul(self:matmul(v, diagonal), self:matrix_transpose(u))
end

function Context:stop_gradient(a)
  return unary(self, "StopGradient", a)
end

function Context:erf(a)
  return unary(self, "Erf", a)
end

function Context:erfc(a)
  return unary(self, "Erfc", a)
end

function Context:lgamma(a)
  return unary(self, "Lgamma", a)
end

function Context:digamma(a)
  return unary(self, "Digamma", a)
end

function Context:erfinv(a)
  return unary(self, "Erfinv", a)
end

function Context:ndtri(a)
  return unary(self, "Ndtri", a)
end

function Context:rint(a)
  return unary(self, "Rint", a)
end

function Context:bessel_i0(a)
  return unary(self, "BesselI0", a)
end

function Context:bessel_i1(a)
  return unary(self, "BesselI1", a)
end

function Context:bessel_j0(a)
  return unary(self, "BesselJ0", a)
end

function Context:bessel_y0(a)
  return unary(self, "BesselY0", a)
end

function Context:bessel_k0(a)
  return unary(self, "BesselK0", a)
end

function Context:bessel_j1(a)
  return unary(self, "BesselJ1", a)
end

function Context:bessel_y1(a)
  return unary(self, "BesselY1", a)
end

function Context:bessel_k1(a)
  return unary(self, "BesselK1", a)
end

function Context:bessel_i0e(a)
  return unary(self, "BesselI0e", a)
end

function Context:bessel_k0e(a)
  return self:execute("BesselK0e", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:bessel_k1e(a)
  return self:execute("BesselK1e", { a }, {
    attrs = { T = a:dtype() },
  })[1]
end

function Context:encode_jpeg_variable_quality(image, quality)
  return self:execute("EncodeJpegVariableQuality", {
    image, self:constant(quality, "int32"),
  }, { attrs = {} })[1]
end

function Context:bessel_i1e(a)
  return unary(self, "BesselI1e", a)
end

function Context:bessel_k0e(a)
  return unary(self, "BesselK0e", a)
end

function Context:bessel_k1e(a)
  return unary(self, "BesselK1e", a)
end

local function binary_special(context, op_type, a, b)
  return context:execute(op_type, { a, b },
    { attrs = { T = a:dtype() } })[1]
end

function Context:zeta(a, b)
  return binary_special(self, "Zeta", a, b)
end

function Context:igamma(a, b)
  return binary_special(self, "Igamma", a, b)
end

function Context:igammac(a, b)
  return binary_special(self, "Igammac", a, b)
end

function Context:polygamma(a, b)
  return binary_special(self, "Polygamma", a, b)
end

function Context:xlogy(a, b)
  return binary_special(self, "Xlogy", a, b)
end

function Context:xdivy(a, b)
  return binary_special(self, "Xdivy", a, b)
end

function Context:xlog1py(a, b)
  return binary_special(self, "Xlog1py", a, b)
end

function Context:nextafter(a, b)
  return self:next_after(a, b)
end

function Context:lbeta(a, b)
  return self:sub(self:add(self:lgamma(a), self:lgamma(b)),
    self:lgamma(self:add(a, b)))
end

function Context:is_non_decreasing(a)
  local shape = a:shape()
  if #shape ~= 1 or shape[1] < 2 then
    error("eager is_non_decreasing expects a vector of length >= 2", 2)
  end
  local length = shape[1] - 1
  local left = self:slice(a, { 0 }, { length })
  local right = self:slice(a, { 1 }, { length })
  return self:reduce_all(self:greater_equal(right, left), { 0 }, false)
end

function Context:is_strictly_increasing(a)
  local shape = a:shape()
  if #shape ~= 1 or shape[1] < 2 then
    error("eager is_strictly_increasing expects a vector of length >= 2", 2)
  end
  local length = shape[1] - 1
  local left = self:slice(a, { 0 }, { length })
  local right = self:slice(a, { 1 }, { length })
  return self:reduce_all(self:greater(right, left), { 0 }, false)
end

function Context:log_sigmoid(a)
  return self:mul(self:softplus(self:mul(a, self:constant(-1))),
    self:constant(-1))
end

function Context:next_after(a, b)
  return binary_special(self, "NextAfter", a, b)
end

function Context:floor_div(a, b)
  return eager_bitwise_binary(self, "FloorDiv", a, b)
end

function Context:truncate_div(a, b)
  return eager_bitwise_binary(self, "TruncateDiv", a, b)
end

function Context:truncate_mod(a, b)
  return eager_bitwise_binary(self, "TruncateMod", a, b)
end

function Context:floor_mod(a, b)
  return binary_special(self, "FloorMod", a, b)
end

function Context:divide_no_nan(a, b)
  return binary_special(self, "DivNoNan", a, b)
end

function Context:reciprocal_no_nan(a)
  return self:divide_no_nan(self:ones_like(a), a)
end

function Context:betainc(a, b, x)
  return self:execute("Betainc", { a, b, x },
    { attrs = { T = a:dtype() } })[1]
end

local function predicate(context, op_type, a)
  return context:execute(op_type, { a }, { attrs = { T = a:dtype() } })[1]
end

function Context:is_nan(a)
  return predicate(self, "IsNan", a)
end

function Context:is_inf(a)
  return predicate(self, "IsInf", a)
end

function Context:is_finite(a)
  return predicate(self, "IsFinite", a)
end

function Context:abs(a)
  return unary(self, "Abs", a)
end

function Context:tanh(a)
  return unary(self, "Tanh", a)
end

function Context:sinh(a)
  return unary(self, "Sinh", a)
end

function Context:cosh(a)
  return unary(self, "Cosh", a)
end

function Context:asinh(a)
  return unary(self, "Asinh", a)
end

function Context:acosh(a)
  return unary(self, "Acosh", a)
end

function Context:atanh(a)
  return unary(self, "Atanh", a)
end

function Context:log1p(a)
  return unary(self, "Log1p", a)
end

function Context:expm1(a)
  return unary(self, "Expm1", a)
end

function Context:softplus(a)
  return unary(self, "Softplus", a)
end

function Context:softmax(a)
  return unary(self, "Softmax", a)
end

function Context:log_softmax(a)
  return unary(self, "LogSoftmax", a)
end

function Context:elu(a)
  return unary(self, "Elu", a)
end

function Context:softsign(a)
  return unary(self, "Softsign", a)
end

function Context:selu(a)
  return unary(self, "Selu", a)
end

function Context:leaky_relu(a, alpha)
  alpha = alpha or 0.2
  if type(alpha) ~= "number" then
    error("eager leaky_relu alpha must be a number", 2)
  end
  return self:execute("LeakyRelu", { a },
    { attrs = { T = a:dtype(), alpha = alpha } })[1]
end

function Context:reshape(a, shape)
  if type(shape) ~= "table" then error("eager reshape expects a shape table", 2) end
  local shape_tensor = self:constant(shape, "int32")
  return self:execute("Reshape", { a, shape_tensor },
    { attrs = { T = a:dtype(), Tshape = "int32" } })[1]
end

local function integer_axis(axis, label)
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("eager " .. label .. " expects an integer axis", 3)
  end
  return axis
end

local function integer_table(value, label)
  if type(value) ~= "table" or #value == 0 then
    error("eager " .. label .. " expects a non-empty integer table", 3)
  end
  for _, entry in ipairs(value) do
    if type(entry) ~= "number" or entry % 1 ~= 0 then
      error("eager " .. label .. " values must be integers", 3)
    end
  end
  return value
end

function Context:concat(inputs, axis)
  if type(inputs) ~= "table" or #inputs < 2 then
    error("eager concat expects at least two inputs", 2)
  end
  axis = integer_axis(axis or 0, "concat")
  local axis_tensor = self:constant(axis, "int32")
  local arguments = {}
  for i, input in ipairs(inputs) do arguments[i] = input end
  arguments[#arguments + 1] = axis_tensor
  return self:execute("ConcatV2", arguments,
    { attrs = { T = inputs[1]:dtype(), Tidx = "int32",
      N = { int = #inputs } } })[1]
end

local function batch_dims_option(value, label)
  local batch_dims = 0
  if type(value) == "number" then
    batch_dims = value
  elseif type(value) == "table" then
    batch_dims = value.batch_dims or 0
  elseif value ~= nil then
    error(label .. " options must be a number or table", 2)
  end
  if type(batch_dims) ~= "number" or batch_dims % 1 ~= 0 or batch_dims < 0 then
    error(label .. " batch_dims must be a non-negative integer", 2)
  end
  return batch_dims
end

function Context:gather(params, indices, axis, options)
  axis = integer_axis(axis or 0, "gather")
  local axis_tensor = self:constant(axis, "int32")
  return self:execute("GatherV2", { params, indices, axis_tensor },
    { attrs = { Tparams = params:dtype(), Tindices = indices:dtype(),
      Taxis = "int32", batch_dims = { int = batch_dims_option(options,
        "gather") } } })[1]
end

function Context:boolean_mask(a, mask)
  local indices = self:execute("Where", { mask })[1]
  local flat = self:reshape(indices, { -1 })
  return self:gather(a, flat, 0)
end

function Context:gather_nd(params, indices)
  return self:execute("GatherNd", { params, indices },
    { attrs = { Tparams = params:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:scatter_nd(indices, updates, shape)
  shape = integer_table(shape, "scatter_nd shape")
  for _, dimension in ipairs(shape) do
    if dimension < 0 then
      error("eager scatter_nd dimensions must be non-negative", 2)
    end
  end
  local shape_tensor = self:constant(shape, "int32")
  return self:execute("ScatterNd", { indices, updates, shape_tensor },
    { attrs = { T = updates:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:tensor_scatter_nd_update(tensor, indices, updates)
  return self:execute("TensorScatterUpdate", { tensor, indices, updates },
    { attrs = { T = tensor:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:tensor_scatter_nd_add(tensor, indices, updates)
  return self:execute("TensorScatterAdd", { tensor, indices, updates },
    { attrs = { T = tensor:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:tensor_scatter_nd_sub(tensor, indices, updates)
  return self:execute("TensorScatterSub", { tensor, indices, updates },
    { attrs = { T = tensor:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:tensor_scatter_nd_min(tensor, indices, updates)
  return self:execute("TensorScatterMin", { tensor, indices, updates },
    { attrs = { T = tensor:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:tensor_scatter_nd_max(tensor, indices, updates)
  return self:execute("TensorScatterMax", { tensor, indices, updates },
    { attrs = { T = tensor:dtype(), Tindices = indices:dtype() } })[1]
end

function Context:unique(a, out_idx)
  return self:execute("Unique", { a },
    { attrs = { T = a:dtype(), out_idx = out_idx or "int32" },
      num_outputs = 2 })
end

function Context:unique_with_counts(a, out_idx)
  return self:execute("UniqueWithCounts", { a },
    { attrs = { T = a:dtype(), out_idx = out_idx or "int32" },
      num_outputs = 3 })
end

function Context:sequence_mask(lengths, maxlen, dtype)
  if type(maxlen) ~= "number" or maxlen % 1 ~= 0 or maxlen < 1 then
    error("eager sequence_mask maxlen must be a positive integer", 2)
  end
  if lengths:dtype() ~= "int32" then
    lengths = self:cast(lengths, "int32")
  end
  local positions = self:range(0, maxlen, 1, "int32")
  positions = self:expand_dims(positions, 0)
  local expanded = self:expand_dims(lengths, 1)
  local mask = self:less(positions, expanded)
  return self:cast(mask, dtype or "float32")
end

local function depth_space(context, op_type, a, block_size, data_format)
  if type(block_size) ~= "number" or block_size % 1 ~= 0 or block_size < 1 then
    error("eager " .. op_type:lower() ..
      " block_size must be a positive integer", 2)
  end
  data_format = string.upper(data_format or "NHWC")
  if data_format ~= "NHWC" and data_format ~= "NCHW" then
    error("eager " .. op_type:lower() ..
      " data_format must be NHWC or NCHW", 2)
  end
  return context:execute(op_type, { a },
    { attrs = { T = a:dtype(), block_size = { int = block_size },
      data_format = { string = data_format } } })[1]
end

function Context:depth_to_space(a, block_size, data_format)
  return depth_space(self, "DepthToSpace", a, block_size, data_format)
end

function Context:space_to_depth(a, block_size, data_format)
  return depth_space(self, "SpaceToDepth", a, block_size, data_format)
end

local function block_shape_value(value)
  value = integer_table(value, "block_shape")
  for i, dimension in ipairs(value) do
    if dimension < 1 then
      error("eager block_shape dimensions must be positive (index " ..
        tostring(i) .. ")", 2)
    end
  end
  return value
end

local function padding_value(value, label)
  if type(value) ~= "table" or #value == 0 then
    error("eager " .. label .. " must be a non-empty table", 2)
  end
  for i, row in ipairs(value) do
    if type(row) ~= "table" or #row ~= 2 then
      error("eager " .. label .. " rows must be pairs (index " ..
        tostring(i) .. ")", 2)
    end
    for _, amount in ipairs(row) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error("eager " .. label .. " amounts must be non-negative integers", 2)
      end
    end
  end
  return value
end

function Context:space_to_batch_nd(a, block_shape, paddings)
  block_shape = block_shape_value(block_shape)
  paddings = padding_value(paddings, "paddings")
  if #paddings ~= #block_shape then
    error("eager paddings length must match block_shape", 2)
  end
  local block_tensor = self:constant(block_shape, "int32")
  local padding_tensor = self:constant(paddings, "int32")
  return self:execute("SpaceToBatchND", { a, block_tensor, padding_tensor },
    { attrs = { T = a:dtype(), Tblock_shape = "int32",
      Tpaddings = "int32" } })[1]
end

function Context:batch_to_space_nd(a, block_shape, crops)
  block_shape = block_shape_value(block_shape)
  crops = padding_value(crops, "crops")
  if #crops ~= #block_shape then
    error("eager crops length must match block_shape", 2)
  end
  local block_tensor = self:constant(block_shape, "int32")
  local crop_tensor = self:constant(crops, "int32")
  return self:execute("BatchToSpaceND", { a, block_tensor, crop_tensor },
    { attrs = { T = a:dtype(), Tblock_shape = "int32", Tcrops = "int32" } })[1]
end

function Context:slice(a, begin, size)
  begin = integer_table(begin, "slice begin")
  if type(size) ~= "table" or #size ~= #begin then
    error("eager slice expects matching begin and size tables", 2)
  end
  for _, value in ipairs(size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < -1 then
      error("eager slice size values must be integers >= -1", 2)
    end
  end
  local begin_tensor = self:constant(begin, "int32")
  local size_tensor = self:constant(size, "int32")
  return self:execute("Slice", { a, begin_tensor, size_tensor },
    { attrs = { T = a:dtype(), Index = "int32" } })[1]
end

function Context:pad(a, paddings, mode)
  if type(paddings) ~= "table" or #paddings == 0 then
    error("eager pad expects a non-empty paddings table", 2)
  end
  for _, row in ipairs(paddings) do
    if type(row) ~= "table" or #row ~= 2 then
      error("eager pad paddings must be pairs of integers", 2)
    end
    for _, amount in ipairs(row) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error("eager pad amounts must be non-negative integers", 2)
      end
    end
  end
  mode = string.upper(mode or "CONSTANT")
  if mode ~= "CONSTANT" and mode ~= "REFLECT" and mode ~= "SYMMETRIC" then
    error("eager pad mode must be CONSTANT, REFLECT, or SYMMETRIC", 2)
  end
  local padding_tensor = self:constant(paddings, "int32")
  local attrs = { T = a:dtype(), Tpaddings = "int32" }
  local op_type = "Pad"
  if mode ~= "CONSTANT" then
    op_type = "MirrorPad"
    attrs.mode = { string = mode }
  end
  return self:execute(op_type, { a, padding_tensor }, { attrs = attrs })[1]
end

function Context:tile(a, multiples)
  multiples = integer_table(multiples, "tile multiples")
  for _, value in ipairs(multiples) do
    if value < 0 then
      error("eager tile multiples must be non-negative integers", 2)
    end
  end
  local multiples_tensor = self:constant(multiples, "int32")
  return self:execute("Tile", { a, multiples_tensor },
    { attrs = { T = a:dtype(), Tmultiples = "int32" } })[1]
end

function Context:where(condition, x, y)
  return self:execute("SelectV2", { condition, x, y },
    { attrs = { T = x:dtype() } })[1]
end

function Context:broadcast_to(a, shape)
  if type(shape) ~= "table" or #shape == 0 then
    error("eager broadcast_to expects a non-empty shape table", 2)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("eager broadcast_to dimensions must be non-negative integers " ..
        "(index " .. tostring(i) .. ")", 2)
    end
  end
  local shape_tensor = self:constant(shape, "int32")
  return self:execute("BroadcastTo", { a, shape_tensor },
    { attrs = { T = a:dtype(), Tidx = "int32" } })[1]
end

function Context:roll(a, shift, axis)
  if type(shift) == "number" then shift = { shift } end
  if type(axis) == "number" then axis = { axis } end
  shift = integer_table(shift, "roll shift")
  axis = integer_table(axis, "roll axis")
  if #shift ~= #axis then
    error("eager roll shift and axis lengths must match", 2)
  end
  local shift_tensor = self:constant(shift, "int32")
  local axis_tensor = self:constant(axis, "int32")
  return self:execute("Roll", { a, shift_tensor, axis_tensor },
    { attrs = { T = a:dtype(), Tshift = "int32", Taxis = "int32" } })[1]
end

function Context:reverse(a, axis)
  if type(axis) == "number" then axis = { axis } end
  axis = integer_table(axis, "reverse axis")
  local axis_tensor = self:constant(axis, "int32")
  return self:execute("ReverseV2", { a, axis_tensor },
    { attrs = { T = a:dtype(), Tidx = "int32" } })[1]
end

function Context:invert_permutation(a, dtype)
  return self:execute("InvertPermutation", { a },
    { attrs = { T = dtype or a:dtype() } })[1]
end

function Context:reverse_sequence(a, lengths, seq_dim, batch_dim)
  seq_dim = integer_axis(seq_dim or 1, "reverse_sequence seq_dim")
  batch_dim = integer_axis(batch_dim or 0, "reverse_sequence batch_dim")
  if seq_dim < 0 then
    error("eager reverse_sequence seq_dim must be non-negative", 2)
  end
  if batch_dim < 0 then
    error("eager reverse_sequence batch_dim must be non-negative", 2)
  end
  return self:execute("ReverseSequence", { a, lengths },
    { attrs = { T = a:dtype(), Tlen = lengths:dtype(),
      seq_dim = { int = seq_dim }, batch_dim = { int = batch_dim } } })[1]
end

function Context:split(a, num_or_size_splits, axis)
  axis = integer_axis(axis or 0, "split")
  local axis_tensor = self:constant(axis, "int32")
  if type(num_or_size_splits) == "number" then
    if num_or_size_splits % 1 ~= 0 or num_or_size_splits < 1 then
      error("eager split expects a positive integer split count", 2)
    end
    return self:execute("Split", { axis_tensor, a },
      { attrs = { T = a:dtype(), num_split = { int = num_or_size_splits } },
        num_outputs = num_or_size_splits })
  elseif type(num_or_size_splits) == "table" then
    if #num_or_size_splits == 0 then
      error("eager split expects a non-empty size table", 2)
    end
    for _, size in ipairs(num_or_size_splits) do
      if type(size) ~= "number" or size % 1 ~= 0 or size < 0 then
        error("eager split sizes must be non-negative integers", 2)
      end
    end
    local sizes = self:constant(num_or_size_splits, "int64")
    return self:execute("SplitV", { a, sizes, axis_tensor },
      { attrs = { T = a:dtype(), Tlen = "int64", Tidx = "int32",
        num_split = { int = #num_or_size_splits } },
        num_outputs = #num_or_size_splits })
  end
  error("eager split expects a split count or size table", 2)
end

function Context:stack(inputs, axis)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("eager stack expects a non-empty input list", 2)
  end
  axis = integer_axis(axis or 0, "stack")
  return self:execute("Pack", inputs,
    { attrs = { T = inputs[1]:dtype(), N = { int = #inputs },
      axis = { int = axis } } })[1]
end

function Context:unstack(a, num, axis)
  if type(num) ~= "number" or num % 1 ~= 0 or num < 1 then
    error("eager unstack expects a positive integer count", 2)
  end
  axis = integer_axis(axis or 0, "unstack")
  return self:execute("Unpack", { a },
    { attrs = { T = a:dtype(), num = { int = num }, axis = { int = axis } },
      num_outputs = num })
end

function Context:bincount(values, size, weights, dtype)
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("eager bincount expects a positive integer size", 2)
  end
  local value_tensor = values
  if values:dtype() ~= "int32" then
    value_tensor = self:cast(values, "int32")
  end
  local size_tensor = self:constant(size, "int32")
  local weight_dtype = dtype or
    (getmetatable(weights) == ETensor and weights:dtype()) or "int32"
  local weight_tensor
  if weights == nil then
    weight_tensor = self:constant(1, weight_dtype)
  elseif getmetatable(weights) == ETensor then
    weight_tensor = weights
  else
    weight_tensor = self:constant(weights, weight_dtype)
  end
  return self:execute("Bincount", { value_tensor, size_tensor, weight_tensor },
    { attrs = { T = weight_tensor:dtype() } })[1]
end

local function segment_reduction(context, op_type, data, segment_ids)
  return context:execute(op_type, { data, segment_ids },
    { attrs = { T = data:dtype(), Tindices = segment_ids:dtype() } })[1]
end

function Context:segment_sum(data, segment_ids)
  return segment_reduction(self, "SegmentSum", data, segment_ids)
end

function Context:segment_mean(data, segment_ids)
  return segment_reduction(self, "SegmentMean", data, segment_ids)
end

function Context:segment_min(data, segment_ids)
  return segment_reduction(self, "SegmentMin", data, segment_ids)
end

function Context:segment_max(data, segment_ids)
  return segment_reduction(self, "SegmentMax", data, segment_ids)
end

function Context:segment_prod(data, segment_ids)
  return segment_reduction(self, "SegmentProd", data, segment_ids)
end

local function sparse_segment(context, op_type, data, indices, segment_ids)
  return context:execute(op_type, { data, indices, segment_ids },
    { attrs = { T = data:dtype(), Tidx = indices:dtype(),
      Tsegmentids = segment_ids:dtype() } })[1]
end

function Context:sparse_segment_sum(data, indices, segment_ids)
  return sparse_segment(self, "SparseSegmentSum", data, indices, segment_ids)
end

function Context:sparse_segment_mean(data, indices, segment_ids)
  return sparse_segment(self, "SparseSegmentMean", data, indices, segment_ids)
end

function Context:sparse_segment_sqrt_n(data, indices, segment_ids)
  return sparse_segment(self, "SparseSegmentSqrtN", data, indices,
    segment_ids)
end

local function sparse_segment_num(context, op_type, data, indices,
    segment_ids, num_segments)
  if type(num_segments) ~= "number" or num_segments % 1 ~= 0 or
      num_segments < 1 then
    error("eager " .. op_type:lower() ..
      " num_segments must be a positive integer", 2)
  end
  return context:execute(op_type, {
    data, indices, segment_ids, context:constant(num_segments, "int32"),
  }, { attrs = { T = data:dtype(), Tidx = indices:dtype(),
    Tsegmentids = segment_ids:dtype(), Tnumsegments = "int32" } })[1]
end

function Context:sparse_segment_sum_with_num_segments(data, indices,
    segment_ids, num_segments)
  return sparse_segment_num(self, "SparseSegmentSumWithNumSegments", data,
    indices, segment_ids, num_segments)
end

function Context:sparse_segment_mean_with_num_segments(data, indices,
    segment_ids, num_segments)
  return sparse_segment_num(self, "SparseSegmentMeanWithNumSegments", data,
    indices, segment_ids, num_segments)
end

function Context:sparse_segment_sqrt_n_with_num_segments(data, indices,
    segment_ids, num_segments)
  return sparse_segment_num(self, "SparseSegmentSqrtNWithNumSegments", data,
    indices, segment_ids, num_segments)
end

local function unsorted_segment_reduction(context, op_type, data, segment_ids,
    num_segments)
  if type(num_segments) ~= "number" or num_segments % 1 ~= 0 or
      num_segments < 1 then
    error("eager " .. op_type:lower() ..
      " num_segments must be a positive integer", 2)
  end
  return context:execute(op_type, {
    data, segment_ids, context:constant(num_segments, "int32"),
  }, { attrs = { T = data:dtype(), Tindices = segment_ids:dtype(),
    Tnumsegments = "int32" } })[1]
end

function Context:unsorted_segment_sum(data, segment_ids, num_segments)
  return unsorted_segment_reduction(self, "UnsortedSegmentSum", data,
    segment_ids, num_segments)
end

function Context:unsorted_segment_min(data, segment_ids, num_segments)
  return unsorted_segment_reduction(self, "UnsortedSegmentMin", data,
    segment_ids, num_segments)
end

function Context:unsorted_segment_max(data, segment_ids, num_segments)
  return unsorted_segment_reduction(self, "UnsortedSegmentMax", data,
    segment_ids, num_segments)
end

function Context:unsorted_segment_prod(data, segment_ids, num_segments)
  return unsorted_segment_reduction(self, "UnsortedSegmentProd", data,
    segment_ids, num_segments)
end

function Context:unsorted_segment_join(inputs, segment_ids, num_segments,
    separator)
  if inputs:dtype() ~= "string" then
    error("eager unsorted_segment_join expects string inputs", 2)
  end
  if type(separator) ~= "string" then
    error("eager unsorted_segment_join separator must be a string", 2)
  end
  if type(num_segments) ~= "number" or num_segments % 1 ~= 0 or
      num_segments < 1 then
    error("eager unsorted_segment_join num_segments must be positive", 2)
  end
  return self:execute("UnsortedSegmentJoin", {
    inputs, segment_ids, self:constant(num_segments, "int32"),
  }, { attrs = { separator = { string = separator },
    Tindices = segment_ids:dtype(), Tnumsegments = "int32" } })[1]
end

local function string_unit(unit)
  unit = unit or "BYTE"
  if unit ~= "BYTE" and unit ~= "UTF8_CHAR" then
    error("eager string unit must be BYTE or UTF8_CHAR", 2)
  end
  return unit
end

function Context:string_length(a, unit)
  if a:dtype() ~= "string" then
    error("eager string_length expects a string input", 2)
  end
  return self:execute("StringLength", { a },
    { attrs = { unit = { string = string_unit(unit) } } })[1]
end

function Context:substr(a, pos, len, unit)
  if a:dtype() ~= "string" then
    error("eager substr expects a string input", 2)
  end
  if type(pos) ~= "number" or pos % 1 ~= 0 then
    error("eager substr position must be an integer", 2)
  end
  if type(len) ~= "number" or len % 1 ~= 0 then
    error("eager substr length must be an integer", 2)
  end
  local position = self:constant(pos, "int32")
  local length = self:constant(len, "int32")
  return self:execute("Substr", { a, position, length },
    { attrs = { T = "int32", unit = { string = string_unit(unit) } } })[1]
end

function Context:string_to_number(a, out_dtype)
  if a:dtype() ~= "string" then
    error("eager string_to_number expects a string input", 2)
  end
  local output_dtype = out_dtype or "float32"
  return self:execute("StringToNumber", { a },
    { attrs = { out_type = output_dtype } })[1]
end

local function eager_assert(context, condition, data)
  local types = {}
  for i, value in ipairs(data) do types[i] = value:dtype() end
  return context:execute("Assert", { condition }, {
    input_lists = { data },
    attrs = { T = { types = types }, summarize = { int = 6 } },
  })
end

function Context:assert_equal(a, b)
  return eager_assert(self, self:equal(a, b), { a, b })
end

function Context:assert_near(a, b, tolerance)
  local difference = self:abs(self:sub(a, b))
  local condition = self:less_equal(difference, self:constant(tolerance))
  return eager_assert(self, condition, { a, b })
end

function Context:assert_positive(a)
  return eager_assert(self, self:greater(a, self:constant(0, a:dtype())),
    { a })
end

function Context:assert_non_negative(a)
  return eager_assert(self, self:greater_equal(a, self:constant(0, a:dtype())),
    { a })
end

function Context:assert_less(a, b)
  return eager_assert(self, self:less(a, b), { a, b })
end

function Context:read_file(filename)
  return self:execute("ReadFile", { filename }, {
    attrs = {},
  })[1]
end

function Context:write_file(filename, contents)
  return self:execute("WriteFile", { filename, contents }, { attrs = {} })[1]
end

function Context:matching_files(pattern)
  return self:execute("MatchingFiles", { pattern }, { attrs = {} })[1]
end

function Context:random_hue(a, max_delta, seed)
  local delta = self:add(self:mul(
    self:squeeze(self:random_uniform({ 1 }, "float32", seed), 0),
    self:constant(2 * max_delta)), self:constant(-max_delta))
  return self:execute("AdjustHue", { a, delta },
    { attrs = { T = a:dtype() } })[1]
end

function Context:random_jpeg_quality(image, minimum, maximum, seed)
  local uniform = self:squeeze(self:random_uniform({ 1 }, "float32", seed), 0)
  local quality = self:cast(self:add(self:mul(uniform,
    self:constant(maximum - minimum)), self:constant(minimum)), "int32")
  local encoded = self:execute("EncodeJpegVariableQuality", { image, quality },
    { attrs = {} })[1]
  return self:decode_jpeg(encoded)
end

function Context:encode_base64(a, pad)
  if a:dtype() ~= "string" then
    error("eager encode_base64 expects a string input", 2)
  end
  return self:execute("EncodeBase64", { a },
    { attrs = { pad = pad ~= false } })[1]
end

function Context:decode_base64(a)
  if a:dtype() ~= "string" then
    error("eager decode_base64 expects a string input", 2)
  end
  return self:execute("DecodeBase64", { a })[1]
end

function Context:string_lower(a)
  if a:dtype() ~= "string" then
    error("eager string_lower expects a string input", 2)
  end
  return self:execute("StringLower", { a })[1]
end

function Context:string_upper(a)
  if a:dtype() ~= "string" then
    error("eager string_upper expects a string input", 2)
  end
  return self:execute("StringUpper", { a })[1]
end

function Context:regex_replace(a, pattern, rewrite, replace_global)
  if a:dtype() ~= "string" then
    error("eager regex_replace expects a string input", 2)
  end
  if type(pattern) ~= "string" or type(rewrite) ~= "string" then
    error("eager regex_replace pattern and rewrite must be strings", 2)
  end
  local pattern_tensor = self:constant(pattern, "string")
  local rewrite_tensor = self:constant(rewrite, "string")
  return self:execute("RegexReplace", { a, pattern_tensor, rewrite_tensor },
    { attrs = { replace_global = replace_global ~= false } })[1]
end

function Context:regex_full_match(a, pattern)
  if a:dtype() ~= "string" then
    error("eager regex_full_match expects a string input", 2)
  end
  if type(pattern) ~= "string" then
    error("eager regex_full_match pattern must be a string", 2)
  end
  local pattern_tensor = self:constant(pattern, "string")
  return self:execute("RegexFullMatch", { a, pattern_tensor })[1]
end

function Context:static_regex_full_match(a, pattern)
  if a:dtype() ~= "string" then
    error("eager static_regex_full_match expects a string input", 2)
  end
  if type(pattern) ~= "string" then
    error("eager static_regex_full_match pattern must be a string", 2)
  end
  return self:execute("StaticRegexFullMatch", { a },
    { attrs = { pattern = { string = pattern } } })[1]
end

function Context:static_regex_replace(a, pattern, rewrite, replace_global)
  if a:dtype() ~= "string" then
    error("eager static_regex_replace expects a string input", 2)
  end
  if type(pattern) ~= "string" or type(rewrite) ~= "string" then
    error("eager static_regex_replace pattern/rewrite must be strings", 2)
  end
  return self:execute("StaticRegexReplace", { a }, {
    attrs = {
      pattern = { string = pattern },
      rewrite = { string = rewrite },
      replace_global = replace_global ~= false,
    },
  })[1]
end

function Context:string_join(inputs, separator)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("eager string_join expects a non-empty input list", 2)
  end
  for i, input in ipairs(inputs) do
    if getmetatable(input) ~= ETensor then
      error("eager string_join input " .. i .. " must be a tensor", 2)
    end
  end
  if separator ~= nil and type(separator) ~= "string" then
    error("eager string_join separator must be a string", 2)
  end
  return self:execute("StringJoin", { }, {
    input_lists = { inputs },
    attrs = { N = { int = #inputs }, separator = { string = separator or "" } },
  })[1]
end

function Context:reduce_join(a, axis, separator, keep_dims)
  if a:dtype() ~= "string" then
    error("eager reduce_join expects a string input", 2)
  end
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("eager reduce_join axis must be an integer", 2)
  end
  if separator ~= nil and type(separator) ~= "string" then
    error("eager reduce_join separator must be a string", 2)
  end
  return self:execute("ReduceJoin", {
    a, self:constant(axis, "int32"),
  }, { attrs = { keep_dims = keep_dims == true,
    separator = { string = separator or "" } } })[1]
end

function Context:ngrams(data, data_splits, ngram_widths, options)
  if data:dtype() ~= "string" then
    error("eager ngrams expects string data", 2)
  end
  if data_splits:dtype() ~= "int32" and data_splits:dtype() ~= "int64" then
    error("eager ngrams data_splits must be int32 or int64", 2)
  end
  if type(ngram_widths) ~= "table" or #ngram_widths == 0 then
    error("eager ngrams expects a non-empty width list", 2)
  end
  for i, width in ipairs(ngram_widths) do
    if type(width) ~= "number" or width % 1 ~= 0 or width < 1 then
      error("eager ngrams widths must be positive integers (index " ..
        tostring(i) .. ")", 2)
    end
  end
  options = options or {}
  local pad_width = options.pad_width or 0
  if type(pad_width) ~= "number" or pad_width % 1 ~= 0 or pad_width < 0 then
    error("eager ngrams pad_width must be a non-negative integer", 2)
  end
  return self:execute("StringNGrams", { data, data_splits },
    { attrs = { separator = { string = options.separator or " " },
      ngram_widths = { ints = ngram_widths },
      left_pad = { string = options.left_pad or "" },
      right_pad = { string = options.right_pad or "" },
      pad_width = { int = pad_width },
      preserve_short_sequences = options.preserve_short_sequences == true,
      Tsplits = data_splits:dtype() }, num_outputs = 2 })
end

function Context:string_format(template, inputs, options)
  options = options or {}
  if type(template) ~= "string" then
    error("eager string_format template must be a string", 2)
  end
  if type(inputs) ~= "table" or #inputs == 0 then
    error("eager string_format expects a non-empty input list", 2)
  end
  for i, input in ipairs(inputs) do
    if getmetatable(input) ~= ETensor then
      error("eager string_format input " .. i .. " must be a tensor", 2)
    end
  end
  local placeholder = options.placeholder or "%d"
  local summarize = options.summarize or 3
  if type(placeholder) ~= "string" then
    error("eager string_format placeholder must be a string", 2)
  end
  if type(summarize) ~= "number" or summarize % 1 ~= 0 or summarize < 0 then
    error("eager string_format summarize must be a non-negative integer", 2)
  end
  return self:execute("StringFormat", { }, {
    input_lists = { inputs },
    attrs = { template = { string = template },
      placeholder = { string = placeholder }, summarize = { int = summarize } },
  })[1]
end

function Context:stateless_random_binomial(shape, seed, counts, probs,
    options)
  options = options or {}
  return self:execute("StatelessRandomBinomial", {
    self:constant(shape, "int32"), self:constant(seed, "int32"), counts, probs,
  }, {
    attrs = {
      S = "int32",
      Tseed = "int32",
      T = counts:dtype(),
      dtype = options.dtype or "int32",
    },
  })[1]
end

function Context:stateless_truncated_normal(shape, seed, dtype)
  return self:execute("StatelessTruncatedNormal", {
    self:constant(shape, "int32"), self:constant(seed, "int32"),
  }, {
    attrs = { Tseed = "int32", dtype = dtype or "float32" },
  })[1]
end

function Context:unicode_script(a)
  return self:execute("UnicodeScript", { a }, { attrs = {} })[1]
end

function Context:unicode_decode_with_offsets(a, options)
  options = options or {}
  return self:execute("UnicodeDecodeWithOffsets", { a }, {
    attrs = {
      input_encoding = { string = "UTF-8" },
      errors = { string = options.errors or "replace" },
      replacement_char = { int = options.replacement_char or 65533 },
      replace_control_characters = options.replace_control_characters == true,
      Tsplits = "int64",
    },
    num_outputs = 3,
  })
end

function Context:unicode_decode(a, dtype, options)
  if a:dtype() ~= "string" then
    error("eager unicode_decode expects a string input", 2)
  end
  options = options or {}
  local value_dtype = dtype or "int32"
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("eager unicode_decode dtype must be int32 or int64", 2)
  end
  local errors = options.errors or "replace"
  if errors ~= "strict" and errors ~= "replace" and errors ~= "ignore" then
    error("eager unicode_decode errors must be strict, replace, or ignore", 2)
  end
  local replacement = options.replacement_char or 65533
  if type(replacement) ~= "number" or replacement % 1 ~= 0 then
    error("eager unicode_decode replacement_char must be an integer", 2)
  end
  return self:execute("UnicodeDecode", { a },
    { attrs = { input_encoding = { string = "UTF-8" },
      errors = { string = errors }, replacement_char = { int = replacement },
      replace_control_characters = options.replace_control_characters == true,
      Tsplits = "int32" }, num_outputs = 2 })
end

function Context:unicode_split(a, options)
  local decoded = self:unicode_decode(a, nil, options)
  local row_splits, values = decoded[1], decoded[2]
  local count = values:shape()[1]
  local splits = self:range(0, count + 1, 1, "int32")
  local characters = self:unicode_encode(values, splits, options)
  return { characters, row_splits }
end

function Context:unicode_encode(values, splits, options)
  options = options or {}
  if values:dtype() ~= "int32" and values:dtype() ~= "int64" then
    error("eager unicode_encode expects int32 or int64 code points", 2)
  end
  if splits:dtype() ~= "int32" and splits:dtype() ~= "int64" then
    error("eager unicode_encode splits must be int32 or int64", 2)
  end
  local errors = options.errors or "replace"
  if errors ~= "strict" and errors ~= "replace" and errors ~= "ignore" then
    error("eager unicode_encode errors must be strict, replace, or ignore", 2)
  end
  local encoding = options.output_encoding or "UTF-8"
  if encoding ~= "UTF-8" and encoding ~= "UTF-16-BE" and
      encoding ~= "UTF-32-BE" then
    error("eager unicode_encode output_encoding is unsupported", 2)
  end
  local replacement = options.replacement_char or 65533
  if type(replacement) ~= "number" or replacement % 1 ~= 0 then
    error("eager unicode_encode replacement_char must be an integer", 2)
  end
  return self:execute("UnicodeEncode", { values, splits },
    { attrs = { errors = { string = errors },
      output_encoding = { string = encoding },
      replacement_char = { int = replacement },
      Tsplits = splits:dtype() } })[1]
end

function Context:unicode_transcode(a, options)
  if a:dtype() ~= "string" then
    error("eager unicode_transcode expects a string input", 2)
  end
  options = options or {}
  local input_encoding = options.input_encoding or "UTF-8"
  local output_encoding = options.output_encoding or "UTF-8"
  for label, encoding in pairs({ input_encoding = input_encoding,
      output_encoding = output_encoding }) do
    if encoding ~= "UTF-8" and encoding ~= "UTF-16-BE" and
        encoding ~= "UTF-32-BE" then
      error("eager unicode_transcode " .. label .. " is unsupported", 2)
    end
  end
  local errors = options.errors or "replace"
  if errors ~= "strict" and errors ~= "replace" and errors ~= "ignore" then
    error("eager unicode_transcode errors must be strict, replace, or ignore",
      2)
  end
  local replacement = options.replacement_char or 65533
  if type(replacement) ~= "number" or replacement % 1 ~= 0 then
    error("eager unicode_transcode replacement_char must be an integer", 2)
  end
  return self:execute("UnicodeTranscode", { a },
    { attrs = { input_encoding = { string = input_encoding },
      output_encoding = { string = output_encoding },
      errors = { string = errors }, replacement_char = { int = replacement },
      replace_control_characters =
        options.replace_control_characters == true } })[1]
end

function Context:string_split(a, separator, skip_empty)
  if a:dtype() ~= "string" then
    error("eager string_split expects a string input", 2)
  end
  if type(separator) ~= "string" then
    error("eager string_split separator must be a string", 2)
  end
  local separator_tensor = self:constant(separator, "string")
  return self:execute("StringSplit", { a, separator_tensor },
    { attrs = { skip_empty = skip_empty ~= false }, num_outputs = 3 })
end

function Context:string_split_v2(a, separator, maxsplit)
  if a:dtype() ~= "string" then
    error("eager string_split_v2 expects a string input", 2)
  end
  if type(separator) ~= "string" then
    error("eager string_split_v2 separator must be a string", 2)
  end
  return self:execute("StringSplitV2", {
    a, self:constant(separator, "string"),
  }, {
    attrs = { maxsplit = { int = maxsplit or -1 } },
    num_outputs = 3,
  })
end

function Context:bytes_split(a)
  return self:string_split(a, "", false)[2]
end

function Context:as_string(a, options)
  options = options or {}
  local precision = options.precision or -1
  local width = options.width or -1
  local fill = options.fill or ""
  if type(precision) ~= "number" or precision % 1 ~= 0 then
    error("eager as_string precision must be an integer", 2)
  end
  if type(width) ~= "number" or width % 1 ~= 0 then
    error("eager as_string width must be an integer", 2)
  end
  if type(fill) ~= "string" then
    error("eager as_string fill must be a string", 2)
  end
  return self:execute("AsString", { a }, {
    attrs = { T = a:dtype(), precision = { int = precision },
      scientific = options.scientific == true, shortest = options.shortest == true,
      width = { int = width }, fill = { string = fill } },
  })[1]
end

function Context:string_strip(a)
  if a:dtype() ~= "string" then
    error("eager string_strip expects a string input", 2)
  end
  return self:execute("StringStrip", { a })[1]
end

function Context:string_to_hash_bucket_fast(a, num_buckets)
  if a:dtype() ~= "string" then
    error("eager string_to_hash_bucket_fast expects a string input", 2)
  end
  if type(num_buckets) ~= "number" or num_buckets % 1 ~= 0 or
      num_buckets < 1 then
    error("eager string_to_hash_bucket_fast num_buckets must be positive", 2)
  end
  return self:execute("StringToHashBucketFast", { a },
    { attrs = { num_buckets = { int = num_buckets } } })[1]
end

function Context:string_to_hash_bucket_strong(a, num_buckets, key)
  if a:dtype() ~= "string" then
    error("eager string_to_hash_bucket_strong expects a string input", 2)
  end
  if type(num_buckets) ~= "number" or num_buckets % 1 ~= 0 or
      num_buckets < 1 then
    error("eager string_to_hash_bucket_strong num_buckets must be positive", 2)
  end
  if type(key) ~= "table" or #key ~= 2 then
    error("eager string_to_hash_bucket_strong key must contain two integers", 2)
  end
  for i, value in ipairs(key) do
    if type(value) ~= "number" or value % 1 ~= 0 or value == 0 then
      error("eager string_to_hash_bucket_strong key[" .. i ..
        "] must be a non-zero integer", 2)
    end
  end
  return self:execute("StringToHashBucketStrong", { a },
    { attrs = { num_buckets = { int = num_buckets },
      key = { ints = key } } })[1]
end

function Context:cross(a, b)
  return self:execute("Cross", { a, b }, { attrs = { T = a:dtype() } })[1]
end

function Context:one_hot(indices, depth, options)
  options = options or {}
  if type(depth) ~= "number" or depth % 1 ~= 0 or depth < 1 then
    error("eager one_hot expects a positive integer depth", 2)
  end
  local dtype = Tensor.dtype_info(options.dtype or "float32")
  local depth_tensor = self:constant(depth, "int32")
  local on = self:constant(options.on_value or 1, dtype)
  local off = self:constant(options.off_value or 0, dtype)
  return self:execute("OneHot", { indices, depth_tensor, on, off },
    { attrs = { T = dtype, TI = indices:dtype(),
      axis = { int = options.axis or -1 } } })[1]
end

function Context:clip_by_value(a, minimum, maximum)
  if type(minimum) ~= "number" or type(maximum) ~= "number" then
    error("eager clip_by_value expects numeric minimum and maximum", 2)
  end
  local dtype = a:dtype()
  return self:execute("ClipByValue", { a, self:constant(minimum, dtype),
    self:constant(maximum, dtype) }, { attrs = { T = dtype } })[1]
end

function Context:close()
  if self._closed then return end
  self._closed = true
  if self._refs <= 0 then self:_destroy() end
end

Eager.Context = Context
return Eager
