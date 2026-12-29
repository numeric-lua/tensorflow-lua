--
-- Lua tensors backed by TF_Tensor.
--
local ffi = require("ffi")
local bit = require("bit")
local capi = require("tensorflow.capi")

local Tensor = {}
Tensor.__index = Tensor

local Complex = {}
Complex.__index = Complex

local function is_complex(value)
  return type(value) == "table" and getmetatable(value) == Complex
end

function Tensor.complex(real, imag)
  if type(real) ~= "number" or type(imag) ~= "number" then
    error("tf.complex expects real and imaginary numbers", 2)
  end
  return setmetatable({ real = real, imag = imag }, Complex)
end

function Complex:format()
  return string.format("(%g%+gi)", self.real, self.imag)
end
Complex.__tostring = Complex.format

local dtypes = {
  float32 = { code = 1, ctype = "float", size = 4, name = "float32" },
  ["float"] = "float32",
  float64 = { code = 2, ctype = "double", size = 8, name = "float64" },
  ["double"] = "float64",
  int32 = { code = 3, ctype = "int32_t", size = 4, name = "int32" },
  ["int"] = "int32",
  uint8 = { code = 4, ctype = "uint8_t", size = 1, name = "uint8" },
  int16 = { code = 5, ctype = "int16_t", size = 2, name = "int16" },
  int8 = { code = 6, ctype = "int8_t", size = 1, name = "int8" },
  int64 = { code = 9, ctype = "int64_t", size = 8, name = "int64" },
  ["long"] = "int64",
  bool = { code = 10, ctype = "uint8_t", size = 1, name = "bool" },
  qint8 = { code = 11, ctype = "int8_t", size = 1, name = "qint8" },
  quint8 = { code = 12, ctype = "uint8_t", size = 1, name = "quint8" },
  qint32 = { code = 13, ctype = "int32_t", size = 4, name = "qint32" },
  qint16 = { code = 15, ctype = "int16_t", size = 2, name = "qint16" },
  quint16 = { code = 16, ctype = "uint16_t", size = 2, name = "quint16" },
  uint16 = { code = 17, ctype = "uint16_t", size = 2, name = "uint16" },
  uint32 = { code = 22, ctype = "uint32_t", size = 4, name = "uint32" },
  uint64 = { code = 23, ctype = "uint64_t", size = 8, name = "uint64" },
  string = { code = 7, ctype = nil, size = 24, name = "string" },
  complex64 = { code = 8, ctype = "float", size = 8, name = "complex64",
    complex = true },
  complex128 = { code = 18, ctype = "double", size = 16, name = "complex128",
    complex = true },
  float16 = { code = 19, ctype = "uint16_t", size = 2, name = "float16",
    half = true },
  ["half"] = "float16",
  bfloat16 = { code = 14, ctype = "uint16_t", size = 2, name = "bfloat16",
    half = true, bfloat = true },
}

local function canonical(dtype)
  if dtype == nil then return "float32" end
  if type(dtype) == "number" then
    for name, info in pairs(dtypes) do
      if type(info) == "table" and info.code == dtype then return name end
    end
  end
  if type(dtype) ~= "string" then
    error("dtype must be a string or TF_DataType id", 3)
  end
  dtype = dtype:lower()
  local info = dtypes[dtype]
  if type(info) == "string" then dtype = info; info = dtypes[dtype] end
  if not info then error("unsupported TensorFlow dtype: " .. tostring(dtype), 3) end
  return dtype
end

local function dtype_info(dtype, level)
  dtype = canonical(dtype)
  local info = dtypes[dtype]
  if not info then error("unsupported TensorFlow dtype: " .. tostring(dtype), level or 3) end
  return dtype, info
end

local function infer_dtype(value)
  if is_complex(value) then return "complex64" end
  if type(value) == "string" then return "string" end
  if type(value) == "boolean" then return "bool" end
  if type(value) ~= "table" then return "float32" end
  for _, item in pairs(value) do
    local inferred = infer_dtype(item)
    if inferred ~= "float32" then return inferred end
  end
  return "float32"
end

local function shape_of(value)
  if is_complex(value) or type(value) ~= "table" then return {} end
  local count = 0
  for key in pairs(value) do
    if type(key) ~= "number" or key % 1 ~= 0 or key < 1 then
      error("tensor table must be a contiguous array, found non-array key " ..
        tostring(key), 4)
    end
    count = count + 1
  end
  for i = 1, count do
    if value[i] == nil then
      error("tensor table must not contain nil holes", 4)
    end
  end
  if count == 0 then return { 0 } end
  local child
  for i = 1, count do
    if (type(value[i]) == "table") ~= (type(value[1]) == "table") then
      error("tensor table must be rectangular", 4)
    end
    local current = shape_of(value[i])
    if child == nil then child = current
    elseif #child ~= #current then
      error("tensor table must be rectangular", 4)
    else
      for d = 1, #child do
        if child[d] ~= current[d] then
          error("tensor table must be rectangular", 4)
        end
      end
    end
  end
  local shape = { count }
  for _, dim in ipairs(child or {}) do shape[#shape + 1] = dim end
  return shape
end

local function flatten(value, out)
  if is_complex(value) or type(value) ~= "table" then
    out[#out + 1] = value
    return
  end
  for i = 1, #value do flatten(value[i], out) end
end

local function scalar(value, info)
  if info.complex then
    if type(value) == "number" then return value, 0 end
    if is_complex(value) then return value.real, value.imag end
    error("complex tensors require tf.complex or numbers", 4)
  end
  if info.name == "string" then
    if type(value) ~= "string" then
      error("string tensors require strings, got " .. type(value), 4)
    end
    return value
  end
  if info.name == "bool" then
    if value == false or value == nil or value == 0 then return 0 end
    if value == true or value == 1 then return 1 end
    error("bool tensors accept booleans or 0/1, got " .. tostring(value), 4)
  end
  if type(value) ~= "number" then
    error("numeric tensors require numbers, got " .. type(value), 4)
  end
  return value
end

-- Fill native numeric/bool tensors without materializing an intermediate
-- flat Lua table. The caller has already validated the shape.
local function fill_native(value, array, info, index)
  if is_complex(value) or type(value) ~= "table" then
    array[index] = scalar(value, info)
    return index + 1
  end
  for i = 1, #value do
    index = fill_native(value[i], array, info, index)
  end
  return index
end

local function make_dims(shape)
  if #shape == 0 then return nil, 0 end
  local dims = ffi.new("int64_t[?]", #shape)
  for i = 1, #shape do dims[i - 1] = shape[i] end
  return dims, #shape
end

local function product(shape)
  local n = 1
  for _, d in ipairs(shape) do n = n * d end
  return n
end

local float_bits = ffi.new("union { float f; uint32_t u; }")

local function float_to_half(value)
  float_bits.f = value
  local u = float_bits.u
  local sign = bit.band(bit.rshift(u, 16), 0x8000)
  local exponent = bit.band(bit.rshift(u, 23), 0xff)
  local mantissa = bit.band(u, 0x7fffff)
  if exponent == 0xff then
    return bit.bor(sign, 0x7c00, bit.rshift(mantissa, 13))
  end
  local e = exponent - 127 + 15
  if e >= 31 then return bit.bor(sign, 0x7c00) end
  if e <= 0 then
    if e < -10 then return sign end
    mantissa = bit.bor(mantissa, 0x800000)
    local shift = 14 - e
    return bit.bor(sign, bit.rshift(mantissa, shift))
  end
  mantissa = mantissa + 0x1000
  if bit.band(mantissa, 0x800000) ~= 0 then
    mantissa = 0
    e = e + 1
    if e >= 31 then return bit.bor(sign, 0x7c00) end
  end
  return bit.bor(sign, bit.lshift(e, 10), bit.rshift(mantissa, 13))
end

local function half_to_float(value)
  local sign = bit.band(value, 0x8000)
  local exponent = bit.band(bit.rshift(value, 10), 0x1f)
  local mantissa = bit.band(value, 0x3ff)
  if exponent == 0 then
    if mantissa == 0 then
      float_bits.u = bit.lshift(sign, 16)
      return float_bits.f
    end
    local scale = 2 ^ -24
    local result = mantissa * scale
    if sign ~= 0 then result = -result end
    return result
  elseif exponent == 31 then
    if mantissa == 0 then
      return sign ~= 0 and -math.huge or math.huge
    end
    return 0 / 0
  end
  float_bits.u = bit.lshift(bit.bor(bit.lshift(exponent + 112, 23),
    bit.lshift(mantissa, 13)), 0)
  float_bits.u = bit.lshift(sign, 16) + float_bits.u
  return float_bits.f
end

local function float_to_bfloat(value)
  float_bits.f = value
  local u = float_bits.u
  if bit.band(u, 0x7fffffff) > 0x7f800000 then
    return bit.rshift(u, 16)
  end
  return bit.rshift(u + 0x8000, 16)
end

local function bfloat_to_float(value)
  float_bits.u = bit.lshift(value, 16)
  return float_bits.f
end

local function encode_half(value, info)
  if info.bfloat then return float_to_bfloat(value) end
  return float_to_half(value)
end

local function decode_half(value, info)
  if info.bfloat then return bfloat_to_float(value) end
  return half_to_float(value)
end

function Tensor.new(value, options)
  options = options or {}
  if type(options) ~= "table" then
    error("tensor options must be a table or nil", 3)
  end
  if getmetatable(value) == Tensor then
    if options.dtype and canonical(options.dtype) ~= value:dtype() then
      error("tf.tensor cannot convert an existing Tensor; use a named cast",
        3)
    end
    return value
  end
  local dtype, info = dtype_info(options.dtype or infer_dtype(value))
  local shape = shape_of(value)
  local count = product(shape)
  local values
  local function flat_values()
    if values == nil then
      values = {}
      flatten(value, values)
      if #values ~= count then
        error(string.format("tensor data has %d values but shape needs %d",
          #values, count), 2)
      end
    end
    return values
  end
  local lib = capi.load()
  local dims, ndim = make_dims(shape)
  if info.complex then
    local ptr = lib.TF_AllocateTensor(info.code, dims, ndim,
      count * info.size)
    if ptr == nil then error("TF_AllocateTensor failed", 2) end
    local ok, err = pcall(function()
      local data = lib.TF_TensorData(ptr)
      if count > 0 and data == nil then
        error("TF_TensorData returned NULL for a non-empty tensor", 2)
      end
      local items = flat_values()
      local array = ffi.cast(info.ctype .. "*", data)
      for i = 1, count do
        local real, imaginary = scalar(items[i], info)
        array[(i - 1) * 2] = real
        array[(i - 1) * 2 + 1] = imaginary
      end
    end)
    if not ok then lib.TF_DeleteTensor(ptr); error(err, 2) end
    local handle = ffi.gc(ptr, function(pointer)
      capi.release_tensor(pointer)
    end)
    return setmetatable({ _handle = handle, _shape = shape,
      _dtype = dtype }, Tensor)
  end
  if info.half then
    local ptr = lib.TF_AllocateTensor(info.code, dims, ndim,
      count * info.size)
    if ptr == nil then error("TF_AllocateTensor failed", 2) end
    local ok, err = pcall(function()
      local data = lib.TF_TensorData(ptr)
      if count > 0 and data == nil then
        error("TF_TensorData returned NULL for a non-empty tensor", 2)
      end
      local items = flat_values()
      local array = ffi.cast("uint16_t*", data)
      for i = 1, count do
        if type(items[i]) ~= "number" then
          error("half tensors require numbers", 2)
        end
        array[i - 1] = encode_half(items[i], info)
      end
    end)
    if not ok then lib.TF_DeleteTensor(ptr); error(err, 2) end
    local handle = ffi.gc(ptr, function(pointer)
      capi.release_tensor(pointer)
    end)
    return setmetatable({ _handle = handle, _shape = shape,
      _dtype = dtype }, Tensor)
  end
  if info.name == "string" then
    local ptr = lib.TF_AllocateTensor(info.code, dims, ndim,
      count * info.size)
    if ptr == nil then error("TF_AllocateTensor failed", 2) end
    local ok, err = pcall(function()
      local data = lib.TF_TensorData(ptr)
      if count > 0 and data == nil then
        error("TF_TensorData returned NULL for a non-empty tensor", 2)
      end
      local items = flat_values()
      local array = ffi.cast("TF_TString*", data)
      for i = 1, count do
        local element = items[i]
        if type(element) ~= "string" then
          error("string tensors require strings, got " .. type(element), 2)
        end
        lib.TF_StringInit(array + (i - 1))
        lib.TF_StringCopy(array + (i - 1), element, #element)
      end
    end)
    if not ok then lib.TF_DeleteTensor(ptr); error(err, 2) end
    local handle = ffi.gc(ptr, function(pointer)
      capi.release_tensor(pointer)
    end)
    return setmetatable({ _handle = handle, _shape = shape,
      _dtype = dtype }, Tensor)
  end
  local ptr = lib.TF_AllocateTensor(info.code, dims, ndim,
    count * info.size)
  if ptr == nil then error("TF_AllocateTensor failed", 2) end
  local ok, err = pcall(function()
    local data = lib.TF_TensorData(ptr)
    if count > 0 and data == nil then
      error("TF_TensorData returned NULL for a non-empty tensor", 2)
    end
    if count > 0 then
      local array = ffi.cast(info.ctype .. "*", data)
      local written = fill_native(value, array, info, 0)
      if written ~= count then
        error(string.format("tensor data has %d values but shape needs %d",
          written, count), 2)
      end
    end
  end)
  if not ok then
    lib.TF_DeleteTensor(ptr)
    error(err, 2)
  end
  local handle = ffi.gc(ptr, function(pointer)
    capi.release_tensor(pointer)
  end)
  return setmetatable({ _handle = handle, _shape = shape,
    _dtype = dtype }, Tensor)
end

function Tensor.wrap(ptr)
  if ptr == nil then return nil end
  local lib = capi.load()
  local ndim = lib.TF_NumDims(ptr)
  local shape = {}
  for i = 0, ndim - 1 do shape[#shape + 1] = tonumber(lib.TF_Dim(ptr, i)) end
  local code = lib.TF_TensorType(ptr)
  local name
  for _, info in pairs(dtypes) do
    if type(info) == "table" and info.code == code then name = info.name end
  end
  if name == nil then
    error("unsupported output TensorFlow dtype id: " .. tostring(code), 2)
  end
  local handle = ffi.gc(ptr, function(pointer)
    capi.release_tensor(pointer)
  end)
  return setmetatable({ _handle = handle, _shape = shape,
    _dtype = name }, Tensor)
end

function Tensor:handle()
  if self._handle == nil then error("tensor has been destroyed", 2) end
  return self._handle
end

function Tensor:destroy()
  if self._handle ~= nil then
    local handle = self._handle
    self._handle = nil
    ffi.gc(handle, nil)
    capi.release_tensor(handle)
  end
end

function Tensor:shape()
  local copy = {}
  for i, d in ipairs(self._shape) do copy[i] = d end
  return copy
end
Tensor.sizes = Tensor.shape

function Tensor:dtype()
  return self._dtype
end

function Tensor:dim()
  return #self._shape
end

function Tensor:numel()
  return product(self._shape)
end

function Tensor:nbytes()
  return tonumber(capi.load().TF_TensorByteSize(self:handle()))
end

function Tensor:totable()
  local _, info = dtype_info(self._dtype)
  local lib = capi.load()
  local count = self:numel()
  local flat = {}
  local tensor_data = lib.TF_TensorData(self:handle())
  if count > 0 and tensor_data == nil then
    error("TF_TensorData returned NULL", 2)
  end
  if count > 0 and info.half then
    local array = ffi.cast("uint16_t*", tensor_data)
    for i = 1, count do flat[i] = decode_half(array[i - 1], info) end
  elseif count > 0 and info.complex then
    local array = ffi.cast(info.ctype .. "*", tensor_data)
    for i = 1, count do
      flat[i] = Tensor.complex(array[(i - 1) * 2], array[(i - 1) * 2 + 1])
    end
  elseif count > 0 and info.name == "string" then
    local array = ffi.cast("TF_TString*", tensor_data)
    for i = 1, count do
      local pointer = lib.TF_StringGetDataPointer(array + (i - 1))
      local size = tonumber(lib.TF_StringGetSize(array + (i - 1)))
      flat[i] = pointer ~= nil and ffi.string(pointer, size) or ""
    end
  elseif count > 0 then
    local array = ffi.cast(info.ctype .. "*", tensor_data)
    for i = 1, count do
      local value = array[i - 1]
      if info.name == "bool" then value = value ~= 0
      elseif info.name:match("^q?u?int") then value = tonumber(value) end
      flat[i] = value
    end
  end
  local position = 1
  local function build(dim)
    if dim > #self._shape then
      local value = flat[position]
      position = position + 1
      return value
    end
    local result = {}
    for i = 1, self._shape[dim] do result[i] = build(dim + 1) end
    return result
  end
  if #self._shape == 0 then return flat[1] end
  return build(1)
end

function Tensor:bytes()
  if self._dtype == "string" then
    error("string tensors do not support raw byte export", 2)
  end
  local lib = capi.load()
  local count = self:nbytes()
  if count == 0 then return "" end
  local data = lib.TF_TensorData(self:handle())
  if data == nil then error("TF_TensorData returned NULL", 2) end
  return ffi.string(data, count)
end

-- Return rows [start, stop] of the first dimension as a new contiguous tensor.
-- This is a byte-level copy; it does not add a TensorFlow graph operation.
function Tensor:slice(start, stop)
  local shape = self:shape()
  if #shape == 0 then
    error("Tensor:slice requires at least one dimension", 3)
  end
  local count = shape[1]
  if type(start) ~= "number" or start % 1 ~= 0 or start < 1 then
    error("Tensor:slice start must be a positive integer", 3)
  end
  stop = stop or count
  if type(stop) ~= "number" or stop % 1 ~= 0 or stop > count or stop < start then
    error("Tensor:slice stop must be an integer in the first dimension", 3)
  end
  local row_bytes
  if count == 0 then row_bytes = 0 else row_bytes = math.floor(self:nbytes() / count) end
  local bytes = self:bytes()
  local first = (start - 1) * row_bytes + 1
  local last = stop * row_bytes
  local result_shape = { stop - start + 1 }
  for index = 2, #shape do result_shape[index] = shape[index] end
  return Tensor.from_bytes(self:dtype(), result_shape, bytes:sub(first, last))
end

-- Select rows along the first dimension in the supplied 1-based order.
function Tensor:take_rows(indices)
  if type(indices) ~= "table" or #indices == 0 then
    error("Tensor:take_rows expects a non-empty table of row indices", 3)
  end
  local shape = self:shape()
  if #shape == 0 then error("Tensor:take_rows requires a first dimension", 3) end
  local count = shape[1]
  local row_bytes = count == 0 and 0 or math.floor(self:nbytes() / count)
  local bytes = self:bytes()
  local pieces = {}
  for position, row in ipairs(indices) do
    if type(row) ~= "number" or row % 1 ~= 0 or row < 1 or row > count then
      error("Tensor:take_rows index " .. position .. " is out of range", 3)
    end
    pieces[position] = bytes:sub((row - 1) * row_bytes + 1, row * row_bytes)
  end
  local result_shape = { #indices }
  for index = 2, #shape do result_shape[index] = shape[index] end
  return Tensor.from_bytes(self:dtype(), result_shape, table.concat(pieces))
end

function Tensor.from_bytes(dtype, shape, bytes)
  local name, info = dtype_info(dtype)
  if name == "string" then
    error("string tensors do not support from_bytes", 2)
  end
  local count = product(shape)
  local expected = count * info.size
  if #bytes ~= expected then
    error(string.format("tensor bytes have length %d, expected %d",
      #bytes, expected), 2)
  end
  local lib = capi.load()
  local dims, ndim = make_dims(shape)
  local ptr = lib.TF_AllocateTensor(info.code, dims, ndim, expected)
  if ptr == nil then error("TF_AllocateTensor failed", 2) end
  if expected > 0 then
    local data = lib.TF_TensorData(ptr)
    if data == nil then
      lib.TF_DeleteTensor(ptr)
      error("TF_TensorData returned NULL", 2)
    end
    ffi.copy(data, bytes, expected)
  end
  local handle = ffi.gc(ptr, function(pointer)
    capi.release_tensor(pointer)
  end)
  return setmetatable({ _handle = handle, _shape = shape, _dtype = name },
    Tensor)
end

function Tensor:reshape(shape)
  if self._dtype == "string" then
    error("string tensors do not support reshape", 2)
  end
  if type(shape) ~= "table" then
    error("Tensor:reshape expects a shape table", 2)
  end
  local count = 1
  local normalized = {}
  for index, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("Tensor:reshape dimensions must be non-negative integers", 2)
    end
    normalized[index] = dimension
    count = count * dimension
  end
  if count ~= self:numel() then
    error("Tensor:reshape element count mismatch", 2)
  end
  return Tensor.from_bytes(self:dtype(), normalized, self:bytes())
end

function Tensor:flatten()
  return self:reshape({ self:numel() })
end

local function values_equal(left, right)
  if type(left) ~= type(right) then return false end
  if type(left) ~= "table" then
    if type(left) == "number" and left ~= left and right ~= right then
      return true
    end
    return left == right
  end
  if #left ~= #right then return false end
  for index = 1, #left do
    if not values_equal(left[index], right[index]) then return false end
  end
  return true
end

function Tensor:equals(other)
  if getmetatable(other) ~= Tensor then return false end
  if self:dtype() ~= other:dtype() then return false end
  local left_shape, right_shape = self:shape(), other:shape()
  if #left_shape ~= #right_shape then return false end
  for index = 1, #left_shape do
    if left_shape[index] ~= right_shape[index] then return false end
  end
  if self:dtype() == "string" then
    return values_equal(self:totable(), other:totable())
  end
  return self:bytes() == other:bytes()
end

function Tensor:take(indices)
  if self._dtype == "string" then
    error("string tensors do not support take", 2)
  end
  if type(indices) ~= "table" or #indices == 0 then
    error("Tensor:take expects a non-empty table of indices", 2)
  end
  local count = self:numel()
  local _, info = dtype_info(self._dtype)
  local bytes = self:bytes()
  local pieces = {}
  for position, index in ipairs(indices) do
    if type(index) ~= "number" or index % 1 ~= 0 or index < 1 or
        index > count then
      error("Tensor:take index " .. position .. " is out of range", 2)
    end
    local first = (index - 1) * info.size + 1
    pieces[position] = bytes:sub(first, first + info.size - 1)
  end
  return Tensor.from_bytes(self:dtype(), { #indices }, table.concat(pieces))
end

function Tensor:concat_rows(other)
  if getmetatable(other) ~= Tensor then
    error("Tensor:concat_rows expects another Tensor", 2)
  end
  if self._dtype == "string" or other._dtype == "string" then
    error("string tensors do not support concat_rows", 2)
  end
  if self:dtype() ~= other:dtype() then
    error("Tensor:concat_rows dtypes differ", 2)
  end
  local left_shape, right_shape = self:shape(), other:shape()
  if #left_shape == 0 or #left_shape ~= #right_shape then
    error("Tensor:concat_rows requires matching ranks >= 1", 2)
  end
  for index = 2, #left_shape do
    if left_shape[index] ~= right_shape[index] then
      error("Tensor:concat_rows trailing shapes differ", 2)
    end
  end
  local result_shape = { left_shape[1] + right_shape[1] }
  for index = 2, #left_shape do result_shape[index] = left_shape[index] end
  return Tensor.from_bytes(self:dtype(), result_shape,
    self:bytes() .. other:bytes())
end

function Tensor:format()
  return string.format("tf.Tensor(shape=[%s], dtype=%s)",
    table.concat(self._shape, ", "), self._dtype)
end

Tensor.__tostring = Tensor.format

function Tensor._dtypes()
  return dtypes
end

function Tensor.dtype_info(dtype)
  return dtype_info(dtype)
end

return Tensor
