--
-- Minimal Sequential model: Dense layers, a loss, an optimizer, and fit/predict.
--
local Serialize = require("tensorflow.serialize")

local Sequential = {}
Sequential.__index = Sequential

local function copy_table(value)
  local copy = {}
  for key, item in pairs(value) do copy[key] = item end
  return copy
end

local function copy_shape(shape)
  local result = {}
  for i, value in ipairs(shape) do result[i] = value end
  return result
end

local function batch_slice(data, first, last)
  local batch = {}
  for i = first, last do batch[#batch + 1] = data[i] end
  return batch
end

local function normalize_labels(data)
  if type(data) ~= "table" then error("labels must be a Lua table", 3) end
  if #data == 0 or type(data[1]) ~= "table" then return data end
  local flat = {}
  for i, row in ipairs(data) do
    if type(row) ~= "table" or #row ~= 1 then
      error("sparse labels must be a flat list or single-column rows", 3)
    end
    flat[i] = row[1]
  end
  return flat
end

local function is_dataset(value)
  return type(value) == "table" and type(value.data) == "function" and
    value._x ~= nil
end

local function is_tensor_dataset(value)
  return type(value) == "table" and type(value.tensor_data) == "function" and
    value._tensor_dataset == true
end

local function normalize_rows(data, width)
  if type(data) ~= "table" then
    error("model input must be a Lua table or Tensor", 3)
  end
  if #data == 0 then return data end
  if type(data[1]) ~= "table" and width ~= nil then
    local rows = {}
    for i, value in ipairs(data) do rows[i] = { value } end
    return rows
  end
  return data
end

function Sequential.new(options)
  options = options or {}
  if type(options.input_shape) ~= "table" then
    error("Sequential.new requires input_shape", 2)
  end
  return setmetatable({ _input_shape = copy_shape(options.input_shape),
    _input_dtype = options.input_dtype, _layers = {}, _compiled = nil }, Sequential)
end

function Sequential:add(options)
  if type(options) ~= "table" then
    error("add expects a layer definition table", 2)
  end
  if options.type == "flatten" or options.type == "embedding" or
      options.type == "dropout" or options.type == "conv2d" or
      options.type == "conv2d_transpose" or
      options.type == "conv1d" or options.type == "max_pool2d" or
      options.type == "avg_pool2d" or
      options.type == "global_avg_pool2d" or
      options.type == "global_max_pool2d" or options.type == "activation" or
      options.type == "reshape" or options.type == "permute" or
      options.type == "upsampling2d" or options.type == "zero_padding2d" or
      options.type == "depthwise_conv2d" or
      options.type == "global_max_pool1d" or
      options.type == "max_pool1d" or options.type == "avg_pool1d" or
      options.type == "global_avg_pool1d" or
      options.type == "separable_conv2d" or
      options.type == "conv3d" or options.type == "upsampling3d" or
      options.type == "max_pool3d" or
      options.type == "avg_pool3d" or options.type == "global_avg_pool3d" or
      options.type == "global_max_pool3d" or
      options.type == "layer_normalization" or
      options.type == "batchnorm" or
      options.type == "batch_normalization" then
    if options.type == "embedding" and #self._layers == 0 and
        self._input_dtype == nil then
      self._input_dtype = "int32"
    end
    self._layers[#self._layers + 1] = options
    return self
  end
  if type(options.units) ~= "number" or options.units < 1 then
    error("add expects a layer definition with positive units", 2)
  end
  self._layers[#self._layers + 1] = options
  return self
end

function Sequential:compile(options)
  options = options or {}
  if options.optimizer == nil then options.optimizer = { type = "adam" } end
  if options.loss == nil then options.loss = "mse" end
  self._compiled = options
  return self
end

local function add_initializers(target, source)
  if type(source) ~= "table" then return end
  for _, value in ipairs(source) do target[#target + 1] = value end
end

local function zero_table(shape, depth)
  depth = depth or 1
  if depth > #shape then return 0 end
  local result = {}
  for index = 1, shape[depth] do result[index] = zero_table(shape, depth + 1) end
  return result
end

function Sequential:_build()
  if self._graph ~= nil then return end
  local tf = require("tensorflow")
  if #self._layers == 0 then error("model has no layers", 3) end
  if self._compiled == nil then self:compile() end

  local graph = tf.Graph.new()
  local input_shape = { -1 }
  for _, dimension in ipairs(self._input_shape) do input_shape[#input_shape + 1] = dimension end
  local input = tf.placeholder(graph, self._input_dtype or "float32",
    input_shape, "input")
  local training = tf.placeholder(graph, "bool", { }, "training")
  local output = input
  local variables, initializers, layers = {}, {}, {}
  local batchnorm_updates, batchnorm_state = {}, {}
  local feature_size = self._input_shape[#self._input_shape]
  local spatial = copy_shape(self._input_shape)
  for i, definition in ipairs(self._layers) do
    local options = definition.options or {}
    options.name = options.name or ((definition.type or "dense") .. "_" .. i)
    if definition.type == "reshape" then
      local target = { -1 }
      local shape = definition.shape
      if type(shape) ~= "table" or #shape == 0 then
        error("reshape layers require a non-empty shape", 3)
      end
      for _, dimension in ipairs(shape) do target[#target + 1] = dimension end
      local layer = tf.layers.reshape(graph, output, target,
        { name = options.name })
      spatial = copy_shape(shape)
      feature_size = 1
      for _, dimension in ipairs(spatial) do feature_size = feature_size * dimension end
      layers[i] = { output = layer.output, input_size = feature_size,
        units = feature_size, kind = "reshape" }
      output = layer.output
    elseif definition.type == "permute" then
      local perm = definition.perm
      if type(perm) ~= "table" or #perm ~= #spatial + 1 then
        error("permute layers require a full permutation including batch", 3)
      end
      local layer = tf.layers.permute(graph, output, perm,
        { name = options.name })
      local reordered = {}
      for index = 2, #perm do
        reordered[#reordered + 1] = spatial[perm[index]]
      end
      spatial = reordered
      feature_size = 1
      for _, dimension in ipairs(spatial) do feature_size = feature_size * dimension end
      layers[i] = { output = layer.output, input_size = feature_size,
        units = feature_size, kind = "permute" }
      output = layer.output
    elseif definition.type == "upsampling2d" then
      if #spatial ~= 3 then
        error("upsampling2d layers require an NHWC input", 3)
      end
      local scale_h = definition.scale or 2
      local scale_w = definition.scale or 2
      if type(definition.scale) == "table" then
        scale_h, scale_w = definition.scale[1], definition.scale[2]
      end
      local layer = tf.layers.upsampling2d(graph, output,
        { scale_h, scale_w }, { input_shape = spatial, name = options.name })
      spatial = { math.floor(spatial[1] * scale_h),
        math.floor(spatial[2] * scale_w), spatial[3] }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[3], kind = "upsampling2d" }
      output = layer.output
    elseif definition.type == "upsampling3d" then
      if #spatial ~= 4 then
        error("upsampling3d layers require an NDHWC input", 3)
      end
      local scale_d, scale_h, scale_w = definition.scale or 2,
        definition.scale or 2, definition.scale or 2
      if type(definition.scale) == "table" then
        scale_d, scale_h, scale_w = definition.scale[1], definition.scale[2],
          definition.scale[3]
      end
      local layer = tf.layers.upsampling3d(graph, output,
        { scale_d, scale_h, scale_w }, { input_shape = spatial,
          name = options.name })
      spatial = { spatial[1] * scale_d, spatial[2] * scale_h,
        spatial[3] * scale_w, spatial[4] }
      feature_size = spatial[1] * spatial[2] * spatial[3] * spatial[4]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[4], kind = "upsampling3d" }
      output = layer.output
    elseif definition.type == "zero_padding2d" then
      if #spatial ~= 3 then
        error("zero_padding2d layers require an NHWC input", 3)
      end
      local padding = definition.padding
      local top, bottom, left, right
      if type(padding) == "number" then
        top, bottom, left, right = padding, padding, padding, padding
      elseif type(padding) == "table" then
        top, bottom, left, right = padding[1], padding[2], padding[3], padding[4]
      end
      if not top or not bottom or not left or not right then
        error("zero_padding2d requires padding", 3)
      end
      local layer = tf.layers.zero_padding2d(graph, output,
        { top, bottom, left, right }, { name = options.name })
      spatial = { spatial[1] + top + bottom, spatial[2] + left + right,
        spatial[3] }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[3], kind = "zero_padding2d" }
      output = layer.output
    elseif definition.type == "depthwise_conv2d" then
      if #spatial ~= 3 then
        error("depthwise_conv2d layers require an NHWC input", 3)
      end
      local multiplier = definition.multiplier or 1
      local kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_h, kernel_w = definition.kernel_size[1],
          definition.kernel_size[2]
      end
      local stride_h, stride_w = definition.stride or 1,
        definition.stride or 1
      if type(definition.stride) == "table" then
        stride_h, stride_w = definition.stride[1], definition.stride[2]
      end
      local dilation_h, dilation_w = 1, 1
      if type(definition.dilation) == "table" then
        dilation_h, dilation_w = definition.dilation[1], definition.dilation[2]
      elseif definition.dilation ~= nil then
        dilation_h, dilation_w = definition.dilation, definition.dilation
      end
      local padding = string.upper(options.padding or definition.padding or
        "SAME")
      local layer = tf.layers.depthwise_conv2d(graph, output, multiplier,
        { kernel_h, kernel_w }, {
          in_channels = spatial[3], stride = { stride_h, stride_w },
          padding = padding, dilation = { dilation_h, dilation_w },
          use_bias = options.use_bias, activation = options.activation,
          dtype = options.dtype, name = options.name,
        })
      local function output_dim(size, kernel, stride, dilation)
        local effective = (kernel - 1) * dilation + 1
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - effective) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_h, stride_h, dilation_h),
        output_dim(spatial[2], kernel_w, stride_w, dilation_w),
        spatial[3] * multiplier }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[3], kind = "depthwise_conv2d",
        kernel_size = { kernel_h, kernel_w }, multiplier = multiplier }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "global_max_pool1d" then
      if #spatial ~= 2 then
        error("global_max_pool1d layers require { steps, channels }", 3)
      end
      local layer = tf.layers.global_max_pool1d(graph, output,
        { name = options.name })
      spatial = { spatial[2] }
      feature_size = spatial[1]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[1], kind = "global_max_pool1d" }
      output = layer.output
    elseif definition.type == "batchnorm" or
        definition.type == "batch_normalization" then
      local axes, channels
      if #spatial == 3 then
        axes = { 0, 1, 2 }
        channels = spatial[3]
      elseif #spatial == 2 then
        axes = { 0, 1 }
        channels = spatial[2]
      elseif #spatial == 1 then
        axes = { 0 }
        channels = spatial[1]
      else
        error("batchnorm requires a 2-D or NHWC input", 3)
      end
      local layer = tf.layers.batch_normalization(graph, output, channels, {
        training = training, axes = axes, name = options.name,
        epsilon = options.epsilon, momentum = options.momentum,
        dtype = options.dtype,
      })
      layers[i] = { output = layer.output, input_size = feature_size,
        units = feature_size, kind = "batchnorm" }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      for _, update in ipairs(layer.updates or {}) do
        batchnorm_updates[#batchnorm_updates + 1] = update
      end
      batchnorm_state[#batchnorm_state + 1] = layer.moving_mean
      batchnorm_state[#batchnorm_state + 1] = layer.moving_variance
      output = layer.output
    elseif definition.type == "conv1d" then
      if #spatial ~= 2 then
        error("conv1d layers require input_shape = { steps, channels }", 3)
      end
      local kernel = definition.kernel_size
      local stride = definition.stride or 1
      local dilation = definition.dilation or 1
      local padding = string.upper(options.padding or definition.padding or "SAME")
      local layer = tf.layers.conv1d(graph, output, definition.filters,
        kernel, {
          in_channels = spatial[2], stride = stride, padding = padding,
          dilation = dilation, use_bias = options.use_bias,
          activation = options.activation, dtype = options.dtype,
          name = options.name,
        })
      local effective = (kernel - 1) * dilation + 1
      local steps
      if padding == "SAME" then
        steps = math.ceil(spatial[1] / stride)
      else
        steps = math.floor((spatial[1] - effective) / stride) + 1
      end
      spatial = { steps, definition.filters }
      feature_size = steps * definition.filters
      layers[i] = { output = layer.output, input_size = feature_size,
        units = definition.filters, kind = "conv1d",
        filters = definition.filters, kernel_size = kernel }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "conv2d" then
      if #spatial ~= 3 then
        error("conv2d layers require input_shape = { height, width, channels }", 3)
      end
      local kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_h, kernel_w = definition.kernel_size[1], definition.kernel_size[2]
      end
      local stride_h, stride_w = definition.stride or 1, definition.stride or 1
      if type(definition.stride) == "table" then
        stride_h, stride_w = definition.stride[1], definition.stride[2]
      end
      local dilation_h, dilation_w = 1, 1
      if type(definition.dilation) == "table" then
        dilation_h, dilation_w = definition.dilation[1], definition.dilation[2]
      elseif definition.dilation ~= nil then
        dilation_h, dilation_w = definition.dilation, definition.dilation
      end
      local padding = string.upper(options.padding or definition.padding or "SAME")
      local conv_options = {
        in_channels = spatial[3], stride = { stride_h, stride_w },
        padding = padding, dilation = { dilation_h, dilation_w },
        use_bias = options.use_bias, activation = options.activation,
        dtype = options.dtype, name = options.name,
      }
      local layer = tf.layers.conv2d(graph, output, definition.filters,
        { kernel_h, kernel_w }, conv_options)
      local function output_dim(size, kernel, stride, dilation)
        local effective = (kernel - 1) * dilation + 1
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - effective) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_h, stride_h, dilation_h),
        output_dim(spatial[2], kernel_w, stride_w, dilation_w),
        definition.filters }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = definition.filters, kind = "conv2d",
        filters = definition.filters, kernel_size = { kernel_h, kernel_w } }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "conv2d_transpose" then
      if #spatial ~= 3 then
        error("conv2d_transpose layers require input_shape = { height, width, channels }",
          3)
      end
      local kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_h, kernel_w = definition.kernel_size[1], definition.kernel_size[2]
      end
      local stride_h, stride_w = definition.stride or 1,
        definition.stride or 1
      if type(definition.stride) == "table" then
        stride_h, stride_w = definition.stride[1], definition.stride[2]
      end
      local dilation_h, dilation_w = 1, 1
      if type(definition.dilation) == "table" then
        dilation_h, dilation_w = definition.dilation[1], definition.dilation[2]
      elseif definition.dilation ~= nil then
        dilation_h, dilation_w = definition.dilation, definition.dilation
      end
      local padding = string.upper(options.padding or definition.padding or
        "SAME")
      local data_format = string.upper(options.data_format or
        definition.data_format or "NHWC")
      if data_format ~= "NHWC" then
        error("conv2d_transpose Sequential layers require NHWC", 3)
      end
      local configured_shape = definition.output_shape or options.output_shape
      local out_h, out_w
      if configured_shape ~= nil then
        if type(configured_shape) ~= "table" or
            (#configured_shape ~= 3 and #configured_shape ~= 4) then
          error("conv2d_transpose requires a 3-D or 4-D output_shape", 3)
        end
        if #configured_shape == 4 then
          out_h, out_w = configured_shape[2], configured_shape[3]
        else
          out_h, out_w = configured_shape[1], configured_shape[2]
        end
      else
        local effective_h = (kernel_h - 1) * dilation_h + 1
        local effective_w = (kernel_w - 1) * dilation_w + 1
        local function output_dim(size, stride, effective)
          if padding == "SAME" then return size * stride end
          return (size - 1) * stride + effective
        end
        out_h = output_dim(spatial[1], stride_h, effective_h)
        out_w = output_dim(spatial[2], stride_w, effective_w)
      end
      local layer = tf.layers.conv2d_transpose(graph, output,
        definition.filters, { kernel_h, kernel_w }, {
          in_channels = spatial[3], stride = { stride_h, stride_w },
          padding = padding, dilation = { dilation_h, dilation_w },
          output_shape = { out_h, out_w, definition.filters },
          data_format = data_format, use_bias = options.use_bias,
          activation = options.activation, dtype = options.dtype,
          name = options.name,
        })
      spatial = { out_h, out_w, definition.filters }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = definition.filters, kind = "conv2d_transpose",
        filters = definition.filters, kernel_size = { kernel_h, kernel_w },
        stride = { stride_h, stride_w }, padding = padding }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "conv3d" then
      if #spatial ~= 4 then
        error("conv3d layers require an NDHWC input", 3)
      end
      local kernel_d, kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size, definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_d, kernel_h, kernel_w = definition.kernel_size[1],
          definition.kernel_size[2], definition.kernel_size[3]
      end
      local stride_d, stride_h, stride_w = definition.stride or 1,
        definition.stride or 1, definition.stride or 1
      if type(definition.stride) == "table" then
        stride_d, stride_h, stride_w = definition.stride[1],
          definition.stride[2], definition.stride[3]
      end
      local dilation_d, dilation_h, dilation_w = 1, 1, 1
      if type(definition.dilation) == "table" then
        dilation_d, dilation_h, dilation_w = definition.dilation[1],
          definition.dilation[2], definition.dilation[3]
      end
      local padding = string.upper(options.padding or definition.padding or
        "SAME")
      local layer = tf.layers.conv3d(graph, output, definition.filters,
        { kernel_d, kernel_h, kernel_w }, {
          in_channels = spatial[4], input_shape = spatial,
          stride = { stride_d, stride_h, stride_w },
          padding = padding, dilation = { dilation_d, dilation_h, dilation_w },
          use_bias = options.use_bias, activation = options.activation,
          dtype = options.dtype, name = options.name,
        })
      local function output_dim(size, kernel, stride, dilation)
        local effective = (kernel - 1) * dilation + 1
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - effective) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_d, stride_d, dilation_d),
        output_dim(spatial[2], kernel_h, stride_h, dilation_h),
        output_dim(spatial[3], kernel_w, stride_w, dilation_w),
        definition.filters }
      feature_size = spatial[1] * spatial[2] * spatial[3] * spatial[4]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = definition.filters, kind = "conv3d",
        filters = definition.filters,
        kernel_size = { kernel_d, kernel_h, kernel_w },
        stride = { stride_d, stride_h, stride_w }, padding = padding }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "max_pool3d" or definition.type == "avg_pool3d" then
      if #spatial ~= 4 then
        error(definition.type .. " layers require an NDHWC input", 3)
      end
      local kernel_d, kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size, definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_d, kernel_h, kernel_w = definition.kernel_size[1],
          definition.kernel_size[2], definition.kernel_size[3]
      end
      local stride_d, stride_h, stride_w = definition.stride or kernel_d,
        definition.stride or kernel_h, definition.stride or kernel_w
      if type(definition.stride) == "table" then
        stride_d, stride_h, stride_w = definition.stride[1],
          definition.stride[2], definition.stride[3]
      end
      local padding = string.upper(options.padding or definition.padding or
        "VALID")
      local layer
      if definition.type == "max_pool3d" then
        layer = tf.layers.max_pool3d(graph, output,
          { kernel_d, kernel_h, kernel_w }, { stride = { stride_d, stride_h,
            stride_w }, padding = padding, name = options.name })
      else
        layer = tf.layers.avg_pool3d(graph, output,
          { kernel_d, kernel_h, kernel_w }, { stride = { stride_d, stride_h,
            stride_w }, padding = padding, name = options.name })
      end
      local function output_dim(size, kernel, stride)
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - kernel) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_d, stride_d),
        output_dim(spatial[2], kernel_h, stride_h),
        output_dim(spatial[3], kernel_w, stride_w), spatial[4] }
      feature_size = spatial[1] * spatial[2] * spatial[3] * spatial[4]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[4], kind = definition.type,
        kernel_size = { kernel_d, kernel_h, kernel_w } }
      output = layer.output
    elseif definition.type == "global_avg_pool3d" or
        definition.type == "global_max_pool3d" then
      if #spatial ~= 4 then
        error(definition.type .. " layers require an NDHWC input", 3)
      end
      local layer
      if definition.type == "global_avg_pool3d" then
        layer = tf.layers.global_avg_pool3d(graph, output,
          { name = options.name })
      else
        layer = tf.layers.global_max_pool3d(graph, output,
          { name = options.name })
      end
      spatial = { spatial[4] }
      feature_size = spatial[1]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[1], kind = definition.type }
      output = layer.output
    elseif definition.type == "max_pool2d" then
      if #spatial ~= 3 then
        error("max_pool2d layers require an NHWC input", 3)
      end
      local kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_h, kernel_w = definition.kernel_size[1], definition.kernel_size[2]
      end
      local stride_h, stride_w = definition.stride or kernel_h,
        definition.stride or kernel_w
      if type(definition.stride) == "table" then
        stride_h, stride_w = definition.stride[1], definition.stride[2]
      end
      local padding = string.upper(options.padding or definition.padding or
        "VALID")
      local layer = tf.layers.max_pool2d(graph, output,
        { kernel_h, kernel_w }, { stride = { stride_h, stride_w },
          padding = padding, name = options.name })
      local function output_dim(size, kernel, stride)
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - kernel) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_h, stride_h),
        output_dim(spatial[2], kernel_w, stride_w), spatial[3] }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[3], kind = "max_pool2d",
        kernel_size = { kernel_h, kernel_w } }
      output = layer.output
    elseif definition.type == "avg_pool2d" then
      if #spatial ~= 3 then
        error("avg_pool2d layers require an NHWC input", 3)
      end
      local kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_h, kernel_w = definition.kernel_size[1], definition.kernel_size[2]
      end
      local stride_h, stride_w = definition.stride or kernel_h,
        definition.stride or kernel_w
      if type(definition.stride) == "table" then
        stride_h, stride_w = definition.stride[1], definition.stride[2]
      end
      local padding = string.upper(options.padding or definition.padding or
        "VALID")
      local layer = tf.layers.avg_pool2d(graph, output,
        { kernel_h, kernel_w }, { stride = { stride_h, stride_w },
          padding = padding, name = options.name })
      local function output_dim(size, kernel, stride)
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - kernel) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_h, stride_h),
        output_dim(spatial[2], kernel_w, stride_w), spatial[3] }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[3], kind = "avg_pool2d",
        kernel_size = { kernel_h, kernel_w } }
      output = layer.output
    elseif definition.type == "max_pool1d" or definition.type == "avg_pool1d" then
      if #spatial ~= 2 then
        error(definition.type .. " layers require { steps, channels }", 3)
      end
      local kernel = definition.kernel_size or 2
      local stride = definition.stride or kernel
      local padding = string.upper(options.padding or definition.padding or
        "VALID")
      local function output_dim(size)
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - kernel) / stride) + 1
      end
      local layer
      if definition.type == "max_pool1d" then
        layer = tf.layers.max_pool1d(graph, output, kernel, {
          stride = stride, padding = padding, name = options.name,
        })
      else
        layer = tf.layers.avg_pool1d(graph, output, kernel, {
          stride = stride, padding = padding, name = options.name,
        })
      end
      spatial = { output_dim(spatial[1]), spatial[2] }
      feature_size = spatial[1] * spatial[2]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[2], kind = definition.type, kernel_size = kernel }
      output = layer.output
    elseif definition.type == "global_avg_pool1d" then
      if #spatial ~= 2 then
        error("global_avg_pool1d layers require { steps, channels }", 3)
      end
      local layer = tf.layers.global_avg_pool1d(graph, output,
        { name = options.name })
      spatial = { spatial[2] }
      feature_size = spatial[1]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[1], kind = "global_avg_pool1d" }
      output = layer.output
    elseif definition.type == "separable_conv2d" then
      if #spatial ~= 3 then
        error("separable_conv2d layers require an NHWC input", 3)
      end
      local multiplier = definition.depth_multiplier or 1
      local kernel_h, kernel_w = definition.kernel_size,
        definition.kernel_size
      if type(definition.kernel_size) == "table" then
        kernel_h, kernel_w = definition.kernel_size[1],
          definition.kernel_size[2]
      end
      local stride_h, stride_w = definition.stride or 1,
        definition.stride or 1
      if type(definition.stride) == "table" then
        stride_h, stride_w = definition.stride[1], definition.stride[2]
      end
      local dilation_h, dilation_w = 1, 1
      if type(definition.dilation) == "table" then
        dilation_h, dilation_w = definition.dilation[1], definition.dilation[2]
      end
      local padding = string.upper(options.padding or definition.padding or
        "SAME")
      local layer = tf.layers.separable_conv2d(graph, output,
        definition.filters, { kernel_h, kernel_w }, {
          in_channels = spatial[3], depth_multiplier = multiplier,
          stride = { stride_h, stride_w }, padding = padding,
          dilation = { dilation_h, dilation_w }, use_bias = options.use_bias,
          activation = options.activation, dtype = options.dtype,
          name = options.name,
        })
      local function output_dim(size, kernel, stride, dilation)
        local effective = (kernel - 1) * dilation + 1
        if padding == "SAME" then return math.ceil(size / stride) end
        return math.floor((size - effective) / stride) + 1
      end
      spatial = { output_dim(spatial[1], kernel_h, stride_h, dilation_h),
        output_dim(spatial[2], kernel_w, stride_w, dilation_w),
        definition.filters }
      feature_size = spatial[1] * spatial[2] * spatial[3]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = definition.filters, kind = "separable_conv2d",
        filters = definition.filters, kernel_size = { kernel_h, kernel_w },
        depth_multiplier = multiplier }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "layer_normalization" then
      local normalized = definition.normalized_shape or definition.shape
      local layer = tf.layers.layer_normalization(graph, output, {
        normalized_shape = normalized, epsilon = definition.epsilon,
        dtype = options.dtype, name = options.name,
      })
      layers[i] = { output = layer.output, input_size = feature_size,
        units = feature_size, kind = "layer_normalization" }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
    elseif definition.type == "global_avg_pool2d" then
      if #spatial ~= 3 then
        error("global_avg_pool2d layers require an NHWC input", 3)
      end
      local layer = tf.layers.global_avg_pool2d(graph, output,
        { name = options.name })
      spatial = { spatial[3] }
      feature_size = spatial[1]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[1], kind = "global_avg_pool2d" }
      output = layer.output
    elseif definition.type == "global_max_pool2d" then
      if #spatial ~= 3 then
        error("global_max_pool2d layers require an NHWC input", 3)
      end
      local layer = tf.layers.global_max_pool2d(graph, output,
        { name = options.name })
      spatial = { spatial[3] }
      feature_size = spatial[1]
      layers[i] = { output = layer.output, input_size = feature_size,
        units = spatial[1], kind = "global_max_pool2d" }
      output = layer.output
    elseif definition.type == "activation" then
      local layer = tf.layers.activation(graph, output,
        definition.activation or options.activation, {
          name = options.name, dtype = options.dtype,
        })
      layers[i] = { output = layer.output, input_size = feature_size,
        units = feature_size, kind = "activation" }
      output = layer.output
    elseif definition.type == "dropout" then
      local layer = tf.layers.dropout(graph, output,
        definition.rate or options.rate or 0.5, {
          training = training, seed = options.seed, seed2 = options.seed2,
          name = options.name, dtype = options.dtype,
        })
      layers[i] = { output = layer.output, input_size = feature_size,
        units = feature_size, kind = "dropout" }
      output = layer.output
    elseif definition.type == "embedding" then
      local input_dim = definition.input_dim or options.input_dim
      local output_dim = definition.output_dim or options.output_dim
      if type(input_dim) ~= "number" or type(output_dim) ~= "number" then
        error("embedding layers require input_dim and output_dim", 3)
      end
      options.indices_dtype = self._input_dtype or "int32"
      local layer = tf.layers.embedding(graph, output, input_dim, output_dim,
        options)
      local total = feature_size
      if i == 1 then
        total = 1
        for _, dimension in ipairs(self._input_shape) do
          total = total * dimension
        end
      end
      layers[i] = { output = layer.output, input_size = total,
        units = total * output_dim, kind = "embedding",
        input_dim = input_dim, output_dim = output_dim }
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
      feature_size = total * output_dim
      spatial = { feature_size }
    elseif definition.type == "flatten" then
      local total = feature_size
      if i == 1 then
        total = 1
        for _, dimension in ipairs(self._input_shape) do
          total = total * dimension
        end
      end
      local layer = tf.layers.flatten(graph, output, total, options)
      layers[i] = { output = layer.output, input_size = total,
        units = total, kind = "flatten" }
      output = layer.output
      feature_size = total
      spatial = { total }
    else
      options.input_size = options.input_size or feature_size
      local layer = tf.layers.dense(graph, output, definition.units, options)
      layers[i] = layer
      layers[i].kind = "dense"
      for _, variable in ipairs(layer.variables) do
        variables[#variables + 1] = variable
      end
      add_initializers(initializers, layer.initializers)
      output = layer.output
      feature_size = definition.units
      spatial = { definition.units }
    end
  end
  local units = feature_size
  local loss_spec = self._compiled.loss
  local sparse = loss_spec == "sparse_softmax_cross_entropy" or
    loss_spec == "sparse_ce" or
    loss_spec == "sparse_categorical_cross_entropy"
  local target = tf.placeholder(graph, sparse and "int32" or "float32",
    sparse and { -1 } or { -1, units }, "target")
  local sample_weight = tf.placeholder(graph, "float32", { -1 },
    "sample_weight")

  local loss
  local function weighted_mean(per_example)
    local weighted = tf.mul(graph, per_example, sample_weight,
      "sample_weighted_loss", "float32")
    return tf.reduce_mean(graph, weighted, { 0 }, "sample_weighted_mean",
      "float32")
  end
  if type(loss_spec) == "function" then
    loss = loss_spec(graph, output, target)
  elseif loss_spec == "mse" or loss_spec == "mean_squared_error" then
    loss = weighted_mean(tf.losses.mean_squared_error(graph, output, target,
      { axes = { 1 } }))
  elseif loss_spec == "softmax_cross_entropy" or loss_spec == "cce" then
    local options = { per_example = true }
    if self._compiled.class_weight ~= nil then
      options.class_weights = self._compiled.class_weight
    end
    loss = weighted_mean(tf.losses.softmax_cross_entropy(graph, output, target,
      options))
  elseif loss_spec == "huber" then
    loss = weighted_mean(tf.losses.huber(graph, output, target,
      { axes = { 1 }, delta = self._compiled.huber_delta }))
  elseif loss_spec == "hinge" then
    loss = weighted_mean(tf.losses.hinge(graph, output, target,
      { axes = { 1 }, margin = self._compiled.hinge_margin }))
  elseif loss_spec == "categorical_hinge" then
    loss = weighted_mean(tf.losses.categorical_hinge(graph, output, target,
      { per_example = true, margin = self._compiled.hinge_margin }))
  elseif loss_spec == "mae" or loss_spec == "mean_absolute_error" then
    loss = weighted_mean(tf.losses.mean_absolute_error(graph, output, target,
      { axes = { 1 } }))
  elseif loss_spec == "binary_cross_entropy" or loss_spec == "bce" then
    loss = weighted_mean(tf.losses.binary_cross_entropy(graph, output, target,
      { axes = { 1 } }))
  elseif sparse then
    local one_hot = tf.one_hot(graph, target, units, { name = "target_one_hot" })
    local smoothing = self._compiled.label_smoothing or 0
    if smoothing > 0 then
      if smoothing >= 1 then
        error("label_smoothing must be in [0, 1)", 3)
      end
      local smooth = tf.constant(graph, smoothing / units,
        "label_smoothing_value", "float32")
      local kept = tf.constant(graph, 1 - smoothing,
        "label_smoothing_keep", "float32")
      one_hot = tf.add(graph, tf.mul(graph, one_hot, kept,
        "label_smoothing_scale", "float32"), smooth,
        "label_smoothing_labels", "float32")
    end
    local ce = graph:new_operation("SoftmaxCrossEntropyWithLogits",
      "sparse_loss")
    ce:add_input(output)
    ce:add_input(one_hot)
    ce:set_type("T", "float32")
    local per_example = ce:finish()
    local weights = sample_weight
    local class_weight = self._compiled.class_weight
    if class_weight ~= nil then
      local class_weights = {}
      for i = 0, units - 1 do
        class_weights[#class_weights + 1] = class_weight[i] or 1
      end
      local axis = tf.constant(graph, 0, "class_axis", "int32")
      local gather = graph:new_operation("GatherV2", "class_sample_weights")
      gather:add_input(tf.constant(graph, class_weights, "class_weights",
        "float32"))
      gather:add_input(target)
      gather:add_input(axis)
      gather:set_type("Tparams", "float32")
      gather:set_type("Tindices", "int32")
      weights = tf.mul(graph, gather:finish(), sample_weight,
        "class_and_sample_weights", "float32")
    end
    local weighted = tf.mul(graph, per_example, weights,
      "weighted_sparse_loss", "float32")
    loss = tf.reduce_mean(graph, weighted, { 0 }, "sparse_mean", "float32")
  else
    error("unsupported loss '" .. tostring(loss_spec) .. "'", 3)
  end

  local metric_outputs, metric_names = {}, {}
  for i, name in ipairs(self._compiled.metrics or {}) do
    if name == "accuracy" then
      local predictions = tf.argmax(graph, output, 1, "metric/prediction",
        "float32", "int64")
      local labels, dtype
      if sparse then
        predictions = tf.cast(graph, predictions, "int64", "int32",
          "metric/prediction_i32")
        labels, dtype = target, "int32"
      else
        labels = tf.argmax(graph, target, 1, "metric/label", "float32",
          "int64")
        dtype = "int64"
      end
      metric_outputs[i] = tf.metrics.accuracy(graph, predictions, labels,
        { dtype = dtype, name = "metric/accuracy" })
      metric_names[i] = "accuracy"
    elseif name:match("^top_(%d+)_accuracy$") then
      local k = tonumber(name:match("^top_(%d+)_accuracy$"))
      if k < 1 or k > units then
        error("top-k metric k must be between 1 and the number of units", 3)
      end
      local top = graph:new_operation("TopKV2", "metric/topk")
      top:add_input(output)
      top:add_input(tf.constant(graph, k, "metric/topk_k", "int32"))
      top:set_type("T", "float32")
      top:set_bool("sorted", true)
      local top_output = top:finish()
      local indices = { oper = top_output.oper, index = 1,
        name = "metric/topk_indices" }
      local labels
      if sparse then
        labels = target
      else
        labels = tf.cast(graph, tf.argmax(graph, target, 1,
          "metric/topk_label", "float32", "int64"), "int64", "int32",
          "metric/topk_label_i32")
      end
      local expanded = graph:new_operation("ExpandDims",
        "metric/topk_label_axis")
      expanded:add_input(labels)
      expanded:add_input(tf.constant(graph, 1, "metric/topk_axis", "int32"))
      expanded:set_type("T", "int32")
      expanded:set_type("Tdim", "int32")
      local label_matrix = expanded:finish()
      local equal = graph:new_operation("Equal", "metric/topk_equal")
      equal:add_input(label_matrix)
      equal:add_input(indices)
      equal:set_type("T", "int32")
      local matches = equal:finish()
      local any = graph:new_operation("Any", "metric/topk_any")
      any:add_input(matches)
      any:add_input(tf.constant(graph, 1, "metric/topk_reduce_axis",
        "int32"))
      any:set_type("Tidx", "int32")
      any:set_bool("keep_dims", false)
      local hit = any:finish()
      local numeric = tf.cast(graph, hit, "bool", "float32",
        "metric/topk_float")
      metric_outputs[i] = tf.reduce_mean(graph, numeric, { 0 },
        "metric/topk_accuracy", "float32")
      metric_names[i] = name
    elseif name == "binary_accuracy" then
      local probabilities = tf.nn.sigmoid(graph, output,
        "metric/binary_sigmoid")
      metric_outputs[i] = tf.metrics.binary_accuracy(graph, probabilities,
        target, { axes = { 0, 1 }, name = "metric/binary_accuracy" })
      metric_names[i] = "binary_accuracy"
    elseif name == "precision" or name == "recall" or name == "f1" then
      local probabilities = tf.nn.sigmoid(graph, output,
        "metric/" .. name .. "_sigmoid")
      local fn = tf.metrics[name]
      metric_outputs[i] = fn(graph, probabilities, target, {
        axes = { 0, 1 }, name = "metric/" .. name,
      })
      metric_names[i] = name
    elseif name == "auc" then
      local probabilities = tf.nn.sigmoid(graph, output,
        "metric/auc_sigmoid")
      metric_outputs[i] = tf.metrics.auc(graph, probabilities, target,
        { name = "metric/auc" })
      metric_names[i] = name
    elseif name == "macro_precision" or name == "macro_recall" or
        name == "macro_f1" then
      local class_predictions = tf.argmax(graph, output, 1,
        "metric/" .. name .. "_prediction", "float32", "int64")
      local class_labels
      if sparse then
        class_labels = target
      else
        class_labels = tf.cast(graph, tf.argmax(graph, target, 1,
          "metric/" .. name .. "_label", "float32", "int64"), "int64", "int32",
          "metric/" .. name .. "_label_i32")
      end
      local precision, recall, f1 = tf.metrics.multiclass_prf(graph,
        class_predictions, class_labels, units,
        { name = "metric/" .. name })
      if name == "macro_precision" then metric_outputs[i] = precision
      elseif name == "macro_recall" then metric_outputs[i] = recall
      else metric_outputs[i] = f1 end
      metric_names[i] = name
    else
      error("unsupported metric '" .. tostring(name) .. "'", 3)
    end
  end

  local optimizer = self._compiled.optimizer
  if type(optimizer) == "string" then optimizer = { type = optimizer } end
  optimizer = copy_table(optimizer)
  local accumulation_steps = self._compiled.gradient_accumulation_steps or 1
  if type(accumulation_steps) ~= "number" or accumulation_steps % 1 ~= 0 or
      accumulation_steps < 1 then
    error("gradient_accumulation_steps must be a positive integer", 3)
  end
  local accumulate_updates, reset_updates, accumulate_state = nil, nil, nil
  if accumulation_steps > 1 then
    local refs = {}
    for index, variable in ipairs(variables) do
      refs[index] = variable.ref or variable
    end
    local base_gradients = tf.gradients(graph, { loss }, refs)
    if #base_gradients ~= #variables then
      error("gradient accumulation could not build gradients for every variable", 3)
    end
    local averaged = {}
    local accumulators = {}
    accumulate_updates, reset_updates = {}, {}
    for index, variable in ipairs(variables) do
      local dtype = variable.dtype or "float32"
      local shape = variable.shape or {}
      local accumulator = tf.variable(graph, zero_table(shape),
        "gradient_accumulator_" .. index, { dtype = dtype })
      accumulators[#accumulators + 1] = accumulator
      local add = graph:new_operation("AssignAdd",
        "gradient_accumulator/" .. index .. "/add")
      add:add_input(accumulator.ref)
      add:add_input(base_gradients[index])
      add:set_type("T", dtype)
      add:set_bool("use_locking", false)
      accumulate_updates[#accumulate_updates + 1] = add:finish()
      local zero = tf.constant(graph, zero_table(shape),
        "gradient_accumulator/" .. index .. "/zero", dtype)
      local reset = graph:new_operation("Assign",
        "gradient_accumulator/" .. index .. "/reset")
      reset:add_input(accumulator.ref)
      reset:add_input(zero)
      reset:set_type("T", dtype)
      reset:set_bool("use_locking", false)
      reset_updates[#reset_updates + 1] = reset:finish()
      averaged[index] = tf.div(graph, accumulator.read,
        tf.constant(graph, accumulation_steps,
          "gradient_accumulator/" .. index .. "/scale", dtype),
        "gradient_accumulator/" .. index .. "/average", dtype)
    end
    accumulate_state = { initializers = {} }
    for _, accumulator in ipairs(accumulators) do
      accumulate_state.initializers[#accumulate_state.initializers + 1] =
        accumulator.initializer
    end
    optimizer.gradients = averaged
  end
  local optimizer_type = optimizer.type or "adam"
  local learning_rate_defaults = {
    adam = 0.001, adamw = 0.001, rmsprop = 0.001,
    centered_rmsprop = 0.001, adagrad = 0.01, adadelta = 1.0,
    ftrl = 0.001, proximal_adagrad = 0.001, momentum = 0.001,
    sgd = 0.01, gradient_descent = 0.01,
  }
  local learning_rate = optimizer.learning_rate or optimizer.lr or
    learning_rate_defaults[optimizer_type] or 0.001
  local schedule = type(learning_rate) == "function" and learning_rate or nil
  if schedule ~= nil then learning_rate = schedule(0) end
  local learning_rate_input = tf.placeholder(graph, "float32", { },
    "learning_rate")
  optimizer.learning_rate = learning_rate_input
  optimizer.lr = learning_rate_input
  local targets, state = {}, nil
  if optimizer_type ~= "none" then
  if optimizer_type == "adam" then
    local result = { tf.train.adam(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "adamw" then
    local result = { tf.train.adamw(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "sgd" or optimizer_type == "gradient_descent" then
    targets = tf.train.gradient_descent(graph, loss, variables,
      optimizer.learning_rate or optimizer.lr or 0.01, optimizer.name,
      optimizer)
  elseif optimizer_type == "rmsprop" then
    local result = { tf.train.rmsprop(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "centered_rmsprop" then
    local result = { tf.train.centered_rmsprop(graph, loss, variables,
      optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "adagrad" then
    local result = { tf.train.adagrad(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "adadelta" then
    local result = { tf.train.adadelta(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "ftrl" then
    local result = { tf.train.ftrl(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "proximal_adagrad" then
    local result = { tf.train.proximal_adagrad(graph, loss, variables,
      optimizer) }
    targets, state = result[1], result[3]
  elseif optimizer_type == "momentum" then
    local result = { tf.train.momentum(graph, loss, variables, optimizer) }
    targets, state = result[1], result[3]
  else
    error("unsupported optimizer '" .. tostring(optimizer_type) .. "'", 3)
  end
  end
  if type(state) == "table" then add_initializers(initializers, state.initializers) end
  if accumulate_state ~= nil and accumulate_state.initializers then
    for _, initializer in ipairs(accumulate_state.initializers) do
      initializers[#initializers + 1] = initializer
    end
  end

  local session = tf.Session.new(graph)
  session:run({}, {}, initializers)
  self._graph, self._session = graph, session
  self._input, self._target, self._loss, self._output = input, target, loss,
    output
  self._training = training
  self._sample_weight = sample_weight
  self._learning_rate = learning_rate_input
  self._initial_lr = learning_rate
  self._current_lr = learning_rate
  self._lr_schedule = schedule
  self._updates, self._variables, self._initializers = targets, variables,
    initializers
  self._accumulate_updates = accumulate_updates
  self._reset_updates = reset_updates
  self._accumulation_steps = accumulation_steps
  self._accumulation_step = 0
  self._optimizer_state = type(state) == "table" and state or nil
  self._layers_built = layers
  self._units = units
  self._sparse = sparse
  if units > 1 then
    self._class_output = tf.argmax(graph, output, 1, "prediction/class",
      "float32", "int64")
    self._proba_output = tf.nn.softmax(graph, output,
      "prediction/probabilities", "float32")
  else
    self._class_output = nil
    self._proba_output = nil
  end
  self._metric_names, self._metric_outputs = metric_names, metric_outputs
  self._batchnorm_updates = batchnorm_updates
  self._batchnorm_state = batchnorm_state
end

function Sequential:_accumulate_training_step(feeds)
  if self._accumulate_updates == nil then return end
  self._accumulation_step = (self._accumulation_step or 0) + 1
  if self._accumulation_step >= self._accumulation_steps then
    self._session:run(feeds, {}, self._updates)
    self._session:run(feeds, {}, self._reset_updates)
    self._accumulation_step = 0
  end
end

function Sequential:_flush_accumulation(feeds)
  if self._accumulate_updates == nil or (self._accumulation_step or 0) == 0 then
    return
  end
  self._session:run(feeds, {}, self._updates)
  self._session:run(feeds, {}, self._reset_updates)
  self._accumulation_step = 0
end

function Sequential:fit(x, y, options)
  if is_dataset(x) and options == nil and type(y) == "table" and
      (y.epochs ~= nil or y.batch_size ~= nil or y.callbacks ~= nil or
        y.validation_data ~= nil or y.shuffle ~= nil) then
    options, y = y, nil
  end
  options = options or {}
  if is_dataset(x) then
    local dataset_x, dataset_y, batch_size, shuffle, seed = x:data()
    x, y = dataset_x, y or dataset_y
    options.batch_size = options.batch_size or batch_size
    if options.shuffle == nil then options.shuffle = shuffle end
    if options.seed == nil then options.seed = seed end
  end
  local sample_weights = options.sample_weight
  if sample_weights ~= nil and #sample_weights ~= #x then
    error("sample_weight must have one value per sample", 2)
  end
  if self._session == nil then self._graph = nil end
  if options.validation_split ~= nil and options.validation_data == nil then
    local fraction = options.validation_split
    if type(fraction) ~= "number" or fraction <= 0 or fraction >= 1 then
      error("validation_split must be between 0 and 1", 2)
    end
    local cut = math.floor(#x * (1 - fraction))
    if cut < 1 or cut >= #x then
      error("validation_split produces an empty partition", 2)
    end
    local validation_x, validation_y = {}, {}
    for i = cut + 1, #x do
      validation_x[#validation_x + 1] = x[i]
      validation_y[#validation_y + 1] = y[i]
    end
    local train_x, train_y, train_weights = {}, {}, {}
    for i = 1, cut do
      train_x[#train_x + 1] = x[i]
      train_y[#train_y + 1] = y[i]
      if sample_weights ~= nil then
        train_weights[#train_weights + 1] = sample_weights[i]
      end
    end
    x, y = train_x, train_y
    if sample_weights ~= nil then sample_weights = train_weights end
    options.validation_data = { validation_x, validation_y }
  end
  self:_build()
  if #self._updates == 0 then
    error("model was compiled without an optimizer; fit is unavailable", 2)
  end
  x = normalize_rows(x, self._input_shape[#self._input_shape])
  y = self._sparse and normalize_labels(y) or normalize_rows(y, self._units)
  if #x == 0 then error("fit requires a non-empty dataset", 2) end
  if #x ~= #y then error("x and y must have the same batch size", 2) end
  if options.shuffle then
    if options.seed ~= nil then math.randomseed(options.seed) end
    local order = {}
    for i = 1, #x do order[i] = i end
    for i = #order, 2, -1 do
      local j = math.random(i)
      order[i], order[j] = order[j], order[i]
    end
    local shuffled_x, shuffled_y, shuffled_weights = {}, {}, {}
    for i, index in ipairs(order) do
      shuffled_x[i] = x[index]
      shuffled_y[i] = y[index]
      if sample_weights ~= nil then
        shuffled_weights[i] = sample_weights[index]
      end
    end
    x, y = shuffled_x, shuffled_y
    if sample_weights ~= nil then sample_weights = shuffled_weights end
  end
  local epochs = options.epochs or 1
  local batch_size = options.batch_size or #x
  local callbacks = options.callbacks or {}
  local validation = options.validation_data
  local history = { loss = {} }
  if validation ~= nil then
    history.val_loss = {}
    for _, name in ipairs(self._metric_names or {}) do
      history["val_" .. name] = {}
    end
  end
  for _, name in ipairs(self._metric_names or {}) do history[name] = {} end
  self._epoch = self._epoch or 0
  for _, callback in ipairs(callbacks) do
    if type(callback.on_train_begin) == "function" then
      callback.on_train_begin(history, self)
    end
  end
  for epoch = 1, epochs do
    if self._lr_schedule ~= nil then
      self._current_lr = self._lr_schedule(self._epoch or 0)
    end
    for _, callback in ipairs(callbacks) do
      if type(callback.on_epoch_begin) == "function" then
        callback.on_epoch_begin(history, epoch, self)
      end
    end
    local epoch_loss, batches = 0, 0
    local metric_sums = {}
    local last_feeds
    for first = 1, #x, batch_size do
      local last = math.min(first + batch_size - 1, #x)
      local batch_x = batch_slice(x, first, last)
      local batch_y = batch_slice(y, first, last)
      local fetch = { self._loss }
      for _, output in ipairs(self._metric_outputs or {}) do
        fetch[#fetch + 1] = output
      end
      local batch_weights = {}
      if sample_weights ~= nil then
        for i = first, last do batch_weights[#batch_weights + 1] = sample_weights[i] end
      else
        for _ = first, last do batch_weights[#batch_weights + 1] = 1 end
      end
      local feeds = { [self._input] = batch_x, [self._target] = batch_y,
        [self._sample_weight] = batch_weights }
      if self._training ~= nil then feeds[self._training] = true end
      feeds[self._learning_rate] = self._current_lr or self._initial_lr
      if #(self._batchnorm_updates or {}) > 0 then
        self._session:run(feeds, {}, self._batchnorm_updates)
      end
      last_feeds = feeds
      local targets = self._accumulate_updates or self._updates
      local values = self._session:run(feeds, fetch, targets)
      self:_accumulate_training_step(feeds)
      epoch_loss = epoch_loss + values[1]:totable()
      for i = 1, #(self._metric_outputs or {}) do
        metric_sums[i] = (metric_sums[i] or 0) + values[i + 1]:totable()
      end
      batches = batches + 1
    end
    self:_flush_accumulation(last_feeds)
    history.loss[#history.loss + 1] = epoch_loss / batches
    for i, name in ipairs(self._metric_names or {}) do
      history[name][#history[name] + 1] = metric_sums[i] / batches
    end
    if validation ~= nil then
      local val_loss, val_metrics
      if is_dataset(validation) then
        val_loss, val_metrics = self:evaluate(validation, nil,
          { batch_size = batch_size })
      else
        val_loss, val_metrics = self:evaluate(validation[1],
          validation[2], { batch_size = batch_size })
      end
      history.val_loss[#history.val_loss + 1] = val_loss
      for name, value in pairs(val_metrics or {}) do
        local target_history = history["val_" .. name]
        if target_history ~= nil then target_history[#target_history + 1] = value end
      end
    end
    for _, callback in ipairs(callbacks) do
      if type(callback.on_epoch_end) == "function" then
        callback.on_epoch_end(history, epoch, self)
      end
    end
    self._epoch = self._epoch + 1
    if history.stop_training then break end
  end
  for _, callback in ipairs(callbacks) do
    if type(callback.on_train_end) == "function" then
      callback.on_train_end(history, self)
    end
  end
  return history
end

function Sequential:fit_dataset(dataset, options)
  if is_tensor_dataset(dataset) then
    options = copy_table(options or {})
    local x, y, batch_size, shuffle, seed = dataset:tensor_data()
    options.batch_size = options.batch_size or batch_size
    if options.shuffle == nil then options.shuffle = shuffle end
    if options.seed == nil then options.seed = seed end
    return self:fit_tensor(x, y, options)
  end
  return self:fit(dataset, nil, options)
end

function Sequential:predict_proba(x)
  if self._units ~= nil and self._units <= 1 then
    error("predict_proba requires more than one output unit", 2)
  end
  if self._session == nil then self._graph = nil end
  self:_build()
  if is_dataset(x) then x = x:data() end
  x = normalize_rows(x, self._input_shape[#self._input_shape])
  if #x == 0 then error("predict_proba requires non-empty input", 2) end
  local feeds = { [self._input] = x }
  if self._training ~= nil then feeds[self._training] = false end
  return self._session:run(feeds, { self._proba_output })[1]
end

function Sequential:predict_classes(x)
  if self._units ~= nil and self._units <= 1 then
    error("predict_classes requires more than one output unit", 2)
  end
  if self._session == nil then self._graph = nil end
  self:_build()
  if is_dataset(x) then x = x:data() end
  x = normalize_rows(x, self._input_shape[#self._input_shape])
  if #x == 0 then error("predict_classes requires non-empty input", 2) end
  local feeds = { [self._input] = x }
  if self._training ~= nil then feeds[self._training] = false end
  return self._session:run(feeds, { self._class_output })[1]
end

function Sequential:evaluate_dataset(dataset, options)
  if is_tensor_dataset(dataset) then
    local x, y = dataset:tensor_data()
    return self:evaluate_tensor(x, y, options)
  end
  return self:evaluate(dataset, nil, options)
end

function Sequential:predict_tensor(x)
  local Tensor = require("tensorflow.tensor")
  if getmetatable(x) ~= Tensor then
    error("predict_tensor expects a Tensor", 2)
  end
  if self._session == nil then self._graph = nil end
  self:_build()
  local feeds = { [self._input] = x }
  if self._training ~= nil then feeds[self._training] = false end
  return self._session:run(feeds, { self._output })[1]
end

function Sequential:predict_dataset(dataset)
  if is_tensor_dataset(dataset) then
    return self:predict_tensor(dataset:tensor_data())
  end
  return self:predict(dataset)
end

function Sequential:predict(x)
  if is_dataset(x) then x = x:data() end
  if self._session == nil then self._graph = nil end
  self:_build()
  x = normalize_rows(x, self._input_shape[#self._input_shape])
  if #x == 0 then error("predict requires non-empty input", 2) end
  local feeds = { [self._input] = x }
  if self._training ~= nil then feeds[self._training] = false end
  return self._session:run(feeds, { self._output })[1]
end

local function tensor_batches(count, options)
  options = options or {}
  local batch_size = options.batch_size or count
  if type(batch_size) ~= "number" or batch_size % 1 ~= 0 or batch_size < 1 then
    error("fit_tensor batch_size must be a positive integer", 3)
  end
  batch_size = math.min(batch_size, count)
  local order = {}
  for index = 1, count do order[index] = index end
  if options.shuffle then
    math.randomseed(options.seed or os.time())
    for index = count, 2, -1 do
      local swap = math.random(index)
      order[index], order[swap] = order[swap], order[index]
    end
  end
  local batches = {}
  for first = 1, count, batch_size do
    local indices = {}
    for offset = 0, batch_size - 1 do
      if first + offset <= count then
        indices[#indices + 1] = order[first + offset]
      end
    end
    batches[#batches + 1] = indices
  end
  return batches
end

local function batch_rows(tensor, indices)
  if #indices == 1 and indices[1] == 1 then
    return tensor:slice(1, 1)
  end
  local sequential = true
  for position, index in ipairs(indices) do
    if index ~= position then sequential = false; break end
  end
  if sequential then return tensor:slice(1, #indices) end
  return tensor:take_rows(indices)
end

function Sequential:fit_tensor(x, y, options)
  options = options or {}
  local Tensor = require("tensorflow.tensor")
  if getmetatable(x) ~= Tensor or getmetatable(y) ~= Tensor then
    error("fit_tensor expects Tensor inputs", 2)
  end
  if self._session == nil then self._graph = nil end
  self:_build()
  if #self._updates == 0 then
    error("model was compiled without an optimizer; fit_tensor is unavailable", 2)
  end
  local count = x:shape()[1]
  if y:shape()[1] ~= count then
    error("fit_tensor input and target batch sizes differ", 2)
  end
  if count == 0 then error("fit_tensor requires at least one sample", 2) end
  local batches = tensor_batches(count, options)
  local callbacks = options.callbacks or {}
  local history = { loss = {} }
  for _, name in ipairs(self._metric_names or {}) do history[name] = {} end
  self._epoch = self._epoch or 0
  for _, callback in ipairs(callbacks) do
    if type(callback.on_train_begin) == "function" then
      callback.on_train_begin(history, self)
    end
  end
  for epoch = 1, options.epochs or 1 do
    if self._lr_schedule ~= nil then
      self._current_lr = self._lr_schedule(self._epoch)
    end
    for _, callback in ipairs(callbacks) do
      if type(callback.on_epoch_begin) == "function" then
        callback.on_epoch_begin(history, epoch, self)
      end
    end
    local epoch_loss, seen = 0, 0
    local metric_sums = {}
    for _, name in ipairs(self._metric_names or {}) do metric_sums[name] = 0 end
    for _, indices in ipairs(batches) do
      local xb = batch_rows(x, indices)
      local yb = batch_rows(y, indices)
      local ones = {}
      for index = 1, #indices do ones[index] = 1 end
      local sample_weight = require("tensorflow").tensor(ones)
      local feeds = {
        [self._input] = xb, [self._target] = yb,
        [self._sample_weight] = sample_weight,
      }
      if self._training ~= nil then feeds[self._training] = true end
      feeds[self._learning_rate] = self._current_lr or self._initial_lr
      if #(self._batchnorm_updates or {}) > 0 then
        self._session:run(feeds, {}, self._batchnorm_updates)
      end
      local fetch = { self._loss }
      for _, output in ipairs(self._metric_outputs or {}) do
        fetch[#fetch + 1] = output
      end
      last_feeds = feeds
      local targets = self._accumulate_updates or self._updates
      local values = self._session:run(feeds, fetch, targets)
      self:_accumulate_training_step(feeds)
      local loss = values[1]:totable()
      epoch_loss = epoch_loss + loss * #indices
      seen = seen + #indices
      for index, name in ipairs(self._metric_names or {}) do
        metric_sums[name] = metric_sums[name] + values[index + 1]:totable() * #indices
      end
      xb:destroy(); yb:destroy(); sample_weight:destroy()
    end
    self:_flush_accumulation(last_feeds)
    history.loss[#history.loss + 1] = epoch_loss / seen
    for _, name in ipairs(self._metric_names or {}) do
      history[name] = history[name] or {}
      history[name][#history[name] + 1] = metric_sums[name] / seen
    end
    for _, callback in ipairs(callbacks) do
      if type(callback.on_epoch_end) == "function" then
        callback.on_epoch_end(history, epoch, self)
      end
    end
    self._epoch = self._epoch + 1
    if history.stop_training then break end
  end
  for _, callback in ipairs(callbacks) do
    if type(callback.on_train_end) == "function" then
      callback.on_train_end(history, self)
    end
  end
  return history
end

function Sequential:evaluate_tensor(x, y, options)
  options = options or {}
  local Tensor = require("tensorflow.tensor")
  if getmetatable(x) ~= Tensor or getmetatable(y) ~= Tensor then
    error("evaluate_tensor expects Tensor inputs", 2)
  end
  if self._session == nil then self._graph = nil end
  self:_build()
  local count = x:shape()[1]
  if y:shape()[1] ~= count then
    error("evaluate_tensor input and target batch sizes differ", 2)
  end
  if count == 0 then error("evaluate_tensor requires at least one sample", 2) end
  local batches = tensor_batches(count, options)
  local epoch_loss, seen = 0, 0
  local metric_sums = {}
  for _, name in ipairs(self._metric_names or {}) do metric_sums[name] = 0 end
  for _, indices in ipairs(batches) do
    local xb = batch_rows(x, indices)
    local yb = batch_rows(y, indices)
    local ones = {}
    for index = 1, #indices do ones[index] = 1 end
    local sample_weight = require("tensorflow").tensor(ones)
    local fetch = { self._loss }
    for _, output in ipairs(self._metric_outputs or {}) do
      fetch[#fetch + 1] = output
    end
    local feeds = {
      [self._input] = xb, [self._target] = yb,
      [self._sample_weight] = sample_weight,
    }
    if self._training ~= nil then feeds[self._training] = false end
    local values = self._session:run(feeds, fetch)
    local batch = #indices
    epoch_loss = epoch_loss + values[1]:totable() * batch
    seen = seen + batch
    for index, name in ipairs(self._metric_names or {}) do
      metric_sums[name] = metric_sums[name] + values[index + 1]:totable() * batch
    end
    xb:destroy(); yb:destroy(); sample_weight:destroy()
  end
  local metrics = {}
  for _, name in ipairs(self._metric_names or {}) do
    metrics[name] = metric_sums[name] / seen
  end
  if next(metrics) == nil then return epoch_loss / seen end
  return epoch_loss / seen, metrics
end

function Sequential:evaluate(x, y, options)
  options = options or {}
  if is_dataset(x) then
    local dataset_x, dataset_y = x:data()
    x, y = dataset_x, y or dataset_y
  end
  if self._session == nil then self._graph = nil end
  self:_build()
  x = normalize_rows(x, self._input_shape[#self._input_shape])
  y = self._sparse and normalize_labels(y) or normalize_rows(y, self._units)
  local sample_weights = options.sample_weight
  if sample_weights ~= nil and #sample_weights ~= #x then
    error("sample_weight must have one value per sample", 2)
  end
  local batch_size = options.batch_size or #x
  local total, batches = 0, 0
  local metric_sums = {}
  for first = 1, #x, batch_size do
    local last = math.min(first + batch_size - 1, #x)
    local fetch = { self._loss }
    for _, output in ipairs(self._metric_outputs or {}) do
      fetch[#fetch + 1] = output
    end
    local batch_weights = {}
    if sample_weights ~= nil then
      for i = first, last do
        batch_weights[#batch_weights + 1] = sample_weights[i]
      end
    else
      for _ = first, last do batch_weights[#batch_weights + 1] = 1 end
    end
    local feeds = { [self._input] = batch_slice(x, first, last),
      [self._target] = batch_slice(y, first, last),
      [self._sample_weight] = batch_weights }
    if self._training ~= nil then feeds[self._training] = false end
    local values = self._session:run(feeds, fetch)
    total = total + values[1]:totable()
    for i = 1, #(self._metric_outputs or {}) do
      metric_sums[i] = (metric_sums[i] or 0) + values[i + 1]:totable()
    end
    batches = batches + 1
  end
  local metrics = {}
  for i, name in ipairs(self._metric_names or {}) do
    metrics[name] = metric_sums[i] / batches
  end
  return total / batches, metrics
end

function Sequential:export(path)
  if self._session == nil then self._graph = nil end
  self:_build()
  local file, err = io.open(path, "wb")
  if file == nil then error("cannot open GraphDef: " .. tostring(err), 2) end
  local ok, write_err = pcall(function()
    file:write(self._graph:graph_def())
  end)
  file:close()
  if not ok then error(write_err, 2) end
  return path
end

local function checkpoint_entries(variables)
  local entries = {}
  for _, variable in ipairs(variables) do
    entries[#entries + 1] = { name = variable.name, variable = variable }
  end
  return entries
end

function Sequential:_training_entries()
  local entries = checkpoint_entries(self._variables)
  local state = self._optimizer_state
  if state ~= nil and type(state.variables) == "table" then
    local optimizer_entries = checkpoint_entries(state.variables)
    for _, entry in ipairs(optimizer_entries) do
      entries[#entries + 1] = entry
    end
  end
  local batchnorm_entries = checkpoint_entries(self._batchnorm_state or {})
  for _, entry in ipairs(batchnorm_entries) do
    entries[#entries + 1] = entry
  end
  return entries
end

function Sequential:save_training(prefix)
  if self._session == nil then error("model has no session to save", 2) end
  local tf = require("tensorflow")
  self._session:run({}, {}, { tf.save_v2(self._graph, prefix,
    self:_training_entries()) })
  local meta, err = io.open(prefix .. ".state", "wb")
  if meta == nil then error("cannot write training state: " .. tostring(err), 2) end
  meta:write(string.format("epoch=%d\nlearning_rate=%.17g\n",
    self._epoch or 0, self._current_lr or self._initial_lr or 0))
  meta:close()
  return prefix
end

function Sequential:load_training(prefix)
  if self._session == nil then self._graph = nil end
  self:_build()
  local tf = require("tensorflow")
  self._session:run({}, {}, tf.restore_v2(self._graph, prefix,
    self:_training_entries()))
  local meta = io.open(prefix .. ".state", "rb")
  if meta ~= nil then
    local contents = meta:read("*a")
    meta:close()
    local epoch = contents:match("epoch=(%d+)")
    if epoch ~= nil then self._epoch = tonumber(epoch) end
    local learning_rate = contents:match("learning_rate=([%d.eE+%-]+)")
    if learning_rate ~= nil then self._current_lr = tonumber(learning_rate) end
  end
  return self
end

function Sequential:get_config()
  local layers = {}
  for index, definition in ipairs(self._layers) do
    layers[index] = Serialize.copy(definition)
  end
  return {
    input_shape = Serialize.copy(self._input_shape),
    input_dtype = self._input_dtype or "float32",
    layers = layers,
    compile = Serialize.copy(self._compiled or {}),
  }
end

function Sequential:save_config(path)
  local file, err = io.open(path, "wb")
  if file == nil then
    error("cannot write model configuration: " .. tostring(err), 2)
  end
  file:write(Serialize.encode(self:get_config()))
  file:close()
  return path
end

function Sequential.from_config(config)
  if type(config) ~= "table" or type(config.layers) ~= "table" then
    error("invalid model configuration", 3)
  end
  local model = Sequential.new({
    input_shape = Serialize.copy(config.input_shape),
    input_dtype = config.input_dtype,
  })
  for _, definition in ipairs(config.layers) do
    model:add(Serialize.copy(definition))
  end
  if config.compile ~= nil then model:compile(Serialize.copy(config.compile)) end
  return model
end

function Sequential.load_config(path)
  local file, err = io.open(path, "rb")
  if file == nil then
    error("cannot read model configuration: " .. tostring(err), 2)
  end
  local text = file:read("*a")
  file:close()
  return Sequential.from_config(Serialize.decode(text))
end

function Sequential:save(path)
  if self._session == nil then error("model has no session to save", 2) end
  local entries = {}
  for _, variable in ipairs(self._variables) do
    entries[#entries + 1] = { name = variable.name, variable = variable }
  end
  return require("tensorflow").save_checkpoint(self._session, path, entries)
end

function Sequential:save_bundle(directory, metadata)
  if self._session == nil then self:_build() end
  local entries = {}
  for _, variable in ipairs(self._variables) do
    entries[#entries + 1] = { name = variable.name, variable = variable }
  end
  metadata = metadata or {}
  metadata.inputs = metadata.inputs or { self._graph:output_spec(self._input) }
  metadata.outputs = metadata.outputs or { self._graph:output_spec(self._output) }
  return require("tensorflow").save_bundle(directory, self._graph, self._session,
    entries, metadata)
end

function Sequential:save_native(prefix)
  if self._session == nil then error("model has no session to save", 2) end
  local tf = require("tensorflow")
  local entries = {}
  for _, variable in ipairs(self._variables) do
    entries[#entries + 1] = { name = variable.name, variable = variable }
  end
  self._session:run({}, {}, { tf.save_v2(self._graph, prefix, entries) })
  return prefix
end

function Sequential:load_native(prefix)
  if self._session == nil then self._graph = nil end
  self:_build()
  local tf = require("tensorflow")
  local entries = {}
  for _, variable in ipairs(self._variables) do
    entries[#entries + 1] = { name = variable.name, variable = variable }
  end
  self._session:run({}, {}, tf.restore_v2(self._graph, prefix, entries))
  return self
end

function Sequential:load(path)
  if self._session == nil then self._graph = nil end
  self:_build()
  local entries = {}
  for _, variable in ipairs(self._variables) do
    entries[#entries + 1] = { name = variable.name, variable = variable }
  end
  local targets = require("tensorflow").load_checkpoint(self._graph, path,
    entries)
  self._session:run({}, {}, targets)
  return self
end

function Sequential:close()
  if self._session ~= nil then self._session:close() end
  self._session = nil
  self._graph = nil
end

function Sequential:get_weights()
  if self._session == nil then self._graph = nil end
  self:_build()
  local fetch = {}
  for i, variable in ipairs(self._variables) do fetch[i] = variable.read end
  return self._session:run({}, fetch)
end

function Sequential:set_weights(weights)
  if self._session == nil then self._graph = nil end
  self:_build()
  if type(weights) ~= "table" or #weights ~= #self._variables then
    error("set_weights expects one tensor per variable", 2)
  end
  local tf = require("tensorflow")
  self._set_counter = (self._set_counter or 0) + 1
  local targets = {}
  for i, variable in ipairs(self._variables) do
    local constant = tf.constant(self._graph, weights[i],
      "set_weight_value_" .. self._set_counter .. "_" .. i, variable.dtype)
    local desc = self._graph:new_operation("Assign",
      "set_weight_" .. self._set_counter .. "_" .. i)
    desc:add_input(variable.ref)
    desc:add_input(constant)
    desc:set_type("T", variable.dtype)
    desc:set_bool("use_locking", true)
    desc:set_bool("validate_shape", true)
    targets[#targets + 1] = desc:finish()
  end
  self._session:run({}, {}, targets)
  return self
end

function Sequential:count_params()
  if self._session == nil then self._graph = nil end
  self:_build()
  local total = 0
  for _, variable in ipairs(self._variables) do
    local count = 1
    for _, dimension in ipairs(variable.shape) do count = count * dimension end
    total = total + count
  end
  return total
end

function Sequential:layer_count()
  return #self._layers
end

function Sequential:get_layer(index)
  if type(index) ~= "number" or index % 1 ~= 0 or index < 1 or
      index > #self._layers then
    error("get_layer index out of range", 2)
  end
  return copy_table(self._layers[index])
end

function Sequential:pop_layer()
  if #self._layers == 0 then
    error("pop_layer on model with no layers", 2)
  end
  local removed = table.remove(self._layers)
  if self._session ~= nil then self._session:close() end
  self._session = nil
  self._graph = nil
  return copy_table(removed)
end

function Sequential:set_learning_rate(rate)
  if type(rate) ~= "number" or rate <= 0 then
    error("set_learning_rate expects a positive number", 2)
  end
  self._current_lr = rate
  self._initial_lr = rate
  return self
end

function Sequential:get_learning_rate()
  return self._current_lr or self._initial_lr
end

function Sequential:summary()
  self:_build()
  local rows = { "Sequential" }
  for i, layer in ipairs(self._layers_built) do
    if layer.kind == "flatten" then
      rows[#rows + 1] = string.format("  %d: Flatten(%d)", i,
        layer.input_size)
    elseif layer.kind == "conv1d" then
      rows[#rows + 1] = string.format("  %d: Conv1D(%d filters, %d)", i,
        layer.filters, layer.kernel_size)
    elseif layer.kind == "conv2d" then
      rows[#rows + 1] = string.format("  %d: Conv2D(%d filters, %dx%d)", i,
        layer.filters, layer.kernel_size[1], layer.kernel_size[2])
    elseif layer.kind == "conv2d_transpose" then
      rows[#rows + 1] = string.format(
        "  %d: Conv2DTranspose(%d filters, %dx%d)", i, layer.filters,
        layer.kernel_size[1], layer.kernel_size[2])
    elseif layer.kind == "upsampling3d" then
      rows[#rows + 1] = string.format("  %d: UpSampling3D", i)
    elseif layer.kind == "conv3d" then
      rows[#rows + 1] = string.format("  %d: Conv3D(%dx%dx%d, %d filters)", i,
        layer.kernel_size[1], layer.kernel_size[2], layer.kernel_size[3],
        layer.filters)
    elseif layer.kind == "max_pool3d" or layer.kind == "avg_pool3d" then
      rows[#rows + 1] = string.format("  %d: %s(%dx%dx%d)", i,
        layer.kind == "max_pool3d" and "MaxPool3D" or "AvgPool3D",
        layer.kernel_size[1], layer.kernel_size[2], layer.kernel_size[3])
    elseif layer.kind == "global_avg_pool3d" or
        layer.kind == "global_max_pool3d" then
      rows[#rows + 1] = string.format("  %d: %s(%d)", i,
        layer.kind == "global_avg_pool3d" and "GlobalAvgPool3D" or
        "GlobalMaxPool3D", layer.units)
    elseif layer.kind == "max_pool2d" then
      rows[#rows + 1] = string.format("  %d: MaxPool2D(%dx%d)", i,
        layer.kernel_size[1], layer.kernel_size[2])
    elseif layer.kind == "avg_pool2d" then
      rows[#rows + 1] = string.format("  %d: AvgPool2D(%dx%d)", i,
        layer.kernel_size[1], layer.kernel_size[2])
    elseif layer.kind == "global_avg_pool2d" then
      rows[#rows + 1] = string.format("  %d: GlobalAvgPool2D(%d)", i,
        layer.units)
    elseif layer.kind == "global_max_pool2d" then
      rows[#rows + 1] = string.format("  %d: GlobalMaxPool2D(%d)", i,
        layer.units)
    elseif layer.kind == "reshape" then
      rows[#rows + 1] = string.format("  %d: Reshape", i)
    elseif layer.kind == "permute" then
      rows[#rows + 1] = string.format("  %d: Permute", i)
    elseif layer.kind == "upsampling2d" then
      rows[#rows + 1] = string.format("  %d: UpSampling2D", i)
    elseif layer.kind == "zero_padding2d" then
      rows[#rows + 1] = string.format("  %d: ZeroPadding2D", i)
    elseif layer.kind == "depthwise_conv2d" then
      rows[#rows + 1] = string.format(
        "  %d: DepthwiseConv2D(%dx%d, mult %d)", i, layer.kernel_size[1],
        layer.kernel_size[2], layer.multiplier)
    elseif layer.kind == "global_max_pool1d" then
      rows[#rows + 1] = string.format("  %d: GlobalMaxPool1D(%d)", i,
        layer.units)
    elseif layer.kind == "max_pool1d" or layer.kind == "avg_pool1d" then
      rows[#rows + 1] = string.format("  %d: %s(%d)", i,
        layer.kind == "max_pool1d" and "MaxPool1D" or "AvgPool1D",
        layer.kernel_size)
    elseif layer.kind == "global_avg_pool1d" then
      rows[#rows + 1] = string.format("  %d: GlobalAvgPool1D(%d)", i,
        layer.units)
    elseif layer.kind == "separable_conv2d" then
      rows[#rows + 1] = string.format(
        "  %d: SeparableConv2D(%dx%d, mult %d)", i, layer.kernel_size[1],
        layer.kernel_size[2], layer.depth_multiplier)
    elseif layer.kind == "layer_normalization" then
      rows[#rows + 1] = string.format("  %d: LayerNormalization", i)
    elseif layer.kind == "activation" then
      rows[#rows + 1] = string.format("  %d: Activation", i)
    elseif layer.kind == "batchnorm" then
      rows[#rows + 1] = string.format("  %d: BatchNormalization", i)
    elseif layer.kind == "dropout" then
      rows[#rows + 1] = string.format("  %d: Dropout", i)
    elseif layer.kind == "embedding" then
      rows[#rows + 1] = string.format("  %d: Embedding(%d -> %d)", i,
        layer.input_dim, layer.output_dim)
    else
      rows[#rows + 1] = string.format("  %d: Dense(%d -> %d)", i,
        layer.input_size, layer.units)
    end
  end
  rows[#rows + 1] = string.format("Total params: %d", self:count_params())
  return table.concat(rows, "\n")
end

return Sequential
