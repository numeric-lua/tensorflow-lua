--
-- Small compositional layer builders on top of graph variables.
--
local Layers = {}

local function random_uniform(rows, columns, bound)
  local values = {}
  for r = 1, rows do
    values[r] = {}
    for c = 1, columns do
      values[r][c] = (math.random() * 2 - 1) * bound
    end
  end
  return values
end

local function gather_dimension(graph, shape, index, name)
  local tf = require("tensorflow")
  local indices = tf.constant(graph, { index }, name .. "/index", "int32")
  local axis = tf.constant(graph, 0, name .. "/axis", "int32")
  local desc = graph:new_operation("GatherV2", name)
  desc:add_input(shape)
  desc:add_input(indices)
  desc:add_input(axis)
  desc:set_type("Tparams", "int32")
  desc:set_type("Tindices", "int32")
  desc:set_int("batch_dims", 0)
  return desc:finish()
end

local function dimension_vector(graph, value, name)
  if type(value) == "number" then
    return require("tensorflow").constant(graph, { value }, name, "int32")
  end
  return value
end

function Layers.dense(graph, input, units, options)
  options = options or {}
  local input_size = options.input_size or options.in_features
  if type(input_size) ~= "number" or input_size < 1 then
    error("dense requires options.input_size", 3)
  end
  if type(units) ~= "number" or units < 1 then
    error("dense requires a positive unit count", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "dense"
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (input_size + units))
  local weight = tf.variable(graph,
    random_uniform(input_size, units, bound), prefix .. "/weight",
    { dtype = dtype })
  local variables = { weight }
  local initializers = { weight.initializer }
  local bias = nil
  local output = tf.matmul(graph, input, weight.read, prefix .. "/matmul",
    dtype)
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, units do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  elseif type(activation) == "function" then
    output = activation(graph, output, prefix .. "/activation", dtype)
  elseif activation ~= nil then
    error("activation must be a string, function, or nil", 3)
  end
  return {
    output = output,
    weight = weight,
    bias = bias,
    variables = variables,
    initializers = initializers,
    input_size = input_size,
    units = units,
    dtype = dtype,
  }
end

function Layers.batch_normalization(graph, input, channels, options)
  options = options or {}
  if type(channels) ~= "number" or channels < 1 then
    error("batch_normalization requires a positive channel count", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "batch_normalization"
  local axes = options.axes or { 0 }
  local epsilon = options.epsilon or 1e-5
  local momentum = options.momentum or 0.99
  local tf = require("tensorflow")
  local ones, zeros = {}, {}
  for i = 1, channels do ones[i] = 1; zeros[i] = 0 end
  local gamma = tf.variable(graph, ones, prefix .. "/gamma", { dtype = dtype })
  local beta = tf.variable(graph, zeros, prefix .. "/beta", { dtype = dtype })
  local moving_mean = tf.variable(graph, zeros, prefix .. "/moving_mean",
    { dtype = dtype })
  local moving_variance = tf.variable(graph, ones,
    prefix .. "/moving_variance", { dtype = dtype })
  local initializers = { gamma.initializer, beta.initializer,
    moving_mean.initializer, moving_variance.initializer }

  local batch_mean = tf.reduce_mean(graph, input, axes,
    prefix .. "/batch_mean", dtype, true)
  local centered = tf.sub(graph, input, batch_mean, prefix .. "/centered", dtype)
  local squared = tf.square(graph, centered, prefix .. "/squared", dtype)
  local batch_variance = tf.reduce_mean(graph, squared, axes,
    prefix .. "/batch_variance", dtype, true)

  local training = options.training
  local gate
  if type(training) == "table" and training.oper ~= nil then
    gate = tf.cast(graph, training, "bool", dtype, prefix .. "/training")
  else
    gate = tf.constant(graph, training == false and 0 or 1,
      prefix .. "/training", dtype)
  end
  local mean_delta = tf.sub(graph, batch_mean, moving_mean.read,
    prefix .. "/mean_delta", dtype)
  local mean = tf.add(graph, moving_mean.read,
    tf.mul(graph, gate, mean_delta, prefix .. "/mean_gate", dtype),
    prefix .. "/mean", dtype)
  local variance_delta = tf.sub(graph, batch_variance,
    moving_variance.read, prefix .. "/variance_delta", dtype)
  local variance = tf.add(graph, moving_variance.read,
    tf.mul(graph, gate, variance_delta, prefix .. "/variance_gate", dtype),
    prefix .. "/variance", dtype)
  local epsilon_op = tf.constant(graph, epsilon, prefix .. "/epsilon", dtype)
  local variance_floor = tf.clip_by_value(graph, variance, epsilon, 1e30,
    prefix .. "/variance_floor", dtype)
  local denominator = tf.sqrt(graph, tf.add(graph, variance_floor, epsilon_op,
    prefix .. "/variance_epsilon", dtype), prefix .. "/denominator", dtype)
  local normalized = tf.div(graph, tf.sub(graph, input, mean,
    prefix .. "/normalized_delta", dtype), denominator,
    prefix .. "/normalized", dtype)
  local scaled = tf.mul(graph, normalized, gamma.read, prefix .. "/scaled",
    dtype)
  local output = tf.add(graph, scaled, beta.read, prefix .. "/shifted", dtype)

  local decay = tf.constant(graph, momentum, prefix .. "/decay", dtype)
  local one_minus_decay = tf.constant(graph, 1 - momentum,
    prefix .. "/one_minus_decay", dtype)
  local mean_flat = tf.reshape(graph, batch_mean, { channels },
    prefix .. "/mean_flat", dtype)
  local variance_flat = tf.reshape(graph, batch_variance, { channels },
    prefix .. "/variance_flat", dtype)
  local new_mean = tf.add(graph,
    tf.mul(graph, moving_mean.read, decay, prefix .. "/mean_decay", dtype),
    tf.mul(graph, mean_flat, one_minus_decay,
      prefix .. "/mean_update", dtype), prefix .. "/new_mean", dtype)
  local new_variance = tf.add(graph,
    tf.mul(graph, moving_variance.read, decay,
      prefix .. "/variance_decay", dtype),
    tf.mul(graph, variance_flat, one_minus_decay,
      prefix .. "/variance_update", dtype), prefix .. "/new_variance", dtype)
  local gated_mean = tf.add(graph, moving_mean.read,
    tf.mul(graph, gate, tf.sub(graph, new_mean, moving_mean.read,
      prefix .. "/new_mean_delta", dtype), prefix .. "/mean_gate_update",
      dtype), prefix .. "/gated_mean", dtype)
  local gated_variance = tf.add(graph, moving_variance.read,
    tf.mul(graph, gate, tf.sub(graph, new_variance, moving_variance.read,
      prefix .. "/new_variance_delta", dtype),
      prefix .. "/variance_gate_update", dtype),
    prefix .. "/gated_variance", dtype)
  local update_mean = graph:new_operation("Assign", prefix .. "/update_mean")
  update_mean:add_input(moving_mean.ref)
  update_mean:add_input(gated_mean)
  update_mean:set_type("T", dtype)
  update_mean:set_bool("use_locking", true)
  local mean_assign = update_mean:finish()
  local update_variance = graph:new_operation("Assign",
    prefix .. "/update_variance")
  update_variance:add_input(moving_variance.ref)
  update_variance:add_input(gated_variance)
  update_variance:set_type("T", dtype)
  update_variance:set_bool("use_locking", true)
  local variance_assign = update_variance:finish()

  local final = graph:new_operation("Identity", prefix .. "/output")
  final:add_input(output)
  final:set_type("T", dtype)
  return {
    output = final:finish(),
    updates = { mean_assign, variance_assign },
    gamma = gamma,
    beta = beta,
    moving_mean = moving_mean,
    moving_variance = moving_variance,
    variables = { gamma, beta },
    initializers = initializers,
    channels = channels,
    axes = axes,
    dtype = dtype,
  }
end

function Layers.conv2d(graph, input, filters, kernel_size, options)
  options = options or {}
  if type(filters) ~= "number" or filters < 1 then
    error("conv2d requires positive filters", 3)
  end
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("conv2d requires options.in_channels", 3)
  end
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  local stride_h = options.stride or 1
  local stride_w = options.stride or 1
  if type(options.stride) == "table" then
    stride_h, stride_w = options.stride[1], options.stride[2]
  end
  local dilation_h = options.dilation or 1
  local dilation_w = options.dilation or 1
  if type(options.dilation) == "table" then
    dilation_h, dilation_w = options.dilation[1], options.dilation[2]
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "conv2d"
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (kernel_h * kernel_w * in_channels + filters))
  local values = {}
  for i = 1, kernel_h do
    values[i] = {}
    for j = 1, kernel_w do
      values[i][j] = {}
      for c = 1, in_channels do
        values[i][j][c] = {}
        for f = 1, filters do
          values[i][j][c][f] = (math.random() * 2 - 1) * bound
        end
      end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local desc = graph:new_operation("Conv2D", prefix .. "/conv")
  desc:add_input(input)
  desc:add_input(weight.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
  desc:set_string("padding", options.padding or "SAME")
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, dilation_h, dilation_w, 1 })
  desc:set_bool("use_cudnn_on_gpu", false)
  local output = desc:finish()
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  elseif type(activation) == "function" then
    output = activation(graph, output, prefix .. "/activation", dtype)
  end
  return {
    output = output,
    weight = weight,
    bias = bias,
    variables = variables,
    initializers = initializers,
    filters = filters,
    kernel_size = { kernel_h, kernel_w },
    dtype = dtype,
  }
end

function Layers.conv2d_transpose(graph, input, filters, kernel_size, options)
  options = options or {}
  if type(filters) ~= "number" or filters < 1 then
    error("conv2d_transpose requires positive filters", 3)
  end
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("conv2d_transpose requires options.in_channels", 3)
  end
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  if type(kernel_h) ~= "number" or type(kernel_w) ~= "number" or
      kernel_h < 1 or kernel_w < 1 then
    error("conv2d_transpose requires a positive kernel size", 3)
  end
  local stride_h, stride_w = options.stride or 1, options.stride or 1
  if type(options.stride) == "table" then
    stride_h, stride_w = options.stride[1], options.stride[2]
  end
  if type(stride_h) ~= "number" or type(stride_w) ~= "number" or
      stride_h < 1 or stride_w < 1 then
    error("conv2d_transpose requires a positive stride", 3)
  end
  local dilation_h, dilation_w = options.dilation or 1, options.dilation or 1
  if type(options.dilation) == "table" then
    dilation_h, dilation_w = options.dilation[1], options.dilation[2]
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "conv2d_transpose"
  local padding = string.upper(options.padding or "SAME")
  local data_format = string.upper(options.data_format or "NHWC")
  if padding ~= "SAME" and padding ~= "VALID" then
    error("conv2d_transpose padding must be SAME or VALID", 3)
  end
  if data_format ~= "NHWC" and data_format ~= "NCHW" then
    error("conv2d_transpose data_format must be NHWC or NCHW", 3)
  end
  local tf = require("tensorflow")

  local output_shape = options.output_shape
  local output_batch, output_h, output_w, output_c
  if output_shape ~= nil then
    if type(output_shape) ~= "table" then
      error("conv2d_transpose output_shape must be a table", 3)
    end
    if #output_shape == 4 then
      if data_format == "NCHW" then
        output_batch, output_c = output_shape[1], output_shape[2]
        output_h, output_w = output_shape[3], output_shape[4]
      else
        output_batch, output_h = output_shape[1], output_shape[2]
        output_w, output_c = output_shape[3], output_shape[4]
      end
    elseif #output_shape == 3 then
      output_h, output_w, output_c = output_shape[1], output_shape[2],
        output_shape[3]
    else
      error("conv2d_transpose output_shape must have 3 or 4 dimensions", 3)
    end
  end

  local input_shape = options.input_shape
  local input_h, input_w
  if input_shape ~= nil then
    if type(input_shape) ~= "table" or
        (#input_shape ~= 3 and #input_shape ~= 4) then
      error("conv2d_transpose input_shape must have 3 or 4 dimensions", 3)
    end
    if #input_shape == 4 then
      if data_format == "NCHW" then
        input_h, input_w = input_shape[3], input_shape[4]
      else
        input_h, input_w = input_shape[2], input_shape[3]
      end
    else
      input_h, input_w = input_shape[1], input_shape[2]
    end
  end

  local shape_op
  local function dynamic_input_shape()
    shape_op = shape_op or tf.shape(graph, input, prefix .. "/input_shape")
    return shape_op
  end
  local effective_h = (kernel_h - 1) * dilation_h + 1
  local effective_w = (kernel_w - 1) * dilation_w + 1
  local function output_dimension(size, stride, effective, name)
    if padding == "SAME" then
      if type(size) == "number" then return size * stride end
      return tf.mul(graph, size,
        tf.constant(graph, stride, name .. "/stride", "int32"),
        name, "int32")
    end
    if type(size) == "number" then
      return (size - 1) * stride + effective
    end
    local one = tf.constant(graph, 1, name .. "/one", "int32")
    local offset = tf.constant(graph, effective, name .. "/effective", "int32")
    local scaled = tf.mul(graph, tf.sub(graph, size, one, name .. "/minus_one",
      "int32"), tf.constant(graph, stride, name .. "/stride", "int32"),
      name .. "/scaled", "int32")
    return tf.add(graph, scaled, offset, name, "int32")
  end
  if output_h == nil then
    local height_index = data_format == "NCHW" and 2 or 1
    local width_index = data_format == "NCHW" and 3 or 2
    local height, width = input_h, input_w
    if height == nil then
      height = gather_dimension(graph, dynamic_input_shape(), height_index,
        prefix .. "/input_height")
    end
    if width == nil then
      width = gather_dimension(graph, dynamic_input_shape(), width_index,
        prefix .. "/input_width")
    end
    output_h = output_dimension(height, stride_h, effective_h,
      prefix .. "/output_height")
    output_w = output_dimension(width, stride_w, effective_w,
      prefix .. "/output_width")
  end
  output_c = output_c or filters
  if type(output_c) ~= "number" or output_c ~= filters then
    error("conv2d_transpose output_shape channels must equal filters", 3)
  end

  local batch
  if type(output_batch) == "number" and output_batch > 0 then
    batch = dimension_vector(graph, output_batch, prefix .. "/batch_size")
  else
    batch = gather_dimension(graph, dynamic_input_shape(), 0,
      prefix .. "/batch_size")
  end
  local height = dimension_vector(graph, output_h, prefix .. "/height")
  local width = dimension_vector(graph, output_w, prefix .. "/width")
  local channels = dimension_vector(graph, output_c, prefix .. "/channels")
  local dims
  if data_format == "NCHW" then
    dims = { batch, channels, height, width }
  else
    dims = { batch, height, width, channels }
  end
  local output_sizes = tf.concat(graph, dims, 0, prefix .. "/output_shape",
    "int32")

  local bound = math.sqrt(6 / (kernel_h * kernel_w * in_channels + filters))
  local values = {}
  for i = 1, kernel_h do
    values[i] = {}
    for j = 1, kernel_w do
      values[i][j] = {}
      for f = 1, filters do
        values[i][j][f] = {}
        for c = 1, in_channels do
          values[i][j][f][c] = (math.random() * 2 - 1) * bound
        end
      end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local desc = graph:new_operation("Conv2DBackpropInput",
    prefix .. "/conv_transpose")
  desc:add_input(output_sizes)
  desc:add_input(weight.read)
  desc:add_input(input)
  desc:set_type("T", dtype)
  if data_format == "NCHW" then
    desc:set_int_list("strides", { 1, 1, stride_h, stride_w })
    desc:set_int_list("dilations", { 1, 1, dilation_h, dilation_w })
  else
    desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
    desc:set_int_list("dilations", { 1, dilation_h, dilation_w, 1 })
  end
  desc:set_string("padding", padding)
  desc:set_string("data_format", data_format)
  desc:set_bool("use_cudnn_on_gpu", false)
  local output = desc:finish()
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  elseif type(activation) == "function" then
    output = activation(graph, output, prefix .. "/activation", dtype)
  end
  return {
    output = output,
    weight = weight,
    bias = bias,
    variables = variables,
    initializers = initializers,
    filters = filters,
    in_channels = in_channels,
    kernel_size = { kernel_h, kernel_w },
    stride = { stride_h, stride_w },
    padding = padding,
    output_shape = { output_h, output_w, output_c },
    data_format = data_format,
    dtype = dtype,
  }
end

function Layers.conv1d(graph, input, filters, kernel_size, options)
  options = options or {}
  if type(filters) ~= "number" or filters < 1 then
    error("conv1d requires positive filters", 3)
  end
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("conv1d requires options.in_channels", 3)
  end
  local kernel = kernel_size
  local stride = options.stride or 1
  local dilation = options.dilation or 1
  local dtype = options.dtype or "float32"
  local prefix = options.name or "conv1d"
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (kernel * in_channels + filters))
  local values = { {} }
  for k = 1, kernel do
    values[1][k] = {}
    for c = 1, in_channels do
      values[1][k][c] = {}
      for f = 1, filters do
        values[1][k][c][f] = (math.random() * 2 - 1) * bound
      end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local second_axis = tf.constant(graph, 1, prefix .. "/axis", "int32")
  local expand = graph:new_operation("ExpandDims", prefix .. "/expand")
  expand:add_input(input)
  expand:add_input(second_axis)
  expand:set_type("T", dtype)
  expand:set_type("Tdim", "int32")
  local lifted = expand:finish()
  local conv = graph:new_operation("Conv2D", prefix .. "/conv")
  conv:add_input(lifted)
  conv:add_input(weight.read)
  conv:set_type("T", dtype)
  conv:set_int_list("strides", { 1, 1, stride, 1 })
  conv:set_string("padding", options.padding or "SAME")
  conv:set_string("data_format", "NHWC")
  conv:set_int_list("dilations", { 1, 1, dilation, 1 })
  conv:set_bool("use_cudnn_on_gpu", false)
  local convolved = conv:finish()
  local squeeze = graph:new_operation("Squeeze", prefix .. "/squeeze")
  squeeze:add_input(convolved)
  squeeze:set_type("T", dtype)
  squeeze:set_int_list("squeeze_dims", { 1 })
  local output = squeeze:finish()
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  elseif type(activation) == "function" then
    output = activation(graph, output, prefix .. "/activation", dtype)
  end
  return {
    output = output,
    weight = weight,
    bias = bias,
    variables = variables,
    initializers = initializers,
    filters = filters,
    kernel_size = kernel,
    dtype = dtype,
  }
end

function Layers.conv3d(graph, input, filters, kernel_size, options)
  options = options or {}
  if type(filters) ~= "number" or filters < 1 then
    error("conv3d requires positive filters", 3)
  end
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error("conv3d requires options.input_shape = { d, h, w, c }", 3)
  end
  local in_channels = options.in_channels or shape[4]
  if type(in_channels) ~= "number" or in_channels ~= shape[4] then
    error("conv3d input_shape channels must match options.in_channels", 3)
  end
  local kernel_d, kernel_h, kernel_w = kernel_size, kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_d, kernel_h, kernel_w = kernel_size[1], kernel_size[2],
      kernel_size[3]
  end
  local stride_d, stride_h, stride_w = options.stride or 1,
    options.stride or 1, options.stride or 1
  if type(options.stride) == "table" then
    stride_d, stride_h, stride_w = options.stride[1], options.stride[2],
      options.stride[3]
  end
  local dilation_d, dilation_h, dilation_w = options.dilation or 1,
    options.dilation or 1, options.dilation or 1
  if type(options.dilation) == "table" then
    dilation_d, dilation_h, dilation_w = options.dilation[1],
      options.dilation[2], options.dilation[3]
  end
  local padding = string.upper(options.padding or "SAME")
  if padding ~= "SAME" and padding ~= "VALID" then
    error("conv3d padding must be SAME or VALID", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "conv3d"
  local tf = require("tensorflow")

  local effective_d = (kernel_d - 1) * dilation_d + 1
  local effective_h = (kernel_h - 1) * dilation_h + 1
  local effective_w = (kernel_w - 1) * dilation_w + 1
  local function output_dim(size, effective, stride, same)
    if same then return math.ceil(size / stride) end
    return math.floor((size - effective) / stride) + 1
  end
  local out_d = output_dim(shape[1], effective_d, stride_d, padding == "SAME")
  local out_h = output_dim(shape[2], effective_h, stride_h, padding == "SAME")
  local out_w = output_dim(shape[3], effective_w, stride_w, padding == "SAME")
  if out_d < 1 or out_h < 1 or out_w < 1 then
    error("conv3d kernel is larger than the input volume", 3)
  end
  local padded_d = (out_d - 1) * stride_d + effective_d
  local padded_h = (out_h - 1) * stride_h + effective_h
  local padded_w = (out_w - 1) * stride_w + effective_w
  local pad_d = padded_d - shape[1]
  local pad_h = padded_h - shape[2]
  local pad_w = padded_w - shape[3]
  local pads = {
    { 0, 0 },
    { math.floor(pad_d / 2), pad_d - math.floor(pad_d / 2) },
    { math.floor(pad_h / 2), pad_h - math.floor(pad_h / 2) },
    { math.floor(pad_w / 2), pad_w - math.floor(pad_w / 2) },
    { 0, 0 },
  }
  local padded = input
  if pad_d + pad_h + pad_w > 0 then
    local pad_desc = graph:new_operation("Pad", prefix .. "/pad")
    pad_desc:add_input(input)
    pad_desc:add_input(tf.constant(graph, pads, prefix .. "/paddings",
      "int32"))
    pad_desc:set_type("T", dtype)
    pad_desc:set_type("Tpaddings", "int32")
    padded = pad_desc:finish()
  end

  local bound = math.sqrt(6 / (kernel_d * kernel_h * kernel_w * in_channels +
    filters))
  local values = {}
  for d = 1, kernel_d do
    values[d] = {}
    for y = 1, kernel_h do
      values[d][y] = {}
      for x = 1, kernel_w do
        values[d][y][x] = {}
        for c = 1, in_channels do
          values[d][y][x][c] = {}
          for f = 1, filters do
            values[d][y][x][c][f] = (math.random() * 2 - 1) * bound
          end
        end
      end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local depth = padded_d - (out_d - 1) * stride_d - effective_d
  local function depth_slice(kernel_index)
    local begin = tf.constant(graph, { 0, (kernel_index - 1) * dilation_d,
      0, 0, 0 }, prefix .. "/depth_begin_" .. kernel_index, "int32")
    local finish = tf.constant(graph, { 0,
      (kernel_index - 1) * dilation_d + (out_d - 1) * stride_d + 1,
      padded_h, padded_w, in_channels },
      prefix .. "/depth_end_" .. kernel_index, "int32")
    local strides = tf.constant(graph, { 1, stride_d, 1, 1, 1 },
      prefix .. "/depth_strides_" .. kernel_index, "int32")
    local desc = graph:new_operation("StridedSlice",
      prefix .. "/depth_" .. kernel_index)
    desc:add_input(padded)
    desc:add_input(begin)
    desc:add_input(finish)
    desc:add_input(strides)
    desc:set_type("T", dtype)
    desc:set_type("Index", "int32")
    desc:set_int("begin_mask", 0)
    desc:set_int("end_mask", 1)
    desc:set_int("ellipsis_mask", 0)
    desc:set_int("new_axis_mask", 0)
    desc:set_int("shrink_axis_mask", 0)
    return desc:finish()
  end
  local function kernel_slice(kernel_index)
    local begin = tf.constant(graph, { kernel_index - 1, 0, 0, 0, 0 },
      prefix .. "/kernel_begin_" .. kernel_index, "int32")
    local size = tf.constant(graph, { 1, kernel_h, kernel_w, in_channels,
      filters }, prefix .. "/kernel_size_" .. kernel_index, "int32")
    local desc = graph:new_operation("Slice",
      prefix .. "/kernel_" .. kernel_index)
    desc:add_input(weight.read)
    desc:add_input(begin)
    desc:add_input(size)
    desc:set_type("T", dtype)
    desc:set_type("Index", "int32")
    return desc:finish()
  end
  local total
  for kernel_index = 1, kernel_d do
    local slab = depth_slice(kernel_index)
    local flat = tf.reshape(graph, slab, { -1, padded_h, padded_w,
      in_channels }, prefix .. "/flat_" .. kernel_index, dtype)
    local kernel2 = tf.reshape(graph, kernel_slice(kernel_index),
      { kernel_h, kernel_w, in_channels, filters },
      prefix .. "/kernel2_" .. kernel_index, dtype)
    local desc = graph:new_operation("Conv2D",
      prefix .. "/conv2d_" .. kernel_index)
    desc:add_input(flat)
    desc:add_input(kernel2)
    desc:set_type("T", dtype)
    desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
    desc:set_string("padding", "VALID")
    desc:set_string("data_format", "NHWC")
    desc:set_int_list("dilations", { 1, dilation_h, dilation_w, 1 })
    desc:set_bool("use_cudnn_on_gpu", false)
    local conv = desc:finish()
    local volume = tf.reshape(graph, conv, { -1, out_d, out_h, out_w,
      filters }, prefix .. "/volume_" .. kernel_index, dtype)
    total = total == nil and volume or tf.add(graph, total, volume,
      prefix .. "/sum_" .. kernel_index, dtype)
  end
  local output = total
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  if type(options.activation) == "string" then
    local fn = tf.nn[options.activation]
    if fn == nil then error("unknown activation '" .. options.activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. options.activation, dtype)
  elseif type(options.activation) == "function" then
    output = options.activation(graph, output, prefix .. "/activation", dtype)
  end
  return {
    output = output, weight = weight, bias = bias, variables = variables,
    initializers = initializers, filters = filters,
    kernel_size = { kernel_d, kernel_h, kernel_w }, dtype = dtype,
    output_shape = { out_d, out_h, out_w, filters },
  }
end

function Layers.max_pool2d(graph, input, kernel_size, options)
  options = options or {}
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  local stride_h = options.stride or kernel_h
  local stride_w = options.stride or kernel_w
  if type(options.stride) == "table" then
    stride_h, stride_w = options.stride[1], options.stride[2]
  end
  local desc = graph:new_operation("MaxPool", options.name or "max_pool2d")
  desc:add_input(input)
  desc:set_int_list("ksize", { 1, kernel_h, kernel_w, 1 })
  desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
  desc:set_string("padding", options.padding or "VALID")
  desc:set_string("data_format", "NHWC")
  return { output = desc:finish(), variables = {}, initializers = {} }
end

function Layers.avg_pool2d(graph, input, kernel_size, options)
  options = options or {}
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  local stride_h = options.stride or kernel_h
  local stride_w = options.stride or kernel_w
  if type(options.stride) == "table" then
    stride_h, stride_w = options.stride[1], options.stride[2]
  end
  local desc = graph:new_operation("AvgPool", options.name or "avg_pool2d")
  desc:add_input(input)
  desc:set_int_list("ksize", { 1, kernel_h, kernel_w, 1 })
  desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
  desc:set_string("padding", options.padding or "VALID")
  desc:set_string("data_format", "NHWC")
  return { output = desc:finish(), variables = {}, initializers = {} }
end

function Layers.global_avg_pool2d(graph, input, options)
  options = options or {}
  local tf = require("tensorflow")
  local prefix = options.name or "global_avg_pool2d"
  local pooled = tf.reduce_mean(graph, input, { 1, 2 }, prefix .. "/mean",
    "float32", true)
  local desc = graph:new_operation("Squeeze", prefix .. "/squeeze")
  desc:add_input(pooled)
  desc:set_type("T", options.dtype or "float32")
  desc:set_int_list("squeeze_dims", { 1, 2 })
  return { output = desc:finish(), variables = {}, initializers = {} }
end

function Layers.global_max_pool2d(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "global_max_pool2d"
  local tf = require("tensorflow")
  local desc = graph:new_operation("Max", prefix .. "/max")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { 1, 2 }, prefix .. "/axes", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tidx", "int32")
  desc:set_bool("keep_dims", true)
  local pooled = desc:finish()
  local squeeze = graph:new_operation("Squeeze", prefix .. "/squeeze")
  squeeze:add_input(pooled)
  squeeze:set_type("T", dtype)
  squeeze:set_int_list("squeeze_dims", { 1, 2 })
  return { output = squeeze:finish(), variables = {}, initializers = {} }
end

function Layers.max_pool1d(graph, input, kernel_size, options)
  options = options or {}
  local kernel = kernel_size
  if type(kernel) ~= "number" or kernel < 1 then
    error("max_pool1d requires a positive kernel size", 3)
  end
  local stride = options.stride or kernel
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "max_pool1d"
  local expand = graph:new_operation("ExpandDims", prefix .. "/expand")
  expand:add_input(input)
  expand:add_input(tf.constant(graph, 1, prefix .. "/axis", "int32"))
  expand:set_type("T", dtype)
  expand:set_type("Tdim", "int32")
  local lifted = expand:finish()
  local pool = graph:new_operation("MaxPool", prefix .. "/pool")
  pool:add_input(lifted)
  pool:set_int_list("ksize", { 1, 1, kernel, 1 })
  pool:set_int_list("strides", { 1, 1, stride, 1 })
  pool:set_string("padding", options.padding or "VALID")
  pool:set_string("data_format", "NHWC")
  local pooled = pool:finish()
  local squeeze = graph:new_operation("Squeeze", prefix .. "/squeeze")
  squeeze:add_input(pooled)
  squeeze:set_type("T", dtype)
  squeeze:set_int_list("squeeze_dims", { 1 })
  return { output = squeeze:finish(), variables = {}, initializers = {} }
end

function Layers.avg_pool1d(graph, input, kernel_size, options)
  options = options or {}
  local kernel = kernel_size
  if type(kernel) ~= "number" or kernel < 1 then
    error("avg_pool1d requires a positive kernel size", 3)
  end
  local stride = options.stride or kernel
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "avg_pool1d"
  local expand = graph:new_operation("ExpandDims", prefix .. "/expand")
  expand:add_input(input)
  expand:add_input(tf.constant(graph, 1, prefix .. "/axis", "int32"))
  expand:set_type("T", dtype)
  expand:set_type("Tdim", "int32")
  local lifted = expand:finish()
  local pool = graph:new_operation("AvgPool", prefix .. "/pool")
  pool:add_input(lifted)
  pool:set_int_list("ksize", { 1, 1, kernel, 1 })
  pool:set_int_list("strides", { 1, 1, stride, 1 })
  pool:set_string("padding", options.padding or "VALID")
  pool:set_string("data_format", "NHWC")
  local pooled = pool:finish()
  local squeeze = graph:new_operation("Squeeze", prefix .. "/squeeze")
  squeeze:add_input(pooled)
  squeeze:set_type("T", dtype)
  squeeze:set_int_list("squeeze_dims", { 1 })
  return { output = squeeze:finish(), variables = {}, initializers = {} }
end

function Layers.global_avg_pool1d(graph, input, options)
  options = options or {}
  local tf = require("tensorflow")
  local prefix = options.name or "global_avg_pool1d"
  local pooled = tf.reduce_mean(graph, input, { 1 }, prefix .. "/mean",
    options.dtype or "float32", false)
  return { output = pooled, variables = {}, initializers = {} }
end

function Layers.separable_conv2d(graph, input, filters, kernel_size, options)
  options = options or {}
  if type(filters) ~= "number" or filters < 1 then
    error("separable_conv2d requires positive filters", 3)
  end
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("separable_conv2d requires options.in_channels", 3)
  end
  local multiplier = options.depth_multiplier or 1
  if type(multiplier) ~= "number" or multiplier % 1 ~= 0 or multiplier < 1 then
    error("separable_conv2d depth_multiplier must be a positive integer", 3)
  end
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  local stride_h, stride_w = options.stride or 1, options.stride or 1
  if type(options.stride) == "table" then
    stride_h, stride_w = options.stride[1], options.stride[2]
  end
  local dilation_h, dilation_w = options.dilation or 1, options.dilation or 1
  if type(options.dilation) == "table" then
    dilation_h, dilation_w = options.dilation[1], options.dilation[2]
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "separable_conv2d"
  local tf = require("tensorflow")
  local depth_bound = math.sqrt(6 / (kernel_h * kernel_w * in_channels))
  local depth_values = {}
  for y = 1, kernel_h do
    depth_values[y] = {}
    for x = 1, kernel_w do
      depth_values[y][x] = {}
      for c = 1, in_channels do
        depth_values[y][x][c] = {}
        for m = 1, multiplier do
          depth_values[y][x][c][m] = (math.random() * 2 - 1) * depth_bound
        end
      end
    end
  end
  local depthwise = tf.variable(graph, depth_values, prefix .. "/depthwise",
    { dtype = dtype })
  local point_bound = math.sqrt(6 / (in_channels * multiplier + filters))
  local point_values = { { {} } }
  point_values[1][1] = {}
  for c = 1, in_channels * multiplier do
    point_values[1][1][c] = {}
    for f = 1, filters do
      point_values[1][1][c][f] = (math.random() * 2 - 1) * point_bound
    end
  end
  local pointwise = tf.variable(graph, point_values, prefix .. "/pointwise",
    { dtype = dtype })
  -- The TensorFlow C library on this host does not register the
  -- SeparableConv2D fused op, so compose the portable depthwise + pointwise
  -- pair explicitly.  Both operations are covered by TensorFlow gradients.
  local depth_desc = graph:new_operation("DepthwiseConv2dNative",
    prefix .. "/depthwise_conv")
  depth_desc:add_input(input)
  depth_desc:add_input(depthwise.read)
  depth_desc:set_type("T", dtype)
  depth_desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
  depth_desc:set_string("padding", options.padding or "SAME")
  depth_desc:set_string("data_format", "NHWC")
  depth_desc:set_int_list("dilations", { 1, dilation_h, dilation_w, 1 })
  local depth_output = depth_desc:finish()
  local point_desc = graph:new_operation("Conv2D", prefix .. "/pointwise_conv")
  point_desc:add_input(depth_output)
  point_desc:add_input(pointwise.read)
  point_desc:set_type("T", dtype)
  point_desc:set_int_list("strides", { 1, 1, 1, 1 })
  point_desc:set_string("padding", "SAME")
  point_desc:set_string("data_format", "NHWC")
  point_desc:set_int_list("dilations", { 1, 1, 1, 1 })
  point_desc:set_bool("use_cudnn_on_gpu", false)
  local output = point_desc:finish()
  local variables = { depthwise, pointwise }
  local initializers = { depthwise.initializer, pointwise.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  elseif type(activation) == "function" then
    output = activation(graph, output, prefix .. "/activation", dtype)
  end
  return {
    output = output, depthwise = depthwise, pointwise = pointwise, bias = bias,
    variables = variables, initializers = initializers, filters = filters,
    kernel_size = { kernel_h, kernel_w }, dtype = dtype,
  }
end

function Layers.layer_normalization(graph, input, options)
  options = options or {}
  local shape = options.normalized_shape or options.input_shape
  if type(shape) ~= "table" or #shape == 0 then
    error("layer_normalization requires options.normalized_shape", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "layer_normalization"
  local tf = require("tensorflow")
  local axes = {}
  for index = 1, #shape do axes[index] = index - #shape - 1 end
  local epsilon = options.epsilon or 1e-5
  local mean = tf.reduce_mean(graph, input, axes, prefix .. "/mean", dtype, true)
  local centered = tf.sub(graph, input, mean, prefix .. "/centered", dtype)
  local variance = tf.reduce_mean(graph, tf.square(graph, centered,
    prefix .. "/squared", dtype), axes, prefix .. "/variance", dtype, true)
  local epsilon_op = tf.constant(graph, epsilon, prefix .. "/epsilon", dtype)
  local safe_variance = tf.maximum(graph, variance, epsilon_op,
    prefix .. "/safe_variance", dtype)
  local denominator = tf.sqrt(graph, safe_variance, prefix .. "/denominator",
    dtype)
  local normalized = tf.div(graph, centered, denominator,
    prefix .. "/normalized", dtype)
  local gamma_values = {}
  local beta_values = {}
  local function build(dimension, target, value)
    if dimension > #shape then return value end
    local out = {}
    for index = 1, shape[dimension] do
      out[index] = build(dimension + 1, target, value)
    end
    return out
  end
  gamma_values = build(1, nil, 1)
  beta_values = build(1, nil, 0)
  local gamma = tf.variable(graph, gamma_values, prefix .. "/gamma",
    { dtype = dtype })
  local beta = tf.variable(graph, beta_values, prefix .. "/beta",
    { dtype = dtype })
  local output = tf.add(graph, tf.mul(graph, normalized, gamma.read,
    prefix .. "/scaled", dtype), beta.read, prefix .. "/output", dtype)
  return {
    output = output, gamma = gamma, beta = beta,
    variables = { gamma, beta },
    initializers = { gamma.initializer, beta.initializer },
    normalized_shape = shape, dtype = dtype,
  }
end

function Layers.max_pool3d(graph, input, kernel_size, options)
  options = options or {}
  local kernel_d, kernel_h, kernel_w = kernel_size, kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_d, kernel_h, kernel_w = kernel_size[1], kernel_size[2], kernel_size[3]
  end
  local stride_d, stride_h, stride_w = options.stride or kernel_d,
    options.stride or kernel_h, options.stride or kernel_w
  if type(options.stride) == "table" then
    stride_d, stride_h, stride_w = options.stride[1], options.stride[2],
      options.stride[3]
  end
  local desc = graph:new_operation("MaxPool3D", options.name or "max_pool3d")
  desc:add_input(input)
  desc:set_int_list("ksize", { 1, kernel_d, kernel_h, kernel_w, 1 })
  desc:set_int_list("strides", { 1, stride_d, stride_h, stride_w, 1 })
  desc:set_string("padding", options.padding or "VALID")
  desc:set_string("data_format", "NDHWC")
  return { output = desc:finish(), variables = {}, initializers = {} }
end

function Layers.avg_pool3d(graph, input, kernel_size, options)
  options = options or {}
  local kernel_d, kernel_h, kernel_w = kernel_size, kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_d, kernel_h, kernel_w = kernel_size[1], kernel_size[2], kernel_size[3]
  end
  local stride_d, stride_h, stride_w = options.stride or kernel_d,
    options.stride or kernel_h, options.stride or kernel_w
  if type(options.stride) == "table" then
    stride_d, stride_h, stride_w = options.stride[1], options.stride[2],
      options.stride[3]
  end
  local desc = graph:new_operation("AvgPool3D", options.name or "avg_pool3d")
  desc:add_input(input)
  desc:set_int_list("ksize", { 1, kernel_d, kernel_h, kernel_w, 1 })
  desc:set_int_list("strides", { 1, stride_d, stride_h, stride_w, 1 })
  desc:set_string("padding", options.padding or "VALID")
  desc:set_string("data_format", "NDHWC")
  return { output = desc:finish(), variables = {}, initializers = {} }
end

function Layers.global_avg_pool3d(graph, input, options)
  options = options or {}
  local tf = require("tensorflow")
  local prefix = options.name or "global_avg_pool3d"
  local pooled = tf.reduce_mean(graph, input, { 1, 2, 3 }, prefix .. "/mean",
    options.dtype or "float32", false)
  return { output = pooled, variables = {}, initializers = {} }
end

function Layers.global_max_pool3d(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "global_max_pool3d"
  local tf = require("tensorflow")
  local desc = graph:new_operation("Max", prefix .. "/max")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { 1, 2, 3 }, prefix .. "/axes", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tidx", "int32")
  desc:set_bool("keep_dims", false)
  return { output = desc:finish(), variables = {}, initializers = {} }
end

local function batch_matmul(graph, a, b, name, dtype, transpose_b)
  local desc = graph:new_operation("BatchMatMulV2", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", dtype or "float32")
  desc:set_bool("adj_x", false)
  desc:set_bool("adj_y", transpose_b == true)
  return desc:finish()
end

local function project_sequence(graph, input, input_size, time, units, name,
    dtype)
  local tf = require("tensorflow")
  local flat = tf.reshape(graph, input, { -1, input_size }, name .. "/flatten",
    dtype)
  local layer = tf.layers.dense(graph, flat, units, {
    input_size = input_size, dtype = dtype, name = name,
  })
  local output = tf.reshape(graph, layer.output, { -1, time, units },
    name .. "/sequence", dtype)
  return output, layer.variables, layer.initializers
end

local function transpose_heads(graph, input, perm, shape, name, dtype)
  local tf = require("tensorflow")
  local desc = graph:new_operation("Transpose", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, perm, name .. "/perm", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tperm", "int32")
  return tf.reshape(graph, desc:finish(), shape, name .. "/reshape", dtype)
end

-- Scaled dot-product attention over rank-3 [batch, time, features] tensors.
-- Returns the context tensor and the attention weights.
function Layers.attention(graph, query, key, value, options)
  options = options or {}
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "attention"
  local query_shape = options.query_shape
  local key_shape = options.key_shape
  if type(query_shape) ~= "table" or #query_shape ~= 2 or
      type(key_shape) ~= "table" or #key_shape ~= 2 then
    error("attention requires query_shape and key_shape = { time, features }", 3)
  end
  local time_q, feature_q = query_shape[1], query_shape[2]
  local time_k, feature_k = key_shape[1], key_shape[2]
  if feature_q ~= feature_k then
    error("attention query and key feature sizes differ", 3)
  end
  local scores = batch_matmul(graph, query, key, prefix .. "/scores", dtype,
    true)
  local scale = 1 / math.sqrt(feature_q)
  scores = tf.mul(graph, scores, tf.constant(graph, scale, prefix .. "/scale",
    dtype), prefix .. "/scaled", dtype)
  local mask = options.mask
  if options.causal then
    local values = {}
    for i = 1, time_q do
      values[i] = {}
      for j = 1, time_k do values[i][j] = j <= i and 0 or -1e9 end
    end
    mask = tf.constant(graph, values, prefix .. "/causal", dtype)
  end
  if mask ~= nil then
    scores = tf.add(graph, scores, mask, prefix .. "/masked", dtype)
  end
  local flat = tf.reshape(graph, scores, { -1, time_k }, prefix .. "/flat",
    dtype)
  local probabilities = tf.nn.softmax(graph, flat, prefix .. "/softmax", dtype)
  local weights = tf.reshape(graph, probabilities, { -1, time_q, time_k },
    prefix .. "/weights", dtype)
  local context = batch_matmul(graph, weights, value, prefix .. "/context",
    dtype, false)
  return context, weights
end

-- Multi-head scaled dot-product attention.  Inputs are rank-3
-- [batch, time, features]; query_shape/key_shape/value_shape are required.
-- Returns the projected context and per-head attention weights.
function Layers.multi_head_attention(graph, query, key, value, options)
  options = options or {}
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "multi_head_attention"
  local heads = options.num_heads or 8
  local key_dim = options.key_dim or 64
  local value_dim = options.value_dim or key_dim
  local output_dim = options.output_dim or options.query_shape and
    options.query_shape[2] or key_dim
  if type(heads) ~= "number" or heads % 1 ~= 0 or heads < 1 then
    error("multi_head_attention num_heads must be a positive integer", 3)
  end
  local query_shape = options.query_shape
  local key_shape = options.key_shape
  local value_shape = options.value_shape or key_shape
  if type(query_shape) ~= "table" or #query_shape ~= 2 or
      type(key_shape) ~= "table" or #key_shape ~= 2 or
      type(value_shape) ~= "table" or #value_shape ~= 2 then
    error("multi_head_attention requires query/key/value shapes", 3)
  end
  local time_q, feature_q = query_shape[1], query_shape[2]
  local time_k, feature_k = key_shape[1], key_shape[2]
  local time_v, feature_v = value_shape[1], value_shape[2]
  if time_k ~= time_v then
    error("multi_head_attention key and value time sizes differ", 3)
  end

  local q, q_vars, q_init = project_sequence(graph, query, feature_q, time_q,
    heads * key_dim, prefix .. "/query", dtype)
  local k, k_vars, k_init = project_sequence(graph, key, feature_k, time_k,
    heads * key_dim, prefix .. "/key", dtype)
  local v, v_vars, v_init = project_sequence(graph, value, feature_v, time_v,
    heads * value_dim, prefix .. "/value", dtype)

  q = tf.reshape(graph, q, { -1, time_q, heads, key_dim },
    prefix .. "/query_split", dtype)
  k = tf.reshape(graph, k, { -1, time_k, heads, key_dim },
    prefix .. "/key_split", dtype)
  v = tf.reshape(graph, v, { -1, time_v, heads, value_dim },
    prefix .. "/value_split", dtype)
  q = transpose_heads(graph, q, { 0, 2, 1, 3 },
    { -1, heads, time_q, key_dim }, prefix .. "/query_heads", dtype)
  k = transpose_heads(graph, k, { 0, 2, 1, 3 },
    { -1, heads, time_k, key_dim }, prefix .. "/key_heads", dtype)
  v = transpose_heads(graph, v, { 0, 2, 1, 3 },
    { -1, heads, time_v, value_dim }, prefix .. "/value_heads", dtype)

  local scores = batch_matmul(graph, q, k, prefix .. "/scores", dtype, true)
  local scale = 1 / math.sqrt(key_dim)
  scores = tf.mul(graph, scores, tf.constant(graph, scale, prefix .. "/scale",
    dtype), prefix .. "/scaled", dtype)
  local mask = options.mask
  if options.causal then
    local values = {}
    for i = 1, time_q do
      values[i] = {}
      for j = 1, time_k do values[i][j] = j <= i and 0 or -1e9 end
    end
    mask = tf.constant(graph, values, prefix .. "/causal", dtype)
  end
  if mask ~= nil then
    scores = tf.add(graph, scores, mask, prefix .. "/masked", dtype)
  end
  local flat = tf.reshape(graph, scores, { -1, time_k }, prefix .. "/flat",
    dtype)
  local probabilities = tf.nn.softmax(graph, flat, prefix .. "/softmax", dtype)
  local weights = tf.reshape(graph, probabilities,
    { -1, heads, time_q, time_k }, prefix .. "/weights", dtype)
  local context = batch_matmul(graph, weights, v, prefix .. "/context", dtype,
    false)
  context = transpose_heads(graph, context, { 0, 2, 1, 3 },
    { -1, time_q, heads * value_dim }, prefix .. "/context_heads", dtype)
  local output, o_vars, o_init = project_sequence(graph, context,
    heads * value_dim, time_q, output_dim, prefix .. "/output", dtype)
  local variables, initializers = {}, {}
  for _, group in ipairs({ q_vars, k_vars, v_vars, o_vars }) do
    for _, variable in ipairs(group) do variables[#variables + 1] = variable end
  end
  for _, group in ipairs({ q_init, k_init, v_init, o_init }) do
    for _, initializer in ipairs(group) do
      initializers[#initializers + 1] = initializer
    end
  end
  return {
    output = output, weights = weights, variables = variables,
    initializers = initializers, num_heads = heads, key_dim = key_dim,
    value_dim = value_dim, output_dim = output_dim, dtype = dtype,
  }
end

-- Sinusoidal positional encoding added to a [batch, time, features] tensor.
function Layers.positional_encoding(graph, input, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error("positional_encoding requires input_shape = { time, features }", 3)
  end
  local time, features = shape[1], shape[2]
  if features % 2 ~= 0 then
    error("positional_encoding requires an even feature count", 3)
  end
  local values = {}
  for position = 0, time - 1 do
    values[position + 1] = {}
    for index = 0, features - 1 do
      local pair = math.floor(index / 2)
      local angle = position / (10000 ^ (2 * pair / features))
      values[position + 1][index + 1] =
        (index % 2 == 0) and math.sin(angle) or math.cos(angle)
    end
  end
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local encoding = tf.constant(graph, values, (options.name or
    "positional_encoding") .. "/table", dtype)
  return {
    output = tf.add(graph, input, encoding, (options.name or
      "positional_encoding") .. "/output", dtype),
    variables = {}, initializers = {},
  }
end

-- Pre-norm transformer block: attention + residual + layer norm, then a
-- two-layer feed-forward + residual + layer norm.
function Layers.transformer_block(graph, input, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error("transformer_block requires input_shape = { time, features }", 3)
  end
  local time, features = shape[1], shape[2]
  local heads = options.num_heads or 4
  local key_dim = options.key_dim or math.max(1, math.floor(features / heads))
  local ff_dim = options.ff_dim or features * 4
  local dtype = options.dtype or "float32"
  local prefix = options.name or "transformer_block"
  local tf = require("tensorflow")

  local attention = Layers.multi_head_attention(graph, input, input, input, {
    query_shape = { time, features }, key_shape = { time, features },
    num_heads = heads, key_dim = key_dim, output_dim = features,
    causal = options.causal, mask = options.mask,
    dtype = dtype, name = prefix .. "/attention",
  })
  local first_residual = tf.add(graph, input, attention.output,
    prefix .. "/attention_residual", dtype)
  local first_norm = Layers.layer_normalization(graph, first_residual, {
    normalized_shape = { features }, dtype = dtype,
    name = prefix .. "/attention_norm",
  })

  local ff, ff1_vars, ff1_init = project_sequence(graph, first_norm.output,
    features, time, ff_dim, prefix .. "/ff1", dtype)
  ff = tf.nn.relu(graph, ff, prefix .. "/ff1_relu", dtype)
  local ff2, ff2_vars, ff2_init = project_sequence(graph, ff, ff_dim, time,
    features, prefix .. "/ff2", dtype)
  ff = ff2
  local second_residual = tf.add(graph, first_norm.output, ff,
    prefix .. "/ff_residual", dtype)
  local second_norm = Layers.layer_normalization(graph, second_residual, {
    normalized_shape = { features }, dtype = dtype,
    name = prefix .. "/ff_norm",
  })

  local variables, initializers = {}, {}
  for _, group in ipairs({ attention.variables, first_norm.variables, ff1_vars,
    ff2_vars, second_norm.variables }) do
    for _, variable in ipairs(group) do variables[#variables + 1] = variable end
  end
  for _, group in ipairs({ attention.initializers, first_norm.initializers,
    ff1_init, ff2_init, second_norm.initializers }) do
    for _, initializer in ipairs(group) do
      initializers[#initializers + 1] = initializer
    end
  end
  return {
    output = second_norm.output, variables = variables,
    initializers = initializers, dtype = dtype,
  }
end

local function dynamic_zeros(graph, batch_size, width, dtype, name)
  local tf = require("tensorflow")
  local shape_desc = graph:new_operation("Pack", name .. "/shape")
  shape_desc:add_inputs({ batch_size, tf.constant(graph, width,
    name .. "/width", "int32") })
  shape_desc:set_type("T", "int32")
  shape_desc:set_int("axis", 0)
  shape_desc:set_int("N", 2)
  local desc = graph:new_operation("Fill", name)
  desc:add_input(shape_desc:finish())
  desc:add_input(tf.constant(graph, 0, name .. "/value", dtype))
  desc:set_type("T", dtype)
  desc:set_type("Tindex", "int32")
  return desc:finish()
end

local function pack_tensors(graph, values, axis, name, dtype)
  local desc = graph:new_operation("Pack", name)
  desc:add_inputs(values)
  desc:set_int("N", #values)
  desc:set_int("axis", axis)
  desc:set_type("T", dtype)
  return desc:finish()
end

local function batch_size_of(graph, input, name)
  local tf = require("tensorflow")
  local shape = tf.shape(graph, input, name .. "/shape", "float32")
  local gather = graph:new_operation("GatherV2", name .. "/gather")
  gather:add_input(shape)
  gather:add_input(tf.constant(graph, 0, name .. "/index", "int32"))
  gather:add_input(tf.constant(graph, 0, name .. "/axis", "int32"))
  gather:set_type("Tparams", "int32")
  gather:set_type("Tindices", "int32")
  return gather:finish()
end

local function time_slice(graph, input, index, input_dim, dtype, name)
  local tf = require("tensorflow")
  local desc = graph:new_operation("Slice", name .. "/slice")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { 0, index, 0 }, name .. "/begin",
    "int32"))
  desc:add_input(tf.constant(graph, { -1, 1, input_dim }, name .. "/size",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Index", "int32")
  return tf.reshape(graph, desc:finish(), { -1, input_dim },
    name .. "/flatten", dtype)
end

local function gate_slice(graph, gates, index, hidden, dtype, name)
  local tf = require("tensorflow")
  local desc = graph:new_operation("Slice", name)
  desc:add_input(gates)
  desc:add_input(tf.constant(graph, { 0, index * hidden }, name .. "/begin",
    "int32"))
  desc:add_input(tf.constant(graph, { -1, hidden }, name .. "/size", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Index", "int32")
  return desc:finish()
end

local function linear_gates(graph, input, hidden_states, kernel, recurrent, bias,
    input_dim, hidden, name, dtype)
  local tf = require("tensorflow")
  local projected = tf.matmul(graph, input, kernel.read, name .. "/input",
    dtype)
  local previous = tf.matmul(graph, hidden_states, recurrent.read,
    name .. "/recurrent", dtype)
  local gates = tf.add(graph, projected, previous, name .. "/sum", dtype)
  if bias ~= nil then gates = tf.add(graph, gates, bias.read, name .. "/bias", dtype) end
  return gates
end

-- Unrolled LSTM over a fixed time dimension.  Input is [batch, time, input].
-- Returns output [batch, time, hidden], final h/c, and the trainable tensors.
function Layers.lstm(graph, input, hidden, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error("lstm requires input_shape = { time, input }", 3)
  end
  local time, input_dim = shape[1], shape[2]
  local hidden_size = options.units or options.hidden_size
  if type(hidden_size) ~= "number" or hidden_size < 1 then
    error("lstm requires options.units", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "lstm"
  local tf = require("tensorflow")
  local bound = 1 / math.sqrt(hidden_size)
  local function random(rows, columns)
    local values = {}
    for r = 1, rows do
      values[r] = {}
      for c = 1, columns do values[r][c] = (math.random() * 2 - 1) * bound end
    end
    return values
  end
  local kernel = tf.variable(graph, random(input_dim, 4 * hidden_size),
    prefix .. "/kernel", { dtype = dtype })
  local recurrent = tf.variable(graph, random(hidden_size, 4 * hidden_size),
    prefix .. "/recurrent", { dtype = dtype })
  local zeros = {}
  for i = 1, 4 * hidden_size do zeros[i] = 0 end
  local bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
  local variables = { kernel, recurrent, bias }
  local initializers = { kernel.initializer, recurrent.initializer,
    bias.initializer }
  local batch_size = batch_size_of(graph, input, prefix)
  local h
  local c
  if hidden ~= nil then
    h = hidden.h
    c = hidden.c
  else
    h = dynamic_zeros(graph, batch_size, hidden_size, dtype, prefix .. "/h0")
    c = dynamic_zeros(graph, batch_size, hidden_size, dtype, prefix .. "/c0")
  end
  local outputs = {}
  for index = 1, time do
    local x = time_slice(graph, input, index - 1, input_dim, dtype,
      prefix .. "/input_" .. index)
    local gates = linear_gates(graph, x, h, kernel, recurrent, bias, input_dim,
      hidden_size, prefix .. "/gates_" .. index, dtype)
    local input_gate = tf.nn.sigmoid(graph, gate_slice(graph, gates, 0,
      hidden_size, dtype, prefix .. "/input_gate_" .. index),
      prefix .. "/input_sigmoid_" .. index, dtype)
    local forget_gate = tf.nn.sigmoid(graph, gate_slice(graph, gates, 1,
      hidden_size, dtype, prefix .. "/forget_gate_" .. index),
      prefix .. "/forget_sigmoid_" .. index, dtype)
    local cell_gate = tf.nn.tanh(graph, gate_slice(graph, gates, 2,
      hidden_size, dtype, prefix .. "/cell_gate_" .. index),
      prefix .. "/cell_tanh_" .. index, dtype)
    local output_gate = tf.nn.sigmoid(graph, gate_slice(graph, gates, 3,
      hidden_size, dtype, prefix .. "/output_gate_" .. index),
      prefix .. "/output_sigmoid_" .. index, dtype)
    c = tf.add(graph, tf.mul(graph, forget_gate, c, prefix .. "/forget_" .. index,
      dtype), tf.mul(graph, input_gate, cell_gate, prefix .. "/cell_" .. index,
      dtype), prefix .. "/c_" .. index, dtype)
    h = tf.mul(graph, output_gate, tf.nn.tanh(graph, c,
      prefix .. "/hidden_tanh_" .. index, dtype), prefix .. "/h_" .. index, dtype)
    outputs[index] = h
  end
  return {
    output = pack_tensors(graph, outputs, 1, prefix .. "/output", dtype),
    h = h, c = c, variables = variables, initializers = initializers,
    units = hidden_size, dtype = dtype,
  }
end

-- Unrolled GRU over a fixed time dimension.  Input is [batch, time, input].
function Layers.gru(graph, input, hidden_state, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error("gru requires input_shape = { time, input }", 3)
  end
  local time, input_dim = shape[1], shape[2]
  local hidden_size = options.units or options.hidden_size
  if type(hidden_size) ~= "number" or hidden_size < 1 then
    error("gru requires options.units", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "gru"
  local tf = require("tensorflow")
  local bound = 1 / math.sqrt(hidden_size)
  local function random(rows, columns)
    local values = {}
    for r = 1, rows do
      values[r] = {}
      for c = 1, columns do values[r][c] = (math.random() * 2 - 1) * bound end
    end
    return values
  end
  local kernel = tf.variable(graph, random(input_dim, 3 * hidden_size),
    prefix .. "/kernel", { dtype = dtype })
  local recurrent = tf.variable(graph, random(hidden_size, 3 * hidden_size),
    prefix .. "/recurrent", { dtype = dtype })
  local zeros = {}
  for i = 1, 3 * hidden_size do zeros[i] = 0 end
  local bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
  local variables = { kernel, recurrent, bias }
  local initializers = { kernel.initializer, recurrent.initializer,
    bias.initializer }
  local batch_size = batch_size_of(graph, input, prefix)
  local h = hidden_state or dynamic_zeros(graph, batch_size, hidden_size, dtype,
    prefix .. "/h0")
  local outputs = {}
  for index = 1, time do
    local x = time_slice(graph, input, index - 1, input_dim, dtype,
      prefix .. "/input_" .. index)
    local projected = tf.add(graph, tf.matmul(graph, x, kernel.read,
      prefix .. "/input_gates_" .. index, dtype), bias.read,
      prefix .. "/input_bias_" .. index, dtype)
    local previous = tf.matmul(graph, h, recurrent.read,
      prefix .. "/recurrent_gates_" .. index, dtype)
    local input_r = gate_slice(graph, projected, 0, hidden_size, dtype,
      prefix .. "/input_r_" .. index)
    local input_z = gate_slice(graph, projected, 1, hidden_size, dtype,
      prefix .. "/input_z_" .. index)
    local input_n = gate_slice(graph, projected, 2, hidden_size, dtype,
      prefix .. "/input_n_" .. index)
    local hidden_r = gate_slice(graph, previous, 0, hidden_size, dtype,
      prefix .. "/hidden_r_" .. index)
    local hidden_z = gate_slice(graph, previous, 1, hidden_size, dtype,
      prefix .. "/hidden_z_" .. index)
    local hidden_n = gate_slice(graph, previous, 2, hidden_size, dtype,
      prefix .. "/hidden_n_" .. index)
    local reset = tf.nn.sigmoid(graph, tf.add(graph, input_r, hidden_r,
      prefix .. "/reset_sum_" .. index, dtype), prefix .. "/reset_" .. index,
      dtype)
    local update = tf.nn.sigmoid(graph, tf.add(graph, input_z, hidden_z,
      prefix .. "/update_sum_" .. index, dtype), prefix .. "/update_" .. index,
      dtype)
    local candidate = tf.nn.tanh(graph, tf.add(graph, input_n,
      tf.mul(graph, reset, hidden_n, prefix .. "/reset_hidden_" .. index,
        dtype), prefix .. "/candidate_sum_" .. index, dtype),
      prefix .. "/candidate_" .. index, dtype)
    h = tf.add(graph, tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
      prefix .. "/one_" .. index, dtype), update, prefix .. "/keep_" .. index,
      dtype), candidate, prefix .. "/new_" .. index, dtype), tf.mul(graph,
      update, h, prefix .. "/old_" .. index, dtype), prefix .. "/h_" .. index,
      dtype)
    outputs[index] = h
  end
  return {
    output = pack_tensors(graph, outputs, 1, prefix .. "/output", dtype),
    h = h, variables = variables, initializers = initializers,
    units = hidden_size, dtype = dtype,
  }
end

function Layers.activation(graph, input, activation, options)
  options = options or {}
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "activation"
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    return { output = fn(graph, input, prefix, dtype), variables = {},
      initializers = {} }
  elseif type(activation) == "function" then
    return { output = activation(graph, input, prefix, dtype),
      variables = {}, initializers = {} }
  end
  error("activation layer requires an activation name or function", 3)
end

function Layers.flatten(graph, input, input_size, options)
  options = options or {}
  if type(input_size) ~= "number" or input_size < 1 then
    error("flatten requires a positive input_size", 3)
  end
  local tf = require("tensorflow")
  local output = tf.reshape(graph, input, { -1, input_size },
    options.name or "flatten", options.dtype or "float32")
  return {
    output = output,
    input_size = input_size,
    variables = {},
    initializers = {},
    dtype = options.dtype or "float32",
  }
end

function Layers.reshape(graph, input, shape, options)
  options = options or {}
  if type(shape) ~= "table" or #shape == 0 then
    error("reshape requires a non-empty target shape", 3)
  end
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "reshape"
  local desc = graph:new_operation("Reshape", prefix .. "/reshape")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, shape, prefix .. "/shape", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tshape", "int32")
  return { output = desc:finish(), variables = {}, initializers = {},
    shape = shape }
end

function Layers.permute(graph, input, perm, options)
  options = options or {}
  if type(perm) ~= "table" or #perm == 0 then
    error("permute requires a permutation list", 3)
  end
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "permute"
  local desc = graph:new_operation("Transpose", prefix .. "/transpose")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, perm, prefix .. "/perm", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tperm", "int32")
  return { output = desc:finish(), variables = {}, initializers = {},
    perm = perm }
end

function Layers.upsampling2d(graph, input, scale, options)
  options = options or {}
  local scale_h, scale_w = scale, scale
  if type(scale) == "table" then scale_h, scale_w = scale[1], scale[2] end
  if type(scale_h) ~= "number" or type(scale_w) ~= "number" or
      scale_h < 1 or scale_w < 1 then
    error("upsampling2d requires a positive scale", 3)
  end
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "upsampling2d"
  local input_shape = options.input_shape
  if type(input_shape) ~= "table" or #input_shape ~= 3 then
    error("upsampling2d requires options.input_shape = {h, w, c}", 3)
  end
  local size = tf.constant(graph,
    { math.floor(input_shape[1] * scale_h), math.floor(input_shape[2] * scale_w) },
    prefix .. "/size", "int32")
  local desc = graph:new_operation("ResizeNearestNeighbor",
    prefix .. "/resize")
  desc:add_input(input)
  desc:add_input(size)
  desc:set_type("T", dtype)
  desc:set_bool("align_corners", false)
  desc:set_bool("half_pixel_centers", false)
  return { output = desc:finish(), variables = {}, initializers = {},
    scale = { scale_h, scale_w } }
end

function Layers.upsampling3d(graph, input, scale, options)
  options = options or {}
  local scale_d, scale_h, scale_w = scale, scale, scale
  if type(scale) == "table" then
    scale_d, scale_h, scale_w = scale[1], scale[2], scale[3]
  end
  if type(scale_d) ~= "number" or type(scale_h) ~= "number" or
      type(scale_w) ~= "number" or scale_d < 1 or scale_h < 1 or scale_w < 1 or
      scale_d % 1 ~= 0 or scale_h % 1 ~= 0 or scale_w % 1 ~= 0 then
    error("upsampling3d requires positive integer scales", 3)
  end
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error("upsampling3d requires input_shape = { d, h, w, c }", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "upsampling3d"
  local tf = require("tensorflow")
  local expanded = tf.reshape(graph, input,
    { -1, shape[1], 1, shape[2], 1, shape[3], 1, shape[4] },
    prefix .. "/expand", dtype)
  local desc = graph:new_operation("Tile", prefix .. "/tile")
  desc:add_input(expanded)
  desc:add_input(tf.constant(graph,
    { 1, 1, scale_d, 1, scale_h, 1, scale_w, 1 }, prefix .. "/multiples",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tmultiples", "int32")
  local tiled = desc:finish()
  local output = tf.reshape(graph, tiled,
    { -1, shape[1] * scale_d, shape[2] * scale_h, shape[3] * scale_w,
      shape[4] }, prefix .. "/output", dtype)
  return {
    output = output, variables = {}, initializers = {},
    output_shape = { shape[1] * scale_d, shape[2] * scale_h,
      shape[3] * scale_w, shape[4] },
  }
end

function Layers.zero_padding2d(graph, input, padding, options)
  options = options or {}
  local top, bottom, left, right
  if type(padding) == "number" then
    top, bottom, left, right = padding, padding, padding, padding
  elseif type(padding) == "table" then
    top, bottom, left, right = padding[1], padding[2], padding[3], padding[4]
  end
  if not top or not bottom or not left or not right then
    error("zero_padding2d requires a number or {top, bottom, left, right}", 3)
  end
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "zero_padding2d"
  local paddings = tf.constant(graph,
    { { 0, 0 }, { top, bottom }, { left, right }, { 0, 0 } },
    prefix .. "/paddings", "int32")
  local desc = graph:new_operation("Pad", prefix .. "/pad")
  desc:add_input(input)
  desc:add_input(paddings)
  desc:set_type("T", dtype)
  desc:set_type("Tpaddings", "int32")
  return { output = desc:finish(), variables = {}, initializers = {},
    padding = { top, bottom, left, right } }
end

function Layers.depthwise_conv2d(graph, input, multiplier, kernel_size, options)
  options = options or {}
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("depthwise_conv2d requires options.in_channels", 3)
  end
  multiplier = multiplier or 1
  local kernel_h, kernel_w = kernel_size, kernel_size
  if type(kernel_size) == "table" then
    kernel_h, kernel_w = kernel_size[1], kernel_size[2]
  end
  local stride_h, stride_w = options.stride or 1, options.stride or 1
  if type(options.stride) == "table" then
    stride_h, stride_w = options.stride[1], options.stride[2]
  end
  local dilation_h, dilation_w = options.dilation or 1, options.dilation or 1
  if type(options.dilation) == "table" then
    dilation_h, dilation_w = options.dilation[1], options.dilation[2]
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "depthwise_conv2d"
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (kernel_h * kernel_w * in_channels))
  local values = {}
  for y = 1, kernel_h do
    values[y] = {}
    for x = 1, kernel_w do
      values[y][x] = {}
      for c = 1, in_channels do
        values[y][x][c] = {}
        for m = 1, multiplier do
          values[y][x][c][m] = (math.random() * 2 - 1) * bound
        end
      end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local desc = graph:new_operation("DepthwiseConv2dNative",
    prefix .. "/conv")
  desc:add_input(input)
  desc:add_input(weight.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, stride_h, stride_w, 1 })
  desc:set_string("padding", options.padding or "SAME")
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, dilation_h, dilation_w, 1 })
  local output = desc:finish()
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  local channels = in_channels * multiplier
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, channels do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  elseif type(activation) == "function" then
    output = activation(graph, output, prefix .. "/activation", dtype)
  end
  return {
    output = output, weight = weight, bias = bias, variables = variables,
    initializers = initializers, channels = channels,
    kernel_size = { kernel_h, kernel_w }, dtype = dtype,
  }
end

function Layers.global_max_pool1d(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "global_max_pool1d"
  local desc = graph:new_operation("Max", prefix .. "/max")
  desc:add_input(input)
  desc:add_input(require("tensorflow").constant(graph, { 1 },
    prefix .. "/axes", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tidx", "int32")
  desc:set_bool("keep_dims", false)
  return { output = desc:finish(), variables = {}, initializers = {} }
end

function Layers.dropout(graph, input, rate, options)
  options = options or {}
  rate = rate or 0.5
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error("dropout rate must be in [0, 1)", 3)
  end
  local training = options.training
  if training == false then return { output = input } end
  local tf = require("tensorflow")
  local prefix = options.name or "dropout"
  local dtype = options.dtype or "float32"
  local keep = 1 - rate
  local shape = tf.shape(graph, input, prefix .. "/shape")
  local random = graph:new_operation("RandomUniform", prefix .. "/random")
  random:add_input(shape)
  random:set_type("dtype", dtype)
  random:set_int("seed", options.seed or 0)
  random:set_int("seed2", options.seed2 or 0)
  local noise = random:finish()
  local threshold = tf.constant(graph, keep, prefix .. "/keep", dtype)
  local less = graph:new_operation("Less", prefix .. "/mask")
  less:add_input(noise)
  less:add_input(threshold)
  less:set_type("T", dtype)
  local mask = less:finish()
  local cast = graph:new_operation("Cast", prefix .. "/cast")
  cast:add_input(mask)
  cast:set_type("SrcT", "bool")
  cast:set_type("DstT", dtype)
  local scale = cast:finish()
  local scaled = tf.mul(graph, input, scale, prefix .. "/scale", dtype)
  local dropped = tf.div(graph, scaled, tf.constant(graph, keep,
    prefix .. "/divide_by", dtype), prefix .. "/dropped", dtype)
  if type(training) == "table" and training.oper ~= nil then
    local cast_training = graph:new_operation("Cast", prefix .. "/training")
    cast_training:add_input(training)
    cast_training:set_type("SrcT", "bool")
    cast_training:set_type("DstT", dtype)
    local gate = cast_training:finish()
    local delta = tf.sub(graph, dropped, input, prefix .. "/delta", dtype)
    local gated = tf.mul(graph, gate, delta, prefix .. "/gate", dtype)
    return { output = tf.add(graph, input, gated, prefix .. "/output", dtype) }
  end
  return { output = dropped }
end
function Layers.embedding(graph, input, input_dim, output_dim, options)
  options = options or {}
  if type(input_dim) ~= "number" or type(output_dim) ~= "number" or
      input_dim < 1 or output_dim < 1 then
    error("embedding requires positive input and output dimensions", 3)
  end
  local tf = require("tensorflow")
  local prefix = options.name or "embedding"
  local dtype = options.dtype or "float32"
  local indices_dtype = options.indices_dtype or "int32"
  local bound = 1 / math.sqrt(output_dim)
  local values = random_uniform(input_dim, output_dim, bound)
  if options.padding_idx ~= nil then
    local padding = options.padding_idx
    if type(padding) ~= "number" or padding % 1 ~= 0 or
        padding < 0 or padding >= input_dim then
      error("embedding padding_idx must be an integer in [0, input_dim)", 3)
    end
    for column = 1, output_dim do values[padding + 1][column] = 0 end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local axis = tf.constant(graph, 0, prefix .. "/axis", "int32")
  local desc = graph:new_operation("GatherV2", prefix .. "/gather")
  desc:add_input(weight.read)
  desc:add_input(input)
  desc:add_input(axis)
  desc:set_type("Tparams", dtype)
  desc:set_type("Tindices", indices_dtype)
  desc:set_int("batch_dims", 0)
  return {
    output = desc:finish(),
    weight = weight,
    variables = { weight },
    initializers = { weight.initializer },
    input_dim = input_dim,
    output_dim = output_dim,
    dtype = dtype,
  }
end

function Layers.sequential(graph, input, definitions, input_size)
  local layers = {}
  for i, definition in ipairs(definitions) do
    local options = definition.options or {}
    options.input_size = options.input_size or
      (i == 1 and input_size or layers[i - 1].units)
    options.name = options.name or ("layer_" .. i)
    local layer = Layers.dense(graph, input, definition.units, options)
    layers[#layers + 1] = layer
    input = layer.output
  end
  return layers
end

local function layer_input_shape(graph, input, options, rank, label)
  local shape = options.input_shape
  if shape == nil then
    local full = graph:shape(input)
    if full == nil or #full ~= rank + 1 then
      error(label .. " requires options.input_shape", 3)
    end
    shape = {}
    for i = 2, #full do shape[#shape + 1] = full[i] end
  end
  if type(shape) ~= "table" or #shape ~= rank then
    error(label .. " input_shape has the wrong rank", 3)
  end
  return shape
end

function Layers.zero_padding1d(graph, input, padding, options)
  options = options or {}
  local left, right = padding, padding
  if type(padding) == "table" then left, right = padding[1], padding[2] end
  if type(left) ~= "number" or type(right) ~= "number" or left < 0 or
      right < 0 then
    error("zero_padding1d requires non-negative padding", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "zero_padding1d"
  local tf = require("tensorflow")
  local desc = graph:new_operation("Pad", prefix .. "/pad")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { { 0, 0 }, { left, right }, { 0, 0 } },
    prefix .. "/paddings", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tpaddings", "int32")
  return { output = desc:finish(), variables = {}, initializers = {},
    padding = { left, right } }
end

function Layers.cropping1d(graph, input, cropping, options)
  options = options or {}
  local left, right = 0, 0
  if type(cropping) == "number" then left, right = cropping, cropping
  elseif type(cropping) == "table" then
    left, right = cropping[1], cropping[2]
  end
  if type(left) ~= "number" or type(right) ~= "number" or left < 0 or
      right < 0 then
    error("cropping1d requires non-negative cropping", 3)
  end
  local shape = layer_input_shape(graph, input, options, 2, "cropping1d")
  local steps = shape[1]
  if left + right >= steps then
    error("cropping1d removes the whole sequence", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cropping1d"
  local tf = require("tensorflow")
  local output = tf.slice(graph, input, { 0, left, 0 },
    { -1, steps - left - right, -1 }, prefix .. "/slice", dtype)
  return { output = output, variables = {}, initializers = {},
    cropping = { left, right },
    output_shape = { steps - left - right, shape[2] } }
end

function Layers.upsampling1d(graph, input, size, options)
  options = options or {}
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("upsampling1d requires a positive integer size", 3)
  end
  local shape = layer_input_shape(graph, input, options, 2, "upsampling1d")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "upsampling1d"
  local tf = require("tensorflow")
  local expanded = tf.reshape(graph, input,
    { -1, shape[1], 1, shape[2] }, prefix .. "/expand", dtype)
  local tiled = tf.tile(graph, expanded, { 1, 1, size, 1 },
    prefix .. "/tile", dtype)
  local output = tf.reshape(graph, tiled,
    { -1, shape[1] * size, shape[2] }, prefix .. "/output", dtype)
  return { output = output, variables = {}, initializers = {},
    output_shape = { shape[1] * size, shape[2] }, scale = size }
end

function Layers.cropping2d(graph, input, cropping, options)
  options = options or {}
  local top, bottom, left, right = 0, 0, 0, 0
  if type(cropping) == "number" then
    top, bottom, left, right = cropping, cropping, cropping, cropping
  elseif type(cropping) == "table" then
    top, bottom, left, right = cropping[1], cropping[2], cropping[3],
      cropping[4]
  end
  for label, value in pairs({ top = top, bottom = bottom, left = left,
      right = right }) do
    if type(value) ~= "number" or value < 0 then
      error("cropping2d " .. label .. " must be non-negative", 3)
    end
  end
  local shape = layer_input_shape(graph, input, options, 3, "cropping2d")
  local height, width = shape[1], shape[2]
  if top + bottom >= height or left + right >= width then
    error("cropping2d removes the whole image", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cropping2d"
  local tf = require("tensorflow")
  local output = tf.slice(graph, input, { 0, top, left, 0 },
    { -1, height - top - bottom, width - left - right, -1 },
    prefix .. "/slice", dtype)
  return { output = output, variables = {}, initializers = {},
    cropping = { top, bottom, left, right },
    output_shape = { height - top - bottom, width - left - right, shape[3] } }
end

function Layers.zero_padding3d(graph, input, padding, options)
  options = options or {}
  local d0, d1, h0, h1, w0, w1
  if type(padding) == "number" then
    d0, d1, h0, h1, w0, w1 = padding, padding, padding, padding, padding,
      padding
  elseif type(padding) == "table" then
    d0, d1, h0, h1, w0, w1 = padding[1], padding[2], padding[3], padding[4],
      padding[5], padding[6]
  end
  for label, value in pairs({ d0 = d0, d1 = d1, h0 = h0, h1 = h1, w0 = w0,
      w1 = w1 }) do
    if type(value) ~= "number" or value < 0 then
      error("zero_padding3d " .. label .. " must be non-negative", 3)
    end
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "zero_padding3d"
  local tf = require("tensorflow")
  local desc = graph:new_operation("Pad", prefix .. "/pad")
  desc:add_input(input)
  desc:add_input(tf.constant(graph, {
    { 0, 0 }, { d0, d1 }, { h0, h1 }, { w0, w1 }, { 0, 0 },
  }, prefix .. "/paddings", "int32"))
  desc:set_type("T", dtype)
  desc:set_type("Tpaddings", "int32")
  return { output = desc:finish(), variables = {}, initializers = {},
    padding = { d0, d1, h0, h1, w0, w1 } }
end

local function dropout_mask(graph, shape, rate, seed, prefix, dtype)
  local tf = require("tensorflow")
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error(prefix .. " rate must be in [0, 1)", 3)
  end
  if type(shape) ~= "table" or #shape == 0 then
    error(prefix .. " requires a static shape", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error(prefix .. " seed must contain two integers", 3)
  end
  local uniform = tf.stateless_uniform(graph, shape, seed,
    prefix .. "/uniform", dtype)
  local threshold = tf.constant(graph, rate, prefix .. "/rate", dtype)
  local keep = tf.greater(graph, uniform, threshold, prefix .. "/keep")
  local mask = tf.cast(graph, keep, "bool", dtype, prefix .. "/mask")
  local scale = tf.constant(graph, 1 / (1 - rate), prefix .. "/scale", dtype)
  return tf.mul(graph, mask, scale, prefix .. "/scaled", dtype)
end

function Layers.gaussian_noise(graph, input, stddev, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "gaussian_noise"
  if type(stddev) ~= "number" or stddev < 0 then
    error("gaussian_noise stddev must be non-negative", 3)
  end
  if options.training == false then
    return { output = input, variables = {}, initializers = {} }
  end
  local shape = graph:shape(input)
  if shape == nil then error("gaussian_noise requires a static shape", 3) end
  local tf = require("tensorflow")
  local noise = tf.stateless_normal(graph, shape, options.seed or { 1, 2 },
    prefix .. "/noise", dtype, 0, stddev)
  return { output = tf.add(graph, input, noise, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.gaussian_dropout(graph, input, rate, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "gaussian_dropout"
  if options.training == false then
    return { output = input, variables = {}, initializers = {} }
  end
  local shape = graph:shape(input)
  if shape == nil then error("gaussian_dropout requires a static shape", 3) end
  local tf = require("tensorflow")
  local mask = dropout_mask(graph, shape, rate, options.seed or { 1, 2 },
    prefix, dtype)
  return { output = tf.mul(graph, input, mask, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.spatial_dropout1d(graph, input, rate, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "spatial_dropout1d"
  if options.training == false then
    return { output = input, variables = {}, initializers = {} }
  end
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 3 then
    error("spatial_dropout1d expects a static 3-D shape", 3)
  end
  local mask_shape = { shape[1], 1, shape[3] }
  local tf = require("tensorflow")
  local mask = dropout_mask(graph, mask_shape, rate, options.seed or { 1, 2 },
    prefix, dtype)
  return { output = tf.mul(graph, input, mask, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.spatial_dropout2d(graph, input, rate, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "spatial_dropout2d"
  if options.training == false then
    return { output = input, variables = {}, initializers = {} }
  end
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 4 then
    error("spatial_dropout2d expects a static 4-D shape", 3)
  end
  local mask_shape = { shape[1], 1, 1, shape[4] }
  local tf = require("tensorflow")
  local mask = dropout_mask(graph, mask_shape, rate, options.seed or { 1, 2 },
    prefix, dtype)
  return { output = tf.mul(graph, input, mask, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.alpha_dropout(graph, input, rate, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "alpha_dropout"
  if options.training == false then
    return { output = input, variables = {}, initializers = {} }
  end
  local shape = graph:shape(input)
  if shape == nil then error("alpha_dropout requires a static shape", 3) end
  local tf = require("tensorflow")
  local mask = dropout_mask(graph, shape, rate, options.seed or { 1, 2 },
    prefix, dtype)
  local alpha = tf.constant(graph, -1.7580993408473766,
    prefix .. "/alpha", dtype)
  local one = tf.constant(graph, 1, prefix .. "/one", dtype)
  local dropped = tf.sub(graph, one, mask, prefix .. "/dropped", dtype)
  local shifted = tf.add(graph, tf.mul(graph, input, mask,
    prefix .. "/kept", dtype), tf.mul(graph, alpha, dropped,
    prefix .. "/alpha_dropped", dtype), prefix .. "/shifted", dtype)
  local scale = tf.constant(graph, 1.0507009873554805,
    prefix .. "/alpha_scale", dtype)
  return { output = tf.mul(graph, shifted, scale, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

local function merge_inputs(inputs, label)
  if type(inputs) ~= "table" or #inputs == 0 then
    error(label .. " expects a non-empty input list", 3)
  end
  for i, input in ipairs(inputs) do
    if type(input) ~= "table" then
      error(label .. " input " .. i .. " must be a tensor", 3)
    end
  end
  return inputs
end

function Layers.add(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "add")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "add"
  local tf = require("tensorflow")
  local output = inputs[1]
  for i = 2, #inputs do
    output = tf.add(graph, output, inputs[i], prefix .. "/sum_" .. i, dtype)
  end
  return { output = output, variables = {}, initializers = {} }
end

function Layers.subtract(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "subtract")
  if #inputs ~= 2 then
    error("subtract expects exactly two inputs", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "subtract"
  local tf = require("tensorflow")
  return { output = tf.sub(graph, inputs[1], inputs[2], prefix .. "/output",
    dtype), variables = {}, initializers = {} }
end

function Layers.multiply(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "multiply")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "multiply"
  local tf = require("tensorflow")
  local output = inputs[1]
  for i = 2, #inputs do
    output = tf.mul(graph, output, inputs[i], prefix .. "/product_" .. i,
      dtype)
  end
  return { output = output, variables = {}, initializers = {} }
end

function Layers.average(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "average")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "average"
  local tf = require("tensorflow")
  local output = inputs[1]
  for i = 2, #inputs do
    output = tf.add(graph, output, inputs[i], prefix .. "/sum_" .. i, dtype)
  end
  local count = tf.constant(graph, #inputs, prefix .. "/count", dtype)
  return { output = tf.div(graph, output, count, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.concatenate(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "concatenate")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "concatenate"
  local axis = options.axis or -1
  local tf = require("tensorflow")
  return { output = tf.concat(graph, inputs, axis, prefix .. "/output",
    dtype), variables = {}, initializers = {} }
end

function Layers.maximum(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "maximum")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "maximum"
  local tf = require("tensorflow")
  local output = inputs[1]
  for i = 2, #inputs do
    output = tf.maximum(graph, output, inputs[i], prefix .. "/max_" .. i,
      dtype)
  end
  return { output = output, variables = {}, initializers = {} }
end

function Layers.minimum(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "minimum")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "minimum"
  local tf = require("tensorflow")
  local output = inputs[1]
  for i = 2, #inputs do
    output = tf.minimum(graph, output, inputs[i], prefix .. "/min_" .. i,
      dtype)
  end
  return { output = output, variables = {}, initializers = {} }
end

function Layers.dot(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "dot")
  if #inputs ~= 2 then
    error("dot expects exactly two inputs", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "dot"
  local tf = require("tensorflow")
  local product = tf.mul(graph, inputs[1], inputs[2], prefix .. "/product",
    dtype)
  local output = tf.reduce_sum(graph, product, { 1 }, prefix .. "/output",
    dtype, true)
  return { output = output, variables = {}, initializers = {} }
end

function Layers.cosine_similarity(graph, inputs, options)
  options = options or {}
  merge_inputs(inputs, "cosine_similarity")
  if #inputs ~= 2 then
    error("cosine_similarity expects exactly two inputs", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cosine_similarity"
  local tf = require("tensorflow")
  local product = tf.mul(graph, inputs[1], inputs[2], prefix .. "/product",
    dtype)
  local dot = tf.reduce_sum(graph, product, { 1 }, prefix .. "/dot", dtype,
    true)
  local norm_a = tf.norm(graph, inputs[1], { 1 }, "l2",
    prefix .. "/norm_a", dtype)
  local norm_b = tf.norm(graph, inputs[2], { 1 }, "l2",
    prefix .. "/norm_b", dtype)
  local norms = tf.mul(graph, norm_a, norm_b, prefix .. "/norms", dtype)
  local epsilon = tf.constant(graph, options.epsilon or 1e-7,
    prefix .. "/epsilon", dtype)
  local denominator = tf.maximum(graph, norms, epsilon,
    prefix .. "/denominator", dtype)
  return { output = tf.div(graph, dot, denominator, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.cropping3d(graph, input, cropping, options)
  options = options or {}
  local values
  if type(cropping) == "number" then
    values = { cropping, cropping, cropping, cropping, cropping, cropping }
  elseif type(cropping) == "table" then
    values = cropping
  end
  if type(values) ~= "table" or #values ~= 6 then
    error("cropping3d requires a number or six crop values", 3)
  end
  for i = 1, 6 do
    if type(values[i]) ~= "number" or values[i] < 0 then
      error("cropping3d crop values must be non-negative", 3)
    end
  end
  local shape = layer_input_shape(graph, input, options, 4, "cropping3d")
  local depth, height, width = shape[1], shape[2], shape[3]
  if values[1] + values[2] >= depth or values[3] + values[4] >= height or
      values[5] + values[6] >= width then
    error("cropping3d removes the whole volume", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cropping3d"
  local tf = require("tensorflow")
  local output = tf.slice(graph, input,
    { 0, values[1], values[3], values[5], 0 },
    { -1, depth - values[1] - values[2], height - values[3] - values[4],
      width - values[5] - values[6], -1 }, prefix .. "/slice", dtype)
  return { output = output, variables = {}, initializers = {},
    cropping = values,
    output_shape = { depth - values[1] - values[2],
      height - values[3] - values[4], width - values[5] - values[6],
      shape[4] } }
end

function Layers.global_sum_pool1d(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "global_sum_pool1d"
  return {
    output = require("tensorflow").reduce_sum(graph, input, { 1 },
      prefix .. "/sum", dtype, false),
    variables = {}, initializers = {},
  }
end

function Layers.global_sum_pool2d(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "global_sum_pool2d"
  return {
    output = require("tensorflow").reduce_sum(graph, input, { 1, 2 },
      prefix .. "/sum", dtype, false),
    variables = {}, initializers = {},
  }
end

function Layers.global_sum_pool3d(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "global_sum_pool3d"
  return {
    output = require("tensorflow").reduce_sum(graph, input, { 1, 2, 3 },
      prefix .. "/sum", dtype, false),
    variables = {}, initializers = {},
  }
end

function Layers.identity(_graph, input)
  return { output = input, variables = {}, initializers = {} }
end

function Layers.scale(graph, input, factor, options)
  options = options or {}
  if type(factor) ~= "number" then
    error("scale factor must be a number", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "scale"
  local api = require("tensorflow")
  return {
    output = api.mul(graph, input,
      api.constant(graph, factor, prefix .. "/factor", dtype), prefix, dtype),
    variables = {}, initializers = {},
  }
end

function Layers.spatial_dropout3d(graph, input, rate, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "spatial_dropout3d"
  if options.training == false then
    return { output = input, variables = {}, initializers = {} }
  end
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 5 then
    error("spatial_dropout3d expects a static 5-D shape", 3)
  end
  local mask_shape = { shape[1], 1, 1, 1, shape[5] }
  local tf = require("tensorflow")
  local mask = dropout_mask(graph, mask_shape, rate, options.seed or { 1, 2 },
    prefix, dtype)
  return { output = tf.mul(graph, input, mask, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.depthwise_conv1d(graph, input, multiplier, kernel_size, options)
  options = options or {}
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("depthwise_conv1d requires options.in_channels", 3)
  end
  if type(multiplier) ~= "number" or multiplier % 1 ~= 0 or multiplier < 1 then
    error("depthwise_conv1d multiplier must be a positive integer", 3)
  end
  local kernel = kernel_size
  local stride = options.stride or 1
  local dilation = options.dilation or 1
  local dtype = options.dtype or "float32"
  local prefix = options.name or "depthwise_conv1d"
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (kernel * in_channels))
  local values = { {} }
  for k = 1, kernel do
    values[1][k] = {}
    for c = 1, in_channels do
      values[1][k][c] = {}
      for m = 1, multiplier do
        values[1][k][c][m] = (math.random() * 2 - 1) * bound
      end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local lifted = tf.expand_dims(graph, input, 1, prefix .. "/expand", dtype)
  local desc = graph:new_operation("DepthwiseConv2dNative", prefix .. "/conv")
  desc:add_input(lifted)
  desc:add_input(weight.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, 1, stride, 1 })
  desc:set_string("padding", options.padding or "SAME")
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, dilation, 1 })
  local convolved = desc:finish()
  local output = tf.squeeze(graph, convolved, 1, prefix .. "/squeeze", dtype)
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, in_channels * multiplier do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  end
  return { output = output, weight = weight, bias = bias,
    variables = variables, initializers = initializers,
    filters = in_channels * multiplier, kernel_size = kernel, dtype = dtype }
end

function Layers.separable_conv1d(graph, input, filters, kernel_size, options)
  options = options or {}
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("separable_conv1d requires options.in_channels", 3)
  end
  local multiplier = options.multiplier or 1
  local depthwise = Layers.depthwise_conv1d(graph, input, multiplier,
    kernel_size, { in_channels = in_channels, stride = options.stride,
      dilation = options.dilation, padding = options.padding, dtype = options.dtype,
      name = (options.name or "separable_conv1d") .. "/depthwise",
      use_bias = false })
  local dtype = options.dtype or "float32"
  local prefix = options.name or "separable_conv1d"
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (in_channels * multiplier + filters))
  local values = { { {} } }
  for c = 1, in_channels * multiplier do
    values[1][1][c] = {}
    for f = 1, filters do values[1][1][c][f] = (math.random() * 2 - 1) * bound end
  end
  local weight = tf.variable(graph, values, prefix .. "/pointwise",
    { dtype = dtype })
  local convolved = tf.nn.conv2d(graph, tf.expand_dims(graph, depthwise.output,
    1, prefix .. "/expand", dtype), weight.read, 1, "SAME",
    prefix .. "/pointwise_conv", dtype)
  local output = tf.squeeze(graph, convolved, 1, prefix .. "/squeeze", dtype)
  local variables = { depthwise.weight, weight }
  local initializers = { depthwise.weight.initializer, weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  local activation = options.activation
  if type(activation) == "string" then
    local fn = tf.nn[activation]
    if fn == nil then error("unknown activation '" .. activation .. "'", 3) end
    output = fn(graph, output, prefix .. "/" .. activation, dtype)
  end
  return { output = output, weight = weight, bias = bias,
    depthwise_weight = depthwise.weight, variables = variables,
    initializers = initializers, filters = filters, kernel_size = kernel_size,
    dtype = dtype }
end

function Layers.conv1d_transpose(graph, input, filters, kernel_size, options)
  options = options or {}
  local in_channels = options.in_channels
  if type(in_channels) ~= "number" or in_channels < 1 then
    error("conv1d_transpose requires options.in_channels", 3)
  end
  local kernel = kernel_size
  local stride = options.stride or 1
  local dtype = options.dtype or "float32"
  local prefix = options.name or "conv1d_transpose"
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape < 2 then
    error("conv1d_transpose requires options.input_shape = { steps, channels }", 3)
  end
  local steps = shape[1]
  local padding = string.upper(options.padding or "SAME")
  local out_steps = padding == "SAME" and steps * stride or
    (steps - 1) * stride + kernel
  local tf = require("tensorflow")
  local bound = math.sqrt(6 / (kernel * in_channels + filters))
  local values = { {} }
  for k = 1, kernel do
    values[1][k] = {}
    for f = 1, filters do
      values[1][k][f] = {}
      for c = 1, in_channels do values[1][k][f][c] = (math.random() * 2 - 1) * bound end
    end
  end
  local weight = tf.variable(graph, values, prefix .. "/weight",
    { dtype = dtype })
  local lifted = tf.expand_dims(graph, input, 1, prefix .. "/expand", dtype)
  local batch = options.batch_size or 1
  local output_shape = tf.constant(graph, { batch, 1, out_steps, filters },
    prefix .. "/output_shape", "int32")
  local desc = graph:new_operation("Conv2DBackpropInput", prefix .. "/conv")
  desc:add_input(output_shape)
  desc:add_input(weight.read)
  desc:add_input(lifted)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, 1, stride, 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  local convolved = desc:finish()
  local output = tf.squeeze(graph, convolved, 1, prefix .. "/squeeze", dtype)
  local variables, initializers = { weight }, { weight.initializer }
  local bias = nil
  if options.use_bias ~= false then
    local zeros = {}
    for i = 1, filters do zeros[i] = 0 end
    bias = tf.variable(graph, zeros, prefix .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, prefix .. "/bias_add", dtype)
  end
  return { output = output, weight = weight, bias = bias,
    variables = variables, initializers = initializers, filters = filters,
    kernel_size = kernel, dtype = dtype, output_shape = { out_steps, filters } }
end

local function channel_count(graph, input, options, label)
  if options.channels ~= nil then return options.channels end
  local shape = graph:shape(input)
  if shape == nil or #shape == 0 then
    error(label .. " requires options.channels", 3)
  end
  return shape[#shape]
end

function Layers.bias(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "bias"
  local channels = channel_count(graph, input, options, "bias")
  local zeros = {}
  for i = 1, channels do zeros[i] = 0 end
  local tf = require("tensorflow")
  local bias = tf.variable(graph, zeros, prefix .. "/weight", { dtype = dtype })
  return { output = tf.add(graph, input, bias.read, prefix .. "/add", dtype),
    weight = bias, variables = { bias }, initializers = { bias.initializer } }
end

function Layers.scale_parameter(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "scale_parameter"
  local channels = channel_count(graph, input, options, "scale")
  local ones = {}
  for i = 1, channels do ones[i] = 1 end
  local tf = require("tensorflow")
  local scale = tf.variable(graph, ones, prefix .. "/weight", { dtype = dtype })
  return { output = tf.mul(graph, input, scale.read, prefix .. "/mul", dtype),
    weight = scale, variables = { scale }, initializers = { scale.initializer } }
end

local function leading_axes(_, _, count)
  local axes = {}
  for axis = 0, count - 1 do axes[#axes + 1] = axis end
  return axes
end

function Layers.center(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "center"
  local rank = #graph:shape(input)
  local axes = leading_axes(graph, input, rank - 1)
  local api = require("tensorflow")
  local mean = api.reduce_mean(graph, input, axes, prefix .. "/mean", dtype,
    true)
  return { output = api.sub(graph, input, mean, prefix, dtype),
    variables = {}, initializers = {} }
end

function Layers.rms_normalization(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "rms_normalization"
  local rank = #graph:shape(input)
  local axes = leading_axes(graph, input, rank - 1)
  local api = require("tensorflow")
  local squared = api.square(graph, input, prefix .. "/square", dtype)
  local mean = api.reduce_mean(graph, squared, axes, prefix .. "/mean", dtype,
    true)
  local epsilon = api.constant(graph, options.epsilon or 1e-6,
    prefix .. "/epsilon", dtype)
  local denominator = api.sqrt(graph, api.add(graph, mean, epsilon,
    prefix .. "/mean_eps", dtype), prefix .. "/rms", dtype)
  local normalized = api.div(graph, input, denominator, prefix .. "/normalized",
    dtype)
  local variables, initializers = {}, {}
  if options.affine ~= false then
    local channels = channel_count(graph, input, options, "rms_normalization")
    local ones = {}
    for i = 1, channels do ones[i] = 1 end
    local weight = api.variable(graph, ones, prefix .. "/weight",
      { dtype = dtype })
    normalized = api.mul(graph, normalized, weight.read,
      prefix .. "/scaled", dtype)
    variables[#variables + 1] = weight
    initializers[#initializers + 1] = weight.initializer
  end
  return { output = normalized, variables = variables,
    initializers = initializers }
end

function Layers.instance_normalization(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "instance_normalization"
  local shape = graph:shape(input)
  if shape == nil or #shape < 3 then
    error("instance_normalization expects rank >= 3", 3)
  end
  local axes = leading_axes(graph, input, #shape - 2)
  local api = require("tensorflow")
  local mean = api.reduce_mean(graph, input, axes, prefix .. "/mean", dtype,
    true)
  local centered = api.sub(graph, input, mean, prefix .. "/centered", dtype)
  local variance = api.reduce_mean(graph, api.square(graph, centered,
    prefix .. "/square", dtype), axes, prefix .. "/variance", dtype, true)
  local epsilon = api.constant(graph, options.epsilon or 1e-5,
    prefix .. "/epsilon", dtype)
  local normalized = api.div(graph, centered, api.sqrt(graph,
    api.add(graph, variance, epsilon, prefix .. "/variance_eps", dtype),
    prefix .. "/stddev", dtype), prefix .. "/normalized", dtype)
  return { output = normalized, variables = {}, initializers = {} }
end

function Layers.group_normalization(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "group_normalization"
  local groups = options.groups
  if type(groups) ~= "number" or groups % 1 ~= 0 or groups < 1 then
    error("group_normalization requires options.groups", 3)
  end
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 4 then
    error("group_normalization expects a static 4-D input", 3)
  end
  local batch, height, width, channels = shape[1], shape[2], shape[3], shape[4]
  if channels % groups ~= 0 then
    error("group_normalization channels must be divisible by groups", 3)
  end
  local per_group = math.floor(channels / groups)
  local api = require("tensorflow")
  local grouped = api.reshape(graph, input,
    { batch, height, width, groups, per_group }, prefix .. "/grouped", dtype)
  local mean = api.reduce_mean(graph, grouped, { 1, 2, 4 },
    prefix .. "/mean", dtype, true)
  local centered = api.sub(graph, grouped, mean, prefix .. "/centered", dtype)
  local variance = api.reduce_mean(graph, api.square(graph, centered,
    prefix .. "/square", dtype), { 1, 2, 4 }, prefix .. "/variance", dtype,
    true)
  local epsilon = api.constant(graph, options.epsilon or 1e-5,
    prefix .. "/epsilon", dtype)
  local normalized = api.div(graph, centered, api.sqrt(graph,
    api.add(graph, variance, epsilon, prefix .. "/variance_eps", dtype),
    prefix .. "/stddev", dtype), prefix .. "/normalized", dtype)
  local output = api.reshape(graph, normalized,
    { batch, height, width, channels }, prefix .. "/output", dtype)
  return { output = output, variables = {}, initializers = {} }
end

function Layers.local_response_normalization(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "local_response_normalization"
  return {
    output = require("tensorflow").nn.lrn(graph, input, prefix, dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.softmax(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.softmax(graph, input,
    options.name or "softmax", dtype), variables = {}, initializers = {} }
end

function Layers.log_softmax(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.log_softmax(graph, input,
    options.name or "log_softmax", dtype), variables = {}, initializers = {} }
end

function Layers.gelu(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.gelu(graph, input,
    options.name or "gelu", dtype), variables = {}, initializers = {} }
end

local function all_axes(graph, input)
  local shape = graph:shape(input)
  if shape == nil then return nil end
  local axes = {}
  for axis = 0, #shape - 1 do axes[#axes + 1] = axis end
  return axes
end

function Layers.l1_regularization(graph, weights, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local api = require("tensorflow")
  local absolute = api.abs(graph, weights,
    (options.name or "l1_regularization") .. "/abs", dtype)
  return {
    loss = api.reduce_sum(graph, absolute, all_axes(graph, weights),
      options.name or "l1_regularization", dtype, false),
    variables = {}, initializers = {},
  }
end

function Layers.l2_regularization(graph, weights, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local api = require("tensorflow")
  local squared = api.square(graph, weights,
    (options.name or "l2_regularization") .. "/square", dtype)
  local total = api.reduce_sum(graph, squared, all_axes(graph, weights),
    (options.name or "l2_regularization") .. "/sum", dtype, false)
  return {
    loss = api.mul(graph, total, api.constant(graph, 0.5,
      (options.name or "l2_regularization") .. "/half", dtype),
      options.name or "l2_regularization", dtype),
    variables = {}, initializers = {},
  }
end

function Layers.elastic_net(graph, weights, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local lambda = options.l1_ratio or 0.5
  local l1 = Layers.l1_regularization(graph, weights,
    { dtype = dtype, name = (options.name or "elastic_net") .. "/l1" }).loss
  local l2 = Layers.l2_regularization(graph, weights,
    { dtype = dtype, name = (options.name or "elastic_net") .. "/l2" }).loss
  local api = require("tensorflow")
  return {
    loss = api.add(graph, api.mul(graph, l1,
      api.constant(graph, lambda, (options.name or "elastic_net") .. "/lambda",
        dtype), (options.name or "elastic_net") .. "/l1_weighted", dtype),
      api.mul(graph, l2, api.constant(graph, 1 - lambda,
        (options.name or "elastic_net") .. "/one_minus", dtype),
        (options.name or "elastic_net") .. "/l2_weighted", dtype),
      options.name or "elastic_net", dtype),
    variables = {}, initializers = {},
  }
end

function Layers.orthogonal_regularization(graph, weights, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "orthogonal_regularization"
  local api = require("tensorflow")
  local shape = graph:shape(weights)
  if shape == nil or #shape ~= 2 then
    error("orthogonal_regularization expects a static matrix", 3)
  end
  local columns = shape[2]
  local product = api.matmul(graph, api.matrix_transpose(graph, weights,
    prefix .. "/transpose", dtype), weights, prefix .. "/product", dtype)
  local identity = api.eye(graph, columns, prefix .. "/identity", dtype)
  local difference = api.sub(graph, product, identity, prefix .. "/difference",
    dtype)
  local squared = api.square(graph, difference, prefix .. "/square", dtype)
  return {
    loss = api.reduce_sum(graph, squared, { 0, 1 }, prefix, dtype, false),
    variables = {}, initializers = {},
  }
end

function Layers.total_variation(graph, images, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "total_variation"
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("total_variation expects a static NHWC image", 3)
  end
  local height, width = shape[2], shape[3]
  local api = require("tensorflow")
  local top = api.slice(graph, images, { 0, 0, 0, 0 },
    { -1, height - 1, width, -1 }, prefix .. "/top", dtype)
  local bottom = api.slice(graph, images, { 0, 1, 0, 0 },
    { -1, height - 1, width, -1 }, prefix .. "/bottom", dtype)
  local left = api.slice(graph, images, { 0, 0, 0, 0 },
    { -1, height, width - 1, -1 }, prefix .. "/left", dtype)
  local right = api.slice(graph, images, { 0, 0, 1, 0 },
    { -1, height, width - 1, -1 }, prefix .. "/right", dtype)
  local vertical = api.abs(graph, api.sub(graph, top, bottom,
    prefix .. "/vertical_diff", dtype), prefix .. "/vertical_abs", dtype)
  local horizontal = api.abs(graph, api.sub(graph, left, right,
    prefix .. "/horizontal_diff", dtype), prefix .. "/horizontal_abs", dtype)
  return {
    loss = api.add(graph, api.reduce_sum(graph, vertical, { 0, 1, 2, 3 },
      prefix .. "/vertical_sum", dtype, false), api.reduce_sum(graph,
      horizontal, { 0, 1, 2, 3 }, prefix .. "/horizontal_sum", dtype, false),
      prefix, dtype),
    variables = {}, initializers = {},
  }
end

function Layers.relu(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.relu(graph, input,
    options.name or "relu", dtype), variables = {}, initializers = {} }
end

function Layers.relu6(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.relu6(graph, input,
    options.name or "relu6", dtype), variables = {}, initializers = {} }
end

function Layers.leaky_relu(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.leaky_relu(graph, input,
    options.name or "leaky_relu", dtype, options.alpha), variables = {},
    initializers = {} }
end

function Layers.elu(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.elu(graph, input,
    options.name or "elu", dtype), variables = {}, initializers = {} }
end

function Layers.selu(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.selu(graph, input,
    options.name or "selu", dtype), variables = {}, initializers = {} }
end

function Layers.softplus(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.softplus(graph, input,
    options.name or "softplus", dtype), variables = {}, initializers = {} }
end

function Layers.swish(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.swish(graph, input,
    options.name or "swish", dtype), variables = {}, initializers = {} }
end

function Layers.mish(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.mish(graph, input,
    options.name or "mish", dtype), variables = {}, initializers = {} }
end

function Layers.hard_sigmoid(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.hard_sigmoid(graph, input,
    options.name or "hard_sigmoid", dtype), variables = {}, initializers = {} }
end

function Layers.hard_swish(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  return { output = require("tensorflow").nn.hard_swish(graph, input,
    options.name or "hard_swish", dtype), variables = {}, initializers = {} }
end

function Layers.weight_normalization(graph, weight, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "weight_normalization"
  local shape = graph:shape(weight)
  if shape == nil or #shape < 2 then
    error("weight_normalization expects a static matrix", 3)
  end
  local api = require("tensorflow")
  local axes = {}
  for axis = 1, #shape - 1 do axes[#axes + 1] = axis end
  local norm = api.norm(graph, weight, axes, "l2", prefix .. "/norm", dtype,
    true)
  local normalized = api.div(graph, weight, api.maximum(graph, norm,
    api.constant(graph, 1e-7, prefix .. "/epsilon", dtype),
    prefix .. "/safe_norm", dtype), prefix .. "/normalized", dtype)
  local ones = {}
  for i = 1, shape[1] do ones[i] = 1 end
  local gain = api.variable(graph, ones, prefix .. "/gain", { dtype = dtype })
  local output = api.mul(graph, normalized, gain.read, prefix .. "/output",
    dtype)
  return { output = output, weight = gain, variables = { gain },
    initializers = { gain.initializer } }
end

function Layers.spectral_normalization(graph, weight, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "spectral_normalization"
  local shape = graph:shape(weight)
  if shape == nil or #shape ~= 2 then
    error("spectral_normalization expects a static matrix", 3)
  end
  local rows, columns = shape[1], shape[2]
  local api = require("tensorflow")
  local u_values, v_values = {}, {}
  for i = 1, rows do u_values[i] = 1 end
  for i = 1, columns do v_values[i] = 1 end
  local u = api.variable(graph, u_values, prefix .. "/u", { dtype = dtype })
  local v = api.variable(graph, v_values, prefix .. "/v", { dtype = dtype })
  local epsilon = api.constant(graph, 1e-7, prefix .. "/epsilon", dtype)
  local transposed = api.matrix_transpose(graph, weight,
    prefix .. "/transpose", dtype)
  local v_estimate = require("tensorflow").matvec(graph, transposed, u.read,
    prefix .. "/v_product", dtype)
  v_estimate = api.div(graph, v_estimate, api.maximum(graph,
    api.norm(graph, v_estimate, { 0 }, "l2", prefix .. "/v_norm", dtype, true),
    epsilon, prefix .. "/v_safe", dtype), prefix .. "/v_est", dtype)
  local u_estimate = require("tensorflow").matvec(graph, weight, v_estimate,
    prefix .. "/u_product", dtype)
  u_estimate = api.div(graph, u_estimate, api.maximum(graph,
    api.norm(graph, u_estimate, { 0 }, "l2", prefix .. "/u_norm", dtype, true),
    epsilon, prefix .. "/u_safe", dtype), prefix .. "/u_est", dtype)
  local sigma_product = require("tensorflow").matvec(graph, weight,
    v_estimate, prefix .. "/sigma_product", dtype)
  local sigma = api.reduce_sum(graph, api.mul(graph, u_estimate,
    sigma_product, prefix .. "/sigma_values", dtype), { 0 },
    prefix .. "/sigma", dtype, false)
  local output = api.div(graph, weight, api.maximum(graph,
    api.abs(graph, sigma, prefix .. "/sigma_abs", dtype), epsilon,
    prefix .. "/sigma_safe", dtype), prefix .. "/output", dtype)
  return { output = output, u = u, v = v, variables = { u, v },
    initializers = { u.initializer, v.initializer } }
end

Layers.batch_norm = Layers.batch_normalization
Layers.layer_norm = Layers.layer_normalization
Layers.group_norm = Layers.group_normalization

local function reduction_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    local dtype = options.dtype or "float32"
    local axes = options.axes or { 0 }
    local api = require("tensorflow")
    return {
      output = api[operation](graph, input, axes, options.name or label,
        dtype, options.keep_dims),
      variables = {}, initializers = {},
    }
  end
end

Layers.reduce_sum = reduction_layer("reduce_sum", "reduce_sum_layer")
Layers.reduce_mean = reduction_layer("reduce_mean", "reduce_mean_layer")
Layers.reduce_max = reduction_layer("reduce_max", "reduce_max_layer")
Layers.reduce_min = reduction_layer("reduce_min", "reduce_min_layer")
Layers.reduce_variance = reduction_layer("reduce_variance",
  "reduce_variance_layer")

function Layers.argmax(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local shape = graph:shape(input)
  local axis = options.axis or ((shape and #shape - 1) or 0)
  return {
    output = require("tensorflow").argmax(graph, input, axis,
      options.name or "argmax_layer", dtype, options.output_dtype or "int64"),
    variables = {}, initializers = {},
  }
end

function Layers.argmin(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local shape = graph:shape(input)
  local axis = options.axis or ((shape and #shape - 1) or 0)
  return {
    output = require("tensorflow").argmin(graph, input, axis,
      options.name or "argmin_layer", dtype, options.output_dtype or "int64"),
    variables = {}, initializers = {},
  }
end

function Layers.cumsum(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  if type(options.axis) ~= "number" then
    error("cumsum layer requires options.axis", 3)
  end
  return {
    output = require("tensorflow").cumsum(graph, input, options.axis,
      options.name or "cumsum_layer", dtype, options.exclusive,
      options.reverse),
    variables = {}, initializers = {},
  }
end

function Layers.cumprod(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  if type(options.axis) ~= "number" then
    error("cumprod layer requires options.axis", 3)
  end
  return {
    output = require("tensorflow").cumprod(graph, input, options.axis,
      options.name or "cumprod_layer", dtype, options.exclusive,
      options.reverse),
    variables = {}, initializers = {},
  }
end

function Layers.sort(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local shape = graph:shape(input)
  if shape == nil or #shape == 0 then
    error("sort layer requires a static last dimension", 3)
  end
  return {
    output = require("tensorflow").sort(graph, input, shape[#shape],
      options.name or "sort_layer", dtype, options.descending),
    variables = {}, initializers = {},
  }
end

function Layers.expand_dims(graph, input, options)
  options = options or {}
  if type(options.axis) ~= "number" then
    error("expand_dims layer requires options.axis", 3)
  end
  return {
    output = require("tensorflow").expand_dims(graph, input, options.axis,
      options.name or "expand_dims_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.squeeze(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").squeeze(graph, input, options.axis,
      options.name or "squeeze_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.transpose(graph, input, options)
  options = options or {}
  if type(options.perm) ~= "table" then
    error("transpose layer requires options.perm", 3)
  end
  return {
    output = require("tensorflow").transpose(graph, input, options.perm,
      options.name or "transpose_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.split(graph, input, options)
  options = options or {}
  if options.num_or_size_splits == nil then
    error("split layer requires options.num_or_size_splits", 3)
  end
  return {
    outputs = require("tensorflow").split(graph, input,
      options.num_or_size_splits, options.axis or 0,
      options.name or "split_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stack(graph, inputs, options)
  options = options or {}
  return {
    output = require("tensorflow").stack(graph, inputs, options.axis or 0,
      options.name or "stack_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tile(graph, input, options)
  options = options or {}
  if type(options.multiples) ~= "table" then
    error("tile layer requires options.multiples", 3)
  end
  return {
    output = require("tensorflow").tile(graph, input, options.multiples,
      options.name or "tile_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.gather(graph, input, indices, options)
  options = options or {}
  return {
    output = require("tensorflow").gather(graph, input, indices,
      options.axis or 0, options.name or "gather_layer", options.dtype,
      options.indices_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.one_hot(graph, indices, options)
  options = options or {}
  if type(options.depth) ~= "number" then
    error("one_hot layer requires options.depth", 3)
  end
  return {
    output = require("tensorflow").one_hot(graph, indices, options.depth, {
      dtype = options.dtype,
      name = options.name or "one_hot_layer",
      on_value = options.on_value,
      off_value = options.off_value,
      axis = options.axis,
      indices_dtype = options.indices_dtype,
    }),
    variables = {}, initializers = {},
  }
end

function Layers.pad(graph, input, options)
  options = options or {}
  if type(options.paddings) ~= "table" then
    error("pad layer requires options.paddings", 3)
  end
  return {
    output = require("tensorflow").pad(graph, input, options.paddings,
      options.mode or "CONSTANT", options.name or "pad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.reverse(graph, input, options)
  options = options or {}
  if type(options.axes) ~= "table" then
    error("reverse layer requires options.axes", 3)
  end
  return {
    output = require("tensorflow").reverse(graph, input, options.axes,
      options.name or "reverse_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.range(graph, options)
  options = options or {}
  if type(options.limit) ~= "number" then
    error("range layer requires options.limit", 3)
  end
  return {
    output = require("tensorflow").range(graph, options.start or 0,
      options.limit, options.delta or 1, options.name or "range_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.linspace(graph, options)
  options = options or {}
  if type(options.stop) ~= "number" or type(options.num) ~= "number" then
    error("linspace layer requires options.stop and options.num", 3)
  end
  return {
    output = require("tensorflow").linspace(graph, options.start or 0,
      options.stop, options.num, options.name or "linspace_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.eye(graph, options)
  options = options or {}
  if type(options.size) ~= "number" then
    error("eye layer requires options.size", 3)
  end
  return {
    output = require("tensorflow").eye(graph, options.size,
      options.name or "eye_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.fill(graph, options)
  options = options or {}
  if type(options.dims) ~= "table" or options.value == nil then
    error("fill layer requires options.dims and options.value", 3)
  end
  return {
    output = require("tensorflow").fill(graph, options.dims, options.value,
      options.name or "fill_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.zeros_like(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").zeros_like(graph, input,
      options.name or "zeros_like_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.ones_like(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").ones_like(graph, input,
      options.name or "ones_like_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.boolean_mask(graph, input, mask, options)
  options = options or {}
  return {
    output = require("tensorflow").boolean_mask(graph, input, mask,
      options.name or "boolean_mask_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.where(graph, condition, x, y, options)
  options = options or {}
  return {
    output = require("tensorflow").where(graph, condition, x, y,
      options.name or "where_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.unique(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").unique(graph, input,
      options.name or "unique_layer", options.dtype, options.out_idx),
    variables = {}, initializers = {},
  }
end

function Layers.in_top_k(graph, predictions, targets, k, options)
  options = options or {}
  return {
    output = require("tensorflow").in_top_k(graph, predictions, targets, k,
      options.name or "in_top_k_layer", options.targets_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sequence_mask(graph, lengths, options)
  options = options or {}
  if type(options.maxlen) ~= "number" then
    error("sequence_mask layer requires options.maxlen", 3)
  end
  return {
    output = require("tensorflow").sequence_mask(graph, lengths,
      options.maxlen, options.name or "sequence_mask_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.pad_to_bounding_box(graph, images, options)
  options = options or {}
  for _, field in ipairs({ "top", "left", "target_height", "target_width" }) do
    if type(options[field]) ~= "number" then
      error("pad_to_bounding_box layer requires options." .. field, 3)
    end
  end
  return {
    output = require("tensorflow").image.pad_to_bounding_box(graph, images,
      options.top, options.left, options.target_height, options.target_width,
      options.name or "pad_to_bounding_box_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.crop_to_bounding_box(graph, images, options)
  options = options or {}
  for _, field in ipairs({ "offset_height", "offset_width", "target_height",
    "target_width" }) do
    if type(options[field]) ~= "number" then
      error("crop_to_bounding_box layer requires options." .. field, 3)
    end
  end
  return {
    output = require("tensorflow").image.crop_to_bounding_box(graph, images,
      options.offset_height, options.offset_width, options.target_height,
      options.target_width, options.name or "crop_to_bounding_box_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

local function resize_layer(operation, label)
  return function(graph, images, options)
    options = options or {}
    if type(options.size) ~= "table" then
      error(label .. " layer requires options.size", 3)
    end
    return {
      output = require("tensorflow").image[operation](graph, images, options.size,
        options.name or label .. "_layer", options.dtype, options),
      variables = {}, initializers = {},
    }
  end
end

Layers.resize_bilinear = resize_layer("resize_bilinear", "resize_bilinear")
Layers.resize_nearest_neighbor = resize_layer("resize_nearest_neighbor",
  "resize_nearest_neighbor")

function Layers.random_crop(graph, image, options)
  options = options or {}
  if type(options.height) ~= "number" or type(options.width) ~= "number" then
    error("random_crop layer requires options.height and options.width", 3)
  end
  return {
    output = require("tensorflow").image.random_crop(graph, image,
      options.height, options.width, options.name or "random_crop_layer",
      options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_flip_left_right(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.random_flip_left_right(graph, image,
      options.name or "random_flip_left_right_layer", options.dtype,
      options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_flip_up_down(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.random_flip_up_down(graph, image,
      options.name or "random_flip_up_down_layer", options.dtype,
      options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.adjust_brightness(graph, image, options)
  options = options or {}
  if type(options.delta) ~= "number" then
    error("adjust_brightness layer requires options.delta", 3)
  end
  return {
    output = require("tensorflow").image.adjust_brightness(graph, image,
      options.delta, options.name or "adjust_brightness_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.adjust_contrast(graph, image, options)
  options = options or {}
  if type(options.factor) ~= "number" then
    error("adjust_contrast layer requires options.factor", 3)
  end
  return {
    output = require("tensorflow").image.adjust_contrast(graph, image,
      options.factor, options.name or "adjust_contrast_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.random_hue(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.random_hue(graph, image,
      options.max_delta or 0.1, options.name or "random_hue_layer",
      options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_saturation(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.random_saturation(graph, image,
      options.lower or 0.5, options.upper or 1.5,
      options.name or "random_saturation_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_jpeg_quality(graph, image, options)
  options = options or {}
  if type(options.min_jpeg_quality) ~= "number" or
      type(options.max_jpeg_quality) ~= "number" then
    error("random_jpeg_quality layer requires min/max quality", 3)
  end
  return {
    output = require("tensorflow").image.random_jpeg_quality(graph, image,
      options.min_jpeg_quality, options.max_jpeg_quality,
      options.name or "random_jpeg_quality_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.rgb_to_grayscale(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.rgb_to_grayscale(graph, image,
      options.name or "rgb_to_grayscale_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.grayscale_to_rgb(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.grayscale_to_rgb(graph, image,
      options.name or "grayscale_to_rgb_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.adjust_gamma(graph, image, options)
  options = options or {}
  if type(options.gamma) ~= "number" then
    error("adjust_gamma layer requires options.gamma", 3)
  end
  return {
    output = require("tensorflow").image.adjust_gamma(graph, image,
      options.gamma, options.name or "adjust_gamma_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.adjust_hue(graph, image, options)
  options = options or {}
  if type(options.delta) ~= "number" then
    error("adjust_hue layer requires options.delta", 3)
  end
  return {
    output = require("tensorflow").image.adjust_hue(graph, image,
      options.delta, options.name or "adjust_hue_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.adjust_saturation(graph, image, options)
  options = options or {}
  if type(options.factor) ~= "number" then
    error("adjust_saturation layer requires options.factor", 3)
  end
  return {
    output = require("tensorflow").image.adjust_saturation(graph, image,
      options.factor, options.name or "adjust_saturation_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

local function resize_filter_layer(operation, label)
  return function(graph, images, options)
    options = options or {}
    if type(options.size) ~= "table" then
      error(label .. " layer requires options.size", 3)
    end
    return {
      output = require("tensorflow").image[operation](graph, images,
        options.size, options.name or label .. "_layer", options.dtype,
        options),
      variables = {}, initializers = {},
    }
  end
end

Layers.resize_bicubic = resize_filter_layer("resize_bicubic", "resize_bicubic")
Layers.resize_area = resize_filter_layer("resize_area", "resize_area")

function Layers.crop_and_resize(graph, image, options)
  options = options or {}
  if options.boxes == nil or options.box_ind == nil or
      type(options.crop_size) ~= "table" then
    error("crop_and_resize layer requires boxes, box_ind, crop_size", 3)
  end
  return {
    output = require("tensorflow").image.crop_and_resize(graph, image,
      options.boxes, options.box_ind, options.crop_size,
      options.name or "crop_and_resize_layer", options.dtype,
      { method = options.method, extrapolation_value =
        options.extrapolation_value }),
    variables = {}, initializers = {},
  }
end

function Layers.non_max_suppression(graph, boxes, scores, options)
  options = options or {}
  return {
    outputs = require("tensorflow").image.non_max_suppression(graph, boxes,
      scores, options.max_output_size or 10, options.iou_threshold or 0.5,
      options.score_threshold or 0, options.name or "non_max_suppression_layer",
      options.dtype, options.pad_to_max_output_size),
    variables = {}, initializers = {},
  }
end

function Layers.non_max_suppression_padded(graph, boxes, scores, options)
  options = options or {}
  return {
    outputs = require("tensorflow").image.non_max_suppression_padded(graph,
      boxes, scores, options.max_output_size or 10,
      options.iou_threshold or 0.5, options.score_threshold or 0,
      options.name or "non_max_suppression_padded_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.non_max_suppression_with_scores(graph, boxes, scores, options)
  options = options or {}
  return {
    outputs = require("tensorflow").image.non_max_suppression_with_scores(
      graph, boxes, scores, options.max_output_size or 10,
      options.iou_threshold or 0.5, options.score_threshold or 0,
      options.soft_nms_sigma or 0.5,
      options.name or "non_max_suppression_with_scores_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.combined_non_max_suppression(graph, boxes, scores, options)
  options = options or {}
  return {
    outputs = require("tensorflow").image.combined_non_max_suppression(graph,
      boxes, scores, options.max_output_size_per_class or 10,
      options.max_total_size or 10, options.iou_threshold or 0.5,
      options.score_threshold or 0,
      options.name or "combined_non_max_suppression_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

local function tensor_axes(graph, input)
  local shape = graph:shape(input)
  if shape == nil then return nil end
  local axes = {}
  for axis = 0, #shape - 1 do axes[#axes + 1] = axis end
  return axes
end

function Layers.l2_normalize(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").l2_normalize(graph, input,
      options.axis or 0, options.name or "l2_normalize_layer", options.dtype,
      options.epsilon),
    variables = {}, initializers = {},
  }
end

function Layers.clip_by_value(graph, input, options)
  options = options or {}
  if options.minimum == nil or options.maximum == nil then
    error("clip_by_value layer requires options.minimum and options.maximum", 3)
  end
  return {
    output = require("tensorflow").clip_by_value(graph, input,
      options.minimum, options.maximum, options.name or "clip_by_value_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

local function clip_factor(graph, norm, limit, name, dtype)
  local api = require("tensorflow")
  local scale = api.minimum(graph, api.constant(graph, 1, name .. "/one",
    dtype), api.div(graph, api.constant(graph, limit, name .. "/limit", dtype),
    api.maximum(graph, norm, api.constant(graph, 1e-12, name .. "/epsilon",
      dtype), name .. "/safe_norm", dtype), name .. "/ratio", dtype),
    name .. "/factor", dtype)
  return scale
end

function Layers.clip_by_norm(graph, input, options)
  options = options or {}
  if type(options.clip_norm) ~= "number" then
    error("clip_by_norm layer requires options.clip_norm", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "clip_by_norm_layer"
  local api = require("tensorflow")
  local norm = api.norm(graph, input, tensor_axes(graph, input), "l2",
    prefix .. "/norm", dtype, false)
  local factor = clip_factor(graph, norm, options.clip_norm, prefix, dtype)
  return { output = api.mul(graph, input, factor, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.clip_by_global_norm(graph, inputs, options)
  options = options or {}
  if type(inputs) ~= "table" or #inputs == 0 then
    error("clip_by_global_norm layer requires a non-empty input list", 3)
  end
  if type(options.clip_norm) ~= "number" then
    error("clip_by_global_norm layer requires options.clip_norm", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "clip_by_global_norm_layer"
  local api = require("tensorflow")
  local squares = {}
  for index, value in ipairs(inputs) do
    squares[index] = api.reduce_sum(graph, api.square(graph, value,
      prefix .. "/square_" .. index, dtype), tensor_axes(graph, value),
      prefix .. "/sum_" .. index, dtype, false)
  end
  local total = squares[1]
  for index = 2, #squares do
    total = api.add(graph, total, squares[index], prefix .. "/total_" .. index,
      dtype)
  end
  local norm = api.sqrt(graph, total, prefix .. "/norm", dtype)
  local factor = clip_factor(graph, norm, options.clip_norm, prefix, dtype)
  local outputs = {}
  for index, value in ipairs(inputs) do
    outputs[index] = api.mul(graph, value, factor,
      prefix .. "/output_" .. index, dtype)
  end
  return { outputs = outputs, variables = {}, initializers = {} }
end

function Layers.clip_by_average_norm(graph, input, options)
  options = options or {}
  if type(options.clip_norm) ~= "number" then
    error("clip_by_average_norm layer requires options.clip_norm", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "clip_by_average_norm_layer"
  local api = require("tensorflow")
  local shape = graph:shape(input)
  local count = 1
  for _, dimension in ipairs(shape or {}) do count = count * dimension end
  local norm = api.norm(graph, input, tensor_axes(graph, input), "l2",
    prefix .. "/norm", dtype, false)
  local average = api.div(graph, norm, api.constant(graph, count,
    prefix .. "/count", dtype), prefix .. "/average", dtype)
  local factor = clip_factor(graph, average, options.clip_norm, prefix, dtype)
  return { output = api.mul(graph, input, factor, prefix .. "/output", dtype),
    variables = {}, initializers = {} }
end

function Layers.slice(graph, input, options)
  options = options or {}
  if type(options.begin) ~= "table" or type(options.size) ~= "table" then
    error("slice layer requires options.begin and options.size", 3)
  end
  return {
    output = require("tensorflow").slice(graph, input, options.begin,
      options.size, options.name or "slice_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.strided_slice(graph, input, options)
  options = options or {}
  if type(options.begin) ~= "table" or type(options["end"]) ~= "table" then
    error("strided_slice layer requires options.begin and options.end", 3)
  end
  return {
    output = require("tensorflow").strided_slice(graph, input, options.begin,
      options["end"], options.strides or { 1 }, options.name or
      "strided_slice_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.gather_nd(graph, input, indices, options)
  options = options or {}
  return {
    output = require("tensorflow").gather_nd(graph, input, indices,
      options.name or "gather_nd_layer", options.dtype, options.indices_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.scatter_nd(graph, indices, updates, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("scatter_nd layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").scatter_nd(graph, indices, updates,
      options.shape, options.name or "scatter_nd_layer", options.dtype,
      options.indices_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tensor_scatter_nd_update(graph, input, indices, updates,
    options)
  options = options or {}
  return {
    output = require("tensorflow").tensor_scatter_nd_update(graph, input,
      indices, updates, options.name or "tensor_scatter_nd_update_layer",
      options.dtype, options.indices_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.depth_to_space(graph, input, options)
  options = options or {}
  if type(options.block_size) ~= "number" then
    error("depth_to_space layer requires options.block_size", 3)
  end
  return {
    output = require("tensorflow").depth_to_space(graph, input,
      options.block_size, options.name or "depth_to_space_layer",
      options.dtype, options.data_format),
    variables = {}, initializers = {},
  }
end

function Layers.space_to_depth(graph, input, options)
  options = options or {}
  if type(options.block_size) ~= "number" then
    error("space_to_depth layer requires options.block_size", 3)
  end
  return {
    output = require("tensorflow").space_to_depth(graph, input,
      options.block_size, options.name or "space_to_depth_layer",
      options.dtype, options.data_format),
    variables = {}, initializers = {},
  }
end

function Layers.batch_to_space(graph, input, options)
  options = options or {}
  if type(options.block_shape) ~= "table" then
    error("batch_to_space layer requires options.block_shape", 3)
  end
  return {
    output = require("tensorflow").batch_to_space_nd(graph, input,
      options.block_shape, options.crops or { { 0, 0 }, { 0, 0 } },
      options.name or "batch_to_space_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.space_to_batch(graph, input, options)
  options = options or {}
  if type(options.block_shape) ~= "table" then
    error("space_to_batch layer requires options.block_shape", 3)
  end
  return {
    output = require("tensorflow").space_to_batch_nd(graph, input,
      options.block_shape, options.paddings or { { 0, 0 }, { 0, 0 } },
      options.name or "space_to_batch_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.extract_image_patches(graph, image, options)
  options = options or {}
  if type(options.ksizes) ~= "table" or type(options.strides) ~= "table" then
    error("extract_image_patches layer requires ksizes and strides", 3)
  end
  return {
    output = require("tensorflow").image.extract_image_patches(graph, image,
      options.ksizes, options.strides, options.rates or { 1, 1, 1, 1 },
      options.name or "extract_image_patches_layer", options.dtype,
      options.padding or "VALID"),
    variables = {}, initializers = {},
  }
end

function Layers.rfft(graph, input, options)
  options = options or {}
  if type(options.fft_length) ~= "table" then
    error("rfft layer requires options.fft_length", 3)
  end
  return {
    output = require("tensorflow").rfft(graph, input, options.fft_length,
      options.name or "rfft_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.rfft2d(graph, input, options)
  options = options or {}
  if type(options.fft_length) ~= "table" then
    error("rfft2d layer requires options.fft_length", 3)
  end
  return {
    output = require("tensorflow").rfft2d(graph, input, options.fft_length,
      options.name or "rfft2d_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.fftshift(graph, input, options)
  options = options or {}
  if type(options.axes) ~= "table" then
    error("fftshift layer requires options.axes", 3)
  end
  return {
    output = require("tensorflow").fftshift(graph, input, options.axes,
      options.name or "fftshift_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.mfccs(graph, spectrogram, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.mfccs(graph, spectrogram,
      options.num_mel_bins or 40, options.num_mfccs or 13,
      options.sample_rate or 16000, options.lower_edge_hertz or 0,
      options.upper_edge_hertz or 8000, options.name or "mfccs_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.log_mel_spectrogram(graph, spectrogram, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.log_mel_spectrogram(graph, spectrogram,
      options.num_mel_bins or 40, options.sample_rate or 16000,
      options.lower_edge_hertz or 0, options.upper_edge_hertz or 8000,
      options.name or "log_mel_spectrogram_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.audio_spectrogram(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.audio_spectrogram(graph, input,
      options.window_size or 8, options.stride or 4,
      options.name or "audio_spectrogram_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.linear_to_mel_weight_matrix(graph, options)
  options = options or {}
  if type(options.num_mel_bins) ~= "number" or
      type(options.num_spectrogram_bins) ~= "number" then
    error("linear_to_mel_weight_matrix layer requires mel/spectrogram bins", 3)
  end
  return {
    output = require("tensorflow").signal.linear_to_mel_weight_matrix(graph,
      options.num_mel_bins, options.num_spectrogram_bins,
      options.sample_rate or 16000, options.lower_edge_hertz or 0,
      options.upper_edge_hertz or 8000,
      options.name or "linear_to_mel_weight_matrix_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.mfccs_from_log_mel_spectrograms(graph, log_mel, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.mfccs_from_log_mel_spectrograms(
      graph, log_mel, options.num_mfccs or 13,
      options.name or "mfccs_from_log_mel_spectrograms_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.encode_wav(graph, audio, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.encode_wav(graph, audio,
      options.sample_rate or 16000, options.name or "encode_wav_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.decode_wav(graph, contents, options)
  options = options or {}
  return {
    outputs = require("tensorflow").signal.decode_wav(graph, contents,
      options.name or "decode_wav_layer", options),
    variables = {}, initializers = {},
  }
end

local function complex_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, input,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.fft = complex_layer("fft", "fft")
Layers.ifft = complex_layer("ifft", "ifft")
Layers.fft2d = complex_layer("fft2d", "fft2d")
Layers.ifft2d = complex_layer("ifft2d", "ifft2d")
Layers.fft3d = complex_layer("fft3d", "fft3d")

Layers.ifft3d = complex_layer("ifft3d", "ifft3d")

function Layers.irfft(graph, input, options)
  options = options or {}
  if type(options.fft_length) ~= "table" then
    error("irfft layer requires options.fft_length", 3)
  end
  return {
    output = require("tensorflow").irfft(graph, input, options.fft_length,
      options.name or "irfft_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.irfft2d(graph, input, options)
  options = options or {}
  if type(options.fft_length) ~= "table" then
    error("irfft2d layer requires options.fft_length", 3)
  end
  return {
    output = require("tensorflow").irfft2d(graph, input, options.fft_length,
      options.name or "irfft2d_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.ifftshift(graph, input, options)
  options = options or {}
  if type(options.axes) ~= "table" then
    error("ifftshift layer requires options.axes", 3)
  end
  return {
    output = require("tensorflow").ifftshift(graph, input, options.axes,
      options.name or "ifftshift_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.angle(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").angle(graph, input,
      options.name or "angle_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.lbeta(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").lbeta(graph, a, b,
      options.name or "lbeta_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.lgamma(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").lgamma(graph, input,
      options.name or "lgamma_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.digamma(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").digamma(graph, input,
      options.name or "digamma_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.erfinv(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").erfinv(graph, input,
      options.name or "erfinv_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.ndtri(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").ndtri(graph, input,
      options.name or "ndtri_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function binary_special_layer(operation, label)
  return function(graph, a, b, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, a, b,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.zeta = binary_special_layer("zeta", "zeta")
Layers.igamma = binary_special_layer("igamma", "igamma")
Layers.igammac = binary_special_layer("igammac", "igammac")
Layers.polygamma = binary_special_layer("polygamma", "polygamma")

function Layers.betainc(graph, a, b, x, options)
  options = options or {}
  return {
    output = require("tensorflow").betainc(graph, a, b, x,
      options.name or "betainc_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function unary_math_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, input,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.bessel_i0 = unary_math_layer("bessel_i0", "bessel_i0")
Layers.bessel_i1 = unary_math_layer("bessel_i1", "bessel_i1")
Layers.bessel_j0 = unary_math_layer("bessel_j0", "bessel_j0")
Layers.bessel_j1 = unary_math_layer("bessel_j1", "bessel_j1")
Layers.bessel_y0 = unary_math_layer("bessel_y0", "bessel_y0")

Layers.bessel_y1 = unary_math_layer("bessel_y1", "bessel_y1")
Layers.bessel_k0 = unary_math_layer("bessel_k0", "bessel_k0")
Layers.bessel_k1 = unary_math_layer("bessel_k1", "bessel_k1")
Layers.bessel_i0e = unary_math_layer("bessel_i0e", "bessel_i0e")
Layers.bessel_i1e = unary_math_layer("bessel_i1e", "bessel_i1e")

function Layers.sigmoid(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.sigmoid(graph, input,
      options.name or "sigmoid_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tanh(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.tanh(graph, input,
      options.name or "tanh_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.softsign(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.softsign(graph, input,
      options.name or "softsign_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.erf(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").erf(graph, input,
      options.name or "erf_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.erfc(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").erfc(graph, input,
      options.name or "erfc_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.cast(graph, input, options)
  options = options or {}
  if options.dtype == nil then
    error("cast layer requires options.dtype", 3)
  end
  return {
    output = require("tensorflow").cast(graph, input, input.dtype,
      options.dtype, options.name or "cast_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.stop_gradient(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").stop_gradient(graph, input,
      options.name or "stop_gradient_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.is_nan(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").is_nan(graph, input,
      options.name or "is_nan_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.is_inf(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").is_inf(graph, input,
      options.name or "is_inf_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.is_finite(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").is_finite(graph, input,
      options.name or "is_finite_layer"),
    variables = {}, initializers = {},
  }
end

local function comparison_layer(operation, label)
  return function(graph, a, b, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, a, b,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.equal = comparison_layer("equal", "equal")
Layers.not_equal = comparison_layer("not_equal", "not_equal")
Layers.greater = comparison_layer("greater", "greater")
Layers.less = comparison_layer("less", "less")

function Layers.logical_and(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").logical_and(graph, a, b,
      options.name or "logical_and_layer"),
    variables = {}, initializers = {},
  }
end

Layers.greater_equal = comparison_layer("greater_equal", "greater_equal")
Layers.less_equal = comparison_layer("less_equal", "less_equal")

function Layers.logical_or(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").logical_or(graph, a, b,
      options.name or "logical_or_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.logical_not(graph, a, options)
  options = options or {}
  return {
    output = require("tensorflow").logical_not(graph, a,
      options.name or "logical_not_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.logical_xor(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").logical_xor(graph, a, b,
      options.name or "logical_xor_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.divide(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").div(graph, a, b,
      options.name or "divide_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.floor_divide(graph, a, b, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "floor_divide_layer"
  local api = require("tensorflow")
  local quotient = api.div(graph, a, b, prefix .. "/quotient", dtype)
  return {
    output = api.floor(graph, quotient, prefix, dtype),
    variables = {}, initializers = {},
  }
end

function Layers.mod(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").floor_mod(graph, a, b,
      options.name or "mod_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.pow(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").pow(graph, a, b,
      options.name or "pow_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.negative(graph, input, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "negative_layer"
  local api = require("tensorflow")
  return {
    output = api.mul(graph, input, api.constant(graph, -1,
      prefix .. "/minus_one", dtype), prefix, dtype),
    variables = {}, initializers = {},
  }
end

local function elementwise_math_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, input,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.exp = elementwise_math_layer("exp", "exp")
Layers.log = elementwise_math_layer("log", "log")
Layers.sqrt = elementwise_math_layer("sqrt", "sqrt")
Layers.abs = elementwise_math_layer("abs", "abs")
Layers.sign = elementwise_math_layer("sign", "sign")

Layers.sin = elementwise_math_layer("sin", "sin")
Layers.cos = elementwise_math_layer("cos", "cos")
Layers.tan = elementwise_math_layer("tan", "tan")
Layers.floor = elementwise_math_layer("floor", "floor")
Layers.ceil = elementwise_math_layer("ceil", "ceil")

Layers.round = elementwise_math_layer("round", "round")
Layers.rsqrt = elementwise_math_layer("rsqrt", "rsqrt")
Layers.reciprocal = elementwise_math_layer("reciprocal", "reciprocal")
Layers.square = elementwise_math_layer("square", "square")
Layers.log1p = elementwise_math_layer("log1p", "log1p")

Layers.acos = elementwise_math_layer("acos", "acos")
Layers.asin = elementwise_math_layer("asin", "asin")
Layers.atan = elementwise_math_layer("atan", "atan")
Layers.sinh = elementwise_math_layer("sinh", "sinh")
Layers.cosh = elementwise_math_layer("cosh", "cosh")

Layers.asinh = elementwise_math_layer("asinh", "asinh")
Layers.acosh = elementwise_math_layer("acosh", "acosh")
Layers.atanh = elementwise_math_layer("atanh", "atanh")
Layers.expm1 = elementwise_math_layer("expm1", "expm1")

function Layers.shape(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").shape(graph, input,
      options.name or "shape_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.rank(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").rank(graph, input,
      options.name or "rank_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.size(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").size(graph, input,
      options.name or "size_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

Layers.bitwise_and = comparison_layer("bitwise_and", "bitwise_and")
Layers.bitwise_or = comparison_layer("bitwise_or", "bitwise_or")
Layers.bitwise_xor = comparison_layer("bitwise_xor", "bitwise_xor")
Layers.left_shift = comparison_layer("left_shift", "left_shift")

function Layers.invert(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").invert(graph, input,
      options.name or "invert_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

Layers.right_shift = comparison_layer("right_shift", "right_shift")

Layers.bessel_k0e = unary_math_layer("bessel_k0e", "bessel_k0e")
Layers.bessel_k1e = unary_math_layer("bessel_k1e", "bessel_k1e")

function Layers.string_length(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").string_length(graph, input,
      options.name or "string_length_layer", options.unit),
    variables = {}, initializers = {},
  }
end

function Layers.substr(graph, input, options)
  options = options or {}
  if type(options.pos) ~= "number" or type(options.len) ~= "number" then
    error("substr layer requires options.pos and options.len", 3)
  end
  return {
    output = require("tensorflow").substr(graph, input, options.pos,
      options.len, options.name or "substr_layer", options.unit),
    variables = {}, initializers = {},
  }
end

function Layers.string_join(graph, options)
  options = options or {}
  if type(options.inputs) ~= "table" then
    error("string_join layer requires options.inputs", 3)
  end
  return {
    output = require("tensorflow").string_join(graph, options.inputs,
      options.separator or "", options.name or "string_join_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.regex_replace(graph, input, options)
  options = options or {}
  if type(options.pattern) ~= "string" or type(options.rewrite) ~= "string" then
    error("regex_replace layer requires options.pattern and options.rewrite",
      3)
  end
  return {
    output = require("tensorflow").regex_replace(graph, input,
      options.pattern, options.rewrite, options.replace_global == true,
      options.name or "regex_replace_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.as_string(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").as_string(graph, input,
      options.name or "as_string_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.string_lower(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").string_lower(graph, input,
      options.name or "string_lower_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.string_upper(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").string_upper(graph, input,
      options.name or "string_upper_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.string_strip(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").string_strip(graph, input,
      options.name or "string_strip_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.reduce_join(graph, input, options)
  options = options or {}
  if type(options.axis) ~= "number" then
    error("reduce_join layer requires options.axis", 3)
  end
  return {
    output = require("tensorflow").reduce_join(graph, input, options.axis,
      options.name or "reduce_join_layer", options.separator,
      options.keep_dims),
    variables = {}, initializers = {},
  }
end

function Layers.ngrams(graph, data, options)
  options = options or {}
  if type(options.data_splits) ~= "table" or
      type(options.ngram_widths) ~= "table" then
    error("ngrams layer requires data_splits and ngram_widths", 3)
  end
  local api = require("tensorflow")
  local splits = options.data_splits
  if type(splits) == "table" then
    splits = api.constant(graph, splits,
      (options.name or "ngrams_layer") .. "/splits", "int32")
  end
  return {
    outputs = api.ngrams(graph, data, splits,
      options.ngram_widths, options.name or "ngrams_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.string_format(graph, options)
  options = options or {}
  if type(options.template) ~= "string" or type(options.inputs) ~= "table" then
    error("string_format layer requires template and inputs", 3)
  end
  return {
    output = require("tensorflow").string_format(graph, options.template,
      options.inputs, options.name or "string_format_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.string_to_number(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").string_to_number(graph, input,
      options.name or "string_to_number_layer", options.out_dtype or
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.string_to_hash_bucket_fast(graph, input, options)
  options = options or {}
  if type(options.num_buckets) ~= "number" then
    error("string_to_hash_bucket_fast layer requires options.num_buckets", 3)
  end
  return {
    output = require("tensorflow").string_to_hash_bucket_fast(graph,
      input, options.num_buckets, options.name or
      "string_to_hash_bucket_fast_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.unicode_encode(graph, input, options)
  options = options or {}
  if options.splits == nil then
    error("unicode_encode layer requires options.splits", 3)
  end
  return {
    output = require("tensorflow").unicode_encode(graph, input,
      options.splits, options.name or "unicode_encode_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.unicode_decode(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").unicode_decode(graph, input,
      options.name or "unicode_decode_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.unicode_script(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").unicode_script(graph, input,
      options.name or "unicode_script_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.unicode_decode_with_offsets(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").unicode_decode_with_offsets(graph, input,
      options.name or "unicode_decode_with_offsets_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.unsorted_segment_join(graph, inputs, segment_ids, options)
  options = options or {}
  return {
    output = require("tensorflow").unsorted_segment_join(graph, inputs,
      segment_ids, options.num_segments,
      options.separator or "", options.name or "unsorted_segment_join_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.regex_full_match(graph, input, options)
  options = options or {}
  if type(options.pattern) ~= "string" then
    error("regex_full_match layer requires options.pattern", 3)
  end
  return {
    output = require("tensorflow").regex_full_match(graph, input,
      options.pattern, options.name or "regex_full_match_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.string_to_hash_bucket_strong(graph, input, options)
  options = options or {}
  if type(options.num_buckets) ~= "number" or
      type(options.key) ~= "table" then
    error("string_to_hash_bucket_strong layer requires num_buckets and key", 3)
  end
  return {
    output = require("tensorflow").string_to_hash_bucket_strong(graph, input,
      options.num_buckets, options.key,
      options.name or "string_to_hash_bucket_strong_layer"),
    variables = {}, initializers = {},
  }
end

Layers.xlogy = binary_special_layer("xlogy", "xlogy")
Layers.xdivy = binary_special_layer("xdivy", "xdivy")
Layers.xlog1py = binary_special_layer("xlog1py", "xlog1py")
Layers.next_after = binary_special_layer("next_after", "next_after")

function Layers.divide_no_nan(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").divide_no_nan(graph, a, b,
      options.name or "divide_no_nan_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matmul(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").matmul(graph, a, b,
      options.name or "matmul_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tensordot(graph, a, b, options)
  options = options or {}
  if type(options.axes) ~= "table" and type(options.axes) ~= "number" then
    error("tensordot layer requires options.axes", 3)
  end
  return {
    output = require("tensorflow").tensordot(graph, a, b, options.axes,
      options.name or "tensordot_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.outer(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").outer(graph, a, b,
      options.name or "outer_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.trace(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").trace(graph, input,
      options.name or "trace_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.diag(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").diag(graph, input,
      options.name or "diag_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_transpose(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_transpose(graph, input,
      options.name or "matrix_transpose_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_determinant(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_determinant(graph, input,
      options.name or "matrix_determinant_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_inverse(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_inverse(graph, input,
      options.name or "matrix_inverse_layer", options.dtype,
      options.adjoint),
    variables = {}, initializers = {},
  }
end

function Layers.cholesky(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").cholesky(graph, input,
      options.name or "cholesky_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.qr(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").qr(graph, input,
      options.full_matrices ~= false, options.name or "qr_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_solve(graph, matrix, rhs, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_solve(graph, matrix, rhs,
      options.name or "matrix_solve_layer", options.dtype, options.adjoint),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_solve_ls(graph, matrix, rhs, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_solve_ls(graph, matrix, rhs,
      options.l2_regularizer or 0, options.name or "matrix_solve_ls_layer",
      options.dtype, options.fast),
    variables = {}, initializers = {},
  }
end

function Layers.cholesky_solve(graph, cholesky, rhs, options)
  options = options or {}
  return {
    output = require("tensorflow").cholesky_solve(graph, cholesky, rhs,
      options.name or "cholesky_solve_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_triangular_solve(graph, matrix, rhs, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_triangular_solve(graph, matrix,
      rhs, options.lower ~= false, options.adjoint == true,
      options.name or "matrix_triangular_solve_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_power(graph, input, options)
  options = options or {}
  if type(options.power) ~= "number" then
    error("matrix_power layer requires options.power", 3)
  end
  return {
    output = require("tensorflow").matrix_power(graph, input, options.power,
      options.name or "matrix_power_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.svd(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").svd(graph, input,
      options.compute_uv ~= false, options.full_matrices == true,
      options.name or "svd_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.lu(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").lu(graph, input,
      options.name or "lu_layer", options.dtype, options.output_idx_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.eig(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").eig(graph, input,
      options.name or "eig_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.eigvals(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").eigvals(graph, input,
      options.name or "eigvals_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.self_adjoint_eig(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").self_adjoint_eig(graph, input,
      options.name or "self_adjoint_eig_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_rank(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_rank(graph, input,
      options.name or "matrix_rank_layer", options.dtype, options.tol),
    variables = {}, initializers = {},
  }
end

function Layers.pinv(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").pinv(graph, input,
      options.name or "pinv_layer", options.dtype, options.tol),
    variables = {}, initializers = {},
  }
end

function Layers.logdet(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").logdet(graph, input,
      options.name or "logdet_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.slogdet(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").slogdet(graph, input,
      options.name or "slogdet_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.global_norm(graph, inputs, options)
  options = options or {}
  return {
    output = require("tensorflow").global_norm(graph, inputs,
      options.name or "global_norm_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_diag_part(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_diag_part(graph, input,
      options.name or "matrix_diag_part_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_set_diag(graph, input, options)
  options = options or {}
  if options.diagonal == nil then
    error("matrix_set_diag layer requires options.diagonal", 3)
  end
  return {
    output = require("tensorflow").matrix_set_diag(graph, input,
      options.diagonal, options.name or "matrix_set_diag_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_band_part(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_band_part(graph, input,
      options.lower or -1, options.upper or -1,
      options.name or "matrix_band_part_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tridiagonal_solve(graph, options)
  options = options or {}
  if options.diagonals == nil or options.rhs == nil then
    error("tridiagonal_solve layer requires diagonals and rhs", 3)
  end
  return {
    output = require("tensorflow").tridiagonal_solve(graph,
      options.diagonals, options.rhs, options.name or "tridiagonal_solve_layer",
      options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.tridiagonal_matmul(graph, options)
  options = options or {}
  if options.superdiag == nil or options.diag == nil or
      options.subdiag == nil or options.rhs == nil then
    error("tridiagonal_matmul layer requires diagonals and rhs", 3)
  end
  return {
    output = require("tensorflow").tridiagonal_matmul(graph,
      options.superdiag, options.diag, options.subdiag, options.rhs,
      options.name or "tridiagonal_matmul_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function segment_layer(operation, label)
  return function(graph, data, segment_ids, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, data, segment_ids,
        options.name or label .. "_layer", options.dtype,
        options.indices_dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.segment_sum = segment_layer("segment_sum", "segment_sum")
Layers.segment_mean = segment_layer("segment_mean", "segment_mean")
Layers.segment_min = segment_layer("segment_min", "segment_min")
Layers.segment_max = segment_layer("segment_max", "segment_max")
Layers.segment_prod = segment_layer("segment_prod", "segment_prod")

local function sparse_segment_layer(operation, label)
  return function(graph, data, options)
    options = options or {}
    if options.indices == nil or options.segment_ids == nil then
      error(label .. " layer requires indices and segment_ids", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, data,
        options.indices, options.segment_ids,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_segment_sum = sparse_segment_layer("sparse_segment_sum",
  "sparse_segment_sum")
Layers.sparse_segment_mean = sparse_segment_layer("sparse_segment_mean",
  "sparse_segment_mean")
Layers.sparse_segment_sqrt_n = sparse_segment_layer("sparse_segment_sqrt_n",
  "sparse_segment_sqrt_n")

local function unsorted_segment_layer(operation, label)
  return function(graph, data, options)
    options = options or {}
    if options.segment_ids == nil or type(options.num_segments) ~= "number" then
      error(label .. " layer requires segment_ids and num_segments", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, data,
        options.segment_ids, options.num_segments,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.unsorted_segment_sum = unsorted_segment_layer("unsorted_segment_sum",
  "unsorted_segment_sum")
Layers.unsorted_segment_prod = unsorted_segment_layer("unsorted_segment_prod",
  "unsorted_segment_prod")

Layers.unsorted_segment_min = unsorted_segment_layer("unsorted_segment_min",
  "unsorted_segment_min")
Layers.unsorted_segment_max = unsorted_segment_layer("unsorted_segment_max",
  "unsorted_segment_max")

local function sparse_segment_num_layer(operation, label)
  return function(graph, data, options)
    options = options or {}
    if options.indices == nil or options.segment_ids == nil or
        type(options.num_segments) ~= "number" then
      error(label .. " layer requires indices, segment_ids, num_segments", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, data,
        options.indices, options.segment_ids, options.num_segments,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_segment_sum_with_num_segments = sparse_segment_num_layer(
  "sparse_segment_sum_with_num_segments",
  "sparse_segment_sum_with_num_segments")
Layers.sparse_segment_mean_with_num_segments = sparse_segment_num_layer(
  "sparse_segment_mean_with_num_segments",
  "sparse_segment_mean_with_num_segments")
Layers.sparse_segment_sqrt_n_with_num_segments = sparse_segment_num_layer(
  "sparse_segment_sqrt_n_with_num_segments",
  "sparse_segment_sqrt_n_with_num_segments")

Layers.reduce_prod = reduction_layer("reduce_prod", "reduce_prod_layer")
Layers.reduce_stddev = reduction_layer("reduce_stddev", "reduce_stddev_layer")
Layers.reduce_logsumexp = reduction_layer("reduce_logsumexp",
  "reduce_logsumexp_layer")
Layers.reduce_all = reduction_layer("reduce_all", "reduce_all_layer")
Layers.reduce_any = reduction_layer("reduce_any", "reduce_any_layer")

function Layers.quantize(graph, input, options)
  options = options or {}
  if options.min_range == nil or options.max_range == nil then
    error("quantize layer requires min_range and max_range", 3)
  end
  return {
    outputs = require("tensorflow").quantize(graph, input,
      options.min_range, options.max_range, options.name or "quantize_layer",
      options),
    variables = {}, initializers = {},
  }
end

function Layers.dequantize(graph, input, options)
  options = options or {}
  if options.min_range == nil or options.max_range == nil then
    error("dequantize layer requires min_range and max_range", 3)
  end
  return {
    output = require("tensorflow").dequantize(graph, input,
      options.min_range, options.max_range, options.name or "dequantize_layer",
      options),
    variables = {}, initializers = {},
  }
end

function Layers.fake_quant_with_min_max_args(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").fake_quant_with_min_max_args(graph, input,
      options.name or "fake_quant_with_min_max_args_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.fake_quant_with_min_max_vars(graph, input, options)
  options = options or {}
  if options.min_range == nil or options.max_range == nil then
    error("fake_quant_with_min_max_vars layer requires min/max ranges", 3)
  end
  return {
    output = require("tensorflow").fake_quant_with_min_max_vars(graph, input,
      options.min_range, options.max_range,
      options.name or "fake_quant_with_min_max_vars_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.fake_quant_with_min_max_vars_per_channel(graph, input, options)
  options = options or {}
  if options.min_range == nil or options.max_range == nil then
    error("fake_quant_with_min_max_vars_per_channel layer requires ranges", 3)
  end
  return {
    output = require("tensorflow").fake_quant_with_min_max_vars_per_channel(
      graph, input, options.min_range, options.max_range,
      options.name or "fake_quant_with_min_max_vars_per_channel_layer",
      options),
    variables = {}, initializers = {},
  }
end

function Layers.random_uniform(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("random_uniform layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").random_uniform(graph, options.shape,
      options.name or "random_uniform_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_normal(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("random_normal layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").random_normal(graph, options.shape,
      options.name or "random_normal_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_shuffle(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").random_shuffle(graph, input,
      options.name or "random_shuffle_layer", options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_gamma(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or options.alpha == nil then
    error("random_gamma layer requires shape and alpha", 3)
  end
  return {
    output = require("tensorflow").random_gamma(graph, options.shape,
      options.alpha, options.name or "random_gamma_layer", options.dtype,
      options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_poisson(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or options.rate == nil then
    error("random_poisson layer requires shape and rate", 3)
  end
  return {
    output = require("tensorflow").random_poisson(graph, options.shape,
      options.rate, options.name or "random_poisson_layer", options.dtype,
      options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_uniform(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" then
    error("stateless_uniform layer requires shape and seed", 3)
  end
  return {
    output = require("tensorflow").stateless_uniform(graph, options.shape,
      options.seed, options.name or "stateless_uniform_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_normal(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" then
    error("stateless_normal layer requires shape and seed", 3)
  end
  return {
    output = require("tensorflow").stateless_normal(graph, options.shape,
      options.seed, options.name or "stateless_normal_layer", options.dtype,
      options.mean, options.stddev),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_uniform_full_int(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" then
    error("stateless_random_uniform_full_int layer requires shape and seed", 3)
  end
  return {
    output = require("tensorflow").stateless_random_uniform_full_int(graph,
      options.shape, options.seed,
      options.name or "stateless_random_uniform_full_int_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_gamma(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" or
      options.alpha == nil then
    error("stateless_random_gamma layer requires shape, seed, alpha", 3)
  end
  local api = require("tensorflow")
  local alpha = options.alpha
  if type(alpha) == "number" then
    alpha = api.constant(graph, alpha,
      (options.name or "stateless_random_gamma_layer") .. "/alpha", "float32")
  end
  return {
    output = api.stateless_random_gamma(graph,
      options.shape, options.seed, alpha,
      options.name or "stateless_random_gamma_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_poisson(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" or
      options.lam == nil then
    error("stateless_random_poisson layer requires shape, seed, lam", 3)
  end
  local api = require("tensorflow")
  local lam = options.lam
  if type(lam) == "number" then
    lam = api.constant(graph, lam,
      (options.name or "stateless_random_poisson_layer") .. "/lam", "float32")
  end
  return {
    output = api.stateless_random_poisson(graph,
      options.shape, options.seed, lam,
      options.name or "stateless_random_poisson_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.image_transform(graph, image, options)
  options = options or {}
  if options.transforms == nil or type(options.output_shape) ~= "table" then
    error("image_transform layer requires transforms and output_shape", 3)
  end
  return {
    output = require("tensorflow").image.image_transform(graph, image,
      options.transforms, options.output_shape,
      options.name or "image_transform_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.image_translate(graph, image, options)
  options = options or {}
  if type(options.dx) ~= "number" or type(options.dy) ~= "number" or
      type(options.output_shape) ~= "table" then
    error("image_translate layer requires dx, dy, output_shape", 3)
  end
  return {
    output = require("tensorflow").image.image_translate(graph, image,
      options.dx, options.dy, options.output_shape,
      options.name or "image_translate_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.image_scale(graph, image, options)
  options = options or {}
  if type(options.sx) ~= "number" or type(options.sy) ~= "number" or
      type(options.output_shape) ~= "table" then
    error("image_scale layer requires sx, sy, output_shape", 3)
  end
  return {
    output = require("tensorflow").image.image_scale(graph, image,
      options.sx, options.sy, options.output_shape,
      options.name or "image_scale_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.image_rotate(graph, image, options)
  options = options or {}
  if type(options.angle) ~= "number" or
      type(options.output_shape) ~= "table" then
    error("image_rotate layer requires angle and output_shape", 3)
  end
  return {
    output = require("tensorflow").image.image_rotate(graph, image,
      options.angle, options.output_shape,
      options.name or "image_rotate_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.scale_and_translate(graph, image, options)
  options = options or {}
  if type(options.size) ~= "table" or type(options.scale) ~= "table" or
      type(options.translation) ~= "table" then
    error("scale_and_translate layer requires size, scale, translation", 3)
  end
  return {
    output = require("tensorflow").image.scale_and_translate(graph, image,
      options.size, options.scale, options.translation,
      options.name or "scale_and_translate_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.extract_glimpse(graph, image, options)
  options = options or {}
  if options.size == nil or options.offsets == nil then
    error("extract_glimpse layer requires size and offsets", 3)
  end
  return {
    output = require("tensorflow").image.extract_glimpse(graph, image,
      options.size, options.offsets, options.name or "extract_glimpse_layer",
      options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.draw_bounding_boxes(graph, image, options)
  options = options or {}
  if options.boxes == nil then
    error("draw_bounding_boxes layer requires options.boxes", 3)
  end
  return {
    output = require("tensorflow").image.draw_bounding_boxes(graph, image,
      options.boxes, options.name or "draw_bounding_boxes_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sample_distorted_bounding_box(graph, options)
  options = options or {}
  if type(options.image_size) ~= "table" or options.bounding_boxes == nil then
    error("sample_distorted_bounding_box layer requires image_size and boxes",
      3)
  end
  return {
    outputs = require("tensorflow").image.sample_distorted_bounding_box(graph,
      options.image_size, options.bounding_boxes,
      options.min_object_covered or 0.1,
      options.name or "sample_distorted_bounding_box_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.non_max_suppression_overlaps(graph, options)
  options = options or {}
  if options.overlaps == nil or options.scores == nil then
    error("non_max_suppression_overlaps layer requires overlaps and scores", 3)
  end
  return {
    output = require("tensorflow").image.non_max_suppression_overlaps(graph,
      options.overlaps, options.scores, options.max_output_size or 10,
      options.overlap_threshold or 0.5, options.score_threshold or 0,
      options.name or "non_max_suppression_overlaps_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.resize_with_pad(graph, image, options)
  options = options or {}
  if type(options.target_height) ~= "number" or
      type(options.target_width) ~= "number" then
    error("resize_with_pad layer requires target dimensions", 3)
  end
  return {
    output = require("tensorflow").image.resize_with_pad(graph, image,
      options.target_height, options.target_width,
      options.name or "resize_with_pad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.rot90(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.rot90(graph, image,
      options.k or 1, options.name or "rot90_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.central_crop(graph, image, options)
  options = options or {}
  if type(options.fraction) ~= "number" then
    error("central_crop layer requires options.fraction", 3)
  end
  return {
    output = require("tensorflow").image.central_crop(graph, image,
      options.fraction, options.name or "central_crop_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.flip_left_right(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.flip_left_right(graph, image,
      options.name or "flip_left_right_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.flip_up_down(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.flip_up_down(graph, image,
      options.name or "flip_up_down_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.transpose_image(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.transpose_image(graph, image,
      options.name or "transpose_image_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.rgb_to_hsv(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.rgb_to_hsv(graph, image,
      options.name or "rgb_to_hsv_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.hsv_to_rgb(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.hsv_to_rgb(graph, image,
      options.name or "hsv_to_rgb_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.adjust_jpeg_quality(graph, image, options)
  options = options or {}
  if type(options.quality) ~= "number" then
    error("adjust_jpeg_quality layer requires options.quality", 3)
  end
  return {
    output = require("tensorflow").image.adjust_jpeg_quality(graph, image,
      options.quality, options.name or "adjust_jpeg_quality_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.per_image_standardization(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.per_image_standardization(graph,
      image, options.name or "per_image_standardization_layer", options.dtype,
      options.epsilon),
    variables = {}, initializers = {},
  }
end

function Layers.encode_jpeg_variable_quality(graph, image, options)
  options = options or {}
  if type(options.quality) ~= "number" then
    error("encode_jpeg_variable_quality layer requires options.quality", 3)
  end
  local api = require("tensorflow")
  local quality = options.quality
  if type(quality) == "number" then
    quality = api.constant(graph, quality,
      (options.name or "encode_jpeg_variable_quality_layer") .. "/quality",
      "int32")
  end
  return {
    output = api.image.encode_jpeg_variable_quality(graph, image, quality,
      options.name or "encode_jpeg_variable_quality_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.is_non_decreasing(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").is_non_decreasing(graph, input,
      options.name or "is_non_decreasing_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.is_strictly_increasing(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").is_strictly_increasing(graph, input,
      options.name or "is_strictly_increasing_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.floor_mod(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").floor_mod(graph, a, b,
      options.name or "floor_mod_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.reciprocal_no_nan(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").reciprocal_no_nan(graph, input,
      options.name or "reciprocal_no_nan_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.cumulative_logsumexp(graph, input, options)
  options = options or {}
  if type(options.axis) ~= "number" then
    error("cumulative_logsumexp layer requires options.axis", 3)
  end
  return {
    output = require("tensorflow").cumulative_logsumexp(graph, input,
      options.axis, options.name or "cumulative_logsumexp_layer",
      options.dtype, options.exclusive, options.reverse),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_binomial(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" or
      options.counts == nil or options.probs == nil then
    error("stateless_random_binomial layer requires shape, seed, counts, probs",
      3)
  end
  return {
    output = require("tensorflow").stateless_random_binomial(graph,
      options.shape, options.seed, options.counts, options.probs,
      options.name or "stateless_random_binomial_layer", options.dtype,
      options.out_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_truncated_normal(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or type(options.seed) ~= "table" then
    error("stateless_truncated_normal layer requires shape and seed", 3)
  end
  return {
    output = require("tensorflow").stateless_truncated_normal(graph,
      options.shape, options.seed,
      options.name or "stateless_truncated_normal_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_shuffle(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").stateless_shuffle(graph, input,
      options.key or 0, options.counter or 0,
      options.name or "stateless_shuffle_layer", options.alg),
    variables = {}, initializers = {},
  }
end

function Layers.bincount(graph, input, options)
  options = options or {}
  if type(options.size) ~= "number" then
    error("bincount layer requires options.size", 3)
  end
  return {
    output = require("tensorflow").bincount(graph, input, options.size,
      options.weights, options.name or "bincount_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.unique_with_counts(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").unique_with_counts(graph, input,
      options.name or "unique_with_counts_layer", options.dtype,
      options.out_idx),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_diag(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_diag(graph, input,
      options.name or "matrix_diag_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_logarithm(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_logarithm(graph, input,
      options.name or "matrix_logarithm_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_square_root(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_square_root(graph, input,
      options.name or "matrix_square_root_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.matrix_exponential(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").matrix_exponential(graph, input,
      options.name or "matrix_exponential_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.log_matrix_determinant(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").log_matrix_determinant(graph, input,
      options.name or "log_matrix_determinant_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function window_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if type(options.length) ~= "number" then
      error(label .. " layer requires options.length", 3)
    end
    return {
      output = require("tensorflow").signal[operation](graph, options.length,
        options.periodic ~= false, options.name or label .. "_layer"),
      variables = {}, initializers = {},
    }
  end
end

Layers.hann_window = window_layer("hann_window", "hann_window")
Layers.hamming_window = window_layer("hamming_window", "hamming_window")
Layers.bartlett_window = window_layer("bartlett_window", "bartlett_window")
Layers.blackman_window = window_layer("blackman_window", "blackman_window")

function Layers.kaiser_window(graph, options)
  options = options or {}
  if type(options.length) ~= "number" or type(options.beta) ~= "number" then
    error("kaiser_window layer requires options.length and options.beta", 3)
  end
  return {
    output = require("tensorflow").signal.kaiser_window(graph,
      options.length, options.beta, options.periodic ~= false,
      options.name or "kaiser_window_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.gaussian_window(graph, options)
  options = options or {}
  if type(options.length) ~= "number" or type(options.stddev) ~= "number" then
    error("gaussian_window layer requires options.length and options.stddev", 3)
  end
  return {
    output = require("tensorflow").signal.gaussian_window(graph,
      options.length, options.stddev, options.name or "gaussian_window_layer"),
    variables = {}, initializers = {},
  }
end

Layers.bartlett_hann_window = window_layer("bartlett_hann_window",
  "bartlett_hann_window")
Layers.bohman_window = window_layer("bohman_window", "bohman_window")
Layers.nuttall_window = window_layer("nuttall_window", "nuttall_window")
Layers.flat_top_window = window_layer("flat_top_window", "flat_top_window")

function Layers.encode_base64(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").encode_base64(graph, input,
      options.name or "encode_base64_layer", options.pad),
    variables = {}, initializers = {},
  }
end

function Layers.decode_base64(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").decode_base64(graph, input,
      options.name or "decode_base64_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.read_file(graph, options)
  options = options or {}
  if options.filename == nil then
    error("read_file layer requires options.filename", 3)
  end
  local api = require("tensorflow")
  local filename = options.filename
  if type(filename) == "string" then
    filename = api.constant(graph, filename,
      (options.name or "read_file_layer") .. "/filename", "string")
  end
  return {
    output = api.io.read_file(graph, filename,
      options.name or "read_file_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.write_file(graph, options)
  options = options or {}
  if options.filename == nil or options.contents == nil then
    error("write_file layer requires filename and contents", 3)
  end
  local api = require("tensorflow")
  local prefix = options.name or "write_file_layer"
  local filename = options.filename
  local contents = options.contents
  if type(filename) == "string" then
    filename = api.constant(graph, filename, prefix .. "/filename", "string")
  end
  if type(contents) == "string" then
    contents = api.constant(graph, contents, prefix .. "/contents", "string")
  end
  return {
    output = api.io.write_file(graph, filename, contents, prefix),
    variables = {}, initializers = {},
  }
end

function Layers.matching_files(graph, options)
  options = options or {}
  if options.pattern == nil then
    error("matching_files layer requires options.pattern", 3)
  end
  local api = require("tensorflow")
  local pattern = options.pattern
  if type(pattern) == "string" then
    pattern = api.constant(graph, pattern,
      (options.name or "matching_files_layer") .. "/pattern", "string")
  end
  return {
    output = api.io.matching_files(graph, pattern,
      options.name or "matching_files_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.rint(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").rint(graph, input,
      options.name or "rint_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.squared_difference(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").squared_difference(graph, a, b,
      options.name or "squared_difference_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.atan2(graph, y, x, options)
  options = options or {}
  return {
    output = require("tensorflow").atan2(graph, y, x,
      options.name or "atan2_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.encode_png(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.encode_png(graph, image,
      options.name or "encode_png_layer", options.compression),
    variables = {}, initializers = {},
  }
end

function Layers.decode_png(graph, options)
  options = options or {}
  if options.contents == nil then
    error("decode_png layer requires options.contents", 3)
  end
  return {
    output = require("tensorflow").image.decode_png(graph, options.contents,
      options.name or "decode_png_layer", options.channels, options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.encode_jpeg(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.encode_jpeg(graph, image,
      options.name or "encode_jpeg_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.decode_jpeg(graph, options)
  options = options or {}
  if options.contents == nil then
    error("decode_jpeg layer requires options.contents", 3)
  end
  return {
    output = require("tensorflow").image.decode_jpeg(graph, options.contents,
      options.name or "decode_jpeg_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.decode_image(graph, options)
  options = options or {}
  if options.contents == nil then
    error("decode_image layer requires options.contents", 3)
  end
  return {
    output = require("tensorflow").image.decode_image(graph, options.contents,
      options.name or "decode_image_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.sigmoid_cross_entropy_with_logits(graph, logits, labels, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.sigmoid_cross_entropy_with_logits(graph,
      logits, labels, options.name or "sigmoid_cross_entropy_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.softmax_cross_entropy_with_logits(graph, logits, labels, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.softmax_cross_entropy_with_logits(graph,
      logits, labels, options.name or "softmax_cross_entropy_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_softmax_cross_entropy_with_logits(graph, logits, labels,
    options)
  options = options or {}
  return {
    output = require("tensorflow").nn.sparse_softmax_cross_entropy_with_logits(
      graph, logits, labels, options.name or
      "sparse_softmax_cross_entropy_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.log_poisson_loss(graph, logits, labels, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.log_poisson_loss(graph, logits, labels,
      options.name or "log_poisson_loss_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.weighted_cross_entropy_with_logits(graph, logits, labels,
    options)
  options = options or {}
  if options.pos_weight == nil then
    error("weighted_cross_entropy_with_logits layer requires pos_weight", 3)
  end
  return {
    output = require("tensorflow").nn.weighted_cross_entropy_with_logits(graph,
      logits, labels, options.pos_weight,
      options.name or "weighted_cross_entropy_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.spectrogram(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.spectrogram(graph, input,
      options.window_size or 8, options.stride or 4,
      options.name or "spectrogram_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.power_to_db(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.power_to_db(graph, input,
      options.ref, options.amin, options.top_db,
      options.name or "power_to_db_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.amplitude_to_db(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").signal.amplitude_to_db(graph, input,
      options.ref, options.amin, options.top_db,
      options.name or "amplitude_to_db_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.vorbis_window(graph, options)
  options = options or {}
  if type(options.length) ~= "number" then
    error("vorbis_window layer requires options.length", 3)
  end
  return {
    output = require("tensorflow").signal.vorbis_window(graph,
      options.length, options.name or "vorbis_window_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.string_split(graph, input, options)
  options = options or {}
  if type(options.separator) ~= "string" then
    error("string_split layer requires options.separator", 3)
  end
  return {
    outputs = require("tensorflow").string_split(graph, input,
      options.separator, options.skip_empty,
      options.name or "string_split_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.moments(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").nn.moments(graph, input,
      options.axes or { 0 }, options.name or "moments_layer", options.dtype,
      options.keep_dims),
    variables = {}, initializers = {},
  }
end

function Layers.embedding_lookup(graph, params, ids, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.embedding_lookup(graph, params, ids,
      options.name or "embedding_lookup_layer", options.dtype,
      options.ids_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.l2_loss(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.l2_loss(graph, input,
      options.name or "l2_loss_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.compute_average_loss(graph, loss, options)
  options = options or {}
  if options.global_batch_size == nil then
    error("compute_average_loss layer requires global_batch_size", 3)
  end
  return {
    output = require("tensorflow").nn.compute_average_loss(graph, loss,
      options.global_batch_size, options.name or "compute_average_loss_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.lrn(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.lrn(graph, input,
      options.name or "lrn_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.bytes_split(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").bytes_split(graph, input,
      options.name or "bytes_split_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.unicode_split(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").unicode_split(graph, input,
      options.name or "unicode_split_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.random_brightness(graph, image, options)
  options = options or {}
  if type(options.max_delta) ~= "number" then
    error("random_brightness layer requires options.max_delta", 3)
  end
  return {
    output = require("tensorflow").image.random_brightness(graph, image,
      options.max_delta, options.name or "random_brightness_layer",
      options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_contrast(graph, image, options)
  options = options or {}
  return {
    output = require("tensorflow").image.random_contrast(graph, image,
      options.lower or 0.5, options.upper or 1.5,
      options.name or "random_contrast_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.bucketize(graph, input, options)
  options = options or {}
  if type(options.boundaries) ~= "table" then
    error("bucketize layer requires options.boundaries", 3)
  end
  return {
    output = require("tensorflow").bucketize(graph, input,
      options.boundaries, options.name or "bucketize_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function division_variant_layer(operation, label)
  return function(graph, a, b, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, a, b,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.floor_div = division_variant_layer("floor_div", "floor_div")
Layers.truncate_div = division_variant_layer("truncate_div", "truncate_div")
Layers.truncate_mod = division_variant_layer("truncate_mod", "truncate_mod")

function Layers.crelu(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.crelu(graph, input,
      options.name or "crelu_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function activation_gradient_layer(operation, label)
  return function(graph, gradients, features, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, gradients, features,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.relu_grad = activation_gradient_layer("relu_grad", "relu_grad")
Layers.relu6_grad = activation_gradient_layer("relu6_grad", "relu6_grad")
Layers.elu_grad = activation_gradient_layer("elu_grad", "elu_grad")
Layers.softplus_grad = activation_gradient_layer("softplus_grad",
  "softplus_grad")
Layers.tanh_grad = activation_gradient_layer("tanh_grad", "tanh_grad")

Layers.sigmoid_grad = activation_gradient_layer("sigmoid_grad", "sigmoid_grad")
Layers.softsign_grad = activation_gradient_layer("softsign_grad",
  "softsign_grad")
Layers.rsqrt_grad = activation_gradient_layer("rsqrt_grad", "rsqrt_grad")
Layers.sqrt_grad = activation_gradient_layer("sqrt_grad", "sqrt_grad")
Layers.reciprocal_grad = activation_gradient_layer("reciprocal_grad",
  "reciprocal_grad")

function Layers.avg_pool_grad(graph, options)
  options = options or {}
  if options.orig_input_shape == nil or options.grad == nil then
    error("avg_pool_grad layer requires orig_input_shape and grad", 3)
  end
  return {
    output = require("tensorflow").nn.avg_pool_grad(graph,
      options.orig_input_shape, options.grad, options.ksize or 2,
      options.strides or 2, options.padding or "VALID",
      options.name or "avg_pool_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool_grad(graph, options)
  options = options or {}
  if options.orig_input == nil or options.orig_output == nil or
      options.grad == nil then
    error("max_pool_grad layer requires orig_input, orig_output, grad", 3)
  end
  return {
    output = require("tensorflow").nn.max_pool_grad(graph,
      options.orig_input, options.orig_output, options.grad,
      options.ksize or 2, options.strides or 2, options.padding or "VALID",
      options.name or "max_pool_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.avg_pool3d_grad(graph, options)
  options = options or {}
  if options.orig_input_shape == nil or options.grad == nil then
    error("avg_pool3d_grad layer requires orig_input_shape and grad", 3)
  end
  return {
    output = require("tensorflow").nn.avg_pool3d_grad(graph,
      options.orig_input_shape, options.grad, options.ksize or 2,
      options.strides or 2, options.padding or "VALID",
      options.name or "avg_pool3d_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool3d_grad(graph, options)
  options = options or {}
  if options.orig_input == nil or options.orig_output == nil or
      options.grad == nil then
    error("max_pool3d_grad layer requires orig_input, orig_output, grad", 3)
  end
  return {
    output = require("tensorflow").nn.max_pool3d_grad(graph,
      options.orig_input, options.orig_output, options.grad,
      options.ksize or 2, options.strides or 2, options.padding or "VALID",
      options.name or "max_pool3d_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool_with_argmax(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").nn.max_pool_with_argmax(graph, input,
      options.ksize or 2, options.strides or 2,
      options.padding or "VALID",
      options.name or "max_pool_with_argmax_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.conv2d_backprop_input(graph, options)
  options = options or {}
  if options.output_shape == nil or options.filter == nil or
      options.out_backprop == nil then
    error("conv2d_backprop_input layer requires shape/filter/gradient", 3)
  end
  return {
    output = require("tensorflow").nn.conv2d_backprop_input(graph,
      options.output_shape, options.filter, options.out_backprop,
      options.strides or 1, options.padding or "SAME",
      options.name or "conv2d_backprop_input_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.conv2d_backprop_filter(graph, options)
  options = options or {}
  if options.input == nil or options.filter_sizes == nil or
      options.out_backprop == nil then
    error("conv2d_backprop_filter layer requires input/filter_sizes/gradient",
      3)
  end
  return {
    output = require("tensorflow").nn.conv2d_backprop_filter(graph,
      options.input, options.filter_sizes, options.out_backprop,
      options.strides or 1, options.padding or "SAME",
      options.name or "conv2d_backprop_filter_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.depthwise_conv2d_backprop_input(graph, options)
  options = options or {}
  if options.input_sizes == nil or options.filter == nil or
      options.out_backprop == nil then
    error("depthwise_conv2d_backprop_input layer requires sizes/filter/grad",
      3)
  end
  return {
    output = require("tensorflow").nn.depthwise_conv2d_backprop_input(graph,
      options.input_sizes, options.filter, options.out_backprop,
      options.strides or 1, options.padding or "SAME",
      options.name or "depthwise_conv2d_backprop_input_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.depthwise_conv2d_backprop_filter(graph, options)
  options = options or {}
  if options.input == nil or options.filter_sizes == nil or
      options.out_backprop == nil then
    error("depthwise_conv2d_backprop_filter layer requires input/sizes/grad",
      3)
  end
  return {
    output = require("tensorflow").nn.depthwise_conv2d_backprop_filter(graph,
      options.input, options.filter_sizes, options.out_backprop,
      options.strides or 1, options.padding or "SAME",
      options.name or "depthwise_conv2d_backprop_filter_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.conv3d_backprop_filter(graph, options)
  options = options or {}
  if options.input == nil or options.filter_sizes == nil or
      options.out_backprop == nil then
    error("conv3d_backprop_filter layer requires input/sizes/grad", 3)
  end
  return {
    output = require("tensorflow").nn.conv3d_backprop_filter(graph,
      options.input, options.filter_sizes, options.out_backprop,
      options.strides or 1, options.padding or "SAME",
      options.name or "conv3d_backprop_filter_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.fused_batch_norm(graph, input, options)
  options = options or {}
  if options.scale == nil or options.offset == nil or options.mean == nil or
      options.variance == nil then
    error("fused_batch_norm layer requires scale, offset, mean, variance", 3)
  end
  return {
    outputs = require("tensorflow").nn.fused_batch_norm(graph, input,
      options.scale, options.offset, options.mean, options.variance,
      options.name or "fused_batch_norm_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.fused_batch_norm_v3(graph, input, options)
  options = options or {}
  if options.scale == nil or options.offset == nil or options.mean == nil or
      options.variance == nil then
    error("fused_batch_norm_v3 layer requires scale, offset, mean, variance", 3)
  end
  return {
    outputs = require("tensorflow").nn.fused_batch_norm_v3(graph, input,
      options.scale, options.offset, options.mean, options.variance,
      options.name or "fused_batch_norm_v3_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.fused_batch_norm_grad(graph, options)
  options = options or {}
  if options.y_backprop == nil or options.x == nil or options.scale == nil or
      options.mean == nil or options.variance == nil then
    error("fused_batch_norm_grad layer requires y_backprop/x/scale/mean/var",
      3)
  end
  return {
    outputs = require("tensorflow").nn.fused_batch_norm_grad(graph,
      options.y_backprop, options.x, options.scale, options.mean,
      options.variance, options.name or "fused_batch_norm_grad_layer",
      options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.conv3d_transpose(graph, input, filter, options)
  options = options or {}
  if options.output_shape == nil then
    error("conv3d_transpose layer requires options.output_shape", 3)
  end
  return {
    output = require("tensorflow").nn.conv3d_transpose(graph, input, filter,
      options.output_shape, options.strides or 1, options.padding or "SAME",
      options.name or "conv3d_transpose_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.ctc_loss(graph, options)
  options = options or {}
  if options.inputs == nil or options.labels_indices == nil or
      options.labels_values == nil or options.sequence_length == nil then
    error("ctc_loss layer requires inputs, labels, sequence_length", 3)
  end
  return {
    outputs = require("tensorflow").nn.ctc_loss(graph, options.inputs,
      options.labels_indices, options.labels_values,
      options.sequence_length, options.name or "ctc_loss_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.top_k(graph, input, options)
  options = options or {}
  if type(options.k) ~= "number" then
    error("top_k layer requires options.k", 3)
  end
  return {
    outputs = require("tensorflow").top_k(graph, input, options.k,
      options.name or "top_k_layer", options.dtype, options.sorted),
    variables = {}, initializers = {},
  }
end

function Layers.nce_loss(graph, options)
  options = options or {}
  if options.inputs == nil or options.weights == nil or
      options.biases == nil or options.labels == nil or
      type(options.num_sampled) ~= "number" then
    error("nce_loss layer requires inputs/weights/biases/labels/num_sampled", 3)
  end
  return {
    output = require("tensorflow").nn.nce_loss(graph, options.inputs,
      options.weights, options.biases, options.labels, options.num_sampled,
      options.name or "nce_loss_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sampled_softmax_loss(graph, options)
  options = options or {}
  if options.inputs == nil or options.weights == nil or
      options.biases == nil or options.labels == nil or
      type(options.num_sampled) ~= "number" then
    error("sampled_softmax_loss layer requires operands and num_sampled", 3)
  end
  return {
    output = require("tensorflow").nn.sampled_softmax_loss(graph,
      options.inputs, options.weights, options.biases, options.labels,
      options.num_sampled, options.name or "sampled_softmax_loss_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.ctc_greedy_decoder(graph, options)
  options = options or {}
  if options.inputs == nil or options.sequence_length == nil then
    error("ctc_greedy_decoder layer requires inputs and sequence_length", 3)
  end
  return {
    outputs = require("tensorflow").nn.ctc_greedy_decoder(graph,
      options.inputs, options.sequence_length,
      options.name or "ctc_greedy_decoder_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.ctc_beam_search_decoder(graph, options)
  options = options or {}
  if options.inputs == nil or options.sequence_length == nil then
    error("ctc_beam_search_decoder layer requires inputs and sequence_length",
      3)
  end
  return {
    outputs = require("tensorflow").nn.ctc_beam_search_decoder(graph,
      options.inputs, options.sequence_length, options.beam_width or 100,
      options.top_paths or 1,
      options.name or "ctc_beam_search_decoder_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.bias_add_grad(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").bias_add_grad(graph, input,
      options.name or "bias_add_grad_layer", options.dtype,
      options.data_format),
    variables = {}, initializers = {},
  }
end

function Layers.leaky_relu_grad(graph, gradients, features, options)
  options = options or {}
  return {
    output = require("tensorflow").leaky_relu_grad(graph, gradients, features,
      options.name or "leaky_relu_grad_layer", options.dtype, options.alpha),
    variables = {}, initializers = {},
  }
end

function Layers.decode_gif(graph, options)
  options = options or {}
  if options.contents == nil then
    error("decode_gif layer requires options.contents", 3)
  end
  return {
    output = require("tensorflow").image.decode_gif(graph, options.contents,
      options.name or "decode_gif_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.decode_bmp(graph, options)
  options = options or {}
  if options.contents == nil then
    error("decode_bmp layer requires options.contents", 3)
  end
  return {
    output = require("tensorflow").image.decode_bmp(graph, options.contents,
      options.name or "decode_bmp_layer", options.channels),
    variables = {}, initializers = {},
  }
end

function Layers.extract_jpeg_shape(graph, options)
  options = options or {}
  if options.contents == nil then
    error("extract_jpeg_shape layer requires options.contents", 3)
  end
  return {
    output = require("tensorflow").image.extract_jpeg_shape(graph,
      options.contents, options.name or "extract_jpeg_shape_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.add_n(graph, inputs, options)
  options = options or {}
  return {
    output = require("tensorflow").add_n(graph, inputs,
      options.name or "add_n_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.complex_abs(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").complex_abs(graph, input,
      options.name or "complex_abs_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.conj(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").conj(graph, input,
      options.name or "conj_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.real(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").real(graph, input,
      options.name or "real_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.imag(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").imag(graph, input,
      options.name or "imag_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.roll(graph, input, options)
  options = options or {}
  if options.shift == nil or options.axis == nil then
    error("roll layer requires options.shift and options.axis", 3)
  end
  return {
    output = require("tensorflow").roll(graph, input, options.shift,
      options.axis, options.name or "roll_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.unstack(graph, input, options)
  options = options or {}
  if type(options.num) ~= "number" then
    error("unstack layer requires options.num", 3)
  end
  return {
    outputs = require("tensorflow").unstack(graph, input, options.num,
      options.axis, options.name or "unstack_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.ensure_shape(graph, input, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("ensure_shape layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").ensure_shape(graph, input,
      options.shape, options.name or "ensure_shape_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.nextafter(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").next_after(graph, a, b,
      options.name or "nextafter_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.cross(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").cross(graph, a, b,
      options.name or "cross_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.argsort(graph, input, options)
  options = options or {}
  if type(options.length) ~= "number" then
    error("argsort layer requires options.length", 3)
  end
  return {
    output = require("tensorflow").argsort(graph, input, options.length,
      options.name or "argsort_layer", options.dtype, options.descending),
    variables = {}, initializers = {},
  }
end

function Layers.invert_permutation(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").invert_permutation(graph, input,
      options.name or "invert_permutation_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.norm(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").norm(graph, input, options.axes,
      options.ord, options.name or "norm_layer", options.dtype,
      options.keep_dims),
    variables = {}, initializers = {},
  }
end

function Layers.diag_part(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").diag_part(graph, input,
      options.name or "diag_part_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.vecmat(graph, vector, matrix, options)
  options = options or {}
  return {
    output = require("tensorflow").vecmat(graph, vector, matrix,
      options.name or "vecmat_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.batch_matmul(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").batch_matmul(graph, a, b,
      options.name or "batch_matmul_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.matvec(graph, matrix, vector, options)
  options = options or {}
  return {
    output = require("tensorflow").matvec(graph, matrix, vector,
      options.name or "matvec_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.broadcast_to(graph, input, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("broadcast_to layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").broadcast_to(graph, input, options.shape,
      options.name or "broadcast_to_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.reverse_sequence(graph, input, options)
  options = options or {}
  if options.lengths == nil then
    error("reverse_sequence layer requires options.lengths", 3)
  end
  return {
    output = require("tensorflow").reverse_sequence(graph, input,
      options.lengths, options.seq_dim or 0, options.batch_dim or 0,
      options.name or "reverse_sequence_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tensor_scatter_nd_add(graph, options)
  options = options or {}
  if options.tensor == nil or options.indices == nil or
      options.updates == nil then
    error("tensor_scatter_nd_add layer requires tensor/indices/updates", 3)
  end
  return {
    output = require("tensorflow").tensor_scatter_nd_add(graph,
      options.tensor, options.indices, options.updates,
      options.name or "tensor_scatter_nd_add_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.batch_to_space_nd(graph, input, options)
  options = options or {}
  if options.block_shape == nil or options.crops == nil then
    error("batch_to_space_nd layer requires block_shape and crops", 3)
  end
  return {
    output = require("tensorflow").batch_to_space_nd(graph, input,
      options.block_shape, options.crops,
      options.name or "batch_to_space_nd_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.space_to_batch_nd(graph, input, options)
  options = options or {}
  if options.block_shape == nil or options.paddings == nil then
    error("space_to_batch_nd layer requires block_shape and paddings", 3)
  end
  return {
    output = require("tensorflow").space_to_batch_nd(graph, input,
      options.block_shape, options.paddings,
      options.name or "space_to_batch_nd_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function scatter_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.tensor == nil or options.indices == nil or
        options.updates == nil then
      error(label .. " layer requires tensor/indices/updates", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, options.tensor,
        options.indices, options.updates, options.name or label .. "_layer",
        options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.tensor_scatter_nd_sub = scatter_layer("tensor_scatter_nd_sub",
  "tensor_scatter_nd_sub")
Layers.tensor_scatter_nd_min = scatter_layer("tensor_scatter_nd_min",
  "tensor_scatter_nd_min")
Layers.tensor_scatter_nd_max = scatter_layer("tensor_scatter_nd_max",
  "tensor_scatter_nd_max")

function Layers.concat(graph, inputs, options)
  options = options or {}
  if options.axis == nil then
    error("concat layer requires options.axis", 3)
  end
  return {
    output = require("tensorflow").concat(graph, inputs, options.axis,
      options.name or "concat_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.einsum(graph, options)
  options = options or {}
  if type(options.equation) ~= "string" or type(options.inputs) ~= "table" then
    error("einsum layer requires equation and inputs", 3)
  end
  return {
    output = require("tensorflow").einsum(graph, options.equation,
      options.inputs, options.name or "einsum_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.unicode_transcode(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").unicode_transcode(graph, input,
      options.name or "unicode_transcode_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.zeros(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("zeros layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").zeros(graph, options.shape,
      options.name or "zeros_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.ones(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("ones layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").ones(graph, options.shape,
      options.name or "ones_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.bias_add(graph, input, bias, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.bias_add(graph, input, bias,
      options.name or "bias_add_layer", options.data_format, options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.log_sigmoid(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.log_sigmoid(graph, input,
      options.name or "log_sigmoid_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.selu_grad(graph, gradients, features, options)
  options = options or {}
  return {
    output = require("tensorflow").selu_grad(graph, gradients, features,
      options.name or "selu_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.div(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").div(graph, a, b,
      options.name or "div_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.complex_tensor(graph, real, imag, options)
  options = options or {}
  return {
    output = require("tensorflow").complex_tensor(graph, real, imag,
      options.name or "complex_tensor_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.string_to_hash_bucket(graph, input, options)
  options = options or {}
  if type(options.num_buckets) ~= "number" then
    error("string_to_hash_bucket layer requires options.num_buckets", 3)
  end
  return {
    output = require("tensorflow").string_to_hash_bucket(graph, input,
      options.num_buckets, options.name or "string_to_hash_bucket_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.serialize_tensor(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").io.serialize_tensor(graph, input,
      options.name or "serialize_tensor_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.parse_tensor(graph, options)
  options = options or {}
  if options.serialized == nil then
    error("parse_tensor layer requires options.serialized", 3)
  end
  return {
    output = require("tensorflow").io.parse_tensor(graph,
      options.serialized, options.name or "parse_tensor_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.avg_pool(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.avg_pool(graph, input,
      options.ksize or 2, options.strides or 2, options.padding or "VALID",
      options.name or "avg_pool_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").nn.max_pool(graph, input,
      options.ksize or 2, options.strides or 2, options.padding or "VALID",
      options.name or "max_pool_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.eigh(graph, input, options)
  options = options or {}
  return {
    outputs = require("tensorflow").eigh(graph, input,
      options.name or "eigh_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.banded_triangular_solve(graph, options)
  options = options or {}
  if options.matrix == nil or options.rhs == nil then
    error("banded_triangular_solve layer requires matrix and rhs", 3)
  end
  return {
    output = require("tensorflow").banded_triangular_solve(graph,
      options.matrix, options.rhs,
      options.name or "banded_triangular_solve_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

local function resize_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    if type(options.size) ~= "table" then
      error(label .. " layer requires options.size", 3)
    end
    return {
      output = require("tensorflow").image[operation](graph, input,
        options.size, options.name or label .. "_layer", options.dtype,
        options),
      variables = {}, initializers = {},
    }
  end
end

Layers.resize_bilinear = resize_layer("resize_bilinear", "resize_bilinear")
Layers.resize_nearest_neighbor = resize_layer("resize_nearest_neighbor",
  "resize_nearest_neighbor")
Layers.resize_bicubic = resize_layer("resize_bicubic", "resize_bicubic")
Layers.resize_area = resize_layer("resize_area", "resize_area")

function Layers.resize_with_crop_or_pad(graph, input, options)
  options = options or {}
  if type(options.target_height) ~= "number" or
      type(options.target_width) ~= "number" then
    error("resize_with_crop_or_pad layer requires target dimensions", 3)
  end
  return {
    output = require("tensorflow").image.resize_with_crop_or_pad(graph, input,
      options.target_height, options.target_width,
      options.name or "resize_with_crop_or_pad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.resize_bilinear_grad(graph, options)
  options = options or {}
  if options.grads == nil or options.original_image == nil then
    error("resize_bilinear_grad layer requires grads and original_image", 3)
  end
  return {
    output = require("tensorflow").image.resize_bilinear_grad(graph,
      options.grads, options.original_image,
      options.name or "resize_bilinear_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.resize_nearest_neighbor_grad(graph, options)
  options = options or {}
  if options.grads == nil or options.size == nil then
    error("resize_nearest_neighbor_grad layer requires grads and size", 3)
  end
  return {
    output = require("tensorflow").image.resize_nearest_neighbor_grad(graph,
      options.grads, options.size,
      options.name or "resize_nearest_neighbor_grad_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.crop_and_resize_grad_image(graph, options)
  options = options or {}
  if options.grads == nil or options.boxes == nil or
      options.box_ind == nil or options.image_size == nil then
    error("crop_and_resize_grad_image layer requires grads/boxes/box_ind/image_size",
      3)
  end
  return {
    output = require("tensorflow").image.crop_and_resize_grad_image(graph,
      options.grads, options.boxes, options.box_ind, options.image_size,
      options.name or "crop_and_resize_grad_image_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.crop_and_resize_grad_boxes(graph, options)
  options = options or {}
  if options.grads == nil or options.image == nil or options.boxes == nil or
      options.box_ind == nil then
    error("crop_and_resize_grad_boxes layer requires grads/image/boxes/box_ind",
      3)
  end
  return {
    output = require("tensorflow").image.crop_and_resize_grad_boxes(graph,
      options.grads, options.image, options.boxes, options.box_ind,
      options.name or "crop_and_resize_grad_boxes_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.cholesky_grad(graph, cholesky, grad, options)
  options = options or {}
  return {
    output = require("tensorflow").cholesky_grad(graph, cholesky, grad,
      options.name or "cholesky_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool_grad_grad(graph, options)
  options = options or {}
  if options.orig_input == nil or options.orig_output == nil or
      options.grad == nil then
    error("max_pool_grad_grad layer requires orig_input/orig_output/grad", 3)
  end
  return {
    output = require("tensorflow").nn.max_pool_grad_grad(graph,
      options.orig_input, options.orig_output, options.grad,
      options.ksize or 2, options.strides or 2, options.padding or "VALID",
      options.name or "max_pool_grad_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool3d_grad_grad(graph, options)
  options = options or {}
  if options.orig_input == nil or options.orig_output == nil or
      options.grad == nil then
    error("max_pool3d_grad_grad layer requires orig_input/orig_output/grad",
      3)
  end
  return {
    output = require("tensorflow").nn.max_pool3d_grad_grad(graph,
      options.orig_input, options.orig_output, options.grad,
      options.ksize or 2, options.strides or 2, options.padding or "VALID",
      options.name or "max_pool3d_grad_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.bitcast(graph, input, options)
  options = options or {}
  if options.dtype == nil then
    error("bitcast layer requires options.dtype", 3)
  end
  return {
    output = require("tensorflow").bitcast(graph, input, options.dtype,
      options.name or "bitcast_layer", options.input_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.approximate_equal(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").approximate_equal(graph, a, b,
      options.name or "approximate_equal_layer", options.tolerance,
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.eigvalsh(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").eigvalsh(graph, input,
      options.name or "eigvalsh_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.identity_n(graph, inputs, options)
  options = options or {}
  return {
    outputs = require("tensorflow").identity_n(graph, inputs,
      options.name or "identity_n_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.prevent_gradient(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").prevent_gradient(graph, input,
      options.message, options.name or "prevent_gradient_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.truncated_normal(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("truncated_normal layer requires options.shape", 3)
  end
  return {
    output = require("tensorflow").truncated_normal(graph, options.shape,
      options.name or "truncated_normal_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.searchsorted(graph, sorted_inputs, values, options)
  options = options or {}
  return {
    output = require("tensorflow").searchsorted(graph, sorted_inputs, values,
      options.name or "searchsorted_layer", options.side, options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.meshgrid(graph, inputs, options)
  options = options or {}
  return {
    outputs = require("tensorflow").meshgrid(graph, inputs, options.indexing,
      options.name or "meshgrid_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.zero_fraction(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").zero_fraction(graph, input,
      options.name or "zero_fraction_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.broadcast_args(graph, shape_a, shape_b, options)
  options = options or {}
  return {
    output = require("tensorflow").broadcast_args(graph, shape_a, shape_b,
      options.name or "broadcast_args_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.broadcast_dynamic_shape(graph, shape_a, shape_b, options)
  options = options or {}
  return {
    output = require("tensorflow").broadcast_dynamic_shape(graph, shape_a,
      shape_b, options.name or "broadcast_dynamic_shape_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.pad_constant(graph, input, options)
  options = options or {}
  if options.paddings == nil or options.value == nil then
    error("pad_constant layer requires paddings and value", 3)
  end
  return {
    output = require("tensorflow").pad_constant(graph, input,
      options.paddings, options.value,
      options.name or "pad_constant_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.mirror_pad(graph, input, options)
  options = options or {}
  if options.paddings == nil then
    error("mirror_pad layer requires options.paddings", 3)
  end
  return {
    output = require("tensorflow").mirror_pad(graph, input,
      options.paddings, options.mode, options.name or "mirror_pad_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_to_dense(graph, options)
  options = options or {}
  if options.indices == nil or options.output_shape == nil or
      options.values == nil or options.default_value == nil then
    error("sparse_to_dense layer requires indices/output_shape/values/default",
      3)
  end
  return {
    output = require("tensorflow").sparse_to_dense(graph, options.indices,
      options.output_shape, options.values, options.default_value,
      options.name or "sparse_to_dense_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_reduce_sum(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil or options.axes == nil then
    error("sparse_reduce_sum layer requires indices/values/shape/axes", 3)
  end
  return {
    output = require("tensorflow").sparse_reduce_sum(graph, options.indices,
      options.values, options.shape, options.axes,
      options.name or "sparse_reduce_sum_layer", options.dtype,
      options.keep_dims),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_reduce_max(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil or options.axes == nil then
    error("sparse_reduce_max layer requires indices/values/shape/axes", 3)
  end
  return {
    output = require("tensorflow").sparse_reduce_max(graph, options.indices,
      options.values, options.shape, options.axes,
      options.name or "sparse_reduce_max_layer", options.dtype,
      options.keep_dims),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_fill_empty_rows(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.dense_shape == nil or options.default_value == nil then
    error("sparse_fill_empty_rows layer requires indices/values/shape/default",
      3)
  end
  return {
    outputs = require("tensorflow").sparse_fill_empty_rows(graph,
      options.indices, options.values, options.dense_shape,
      options.default_value, options.name or "sparse_fill_empty_rows_layer"),
    variables = {}, initializers = {},
  }
end

local function sparse_reduce_sparse_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.indices == nil or options.values == nil or
        options.shape == nil or options.axes == nil then
      error(label .. " layer requires indices/values/shape/axes", 3)
    end
    return {
      outputs = require("tensorflow")[operation](graph, options.indices,
        options.values, options.shape, options.axes,
        options.name or label .. "_layer", options.dtype, options.keep_dims),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_reduce_sum_sparse = sparse_reduce_sparse_layer(
  "sparse_reduce_sum_sparse", "sparse_reduce_sum_sparse")
Layers.sparse_reduce_max_sparse = sparse_reduce_sparse_layer(
  "sparse_reduce_max_sparse", "sparse_reduce_max_sparse")

function Layers.sparse_softmax(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil then
    error("sparse_softmax layer requires indices/values/shape", 3)
  end
  return {
    output = require("tensorflow").sparse_softmax(graph, options.indices,
      options.values, options.shape, options.name or "sparse_softmax_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_reorder(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil then
    error("sparse_reorder layer requires indices/values/shape", 3)
  end
  return {
    outputs = require("tensorflow").sparse_reorder(graph, options.indices,
      options.values, options.shape, options.name or "sparse_reorder_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_reshape(graph, options)
  options = options or {}
  if options.indices == nil or options.shape == nil or
      options.new_shape == nil then
    error("sparse_reshape layer requires indices/shape/new_shape", 3)
  end
  return {
    outputs = require("tensorflow").sparse_reshape(graph, options.indices,
      options.shape, options.new_shape,
      options.name or "sparse_reshape_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_add(graph, options)
  options = options or {}
  if options.a_indices == nil or options.a_values == nil or
      options.a_shape == nil or options.b_indices == nil or
      options.b_values == nil or options.b_shape == nil then
    error("sparse_add layer requires both sparse operand triplets", 3)
  end
  return {
    outputs = require("tensorflow").sparse_add(graph, options.a_indices,
      options.a_values, options.a_shape, options.b_indices, options.b_values,
      options.b_shape, options.threshold or 0,
      options.name or "sparse_add_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_slice(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil or options.start == nil or options.size == nil then
    error("sparse_slice layer requires indices/values/shape/start/size", 3)
  end
  return {
    outputs = require("tensorflow").sparse_slice(graph, options.indices,
      options.values, options.shape, options.start, options.size,
      options.name or "sparse_slice_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function sparse_dense_cwise_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.indices == nil or options.values == nil or
        options.shape == nil or options.dense == nil then
      error(label .. " layer requires indices/values/shape/dense", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, options.indices,
        options.values, options.shape, options.dense,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_dense_cwise_add = sparse_dense_cwise_layer(
  "sparse_dense_cwise_add", "sparse_dense_cwise_add")
Layers.sparse_dense_cwise_mul = sparse_dense_cwise_layer(
  "sparse_dense_cwise_mul", "sparse_dense_cwise_mul")

function Layers.sparse_concat(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shapes == nil then
    error("sparse_concat layer requires indices/values/shapes", 3)
  end
  return {
    outputs = require("tensorflow").sparse_concat(graph, options.indices,
      options.values, options.shapes, options.concat_dim or 0,
      options.name or "sparse_concat_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_tensor_dense_matmul(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil or options.dense == nil then
    error("sparse_tensor_dense_matmul layer requires indices/values/shape/dense",
      3)
  end
  return {
    output = require("tensorflow").sparse_tensor_dense_matmul(graph,
      options.indices, options.values, options.shape, options.dense,
      options.name or "sparse_tensor_dense_matmul_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_tensor_dense_add(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.shape == nil or options.dense == nil then
    error("sparse_tensor_dense_add layer requires indices/values/shape/dense",
      3)
  end
  return {
    output = require("tensorflow").sparse_tensor_dense_add(graph,
      options.indices, options.values, options.shape, options.dense,
      options.name or "sparse_tensor_dense_add_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

Layers.sparse_dense_cwise_div = sparse_dense_cwise_layer(
  "sparse_dense_cwise_div", "sparse_dense_cwise_div")

function Layers.sparse_matmul(graph, a, b, options)
  options = options or {}
  return {
    output = require("tensorflow").sparse_matmul(graph, a, b,
      options.name or "sparse_matmul_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.count_nonzero(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").count_nonzero(graph, input, options.axes,
      options.name or "count_nonzero_layer", options.dtype, options.keep_dims),
    variables = {}, initializers = {},
  }
end

function Layers.lower_bound(graph, sorted_inputs, values, options)
  options = options or {}
  return {
    output = require("tensorflow").lower_bound(graph, sorted_inputs, values,
      options.name or "lower_bound_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.upper_bound(graph, sorted_inputs, values, options)
  options = options or {}
  return {
    output = require("tensorflow").upper_bound(graph, sorted_inputs, values,
      options.name or "upper_bound_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.unravel_index(graph, input, options)
  options = options or {}
  if type(options.dims) ~= "table" then
    error("unravel_index layer requires options.dims", 3)
  end
  return {
    output = require("tensorflow").unravel_index(graph, input, options.dims,
      options.name or "unravel_index_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_slice_grad(graph, options)
  options = options or {}
  if options.backprop == nil or options.indices == nil or
      options.start == nil or options.output_indices == nil then
    error("sparse_slice_grad layer requires backprop/indices/start/out_indices",
      3)
  end
  return {
    output = require("tensorflow").sparse_slice_grad(graph, options.backprop,
      options.indices, options.start, options.output_indices,
      options.name or "sparse_slice_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.parameterized_truncated_normal(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or options.means == nil or
      options.stdevs == nil or options.minvals == nil or
      options.maxvals == nil then
    error("parameterized_truncated_normal layer requires shape/means/stdevs/"
      .. "minvals/maxvals", 3)
  end
  return {
    output = require("tensorflow").parameterized_truncated_normal(graph,
      options.shape, options.means, options.stdevs, options.minvals,
      options.maxvals, options.name or "parameterized_truncated_normal_layer",
      options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.max_pool_grad_grad_v2(graph, options)
  options = options or {}
  if options.orig_input == nil or options.orig_output == nil or
      options.grad == nil then
    error("max_pool_grad_grad_v2 layer requires orig_input/orig_output/grad",
      3)
  end
  return {
    output = require("tensorflow").nn.max_pool_grad_grad_v2(graph,
      options.orig_input, options.orig_output, options.grad,
      options.ksize or { 1, 2, 2, 1 }, options.strides or { 1, 2, 2, 1 },
      options.padding or "VALID",
      options.name or "max_pool_grad_grad_v2_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_get_key_counter(graph, options)
  options = options or {}
  if options.seed == nil then
    error("stateless_random_get_key_counter layer requires options.seed", 3)
  end
  return {
    outputs = require("tensorflow").stateless_random_get_key_counter(graph,
      options.seed, options.name or "stateless_random_get_key_counter_layer",
      options.seed_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_get_key_counter_alg(graph, options)
  options = options or {}
  if options.seed == nil then
    error("stateless_random_get_key_counter_alg layer requires options.seed",
      3)
  end
  return {
    outputs = require("tensorflow").stateless_random_get_key_counter_alg(
      graph, options.seed,
      options.name or "stateless_random_get_key_counter_alg_layer",
      options.seed_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_get_alg(graph, options)
  options = options or {}
  return {
    output = require("tensorflow").stateless_random_get_alg(graph,
      options.name or "stateless_random_get_alg_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.dense_bincount(graph, input, options)
  options = options or {}
  if type(options.size) ~= "number" then
    error("dense_bincount layer requires options.size", 3)
  end
  return {
    output = require("tensorflow").dense_bincount(graph, input,
      options.size, options.weights, options.name or "dense_bincount_layer",
      options),
    variables = {}, initializers = {},
  }
end

function Layers.unique_v2(graph, input, options)
  options = options or {}
  if options.axis == nil then
    error("unique_v2 layer requires options.axis", 3)
  end
  return {
    outputs = require("tensorflow").unique_v2(graph, input, options.axis,
      options.name or "unique_v2_layer", options.dtype, options.out_idx),
    variables = {}, initializers = {},
  }
end

function Layers.unique_with_counts_v2(graph, input, options)
  options = options or {}
  if options.axis == nil then
    error("unique_with_counts_v2 layer requires options.axis", 3)
  end
  return {
    outputs = require("tensorflow").unique_with_counts_v2(graph, input,
      options.axis, options.name or "unique_with_counts_v2_layer",
      options.dtype, options.out_idx),
    variables = {}, initializers = {},
  }
end

function Layers.histogram_fixed_width(graph, input, options)
  options = options or {}
  if type(options.value_range) ~= "table" or
      type(options.nbins) ~= "number" then
    error("histogram_fixed_width layer requires value_range and nbins", 3)
  end
  return {
    output = require("tensorflow").histogram_fixed_width(graph, input,
      options.value_range, options.nbins,
      options.name or "histogram_fixed_width_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.rfft3d(graph, input, options)
  options = options or {}
  if type(options.fft_length) ~= "table" then
    error("rfft3d layer requires options.fft_length", 3)
  end
  return {
    output = require("tensorflow").rfft3d(graph, input, options.fft_length,
      options.name or "rfft3d_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.irfft3d(graph, input, options)
  options = options or {}
  if type(options.fft_length) ~= "table" then
    error("irfft3d layer requires options.fft_length", 3)
  end
  return {
    output = require("tensorflow").irfft3d(graph, input, options.fft_length,
      options.name or "irfft3d_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function fftnd_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    if type(options.fft_length) ~= "table" or type(options.axes) ~= "table" then
      error(label .. " layer requires options.fft_length and options.axes", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, input,
        options.fft_length, options.axes, options.name or label .. "_layer",
        options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.fftnd = fftnd_layer("fftnd", "fftnd")
Layers.ifftnd = fftnd_layer("ifftnd", "ifftnd")

function Layers.stft(graph, input, options)
  options = options or {}
  if type(options.frame_length) ~= "number" or
      type(options.frame_step) ~= "number" then
    error("stft layer requires options.frame_length and frame_step", 3)
  end
  return {
    output = require("tensorflow").stft(graph, input, options.frame_length,
      options.frame_step, options.fft_length,
      options.name or "stft_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.inverse_stft(graph, input, options)
  options = options or {}
  if type(options.frame_length) ~= "number" or
      type(options.frame_step) ~= "number" then
    error("inverse_stft layer requires frame_length and frame_step", 3)
  end
  return {
    output = require("tensorflow").inverse_stft(graph, input,
      options.frame_length, options.frame_step, options.fft_length,
      options.name or "inverse_stft_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.static_regex_full_match(graph, input, options)
  options = options or {}
  if type(options.pattern) ~= "string" then
    error("static_regex_full_match layer requires options.pattern", 3)
  end
  return {
    output = require("tensorflow").static_regex_full_match(graph, input,
      options.pattern, options.name or "static_regex_full_match_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.static_regex_replace(graph, input, options)
  options = options or {}
  if type(options.pattern) ~= "string" or
      type(options.rewrite) ~= "string" then
    error("static_regex_replace layer requires pattern/rewrite", 3)
  end
  return {
    output = require("tensorflow").static_regex_replace(graph, input,
      options.pattern, options.rewrite, options.replace_global,
      options.name or "static_regex_replace_layer"),
    variables = {}, initializers = {},
  }
end

local function color_conversion_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, input,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.rgb_to_yiq = color_conversion_layer("rgb_to_yiq", "rgb_to_yiq")
Layers.yiq_to_rgb = color_conversion_layer("yiq_to_rgb", "yiq_to_rgb")
Layers.rgb_to_yuv = color_conversion_layer("rgb_to_yuv", "rgb_to_yuv")
Layers.yuv_to_rgb = color_conversion_layer("yuv_to_rgb", "yuv_to_rgb")

function Layers.rgba_to_rgb(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").rgba_to_rgb(graph, input,
      options.name or "rgba_to_rgb_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.rgb_to_rgba(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").rgb_to_rgba(graph, input,
      options.name or "rgb_to_rgba_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.convert_image_dtype(graph, input, options)
  options = options or {}
  if type(options.dtype) ~= "string" then
    error("convert_image_dtype layer requires options.dtype", 3)
  end
  return {
    output = require("tensorflow").convert_image_dtype(graph, input,
      options.dtype, options.name or "convert_image_dtype_layer"),
    variables = {}, initializers = {},
  }
end

local function sparse_segment_grad_v2_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.grad == nil or options.indices == nil or
        options.segment_ids == nil or options.output_dim0 == nil then
      error(label .. " layer requires grad/indices/segment_ids/output_dim0", 3)
    end
    return {
      outputs = require("tensorflow")[operation](graph, options.grad,
        options.indices, options.segment_ids, options.output_dim0,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_segment_sum_grad_v2 = sparse_segment_grad_v2_layer(
  "sparse_segment_sum_grad_v2", "sparse_segment_sum_grad_v2")
Layers.sparse_segment_mean_grad_v2 = sparse_segment_grad_v2_layer(
  "sparse_segment_mean_grad_v2", "sparse_segment_mean_grad_v2")
Layers.sparse_segment_sqrt_n_grad_v2 = sparse_segment_grad_v2_layer(
  "sparse_segment_sqrt_n_grad_v2", "sparse_segment_sqrt_n_grad_v2")

function Layers.sparse_add_grad(graph, options)
  options = options or {}
  if options.backprop == nil or options.a_indices == nil or
      options.b_indices == nil or options.sum_indices == nil then
    error("sparse_add_grad layer requires backprop/indices triplets", 3)
  end
  return {
    outputs = require("tensorflow").sparse_add_grad(graph, options.backprop,
      options.a_indices, options.b_indices, options.sum_indices,
      options.name or "sparse_add_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_fill_empty_rows_grad(graph, options)
  options = options or {}
  if options.reverse_index_map == nil or options.grad_values == nil then
    error("sparse_fill_empty_rows_grad layer requires map/grad_values", 3)
  end
  return {
    outputs = require("tensorflow").sparse_fill_empty_rows_grad(graph,
      options.reverse_index_map, options.grad_values,
      options.name or "sparse_fill_empty_rows_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function sparse_segment_grad_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.grad == nil or options.indices == nil or
        options.segment_ids == nil or options.output_dim0 == nil then
      error(label .. " layer requires grad/indices/segment_ids/output_dim0", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, options.grad,
        options.indices, options.segment_ids, options.output_dim0,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_segment_sum_grad = sparse_segment_grad_layer(
  "sparse_segment_sum_grad", "sparse_segment_sum_grad")
Layers.sparse_segment_mean_grad = sparse_segment_grad_layer(
  "sparse_segment_mean_grad", "sparse_segment_mean_grad")
Layers.sparse_segment_sqrt_n_grad = sparse_segment_grad_layer(
  "sparse_segment_sqrt_n_grad", "sparse_segment_sqrt_n_grad")

function Layers.sparse_bincount(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.dense_shape == nil or options.size == nil then
    error("sparse_bincount layer requires indices/values/dense_shape/size", 3)
  end
  return {
    output = require("tensorflow").sparse_bincount(graph, options.indices,
      options.values, options.dense_shape, options.size, options.weights,
      options.name or "sparse_bincount_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

local function sparse_sparse_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.a_indices == nil or options.a_values == nil or
        options.a_shape == nil or options.b_indices == nil or
        options.b_values == nil or options.b_shape == nil then
      error(label .. " layer requires both sparse triplets", 3)
    end
    return {
      outputs = require("tensorflow")[operation](graph, options.a_indices,
        options.a_values, options.a_shape, options.b_indices,
        options.b_values, options.b_shape,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.sparse_sparse_minimum = sparse_sparse_layer("sparse_sparse_minimum",
  "sparse_sparse_minimum")
Layers.sparse_sparse_maximum = sparse_sparse_layer("sparse_sparse_maximum",
  "sparse_sparse_maximum")

function Layers.string_split_v2(graph, input, options)
  options = options or {}
  if type(options.separator) ~= "string" then
    error("string_split_v2 layer requires options.separator", 3)
  end
  return {
    outputs = require("tensorflow").string_split_v2(graph, input,
      options.separator, options.maxsplit,
      options.name or "string_split_v2_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.dense_count_sparse_output(graph, options)
  options = options or {}
  if options.values == nil then
    error("dense_count_sparse_output layer requires options.values", 3)
  end
  return {
    outputs = require("tensorflow").dense_count_sparse_output(graph,
      options.values, options.weights,
      options.name or "dense_count_sparse_output_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.random_uniform_int(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" then
    error("random_uniform_int layer requires options.shape", 3)
  end
  if options.minval == nil or options.maxval == nil then
    error("random_uniform_int layer requires minval/maxval", 3)
  end
  return {
    output = require("tensorflow").random_uniform_int(graph, options.shape,
      options.minval, options.maxval,
      options.name or "random_uniform_int_layer", options.dtype, options.seed),
    variables = {}, initializers = {},
  }
end

function Layers.random_gamma_grad(graph, options)
  options = options or {}
  if options.alpha == nil or options.sample == nil then
    error("random_gamma_grad layer requires alpha/sample", 3)
  end
  return {
    output = require("tensorflow").random_gamma_grad(graph, options.alpha,
      options.sample, options.name or "random_gamma_grad_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_multinomial(graph, options)
  options = options or {}
  if options.logits == nil or type(options.num_samples) ~= "number" or
      type(options.seed) ~= "table" then
    error("stateless_multinomial layer requires logits/num_samples/seed", 3)
  end
  return {
    output = require("tensorflow").stateless_multinomial(graph,
      options.logits, options.num_samples, options.seed,
      options.name or "stateless_multinomial_layer", options.output_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tensor_strided_slice_update(graph, options)
  options = options or {}
  if options.input == nil or options.begin == nil or options.finish == nil or
      options.strides == nil or options.value == nil then
    error("tensor_strided_slice_update layer requires all fields", 3)
  end
  return {
    output = require("tensorflow").tensor_strided_slice_update(graph,
      options.input, options.begin, options.finish, options.strides,
      options.value, options.name or "tensor_strided_slice_update_layer",
      options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.decode_padded_raw(graph, input, options)
  options = options or {}
  if type(options.fixed_length) ~= "number" then
    error("decode_padded_raw layer requires options.fixed_length", 3)
  end
  return {
    output = require("tensorflow").decode_padded_raw(graph, input,
      options.fixed_length, options.name or "decode_padded_raw_layer",
      options.out_type, options.little_endian),
    variables = {}, initializers = {},
  }
end

function Layers.resize_bicubic_grad(graph, options)
  options = options or {}
  if options.grads == nil or options.original_image == nil then
    error("resize_bicubic_grad layer requires grads/original_image", 3)
  end
  return {
    output = require("tensorflow").resize_bicubic_grad(graph, options.grads,
      options.original_image, options.name or "resize_bicubic_grad_layer",
      options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.scale_and_translate_grad(graph, options)
  options = options or {}
  if options.grads == nil or options.original_image == nil or
      options.scale == nil or options.translation == nil then
    error("scale_and_translate_grad layer requires all fields", 3)
  end
  return {
    output = require("tensorflow").scale_and_translate_grad(graph,
      options.grads, options.original_image, options.scale,
      options.translation, options.name or "scale_and_translate_grad_layer",
      options),
    variables = {}, initializers = {},
  }
end

function Layers.random_index_shuffle(graph, options)
  options = options or {}
  if options.index == nil or options.seed == nil or
      options.max_index == nil then
    error("random_index_shuffle layer requires index/seed/max_index", 3)
  end
  return {
    output = require("tensorflow").random_index_shuffle(graph,
      options.index, options.seed, options.max_index,
      options.name or "random_index_shuffle_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.sparse_count_sparse_output(graph, options)
  options = options or {}
  if options.indices == nil or options.values == nil or
      options.dense_shape == nil then
    error("sparse_count_sparse_output layer requires indices/values/shape", 3)
  end
  return {
    outputs = require("tensorflow").sparse_count_sparse_output(graph,
      options.indices, options.values, options.dense_shape, options.weights,
      options.name or "sparse_count_sparse_output_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.stateless_random_uniform_int(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or options.seed == nil or
      options.minval == nil or options.maxval == nil then
    error("stateless_random_uniform_int layer requires shape/seed/bounds", 3)
  end
  return {
    output = require("tensorflow").stateless_random_uniform_int(graph,
      options.shape, options.seed, options.minval, options.maxval,
      options.name or "stateless_random_uniform_int_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function stateless_random_v2_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if type(options.shape) ~= "table" or options.key == nil or
        options.counter == nil or options.alg == nil then
      error(label .. " layer requires shape/key/counter/alg", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, options.shape,
        options.key, options.counter, options.alg,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.stateless_random_uniform_v2 = stateless_random_v2_layer(
  "stateless_random_uniform_v2", "stateless_random_uniform_v2")
Layers.stateless_random_normal_v2 = stateless_random_v2_layer(
  "stateless_random_normal_v2", "stateless_random_normal_v2")
Layers.stateless_random_truncated_normal_v2 = stateless_random_v2_layer(
  "stateless_random_truncated_normal_v2",
  "stateless_random_truncated_normal_v2")
Layers.stateless_random_uniform_full_int_v2 = stateless_random_v2_layer(
  "stateless_random_uniform_full_int_v2",
  "stateless_random_uniform_full_int_v2")

function Layers.stateless_random_gamma_v3(graph, options)
  options = options or {}
  if type(options.shape) ~= "table" or options.key == nil or
      options.counter == nil or options.alg == nil or options.alpha == nil then
    error("stateless_random_gamma_v3 layer requires shape/seed/alpha", 3)
  end
  return {
    output = require("tensorflow").stateless_random_gamma_v3(graph,
      options.shape, options.key, options.counter, options.alg, options.alpha,
      options.name or "stateless_random_gamma_v3_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.mirror_pad_grad(graph, options)
  options = options or {}
  if options.paddings == nil then
    error("mirror_pad_grad layer requires options.paddings", 3)
  end
  return {
    output = require("tensorflow").mirror_pad_grad(graph, options.input,
      options.paddings, options.mode,
      options.name or "mirror_pad_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.conjugate_transpose(graph, input, options)
  options = options or {}
  if type(options.perm) ~= "table" then
    error("conjugate_transpose layer requires options.perm", 3)
  end
  return {
    output = require("tensorflow").conjugate_transpose(graph, input,
      options.perm, options.name or "conjugate_transpose_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.population_count(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").population_count(graph, input,
      options.name or "population_count_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.list_diff(graph, x, y, options)
  options = options or {}
  return {
    outputs = require("tensorflow").list_diff(graph, x, y,
      options.name or "list_diff_layer", options.dtype, options.out_idx),
    variables = {}, initializers = {},
  }
end

function Layers.igamma_grad_a(graph, a, x, options)
  options = options or {}
  return {
    output = require("tensorflow").igamma_grad_a(graph, a, x,
      options.name or "igamma_grad_a_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.dawsn(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").dawsn(graph, input,
      options.name or "dawsn_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.dynamic_partition(graph, input, options)
  options = options or {}
  if options.partitions == nil or type(options.num_partitions) ~= "number" then
    error("dynamic_partition layer requires partitions/num_partitions", 3)
  end
  return {
    outputs = require("tensorflow").dynamic_partition(graph, input,
      options.partitions, options.num_partitions,
      options.name or "dynamic_partition_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.dynamic_stitch(graph, options)
  options = options or {}
  if type(options.indices) ~= "table" or type(options.data) ~= "table" then
    error("dynamic_stitch layer requires indices/data lists", 3)
  end
  return {
    output = require("tensorflow").dynamic_stitch(graph, options.indices,
      options.data, options.name or "dynamic_stitch_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.parallel_concat(graph, options)
  options = options or {}
  if type(options.values) ~= "table" or type(options.shape) ~= "table" then
    error("parallel_concat layer requires values/shape", 3)
  end
  return {
    output = require("tensorflow").parallel_concat(graph, options.values,
      options.shape, options.name or "parallel_concat_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.fingerprint(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").fingerprint(graph, input, options.method,
      options.name or "fingerprint_layer"),
    variables = {}, initializers = {},
  }
end

local function special_unary_layer(operation, label)
  return function(graph, input, options)
    options = options or {}
    return {
      output = require("tensorflow")[operation](graph, input,
        options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.expint = special_unary_layer("expint", "expint")
Layers.fresnel_cos = special_unary_layer("fresnel_cos", "fresnel_cos")
Layers.fresnel_sin = special_unary_layer("fresnel_sin", "fresnel_sin")
Layers.spence = special_unary_layer("spence", "spence")

function Layers.lrn_grad(graph, options)
  options = options or {}
  if options.input_grads == nil or options.input_image == nil or
      options.output_image == nil then
    error("lrn_grad layer requires input_grads/input_image/output_image", 3)
  end
  return {
    output = require("tensorflow").lrn_grad(graph, options.input_grads,
      options.input_image, options.output_image,
      options.name or "lrn_grad_layer", options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.quantize_and_dequantize_v4(graph, options)
  options = options or {}
  if options.input == nil or options.input_min == nil or
      options.input_max == nil then
    error("quantize_and_dequantize_v4 layer requires input/min/max", 3)
  end
  return {
    output = require("tensorflow").quantize_and_dequantize_v4(graph,
      options.input, options.input_min, options.input_max,
      options.name or "quantize_and_dequantize_v4_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.quantize_and_dequantize_v3(graph, options)
  options = options or {}
  if options.input == nil or options.input_min == nil or
      options.input_max == nil then
    error("quantize_and_dequantize_v3 layer requires input/min/max", 3)
  end
  return {
    output = require("tensorflow").quantize_and_dequantize_v3(graph,
      options.input, options.input_min, options.input_max, options.num_bits,
      options.name or "quantize_and_dequantize_v3_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.fake_quant_with_min_max_args_gradient(graph, options)
  options = options or {}
  if options.gradients == nil or options.inputs == nil then
    error("fake_quant_with_min_max_args_gradient layer requires grads/inputs",
      3)
  end
  return {
    output = require("tensorflow").fake_quant_with_min_max_args_gradient(
      graph, options.gradients, options.inputs,
      options.name or "fake_quant_args_grad_layer", options),
    variables = {}, initializers = {},
  }
end

local function fake_quant_vars_grad_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.gradients == nil or options.inputs == nil or options.min == nil or
        options.max == nil then
      error(label .. " layer requires gradients/inputs/min/max", 3)
    end
    return {
      outputs = require("tensorflow")[operation](graph, options.gradients,
        options.inputs, options.min, options.max,
        options.name or label .. "_layer", options),
      variables = {}, initializers = {},
    }
  end
end

Layers.fake_quant_with_min_max_vars_gradient = fake_quant_vars_grad_layer(
  "fake_quant_with_min_max_vars_gradient",
  "fake_quant_with_min_max_vars_gradient")
Layers.fake_quant_with_min_max_vars_per_channel_gradient =
  fake_quant_vars_grad_layer(
    "fake_quant_with_min_max_vars_per_channel_gradient",
    "fake_quant_with_min_max_vars_per_channel_gradient")

function Layers.decode_compressed(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").decode_compressed(graph, input,
      options.compression_type,
      options.name or "decode_compressed_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.decode_json_example(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").decode_json_example(graph, input,
      options.name or "decode_json_example_layer"),
    variables = {}, initializers = {},
  }
end

function Layers.data_format_dim_map(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").data_format_dim_map(graph, input,
      options.src_format, options.dst_format,
      options.name or "data_format_dim_map_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.data_format_vec_permute(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").data_format_vec_permute(graph, input,
      options.src_format, options.dst_format,
      options.name or "data_format_vec_permute_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.euclidean_norm(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").euclidean_norm(graph, input,
      options.axes, options.name or "euclidean_norm_layer", options.dtype,
      options.keep_dims, options.indices_dtype),
    variables = {}, initializers = {},
  }
end

function Layers.tile_grad(graph, input, options)
  options = options or {}
  if options.multiples == nil then
    error("tile_grad layer requires options.multiples", 3)
  end
  return {
    output = require("tensorflow").tile_grad(graph, input,
      options.multiples, options.name or "tile_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.check_numerics_v2(graph, input, options)
  options = options or {}
  return {
    output = require("tensorflow").check_numerics_v2(graph, input,
      options.message, options.name or "check_numerics_v2_layer",
      options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.accumulate_n_v2(graph, options)
  options = options or {}
  if type(options.inputs) ~= "table" or type(options.shape) ~= "table" then
    error("accumulate_n_v2 layer requires inputs/shape", 3)
  end
  return {
    output = require("tensorflow").accumulate_n_v2(graph, options.inputs,
      options.shape, options.name or "accumulate_n_v2_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.mfcc(graph, input, options)
  options = options or {}
  if options.sample_rate == nil then
    error("mfcc layer requires options.sample_rate", 3)
  end
  return {
    output = require("tensorflow").mfcc(graph, input, options.sample_rate,
      options.name or "mfcc_layer", options),
    variables = {}, initializers = {},
  }
end

function Layers.inv_grad(graph, options)
  options = options or {}
  if options.y == nil or options.dy == nil then
    error("inv_grad layer requires y/dy", 3)
  end
  return {
    output = require("tensorflow").inv_grad(graph, options.y, options.dy,
      options.name or "inv_grad_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

function Layers.quantize_and_dequantize_v4_grad(graph, options)
  options = options or {}
  if options.gradients == nil or options.input == nil or
      options.input_min == nil or options.input_max == nil then
    error("quantize_and_dequantize_v4_grad layer requires all fields", 3)
  end
  return {
    outputs = require("tensorflow").quantize_and_dequantize_v4_grad(graph,
      options.gradients, options.input, options.input_min, options.input_max,
      options.name or "quantize_and_dequantize_v4_grad_layer",
      options.dtype, options),
    variables = {}, initializers = {},
  }
end

function Layers.quantize_and_dequantize_v2(graph, options)
  options = options or {}
  if options.input == nil or options.input_min == nil or
      options.input_max == nil then
    error("quantize_and_dequantize_v2 layer requires input/min/max", 3)
  end
  return {
    output = require("tensorflow").quantize_and_dequantize_v2(graph,
      options.input, options.input_min, options.input_max,
      options.name or "quantize_and_dequantize_v2_layer", options.dtype,
      options),
    variables = {}, initializers = {},
  }
end

function Layers.dilation2d(graph, options)
  options = options or {}
  if options.input == nil or options.filter == nil then
    error("dilation2d layer requires input/filter", 3)
  end
  return {
    output = require("tensorflow").dilation2d(graph, options.input,
      options.filter, options.strides, options.rates, options.padding,
      options.name or "dilation2d_layer", options.dtype),
    variables = {}, initializers = {},
  }
end

local function dilation2d_grad_layer(operation, label)
  return function(graph, options)
    options = options or {}
    if options.input == nil or options.filter == nil or
        options.out_backprop == nil then
      error(label .. " layer requires input/filter/out_backprop", 3)
    end
    return {
      output = require("tensorflow")[operation](graph, options.input,
        options.filter, options.out_backprop, options.strides, options.rates,
        options.padding, options.name or label .. "_layer", options.dtype),
      variables = {}, initializers = {},
    }
  end
end

Layers.dilation2d_backprop_input = dilation2d_grad_layer(
  "dilation2d_backprop_input", "dilation2d_backprop_input")
Layers.dilation2d_backprop_filter = dilation2d_grad_layer(
  "dilation2d_backprop_filter", "dilation2d_backprop_filter")

return Layers
