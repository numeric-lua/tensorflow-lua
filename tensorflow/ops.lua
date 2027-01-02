--
-- Typed convenience ops built on the generic graph builder.
--
local ffi = require("ffi")
local capi = require("tensorflow.capi")
local Tensor = require("tensorflow.tensor")
local Signal = require("tensorflow.signal")

local Ops = {}

function Ops.registered_ops()
  local lib = capi.load()
  local buffer = ffi.gc(capi.require(lib.TF_GetAllOpList(), "TF_GetAllOpList"),
    function(pointer) lib.TF_DeleteBuffer(pointer) end)
  local struct = lib.TF_GetBuffer(buffer)
  if struct.length > 0 and struct.data == nil then
    error("TF_GetAllOpList returned no data", 2)
  end
  local data = struct.length > 0 and ffi.string(struct.data, struct.length) or ""
  ffi.gc(buffer, nil)
  lib.TF_DeleteBuffer(buffer)
  return data
end

local function dtype_name(value)
  if type(value) == "table" and value.dtype then return value.dtype end
  return value or "float32"
end

local function input_dtype(input, dtype)
  if dtype ~= nil then return dtype_name(dtype) end
  if type(input) == "table" and input.dtype ~= nil then
    return dtype_name(input.dtype)
  end
  return "float32"
end

local function constant(graph, value, name, dtype)
  dtype = dtype_name(dtype)
  local tensor = getmetatable(value) == Tensor and value or
    Tensor.new(value, { dtype = dtype })
  local desc = graph:new_operation("Const", name)
  desc:set_tensor("value", tensor)
  desc:set_type("dtype", dtype)
  return desc:finish()
end

local function unary(graph, op_type, input, name, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", dtype_name(dtype))
  return desc:finish()
end

local function typed_unary(graph, op_type, input, name, dtype)
  local value_dtype = input_dtype(input, dtype)
  local output = unary(graph, op_type, input, name, value_dtype)
  output.dtype = value_dtype
  return output
end

function Ops.relu(graph, input, name, dtype)
  return unary(graph, "Relu", input, name, dtype)
end

function Ops.relu6(graph, input, name, dtype)
  local output = unary(graph, "Relu6", input, name, dtype)
  output.dtype = dtype_name(dtype)
  return output
end

local function four_values(value, label, default)
  if value == nil then value = default end
  if type(value) == "number" then
    return { 1, value, value, 1 }
  end
  if type(value) ~= "table" or #value ~= 4 then
    error(label .. " must be a number or a four-element table", 3)
  end
  for i = 1, 4 do
    if type(value[i]) ~= "number" or value[i] < 1 or value[i] % 1 ~= 0 then
      error(label .. " values must be positive integers", 3)
    end
  end
  return value
end

function Ops.conv1d(graph, input, filter, stride, padding, name, dtype)
  name = name or "conv1d"
  local value_dtype = input_dtype(input, dtype)
  local lifted = Ops.expand_dims(graph, input, 1, name .. "/expand", value_dtype)
  local convolved = Ops.conv2d(graph, lifted, filter, { 1, 1, stride or 1, 1 },
    padding, name .. "/conv", value_dtype)
  return Ops.squeeze(graph, convolved, 1, name, value_dtype)
end

function Ops.conv3d(graph, input, filter, strides, padding, name, dtype, options)
  name = name or "conv3d"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local stride_values = four_values(strides, "conv3d strides", 1)
  local dilation_values = four_values(options.dilations, "conv3d dilations", 1)
  padding = string.upper(padding or "SAME")
  if padding ~= "SAME" and padding ~= "VALID" then
    error("conv3d padding must be SAME or VALID", 3)
  end
  local desc = graph:new_operation("Conv3D", name)
  desc:add_input(input)
  desc:add_input(filter)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides",
    { stride_values[1], stride_values[2], stride_values[2], stride_values[2],
      stride_values[4] })
  desc:set_string("padding", padding)
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  desc:set_int_list("dilations",
    { dilation_values[1], dilation_values[2], dilation_values[2],
      dilation_values[2], dilation_values[4] })
  return desc:finish()
end

function Ops.conv3d_transpose(graph, input, filter, output_shape, strides,
    padding, name, dtype, options)
  name = name or "conv3d_transpose"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local stride_values = four_values(strides, "conv3d_transpose strides", 1)
  local dilation_values = four_values(options.dilations,
    "conv3d_transpose dilations", 1)
  padding = string.upper(padding or "SAME")
  if padding ~= "SAME" and padding ~= "VALID" then
    error("conv3d_transpose padding must be SAME or VALID", 3)
  end
  local shape_op = constant(graph, output_shape, name .. "/output_shape",
    "int32")
  local desc = graph:new_operation("Conv3DBackpropInputV2", name)
  desc:add_input(shape_op)
  desc:add_input(filter)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides",
    { stride_values[1], stride_values[2], stride_values[2], stride_values[2],
      stride_values[4] })
  desc:set_string("padding", padding)
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  desc:set_int_list("dilations",
    { dilation_values[1], dilation_values[2], dilation_values[2],
      dilation_values[2], dilation_values[4] })
  return desc:finish()
end

local function pool3d(graph, op_type, input, ksize, strides, padding, name,
    dtype, options)
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local kernel = four_values(ksize, op_type .. " ksize", 1)
  local stride_values = four_values(strides, op_type .. " strides", 1)
  padding = string.upper(padding or "VALID")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize",
    { kernel[1], kernel[2], kernel[2], kernel[2], kernel[4] })
  desc:set_int_list("strides",
    { stride_values[1], stride_values[2], stride_values[2], stride_values[2],
      stride_values[4] })
  desc:set_string("padding", padding)
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  return desc:finish()
end

function Ops.max_pool3d(graph, input, ksize, strides, padding, name, dtype,
    options)
  return pool3d(graph, "MaxPool3D", input, ksize, strides, padding,
    name or "max_pool3d", dtype, options)
end

function Ops.avg_pool3d(graph, input, ksize, strides, padding, name, dtype,
    options)
  return pool3d(graph, "AvgPool3D", input, ksize, strides, padding,
    name or "avg_pool3d", dtype, options)
end

function Ops.conv2d(graph, input, filter, strides, padding, name, dtype, options)
  name = name or "conv2d"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local stride_values = four_values(strides, "conv2d strides", 1)
  local dilation_values = four_values(options.dilations, "conv2d dilations", 1)
  padding = string.upper(padding or "SAME")
  if padding ~= "SAME" and padding ~= "VALID" then
    error("conv2d padding must be SAME or VALID", 3)
  end
  local data_format = string.upper(options.data_format or "NHWC")
  local desc = graph:new_operation("Conv2D", name)
  desc:add_input(input)
  desc:add_input(filter)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", stride_values)
  desc:set_string("padding", padding)
  desc:set_string("data_format", data_format)
  desc:set_int_list("dilations", dilation_values)
  desc:set_bool("use_cudnn_on_gpu", false)
  return desc:finish()
end

local function five_values(value, label, default)
  local four = four_values(value, label, default)
  return { four[1], four[2], four[2], four[2], four[4] }
end

function Ops.conv3d_backprop_filter(graph, input, filter_sizes, out_backprop,
    strides, padding, name, dtype, options)
  name = name or "conv3d_backprop_filter"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Conv3DBackpropFilterV2", name)
  desc:add_input(input)
  desc:add_input(constant(graph, filter_sizes, name .. "/filter_sizes",
    "int32"))
  desc:add_input(out_backprop)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", five_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "SAME"))
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  desc:set_int_list("dilations", five_values(options.dilations,
    name .. " dilations", 1))
  return desc:finish()
end

function Ops.avg_pool3d_grad(graph, orig_input_shape, grad, ksize, strides,
    padding, name, dtype, options)
  name = name or "avg_pool3d_grad"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local desc = graph:new_operation("AvgPool3DGrad", name)
  desc:add_input(constant(graph, orig_input_shape, name .. "/orig_shape",
    "int32"))
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", five_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", five_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  return desc:finish()
end

function Ops.max_pool3d_grad(graph, orig_input, orig_output, grad, ksize,
    strides, padding, name, dtype, options)
  name = name or "max_pool3d_grad"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local desc = graph:new_operation("MaxPool3DGrad", name)
  desc:add_input(orig_input)
  desc:add_input(orig_output)
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  desc:set_type("TInput", value_dtype)
  desc:set_int_list("ksize", five_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", five_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  return desc:finish()
end

function Ops.max_pool3d_grad_grad(graph, orig_input, orig_output, grad, ksize,
    strides, padding, name, dtype, options)
  name = name or "max_pool3d_grad_grad"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local desc = graph:new_operation("MaxPool3DGradGrad", name)
  desc:add_input(orig_input)
  desc:add_input(orig_output)
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", five_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", five_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NDHWC"))
  return desc:finish()
end

function Ops.max_pool_grad_grad_v2(graph, orig_input, orig_output, grad, ksize,
    strides, padding, name, dtype, options)
  name = name or "max_pool_grad_grad_v2"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local ksize_op = type(ksize) == "table" and
    constant(graph, ksize, name .. "/ksize", "int32") or ksize
  local strides_op = type(strides) == "table" and
    constant(graph, strides, name .. "/strides", "int32") or strides
  local desc = graph:new_operation("MaxPoolGradGradV2", name)
  desc:add_input(orig_input)
  desc:add_input(orig_output)
  desc:add_input(grad)
  desc:add_input(ksize_op)
  desc:add_input(strides_op)
  desc:set_type("T", value_dtype)
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  return desc:finish()
end

function Ops.avg_pool_grad(graph, orig_input_shape, grad, ksize, strides,
    padding, name, dtype, options)
  name = name or "avg_pool_grad"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local desc = graph:new_operation("AvgPoolGrad", name)
  desc:add_input(constant(graph, orig_input_shape, name .. "/orig_shape",
    "int32"))
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", four_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  return desc:finish()
end

function Ops.max_pool_grad(graph, orig_input, orig_output, grad, ksize,
    strides, padding, name, dtype, options)
  name = name or "max_pool_grad"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local desc = graph:new_operation("MaxPoolGrad", name)
  desc:add_input(orig_input)
  desc:add_input(orig_output)
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", four_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  return desc:finish()
end

function Ops.max_pool_grad_grad(graph, orig_input, orig_output, grad, ksize,
    strides, padding, name, dtype, options)
  name = name or "max_pool_grad_grad"
  options = options or {}
  local value_dtype = input_dtype(grad, dtype)
  local desc = graph:new_operation("MaxPoolGradGrad", name)
  desc:add_input(orig_input)
  desc:add_input(orig_output)
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", four_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  return desc:finish()
end

function Ops.conv2d_backprop_input(graph, output_shape, filter, out_backprop,
    strides, padding, name, dtype, options)
  name = name or "conv2d_backprop_input"
  options = options or {}
  local value_dtype = input_dtype(out_backprop, dtype)
  local stride_values = four_values(strides, name .. " strides", 1)
  local desc = graph:new_operation("Conv2DBackpropInput", name)
  desc:add_input(constant(graph, output_shape, name .. "/shape", "int32"))
  desc:add_input(filter)
  desc:add_input(out_backprop)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", stride_values)
  desc:set_string("padding", string.upper(padding or "SAME"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_int_list("dilations", four_values(options.dilations,
    name .. " dilations", 1))
  return desc:finish()
end

function Ops.conv2d_transpose(graph, input, filter, output_shape, strides,
    padding, name, dtype, options)
  return Ops.conv2d_backprop_input(graph, output_shape, filter, input, strides,
    padding, name or "conv2d_transpose", dtype, options)
end

function Ops.conv2d_backprop_filter(graph, input, filter_sizes, out_backprop,
    strides, padding, name, dtype, options)
  name = name or "conv2d_backprop_filter"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Conv2DBackpropFilter", name)
  desc:add_input(input)
  desc:add_input(constant(graph, filter_sizes, name .. "/filter_sizes",
    "int32"))
  desc:add_input(out_backprop)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "SAME"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_int_list("dilations", four_values(options.dilations,
    name .. " dilations", 1))
  return desc:finish()
end

function Ops.depthwise_conv2d_backprop_input(graph, input_sizes, filter,
    out_backprop, strides, padding, name, dtype, options)
  name = name or "depthwise_conv2d_backprop_input"
  options = options or {}
  local value_dtype = input_dtype(out_backprop, dtype)
  local desc = graph:new_operation("DepthwiseConv2dNativeBackpropInput", name)
  desc:add_input(constant(graph, input_sizes, name .. "/input_sizes", "int32"))
  desc:add_input(filter)
  desc:add_input(out_backprop)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "SAME"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_int_list("dilations", four_values(options.dilations,
    name .. " dilations", 1))
  return desc:finish()
end

function Ops.depthwise_conv2d_backprop_filter(graph, input, filter_sizes,
    out_backprop, strides, padding, name, dtype, options)
  name = name or "depthwise_conv2d_backprop_filter"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("DepthwiseConv2dNativeBackpropFilter", name)
  desc:add_input(input)
  desc:add_input(constant(graph, filter_sizes, name .. "/filter_sizes",
    "int32"))
  desc:add_input(out_backprop)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "SAME"))
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_int_list("dilations", four_values(options.dilations,
    name .. " dilations", 1))
  return desc:finish()
end

function Ops.max_pool_with_argmax(graph, input, ksize, strides, padding, name,
    dtype, options)
  name = name or "max_pool_with_argmax"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("MaxPoolWithArgmax", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", four_values(ksize, name .. " ksize", 1))
  desc:set_int_list("strides", four_values(strides, name .. " strides", 1))
  desc:set_string("padding", string.upper(padding or "VALID"))
  desc:set_type("Targmax", options.argmax_dtype or "int64")
  desc:set_bool("include_batch_in_index", options.include_batch_in_index == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = options.argmax_dtype or "int64" },
  }
end

function Ops.depthwise_conv2d(graph, input, filter, strides, padding, name,
    dtype, options)
  name = name or "depthwise_conv2d"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local stride_values = four_values(strides, "depthwise_conv2d strides", 1)
  local dilation_values = four_values(options.dilations,
    "depthwise_conv2d dilations", 1)
  padding = string.upper(padding or "SAME")
  if padding ~= "SAME" and padding ~= "VALID" then
    error("depthwise_conv2d padding must be SAME or VALID", 3)
  end
  local desc = graph:new_operation("DepthwiseConv2dNative", name)
  desc:add_input(input)
  desc:add_input(filter)
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", stride_values)
  desc:set_string("padding", padding)
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_int_list("dilations", dilation_values)
  return desc:finish()
end

function Ops.separable_conv2d(graph, input, depthwise_filter, pointwise_filter,
    strides, padding, name, dtype, options)
  name = name or "separable_conv2d"
  options = options or {}
  padding = string.upper(padding or "SAME")
  local depthwise = Ops.depthwise_conv2d(graph, input, depthwise_filter,
    strides, padding, name .. "/depthwise", dtype, options)
  return Ops.conv2d(graph, depthwise, pointwise_filter, 1, padding,
    name .. "/pointwise", dtype, { data_format = options.data_format })
end

local function pool(graph, op_type, input, ksize, strides, padding, name, dtype,
    options)
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local kernel = four_values(ksize, op_type .. " ksize", 1)
  local stride_values = four_values(strides, op_type .. " strides", 1)
  padding = string.upper(padding or "VALID")
  if padding ~= "SAME" and padding ~= "VALID" then
    error(op_type .. " padding must be SAME or VALID", 3)
  end
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksize", kernel)
  desc:set_int_list("strides", stride_values)
  desc:set_string("padding", padding)
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  return desc:finish()
end

function Ops.avg_pool(graph, input, ksize, strides, padding, name, dtype, options)
  return pool(graph, "AvgPool", input, ksize, strides, padding,
    name or "avg_pool", dtype, options)
end

function Ops.max_pool(graph, input, ksize, strides, padding, name, dtype, options)
  return pool(graph, "MaxPool", input, ksize, strides, padding,
    name or "max_pool", dtype, options)
end

function Ops.sigmoid_cross_entropy_with_logits(graph, logits, labels, name,
    dtype)
  name = name or "sigmoid_cross_entropy_with_logits"
  local value_dtype = input_dtype(logits, dtype)
  local api = require("tensorflow")
  local relu = api.nn.relu(graph, logits, name .. "/relu", value_dtype)
  local weighted = api.mul(graph, logits, labels, name .. "/weighted",
    value_dtype)
  local negative = api.mul(graph, logits,
    constant(graph, -1, name .. "/minus_one", value_dtype),
    name .. "/negative", value_dtype)
  local softplus = api.nn.softplus(graph, negative, name .. "/softplus",
    value_dtype)
  return api.add(graph, api.sub(graph, relu, weighted, name .. "/sub",
    value_dtype), softplus, name, value_dtype)
end

function Ops.sparse_softmax_cross_entropy_with_logits(graph, logits, labels,
    name, dtype)
  name = name or "sparse_softmax_cross_entropy_with_logits"
  local value_dtype = input_dtype(logits, dtype)
  local desc = graph:new_operation("SparseSoftmaxCrossEntropyWithLogits", name)
  desc:add_input(logits)
  desc:add_input(labels)
  desc:set_type("T", value_dtype)
  desc:set_type("Tlabels", "int32")
  local result = desc:finish()
  return { oper = result.oper, index = 0, name = name .. ":0",
    dtype = value_dtype }
end

function Ops.log_poisson_loss(graph, logits, targets, name, dtype)
  name = name or "log_poisson_loss"
  local value_dtype = input_dtype(logits, dtype)
  local api = require("tensorflow")
  local rate = api.exp(graph, logits, name .. "/rate", value_dtype)
  local weighted = api.mul(graph, targets, logits, name .. "/weighted",
    value_dtype)
  local factorial = Ops.lgamma(graph, api.add(graph, targets,
    constant(graph, 1, name .. "/one", value_dtype), name .. "/targets_plus_one",
    value_dtype), name .. "/lgamma", value_dtype)
  return api.add(graph, api.sub(graph, rate, weighted, name .. "/deviance",
    value_dtype), factorial, name, value_dtype)
end

function Ops.compute_average_loss(graph, loss, global_batch_size, name, dtype)
  name = name or "compute_average_loss"
  local value_dtype = input_dtype(loss, dtype)
  local api = require("tensorflow")
  local axes = {}
  local shape = graph:shape(loss)
  if shape ~= nil then
    for axis = 0, #shape - 1 do axes[#axes + 1] = axis end
  end
  local total = api.reduce_sum(graph, loss, axes, name .. "/sum", value_dtype,
    false)
  return api.div(graph, total, constant(graph, global_batch_size,
    name .. "/batch_size", value_dtype), name, value_dtype)
end

local function fused_batch_norm_desc(graph, op_type, input, scale, offset, mean,
    variance, name, dtype, options)
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(scale)
  desc:add_input(offset)
  desc:add_input(mean)
  desc:add_input(variance)
  desc:set_type("T", value_dtype)
  desc:set_float("epsilon", options.epsilon or 1e-4)
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_bool("is_training", options.training ~= false)
  return desc:finish()
end

function Ops.fused_batch_norm(graph, input, scale, offset, mean, variance, name,
    dtype, options)
  name = name or "fused_batch_norm"
  local result = fused_batch_norm_desc(graph, "FusedBatchNorm", input, scale,
    offset, mean, variance, name, dtype, options)
  local value_dtype = input_dtype(input, dtype)
  local outputs = {}
  for i = 0, 4 do
    outputs[#outputs + 1] = { oper = result.oper, index = i,
      name = name .. ":" .. i, dtype = value_dtype }
  end
  return outputs
end

function Ops.fused_batch_norm_v3(graph, input, scale, offset, mean, variance,
    name, dtype, options)
  name = name or "fused_batch_norm_v3"
  local result = fused_batch_norm_desc(graph, "FusedBatchNormV3", input, scale,
    offset, mean, variance, name, dtype, options)
  local value_dtype = input_dtype(input, dtype)
  local outputs = {}
  for i = 0, 5 do
    outputs[#outputs + 1] = { oper = result.oper, index = i,
      name = name .. ":" .. i, dtype = value_dtype }
  end
  return outputs
end

function Ops.fused_batch_norm_grad(graph, y_backprop, x, scale, mean, variance,
    name, dtype, options)
  name = name or "fused_batch_norm_grad"
  options = options or {}
  local value_dtype = input_dtype(x, dtype)
  local desc = graph:new_operation("FusedBatchNormGrad", name)
  desc:add_input(y_backprop)
  desc:add_input(x)
  desc:add_input(scale)
  desc:add_input(mean)
  desc:add_input(variance)
  desc:set_type("T", value_dtype)
  desc:set_float("epsilon", options.epsilon or 1e-4)
  desc:set_string("data_format", string.upper(options.data_format or "NHWC"))
  desc:set_bool("is_training", options.training ~= false)
  local result = desc:finish()
  local outputs = {}
  for i = 0, 4 do
    outputs[#outputs + 1] = { oper = result.oper, index = i,
      name = name .. ":" .. i, dtype = value_dtype }
  end
  return outputs
end

function Ops.batch_normalization(graph, input, mean, variance, offset, scale,
    name, dtype, options)
  name = name or "batch_normalization"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local epsilon = constant(graph, options.epsilon or 1e-3,
    name .. "/epsilon", value_dtype)
  local denominator = api.sqrt(graph, api.add(graph, variance, epsilon,
    name .. "/variance_epsilon", value_dtype), name .. "/stddev", value_dtype)
  local normalized = api.div(graph, api.sub(graph, input, mean,
    name .. "/centered", value_dtype), denominator, name .. "/normalized",
    value_dtype)
  local scaled = api.mul(graph, normalized, scale, name .. "/scaled",
    value_dtype)
  return api.add(graph, scaled, offset, name, value_dtype)
end

function Ops.ctc_loss(graph, inputs, labels_indices, labels_values,
    sequence_length, name, dtype, options)
  name = name or "ctc_loss"
  options = options or {}
  local value_dtype = input_dtype(inputs, dtype)
  local desc = graph:new_operation("CTCLoss", name)
  desc:add_input(inputs)
  desc:add_input(labels_indices)
  desc:add_input(labels_values)
  desc:add_input(sequence_length)
  desc:set_type("T", value_dtype)
  desc:set_bool("preprocess_collapse_repeated",
    options.preprocess_collapse_repeated == true)
  desc:set_bool("ctc_merge_repeated", options.ctc_merge_repeated ~= false)
  desc:set_bool("ignore_longer_outputs_than_inputs",
    options.ignore_longer_outputs_than_inputs == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = value_dtype },
  }
end

function Ops.ctc_greedy_decoder(graph, inputs, sequence_length, name, dtype,
    options)
  name = name or "ctc_greedy_decoder"
  options = options or {}
  local value_dtype = input_dtype(inputs, dtype)
  local desc = graph:new_operation("CTCGreedyDecoder", name)
  desc:add_input(inputs)
  desc:add_input(sequence_length)
  desc:set_type("T", value_dtype)
  desc:set_bool("merge_repeated", options.merge_repeated ~= false)
  desc:set_int("blank_index", options.blank_index or -1)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "int64" },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
    { oper = result.oper, index = 3, name = name .. ":3", dtype = value_dtype },
  }
end

function Ops.ctc_beam_search_decoder(graph, inputs, sequence_length, beam_width,
    top_paths, name, dtype, options)
  name = name or "ctc_beam_search_decoder"
  options = options or {}
  if type(beam_width) ~= "number" or beam_width < 1 then
    error("ctc_beam_search_decoder beam_width must be positive", 3)
  end
  if type(top_paths) ~= "number" or top_paths < 1 then
    error("ctc_beam_search_decoder top_paths must be positive", 3)
  end
  local value_dtype = input_dtype(inputs, dtype)
  local desc = graph:new_operation("CTCBeamSearchDecoder", name)
  desc:add_input(inputs)
  desc:add_input(sequence_length)
  desc:set_type("T", value_dtype)
  desc:set_int("beam_width", beam_width)
  desc:set_int("top_paths", top_paths)
  desc:set_bool("merge_repeated", options.merge_repeated ~= false)
  local result = desc:finish()
  local outputs = {}
  for path = 0, top_paths - 1 do
    for field = 0, 2 do
      outputs[#outputs + 1] = { oper = result.oper,
        index = path * 3 + field, name = name .. ":" .. (path * 3 + field),
        dtype = "int64" }
    end
  end
  outputs[#outputs + 1] = { oper = result.oper, index = top_paths * 3,
    name = name .. ":" .. (top_paths * 3), dtype = value_dtype }
  return outputs
end

function Ops.nce_loss(graph, inputs, weights, biases, labels, num_sampled,
    name, dtype)
  name = name or "nce_loss"
  local value_dtype = input_dtype(inputs, dtype)
  local api = require("tensorflow")
  local classes = graph:shape(weights)[1]
  local sampled = api.mul(graph, api.random_uniform(graph, { num_sampled },
    name .. "/uniform", value_dtype), constant(graph, classes,
    name .. "/classes", value_dtype), name .. "/scaled", value_dtype)
  sampled = api.cast(graph, sampled, value_dtype, "int32",
    name .. "/sampled")
  local flat_labels = api.squeeze(graph, labels, 1, name .. "/labels",
    "int32")
  local true_weight = Ops.gather(graph, weights, flat_labels, 0,
    name .. "/true_weight", value_dtype, "int32")
  local true_bias = Ops.gather(graph, biases, flat_labels, 0,
    name .. "/true_bias", value_dtype, "int32")
  local sampled_weight = Ops.gather(graph, weights, sampled, 0,
    name .. "/sampled_weight", value_dtype, "int32")
  local sampled_bias = Ops.gather(graph, biases, sampled, 0,
    name .. "/sampled_bias", value_dtype, "int32")
  local true_logits = api.add(graph, api.reduce_sum(graph, api.mul(graph,
    inputs, true_weight, name .. "/true_product", value_dtype), { 1 },
    name .. "/true_sum", value_dtype, false), true_bias,
    name .. "/true_logits", value_dtype)
  local sampled_logits = api.add(graph, require("tensorflow").matmul(graph,
    inputs, api.matrix_transpose(graph, sampled_weight,
      name .. "/sampled_transpose", value_dtype), name .. "/sampled_product",
    value_dtype), sampled_bias, name .. "/sampled_logits", value_dtype)
  local true_loss = Ops.sigmoid_cross_entropy_with_logits(graph, true_logits,
    constant(graph, 1, name .. "/true_label", value_dtype),
    name .. "/true_loss", value_dtype)
  local sampled_loss = Ops.sigmoid_cross_entropy_with_logits(graph,
    sampled_logits, constant(graph, 0, name .. "/sampled_label", value_dtype),
    name .. "/sampled_loss", value_dtype)
  local total = api.add(graph, true_loss, sampled_loss,
    name .. "/total", value_dtype)
  return api.reduce_mean(graph, total, { 0, 1 }, name, value_dtype, false)
end

function Ops.sampled_softmax_loss(graph, inputs, weights, biases, labels,
    num_sampled, name, dtype)
  name = name or "sampled_softmax_loss"
  local value_dtype = input_dtype(inputs, dtype)
  local api = require("tensorflow")
  local classes = graph:shape(weights)[1]
  local sampled = api.mul(graph, api.random_uniform(graph, { num_sampled },
    name .. "/uniform", value_dtype), constant(graph, classes,
    name .. "/classes", value_dtype), name .. "/scaled", value_dtype)
  sampled = api.cast(graph, sampled, value_dtype, "int32",
    name .. "/sampled")
  local flat_labels = api.squeeze(graph, labels, 1, name .. "/labels",
    "int32")
  local true_weight = Ops.gather(graph, weights, flat_labels, 0,
    name .. "/true_weight", value_dtype, "int32")
  local true_bias = Ops.gather(graph, biases, flat_labels, 0,
    name .. "/true_bias", value_dtype, "int32")
  local sampled_weight = Ops.gather(graph, weights, sampled, 0,
    name .. "/sampled_weight", value_dtype, "int32")
  local sampled_bias = Ops.gather(graph, biases, sampled, 0,
    name .. "/sampled_bias", value_dtype, "int32")
  local true_logits = api.add(graph, api.reduce_sum(graph, api.mul(graph,
    inputs, true_weight, name .. "/true_product", value_dtype), { 1 },
    name .. "/true_sum", value_dtype, true), true_bias,
    name .. "/true_logits", value_dtype)
  local sampled_logits = api.add(graph, require("tensorflow").matmul(graph,
    inputs, api.matrix_transpose(graph, sampled_weight,
      name .. "/sampled_transpose", value_dtype), name .. "/sampled_product",
    value_dtype), sampled_bias, name .. "/sampled_logits", value_dtype)
  local logits = require("tensorflow").concat(graph, { true_logits,
    sampled_logits }, 1, name .. "/logits", value_dtype)
  local logsumexp = api.reduce_logsumexp(graph, logits, { 1 },
    name .. "/logsumexp", value_dtype, false)
  local loss = api.sub(graph, logsumexp, api.squeeze(graph, true_logits, 1,
    name .. "/true_squeeze", value_dtype), name .. "/loss", value_dtype)
  return api.reduce_mean(graph, loss, { 0 }, name, value_dtype, false)
end

function Ops.moments(graph, input, axes, name, dtype, keep_dims)
  name = name or "moments"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local mean = api.reduce_mean(graph, input, axes, name .. "/mean",
    value_dtype, true)
  local squared = api.squared_difference(graph, input, mean,
    name .. "/squared", value_dtype)
  local variance = api.reduce_mean(graph, squared, axes,
    name .. "/variance", value_dtype, keep_dims)
  if keep_dims then
    mean = api.reduce_mean(graph, input, axes, name .. "/mean_keep",
      value_dtype, true)
  else
    mean = api.reduce_mean(graph, input, axes, name .. "/mean_final",
      value_dtype, false)
  end
  return { mean, variance }
end

function Ops.lrn(graph, input, name, dtype, options)
  name = name or "lrn"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local depth_radius = options.depth_radius or 5
  local bias = options.bias or 1
  local alpha = options.alpha or 1
  local beta = options.beta or 0.5
  if type(depth_radius) ~= "number" or depth_radius % 1 ~= 0 or
      depth_radius < 1 then
    error("lrn depth_radius must be a positive integer", 3)
  end
  for label, value in pairs({ bias = bias, alpha = alpha, beta = beta }) do
    if type(value) ~= "number" or value < 0 then
      error("lrn " .. label .. " must be non-negative", 3)
    end
  end
  local desc = graph:new_operation("LRN", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int("depth_radius", depth_radius)
  desc:set_float("bias", bias)
  desc:set_float("alpha", alpha)
  desc:set_float("beta", beta)
  return desc:finish()
end

function Ops.embedding_lookup(graph, params, ids, name, dtype, ids_dtype)
  name = name or "embedding_lookup"
  return Ops.gather(graph, params, ids, 0, name, dtype,
    ids_dtype or (type(ids) == "table" and ids.dtype) or "int32")
end

function Ops.softmax_cross_entropy_with_logits(graph, logits, labels, name,
    dtype)
  name = name or "softmax_cross_entropy_with_logits"
  local value_dtype = input_dtype(logits, dtype)
  local desc = graph:new_operation("SoftmaxCrossEntropyWithLogits", name)
  desc:add_input(logits)
  desc:add_input(labels)
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return { oper = result.oper, index = 0, name = name .. ":0",
    dtype = value_dtype }
end

function Ops.bias_add(graph, value, bias, name, data_format, dtype)
  name = name or "bias_add"
  local value_dtype = input_dtype(value, dtype)
  data_format = string.upper(data_format or "NHWC")
  if data_format ~= "NHWC" and data_format ~= "NCHW" then
    error("bias_add data_format must be NHWC or NCHW", 3)
  end
  local desc = graph:new_operation("BiasAdd", name)
  desc:add_input(value)
  desc:add_input(bias)
  desc:set_type("T", value_dtype)
  desc:set_string("data_format", data_format)
  return desc:finish()
end

function Ops.l2_loss(graph, input, name, dtype)
  name = name or "l2_loss"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local shape = graph:shape(input)
  if shape == nil then error("l2_loss requires a static shape", 3) end
  local axes = {}
  for axis = 0, #shape - 1 do axes[#axes + 1] = axis end
  local squared = api.square(graph, input, name .. "/squared", value_dtype)
  local total = api.reduce_sum(graph, squared, axes, name .. "/sum",
    value_dtype, false)
  return api.mul(graph, total,
    constant(graph, 0.5, name .. "/half", value_dtype), name, value_dtype)
end

local function activation_gradient(graph, op_type, gradients, features, name,
    dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(gradients, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(gradients)
  desc:add_input(features)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.relu_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "ReluGrad", gradients, features, name,
    dtype)
end

function Ops.relu6_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "Relu6Grad", gradients, features, name,
    dtype)
end

function Ops.elu_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "EluGrad", gradients, features, name,
    dtype)
end

function Ops.softplus_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "SoftplusGrad", gradients, features, name,
    dtype)
end

function Ops.tanh_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "TanhGrad", features, gradients, name,
    dtype)
end

function Ops.sigmoid_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "SigmoidGrad", features, gradients,
    name or "sigmoid_grad", dtype)
end

function Ops.softsign_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "SoftsignGrad", gradients, features,
    name or "softsign_grad", dtype)
end

function Ops.rsqrt_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "RsqrtGrad", features, gradients,
    name or "rsqrt_grad", dtype)
end

function Ops.sqrt_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "SqrtGrad", features, gradients,
    name or "sqrt_grad", dtype)
end

function Ops.reciprocal_grad(graph, gradients, features, name, dtype)
  return activation_gradient(graph, "ReciprocalGrad", features, gradients,
    name or "reciprocal_grad", dtype)
end

function Ops.bias_add_grad(graph, input, name, dtype, data_format)
  name = name or "bias_add_grad"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("BiasAddGrad", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_string("data_format", string.upper(data_format or "NHWC"))
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.leaky_relu_grad(graph, gradients, features, name, dtype, alpha)
  name = name or "leaky_relu_grad"
  local value_dtype = input_dtype(gradients, dtype)
  local desc = graph:new_operation("LeakyReluGrad", name)
  desc:add_input(gradients)
  desc:add_input(features)
  desc:set_type("T", value_dtype)
  desc:set_float("alpha", alpha or 0.2)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.selu_grad(graph, gradients, features, name, dtype)
  name = name or "selu_grad"
  local value_dtype = input_dtype(gradients, dtype)
  local desc = graph:new_operation("SeluGrad", name)
  desc:add_input(gradients)
  desc:add_input(features)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.crelu(graph, input, name, dtype)
  name = name or "crelu"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local positive = api.nn.relu(graph, input, name .. "/positive", value_dtype)
  local negative = api.nn.relu(graph, api.mul(graph, input,
    constant(graph, -1, name .. "/minus_one", value_dtype),
    name .. "/negated", value_dtype), name .. "/negative", value_dtype)
  local shape = graph:shape(input)
  local axis = shape ~= nil and #shape - 1 or -1
  return api.concat(graph, { positive, negative }, axis, name, value_dtype)
end

function Ops.dropout(graph, input, rate, name, options)
  if type(name) == "table" and options == nil then
    options, name = name, nil
  end
  name = name or "dropout"
  options = options or {}
  local value_dtype = input_dtype(input, options.dtype)
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error("dropout rate must be in [0, 1)", 3)
  end
  if options.training == false or rate == 0 then return input end
  local shape = graph:shape(input)
  if shape == nil then error("dropout requires a static shape", 3) end
  local api = require("tensorflow")
  local uniform = api.random_uniform(graph, shape, name .. "/uniform",
    value_dtype, options.seed)
  local threshold = constant(graph, rate, name .. "/rate", value_dtype)
  local keep = api.greater(graph, uniform, threshold, name .. "/keep")
  local mask = api.cast(graph, keep, "bool", value_dtype, name .. "/mask")
  local scale = constant(graph, 1 / (1 - rate), name .. "/scale", value_dtype)
  return api.mul(graph, api.mul(graph, input, mask, name .. "/masked",
    value_dtype), scale, name, value_dtype)
end

function Ops.weighted_cross_entropy_with_logits(graph, logits, targets,
    pos_weight, name, dtype)
  name = name or "weighted_cross_entropy_with_logits"
  local value_dtype = input_dtype(logits, dtype)
  local api = require("tensorflow")
  local one = constant(graph, 1, name .. "/one", value_dtype)
  local negative_logits = api.mul(graph, logits,
    constant(graph, -1, name .. "/minus_one", value_dtype),
    name .. "/negative_logits", value_dtype)
  local softplus = api.nn.softplus(graph, negative_logits,
    name .. "/softplus", value_dtype)
  local unweighted = api.mul(graph, api.sub(graph, one, targets,
    name .. "/inverse_targets", value_dtype), logits, name .. "/unweighted",
    value_dtype)
  if type(pos_weight) == "number" then
    pos_weight = constant(graph, pos_weight, name .. "/pos_weight",
      value_dtype)
  end
  local weight = api.add(graph, one, api.mul(graph,
    api.sub(graph, pos_weight, one, name .. "/pos_minus_one", value_dtype),
    targets, name .. "/weighted_targets", value_dtype), name .. "/weight",
    value_dtype)
  local weighted = api.mul(graph, weight, softplus, name .. "/weighted",
    value_dtype)
  return api.add(graph, unweighted, weighted, name, value_dtype)
end

function Ops.quantize(graph, input, min_range, max_range, name, options)
  name = name or "quantize"
  options = options or {}
  local value_dtype = input_dtype(input, options.dtype)
  local out_dtype = options.out_dtype or "qint8"
  local mode = string.upper(options.mode or "MIN_COMBINED")
  if out_dtype ~= "qint8" and out_dtype ~= "quint8" and
      out_dtype ~= "qint32" and out_dtype ~= "qint16" and
      out_dtype ~= "quint16" then
    error("quantize out_dtype is unsupported", 3)
  end
  local desc = graph:new_operation("QuantizeV2", name)
  desc:add_input(input)
  desc:add_input(min_range)
  desc:add_input(max_range)
  desc:set_type("T", out_dtype)
  desc:set_string("mode", mode)
  desc:set_string("round_mode", options.round_mode or "HALF_AWAY_FROM_ZERO")
  desc:set_bool("narrow_range", options.narrow_range == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = out_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = value_dtype },
  }
end

function Ops.dequantize(graph, input, min_range, max_range, name, options)
  name = name or "dequantize"
  options = options or {}
  local value_dtype = input_dtype(input, options.dtype)
  local out_dtype = options.out_dtype or "float32"
  local desc = graph:new_operation("Dequantize", name)
  desc:add_input(input)
  desc:add_input(min_range)
  desc:add_input(max_range)
  desc:set_type("T", value_dtype)
  desc:set_type("dtype", out_dtype)
  desc:set_string("mode", string.upper(options.mode or "MIN_COMBINED"))
  desc:set_bool("narrow_range", options.narrow_range == true)
  local output = desc:finish()
  output.dtype = out_dtype
  return output
end

function Ops.fake_quant_with_min_max_args(graph, input, name, options)
  name = name or "fake_quant_with_min_max_args"
  options = options or {}
  local value_dtype = input_dtype(input, options.dtype)
  local desc = graph:new_operation("FakeQuantWithMinMaxArgs", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_float("min", options.min or -6)
  desc:set_float("max", options.max or 6)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("narrow_range", options.narrow_range == true)
  return desc:finish()
end

function Ops.fake_quant_with_min_max_vars(graph, input, min_range, max_range,
    name, options)
  name = name or "fake_quant_with_min_max_vars"
  options = options or {}
  local value_dtype = input_dtype(input, options.dtype)
  local desc = graph:new_operation("FakeQuantWithMinMaxVars", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:add_input(min_range)
  desc:add_input(max_range)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("narrow_range", options.narrow_range == true)
  return desc:finish()
end

function Ops.fake_quant_with_min_max_vars_per_channel(graph, input, min_range,
    max_range, name, options)
  name = name or "fake_quant_with_min_max_vars_per_channel"
  options = options or {}
  local value_dtype = input_dtype(input, options.dtype)
  local desc = graph:new_operation("FakeQuantWithMinMaxVarsPerChannel", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:add_input(min_range)
  desc:add_input(max_range)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("narrow_range", options.narrow_range == true)
  return desc:finish()
end

function Ops.read_file(graph, filename, name)
  name = name or "read_file"
  local desc = graph:new_operation("ReadFile", name)
  desc:add_input(filename)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.write_file(graph, filename, contents, name)
  name = name or "write_file"
  local desc = graph:new_operation("WriteFile", name)
  desc:add_input(filename)
  desc:add_input(contents)
  return desc:finish()
end

function Ops.matching_files(graph, pattern, name)
  name = name or "matching_files"
  local desc = graph:new_operation("MatchingFiles", name)
  desc:add_input(pattern)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

local function assert_op(graph, condition, data, name, summarize)
  name = name or "assert"
  local desc = graph:new_operation("Assert", name)
  desc:add_input(condition)
  desc:add_inputs(data)
  desc:set_int("summarize", summarize or 6)
  local dtypes = {}
  for i, value in ipairs(data) do dtypes[i] = input_dtype(value, nil) end
  desc:set_type_list("T", dtypes)
  return desc:finish()
end

function Ops.assert_greater(graph, x, y, name, summarize)
  local condition = Ops.greater(graph, x, y, (name or "assert_greater") .. "/gt",
    input_dtype(x, nil))
  return assert_op(graph, condition, { x, y }, name or "assert_greater",
    summarize)
end

function Ops.assert_less_equal(graph, x, y, name, summarize)
  local condition = Ops.less_equal(graph, x, y,
    (name or "assert_less_equal") .. "/le", input_dtype(x, nil))
  return assert_op(graph, condition, { x, y }, name or "assert_less_equal",
    summarize)
end

function Ops.assert_rank(graph, input, rank, name)
  name = name or "assert_rank"
  if type(rank) ~= "number" or rank % 1 ~= 0 or rank < 0 then
    error("assert_rank rank must be a non-negative integer", 3)
  end
  local shape = graph:shape(input)
  if shape ~= nil and #shape ~= rank then
    error(name .. ": expected rank " .. rank .. ", got " .. #shape, 3)
  end
  return input
end

function Ops.assert_shapes(graph, input, expected, name)
  name = name or "assert_shapes"
  if type(expected) ~= "table" then
    error("assert_shapes expected must be a shape table", 3)
  end
  local shape = graph:shape(input)
  if shape ~= nil then
    if #shape ~= #expected then
      error(name .. ": expected rank " .. #expected .. ", got " .. #shape, 3)
    end
    for i = 1, #expected do
      if expected[i] ~= -1 and shape[i] ~= expected[i] then
        error(name .. ": dimension " .. i .. " mismatch", 3)
      end
    end
  end
  return input
end

function Ops.assert_integer(_graph, input, name)
  name = name or "assert_integer"
  local dtype = input_dtype(input, nil)
  if dtype ~= "int8" and dtype ~= "int16" and dtype ~= "int32" and
      dtype ~= "int64" and dtype ~= "uint8" and dtype ~= "uint16" and
      dtype ~= "uint32" and dtype ~= "uint64" then
    error(name .. ": expected an integer dtype, got " .. dtype, 3)
  end
  return input
end

function Ops.assert_equal(graph, x, y, name, summarize)
  local condition = Ops.equal(graph, x, y, (name or "assert_equal") .. "/eq",
    input_dtype(x, nil))
  return assert_op(graph, condition, { x, y }, name or "assert_equal",
    summarize)
end

function Ops.assert_near(graph, x, y, tolerance, name, summarize)
  local difference = Ops.abs(graph, require("tensorflow").sub(graph, x, y,
    (name or "assert_near") .. "/diff", input_dtype(x, nil)),
    (name or "assert_near") .. "/abs", input_dtype(x, nil))
  local limit = constant(graph, tolerance, (name or "assert_near") .. "/tol",
    input_dtype(x, nil))
  local condition = Ops.less_equal(graph, difference, limit,
    (name or "assert_near") .. "/le", input_dtype(x, nil))
  return assert_op(graph, condition, { x, y }, name or "assert_near",
    summarize)
end

function Ops.assert_positive(graph, x, name, summarize)
  local condition = Ops.greater(graph, x,
    constant(graph, 0, (name or "assert_positive") .. "/zero",
      input_dtype(x, nil)), (name or "assert_positive") .. "/gt",
    input_dtype(x, nil))
  return assert_op(graph, condition, { x }, name or "assert_positive",
    summarize)
end

function Ops.assert_non_negative(graph, x, name, summarize)
  local condition = Ops.greater_equal(graph, x,
    constant(graph, 0, (name or "assert_non_negative") .. "/zero",
      input_dtype(x, nil)), (name or "assert_non_negative") .. "/ge",
    input_dtype(x, nil))
  return assert_op(graph, condition, { x }, name or "assert_non_negative",
    summarize)
end

function Ops.assert_less(graph, x, y, name, summarize)
  local condition = Ops.less(graph, x, y, (name or "assert_less") .. "/lt",
    input_dtype(x, nil))
  return assert_op(graph, condition, { x, y }, name or "assert_less",
    summarize)
end

function Ops.log_sigmoid(graph, input, name, dtype)
  name = name or "log_sigmoid"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local negative = api.mul(graph, input,
    constant(graph, -1, name .. "/minus_one", value_dtype),
    name .. "/negative", value_dtype)
  local softplus = api.nn.softplus(graph, negative, name .. "/softplus",
    value_dtype)
  return api.mul(graph, softplus,
    constant(graph, -1, name .. "/negate", value_dtype), name, value_dtype)
end

function Ops.lbeta(graph, a, b, name, dtype)
  name = name or "lbeta"
  local value_dtype = input_dtype(a, dtype)
  local api = require("tensorflow")
  local first = Ops.lgamma(graph, a, name .. "/lgamma_a", value_dtype)
  local second = Ops.lgamma(graph, b, name .. "/lgamma_b", value_dtype)
  local combined = Ops.lgamma(graph, api.add(graph, a, b, name .. "/sum",
    value_dtype), name .. "/lgamma_sum", value_dtype)
  return api.sub(graph, api.add(graph, first, second, name .. "/lgammas",
    value_dtype), combined, name, value_dtype)
end

local function monotonic_slices(graph, input, name, dtype)
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 1 or shape[1] < 2 then
    error("monotonic checks require a static vector of length >= 2", 3)
  end
  local length = shape[1] - 1
  local left = Ops.slice(graph, input, { 0 }, { length }, name .. "/left",
    dtype)
  local right = Ops.slice(graph, input, { 1 }, { length }, name .. "/right",
    dtype)
  return left, right
end

function Ops.is_non_decreasing(graph, input, name, dtype)
  name = name or "is_non_decreasing"
  local value_dtype = input_dtype(input, dtype)
  local left, right = monotonic_slices(graph, input, name, value_dtype)
  local comparison = require("tensorflow").greater_equal(graph, right, left,
    name .. "/comparison", value_dtype)
  return Ops.reduce_all(graph, comparison, { 0 }, name, "bool", false)
end

function Ops.is_strictly_increasing(graph, input, name, dtype)
  name = name or "is_strictly_increasing"
  local value_dtype = input_dtype(input, dtype)
  local left, right = monotonic_slices(graph, input, name, value_dtype)
  local comparison = require("tensorflow").greater(graph, right, left,
    name .. "/comparison", value_dtype)
  return Ops.reduce_all(graph, comparison, { 0 }, name, "bool", false)
end

function Ops.gelu(graph, input, name, dtype)
  name = name or "gelu"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local sqrt_two = constant(graph, math.sqrt(2), name .. "/sqrt_two",
    value_dtype)
  local scaled = api.div(graph, input, sqrt_two, name .. "/scaled", value_dtype)
  local erf = Ops.erf(graph, scaled, name .. "/erf", value_dtype)
  local one = constant(graph, 1, name .. "/one", value_dtype)
  local half = constant(graph, 0.5, name .. "/half", value_dtype)
  return api.mul(graph, api.mul(graph, input, api.add(graph, one, erf,
    name .. "/cdf", value_dtype), name .. "/weighted", value_dtype), half, name,
    value_dtype)
end

function Ops.swish(graph, input, name, dtype)
  name = name or "swish"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local gate = api.nn.sigmoid(graph, input, name .. "/sigmoid", value_dtype)
  return api.mul(graph, input, gate, name, value_dtype)
end

function Ops.mish(graph, input, name, dtype)
  name = name or "mish"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local softplus = api.nn.softplus(graph, input, name .. "/softplus",
    value_dtype)
  local gate = Ops.tanh(graph, softplus, name .. "/tanh", value_dtype)
  return api.mul(graph, input, gate, name, value_dtype)
end

function Ops.hard_sigmoid(graph, input, name, dtype)
  name = name or "hard_sigmoid"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local scaled = api.add(graph, api.mul(graph, input,
    constant(graph, 0.2, name .. "/slope", value_dtype),
    name .. "/scaled", value_dtype), constant(graph, 0.5,
    name .. "/offset", value_dtype), name .. "/shifted", value_dtype)
  return Ops.clip_by_value(graph, scaled, 0, 1, name, value_dtype)
end

function Ops.hard_swish(graph, input, name, dtype)
  name = name or "hard_swish"
  local value_dtype = input_dtype(input, dtype)
  local api = require("tensorflow")
  local gate = Ops.hard_sigmoid(graph, input, name .. "/hard_sigmoid",
    value_dtype)
  return api.mul(graph, input, gate, name, value_dtype)
end

function Ops.sigmoid(graph, input, name, dtype)
  return unary(graph, "Sigmoid", input, name, dtype)
end

function Ops.elu(graph, input, name, dtype)
  return unary(graph, "Elu", input, name, dtype)
end

function Ops.softsign(graph, input, name, dtype)
  return typed_unary(graph, "Softsign", input, name, dtype)
end

function Ops.selu(graph, input, name, dtype)
  return typed_unary(graph, "Selu", input, name, dtype)
end

function Ops.leaky_relu(graph, input, name, dtype, alpha)
  local desc = graph:new_operation("LeakyRelu", name)
  desc:add_input(input)
  desc:set_type("T", dtype_name(dtype))
  desc:set_float("alpha", alpha or 0.2)
  return desc:finish()
end

function Ops.zeros_like(graph, input, name, dtype)
  return typed_unary(graph, "ZerosLike", input, name, dtype)
end

function Ops.ones_like(graph, input, name, dtype)
  return typed_unary(graph, "OnesLike", input, name, dtype)
end

function Ops.diag(graph, input, name, dtype)
  return typed_unary(graph, "Diag", input, name, dtype)
end

function Ops.diag_part(graph, input, name, dtype)
  return typed_unary(graph, "DiagPart", input, name, dtype)
end

function Ops.matrix_diag(graph, input, name, dtype)
  return typed_unary(graph, "MatrixDiag", input, name, dtype)
end

function Ops.matrix_diag_part(graph, input, name, dtype)
  return typed_unary(graph, "MatrixDiagPart", input, name, dtype)
end

function Ops.trace(graph, input, name, dtype)
  name = name or "trace"
  local diagonal = Ops.matrix_diag_part(graph, input, name .. "/diagonal",
    dtype)
  return Ops.reduce_sum(graph, diagonal, { -1 }, name, dtype)
end

function Ops.eye(graph, size, name, dtype)
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("eye expects a positive integer size", 3)
  end
  name = name or "eye"
  local diagonal = Ops.ones(graph, { size }, name .. "/diagonal", dtype)
  return Ops.matrix_diag(graph, diagonal, name, dtype)
end

local function resize_size(size, label)
  if type(size) ~= "table" or #size ~= 2 then
    error(label .. " size must contain height and width", 3)
  end
  for i, dimension in ipairs(size) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error(label .. " dimensions must be positive integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  return size
end

local function resize_images(graph, op_type, images, size, name, dtype, options)
  options = options or {}
  name = name or op_type:lower()
  local value_dtype = input_dtype(images, dtype)
  local size_op = constant(graph, resize_size(size, op_type:lower()),
    name .. "/size", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(images)
  desc:add_input(size_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  if op_type == "ResizeBilinear" or op_type == "ResizeBicubic" then
    desc:set_bool("half_pixel_centers", options.half_pixel_centers == true)
  end
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.resize_bilinear(graph, images, size, name, dtype, options)
  return resize_images(graph, "ResizeBilinear", images, size, name, dtype,
    options)
end

function Ops.resize_nearest_neighbor(graph, images, size, name, dtype, options)
  return resize_images(graph, "ResizeNearestNeighbor", images, size, name,
    dtype, options)
end

function Ops.resize_bicubic(graph, images, size, name, dtype, options)
  return resize_images(graph, "ResizeBicubic", images, size, name, dtype,
    options)
end

function Ops.resize_bicubic_grad(graph, grads, original_image, name, dtype,
    options)
  options = options or {}
  if input_dtype(grads, nil) ~= "float32" then
    error("resize_bicubic_grad grads must be float32", 3)
  end
  local value_dtype = input_dtype(original_image, dtype or "float32")
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("resize_bicubic_grad original_image dtype must be float", 3)
  end
  name = name or "resize_bicubic_grad"
  local desc = graph:new_operation("ResizeBicubicGrad", name)
  desc:add_input(grads)
  desc:add_input(original_image)
  desc:set_type("T", value_dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  desc:set_bool("half_pixel_centers", options.half_pixel_centers == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.scale_and_translate_grad(graph, grads, original_image, scale,
    translation, name, options)
  options = options or {}
  local value_dtype = input_dtype(original_image, "float32")
  if value_dtype ~= "float32" then
    error("scale_and_translate_grad supports float32 only", 3)
  end
  if type(scale) ~= "table" or #scale ~= 2 or type(translation) ~= "table" or
      #translation ~= 2 then
    error("scale_and_translate_grad expects scale/translation pairs", 3)
  end
  local kernel = options.kernel_type or "lanczos3"
  local allowed = {
    lanczos1 = true, lanczos3 = true, lanczos5 = true, gaussian = true,
    box = true, triangle = true, keyscubic = true, mitchellcubic = true,
  }
  if not allowed[kernel] then
    error("scale_and_translate_grad kernel_type is unsupported", 3)
  end
  name = name or "scale_and_translate_grad"
  local desc = graph:new_operation("ScaleAndTranslateGrad", name)
  desc:add_input(grads)
  desc:add_input(original_image)
  desc:add_input(constant(graph, scale, name .. "/scale", "float32"))
  desc:add_input(constant(graph, translation, name .. "/translation",
    "float32"))
  desc:set_type("T", "float32")
  desc:set_string("kernel_type", kernel)
  desc:set_bool("antialias", options.antialias ~= false)
  local output = desc:finish()
  output.dtype = "float32"
  return output
end

function Ops.resize_bilinear_grad(graph, grads, original_image, name, dtype,
    options)
  options = options or {}
  name = name or "resize_bilinear_grad"
  local value_dtype = input_dtype(grads, dtype)
  local desc = graph:new_operation("ResizeBilinearGrad", name)
  desc:add_input(grads)
  desc:add_input(original_image)
  desc:set_type("T", value_dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  desc:set_bool("half_pixel_centers", options.half_pixel_centers == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.resize_nearest_neighbor_grad(graph, grads, size, name, dtype,
    options)
  options = options or {}
  name = name or "resize_nearest_neighbor_grad"
  local value_dtype = input_dtype(grads, dtype)
  local size_op = size
  if type(size) == "table" then
    size_op = constant(graph, size, name .. "/size", "int32")
  end
  local desc = graph:new_operation("ResizeNearestNeighborGrad", name)
  desc:add_input(grads)
  desc:add_input(size_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  desc:set_bool("half_pixel_centers", options.half_pixel_centers == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.resize_area(graph, images, size, name, dtype, options)
  return resize_images(graph, "ResizeArea", images, size, name, dtype, options)
end

function Ops.image_transform(graph, images, transforms, output_shape, name,
    dtype, options)
  options = options or {}
  name = name or "image_transform"
  local value_dtype = input_dtype(images, dtype)
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("image_transform expects a 4-D image tensor", 3)
  end
  if type(output_shape) ~= "table" or #output_shape ~= 2 then
    error("image_transform output_shape must contain height and width", 3)
  end
  local interpolation = options.interpolation or "BILINEAR"
  if interpolation ~= "BILINEAR" and interpolation ~= "NEAREST" then
    error("image_transform interpolation must be BILINEAR or NEAREST", 3)
  end
  local fill_mode = options.fill_mode or "CONSTANT"
  if fill_mode ~= "CONSTANT" and fill_mode ~= "REFLECT" and
      fill_mode ~= "WRAP" then
    error("image_transform fill_mode is unsupported", 3)
  end
  local shape_op = constant(graph, output_shape, name .. "/output_shape",
    "int32")
  local fill_op = constant(graph, options.fill_value or 0,
    name .. "/fill_value", value_dtype)
  local desc = graph:new_operation("ImageProjectiveTransformV3", name)
  desc:add_input(images)
  desc:add_input(transforms)
  desc:add_input(shape_op)
  desc:add_input(fill_op)
  desc:set_type("T", value_dtype)
  desc:set_string("interpolation", interpolation)
  desc:set_string("fill_mode", fill_mode)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.image_translate(graph, images, dx, dy, output_shape, name, dtype,
    options)
  if type(dx) ~= "number" or type(dy) ~= "number" then
    error("image_translate dx and dy must be numbers", 3)
  end
  name = name or "image_translate"
  local value_dtype = input_dtype(images, dtype)
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("image_translate expects a 4-D image tensor", 3)
  end
  local transforms = constant(graph, { { 1, 0, dx, 0, 1, dy, 0, 0 } },
    name .. "/matrix", "float32")
  if shape[1] > 1 then
    transforms = Ops.tile(graph, transforms, { shape[1], 1 },
      name .. "/tiled", "float32")
  end
  return Ops.image_transform(graph, images, transforms, output_shape, name,
    value_dtype, options)
end

function Ops.image_scale(graph, images, sx, sy, output_shape, name, dtype,
    options)
  if type(sx) ~= "number" or type(sy) ~= "number" or sx == 0 or sy == 0 then
    error("image_scale sx and sy must be non-zero numbers", 3)
  end
  name = name or "image_scale"
  local value_dtype = input_dtype(images, dtype)
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("image_scale expects a 4-D image tensor", 3)
  end
  local transforms = constant(graph, { { sx, 0, 0, 0, sy, 0, 0, 0 } },
    name .. "/matrix", "float32")
  if shape[1] > 1 then
    transforms = Ops.tile(graph, transforms, { shape[1], 1 },
      name .. "/tiled", "float32")
  end
  return Ops.image_transform(graph, images, transforms, output_shape, name,
    value_dtype, options)
end

function Ops.image_rotate(graph, images, angle, output_shape, name, dtype,
    options)
  if type(angle) ~= "number" then
    error("image_rotate angle must be a number", 3)
  end
  name = name or "image_rotate"
  local value_dtype = input_dtype(images, dtype)
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("image_rotate expects a 4-D image tensor", 3)
  end
  local height, width = shape[2], shape[3]
  local cx, cy = (width - 1) / 2, (height - 1) / 2
  local cos, sin = math.cos(angle), math.sin(angle)
  local transforms = constant(graph, { {
    cos, sin, cx - cos * cx - sin * cy,
    -sin, cos, cy + sin * cx - cos * cy,
    0, 0,
  } }, name .. "/matrix", "float32")
  if shape[1] > 1 then
    transforms = Ops.tile(graph, transforms, { shape[1], 1 },
      name .. "/tiled", "float32")
  end
  return Ops.image_transform(graph, images, transforms, output_shape, name,
    value_dtype, options)
end

function Ops.scale_and_translate(graph, images, size, scale, translation, name,
    dtype, options)
  options = options or {}
  name = name or "scale_and_translate"
  local value_dtype = input_dtype(images, dtype)
  for label, values in pairs({ scale = scale, translation = translation }) do
    if type(values) ~= "table" or #values ~= 2 then
      error("scale_and_translate " .. label .. " must contain two numbers", 3)
    end
    for i, value in ipairs(values) do
      if type(value) ~= "number" then
        error("scale_and_translate " .. label ..
          " values must be numbers (index " .. tostring(i) .. ")", 3)
      end
    end
  end
  local kernel = options.kernel_type or "lanczos3"
  if kernel ~= "lanczos1" and kernel ~= "lanczos3" and kernel ~= "lanczos5" and
      kernel ~= "gaussian" and kernel ~= "box" and kernel ~= "triangle" and
      kernel ~= "keyscubic" and kernel ~= "mitchellcubic" then
    error("scale_and_translate kernel_type is unsupported", 3)
  end
  local size_op = constant(graph, resize_size(size, "scale_and_translate"),
    name .. "/size", "int32")
  local scale_op = constant(graph, scale, name .. "/scale", value_dtype)
  local translation_op = constant(graph, translation, name .. "/translation",
    value_dtype)
  local desc = graph:new_operation("ScaleAndTranslate", name)
  desc:add_input(images)
  desc:add_input(size_op)
  desc:add_input(scale_op)
  desc:add_input(translation_op)
  desc:set_type("T", value_dtype)
  desc:set_string("kernel_type", kernel)
  desc:set_bool("antialias", options.antialias ~= false)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.crop_and_resize(graph, image, boxes, box_ind, crop_size, name,
    dtype, options)
  options = options or {}
  name = name or "crop_and_resize"
  local value_dtype = input_dtype(image, dtype)
  local method = options.method or "bilinear"
  if method ~= "bilinear" and method ~= "nearest" then
    error("crop_and_resize method must be bilinear or nearest", 3)
  end
  local extrapolation = options.extrapolation_value or 0
  if type(extrapolation) ~= "number" then
    error("crop_and_resize extrapolation_value must be a number", 3)
  end
  local size_op = constant(graph, resize_size(crop_size, "crop_and_resize"),
    name .. "/crop_size", "int32")
  local desc = graph:new_operation("CropAndResize", name)
  desc:add_input(image)
  desc:add_input(boxes)
  desc:add_input(box_ind)
  desc:add_input(size_op)
  desc:set_type("T", value_dtype)
  desc:set_string("method", method)
  desc:set_float("extrapolation_value", extrapolation)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.crop_and_resize_grad_image(graph, grads, boxes, box_ind, image_size,
    name, out_dtype, options)
  options = options or {}
  name = name or "crop_and_resize_grad_image"
  local result_dtype = dtype_name(out_dtype or "float32")
  local size_op = image_size
  if type(image_size) == "table" then
    size_op = constant(graph, image_size, name .. "/image_size", "int32")
  end
  local method = options.method or "bilinear"
  if method ~= "bilinear" and method ~= "nearest" then
    error("crop_and_resize_grad_image method must be bilinear or nearest", 3)
  end
  local desc = graph:new_operation("CropAndResizeGradImage", name)
  desc:add_input(grads)
  desc:add_input(boxes)
  desc:add_input(box_ind)
  desc:add_input(size_op)
  desc:set_type("T", result_dtype)
  desc:set_string("method", method)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.crop_and_resize_grad_boxes(graph, grads, image, boxes, box_ind,
    name, options)
  options = options or {}
  name = name or "crop_and_resize_grad_boxes"
  local value_dtype = input_dtype(image, nil)
  local method = options.method or "bilinear"
  if method ~= "bilinear" then
    error("crop_and_resize_grad_boxes method must be bilinear", 3)
  end
  local desc = graph:new_operation("CropAndResizeGradBoxes", name)
  desc:add_input(grads)
  desc:add_input(image)
  desc:add_input(boxes)
  desc:add_input(box_ind)
  desc:set_type("T", value_dtype)
  desc:set_string("method", method)
  local output = desc:finish()
  output.dtype = "float32"
  return output
end

local function image_shape4(graph, images, label)
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error(label .. " expects a 4-D image tensor with static rank", 3)
  end
  if shape[1] <= 0 or shape[2] <= 0 or shape[3] <= 0 then
    error(label .. " requires static height and width", 3)
  end
  return shape
end

function Ops.encode_png(graph, image, name, compression)
  local value_dtype = input_dtype(image, nil)
  if value_dtype ~= "uint8" and value_dtype ~= "uint16" then
    error("encode_png expects uint8 or uint16 input", 3)
  end
  if compression == nil then compression = -1 end
  if type(compression) ~= "number" or compression % 1 ~= 0 then
    error("encode_png compression must be an integer", 3)
  end
  name = name or "encode_png"
  local desc = graph:new_operation("EncodePng", name)
  desc:add_input(image)
  desc:set_int("compression", compression)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.decode_png(graph, contents, name, channels, dtype)
  if input_dtype(contents, nil) ~= "string" then
    error("decode_png expects string contents", 3)
  end
  if channels == nil then channels = 0 end
  if type(channels) ~= "number" or channels % 1 ~= 0 then
    error("decode_png channels must be an integer", 3)
  end
  local value_dtype = dtype_name(dtype or "uint8")
  if value_dtype ~= "uint8" and value_dtype ~= "uint16" then
    error("decode_png dtype must be uint8 or uint16", 3)
  end
  name = name or "decode_png"
  local desc = graph:new_operation("DecodePng", name)
  desc:add_input(contents)
  desc:set_int("channels", channels)
  desc:set_type("dtype", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.encode_jpeg(graph, image, name, options)
  if input_dtype(image, nil) ~= "uint8" then
    error("encode_jpeg expects uint8 input", 3)
  end
  options = options or {}
  name = name or "encode_jpeg"
  local format = options.format or ""
  if format ~= "" and format ~= "grayscale" and format ~= "rgb" then
    error("encode_jpeg format must be empty, grayscale, or rgb", 3)
  end
  local quality = options.quality or 95
  if type(quality) ~= "number" or quality % 1 ~= 0 or quality < 0 or
      quality > 100 then
    error("encode_jpeg quality must be an integer between 0 and 100", 3)
  end
  local density_unit = options.density_unit or "in"
  if density_unit ~= "in" and density_unit ~= "cm" then
    error("encode_jpeg density_unit must be in or cm", 3)
  end
  local desc = graph:new_operation("EncodeJpeg", name)
  desc:add_input(image)
  desc:set_string("format", format)
  desc:set_int("quality", quality)
  desc:set_bool("progressive", options.progressive == true)
  desc:set_bool("optimize_size", options.optimize_size == true)
  desc:set_bool("chroma_downsampling", options.chroma_downsampling ~= false)
  desc:set_string("density_unit", density_unit)
  desc:set_int("x_density", options.x_density or 300)
  desc:set_int("y_density", options.y_density or 300)
  desc:set_string("xmp_metadata", options.xmp_metadata or "")
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.decode_jpeg(graph, contents, name, options)
  if input_dtype(contents, nil) ~= "string" then
    error("decode_jpeg expects string contents", 3)
  end
  options = options or {}
  name = name or "decode_jpeg"
  local desc = graph:new_operation("DecodeJpeg", name)
  desc:add_input(contents)
  desc:set_int("channels", options.channels or 0)
  desc:set_int("ratio", options.ratio or 1)
  desc:set_bool("fancy_upscaling", options.fancy_upscaling ~= false)
  desc:set_bool("try_recover_truncated",
    options.try_recover_truncated == true)
  desc:set_float("acceptable_fraction", options.acceptable_fraction or 1)
  desc:set_string("dct_method", options.dct_method or "")
  local output = desc:finish()
  output.dtype = "uint8"
  return output
end

function Ops.decode_bmp(graph, contents, name, channels)
  name = name or "decode_bmp"
  if input_dtype(contents, nil) ~= "string" then
    error("decode_bmp expects string contents", 3)
  end
  local desc = graph:new_operation("DecodeBmp", name)
  desc:add_input(contents)
  desc:set_int("channels", channels or 0)
  local output = desc:finish()
  output.dtype = "uint8"
  return output
end

function Ops.decode_and_crop_jpeg(graph, contents, crop_window, name, options)
  name = name or "decode_and_crop_jpeg"
  if input_dtype(contents, nil) ~= "string" then
    error("decode_and_crop_jpeg expects string contents", 3)
  end
  options = options or {}
  local crop = crop_window
  if type(crop_window) == "table" then
    crop = constant(graph, crop_window, name .. "/crop_window", "int32")
  end
  local desc = graph:new_operation("DecodeAndCropJpeg", name)
  desc:add_input(contents)
  desc:add_input(crop)
  desc:set_int("channels", options.channels or 0)
  local output = desc:finish()
  output.dtype = "uint8"
  return output
end

function Ops.decode_gif(graph, contents, name)
  name = name or "decode_gif"
  if input_dtype(contents, nil) ~= "string" then
    error("decode_gif expects string contents", 3)
  end
  local desc = graph:new_operation("DecodeGif", name)
  desc:add_input(contents)
  local output = desc:finish()
  output.dtype = "uint8"
  return output
end

function Ops.extract_jpeg_shape(graph, contents, name, out_dtype)
  name = name or "extract_jpeg_shape"
  if input_dtype(contents, nil) ~= "string" then
    error("extract_jpeg_shape expects string contents", 3)
  end
  local result_dtype = dtype_name(out_dtype or "int32")
  local desc = graph:new_operation("ExtractJpegShape", name)
  desc:add_input(contents)
  desc:set_type("output_type", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.decode_image(graph, contents, name, options)
  if input_dtype(contents, nil) ~= "string" then
    error("decode_image expects string contents", 3)
  end
  options = options or {}
  name = name or "decode_image"
  local value_dtype = dtype_name(options.dtype or "uint8")
  if value_dtype ~= "uint8" and value_dtype ~= "uint16" and
      value_dtype ~= "float32" then
    error("decode_image dtype must be uint8, uint16, or float32", 3)
  end
  local channels = options.channels or 0
  if type(channels) ~= "number" or channels % 1 ~= 0 then
    error("decode_image channels must be an integer", 3)
  end
  local desc = graph:new_operation("DecodeImage", name)
  desc:add_input(contents)
  desc:set_int("channels", channels)
  desc:set_type("dtype", value_dtype)
  desc:set_bool("expand_animations", options.expand_animations ~= false)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.central_crop(graph, images, fraction, name, dtype)
  if type(fraction) ~= "number" or fraction <= 0 or fraction > 1 then
    error("central_crop fraction must be greater than 0 and at most 1", 3)
  end
  name = name or "central_crop"
  local shape = image_shape4(graph, images, "central_crop")
  local height, width = shape[2], shape[3]
  local crop_height = math.max(1, math.floor(height * fraction))
  local crop_width = math.max(1, math.floor(width * fraction))
  local top = math.floor((height - crop_height) / 2)
  local left = math.floor((width - crop_width) / 2)
  return Ops.slice(graph, images, { 0, top, left, 0 },
    { -1, crop_height, crop_width, -1 }, name, dtype)
end

function Ops.pad_to_bounding_box(graph, images, top, left, target_height,
    target_width, name, dtype)
  for label, value in pairs({ top = top, left = left,
      target_height = target_height, target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error("pad_to_bounding_box " .. label ..
        " must be a non-negative integer", 3)
    end
  end
  name = name or "pad_to_bounding_box"
  local shape = image_shape4(graph, images, "pad_to_bounding_box")
  local height, width = shape[2], shape[3]
  if target_height < height + top then
    error("pad_to_bounding_box target height is smaller than the image", 3)
  end
  if target_width < width + left then
    error("pad_to_bounding_box target width is smaller than the image", 3)
  end
  local paddings = {
    { 0, 0 },
    { top, target_height - height - top },
    { left, target_width - width - left },
    { 0, 0 },
  }
  return Ops.pad(graph, images, paddings, "CONSTANT", name, dtype)
end

function Ops.flip_left_right(graph, images, name, dtype)
  return Ops.reverse(graph, images, { 2 }, name or "flip_left_right", dtype)
end

function Ops.flip_up_down(graph, images, name, dtype)
  return Ops.reverse(graph, images, { 1 }, name or "flip_up_down", dtype)
end

function Ops.adjust_saturation(graph, images, factor, name, dtype)
  if type(factor) ~= "number" then
    error("adjust_saturation factor must be a number", 3)
  end
  name = name or "adjust_saturation"
  local value_dtype = input_dtype(images, dtype)
  local factor_op = constant(graph, factor, name .. "/factor", "float32")
  local desc = graph:new_operation("AdjustSaturation", name)
  desc:add_input(images)
  desc:add_input(factor_op)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.adjust_hue(graph, images, delta, name, dtype)
  if type(delta) ~= "number" then
    error("adjust_hue delta must be a number", 3)
  end
  name = name or "adjust_hue"
  local value_dtype = input_dtype(images, dtype)
  local delta_op = constant(graph, delta, name .. "/delta", "float32")
  local desc = graph:new_operation("AdjustHue", name)
  desc:add_input(images)
  desc:add_input(delta_op)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function random_image_scalar(graph, minimum, maximum, name, dtype, seed)
  if type(minimum) ~= "number" or type(maximum) ~= "number" or
      minimum > maximum then
    error("random image range must satisfy minimum <= maximum", 3)
  end
  local value_dtype = dtype_name(dtype or "float32")
  local uniform = Ops.random_uniform(graph, { 1 }, name, value_dtype, seed)
  local span = constant(graph, maximum - minimum, name .. "/span", value_dtype)
  local low = constant(graph, minimum, name .. "/minimum", value_dtype)
  local scaled = require("tensorflow").add(graph,
    require("tensorflow").mul(graph, uniform, span, name .. "/scaled",
      value_dtype), low, name .. "/shifted", value_dtype)
  return Ops.squeeze(graph, scaled, 0, name .. "/scalar", value_dtype)
end

function Ops.random_flip_left_right(graph, images, name, dtype, seed)
  name = name or "random_flip_left_right"
  local value_dtype = input_dtype(images, dtype)
  local uniform = random_image_scalar(graph, 0, 1, name .. "/uniform",
    value_dtype, seed)
  local threshold = constant(graph, 0.5, name .. "/threshold", value_dtype)
  local condition = require("tensorflow").greater(graph, uniform, threshold,
    name .. "/condition")
  local flipped = Ops.flip_left_right(graph, images, name .. "/flipped",
    value_dtype)
  return Ops.where(graph, condition, flipped, images, name, value_dtype)
end

function Ops.random_flip_up_down(graph, images, name, dtype, seed)
  name = name or "random_flip_up_down"
  local value_dtype = input_dtype(images, dtype)
  local uniform = random_image_scalar(graph, 0, 1, name .. "/uniform",
    value_dtype, seed)
  local threshold = constant(graph, 0.5, name .. "/threshold", value_dtype)
  local condition = require("tensorflow").greater(graph, uniform, threshold,
    name .. "/condition")
  local flipped = Ops.flip_up_down(graph, images, name .. "/flipped",
    value_dtype)
  return Ops.where(graph, condition, flipped, images, name, value_dtype)
end

function Ops.random_brightness(graph, images, max_delta, name, dtype, seed)
  name = name or "random_brightness"
  if type(max_delta) ~= "number" or max_delta < 0 then
    error("random_brightness max_delta must be non-negative", 3)
  end
  local value_dtype = input_dtype(images, dtype)
  local delta = random_image_scalar(graph, -max_delta, max_delta,
    name .. "/delta", value_dtype, seed)
  return require("tensorflow").add(graph, images, delta, name, value_dtype)
end

local function random_adjustment(graph, op_type, images, lower, upper, name,
    dtype, seed)
  name = name or op_type:lower()
  local value_dtype = input_dtype(images, dtype)
  local factor = random_image_scalar(graph, lower, upper, name .. "/factor",
    "float32", seed)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(images)
  desc:add_input(factor)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.random_contrast(graph, images, lower, upper, name, dtype, seed)
  return random_adjustment(graph, "AdjustContrastv2", images, lower, upper,
    name or "random_contrast", dtype, seed)
end

function Ops.random_saturation(graph, images, lower, upper, name, dtype, seed)
  return random_adjustment(graph, "AdjustSaturation", images, lower, upper,
    name or "random_saturation", dtype, seed)
end

function Ops.random_hue(graph, images, max_delta, name, dtype, seed)
  name = name or "random_hue"
  if type(max_delta) ~= "number" or max_delta < 0 or max_delta > 0.5 then
    error("random_hue max_delta must be in [0, 0.5]", 3)
  end
  return random_adjustment(graph, "AdjustHue", images, -max_delta, max_delta,
    name, dtype, seed)
end

function Ops.encode_jpeg_variable_quality(graph, image, quality, name)
  if input_dtype(image, nil) ~= "uint8" then
    error("encode_jpeg_variable_quality expects uint8 input", 3)
  end
  name = name or "encode_jpeg_variable_quality"
  local desc = graph:new_operation("EncodeJpegVariableQuality", name)
  desc:add_input(image)
  desc:add_input(quality)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.adjust_jpeg_quality(graph, image, quality, name, options)
  name = name or "adjust_jpeg_quality"
  options = options or {}
  local encoded = Ops.encode_jpeg(graph, image, name .. "/encode", {
    quality = quality, format = options.format,
    chroma_downsampling = options.chroma_downsampling,
  })
  return Ops.decode_jpeg(graph, encoded, name .. "/decode", {
    channels = options.channels, dct_method = options.dct_method,
  })
end

function Ops.random_jpeg_quality(graph, image, min_jpeg_quality,
    max_jpeg_quality, name, dtype, seed)
  name = name or "random_jpeg_quality"
  if type(min_jpeg_quality) ~= "number" or type(max_jpeg_quality) ~= "number" or
      min_jpeg_quality < 0 or max_jpeg_quality > 100 or
      min_jpeg_quality > max_jpeg_quality then
    error("random_jpeg_quality needs 0 <= min <= max <= 100", 3)
  end
  local value_dtype = dtype_name(dtype or "float32")
  local quality = random_image_scalar(graph, min_jpeg_quality,
    max_jpeg_quality, name .. "/quality", value_dtype, seed)
  quality = Ops.cast(graph, quality, value_dtype, "int32",
    name .. "/quality_int")
  local encoded = Ops.encode_jpeg_variable_quality(graph, image, quality,
    name .. "/encode")
  return Ops.decode_jpeg(graph, encoded, name .. "/decode")
end

function Ops.random_crop(graph, image, crop_height, crop_width, name, dtype, seed)
  name = name or "random_crop"
  local shape = graph:shape(image)
  if shape == nil or #shape ~= 3 then
    error("random_crop expects a 3-D image", 3)
  end
  local height, width = shape[1], shape[2]
  if type(crop_height) ~= "number" or type(crop_width) ~= "number" or
      crop_height < 1 or crop_width < 1 or crop_height > height or
      crop_width > width then
    error("random_crop target must fit the image", 3)
  end
  local value_dtype = input_dtype(image, dtype)
  local offset_height = random_image_scalar(graph, 0, height - crop_height,
    name .. "/offset_height", "float32", seed)
  local offset_width = random_image_scalar(graph, 0, width - crop_width,
    name .. "/offset_width", "float32", seed)
  offset_height = Ops.cast(graph, offset_height, "float32", "int32",
    name .. "/offset_height_int")
  offset_width = Ops.cast(graph, offset_width, "float32", "int32",
    name .. "/offset_width_int")
  local zero = constant(graph, 0, name .. "/zero", "int32")
  local begin_op = Ops.stack(graph, { offset_height, offset_width, zero }, 0,
    name .. "/begin", "int32")
  local size = constant(graph, { crop_height, crop_width, shape[3] },
    name .. "/size", "int32")
  local desc = graph:new_operation("Slice", name)
  desc:add_input(image)
  desc:add_input(begin_op)
  desc:add_input(size)
  desc:set_type("T", value_dtype)
  desc:set_type("Index", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.transpose_image(graph, images, name, dtype)
  return Ops.transpose(graph, images, { 0, 2, 1, 3 },
    name or "transpose_image", dtype)
end

function Ops.adjust_contrast(graph, images, factor, name, dtype)
  if type(factor) ~= "number" then
    error("adjust_contrast factor must be a number", 3)
  end
  name = name or "adjust_contrast"
  local value_dtype = input_dtype(images, dtype)
  local factor_op = constant(graph, factor, name .. "/factor", "float32")
  local desc = graph:new_operation("AdjustContrastv2", name)
  desc:add_input(images)
  desc:add_input(factor_op)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function bitwise_binary(graph, op_type, a, b, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.bitwise_and(graph, a, b, name, dtype)
  return bitwise_binary(graph, "BitwiseAnd", a, b, name, dtype)
end

function Ops.bitwise_or(graph, a, b, name, dtype)
  return bitwise_binary(graph, "BitwiseOr", a, b, name, dtype)
end

function Ops.bitwise_xor(graph, a, b, name, dtype)
  return bitwise_binary(graph, "BitwiseXor", a, b, name, dtype)
end

function Ops.left_shift(graph, a, b, name, dtype)
  return bitwise_binary(graph, "LeftShift", a, b, name, dtype)
end

function Ops.right_shift(graph, a, b, name, dtype)
  return bitwise_binary(graph, "RightShift", a, b, name, dtype)
end

function Ops.invert(graph, input, name, dtype)
  name = name or "invert"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Invert", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.pow(graph, input, exponent, name, dtype)
  name = name or "pow"
  local value_dtype = input_dtype(input, dtype)
  local exponent_op
  if type(exponent) == "number" then
    exponent_op = constant(graph, exponent, name .. "/exponent", value_dtype)
  else
    exponent_op = exponent
  end
  local desc = graph:new_operation("Pow", name)
  desc:add_input(input)
  desc:add_input(exponent_op)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.adjust_gamma(graph, images, gamma, name, dtype)
  if type(gamma) ~= "number" or gamma <= 0 then
    error("adjust_gamma gamma must be positive", 3)
  end
  return Ops.pow(graph, images, gamma, name or "adjust_gamma", dtype)
end

function Ops.adjust_brightness(graph, images, delta, name, dtype)
  if type(delta) ~= "number" then
    error("adjust_brightness delta must be a number", 3)
  end
  name = name or "adjust_brightness"
  local value_dtype = input_dtype(images, dtype)
  local delta_op = constant(graph, delta, name .. "/delta", value_dtype)
  local output = require("tensorflow").add(graph, images, delta_op, name,
    value_dtype)
  output.dtype = value_dtype
  return output
end

function Ops.check_numerics(graph, input, name, message, dtype)
  name = name or "check_numerics"
  if type(message) ~= "string" then
    error("check_numerics message must be a string", 3)
  end
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("CheckNumerics", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_string("message", message)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.rgb_to_hsv(graph, images, name, dtype)
  return typed_unary(graph, "RGBToHSV", images, name, dtype)
end

function Ops.hsv_to_rgb(graph, images, name, dtype)
  return typed_unary(graph, "HSVToRGB", images, name, dtype)
end

local function patch_list(values, label)
  if type(values) ~= "table" or #values ~= 4 then
    error("extract_image_patches " .. label .. " must contain four integers", 3)
  end
  for i, value in ipairs(values) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("extract_image_patches " .. label ..
        " values must be positive integers (index " .. tostring(i) .. ")", 3)
    end
  end
  return values
end

function Ops.extract_image_patches(graph, images, ksizes, strides, rates, name,
    dtype, padding)
  name = name or "extract_image_patches"
  padding = padding or "VALID"
  if padding ~= "VALID" and padding ~= "SAME" then
    error("extract_image_patches padding must be VALID or SAME", 3)
  end
  local value_dtype = input_dtype(images, dtype)
  local desc = graph:new_operation("ExtractImagePatches", name)
  desc:add_input(images)
  desc:set_type("T", value_dtype)
  desc:set_int_list("ksizes", patch_list(ksizes, "ksizes"))
  desc:set_int_list("strides", patch_list(strides, "strides"))
  desc:set_int_list("rates", patch_list(rates, "rates"))
  desc:set_string("padding", padding)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.extract_glimpse(graph, image, size, offsets, name, dtype, options)
  options = options or {}
  name = name or "extract_glimpse"
  local value_dtype = input_dtype(image, dtype)
  local size_op = constant(graph, resize_size(size, "extract_glimpse"),
    name .. "/size", "int32")
  local noise = options.noise or "uniform"
  if noise ~= "uniform" and noise ~= "gaussian" and noise ~= "zero" then
    error("extract_glimpse noise must be uniform, gaussian, or zero", 3)
  end
  local desc = graph:new_operation("ExtractGlimpse", name)
  desc:add_input(image)
  desc:add_input(size_op)
  desc:add_input(offsets)
  desc:set_type("T", value_dtype)
  desc:set_bool("centered", options.centered ~= false)
  desc:set_bool("normalized", options.normalized ~= false)
  desc:set_bool("uniform_noise", options.uniform_noise ~= false)
  desc:set_string("noise", noise)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.draw_bounding_boxes(graph, images, boxes, name, dtype)
  name = name or "draw_bounding_boxes"
  local value_dtype = input_dtype(images, dtype)
  local desc = graph:new_operation("DrawBoundingBoxes", name)
  desc:add_input(images)
  desc:add_input(boxes)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.crop_to_bounding_box(graph, images, offset_height, offset_width,
    target_height, target_width, name, dtype)
  for label, value in pairs({ offset_height = offset_height,
      offset_width = offset_width, target_height = target_height,
      target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or
        (label:find("target") and value < 1) or
        (label:find("offset") and value < 0) then
      error("crop_to_bounding_box " .. label .. " is invalid", 3)
    end
  end
  name = name or "crop_to_bounding_box"
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("crop_to_bounding_box expects a 4-D image tensor", 3)
  end
  if offset_height + target_height > shape[2] or
      offset_width + target_width > shape[3] then
    error("crop_to_bounding_box target exceeds the image bounds", 3)
  end
  return Ops.slice(graph, images, { 0, offset_height, offset_width, 0 },
    { -1, target_height, target_width, -1 }, name, dtype)
end

function Ops.resize_with_crop_or_pad(graph, images, target_height, target_width,
    name, dtype)
  for label, value in pairs({ target_height = target_height,
      target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("resize_with_crop_or_pad " .. label ..
        " must be a positive integer", 3)
    end
  end
  name = name or "resize_with_crop_or_pad"
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("resize_with_crop_or_pad expects a 4-D image tensor", 3)
  end
  local height, width = shape[2], shape[3]
  if target_height >= height and target_width >= width then
    return Ops.pad_to_bounding_box(graph, images, 0, 0, target_height,
      target_width, name, dtype)
  end
  if target_height <= height and target_width <= width then
    return Ops.crop_to_bounding_box(graph, images,
      math.floor((height - target_height) / 2),
      math.floor((width - target_width) / 2), target_height, target_width,
      name, dtype)
  end
  local padded = Ops.pad_to_bounding_box(graph, images, 0, 0,
    math.max(height, target_height), math.max(width, target_width),
    name .. "/pad", dtype)
  return Ops.crop_to_bounding_box(graph, padded,
    math.floor((math.max(height, target_height) - target_height) / 2),
    math.floor((math.max(width, target_width) - target_width) / 2),
    target_height, target_width, name, dtype)
end

function Ops.rot90(graph, images, k, name, dtype)
  if type(k) ~= "number" or k % 1 ~= 0 then
    error("rot90 k must be an integer", 3)
  end
  name = name or "rot90"
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("rot90 expects a 4-D image tensor", 3)
  end
  local value_dtype = input_dtype(images, dtype)
  k = k % 4
  if k == 0 then
    local output = Ops.identity(graph, images, name, value_dtype)
    return output
  end
  if k == 2 then
    return Ops.reverse(graph, images, { 1, 2 }, name, value_dtype)
  end
  local transposed = Ops.transpose(graph, images, { 0, 2, 1, 3 },
    name .. "/transpose", value_dtype)
  local axis = k == 1 and 1 or 2
  return Ops.reverse(graph, transposed, axis, name, value_dtype)
end

function Ops.resize_with_pad(graph, images, target_height, target_width, name,
    dtype, options)
  for label, value in pairs({ target_height = target_height,
      target_width = target_width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("resize_with_pad " .. label .. " must be a positive integer", 3)
    end
  end
  name = name or "resize_with_pad"
  local shape = graph:shape(images)
  if shape == nil or #shape ~= 4 then
    error("resize_with_pad expects a 4-D image tensor", 3)
  end
  local height, width = shape[2], shape[3]
  local scale = math.min(target_height / height, target_width / width)
  local new_height = math.max(1, math.floor(height * scale))
  local new_width = math.max(1, math.floor(width * scale))
  local resized = Ops.resize_bilinear(graph, images,
    { new_height, new_width }, name .. "/resize", dtype, options)
  return Ops.pad_to_bounding_box(graph, resized,
    math.floor((target_height - new_height) / 2),
    math.floor((target_width - new_width) / 2), target_height, target_width,
    name, dtype)
end

local function image_channels(graph, input, channels, name)
  local shape = graph:shape(input)
  if shape == nil or #shape < 1 or shape[#shape] ~= channels then
    error(name .. " expects a static last dimension of " .. channels, 3)
  end
  return shape
end

function Ops.rgba_to_rgb(graph, input, name, dtype)
  name = name or "rgba_to_rgb"
  local value_dtype = input_dtype(input, dtype or "float32")
  local shape = image_channels(graph, input, 4, name)
  local begin, size = {}, {}
  for dimension = 1, #shape do
    begin[dimension] = 0
    size[dimension] = shape[dimension]
  end
  size[#shape] = 3
  return Ops.slice(graph, input, begin, size, name, value_dtype)
end

function Ops.rgb_to_rgba(graph, input, name, dtype)
  name = name or "rgb_to_rgba"
  local value_dtype = input_dtype(input, dtype or "float32")
  local shape = image_channels(graph, input, 3, name)
  local alpha_shape = {}
  for dimension = 1, #shape do alpha_shape[dimension] = shape[dimension] end
  alpha_shape[#shape] = 1
  local alpha = Ops.ones(graph, alpha_shape, name .. "/alpha", value_dtype)
  return Ops.concat(graph, { input, alpha }, #shape - 1, name, value_dtype)
end

local IMAGE_DTYPE_MAX = {
  uint8 = 255,
  uint16 = 65535,
  int32 = 2147483647,
  int64 = 9223372036854775807,
  int16 = 32767,
}

local function image_integer_dtype(dtype)
  return IMAGE_DTYPE_MAX[dtype] ~= nil
end

local function image_float_dtype(dtype)
  return dtype == "float16" or dtype == "float32" or dtype == "float64" or
    dtype == "bfloat16"
end

function Ops.convert_image_dtype(graph, input, dst_dtype, name, dtype)
  name = name or "convert_image_dtype"
  local source_dtype = input_dtype(input, nil)
  dst_dtype = dtype_name(dtype or dst_dtype)
  local tf = require("tensorflow")
  local output
  if source_dtype == dst_dtype then
    return Ops.identity(graph, input, name, dst_dtype)
  elseif image_float_dtype(source_dtype) and image_integer_dtype(dst_dtype) then
    local scale = tf.constant(graph, IMAGE_DTYPE_MAX[dst_dtype],
      name .. "/scale", source_dtype)
    local scaled = tf.mul(graph, input, scale, name .. "/scaled",
      source_dtype)
    output = tf.cast(graph, scaled, source_dtype, dst_dtype, name)
  elseif image_integer_dtype(source_dtype) and image_float_dtype(dst_dtype) then
    local casted = tf.cast(graph, input, source_dtype, dst_dtype,
      name .. "/cast")
    local scale = tf.constant(graph, 1 / IMAGE_DTYPE_MAX[source_dtype],
      name .. "/scale", dst_dtype)
    output = tf.mul(graph, casted, scale, name, dst_dtype)
  elseif image_float_dtype(source_dtype) and image_float_dtype(dst_dtype) then
    output = tf.cast(graph, input, source_dtype, dst_dtype, name)
  elseif image_integer_dtype(source_dtype) and image_integer_dtype(dst_dtype) then
    local source_max = tf.constant(graph, IMAGE_DTYPE_MAX[source_dtype],
      name .. "/source_max", "float64")
    local target_max = tf.constant(graph, IMAGE_DTYPE_MAX[dst_dtype],
      name .. "/target_max", "float64")
    local casted = tf.cast(graph, input, source_dtype, "float64",
      name .. "/cast")
    local scaled = tf.mul(graph, tf.div(graph, casted, source_max,
      name .. "/ratio", "float64"), target_max, name .. "/scaled", "float64")
    output = tf.cast(graph, scaled, "float64", dst_dtype, name)
  else
    error("convert_image_dtype does not support " .. tostring(source_dtype) ..
      " -> " .. tostring(dst_dtype), 3)
  end
  output.dtype = dst_dtype
  return output
end

local function color_matrix_convert(graph, input, matrix, name, dtype)
  local value_dtype = input_dtype(input, dtype or "float32")
  local shape = graph:shape(input)
  if shape == nil or #shape < 1 or shape[#shape] ~= 3 then
    error(name .. " expects a trailing channel dimension of 3", 3)
  end
  name = name or "color_convert"
  local tf = require("tensorflow")
  local flat = Ops.reshape(graph, input, { -1, 3 }, name .. "/flat",
    value_dtype)
  local matrix_op = constant(graph, matrix, name .. "/matrix", value_dtype)
  local matrix_t = Ops.transpose(graph, matrix_op, { 1, 0 },
    name .. "/matrix_t", value_dtype)
  local product = tf.matmul(graph, flat, matrix_t, name .. "/matmul",
    value_dtype)
  return Ops.reshape(graph, product, shape, name, value_dtype)
end

function Ops.rgb_to_yiq(graph, input, name, dtype)
  return color_matrix_convert(graph, input, {
    { 0.299, 0.587, 0.114 },
    { 0.595716, -0.274453, -0.321263 },
    { 0.211456, -0.522591, 0.311135 },
  }, name or "rgb_to_yiq", dtype)
end

function Ops.yiq_to_rgb(graph, input, name, dtype)
  return color_matrix_convert(graph, input, {
    { 1, 0.9563, 0.6210 },
    { 1, -0.2721, -0.6474 },
    { 1, -1.1070, 1.7046 },
  }, name or "yiq_to_rgb", dtype)
end

function Ops.rgb_to_yuv(graph, input, name, dtype)
  return color_matrix_convert(graph, input, {
    { 0.299, 0.587, 0.114 },
    { -0.14713, -0.28886, 0.436 },
    { 0.615, -0.51499, -0.10001 },
  }, name or "rgb_to_yuv", dtype)
end

function Ops.yuv_to_rgb(graph, input, name, dtype)
  return color_matrix_convert(graph, input, {
    { 1, 0, 1.13983 },
    { 1, -0.39465, -0.58060 },
    { 1, 2.03211, 0 },
  }, name or "yuv_to_rgb", dtype)
end

function Ops.rgb_to_grayscale(graph, images, name, dtype)
  name = name or "rgb_to_grayscale"
  local value_dtype = input_dtype(images, dtype)
  local tf = require("tensorflow")
  local weights = constant(graph, { 0.2989, 0.587, 0.114 },
    name .. "/weights", value_dtype)
  local weighted = tf.mul(graph, images, weights, name .. "/weighted",
    value_dtype)
  return Ops.reduce_sum(graph, weighted, { -1 }, name, value_dtype, true)
end

function Ops.grayscale_to_rgb(graph, images, name, dtype)
  name = name or "grayscale_to_rgb"
  local value_dtype = input_dtype(images, dtype)
  return Ops.tile(graph, images, { 1, 1, 1, 3 }, name, value_dtype)
end

function Ops.per_image_standardization(graph, images, name, dtype, epsilon)
  epsilon = epsilon or 1e-8
  if type(epsilon) ~= "number" or epsilon <= 0 then
    error("per_image_standardization epsilon must be positive", 3)
  end
  local shape = graph:shape(images)
  if shape ~= nil and #shape ~= 4 then
    error("per_image_standardization expects a 4-D image tensor", 3)
  end
  name = name or "per_image_standardization"
  local value_dtype = input_dtype(images, dtype)
  local tf = require("tensorflow")
  local mean = Ops.reduce_mean(graph, images, { 1, 2, 3 },
    name .. "/mean", value_dtype, true)
  local centered = tf.sub(graph, images, mean, name .. "/centered",
    value_dtype)
  local variance = Ops.reduce_mean(graph,
    tf.square(graph, centered, name .. "/squared", value_dtype),
    { 1, 2, 3 }, name .. "/variance", value_dtype, true)
  local stddev = Ops.sqrt(graph, variance, name .. "/stddev", value_dtype)
  local epsilon_op = constant(graph, epsilon, name .. "/epsilon", value_dtype)
  local denominator = Ops.maximum(graph, stddev, epsilon_op,
    name .. "/denominator", value_dtype)
  return Ops.div(graph, centered, denominator, name, value_dtype)
end

local function nms_common(graph, boxes, max_output_size, name, dtype)
  if type(max_output_size) ~= "number" or max_output_size % 1 ~= 0 or
      max_output_size < 1 then
    error(name .. " max_output_size must be a positive integer", 3)
  end
  local value_dtype = input_dtype(boxes, dtype)
  local max_op = constant(graph, max_output_size, name .. "/max", "int32")
  return value_dtype, max_op
end

function Ops.non_max_suppression(graph, boxes, scores, max_output_size,
    iou_threshold, score_threshold, name, dtype, pad_to_max_output_size)
  if type(iou_threshold) ~= "number" or type(score_threshold) ~= "number" then
    error("non_max_suppression thresholds must be numbers", 3)
  end
  name = name or "non_max_suppression"
  local value_dtype, max_op = nms_common(graph, boxes, max_output_size, name,
    dtype)
  local iou_op = constant(graph, iou_threshold, name .. "/iou", value_dtype)
  local score_op = constant(graph, score_threshold, name .. "/score",
    value_dtype)
  local desc = graph:new_operation("NonMaxSuppressionV4", name)
  desc:add_input(boxes)
  desc:add_input(scores)
  desc:add_input(max_op)
  desc:add_input(iou_op)
  desc:add_input(score_op)
  desc:set_type("T", value_dtype)
  desc:set_type("T_threshold", value_dtype)
  desc:set_bool("pad_to_max_output_size", pad_to_max_output_size == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int32" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "int32" },
  }
end

function Ops.non_max_suppression_padded(graph, boxes, scores, max_output_size,
    iou_threshold, score_threshold, name, dtype)
  return Ops.non_max_suppression(graph, boxes, scores, max_output_size,
    iou_threshold, score_threshold, name or "non_max_suppression_padded", dtype,
    true)
end

function Ops.sample_distorted_bounding_box(graph, image_size, bounding_boxes,
    min_object_covered, name, options)
  if type(image_size) ~= "table" or #image_size ~= 3 then
    error("sample_distorted_bounding_box image_size needs three integers", 3)
  end
  if type(min_object_covered) ~= "number" or min_object_covered < 0 or
      min_object_covered > 1 then
    error("sample_distorted_bounding_box min_object_covered must be in [0,1]",
      3)
  end
  options = options or {}
  name = name or "sample_distorted_bounding_box"
  local size_op = constant(graph, image_size, name .. "/image_size", "int32")
  local covered_op = constant(graph, min_object_covered,
    name .. "/min_object_covered", "float32")
  local desc = graph:new_operation("SampleDistortedBoundingBoxV2", name)
  desc:add_input(size_op)
  desc:add_input(bounding_boxes)
  desc:add_input(covered_op)
  desc:set_type("T", "int32")
  desc:set_int("seed", options.seed or 0)
  desc:set_int("seed2", options.seed2 or 0)
  desc:set_int("max_attempts", options.max_attempts or 100)
  desc:set_bool("use_image_if_no_bounding_boxes",
    options.use_image_if_no_bounding_boxes == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int32" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "int32" },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "float32" },
  }
end

function Ops.non_max_suppression_with_scores(graph, boxes, scores,
    max_output_size, iou_threshold, score_threshold, soft_nms_sigma, name,
    dtype, pad_to_max_output_size)
  for label, value in pairs({ iou_threshold = iou_threshold,
      score_threshold = score_threshold, soft_nms_sigma = soft_nms_sigma }) do
    if type(value) ~= "number" then
      error("non_max_suppression_with_scores " .. label ..
        " must be a number", 3)
    end
  end
  name = name or "non_max_suppression_with_scores"
  local value_dtype, max_op = nms_common(graph, boxes, max_output_size, name,
    dtype)
  local iou_op = constant(graph, iou_threshold, name .. "/iou", value_dtype)
  local score_op = constant(graph, score_threshold, name .. "/score",
    value_dtype)
  local sigma_op = constant(graph, soft_nms_sigma, name .. "/sigma",
    value_dtype)
  local desc = graph:new_operation("NonMaxSuppressionV5", name)
  desc:add_input(boxes)
  desc:add_input(scores)
  desc:add_input(max_op)
  desc:add_input(iou_op)
  desc:add_input(score_op)
  desc:add_input(sigma_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("pad_to_max_output_size", pad_to_max_output_size == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int32" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int32" },
  }
end

function Ops.non_max_suppression_overlaps(graph, overlaps, scores,
    max_output_size, overlap_threshold, score_threshold, name)
  if type(overlap_threshold) ~= "number" or
      type(score_threshold) ~= "number" then
    error("non_max_suppression_overlaps thresholds must be numbers", 3)
  end
  name = name or "non_max_suppression_overlaps"
  local _, max_op = nms_common(graph, overlaps, max_output_size, name,
    "float32")
  local overlap_op = constant(graph, overlap_threshold, name .. "/overlap",
    "float32")
  local score_op = constant(graph, score_threshold, name .. "/score",
    "float32")
  local desc = graph:new_operation("NonMaxSuppressionWithOverlaps", name)
  desc:add_input(overlaps)
  desc:add_input(scores)
  desc:add_input(max_op)
  desc:add_input(overlap_op)
  desc:add_input(score_op)
  local result = desc:finish()
  return { oper = result.oper, index = 0, name = name .. ":0",
    dtype = "int32" }
end

function Ops.combined_non_max_suppression(graph, boxes, scores,
    max_output_size_per_class, max_total_size, iou_threshold, score_threshold,
    name, dtype, options)
  for label, value in pairs({
      max_output_size_per_class = max_output_size_per_class,
      max_total_size = max_total_size }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("combined_non_max_suppression " .. label ..
        " must be a positive integer", 3)
    end
  end
  if type(iou_threshold) ~= "number" or type(score_threshold) ~= "number" then
    error("combined_non_max_suppression thresholds must be numbers", 3)
  end
  options = options or {}
  name = name or "combined_non_max_suppression"
  local value_dtype = input_dtype(boxes, dtype)
  local per_class_op = constant(graph, max_output_size_per_class,
    name .. "/per_class", "int32")
  local total_op = constant(graph, max_total_size, name .. "/total", "int32")
  local iou_op = constant(graph, iou_threshold, name .. "/iou", value_dtype)
  local score_op = constant(graph, score_threshold, name .. "/score",
    value_dtype)
  local desc = graph:new_operation("CombinedNonMaxSuppression", name)
  desc:add_input(boxes)
  desc:add_input(scores)
  desc:add_input(per_class_op)
  desc:add_input(total_op)
  desc:add_input(iou_op)
  desc:add_input(score_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("pad_per_class", options.pad_per_class == true)
  desc:set_bool("clip_boxes", options.clip_boxes ~= false)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int32" },
    { oper = result.oper, index = 3, name = name .. ":3", dtype = "int32" },
  }
end

function Ops.matrix_band_part(graph, input, num_lower, num_upper, name, dtype)
  if type(num_lower) ~= "number" or num_lower % 1 ~= 0 or num_lower < -1 then
    error("matrix_band_part num_lower must be an integer >= -1", 3)
  end
  if type(num_upper) ~= "number" or num_upper % 1 ~= 0 or num_upper < -1 then
    error("matrix_band_part num_upper must be an integer >= -1", 3)
  end
  name = name or "matrix_band_part"
  local value_dtype = input_dtype(input, dtype)
  local lower = constant(graph, num_lower, name .. "/lower", "int32")
  local upper = constant(graph, num_upper, name .. "/upper", "int32")
  local desc = graph:new_operation("MatrixBandPart", name)
  desc:add_input(input)
  desc:add_input(lower)
  desc:add_input(upper)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindex", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.matrix_set_diag(graph, input, diagonal, name, dtype)
  name = name or "matrix_set_diag"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("MatrixSetDiag", name)
  desc:add_input(input)
  desc:add_input(diagonal)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.matrix_inverse(graph, input, name, dtype, adjoint)
  name = name or "matrix_inverse"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("MatrixInverse", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_bool("adjoint", adjoint == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.matrix_square_root(graph, input, name, dtype)
  return typed_unary(graph, "MatrixSquareRoot", input, name, dtype)
end

function Ops.matrix_logarithm(graph, input, name, dtype)
  name = name or "matrix_logarithm"
  local value_dtype = input_dtype(input, dtype)
  if value_dtype ~= "complex64" and value_dtype ~= "complex128" then
    error("matrix_logarithm expects complex64 or complex128 input", 3)
  end
  local desc = graph:new_operation("MatrixLogarithm", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.matrix_power(graph, input, power, name, dtype)
  if type(power) ~= "number" or power % 1 ~= 0 or power < 0 then
    error("matrix_power power must be a non-negative integer", 3)
  end
  name = name or "matrix_power"
  local value_dtype = input_dtype(input, dtype)
  if power == 0 then
    local shape = graph:shape(input)
    if shape == nil or #shape ~= 2 or shape[1] ~= shape[2] then
      error("matrix_power 0 requires a square matrix with static shape", 3)
    end
    return Ops.eye(graph, shape[1], name, value_dtype)
  end
  local tf = require("tensorflow")
  local result = input
  for i = 2, power do
    result = tf.matmul(graph, result, input, name .. "/mul_" .. i,
      value_dtype)
  end
  result.dtype = value_dtype
  return result
end

function Ops.matrix_exponential(graph, input, name, dtype, options)
  options = options or {}
  local terms = options.terms or 10
  local squarings = options.squarings or 4
  for label, value in pairs({ terms = terms, squarings = squarings }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("matrix_exponential " .. label ..
        " must be a positive integer", 3)
    end
  end
  name = name or "matrix_exponential"
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 2 or shape[1] ~= shape[2] then
    error("matrix_exponential expects a square matrix with static shape", 3)
  end
  local value_dtype = input_dtype(input, dtype)
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("matrix_exponential expects float32 or float64 input", 3)
  end
  local tf = require("tensorflow")
  local divisor = 2 ^ squarings
  local scaled = Ops.div(graph, input,
    constant(graph, divisor, name .. "/scale", value_dtype),
    name .. "/scaled", value_dtype)
  local result = Ops.eye(graph, shape[1], name .. "/identity", value_dtype)
  local term = Ops.eye(graph, shape[1], name .. "/term0", value_dtype)
  for k = 1, terms do
    term = tf.matmul(graph, term, scaled, name .. "/term_mul_" .. k,
      value_dtype)
    term = Ops.div(graph, term,
      constant(graph, k, name .. "/term_div_" .. k, value_dtype),
      name .. "/term_" .. k, value_dtype)
    result = tf.add(graph, result, term, name .. "/sum_" .. k, value_dtype)
    result.dtype = value_dtype
  end
  for k = 1, squarings do
    result = tf.matmul(graph, result, result,
      name .. "/square_" .. k, value_dtype)
    result.dtype = value_dtype
  end
  return result
end

function Ops.matvec(graph, matrix, vector, name, dtype)
  name = name or "matvec"
  local value_dtype = input_dtype(matrix, dtype)
  local tf = require("tensorflow")
  local column = Ops.expand_dims(graph, vector, 1, name .. "/column",
    value_dtype)
  local product = tf.matmul(graph, matrix, column, name .. "/matmul",
    value_dtype)
  return Ops.squeeze(graph, product, 1, name, value_dtype)
end

function Ops.vecmat(graph, vector, matrix, name, dtype)
  name = name or "vecmat"
  local value_dtype = input_dtype(matrix, dtype)
  local tf = require("tensorflow")
  local row = Ops.expand_dims(graph, vector, 0, name .. "/row", value_dtype)
  local product = tf.matmul(graph, row, matrix, name .. "/matmul",
    value_dtype)
  return Ops.squeeze(graph, product, 0, name, value_dtype)
end

function Ops.outer(graph, a, b, name, dtype)
  name = name or "outer"
  local value_dtype = input_dtype(a, dtype)
  local tf = require("tensorflow")
  local column = Ops.expand_dims(graph, a, 1, name .. "/column", value_dtype)
  local row = Ops.expand_dims(graph, b, 0, name .. "/row", value_dtype)
  return tf.matmul(graph, column, row, name, value_dtype)
end

local function tensordot_axes(axes, a_shape, b_shape, name)
  local a_axes, b_axes
  if type(axes) == "number" then
    if axes % 1 ~= 0 or axes < 0 then
      error(name .. " axes count must be a non-negative integer", 3)
    end
    a_axes, b_axes = {}, {}
    for i = 1, axes do
      a_axes[i] = #a_shape - axes + i - 1
      b_axes[i] = i - 1
    end
  elseif type(axes) == "table" and #axes == 2 then
    a_axes, b_axes = axes[1], axes[2]
  else
    error(name .. " axes must be a number or {a_axes, b_axes}", 3)
  end
  if type(a_axes) ~= "table" or type(b_axes) ~= "table" or
      #a_axes ~= #b_axes then
    error(name .. " axis lists must have matching lengths", 3)
  end
  for i, axis in ipairs(a_axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 or axis < 0 or
        axis >= #a_shape then
      error(name .. " a axis is out of range", 3)
    end
    if type(b_axes[i]) ~= "number" or b_axes[i] % 1 ~= 0 or b_axes[i] < 0 or
        b_axes[i] >= #b_shape then
      error(name .. " b axis is out of range", 3)
    end
    if a_shape[axis + 1] ~= b_shape[b_axes[i] + 1] then
      error(name .. " contracted dimensions do not match", 3)
    end
  end
  return a_axes, b_axes
end

function Ops.tensordot(graph, a, b, axes, name, dtype)
  name = name or "tensordot"
  local a_shape, b_shape = graph:shape(a), graph:shape(b)
  if a_shape == nil or b_shape == nil then
    error("tensordot requires tensors with static shapes", 3)
  end
  local a_axes, b_axes = tensordot_axes(axes or 1, a_shape, b_shape, name)
  local a_contract, b_contract = {}, {}
  local a_free, b_free = {}, {}
  local a_marks, b_marks = {}, {}
  for _, axis in ipairs(a_axes) do a_marks[axis] = true end
  for _, axis in ipairs(b_axes) do b_marks[axis] = true end
  for axis = 0, #a_shape - 1 do
    if a_marks[axis] then a_contract[#a_contract + 1] = axis
    else a_free[#a_free + 1] = axis end
  end
  for axis = 0, #b_shape - 1 do
    if b_marks[axis] then b_contract[#b_contract + 1] = axis
    else b_free[#b_free + 1] = axis end
  end
  if #a_free == 0 or #b_free == 0 then
    error("tensordot requires at least one free axis in each input", 3)
  end
  local value_dtype = input_dtype(a, dtype)
  local tf = require("tensorflow")
  local a_perm, b_perm = {}, {}
  for _, axis in ipairs(a_free) do a_perm[#a_perm + 1] = axis end
  for _, axis in ipairs(a_contract) do a_perm[#a_perm + 1] = axis end
  for _, axis in ipairs(b_contract) do b_perm[#b_perm + 1] = axis end
  for _, axis in ipairs(b_free) do b_perm[#b_perm + 1] = axis end
  local a_permuted = Ops.transpose(graph, a, a_perm, name .. "/a_perm",
    value_dtype)
  local b_permuted = Ops.transpose(graph, b, b_perm, name .. "/b_perm",
    value_dtype)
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
  local a_matrix = Ops.reshape(graph, a_permuted, { rows, contract },
    name .. "/a_matrix", value_dtype)
  local b_matrix = Ops.reshape(graph, b_permuted, { contract, cols },
    name .. "/b_matrix", value_dtype)
  local product = tf.matmul(graph, a_matrix, b_matrix, name .. "/matmul",
    value_dtype)
  return Ops.reshape(graph, product, output_shape, name, value_dtype)
end

function Ops.matrix_transpose(graph, input, name, dtype)
  name = name or "matrix_transpose"
  local shape = graph:shape(input)
  if shape == nil or #shape < 2 then
    error("matrix_transpose expects a tensor of rank at least 2", 3)
  end
  local perm = {}
  for axis = 0, #shape - 1 do perm[#perm + 1] = axis end
  local last = #perm
  perm[last], perm[last - 1] = perm[last - 1], perm[last]
  return Ops.transpose(graph, input, perm, name, dtype)
end

function Ops.matrix_rank(graph, input, name, dtype, tol)
  tol = tol or 1e-6
  if type(tol) ~= "number" or tol < 0 then
    error("matrix_rank tol must be a non-negative number", 3)
  end
  name = name or "matrix_rank"
  local value_dtype = input_dtype(input, dtype)
  local singular = Ops.svd(graph, input, false, false, name .. "/svd",
    value_dtype)[1]
  local tolerance = constant(graph, tol, name .. "/tol", value_dtype)
  local mask = Ops.greater(graph, singular, tolerance, name .. "/mask",
    value_dtype)
  local cast = Ops.cast(graph, mask, "bool", "int32", name .. "/cast")
  cast.dtype = "int32"
  return Ops.reduce_sum(graph, cast, { -1 }, name, "int32")
end

function Ops.matrix_determinant(graph, input, name, dtype)
  return typed_unary(graph, "MatrixDeterminant", input, name, dtype)
end

function Ops.eigh(graph, input, name, dtype)
  name = name or "eigh"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("SelfAdjointEigV2", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_bool("compute_v", true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = value_dtype },
  }
end

function Ops.eigvalsh(graph, input, name, dtype)
  name = name or "eigvalsh"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("SelfAdjointEigV2", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_bool("compute_v", false)
  local result = desc:finish()
  return {
    oper = result.oper,
    index = 0,
    name = name .. ":0",
    dtype = value_dtype,
  }
end

function Ops.log_matrix_determinant(graph, input, name, dtype)
  name = name or "log_matrix_determinant"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("LogMatrixDeterminant", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = value_dtype },
  }
end

function Ops.logdet(graph, input, name, dtype)
  return Ops.log_matrix_determinant(graph, input, name, dtype)[2]
end

function Ops.slogdet(graph, input, name, dtype)
  return Ops.log_matrix_determinant(graph, input, name or "slogdet", dtype)
end

function Ops.matrix_solve(graph, matrix, rhs, name, dtype, adjoint)
  name = name or "matrix_solve"
  local value_dtype = input_dtype(matrix, dtype)
  local desc = graph:new_operation("MatrixSolve", name)
  desc:add_input(matrix)
  desc:add_input(rhs)
  desc:set_type("T", value_dtype)
  desc:set_bool("adjoint", adjoint == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.matrix_solve_ls(graph, matrix, rhs, l2_regularizer, name, dtype,
    fast)
  l2_regularizer = l2_regularizer or 0
  if type(l2_regularizer) ~= "number" or l2_regularizer < 0 then
    error("matrix_solve_ls l2_regularizer must be non-negative", 3)
  end
  name = name or "matrix_solve_ls"
  local value_dtype = input_dtype(matrix, dtype)
  local regularizer = constant(graph, l2_regularizer,
    name .. "/l2_regularizer", "float64")
  local desc = graph:new_operation("MatrixSolveLs", name)
  desc:add_input(matrix)
  desc:add_input(rhs)
  desc:add_input(regularizer)
  desc:set_type("T", value_dtype)
  desc:set_bool("fast", fast ~= false)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.cholesky_grad(graph, cholesky, grad, name, dtype)
  name = name or "cholesky_grad"
  local value_dtype = input_dtype(cholesky, dtype)
  local desc = graph:new_operation("CholeskyGrad", name)
  desc:add_input(cholesky)
  desc:add_input(grad)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.cholesky(graph, input, name, dtype)
  return typed_unary(graph, "Cholesky", input, name, dtype)
end

function Ops.cholesky_solve(graph, cholesky, rhs, name, dtype)
  name = name or "cholesky_solve"
  local y = Ops.matrix_triangular_solve(graph, cholesky, rhs, true, false,
    name .. "/forward", dtype)
  return Ops.matrix_triangular_solve(graph, cholesky, y, true, true, name,
    dtype)
end

function Ops.tridiagonal_matmul(graph, superdiag, diag, subdiag, rhs, name,
    dtype)
  name = name or "tridiagonal_matmul"
  local value_dtype = input_dtype(rhs, dtype)
  local desc = graph:new_operation("TridiagonalMatMul", name)
  desc:add_input(superdiag)
  desc:add_input(diag)
  desc:add_input(subdiag)
  desc:add_input(rhs)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.banded_triangular_solve(graph, matrix, rhs, name, dtype, options)
  options = options or {}
  name = name or "banded_triangular_solve"
  local value_dtype = input_dtype(matrix, dtype)
  local desc = graph:new_operation("BandedTriangularSolve", name)
  desc:add_input(matrix)
  desc:add_input(rhs)
  desc:set_type("T", value_dtype)
  desc:set_bool("lower", options.lower ~= false)
  desc:set_bool("adjoint", options.adjoint == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.tridiagonal_solve(graph, diagonals, rhs, name, dtype, options)
  options = options or {}
  name = name or "tridiagonal_solve"
  local value_dtype = input_dtype(diagonals, dtype)
  local desc = graph:new_operation("TridiagonalSolve", name)
  desc:add_input(diagonals)
  desc:add_input(rhs)
  desc:set_type("T", value_dtype)
  desc:set_bool("partial_pivoting", options.partial_pivoting ~= false)
  desc:set_bool("perturb_singular", options.perturb_singular == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.matrix_triangular_solve(graph, matrix, rhs, lower, adjoint, name,
    dtype)
  name = name or "matrix_triangular_solve"
  local value_dtype = input_dtype(matrix, dtype)
  local desc = graph:new_operation("MatrixTriangularSolve", name)
  desc:add_input(matrix)
  desc:add_input(rhs)
  desc:set_type("T", value_dtype)
  desc:set_bool("lower", lower ~= false)
  desc:set_bool("adjoint", adjoint == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.qr(graph, input, full_matrices, name, dtype)
  name = name or "qr"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Qr", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_bool("full_matrices", full_matrices ~= false)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

function Ops.lu(graph, input, name, dtype, output_idx_dtype)
  name = name or "lu"
  local value_dtype = input_dtype(input, dtype)
  local index_dtype = dtype_name(output_idx_dtype or "int32")
  if index_dtype ~= "int32" and index_dtype ~= "int64" then
    error("lu output_idx_dtype must be int32 or int64", 3)
  end
  local desc = graph:new_operation("Lu", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("output_idx_type", index_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = index_dtype },
  }
end

function Ops.self_adjoint_eig(graph, input, compute_v, name, dtype)
  name = name or "self_adjoint_eig"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("SelfAdjointEigV2", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_bool("compute_v", compute_v ~= false)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

function Ops.eig(graph, input, name, dtype, out_dtype)
  name = name or "eig"
  local real_dtype = input_dtype(input, dtype)
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("eig expects float32 or float64 input", 3)
  end
  local complex_dtype = out_dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("eig out_dtype must be complex64 or complex128", 3)
  end
  local desc = graph:new_operation("Eig", name)
  desc:add_input(input)
  desc:set_type("T", real_dtype)
  desc:set_type("Tout", complex_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = complex_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = complex_dtype },
  }
end

function Ops.eigvals(graph, input, name, dtype, out_dtype)
  return Ops.eig(graph, input, name or "eigvals", dtype, out_dtype)[1]
end

function Ops.svd(graph, input, compute_uv, full_matrices, name, dtype)
  name = name or "svd"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Svd", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_bool("compute_uv", compute_uv ~= false)
  desc:set_bool("full_matrices", full_matrices == true)
  local result = desc:finish()
  local outputs = {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
  if compute_uv ~= false then
    outputs[3] = { oper = result.oper, index = 2, name = name .. ":2",
      dtype = value_dtype }
  end
  return outputs
end

function Ops.pinv(graph, input, name, dtype, tol)
  name = name or "pinv"
  tol = tol or 1e-6
  if type(tol) ~= "number" or tol < 0 then
    error("pinv tol must be a non-negative number", 3)
  end
  local shape = graph:shape(input)
  if shape == nil or #shape ~= 2 then
    error("pinv expects a 2-D matrix with static shape", 3)
  end
  local value_dtype = input_dtype(input, dtype)
  local tf = require("tensorflow")
  local singular = Ops.svd(graph, input, true, false, name .. "/svd",
    value_dtype)
  local s, u, v = singular[1], singular[2], singular[3]
  local reciprocal = Ops.divide_no_nan(graph, Ops.ones_like(graph, s,
    name .. "/ones", value_dtype), s, name .. "/reciprocal", value_dtype)
  local condition = Ops.greater(graph, s,
    constant(graph, tol, name .. "/tol", value_dtype), name .. "/condition")
  local s_inv = Ops.where(graph, condition, reciprocal,
    Ops.zeros_like(graph, s, name .. "/zeros", value_dtype),
    name .. "/s_inv", value_dtype)
  local diagonal = Ops.matrix_diag(graph, s_inv, name .. "/diagonal",
    value_dtype)
  local u_t = Ops.matrix_transpose(graph, u, name .. "/u_t", value_dtype)
  return tf.matmul(graph, tf.matmul(graph, v, diagonal,
    name .. "/v_diag", value_dtype), u_t, name, value_dtype)
end

local function complex_part(graph, op_type, input, name, out_dtype)
  local value_dtype = dtype_name((type(input) == "table" and input.dtype) or
    "complex64")
  local output_dtype = dtype_name(out_dtype or
    (value_dtype == "complex128" and "float64" or "float32"))
  name = name or op_type:lower()
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("Tout", output_dtype)
  local output = desc:finish()
  output.dtype = output_dtype
  return output
end

function Ops.complex(graph, real, imaginary, name, out_dtype)
  name = name or "complex"
  local real_dtype = input_dtype(real, nil)
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("complex expects float32 or float64 components", 3)
  end
  local result_dtype = dtype_name(out_dtype or (real_dtype == "float64" and
    "complex128" or "complex64"))
  if result_dtype ~= "complex64" and result_dtype ~= "complex128" then
    error("complex out_dtype must be complex64 or complex128", 3)
  end
  local desc = graph:new_operation("Complex", name)
  desc:add_input(real)
  desc:add_input(imaginary)
  desc:set_type("T", real_dtype)
  desc:set_type("Tout", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.conj(graph, input, name)
  name = name or "conj"
  local value_dtype = input_dtype(input, nil)
  if value_dtype ~= "complex64" and value_dtype ~= "complex128" then
    error("conj expects a complex input", 3)
  end
  local desc = graph:new_operation("Conj", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.complex_abs(graph, input, name, out_dtype)
  name = name or "complex_abs"
  local value_dtype = input_dtype(input, nil)
  if value_dtype ~= "complex64" and value_dtype ~= "complex128" then
    error("complex_abs expects a complex input", 3)
  end
  local result_dtype = dtype_name(out_dtype or (value_dtype == "complex128" and
    "float64" or "float32"))
  local desc = graph:new_operation("ComplexAbs", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("Tout", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.real(graph, input, name, out_dtype)
  return complex_part(graph, "Real", input, name, out_dtype)
end

function Ops.imag(graph, input, name, out_dtype)
  return complex_part(graph, "Imag", input, name, out_dtype)
end

local function complex_transform(graph, op_type, input, name, dtype)
  local value_dtype = dtype_name(dtype or
    (type(input) == "table" and input.dtype) or "complex64")
  if value_dtype ~= "complex64" and value_dtype ~= "complex128" then
    error(op_type:lower() .. " expects complex64 or complex128", 3)
  end
  name = name or op_type:lower()
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("Tcomplex", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.fft(graph, input, name, dtype)
  return complex_transform(graph, "FFT", input, name, dtype)
end

function Ops.ifft(graph, input, name, dtype)
  return complex_transform(graph, "IFFT", input, name, dtype)
end

function Ops.fft2d(graph, input, name, dtype)
  return complex_transform(graph, "FFT2D", input, name, dtype)
end

function Ops.ifft2d(graph, input, name, dtype)
  return complex_transform(graph, "IFFT2D", input, name, dtype)
end

function Ops.fft3d(graph, input, name, dtype)
  return complex_transform(graph, "FFT3D", input, name, dtype)
end

function Ops.ifft3d(graph, input, name, dtype)
  return complex_transform(graph, "IFFT3D", input, name, dtype)
end

local function fft_length_table(length, label)
  if type(length) ~= "table" or #length == 0 then
    error(label .. " expects a non-empty fft_length table", 3)
  end
  for i, dimension in ipairs(length) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error(label .. " fft_length must contain positive integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  return length
end

function Ops.rfft(graph, input, fft_length, name, dtype)
  local real_dtype = input_dtype(input, nil)
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("rfft expects float32 or float64 input", 3)
  end
  if dtype ~= nil and dtype ~= "complex64" and dtype ~= "complex128" then
    error("rfft dtype must be complex64 or complex128", 3)
  end
  name = name or "rfft"
  local complex_dtype = dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  local length_op = constant(graph, fft_length_table(fft_length, "rfft"),
    name .. "/fft_length", "int32")
  local desc = graph:new_operation("RFFT", name)
  desc:add_input(input)
  desc:add_input(length_op)
  desc:set_type("Treal", real_dtype)
  desc:set_type("Tcomplex", complex_dtype)
  local output = desc:finish()
  output.dtype = complex_dtype
  return output
end

function Ops.irfft(graph, input, fft_length, name, dtype)
  local complex_dtype = input_dtype(input, nil)
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("irfft expects complex64 or complex128 input", 3)
  end
  if dtype ~= nil and dtype ~= "float32" and dtype ~= "float64" then
    error("irfft dtype must be float32 or float64", 3)
  end
  name = name or "irfft"
  local real_dtype = dtype or
    (complex_dtype == "complex128" and "float64" or "float32")
  local length_op = constant(graph, fft_length_table(fft_length, "irfft"),
    name .. "/fft_length", "int32")
  local desc = graph:new_operation("IRFFT", name)
  desc:add_input(input)
  desc:add_input(length_op)
  desc:set_type("Treal", real_dtype)
  desc:set_type("Tcomplex", complex_dtype)
  local output = desc:finish()
  output.dtype = real_dtype
  return output
end

function Ops.rfft2d(graph, input, fft_length, name, dtype)
  local real_dtype = input_dtype(input, nil)
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("rfft2d expects float32 or float64 input", 3)
  end
  if dtype ~= nil and dtype ~= "complex64" and dtype ~= "complex128" then
    error("rfft2d dtype must be complex64 or complex128", 3)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 2 then
    error("rfft2d expects a two-element fft_length", 3)
  end
  name = name or "rfft2d"
  local complex_dtype = dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  local length_op = constant(graph, fft_length_table(fft_length, "rfft2d"),
    name .. "/fft_length", "int32")
  local desc = graph:new_operation("RFFT2D", name)
  desc:add_input(input)
  desc:add_input(length_op)
  desc:set_type("Treal", real_dtype)
  desc:set_type("Tcomplex", complex_dtype)
  local output = desc:finish()
  output.dtype = complex_dtype
  return output
end

function Ops.irfft2d(graph, input, fft_length, name, dtype)
  local complex_dtype = input_dtype(input, nil)
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("irfft2d expects complex64 or complex128 input", 3)
  end
  if dtype ~= nil and dtype ~= "float32" and dtype ~= "float64" then
    error("irfft2d dtype must be float32 or float64", 3)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 2 then
    error("irfft2d expects a two-element fft_length", 3)
  end
  name = name or "irfft2d"
  local real_dtype = dtype or
    (complex_dtype == "complex128" and "float64" or "float32")
  local length_op = constant(graph, fft_length_table(fft_length, "irfft2d"),
    name .. "/fft_length", "int32")
  local desc = graph:new_operation("IRFFT2D", name)
  desc:add_input(input)
  desc:add_input(length_op)
  desc:set_type("Treal", real_dtype)
  desc:set_type("Tcomplex", complex_dtype)
  local output = desc:finish()
  output.dtype = real_dtype
  return output
end

local function fftnd_op(graph, op_type, input, fft_length, axes, name, dtype)
  local complex_dtype = input_dtype(input, nil)
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error(op_type:lower() .. " expects complex64 or complex128 input", 3)
  end
  if dtype ~= nil and dtype ~= complex_dtype then
    error(op_type:lower() .. " dtype must match input dtype", 3)
  end
  local lengths = fft_length_table(fft_length, op_type:lower())
  if type(axes) ~= "table" or #axes ~= #lengths then
    error(op_type:lower() .. " axes must match fft_length length", 3)
  end
  local shape = graph:shape(input)
  if shape == nil or #shape == 0 then
    error(op_type:lower() .. " expects a ranked input", 3)
  end
  name = name or op_type:lower()
  local rank = #shape
  local output = input
  local inverse = op_type == "IFFTND"
  for index, raw_axis in ipairs(axes) do
    if type(raw_axis) ~= "number" or raw_axis % 1 ~= 0 then
      error(op_type:lower() .. " axes must be integers (index " ..
        tostring(index) .. ")", 3)
    end
    local axis = raw_axis < 0 and raw_axis + rank or raw_axis
    if axis < 0 or axis >= rank then
      error(op_type:lower() .. " axis out of range (index " ..
        tostring(index) .. ")", 3)
    end
    if shape[axis + 1] > 0 and lengths[index] ~= shape[axis + 1] then
      error(op_type:lower() .. " fft_length must match input dimension", 3)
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
    if axis ~= rank - 1 then
      transformed = Ops.transpose(graph, output, perm,
        name .. "/perm_" .. index, complex_dtype)
    end
    transformed = inverse and
      Ops.ifft(graph, transformed, name .. "/ifft_" .. index, complex_dtype) or
      Ops.fft(graph, transformed, name .. "/fft_" .. index, complex_dtype)
    if axis ~= rank - 1 then
      output = Ops.transpose(graph, transformed, inverse_perm,
        name .. "/unperm_" .. index, complex_dtype)
    else
      output = transformed
    end
  end
  output.dtype = complex_dtype
  return output
end

function Ops.fftnd(graph, input, fft_length, axes, name, dtype)
  return fftnd_op(graph, "FFTND", input, fft_length, axes, name, dtype)
end

function Ops.ifftnd(graph, input, fft_length, axes, name, dtype)
  return fftnd_op(graph, "IFFTND", input, fft_length, axes, name, dtype)
end

function Ops.rfft3d(graph, input, fft_length, name, dtype)
  local real_dtype = input_dtype(input, nil)
  if real_dtype ~= "float32" and real_dtype ~= "float64" then
    error("rfft3d expects float32 or float64 input", 3)
  end
  if dtype ~= nil and dtype ~= "complex64" and dtype ~= "complex128" then
    error("rfft3d dtype must be complex64 or complex128", 3)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 3 then
    error("rfft3d expects a three-element fft_length", 3)
  end
  name = name or "rfft3d"
  local complex_dtype = dtype or
    (real_dtype == "float64" and "complex128" or "complex64")
  local length_op = constant(graph, fft_length_table(fft_length, "rfft3d"),
    name .. "/fft_length", "int32")
  local desc = graph:new_operation("RFFT3D", name)
  desc:add_input(input)
  desc:add_input(length_op)
  desc:set_type("Treal", real_dtype)
  desc:set_type("Tcomplex", complex_dtype)
  local output = desc:finish()
  output.dtype = complex_dtype
  return output
end

function Ops.irfft3d(graph, input, fft_length, name, dtype)
  local complex_dtype = input_dtype(input, nil)
  if complex_dtype ~= "complex64" and complex_dtype ~= "complex128" then
    error("irfft3d expects complex64 or complex128 input", 3)
  end
  if dtype ~= nil and dtype ~= "float32" and dtype ~= "float64" then
    error("irfft3d dtype must be float32 or float64", 3)
  end
  if type(fft_length) ~= "table" or #fft_length ~= 3 then
    error("irfft3d expects a three-element fft_length", 3)
  end
  name = name or "irfft3d"
  local real_dtype = dtype or
    (complex_dtype == "complex128" and "float64" or "float32")
  local length_op = constant(graph, fft_length_table(fft_length, "irfft3d"),
    name .. "/fft_length", "int32")
  local desc = graph:new_operation("IRFFT3D", name)
  desc:add_input(input)
  desc:add_input(length_op)
  desc:set_type("Treal", real_dtype)
  desc:set_type("Tcomplex", complex_dtype)
  local output = desc:finish()
  output.dtype = real_dtype
  return output
end

function Ops.identity(graph, input, name, dtype)
  return typed_unary(graph, "Identity", input, name, dtype)
end

function Ops.stop_gradient(graph, input, name, dtype)
  return typed_unary(graph, "StopGradient", input, name, dtype)
end

function Ops.tanh(graph, input, name, dtype)
  return unary(graph, "Tanh", input, name, dtype)
end

function Ops.sin(graph, input, name, dtype)
  return unary(graph, "Sin", input, name, dtype)
end

function Ops.cos(graph, input, name, dtype)
  return unary(graph, "Cos", input, name, dtype)
end

function Ops.tan(graph, input, name, dtype)
  return unary(graph, "Tan", input, name, dtype)
end

function Ops.acos(graph, input, name, dtype)
  return unary(graph, "Acos", input, name, dtype)
end

function Ops.asin(graph, input, name, dtype)
  return unary(graph, "Asin", input, name, dtype)
end

function Ops.atan(graph, input, name, dtype)
  return unary(graph, "Atan", input, name, dtype)
end

function Ops.sinh(graph, input, name, dtype)
  return unary(graph, "Sinh", input, name, dtype)
end

function Ops.cosh(graph, input, name, dtype)
  return unary(graph, "Cosh", input, name, dtype)
end

function Ops.asinh(graph, input, name, dtype)
  return unary(graph, "Asinh", input, name, dtype)
end

function Ops.acosh(graph, input, name, dtype)
  return unary(graph, "Acosh", input, name, dtype)
end

function Ops.atanh(graph, input, name, dtype)
  return unary(graph, "Atanh", input, name, dtype)
end

function Ops.log1p(graph, input, name, dtype)
  return unary(graph, "Log1p", input, name, dtype)
end

function Ops.expm1(graph, input, name, dtype)
  return unary(graph, "Expm1", input, name, dtype)
end

function Ops.exp(graph, input, name, dtype)
  return unary(graph, "Exp", input, name, dtype)
end

function Ops.log(graph, input, name, dtype)
  return unary(graph, "Log", input, name, dtype)
end

function Ops.abs(graph, input, name, dtype)
  return unary(graph, "Abs", input, name, dtype)
end

function Ops.softplus(graph, input, name, dtype)
  return unary(graph, "Softplus", input, name, dtype)
end

function Ops.sqrt(graph, input, name, dtype)
  return unary(graph, "Sqrt", input, name, dtype)
end

function Ops.erf(graph, input, name, dtype)
  return typed_unary(graph, "Erf", input, name, dtype)
end

function Ops.erfc(graph, input, name, dtype)
  return typed_unary(graph, "Erfc", input, name, dtype)
end

function Ops.lgamma(graph, input, name, dtype)
  return typed_unary(graph, "Lgamma", input, name, dtype)
end

function Ops.digamma(graph, input, name, dtype)
  return typed_unary(graph, "Digamma", input, name, dtype)
end

function Ops.erfinv(graph, input, name, dtype)
  return typed_unary(graph, "Erfinv", input, name, dtype)
end

function Ops.ndtri(graph, input, name, dtype)
  return typed_unary(graph, "Ndtri", input, name, dtype)
end

function Ops.atan2(graph, y, x, name, dtype)
  name = name or "atan2"
  local value_dtype = input_dtype(y, dtype)
  local desc = graph:new_operation("Atan2", name)
  desc:add_input(y)
  desc:add_input(x)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.rint(graph, input, name, dtype)
  return typed_unary(graph, "Rint", input, name, dtype)
end

function Ops.angle(graph, input, name, out_dtype)
  name = name or "angle"
  out_dtype = dtype_name(out_dtype or "float32")
  local value_dtype = input_dtype(input, nil)
  if value_dtype ~= "complex64" and value_dtype ~= "complex128" then
    error("angle expects complex64 or complex128 input", 3)
  end
  if out_dtype ~= "float32" and out_dtype ~= "float64" then
    error("angle out_dtype must be float32 or float64", 3)
  end
  local desc = graph:new_operation("Angle", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("Tout", out_dtype)
  local output = desc:finish()
  output.dtype = out_dtype
  return output
end

function Ops.bessel_i0(graph, input, name, dtype)
  return typed_unary(graph, "BesselI0", input, name, dtype)
end

function Ops.bessel_i1(graph, input, name, dtype)
  return typed_unary(graph, "BesselI1", input, name, dtype)
end

function Ops.bessel_j0(graph, input, name, dtype)
  return typed_unary(graph, "BesselJ0", input, name, dtype)
end

function Ops.bessel_y0(graph, input, name, dtype)
  return typed_unary(graph, "BesselY0", input, name, dtype)
end

function Ops.bessel_k0(graph, input, name, dtype)
  return typed_unary(graph, "BesselK0", input, name, dtype)
end

function Ops.bessel_j1(graph, input, name, dtype)
  return typed_unary(graph, "BesselJ1", input, name, dtype)
end

function Ops.bessel_y1(graph, input, name, dtype)
  return typed_unary(graph, "BesselY1", input, name, dtype)
end

function Ops.bessel_k1(graph, input, name, dtype)
  return typed_unary(graph, "BesselK1", input, name, dtype)
end

function Ops.bessel_i0e(graph, input, name, dtype)
  return typed_unary(graph, "BesselI0e", input, name, dtype)
end

function Ops.bessel_i1e(graph, input, name, dtype)
  return typed_unary(graph, "BesselI1e", input, name, dtype)
end

function Ops.bessel_k0e(graph, input, name, dtype)
  return typed_unary(graph, "BesselK0e", input, name, dtype)
end

function Ops.bessel_k1e(graph, input, name, dtype)
  return typed_unary(graph, "BesselK1e", input, name, dtype)
end

local function binary_special(graph, op_type, a, b, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.zeta(graph, a, b, name, dtype)
  return binary_special(graph, "Zeta", a, b, name, dtype)
end

function Ops.igamma(graph, a, b, name, dtype)
  return binary_special(graph, "Igamma", a, b, name, dtype)
end

function Ops.igammac(graph, a, b, name, dtype)
  return binary_special(graph, "Igammac", a, b, name, dtype)
end

function Ops.polygamma(graph, a, b, name, dtype)
  return binary_special(graph, "Polygamma", a, b, name, dtype)
end

function Ops.xlogy(graph, a, b, name, dtype)
  return binary_special(graph, "Xlogy", a, b, name, dtype)
end

function Ops.xdivy(graph, a, b, name, dtype)
  return binary_special(graph, "Xdivy", a, b, name, dtype)
end

function Ops.xlog1py(graph, a, b, name, dtype)
  return binary_special(graph, "Xlog1py", a, b, name, dtype)
end

function Ops.next_after(graph, a, b, name, dtype)
  return binary_special(graph, "NextAfter", a, b, name, dtype)
end

function Ops.floor_div(graph, a, b, name, dtype)
  return bitwise_binary(graph, "FloorDiv", a, b, name, dtype)
end

function Ops.truncate_div(graph, a, b, name, dtype)
  return bitwise_binary(graph, "TruncateDiv", a, b, name, dtype)
end

function Ops.truncate_mod(graph, a, b, name, dtype)
  return bitwise_binary(graph, "TruncateMod", a, b, name, dtype)
end

function Ops.floor_mod(graph, a, b, name, dtype)
  return binary_special(graph, "FloorMod", a, b, name, dtype)
end

function Ops.divide_no_nan(graph, a, b, name, dtype)
  return binary_special(graph, "DivNoNan", a, b, name, dtype)
end

function Ops.reciprocal_no_nan(graph, input, name, dtype)
  name = name or "reciprocal_no_nan"
  local value_dtype = input_dtype(input, dtype)
  local ones = Ops.ones_like(graph, input, name .. "/ones", value_dtype)
  return Ops.divide_no_nan(graph, ones, input, name, value_dtype)
end

function Ops.betainc(graph, a, b, x, name, dtype)
  name = name or "betainc"
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation("Betainc", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:add_input(x)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function bool_unary(graph, op_type, input, name)
  local output = unary(graph, op_type, input, name, input_dtype(input, nil))
  output.dtype = "bool"
  return output
end

function Ops.is_nan(graph, input, name)
  return bool_unary(graph, "IsNan", input, name)
end

function Ops.is_inf(graph, input, name)
  return bool_unary(graph, "IsInf", input, name)
end

function Ops.is_finite(graph, input, name)
  return bool_unary(graph, "IsFinite", input, name)
end

function Ops.floor(graph, input, name, dtype)
  return typed_unary(graph, "Floor", input, name, dtype)
end

function Ops.ceil(graph, input, name, dtype)
  return typed_unary(graph, "Ceil", input, name, dtype)
end

function Ops.round(graph, input, name, dtype)
  return typed_unary(graph, "Round", input, name, dtype)
end

function Ops.sign(graph, input, name, dtype)
  return typed_unary(graph, "Sign", input, name, dtype)
end

function Ops.rsqrt(graph, input, name, dtype)
  return typed_unary(graph, "Rsqrt", input, name, dtype)
end

function Ops.reciprocal(graph, input, name, dtype)
  return typed_unary(graph, "Reciprocal", input, name, dtype)
end

function Ops.softmax(graph, input, name, dtype)
  return unary(graph, "Softmax", input, name, dtype)
end

function Ops.log_softmax(graph, input, name, dtype)
  local value_dtype = input_dtype(input, dtype)
  local output = unary(graph, "LogSoftmax", input, name, value_dtype)
  output.dtype = value_dtype
  return output
end

function Ops.fill(graph, dims, value, name, dtype)
  if type(dims) ~= "table" then
    error("fill expects a dims table", 3)
  end
  for i, dimension in ipairs(dims) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("fill dimensions must be non-negative integers (dimension " ..
        tostring(i) .. ")", 3)
    end
  end
  name = name or "fill"
  local value_dtype = dtype_name(dtype)
  local dims_op = constant(graph, dims, name .. "/dims", "int32")
  local value_op = constant(graph, value, name .. "/value", value_dtype)
  local desc = graph:new_operation("Fill", name)
  desc:add_input(dims_op)
  desc:add_input(value_op)
  desc:set_type("T", value_dtype)
  desc:set_type("index_type", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.zeros(graph, shape, name, dtype)
  return Ops.fill(graph, shape, 0, name or "zeros", dtype)
end

function Ops.ones(graph, shape, name, dtype)
  return Ops.fill(graph, shape, 1, name or "ones", dtype)
end

local function random_tensor(graph, op_type, shape, name, dtype, seed)
  if type(shape) ~= "table" or #shape == 0 then
    error(op_type:lower() .. " expects a non-empty shape table", 3)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error(op_type:lower() ..
        " dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error(op_type:lower() .. " seed must be an integer", 3)
  end
  name = name or op_type:lower()
  local value_dtype = dtype_name(dtype or "float32")
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(shape_op)
  desc:set_type("T", "int32")
  desc:set_type("dtype", value_dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", 0)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.truncated_normal(graph, shape, name, dtype, seed)
  name = name or "truncated_normal"
  if type(shape) ~= "table" or #shape == 0 then
    error("truncated_normal expects a non-empty shape table", 3)
  end
  local value_dtype = dtype_name(dtype or "float32")
  local seed1, seed2 = 0, 0
  if type(seed) == "table" then seed1, seed2 = seed[1] or 0, seed[2] or 0 end
  local desc = graph:new_operation("TruncatedNormal", name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:set_type("T", "int32")
  desc:set_type("dtype", value_dtype)
  desc:set_int("seed", seed1)
  desc:set_int("seed2", seed2)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.parameterized_truncated_normal(graph, shape, means, stdevs,
    minvals, maxvals, name, dtype, seed)
  name = name or "parameterized_truncated_normal"
  if type(shape) ~= "table" or #shape == 0 then
    error("parameterized_truncated_normal expects a non-empty shape table", 3)
  end
  local value_dtype = dtype_name(dtype or "float32")
  local seed1, seed2 = 0, 0
  if type(seed) == "table" then seed1, seed2 = seed[1] or 0, seed[2] or 0 end
  local desc = graph:new_operation("ParameterizedTruncatedNormal", name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:add_input(means)
  desc:add_input(stdevs)
  desc:add_input(minvals)
  desc:add_input(maxvals)
  desc:set_type("T", "int32")
  desc:set_type("dtype", value_dtype)
  desc:set_int("seed", seed1)
  desc:set_int("seed2", seed2)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.random_uniform(graph, shape, name, dtype, seed)
  return random_tensor(graph, "RandomUniform", shape, name, dtype, seed)
end

function Ops.random_uniform_int(graph, shape, minval, maxval, name, dtype,
    seed)
  if type(shape) ~= "table" or #shape == 0 then
    error("random_uniform_int expects a non-empty shape table", 3)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("random_uniform_int dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("random_uniform_int seed must be an integer", 3)
  end
  local value_dtype = dtype_name(dtype or "int32")
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("random_uniform_int dtype must be int32 or int64", 3)
  end
  name = name or "random_uniform_int"
  local function bound(value, label)
    if type(value) == "table" and value.dtype ~= nil then return value end
    return constant(graph, value, name .. "/" .. label, value_dtype)
  end
  local desc = graph:new_operation("RandomUniformInt", name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:add_input(bound(minval, "minval"))
  desc:add_input(bound(maxval, "maxval"))
  desc:set_type("T", "int32")
  desc:set_type("Tout", value_dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", 0)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.stateless_random_uniform_int(graph, shape, seed, minval, maxval,
    name, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("stateless_random_uniform_int expects a non-empty shape table", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_random_uniform_int seed must contain two integers", 3)
  end
  for i, value in ipairs(seed) do
    if type(value) ~= "number" or value % 1 ~= 0 then
      error("stateless_random_uniform_int seed values must be integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  local value_dtype = dtype_name(dtype or "int32")
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("stateless_random_uniform_int dtype must be int32 or int64", 3)
  end
  name = name or "stateless_random_uniform_int"
  local function bound(value, label)
    if type(value) == "table" and value.dtype ~= nil then return value end
    return constant(graph, value, name .. "/" .. label, value_dtype)
  end
  local desc = graph:new_operation("StatelessRandomUniformInt", name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:add_input(constant(graph, seed, name .. "/seed", "int32"))
  desc:add_input(bound(minval, "minval"))
  desc:add_input(bound(maxval, "maxval"))
  desc:set_type("T", "int32")
  desc:set_type("Tseed", "int32")
  desc:set_type("dtype", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.random_normal(graph, shape, name, dtype, seed)
  return random_tensor(graph, "RandomStandardNormal", shape, name, dtype, seed)
end

local function stateless_random(graph, op_type, shape, seed, name, dtype,
    mean, stddev)
  if type(shape) ~= "table" or #shape == 0 then
    error(op_type:lower() .. " expects a non-empty shape table", 3)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error(op_type:lower() ..
        " dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error(op_type:lower() .. " seed must contain two integers", 3)
  end
  for i, value in ipairs(seed) do
    if type(value) ~= "number" or value % 1 ~= 0 then
      error(op_type:lower() .. " seed values must be integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  local value_dtype = dtype_name(dtype or "float32")
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error(op_type:lower() .. " dtype must be float32 or float64", 3)
  end
  name = name or op_type:lower()
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local seed_op = constant(graph, seed, name .. "/seed", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(shape_op)
  desc:add_input(seed_op)
  desc:set_type("dtype", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  if mean ~= nil or stddev ~= nil then
    mean = mean or 0
    stddev = stddev or 1
    if type(mean) ~= "number" or type(stddev) ~= "number" then
      error(op_type:lower() .. " mean and stddev must be numbers", 3)
    end
    if mean ~= 0 or stddev ~= 1 then
      local mean_op = constant(graph, mean, name .. "/mean", value_dtype)
      local stddev_op = constant(graph, stddev, name .. "/stddev", value_dtype)
      local tf = require("tensorflow")
      output = tf.add(graph, tf.mul(graph, output, stddev_op,
        name .. "/scaled", value_dtype), mean_op, name .. "/shifted",
        value_dtype)
    end
  end
  return output
end

function Ops.stateless_random_binomial(graph, shape, seed, counts, probs,
    name, dtype, out_dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("stateless_random_binomial expects a shape table", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_random_binomial seed must contain two integers", 3)
  end
  name = name or "stateless_random_binomial"
  local value_dtype = dtype_name(dtype or "float32")
  local result_dtype = dtype_name(out_dtype or "int32")
  local desc = graph:new_operation("StatelessRandomBinomial", name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:add_input(constant(graph, seed, name .. "/seed", "int32"))
  desc:add_input(counts)
  desc:add_input(probs)
  desc:set_type("S", "int32")
  desc:set_type("Tseed", "int32")
  desc:set_type("T", value_dtype)
  desc:set_type("dtype", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.stateless_truncated_normal(graph, shape, seed, name, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("stateless_truncated_normal expects a shape table", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_truncated_normal seed must contain two integers", 3)
  end
  name = name or "stateless_truncated_normal"
  local value_dtype = dtype_name(dtype or "float32")
  local desc = graph:new_operation("StatelessTruncatedNormal", name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:add_input(constant(graph, seed, name .. "/seed", "int32"))
  desc:set_type("Tseed", "int32")
  desc:set_type("dtype", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.stateless_random_get_key_counter(graph, seed, name, seed_dtype)
  name = name or "stateless_random_get_key_counter"
  local value_dtype = dtype_name(seed_dtype or input_dtype(seed, nil))
  local desc = graph:new_operation("StatelessRandomGetKeyCounter", name)
  desc:add_input(seed)
  desc:set_type("Tseed", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "uint64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "uint64" },
  }
end

function Ops.stateless_random_get_key_counter_alg(graph, seed, name,
    seed_dtype)
  name = name or "stateless_random_get_key_counter_alg"
  local value_dtype = dtype_name(seed_dtype or input_dtype(seed, nil))
  local desc = graph:new_operation("StatelessRandomGetKeyCounterAlg", name)
  desc:add_input(seed)
  desc:set_type("Tseed", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "uint64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "uint64" },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int32" },
  }
end

function Ops.stateless_random_get_alg(graph, name)
  name = name or "stateless_random_get_alg"
  local desc = graph:new_operation("StatelessRandomGetAlg", name)
  local output = desc:finish()
  output.dtype = "int32"
  return output
end

local function stateless_seed_tensor(graph, value, name, suffix, dtype)
  if type(value) == "table" and value.dtype ~= nil then return value end
  if type(value) == "table" then
    return constant(graph, value, name .. "/" .. suffix, dtype)
  end
  return constant(graph, { value }, name .. "/" .. suffix, dtype)
end

local function stateless_random_v2_op(graph, op_type, shape, key, counter, alg,
    name, dtype, alpha)
  if type(shape) ~= "table" or #shape == 0 then
    error(op_type:lower() .. " expects a non-empty shape table", 3)
  end
  name = name or op_type:lower()
  local value_dtype = dtype_name(dtype or "float32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(constant(graph, shape, name .. "/shape", "int32"))
  desc:add_input(stateless_seed_tensor(graph, key, name, "key", "uint64"))
  desc:add_input(stateless_seed_tensor(graph, counter, name, "counter",
    "uint64"))
  desc:add_input(type(alg) == "table" and alg.dtype ~= nil and alg or
    constant(graph, alg or 1, name .. "/alg", "int32"))
  local output
  if alpha ~= nil then
    local alpha_dtype = input_dtype(alpha, value_dtype)
    if alpha_dtype ~= "float32" and alpha_dtype ~= "float64" and
        alpha_dtype ~= "float16" then
      error("stateless_random_gamma_v3 alpha dtype must be float", 3)
    end
    desc:add_input(alpha)
    desc:set_type("dtype", alpha_dtype)
    desc:set_type("shape_dtype", "int32")
    output = desc:finish()
    output.dtype = alpha_dtype
  else
    desc:set_type("dtype", value_dtype)
    desc:set_type("Tshape", "int32")
    output = desc:finish()
    output.dtype = value_dtype
  end
  return output
end

function Ops.stateless_random_uniform_v2(graph, shape, key, counter, alg, name,
    dtype)
  return stateless_random_v2_op(graph, "StatelessRandomUniformV2", shape, key,
    counter, alg, name, dtype)
end

function Ops.stateless_random_normal_v2(graph, shape, key, counter, alg, name,
    dtype)
  return stateless_random_v2_op(graph, "StatelessRandomNormalV2", shape, key,
    counter, alg, name, dtype)
end

function Ops.stateless_random_truncated_normal_v2(graph, shape, key, counter,
    alg, name, dtype)
  return stateless_random_v2_op(graph, "StatelessTruncatedNormalV2",
    shape, key, counter, alg, name, dtype)
end

function Ops.stateless_random_uniform_full_int_v2(graph, shape, key, counter,
    alg, name, dtype)
  local value_dtype = dtype_name(dtype or "uint64")
  if value_dtype ~= "int32" and value_dtype ~= "int64" and
      value_dtype ~= "uint32" and value_dtype ~= "uint64" then
    error("stateless_random_uniform_full_int_v2 dtype must be integer", 3)
  end
  return stateless_random_v2_op(graph, "StatelessRandomUniformFullIntV2",
    shape, key, counter, alg, name, value_dtype)
end

function Ops.stateless_random_gamma_v3(graph, shape, key, counter, alg, alpha,
    name, dtype)
  local alpha_dtype = input_dtype(alpha, dtype or "float32")
  return stateless_random_v2_op(graph, "StatelessRandomGammaV3", shape, key,
    counter, alg, name, alpha_dtype, alpha)
end

function Ops.stateless_shuffle(graph, value, key, counter, name, alg)
  name = name or "stateless_shuffle"
  local value_dtype = input_dtype(value, nil)
  local desc = graph:new_operation("StatelessShuffle", name)
  desc:add_input(value)
  desc:add_input(constant(graph, { key or 0 }, name .. "/key", "uint64"))
  desc:add_input(constant(graph, { counter or 0 }, name .. "/counter", "uint64"))
  desc:add_input(constant(graph, alg or 1, name .. "/alg", "int32"))
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.stateless_uniform(graph, shape, seed, name, dtype)
  return stateless_random(graph, "StatelessRandomUniform", shape, seed, name,
    dtype)
end

function Ops.stateless_normal(graph, shape, seed, name, dtype, mean, stddev)
  return stateless_random(graph, "StatelessRandomNormal", shape, seed, name,
    dtype, mean, stddev)
end

function Ops.random_gamma_grad(graph, alpha, sample, name, dtype)
  name = name or "random_gamma_grad"
  local alpha_dtype = input_dtype(alpha, dtype or "float32")
  local sample_dtype = input_dtype(sample, alpha_dtype)
  if alpha_dtype ~= "float32" and alpha_dtype ~= "float64" then
    error("random_gamma_grad alpha must be float32 or float64", 3)
  end
  if sample_dtype ~= alpha_dtype then
    error("random_gamma_grad sample dtype must match alpha", 3)
  end
  local desc = graph:new_operation("RandomGammaGrad", name)
  desc:add_input(alpha)
  desc:add_input(sample)
  desc:set_type("T", alpha_dtype)
  local output = desc:finish()
  output.dtype = alpha_dtype
  return output
end

function Ops.stateless_multinomial(graph, logits, num_samples, seed, name,
    output_dtype)
  name = name or "stateless_multinomial"
  local logits_dtype = input_dtype(logits, nil)
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_multinomial seed must contain two integers", 3)
  end
  local result_dtype = dtype_name(output_dtype or "int64")
  if result_dtype ~= "int32" and result_dtype ~= "int64" then
    error("stateless_multinomial output_dtype must be int32 or int64", 3)
  end
  local desc = graph:new_operation("StatelessMultinomial", name)
  desc:add_input(logits)
  desc:add_input(constant(graph, num_samples, name .. "/num_samples",
    "int32"))
  desc:add_input(constant(graph, seed, name .. "/seed", "int32"))
  desc:set_type("T", logits_dtype)
  desc:set_type("Tseed", "int32")
  desc:set_type("output_dtype", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.stateless_random_uniform_full_int(graph, shape, seed, name, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("stateless_random_uniform_full_int expects a non-empty shape", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_random_uniform_full_int seed must contain two integers", 3)
  end
  local value_dtype = dtype_name(dtype or "uint32")
  if value_dtype ~= "uint32" and value_dtype ~= "uint64" and
      value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("stateless_random_uniform_full_int dtype is unsupported", 3)
  end
  name = name or "stateless_random_uniform_full_int"
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local seed_op = constant(graph, seed, name .. "/seed", "int32")
  local desc = graph:new_operation("StatelessRandomUniformFullInt", name)
  desc:add_input(shape_op)
  desc:add_input(seed_op)
  desc:set_type("dtype", value_dtype)
  desc:set_type("T", "int32")
  desc:set_type("Tseed", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.stateless_random_gamma(graph, shape, seed, alpha, name, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("stateless_random_gamma expects a non-empty shape", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_random_gamma seed must contain two integers", 3)
  end
  local alpha_dtype = input_dtype(alpha, nil)
  if alpha_dtype ~= "float32" and alpha_dtype ~= "float64" then
    error("stateless_random_gamma alpha must be float32 or float64", 3)
  end
  local value_dtype = dtype_name(dtype or alpha_dtype)
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("stateless_random_gamma dtype must be float32 or float64", 3)
  end
  name = name or "stateless_random_gamma"
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local seed_op = constant(graph, seed, name .. "/seed", "int32")
  local desc = graph:new_operation("StatelessRandomGammaV2", name)
  desc:add_input(shape_op)
  desc:add_input(seed_op)
  desc:add_input(alpha)
  desc:set_type("dtype", value_dtype)
  desc:set_type("Tseed", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.stateless_random_poisson(graph, shape, seed, lam, name, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("stateless_random_poisson expects a non-empty shape", 3)
  end
  if type(seed) ~= "table" or #seed ~= 2 then
    error("stateless_random_poisson seed must contain two integers", 3)
  end
  local lam_dtype = input_dtype(lam, nil)
  if lam_dtype ~= "float32" and lam_dtype ~= "float64" then
    error("stateless_random_poisson lam must be float32 or float64", 3)
  end
  local value_dtype = dtype_name(dtype or "int32")
  if value_dtype ~= "int32" and value_dtype ~= "int64" and
      value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("stateless_random_poisson dtype is unsupported", 3)
  end
  name = name or "stateless_random_poisson"
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local seed_op = constant(graph, seed, name .. "/seed", "int32")
  local desc = graph:new_operation("StatelessRandomPoisson", name)
  desc:add_input(shape_op)
  desc:add_input(seed_op)
  desc:add_input(lam)
  desc:set_type("Rtype", lam_dtype)
  desc:set_type("dtype", value_dtype)
  desc:set_type("T", "int32")
  desc:set_type("Tseed", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function cumulative(graph, op_type, input, axis, name, dtype, exclusive,
    reverse)
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error(op_type:lower() .. " expects an integer axis", 3)
  end
  name = name or op_type:lower()
  local value_dtype = input_dtype(input, dtype)
  local axis_op = constant(graph, axis, name .. "/axis", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", "int32")
  desc:set_bool("exclusive", exclusive == true)
  desc:set_bool("reverse", reverse == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.cumsum(graph, input, axis, name, dtype, exclusive, reverse)
  return cumulative(graph, "Cumsum", input, axis, name, dtype, exclusive,
    reverse)
end

function Ops.cumprod(graph, input, axis, name, dtype, exclusive, reverse)
  return cumulative(graph, "Cumprod", input, axis, name, dtype, exclusive,
    reverse)
end

function Ops.cumulative_logsumexp(graph, input, axis, name, dtype, exclusive,
    reverse)
  return cumulative(graph, "CumulativeLogsumexp", input, axis, name, dtype,
    exclusive, reverse)
end

function Ops.random_shuffle(graph, input, name, seed)
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error("random_shuffle seed must be an integer", 3)
  end
  name = name or "random_shuffle"
  local value_dtype = input_dtype(input, nil)
  local desc = graph:new_operation("RandomShuffle", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", 0)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function random_distribution(graph, op_type, shape, parameter, name,
    output_dtype, seed)
  if type(shape) ~= "table" or #shape == 0 then
    error(op_type:lower() .. " expects a non-empty shape table", 3)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error(op_type:lower() ..
        " dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  if seed ~= nil and (type(seed) ~= "number" or seed % 1 ~= 0) then
    error(op_type:lower() .. " seed must be an integer", 3)
  end
  name = name or op_type:lower()
  local parameter_dtype = input_dtype(parameter, nil)
  local value_dtype = dtype_name(output_dtype or
    (op_type == "RandomPoissonV2" and "int32" or "float32"))
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local parameter_op = constant(graph, parameter, name .. "/parameter",
    parameter_dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(shape_op)
  desc:add_input(parameter_op)
  desc:set_type("S", "int32")
  desc:set_type(op_type == "RandomPoissonV2" and "R" or "T",
    parameter_dtype)
  desc:set_type("dtype", value_dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", 0)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.random_poisson(graph, shape, rate, name, dtype, seed)
  return random_distribution(graph, "RandomPoissonV2", shape, rate, name,
    dtype or "int32", seed)
end

function Ops.random_gamma(graph, shape, alpha, name, dtype, seed)
  return random_distribution(graph, "RandomGamma", shape, alpha, name,
    dtype or "float32", seed)
end

function Ops.range(graph, start, limit, delta, name, dtype)
  name = name or "range"
  local value_dtype = dtype_name(dtype)
  local start_op = constant(graph, start, name .. "/start", value_dtype)
  local limit_op = constant(graph, limit, name .. "/limit", value_dtype)
  local delta_op = constant(graph, delta, name .. "/delta", value_dtype)
  local desc = graph:new_operation("Range", name)
  desc:add_input(start_op)
  desc:add_input(limit_op)
  desc:add_input(delta_op)
  desc:set_type("Tidx", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.linspace(graph, start, stop, num, name, dtype)
  local value_dtype = dtype_name(dtype)
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("linspace dtype must be float32 or float64", 3)
  end
  if type(num) ~= "number" or num % 1 ~= 0 or num < 1 then
    error("linspace num must be a positive integer", 3)
  end
  name = name or "linspace"
  local start_op = constant(graph, start, name .. "/start", value_dtype)
  local stop_op = constant(graph, stop, name .. "/stop", value_dtype)
  local num_op = constant(graph, num, name .. "/num", "int32")
  local desc = graph:new_operation("LinSpace", name)
  desc:add_input(start_op)
  desc:add_input(stop_op)
  desc:add_input(num_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.batch_matmul(graph, a, b, name, dtype, options)
  options = options or {}
  name = name or "batch_matmul"
  local adj_x = options.adj_x
  if adj_x == nil then adj_x = options.transpose_a end
  local adj_y = options.adj_y
  if adj_y == nil then adj_y = options.transpose_b end
  if adj_x ~= nil and type(adj_x) ~= "boolean" then
    error("batch_matmul adj_x must be a boolean", 3)
  end
  if adj_y ~= nil and type(adj_y) ~= "boolean" then
    error("batch_matmul adj_y must be a boolean", 3)
  end
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation("BatchMatMulV2", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  desc:set_bool("adj_x", adj_x == true)
  desc:set_bool("adj_y", adj_y == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.einsum(graph, equation, inputs, name, dtype)
  if type(equation) ~= "string" or equation == "" then
    error("einsum expects a non-empty equation", 3)
  end
  if type(inputs) ~= "table" or #inputs == 0 then
    error("einsum expects a non-empty input list", 3)
  end
  name = name or "einsum"
  local value_dtype = input_dtype(inputs[1], dtype)
  local desc = graph:new_operation("Einsum", name)
  desc:add_inputs(inputs)
  desc:set_string("equation", equation)
  desc:set_int("N", #inputs)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.shape(graph, input, name, dtype)
  local desc = graph:new_operation("Shape", name)
  desc:add_input(input)
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("out_type", "int32")
  return desc:finish()
end

function Ops.div(graph, a, b, name, dtype)
  local desc = graph:new_operation("RealDiv", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", dtype_name(dtype))
  return desc:finish()
end

function Ops.maximum(graph, a, b, name, dtype)
  local desc = graph:new_operation("Maximum", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", dtype or "float32")
  return desc:finish()
end

function Ops.minimum(graph, a, b, name, dtype)
  local desc = graph:new_operation("Minimum", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", dtype or "float32")
  return desc:finish()
end

function Ops.clip_by_value(graph, input, minimum, maximum, name, dtype)
  local prefix = name or "clip_by_value"
  dtype = dtype_name(dtype)
  local desc = graph:new_operation("ClipByValue", prefix)
  desc:add_input(input)
  desc:add_input(constant(graph, minimum, prefix .. "/minimum", dtype))
  desc:add_input(constant(graph, maximum, prefix .. "/maximum", dtype))
  desc:set_type("T", dtype)
  return desc:finish()
end

function Ops.cast(graph, input, src_dtype, dst_dtype, name)
  local desc = graph:new_operation("Cast", name)
  desc:add_input(input)
  desc:set_type("SrcT", dtype_name(src_dtype))
  desc:set_type("DstT", dtype_name(dst_dtype))
  return desc:finish()
end

function Ops.concat(graph, inputs, axis, name, dtype)
  if type(inputs) ~= "table" or #inputs < 2 then
    error("concat expects at least two inputs", 3)
  end
  local desc = graph:new_operation("ConcatV2", name)
  desc:add_inputs(inputs)
  desc:add_input(constant(graph, axis or 0, name .. "/axis", "int32"))
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("Tidx", "int32")
  desc:set_int("N", #inputs)
  return desc:finish()
end

function Ops.split(graph, input, num_or_size_splits, axis, name, dtype)
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("split expects an integer axis", 3)
  end
  name = name or "split"
  local value_dtype = input_dtype(input, dtype)
  local desc
  local count
  if type(num_or_size_splits) == "number" then
    if num_or_size_splits % 1 ~= 0 or num_or_size_splits < 1 then
      error("split expects a positive integer split count", 3)
    end
    count = num_or_size_splits
    local axis_op = constant(graph, axis, name .. "/axis", "int32")
    desc = graph:new_operation("Split", name)
    desc:add_input(axis_op)
    desc:add_input(input)
    desc:set_type("T", value_dtype)
    desc:set_int("num_split", count)
  elseif type(num_or_size_splits) == "table" then
    if #num_or_size_splits == 0 then
      error("split expects a non-empty size table", 3)
    end
    for _, size in ipairs(num_or_size_splits) do
      if type(size) ~= "number" or size % 1 ~= 0 or size < 0 then
        error("split sizes must be non-negative integers", 3)
      end
    end
    count = #num_or_size_splits
    local sizes = constant(graph, num_or_size_splits,
      name .. "/sizes", "int64")
    local axis_op = constant(graph, axis, name .. "/axis", "int32")
    desc = graph:new_operation("SplitV", name)
    desc:add_input(input)
    desc:add_input(sizes)
    desc:add_input(axis_op)
    desc:set_type("T", value_dtype)
    desc:set_type("Tlen", "int64")
    desc:set_int("num_split", count)
  else
    error("split expects a split count or size table", 3)
  end
  local result = desc:finish()
  local outputs = {}
  for i = 1, count do
    outputs[i] = {
      oper = result.oper,
      index = i - 1,
      name = name .. ":" .. (i - 1),
      dtype = value_dtype,
    }
  end
  return outputs
end

function Ops.pad(graph, input, paddings, mode, name, dtype)
  if type(paddings) ~= "table" or #paddings == 0 then
    error("pad expects a non-empty paddings table", 3)
  end
  for _, row in ipairs(paddings) do
    if type(row) ~= "table" or #row ~= 2 then
      error("pad paddings must be pairs of integers", 3)
    end
    for _, amount in ipairs(row) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error("pad amounts must be non-negative integers", 3)
      end
    end
  end
  mode = string.upper(mode or "CONSTANT")
  if mode ~= "CONSTANT" and mode ~= "REFLECT" and mode ~= "SYMMETRIC" then
    error("pad mode must be CONSTANT, REFLECT, or SYMMETRIC", 3)
  end
  name = name or "pad"
  local value_dtype = input_dtype(input, dtype)
  local padding_op = constant(graph, paddings, name .. "/paddings", "int32")
  local desc
  if mode == "CONSTANT" then
    desc = graph:new_operation("Pad", name)
  else
    desc = graph:new_operation("MirrorPad", name)
    desc:set_string("mode", mode)
  end
  desc:add_input(input)
  desc:add_input(padding_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tpaddings", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function validate_paddings(paddings, label)
  if type(paddings) ~= "table" or #paddings == 0 then
    error(label .. " expects a non-empty paddings table", 3)
  end
  for _, row in ipairs(paddings) do
    if type(row) ~= "table" or #row ~= 2 then
      error(label .. " paddings must be pairs of integers", 3)
    end
    for _, amount in ipairs(row) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error(label .. " paddings must be non-negative integers", 3)
      end
    end
  end
end

function Ops.pad_constant(graph, input, paddings, constant_value, name, dtype)
  validate_paddings(paddings, "pad_constant")
  name = name or "pad_constant"
  local value_dtype = input_dtype(input, dtype)
  local padding_op = constant(graph, paddings, name .. "/paddings", "int32")
  local value_op = constant_value
  if type(constant_value) ~= "table" or constant_value.dtype == nil then
    value_op = constant(graph, constant_value, name .. "/value", value_dtype)
  end
  local desc = graph:new_operation("PadV2", name)
  desc:add_input(input)
  desc:add_input(padding_op)
  desc:add_input(value_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tpaddings", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.dynamic_partition(graph, data, partitions, num_partitions, name,
    dtype)
  name = name or "dynamic_partition"
  if type(num_partitions) ~= "number" or num_partitions % 1 ~= 0 or
      num_partitions < 1 then
    error("dynamic_partition num_partitions must be positive", 3)
  end
  local value_dtype = input_dtype(data, dtype)
  local desc = graph:new_operation("DynamicPartition", name)
  desc:add_input(data)
  desc:add_input(partitions)
  desc:set_type("T", value_dtype)
  desc:set_int("num_partitions", num_partitions)
  local result = desc:finish()
  local outputs = {}
  for index = 0, num_partitions - 1 do
    outputs[#outputs + 1] = {
      oper = result.oper, index = index, name = name .. ":" .. index,
      dtype = value_dtype,
    }
  end
  return outputs
end

function Ops.dynamic_stitch(graph, indices, data, name, dtype)
  if type(indices) ~= "table" or type(data) ~= "table" or
      #indices ~= #data or #indices == 0 then
    error("dynamic_stitch expects matching non-empty index/data lists", 3)
  end
  name = name or "dynamic_stitch"
  local value_dtype = input_dtype(data[1], dtype)
  local desc = graph:new_operation("DynamicStitch", name)
  desc:add_inputs(indices)
  desc:add_inputs(data)
  desc:set_type("T", value_dtype)
  desc:set_int("N", #indices)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.parallel_concat(graph, values, shape, name, dtype)
  if type(values) ~= "table" or #values == 0 then
    error("parallel_concat expects a non-empty value list", 3)
  end
  if type(shape) ~= "table" then
    error("parallel_concat shape must be a table", 3)
  end
  name = name or "parallel_concat"
  local value_dtype = input_dtype(values[1], dtype)
  local output = Ops.concat(graph, values, 0, name, value_dtype)
  output.dtype = value_dtype
  return output
end

function Ops.fingerprint(graph, data, method, name)
  name = name or "fingerprint"
  local value_dtype = input_dtype(data, nil)
  local desc = graph:new_operation("Fingerprint", name)
  desc:add_input(data)
  desc:add_input(constant(graph, method or "farmhash64", name .. "/method",
    "string"))
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = "uint8"
  return output
end

local function special_unary(graph, op_type, input, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(input, dtype or "float32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function dilation2d_op(graph, op_type, net, filter, out_backprop,
    strides, rates, padding, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(net, dtype)
  if input_dtype(filter, value_dtype) ~= value_dtype then
    error(op_type:lower() .. " filter dtype must match input", 3)
  end
  if out_backprop ~= nil and input_dtype(out_backprop, value_dtype) ~=
      value_dtype then
    error(op_type:lower() .. " out_backprop dtype must match input", 3)
  end
  local desc = graph:new_operation(op_type, name)
  desc:add_input(net)
  desc:add_input(filter)
  if out_backprop ~= nil then desc:add_input(out_backprop) end
  desc:set_type("T", value_dtype)
  desc:set_int_list("strides", strides or { 1, 1, 1, 1 })
  desc:set_int_list("rates", rates or { 1, 1, 1, 1 })
  desc:set_string("padding", string.upper(padding or "VALID"))
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.dilation2d(graph, input, filter, strides, rates, padding, name,
    dtype)
  return dilation2d_op(graph, "Dilation2D", input, filter, nil, strides,
    rates, padding, name, dtype)
end

function Ops.dilation2d_backprop_input(graph, input, filter, out_backprop,
    strides, rates, padding, name, dtype)
  return dilation2d_op(graph, "Dilation2DBackpropInput", input, filter,
    out_backprop, strides, rates, padding, name, dtype)
end

function Ops.dilation2d_backprop_filter(graph, input, filter, out_backprop,
    strides, rates, padding, name, dtype)
  return dilation2d_op(graph, "Dilation2DBackpropFilter", input, filter,
    out_backprop, strides, rates, padding, name, dtype)
end

function Ops.accumulate_n_v2(graph, inputs, shape, name, dtype)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("accumulate_n_v2 expects a non-empty input list", 3)
  end
  if type(shape) ~= "table" then
    error("accumulate_n_v2 shape must be a table", 3)
  end
  name = name or "accumulate_n_v2"
  local value_dtype = input_dtype(inputs[1], dtype)
  local desc = graph:new_operation("AccumulateNV2", name)
  desc:add_inputs(inputs)
  desc:set_type("T", value_dtype)
  desc:set_int("N", #inputs)
  desc:set_shape("shape", shape)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.mfcc(graph, spectrogram, sample_rate, name, options)
  options = options or {}
  if input_dtype(spectrogram, nil) ~= "float32" then
    error("mfcc expects a float32 spectrogram", 3)
  end
  name = name or "mfcc"
  local rate_op = sample_rate
  if type(sample_rate) ~= "table" or sample_rate.dtype == nil then
    rate_op = constant(graph, sample_rate, name .. "/sample_rate", "int32")
  end
  local desc = graph:new_operation("Mfcc", name)
  desc:add_input(spectrogram)
  desc:add_input(rate_op)
  desc:set_float("upper_frequency_limit", options.upper_frequency_limit or 4000)
  desc:set_float("lower_frequency_limit", options.lower_frequency_limit or 20)
  desc:set_int("filterbank_channel_count",
    options.filterbank_channel_count or 40)
  desc:set_int("dct_coefficient_count", options.dct_coefficient_count or 13)
  local output = desc:finish()
  output.dtype = "float32"
  return output
end

function Ops.data_format_dim_map(graph, input, src_format, dst_format, name,
    dtype)
  name = name or "data_format_dim_map"
  local value_dtype = input_dtype(input, dtype or "int32")
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("data_format_dim_map dtype must be int32 or int64", 3)
  end
  local desc = graph:new_operation("DataFormatDimMap", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_string("src_format", src_format or "NHWC")
  desc:set_string("dst_format", dst_format or "NCHW")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.data_format_vec_permute(graph, input, src_format, dst_format, name,
    dtype)
  name = name or "data_format_vec_permute"
  local value_dtype = input_dtype(input, dtype or "int32")
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("data_format_vec_permute dtype must be int32 or int64", 3)
  end
  local desc = graph:new_operation("DataFormatVecPermute", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_string("src_format", src_format or "NHWC")
  desc:set_string("dst_format", dst_format or "NCHW")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.euclidean_norm(graph, input, axes, name, dtype, keep_dims,
    indices_dtype)
  name = name or "euclidean_norm"
  local value_dtype = input_dtype(input, dtype)
  local index_dtype = dtype_name(indices_dtype or "int32")
  local axes_op = axes
  if type(axes) ~= "table" or axes.dtype == nil then
    axes_op = constant(graph, axes or {}, name .. "/axes", index_dtype)
  end
  local desc = graph:new_operation("EuclideanNorm", name)
  desc:add_input(input)
  desc:add_input(axes_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", index_dtype)
  desc:set_bool("keep_dims", keep_dims == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.tile_grad(graph, input, multiples, name, dtype)
  name = name or "tile_grad"
  local value_dtype = input_dtype(input, dtype)
  local shape = graph:shape(input)
  if shape == nil or #shape == 0 then
    error("tile_grad expects a static ranked input", 3)
  end
  local rank = #shape
  local factors = {}
  if type(multiples) == "number" then
    for dimension = 1, rank do factors[dimension] = multiples end
  elseif type(multiples) == "table" then
    if #multiples ~= rank then
      error("tile_grad multiples length must match rank", 3)
    end
    for dimension = 1, rank do factors[dimension] = multiples[dimension] end
  else
    error("tile_grad expects a table or number multiples", 3)
  end
  local reshape_shape, reduce_axes = {}, {}
  for dimension = 1, rank do
    local factor = factors[dimension]
    if type(factor) ~= "number" or factor % 1 ~= 0 or factor < 1 then
      error("tile_grad multiples must be positive integers", 3)
    end
    local size = shape[dimension]
    if size < 0 or size % factor ~= 0 then
      error("tile_grad input dimensions must divide multiples", 3)
    end
    reshape_shape[#reshape_shape + 1] = factor
    reshape_shape[#reshape_shape + 1] = size / factor
    reduce_axes[#reduce_axes + 1] = (dimension - 1) * 2
  end
  local reshaped = Ops.reshape(graph, input, reshape_shape,
    name .. "/reshape", value_dtype)
  return Ops.reduce_sum(graph, reshaped, reduce_axes, name, value_dtype, false)
end

function Ops.check_numerics_v2(graph, input, message, name, dtype)
  name = name or "check_numerics_v2"
  local value_dtype = input_dtype(input, dtype or "float32")
  local desc = graph:new_operation("CheckNumericsV2", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_string("message", message or "check numerics v2")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.quantize_and_dequantize_v2(graph, input, input_min, input_max,
    name, dtype, options)
  options = options or {}
  name = name or "quantize_and_dequantize_v2"
  local value_dtype = input_dtype(input, dtype or "float32")
  local round_mode = string.upper(options.round_mode or "HALF_TO_EVEN")
  if round_mode ~= "HALF_TO_EVEN" and round_mode ~= "HALF_UP" then
    error("quantize_and_dequantize_v2 invalid round_mode", 3)
  end
  local desc = graph:new_operation("QuantizeAndDequantizeV2", name)
  desc:add_input(input)
  desc:add_input(input_min)
  desc:add_input(input_max)
  desc:set_type("T", value_dtype)
  desc:set_bool("signed_input", options.signed_input ~= false)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("range_given", options.range_given == true)
  desc:set_string("round_mode", round_mode)
  desc:set_bool("narrow_range", options.narrow_range == true)
  desc:set_int("axis", options.axis or -1)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.quantize_and_dequantize_v3(graph, input, input_min, input_max,
    num_bits, name, dtype, options)
  options = options or {}
  name = name or "quantize_and_dequantize_v3"
  local value_dtype = input_dtype(input, dtype or "float32")
  local bits_op = num_bits
  if type(num_bits) ~= "table" or num_bits.dtype == nil then
    bits_op = constant(graph, num_bits or 8, name .. "/num_bits", "int32")
  end
  local desc = graph:new_operation("QuantizeAndDequantizeV3", name)
  desc:add_input(input)
  desc:add_input(input_min)
  desc:add_input(input_max)
  desc:add_input(bits_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("signed_input", options.signed_input ~= false)
  desc:set_bool("range_given", options.range_given ~= false)
  desc:set_bool("narrow_range", options.narrow_range == true)
  desc:set_int("axis", options.axis or -1)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.fake_quant_with_min_max_args_gradient(graph, gradients, inputs,
    name, options)
  options = options or {}
  name = name or "fake_quant_with_min_max_args_gradient"
  if input_dtype(gradients, nil) ~= "float32" or
      input_dtype(inputs, nil) ~= "float32" then
    error("fake_quant_with_min_max_args_gradient expects float32", 3)
  end
  local desc = graph:new_operation("FakeQuantWithMinMaxArgsGradient", name)
  desc:add_input(gradients)
  desc:add_input(inputs)
  desc:set_float("min", options.min or -6)
  desc:set_float("max", options.max or 6)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("narrow_range", options.narrow_range == true)
  local output = desc:finish()
  output.dtype = "float32"
  return output
end

local function fake_quant_grad_vars(graph, op_type, gradients, inputs, min,
    max, name, options)
  options = options or {}
  name = name or op_type:lower()
  for label, value in pairs({ gradients = gradients, inputs = inputs,
      min = min, max = max }) do
    if input_dtype(value, nil) ~= "float32" then
      error(op_type:lower() .. " " .. label .. " must be float32", 3)
    end
  end
  local desc = graph:new_operation(op_type, name)
  desc:add_input(gradients)
  desc:add_input(inputs)
  desc:add_input(min)
  desc:add_input(max)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("narrow_range", options.narrow_range == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "float32" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "float32" },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "float32" },
  }
end

function Ops.fake_quant_with_min_max_vars_gradient(graph, gradients, inputs,
    min, max, name, options)
  return fake_quant_grad_vars(graph, "FakeQuantWithMinMaxVarsGradient",
    gradients, inputs, min, max, name, options)
end

function Ops.fake_quant_with_min_max_vars_per_channel_gradient(graph, gradients,
    inputs, min, max, name, options)
  return fake_quant_grad_vars(graph,
    "FakeQuantWithMinMaxVarsPerChannelGradient", gradients, inputs, min, max,
    name, options)
end

function Ops.quantize_and_dequantize_v4(graph, input, input_min, input_max,
    name, dtype, options)
  options = options or {}
  name = name or "quantize_and_dequantize_v4"
  local value_dtype = input_dtype(input, dtype or "float32")
  local round_mode = string.upper(options.round_mode or "HALF_TO_EVEN")
  if round_mode ~= "HALF_TO_EVEN" and round_mode ~= "HALF_UP" then
    error("quantize_and_dequantize_v4 invalid round_mode", 3)
  end
  local desc = graph:new_operation("QuantizeAndDequantizeV4", name)
  desc:add_input(input)
  desc:add_input(input_min)
  desc:add_input(input_max)
  desc:set_type("T", value_dtype)
  desc:set_bool("signed_input", options.signed_input ~= false)
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("range_given", options.range_given == true)
  desc:set_string("round_mode", round_mode)
  desc:set_bool("narrow_range", options.narrow_range == true)
  desc:set_int("axis", options.axis or -1)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.quantize_and_dequantize_v4_grad(graph, gradients, input,
    input_min, input_max, name, dtype, options)
  options = options or {}
  name = name or "quantize_and_dequantize_v4_grad"
  local value_dtype = input_dtype(input, dtype or "float32")
  local desc = graph:new_operation("QuantizeAndDequantizeV4Grad", name)
  desc:add_input(gradients)
  desc:add_input(input)
  desc:add_input(input_min)
  desc:add_input(input_max)
  desc:set_type("T", value_dtype)
  desc:set_int("axis", options.axis or -1)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2",
      dtype = value_dtype },
  }
end

function Ops.expint(graph, input, name, dtype)
  return special_unary(graph, "Expint", input, name, dtype)
end

function Ops.fresnel_cos(graph, input, name, dtype)
  return special_unary(graph, "FresnelCos", input, name, dtype)
end

function Ops.fresnel_sin(graph, input, name, dtype)
  return special_unary(graph, "FresnelSin", input, name, dtype)
end

function Ops.spence(graph, input, name, dtype)
  return special_unary(graph, "Spence", input, name, dtype)
end

function Ops.lrn_grad(graph, input_grads, input_image, output_image, name,
    dtype, options)
  options = options or {}
  name = name or "lrn_grad"
  local value_dtype = input_dtype(input_image, dtype or "float32")
  if input_dtype(input_grads, value_dtype) ~= value_dtype or
      input_dtype(output_image, value_dtype) ~= value_dtype then
    error("lrn_grad dtypes must match", 3)
  end
  local desc = graph:new_operation("LRNGrad", name)
  desc:add_input(input_grads)
  desc:add_input(input_image)
  desc:add_input(output_image)
  desc:set_type("T", value_dtype)
  desc:set_int("depth_radius", options.depth_radius or 5)
  desc:set_float("bias", options.bias or 1)
  desc:set_float("alpha", options.alpha or 1)
  desc:set_float("beta", options.beta or 0.5)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.conjugate_transpose(graph, input, perm, name, dtype)
  name = name or "conjugate_transpose"
  local value_dtype = input_dtype(input, dtype or "complex64")
  local desc = graph:new_operation("ConjugateTranspose", name)
  desc:add_input(input)
  desc:add_input(type(perm) == "table" and perm.dtype ~= nil and perm or
    constant(graph, perm, name .. "/perm", "int32"))
  desc:set_type("T", value_dtype)
  desc:set_type("Tperm", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.population_count(graph, input, name, dtype)
  name = name or "population_count"
  local value_dtype = input_dtype(input, dtype or "int32")
  local desc = graph:new_operation("PopulationCount", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = "uint8"
  return output
end

function Ops.list_diff(graph, x, y, name, dtype, out_idx)
  name = name or "list_diff"
  local value_dtype = input_dtype(x, dtype)
  if input_dtype(y, value_dtype) ~= value_dtype then
    error("list_diff y dtype must match x", 3)
  end
  local index_dtype = dtype_name(out_idx or "int32")
  if index_dtype ~= "int32" and index_dtype ~= "int64" then
    error("list_diff out_idx must be int32 or int64", 3)
  end
  local desc = graph:new_operation("ListDiff", name)
  desc:add_input(x)
  desc:add_input(y)
  desc:set_type("T", value_dtype)
  desc:set_type("out_idx", index_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = index_dtype },
  }
end

function Ops.igamma_grad_a(graph, a, x, name, dtype)
  name = name or "igamma_grad_a"
  local value_dtype = input_dtype(a, dtype or "float32")
  if input_dtype(x, value_dtype) ~= value_dtype then
    error("igamma_grad_a x dtype must match a", 3)
  end
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("igamma_grad_a dtype must be float32 or float64", 3)
  end
  local desc = graph:new_operation("IgammaGradA", name)
  desc:add_input(a)
  desc:add_input(x)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.dawsn(graph, input, name, dtype)
  name = name or "dawsn"
  local value_dtype = input_dtype(input, dtype or "float32")
  local desc = graph:new_operation("Dawsn", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.mirror_pad_grad(graph, input, paddings, mode, name, dtype)
  if type(paddings) ~= "table" or #paddings == 0 then
    error("mirror_pad_grad expects a non-empty paddings table", 3)
  end
  mode = string.upper(mode or "REFLECT")
  if mode ~= "REFLECT" and mode ~= "SYMMETRIC" then
    error("mirror_pad_grad mode must be REFLECT or SYMMETRIC", 3)
  end
  name = name or "mirror_pad_grad"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("MirrorPadGrad", name)
  desc:add_input(input)
  desc:add_input(constant(graph, paddings, name .. "/paddings", "int32"))
  desc:set_type("T", value_dtype)
  desc:set_type("Tpaddings", "int32")
  desc:set_string("mode", mode)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.inv_grad(graph, y, dy, name, dtype)
  name = name or "inv_grad"
  local y_dtype = input_dtype(y, dtype or "float32")
  if input_dtype(dy, y_dtype) ~= y_dtype then
    error("inv_grad dy dtype must match y", 3)
  end
  local desc = graph:new_operation("InvGrad", name)
  desc:add_input(y)
  desc:add_input(dy)
  desc:set_type("T", y_dtype)
  local output = desc:finish()
  output.dtype = y_dtype
  return output
end

function Ops.mirror_pad(graph, input, paddings, mode, name, dtype)
  mode = string.upper(mode or "REFLECT")
  if mode ~= "REFLECT" and mode ~= "SYMMETRIC" then
    error("mirror_pad mode must be REFLECT or SYMMETRIC", 3)
  end
  return Ops.pad(graph, input, paddings, mode, name or "mirror_pad", dtype)
end

function Ops.tile(graph, input, multiples, name, dtype)
  if type(multiples) ~= "table" or #multiples == 0 then
    error("tile expects a non-empty multiples table", 3)
  end
  for _, multiple in ipairs(multiples) do
    if type(multiple) ~= "number" or multiple % 1 ~= 0 or multiple < 0 then
      error("tile multiples must be non-negative integers", 3)
    end
  end
  name = name or "tile"
  local value_dtype = input_dtype(input, dtype)
  local multiples_op = constant(graph, multiples, name .. "/multiples",
    "int32")
  local desc = graph:new_operation("Tile", name)
  desc:add_input(input)
  desc:add_input(multiples_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tmultiples", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.rank(graph, input, name, out_dtype)
  name = name or "rank"
  local value_dtype = input_dtype(input, nil)
  local result_dtype = dtype_name(out_dtype or "int32")
  local desc = graph:new_operation("Rank", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("out_type", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.size(graph, input, name, out_dtype)
  name = name or "size"
  local value_dtype = input_dtype(input, nil)
  local result_dtype = dtype_name(out_dtype or "int32")
  local desc = graph:new_operation("Size", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("out_type", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.ensure_shape(graph, input, shape, name, dtype)
  name = name or "ensure_shape"
  if type(shape) ~= "table" then
    error("ensure_shape expects a shape table", 3)
  end
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("EnsureShape", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_shape("shape", shape)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.broadcast_args(graph, shape_a, shape_b, name, dtype)
  name = name or "broadcast_args"
  local value_dtype = dtype_name(dtype or input_dtype(shape_a, nil))
  local desc = graph:new_operation("BroadcastArgs", name)
  desc:add_input(shape_a)
  desc:add_input(shape_b)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.broadcast_dynamic_shape(graph, shape_a, shape_b, name, dtype)
  return Ops.broadcast_args(graph, shape_a, shape_b,
    name or "broadcast_dynamic_shape", dtype)
end

function Ops.broadcast_to(graph, input, shape, name, dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("broadcast_to expects a non-empty shape table", 3)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("broadcast_to dimensions must be non-negative integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  name = name or "broadcast_to"
  local value_dtype = input_dtype(input, dtype)
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local desc = graph:new_operation("BroadcastTo", name)
  desc:add_input(input)
  desc:add_input(shape_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.roll(graph, input, shift, axis, name, dtype)
  if type(shift) == "number" then shift = { shift } end
  if type(axis) == "number" then axis = { axis } end
  if type(shift) ~= "table" or #shift == 0 then
    error("roll expects an integer shift or non-empty shift table", 3)
  end
  if type(axis) ~= "table" or #axis ~= #shift then
    error("roll axis must be an integer or match the shift table length", 3)
  end
  for i = 1, #shift do
    if type(shift[i]) ~= "number" or shift[i] % 1 ~= 0 then
      error("roll shifts must be integers", 3)
    end
    if type(axis[i]) ~= "number" or axis[i] % 1 ~= 0 then
      error("roll axes must be integers", 3)
    end
  end
  name = name or "roll"
  local value_dtype = input_dtype(input, dtype)
  local shift_op = constant(graph, shift, name .. "/shift", "int32")
  local axis_op = constant(graph, axis, name .. "/axis", "int32")
  local desc = graph:new_operation("Roll", name)
  desc:add_input(input)
  desc:add_input(shift_op)
  desc:add_input(axis_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tshift", "int32")
  desc:set_type("Taxis", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function fft_shift(graph, input, axes, name, dtype, ifft)
  local shape = graph:shape(input)
  if shape == nil then
    error("fft shift requires an input with static rank", 3)
  end
  if type(axes) == "number" then axes = { axes } end
  if axes == nil then
    axes = {}
    for i = 1, #shape do axes[i] = i - 1 end
  end
  if type(axes) ~= "table" or #axes == 0 then
    error("fft shift expects an axis or non-empty axes table", 3)
  end
  local shifts = {}
  for i, axis in ipairs(axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("fft shift axes must be integers", 3)
    end
    local dimension = shape[axis + 1]
    if dimension == nil or dimension <= 0 then
      error("fft shift requires a static dimension for axis " ..
        tostring(axis), 3)
    end
    shifts[i] = ifft and math.floor((dimension + 1) / 2) or
      math.floor(dimension / 2)
  end
  return Ops.roll(graph, input, shifts, axes, name, dtype)
end

function Ops.fftshift(graph, input, axes, name, dtype)
  return fft_shift(graph, input, axes, name or "fftshift", dtype, false)
end

function Ops.ifftshift(graph, input, axes, name, dtype)
  return fft_shift(graph, input, axes, name or "ifftshift", dtype, true)
end

function Ops.where(graph, condition, x, y, name, dtype)
  name = name or "where"
  local value_dtype = input_dtype(x, dtype)
  local desc = graph:new_operation("SelectV2", name)
  desc:add_input(condition)
  desc:add_input(x)
  desc:add_input(y)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.meshgrid(graph, inputs, indexing, name)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("meshgrid expects a non-empty list of 1-D tensors", 3)
  end
  indexing = indexing or "xy"
  if indexing ~= "ij" and indexing ~= "xy" then
    error("meshgrid indexing must be ij or xy", 3)
  end
  name = name or "meshgrid"
  local sizes = {}
  local value_dtype = input_dtype(inputs[1], nil)
  for index, input in ipairs(inputs) do
    local shape = graph:shape(input)
    if shape == nil or #shape ~= 1 then
      error("meshgrid expects rank-1 inputs", 3)
    end
    sizes[index] = shape[1]
  end
  local output_shape = {}
  for index = 1, #inputs do output_shape[index] = sizes[index] end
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
    local reshaped = Ops.reshape(graph, input, shape,
      name .. "/reshape_" .. index, value_dtype)
    outputs[index] = Ops.tile(graph, reshaped, multiples,
      name .. "/tile_" .. index, value_dtype)
  end
  return outputs
end

function Ops.unravel_index(graph, indices, dims, name, out_dtype)
  name = name or "unravel_index"
  local index_dtype = dtype_name(out_dtype or input_dtype(indices, nil))
  local dims_tensor = type(dims) == "table" and
    constant(graph, dims, name .. "/dims", "int32") or dims
  local desc = graph:new_operation("UnravelIndex", name)
  desc:add_input(indices)
  desc:add_input(dims_tensor)
  desc:set_type("Tidx", index_dtype)
  local output = desc:finish()
  output.dtype = index_dtype
  return output
end

function Ops.stack(graph, inputs, axis, name, dtype)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("stack expects a non-empty input list", 3)
  end
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("stack expects an integer axis", 3)
  end
  name = name or "stack"
  local value_dtype = input_dtype(inputs[1], dtype)
  local desc = graph:new_operation("Pack", name)
  desc:add_inputs(inputs)
  desc:set_type("T", value_dtype)
  desc:set_int("N", #inputs)
  desc:set_int("axis", axis)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.unstack(graph, input, num, axis, name, dtype)
  if type(num) ~= "number" or num % 1 ~= 0 or num < 1 then
    error("unstack expects a positive integer count", 3)
  end
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("unstack expects an integer axis", 3)
  end
  name = name or "unstack"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Unpack", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int("num", num)
  desc:set_int("axis", axis)
  local result = desc:finish()
  local outputs = {}
  for i = 1, num do
    outputs[i] = {
      oper = result.oper,
      index = i - 1,
      name = name .. ":" .. (i - 1),
      dtype = value_dtype,
    }
  end
  return outputs
end

function Ops.strided_slice(graph, input, begin, finish, strides, name, dtype,
    options)
  name = name or "strided_slice"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("StridedSlice", name)
  desc:add_input(input)
  desc:add_input(constant(graph, begin, name .. "/begin", "int32"))
  desc:add_input(constant(graph, finish, name .. "/end", "int32"))
  desc:add_input(constant(graph, strides, name .. "/strides", "int32"))
  desc:set_type("T", value_dtype)
  desc:set_type("Index", "int32")
  desc:set_int("begin_mask", options.begin_mask or 0)
  desc:set_int("end_mask", options.end_mask or 0)
  desc:set_int("ellipsis_mask", options.ellipsis_mask or 0)
  desc:set_int("new_axis_mask", options.new_axis_mask or 0)
  desc:set_int("shrink_axis_mask", options.shrink_axis_mask or 0)
  return desc:finish()
end

function Ops.tensor_strided_slice_update(graph, input, begin, finish, strides,
    value, name, dtype, options)
  name = name or "tensor_strided_slice_update"
  options = options or {}
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("TensorStridedSliceUpdate", name)
  desc:add_input(input)
  desc:add_input(constant(graph, begin, name .. "/begin", "int32"))
  desc:add_input(constant(graph, finish, name .. "/end", "int32"))
  desc:add_input(constant(graph, strides, name .. "/strides", "int32"))
  desc:add_input(value)
  desc:set_type("T", value_dtype)
  desc:set_type("Index", "int32")
  desc:set_int("begin_mask", options.begin_mask or 0)
  desc:set_int("end_mask", options.end_mask or 0)
  desc:set_int("ellipsis_mask", options.ellipsis_mask or 0)
  desc:set_int("new_axis_mask", options.new_axis_mask or 0)
  desc:set_int("shrink_axis_mask", options.shrink_axis_mask or 0)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.decode_padded_raw(graph, input, fixed_length, name, out_type,
    little_endian)
  if input_dtype(input, nil) ~= "string" then
    error("decode_padded_raw expects a string input", 3)
  end
  if type(fixed_length) ~= "number" or fixed_length % 1 ~= 0 or
      fixed_length < 1 then
    error("decode_padded_raw fixed_length must be a positive integer", 3)
  end
  local value_dtype = dtype_name(out_type or "float32")
  name = name or "decode_padded_raw"
  local desc = graph:new_operation("DecodePaddedRaw", name)
  desc:add_input(input)
  desc:add_input(constant(graph, fixed_length, name .. "/fixed_length",
    "int32"))
  desc:set_type("out_type", value_dtype)
  desc:set_bool("little_endian", little_endian ~= false)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.slice(graph, input, begin, size, name, dtype)
  if type(begin) ~= "table" or #begin == 0 or type(size) ~= "table" or
      #size ~= #begin then
    error("slice expects matching non-empty begin and size tables", 3)
  end
  for i = 1, #begin do
    if type(begin[i]) ~= "number" or begin[i] % 1 ~= 0 then
      error("slice begin values must be integers", 3)
    end
    if type(size[i]) ~= "number" or size[i] % 1 ~= 0 or size[i] < -1 then
      error("slice size values must be integers greater than or equal to -1", 3)
    end
  end
  name = name or "slice"
  local value_dtype = input_dtype(input, dtype)
  local begin_op = constant(graph, begin, name .. "/begin", "int32")
  local size_op = constant(graph, size, name .. "/size", "int32")
  local desc = graph:new_operation("Slice", name)
  desc:add_input(input)
  desc:add_input(begin_op)
  desc:add_input(size_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Index", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.reverse(graph, input, axis, name, dtype)
  if type(axis) == "number" then axis = { axis } end
  if type(axis) ~= "table" or #axis == 0 then
    error("reverse expects an integer axis or non-empty axis table", 3)
  end
  for _, dimension in ipairs(axis) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 then
      error("reverse axes must be integers", 3)
    end
  end
  name = name or "reverse"
  local value_dtype = input_dtype(input, dtype)
  local axis_op = constant(graph, axis, name .. "/axis", "int32")
  local desc = graph:new_operation("ReverseV2", name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.invert_permutation(graph, input, name, dtype)
  name = name or "invert_permutation"
  local value_dtype = dtype_name(dtype or
    (type(input) == "table" and input.dtype) or "int32")
  local desc = graph:new_operation("InvertPermutation", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.reverse_sequence(graph, input, lengths, seq_dim, batch_dim, name,
    dtype, lengths_dtype)
  seq_dim = seq_dim or 1
  batch_dim = batch_dim or 0
  if type(seq_dim) ~= "number" or seq_dim % 1 ~= 0 or seq_dim < 0 then
    error("reverse_sequence seq_dim must be a non-negative integer", 3)
  end
  if type(batch_dim) ~= "number" or batch_dim % 1 ~= 0 or batch_dim < 0 then
    error("reverse_sequence batch_dim must be a non-negative integer", 3)
  end
  name = name or "reverse_sequence"
  local value_dtype = input_dtype(input, dtype)
  local length_dtype = dtype_name(lengths_dtype or
    (type(lengths) == "table" and lengths.dtype) or "int32")
  local desc = graph:new_operation("ReverseSequence", name)
  desc:add_input(input)
  desc:add_input(lengths)
  desc:set_type("T", value_dtype)
  desc:set_type("Tlen", length_dtype)
  desc:set_int("seq_dim", seq_dim)
  desc:set_int("batch_dim", batch_dim)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function depth_space(graph, op_type, input, block_size, name, dtype,
    data_format)
  if type(block_size) ~= "number" or block_size % 1 ~= 0 or block_size < 1 then
    error(op_type:lower() .. " block_size must be a positive integer", 3)
  end
  data_format = string.upper(data_format or "NHWC")
  if data_format ~= "NHWC" and data_format ~= "NCHW" then
    error(op_type:lower() .. " data_format must be NHWC or NCHW", 3)
  end
  name = name or op_type:lower()
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_int("block_size", block_size)
  desc:set_string("data_format", data_format)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.depth_to_space(graph, input, block_size, name, dtype, data_format)
  return depth_space(graph, "DepthToSpace", input, block_size, name, dtype,
    data_format)
end

function Ops.space_to_depth(graph, input, block_size, name, dtype, data_format)
  return depth_space(graph, "SpaceToDepth", input, block_size, name, dtype,
    data_format)
end

local function block_shape_table(value)
  if type(value) ~= "table" or #value == 0 then
    error("block_shape must be a non-empty integer table", 3)
  end
  for i, dimension in ipairs(value) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error("block_shape dimensions must be positive integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  return value
end

local function padding_table(value, label)
  if type(value) ~= "table" or #value == 0 then
    error(label .. " must be a non-empty table", 3)
  end
  for i, row in ipairs(value) do
    if type(row) ~= "table" or #row ~= 2 then
      error(label .. " rows must be pairs of integers (index " ..
        tostring(i) .. ")", 3)
    end
    for _, amount in ipairs(row) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error(label .. " amounts must be non-negative integers", 3)
      end
    end
  end
  return value
end

local function space_batch_op(graph, op_type, input, block_shape, table_value,
    table_attr, name, dtype)
  block_shape = block_shape_table(block_shape)
  table_value = padding_table(table_value, op_type == "SpaceToBatchND" and
    "paddings" or "crops")
  if #table_value ~= #block_shape then
    error(op_type:lower() .. " shape table length must match block_shape", 3)
  end
  name = name or op_type:lower()
  local value_dtype = input_dtype(input, dtype)
  local block_op = constant(graph, block_shape, name .. "/block_shape",
    "int32")
  local table_op = constant(graph, table_value, name .. "/" .. table_attr,
    "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(block_op)
  desc:add_input(table_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tblock_shape", "int32")
  desc:set_type(table_attr == "paddings" and "Tpaddings" or "Tcrops", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.space_to_batch_nd(graph, input, block_shape, paddings, name, dtype)
  return space_batch_op(graph, "SpaceToBatchND", input, block_shape, paddings,
    "paddings", name, dtype)
end

function Ops.batch_to_space_nd(graph, input, block_shape, crops, name, dtype)
  return space_batch_op(graph, "BatchToSpaceND", input, block_shape, crops,
    "crops", name, dtype)
end

local function bound_op(graph, op_type, sorted_inputs, values, name, out_dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(sorted_inputs, nil)
  local result_dtype = dtype_name(out_dtype or "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(sorted_inputs)
  desc:add_input(values)
  desc:set_type("T", value_dtype)
  desc:set_type("out_type", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.lower_bound(graph, sorted_inputs, values, name, out_dtype)
  return bound_op(graph, "LowerBound", sorted_inputs, values, name, out_dtype)
end

function Ops.upper_bound(graph, sorted_inputs, values, name, out_dtype)
  return bound_op(graph, "UpperBound", sorted_inputs, values, name, out_dtype)
end

local function zero_value(graph, input, name)
  local value_dtype = input_dtype(input, nil)
  if value_dtype == "bool" then
    return constant(graph, false, name .. "/zero", "bool")
  end
  if value_dtype == "string" then
    error("zero_fraction/count_nonzero do not support string inputs", 3)
  end
  return constant(graph, 0, name .. "/zero", value_dtype)
end

local function full_axes(graph, input, label)
  local shape = graph:shape(input)
  if shape == nil then
    error(label .. " requires static shape when axes are omitted", 3)
  end
  local axes = {}
  for axis = 0, #shape - 1 do axes[#axes + 1] = axis end
  return axes
end

function Ops.count_nonzero(graph, input, axes, name, dtype, keep_dims)
  name = name or "count_nonzero"
  local value_dtype = input_dtype(input, nil)
  local result_dtype = dtype_name(dtype or "int64")
  local zero = zero_value(graph, input, name)
  local nonzero = Ops.not_equal(graph, input, zero, name .. "/nonzero",
    value_dtype)
  local casted = Ops.cast(graph, nonzero, "bool", result_dtype,
    name .. "/cast")
  local reduction_axes = axes or full_axes(graph, input, name)
  return Ops.reduce_sum(graph, casted, reduction_axes, name, result_dtype,
    keep_dims)
end

function Ops.zero_fraction(graph, input, name)
  name = name or "zero_fraction"
  local value_dtype = input_dtype(input, nil)
  local zero = zero_value(graph, input, name)
  local is_zero = Ops.equal(graph, input, zero, name .. "/zero_mask",
    value_dtype)
  local casted = Ops.cast(graph, is_zero, "bool", "float32", name .. "/cast")
  local axes = full_axes(graph, input, name)
  return Ops.reduce_mean(graph, casted, axes, name, "float32", false)
end

function Ops.searchsorted(graph, sorted_sequence, values, name, side, out_dtype)
  name = name or "searchsorted"
  side = string.lower(side or "left")
  if side ~= "left" and side ~= "right" then
    error("searchsorted side must be left or right", 3)
  end
  local operation = side == "right" and "UpperBound" or "LowerBound"
  local shape = graph:shape(sorted_sequence)
  if shape ~= nil and #shape == 1 then
    local expanded_sequence = Ops.expand_dims(graph, sorted_sequence, 0,
      name .. "/sequence", input_dtype(sorted_sequence, nil))
    local value_shape = graph:shape(values)
    local expanded_values = values
    if value_shape ~= nil and #value_shape == 1 then
      expanded_values = Ops.expand_dims(graph, values, 0, name .. "/values",
        input_dtype(values, nil))
    end
    local result = bound_op(graph, operation, expanded_sequence,
      expanded_values, name .. "/bound", out_dtype)
    return Ops.squeeze(graph, result, 0, name, out_dtype or "int32")
  end
  return bound_op(graph, operation, sorted_sequence, values, name, out_dtype)
end

function Ops.reshape(graph, input, shape, name, dtype)
  if type(shape) ~= "table" then
    error("reshape expects a shape table", 3)
  end
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local desc = graph:new_operation("Reshape", name)
  desc:add_input(input)
  desc:add_input(shape_op)
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("Tshape", "int32")
  return desc:finish()
end

function Ops.transpose(graph, input, perm, name, dtype)
  if type(perm) ~= "table" or #perm == 0 then
    error("transpose expects a non-empty permutation table", 3)
  end
  name = name or "transpose"
  local perm_op = constant(graph, perm, name .. "/perm", "int32")
  local desc = graph:new_operation("Transpose", name)
  desc:add_input(input)
  desc:add_input(perm_op)
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("Tperm", "int32")
  return desc:finish()
end

function Ops.expand_dims(graph, input, axis, name, dtype)
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("expand_dims expects an integer axis", 3)
  end
  name = name or "expand_dims"
  local axis_op = constant(graph, axis, name .. "/axis", "int32")
  local desc = graph:new_operation("ExpandDims", name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("Tdim", "int32")
  return desc:finish()
end

function Ops.squeeze(graph, input, axis, name, dtype)
  if axis ~= nil and type(axis) ~= "number" and type(axis) ~= "table" then
    error("squeeze expects an integer axis or table", 3)
  end
  if type(axis) == "number" then axis = { axis } end
  axis = axis or {}
  for _, dimension in ipairs(axis) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 then
      error("squeeze axes must be integers", 3)
    end
  end
  name = name or "squeeze"
  local desc = graph:new_operation("Squeeze", name)
  desc:add_input(input)
  desc:set_type("T", dtype_name(dtype))
  if #axis > 0 then desc:set_int_list("squeeze_dims", axis) end
  return desc:finish()
end

local function batch_dims_option(value, label)
  local batch_dims = 0
  if type(value) == "number" then
    batch_dims = value
  elseif type(value) == "table" then
    batch_dims = value.batch_dims or 0
  elseif value ~= nil then
    error(label .. " options must be a number or table", 3)
  end
  if type(batch_dims) ~= "number" or batch_dims % 1 ~= 0 or batch_dims < 0 then
    error(label .. " batch_dims must be a non-negative integer", 3)
  end
  return batch_dims
end

function Ops.gather(graph, params, indices, axis, name, dtype, indices_dtype,
    options)
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("gather expects an integer axis", 3)
  end
  name = name or "gather"
  local axis_op = constant(graph, axis, name .. "/axis", "int32")
  local index_dtype = dtype_name(indices_dtype or
    (type(indices) == "table" and indices.dtype) or "int32")
  local desc = graph:new_operation("GatherV2", name)
  desc:add_input(params)
  desc:add_input(indices)
  desc:add_input(axis_op)
  desc:set_type("Tparams", dtype_name(dtype))
  desc:set_type("Tindices", index_dtype)
  desc:set_type("Taxis", "int32")
  desc:set_int("batch_dims", batch_dims_option(options, "gather"))
  return desc:finish()
end

local function where_indices(graph, condition, name)
  local desc = graph:new_operation("Where", name)
  desc:add_input(condition)
  local output = desc:finish()
  output.dtype = "int64"
  return output
end

function Ops.boolean_mask(graph, input, mask, name, dtype)
  name = name or "boolean_mask"
  local value_dtype = input_dtype(input, dtype)
  local indices = where_indices(graph, mask, name .. "/where")
  local flat = Ops.reshape(graph, indices, { -1 }, name .. "/indices", "int64")
  local output = Ops.gather(graph, input, flat, 0, name, value_dtype, "int64")
  output.dtype = value_dtype
  return output
end

function Ops.gather_nd(graph, params, indices, name, dtype, indices_dtype)
  name = name or "gather_nd"
  local value_dtype = input_dtype(params, dtype)
  local index_dtype = dtype_name(indices_dtype or
    (type(indices) == "table" and indices.dtype) or "int32")
  local desc = graph:new_operation("GatherNd", name)
  desc:add_input(params)
  desc:add_input(indices)
  desc:set_type("Tparams", value_dtype)
  desc:set_type("Tindices", index_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_to_dense(graph, indices, output_shape, sparse_values,
    default_value, name, dtype, options)
  name = name or "sparse_to_dense"
  options = options or {}
  local value_dtype = input_dtype(sparse_values, dtype)
  local index_dtype = dtype_name(input_dtype(indices, nil) == "float32" and
    "int32" or input_dtype(indices, "int32"))
  local shape_op = type(output_shape) == "table" and
    constant(graph, output_shape, name .. "/shape", index_dtype) or
    output_shape
  local default_op = default_value
  if type(default_value) ~= "table" or default_value.dtype == nil then
    default_op = constant(graph, default_value, name .. "/default",
      value_dtype)
  end
  local desc = graph:new_operation("SparseToDense", name)
  desc:add_input(indices)
  desc:add_input(shape_op)
  desc:add_input(sparse_values)
  desc:add_input(default_op)
  desc:set_type("Tindices", index_dtype)
  desc:set_type("T", value_dtype)
  desc:set_bool("validate_indices", options.validate_indices ~= false)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function sparse_reduce_sum_op(graph, op_type, input_indices,
    input_values, input_shape, reduction_axes, name, dtype, keep_dims)
  name = name or op_type:lower()
  local value_dtype = input_dtype(input_values, dtype)
  local axes_op = reduction_axes
  if type(reduction_axes) == "table" then
    axes_op = constant(graph, reduction_axes, name .. "/axes", "int32")
  end
  local shape_op = input_shape
  if type(input_shape) == "table" then
    shape_op = constant(graph, input_shape, name .. "/shape", "int64")
  end
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input_indices)
  desc:add_input(input_values)
  desc:add_input(shape_op)
  desc:add_input(axes_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("keep_dims", keep_dims == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_reduce_sum(graph, input_indices, input_values, input_shape,
    reduction_axes, name, dtype, keep_dims)
  name = name or "sparse_reduce_sum"
  if input_dtype(input_indices, nil) == "int32" then
    input_indices = Ops.cast(graph, input_indices, "int32", "int64",
      name .. "/indices")
  end
  return sparse_reduce_sum_op(graph, "SparseReduceSum", input_indices,
    input_values, input_shape, reduction_axes, name, dtype, keep_dims)
end

function Ops.sparse_reduce_max(graph, input_indices, input_values, input_shape,
    reduction_axes, name, dtype, keep_dims)
  name = name or "sparse_reduce_max"
  if input_dtype(input_indices, nil) == "int32" then
    input_indices = Ops.cast(graph, input_indices, "int32", "int64",
      name .. "/indices")
  end
  return sparse_reduce_sum_op(graph, "SparseReduceMax", input_indices,
    input_values, input_shape, reduction_axes, name, dtype, keep_dims)
end

function Ops.sparse_fill_empty_rows(graph, indices, values, dense_shape,
    default_value, name)
  name = name or "sparse_fill_empty_rows"
  local value_dtype = input_dtype(values, nil)
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local shape_tensor = type(dense_shape) == "table" and
    constant(graph, dense_shape, name .. "/shape", "int64") or dense_shape
  local default_tensor = default_value
  if type(default_value) ~= "table" or default_value.dtype == nil then
    default_tensor = constant(graph, default_value, name .. "/default",
      value_dtype)
  end
  local desc = graph:new_operation("SparseFillEmptyRows", name)
  desc:add_input(index_tensor)
  desc:add_input(values)
  desc:add_input(shape_tensor)
  desc:add_input(default_tensor)
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "bool" },
    { oper = result.oper, index = 3, name = name .. ":3", dtype = "int64" },
  }
end

local function sparse_reduce_sparse(graph, op_type, indices, values, shape,
    axes, name, dtype, keep_dims)
  name = name or op_type:lower()
  local value_dtype = input_dtype(values, dtype)
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local axes_op = type(axes) == "table" and
    constant(graph, axes, name .. "/axes", "int32") or axes
  local shape_op = type(shape) == "table" and
    constant(graph, shape, name .. "/shape", "int64") or shape
  local desc = graph:new_operation(op_type, name)
  desc:add_input(index_tensor)
  desc:add_input(values)
  desc:add_input(shape_op)
  desc:add_input(axes_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("keep_dims", keep_dims == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

local function sparse_dense_cwise(graph, op_type, indices, values, shape, dense,
    name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(values, dtype)
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local shape_op = type(shape) == "table" and
    constant(graph, shape, name .. "/shape", "int64") or shape
  local desc = graph:new_operation(op_type, name)
  desc:add_input(index_tensor)
  desc:add_input(values)
  desc:add_input(shape_op)
  desc:add_input(dense)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function sparse_int64_cast(graph, value, name, suffix)
  if input_dtype(value, nil) == "int32" then
    return Ops.cast(graph, value, "int32", "int64", name .. "/" .. suffix)
  end
  return value
end

local function sparse_int64_tensor(graph, value, name, suffix)
  if type(value) ~= "table" or value.dtype == nil then
    return constant(graph, value, name .. "/" .. suffix, "int64")
  end
  return value
end

function Ops.sparse_tensor_dense_matmul(graph, a_indices, a_values, a_shape,
    b, name, dtype, options)
  name = name or "sparse_tensor_dense_matmul"
  options = options or {}
  local value_dtype = input_dtype(a_values, dtype)
  local desc = graph:new_operation("SparseTensorDenseMatMul", name)
  desc:add_input(sparse_int64_cast(graph, a_indices, name, "indices"))
  desc:add_input(a_values)
  desc:add_input(sparse_int64_tensor(graph, a_shape, name, "shape"))
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindices", "int64")
  desc:set_bool("adjoint_a", options.adjoint_a == true)
  desc:set_bool("adjoint_b", options.adjoint_b == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_tensor_dense_add(graph, a_indices, a_values, a_shape, b,
    name, dtype)
  name = name or "sparse_tensor_dense_add"
  local value_dtype = input_dtype(a_values, dtype)
  local desc = graph:new_operation("SparseTensorDenseAdd", name)
  desc:add_input(sparse_int64_cast(graph, a_indices, name, "indices"))
  desc:add_input(a_values)
  desc:add_input(sparse_int64_tensor(graph, a_shape, name, "shape"))
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindices", "int64")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_matmul(graph, a, b, name, options)
  name = name or "sparse_matmul"
  options = options or {}
  local a_dtype = input_dtype(a, options.dtype)
  local b_dtype = input_dtype(b, options.dtype)
  local desc = graph:new_operation("SparseMatMul", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("Ta", a_dtype)
  desc:set_type("Tb", b_dtype)
  desc:set_bool("transpose_a", options.transpose_a == true)
  desc:set_bool("transpose_b", options.transpose_b == true)
  desc:set_bool("a_is_sparse", options.a_is_sparse == true)
  desc:set_bool("b_is_sparse", options.b_is_sparse == true)
  local output = desc:finish()
  output.dtype = "float32"
  return output
end

function Ops.sparse_slice_grad(graph, backprop_val_grad, input_indices,
    input_start, output_indices, name, dtype)
  name = name or "sparse_slice_grad"
  local value_dtype = input_dtype(backprop_val_grad, dtype)
  local desc = graph:new_operation("SparseSliceGrad", name)
  desc:add_input(backprop_val_grad)
  desc:add_input(sparse_int64_cast(graph, input_indices, name,
    "input_indices"))
  desc:add_input(sparse_int64_tensor(graph, input_start, name, "input_start"))
  desc:add_input(sparse_int64_cast(graph, output_indices, name,
    "output_indices"))
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_concat(graph, indices, values, shapes, concat_dim, name,
    dtype)
  name = name or "sparse_concat"
  if type(indices) ~= "table" or type(values) ~= "table" or
      type(shapes) ~= "table" or #indices ~= #values or
      #indices ~= #shapes or #indices < 2 then
    error("sparse_concat expects at least two matching sparse triplets", 3)
  end
  local value_dtype = input_dtype(values[1], dtype)
  local casted_indices, casted_shapes = {}, {}
  for index = 1, #indices do
    casted_indices[index] = sparse_int64_cast(graph, indices[index], name,
      "indices_" .. index)
    casted_shapes[index] = sparse_int64_tensor(graph, shapes[index], name,
      "shape_" .. index)
  end
  local desc = graph:new_operation("SparseConcat", name)
  desc:add_inputs(casted_indices)
  desc:add_inputs(values)
  desc:add_inputs(casted_shapes)
  desc:set_type("T", value_dtype)
  desc:set_int("concat_dim", concat_dim or 0)
  desc:set_int("N", #indices)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

local function sparse_sparse_op(graph, op_type, a_indices, a_values, a_shape,
    b_indices, b_values, b_shape, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(a_values, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(sparse_int64_cast(graph, a_indices, name, "a_indices"))
  desc:add_input(a_values)
  desc:add_input(sparse_int64_tensor(graph, a_shape, name, "a_shape"))
  desc:add_input(sparse_int64_cast(graph, b_indices, name, "b_indices"))
  desc:add_input(b_values)
  desc:add_input(sparse_int64_tensor(graph, b_shape, name, "b_shape"))
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

function Ops.sparse_sparse_minimum(graph, a_indices, a_values, a_shape,
    b_indices, b_values, b_shape, name, dtype)
  return sparse_sparse_op(graph, "SparseSparseMinimum", a_indices, a_values,
    a_shape, b_indices, b_values, b_shape, name, dtype)
end

function Ops.sparse_sparse_maximum(graph, a_indices, a_values, a_shape,
    b_indices, b_values, b_shape, name, dtype)
  return sparse_sparse_op(graph, "SparseSparseMaximum", a_indices, a_values,
    a_shape, b_indices, b_values, b_shape, name, dtype)
end

function Ops.dense_count_sparse_output(graph, values, weights, name, options)
  name = name or "dense_count_sparse_output"
  options = options or {}
  local value_dtype = dtype_name(input_dtype(values, nil))
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("dense_count_sparse_output values must be int32 or int64", 3)
  end
  local output_dtype = dtype_name(options.output_type or "int64")
  if output_dtype ~= "int32" and output_dtype ~= "int64" and
      output_dtype ~= "float32" and output_dtype ~= "float64" then
    error("dense_count_sparse_output invalid output_type", 3)
  end
  local weights_op = weights
  if type(weights) ~= "table" or weights.dtype == nil then
    weights_op = constant(graph, weights or 1, name .. "/weights",
      output_dtype)
  end
  local desc = graph:new_operation("DenseCountSparseOutput", name)
  desc:add_input(values)
  desc:add_input(weights_op)
  desc:set_type("T", value_dtype)
  desc:set_type("output_type", output_dtype)
  desc:set_int("minlength", options.minlength or -1)
  desc:set_int("maxlength", options.maxlength or -1)
  desc:set_bool("binary_output", options.binary_output == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = output_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.random_index_shuffle(graph, index, seed, max_index, name, options)
  name = name or "random_index_shuffle"
  options = options or {}
  local index_dtype = dtype_name(input_dtype(index, nil) or "int32")
  local allowed = { int32 = true, uint32 = true, int64 = true, uint64 = true }
  if not allowed[index_dtype] then
    error("random_index_shuffle index dtype must be integer", 3)
  end
  local seed_op = seed
  if type(seed) ~= "table" or seed.dtype == nil then
    seed_op = constant(graph, seed, name .. "/seed", "int64")
  end
  local max_op = max_index
  if type(max_index) ~= "table" or max_index.dtype == nil then
    max_op = constant(graph, max_index, name .. "/max_index", index_dtype)
  end
  local desc = graph:new_operation("RandomIndexShuffle", name)
  desc:add_input(index)
  desc:add_input(seed_op)
  desc:add_input(max_op)
  desc:set_type("dtype", index_dtype)
  desc:set_type("Tseed", dtype_name(seed_op.dtype or "int64"))
  desc:set_int("rounds", options.rounds or 4)
  local output = desc:finish()
  output.dtype = index_dtype
  return output
end

function Ops.sparse_bincount(graph, indices, values, dense_shape, size, weights,
    name, dtype, options)
  name = name or "sparse_bincount"
  options = options or {}
  local value_dtype = input_dtype(values, nil)
  local index_dtype = value_dtype == "int64" and "int64" or "int32"
  local weight_dtype = dtype_name(dtype or
    (type(weights) == "table" and weights.dtype) or "int32")
  local weights_op = weights
  if type(weights) ~= "table" or weights.dtype == nil then
    weights_op = constant(graph, weights or 1, name .. "/weights",
      weight_dtype)
  end
  local desc = graph:new_operation("SparseBincount", name)
  desc:add_input(sparse_int64_cast(graph, indices, name, "indices"))
  desc:add_input(values)
  desc:add_input(sparse_int64_tensor(graph, dense_shape, name, "dense_shape"))
  desc:add_input(type(size) == "table" and size or
    constant(graph, size, name .. "/size", index_dtype))
  desc:add_input(weights_op)
  desc:set_type("Tidx", index_dtype)
  desc:set_type("T", weight_dtype)
  desc:set_bool("binary_output", options.binary_output == true)
  local output = desc:finish()
  output.dtype = weight_dtype
  return output
end

function Ops.sparse_count_sparse_output(graph, indices, values, dense_shape,
    weights, name, options)
  name = name or "sparse_count_sparse_output"
  options = options or {}
  local value_dtype = dtype_name(input_dtype(values, nil))
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("sparse_count_sparse_output values must be int32 or int64", 3)
  end
  local output_dtype = dtype_name(options.output_type or "int64")
  if output_dtype ~= "int32" and output_dtype ~= "int64" and
      output_dtype ~= "float32" and output_dtype ~= "float64" then
    error("sparse_count_sparse_output invalid output_type", 3)
  end
  local weights_op = weights
  if type(weights) ~= "table" or weights.dtype == nil then
    weights_op = constant(graph, weights or 1, name .. "/weights",
      output_dtype)
  end
  local desc = graph:new_operation("SparseCountSparseOutput", name)
  desc:add_input(sparse_int64_cast(graph, indices, name, "indices"))
  desc:add_input(values)
  desc:add_input(sparse_int64_tensor(graph, dense_shape, name, "dense_shape"))
  desc:add_input(weights_op)
  desc:set_type("T", value_dtype)
  desc:set_type("output_type", output_dtype)
  desc:set_int("minlength", options.minlength or -1)
  desc:set_int("maxlength", options.maxlength or -1)
  desc:set_bool("binary_output", options.binary_output == true)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = output_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.sparse_add_grad(graph, backprop_val_grad, a_indices, b_indices,
    sum_indices, name, dtype)
  name = name or "sparse_add_grad"
  local value_dtype = input_dtype(backprop_val_grad, dtype)
  local desc = graph:new_operation("SparseAddGrad", name)
  desc:add_input(backprop_val_grad)
  desc:add_input(sparse_int64_cast(graph, a_indices, name, "a_indices"))
  desc:add_input(sparse_int64_cast(graph, b_indices, name, "b_indices"))
  desc:add_input(sparse_int64_cast(graph, sum_indices, name, "sum_indices"))
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

function Ops.sparse_fill_empty_rows_grad(graph, reverse_index_map, grad_values,
    name, dtype)
  name = name or "sparse_fill_empty_rows_grad"
  local value_dtype = input_dtype(grad_values, dtype)
  local desc = graph:new_operation("SparseFillEmptyRowsGrad", name)
  desc:add_input(sparse_int64_cast(graph, reverse_index_map, name,
    "reverse_index_map"))
  desc:add_input(grad_values)
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

local function sparse_segment_grad_op(graph, op_type, grad, indices,
    segment_ids, output_dim0, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(grad, dtype)
  local index_dtype = dtype_name(input_dtype(indices, nil) == "int64" and
    "int64" or "int32")
  local segment_dtype = dtype_name(input_dtype(segment_ids, nil) == "int64" and
    "int64" or "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(grad)
  desc:add_input(indices)
  desc:add_input(segment_ids)
  desc:add_input(constant(graph, output_dim0, name .. "/output_dim0",
    "int32"))
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", index_dtype)
  desc:set_type("Tsegmentids", segment_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_segment_sum_grad(graph, grad, indices, segment_ids,
    output_dim0, name, dtype)
  return sparse_segment_grad_op(graph, "SparseSegmentSumGrad", grad, indices,
    segment_ids, output_dim0, name, dtype)
end

function Ops.sparse_segment_mean_grad(graph, grad, indices, segment_ids,
    output_dim0, name, dtype)
  return sparse_segment_grad_op(graph, "SparseSegmentMeanGrad", grad, indices,
    segment_ids, output_dim0, name, dtype)
end

function Ops.sparse_segment_sqrt_n_grad(graph, grad, indices, segment_ids,
    output_dim0, name, dtype)
  return sparse_segment_grad_op(graph, "SparseSegmentSqrtNGrad", grad, indices,
    segment_ids, output_dim0, name, dtype)
end

local function sparse_segment_grad_v2_op(graph, op_type, grad, indices,
    segment_ids, output_dim0, name, dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(grad, dtype)
  local index_dtype = dtype_name(input_dtype(indices, nil) == "int64" and
    "int64" or "int32")
  local segment_dtype = dtype_name(input_dtype(segment_ids, nil) == "int64" and
    "int64" or "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(grad)
  desc:add_input(indices)
  desc:add_input(segment_ids)
  desc:add_input(constant(graph, output_dim0, name .. "/dense_output_dim0",
    "int32"))
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", index_dtype)
  desc:set_type("Tsegmentids", segment_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = index_dtype },
  }
end

function Ops.sparse_segment_sum_grad_v2(graph, grad, indices, segment_ids,
    output_dim0, name, dtype)
  return sparse_segment_grad_v2_op(graph, "SparseSegmentSumGradV2", grad,
    indices, segment_ids, output_dim0, name, dtype)
end

function Ops.sparse_segment_mean_grad_v2(graph, grad, indices, segment_ids,
    output_dim0, name, dtype)
  return sparse_segment_grad_v2_op(graph, "SparseSegmentMeanGradV2", grad,
    indices, segment_ids, output_dim0, name, dtype)
end

function Ops.sparse_segment_sqrt_n_grad_v2(graph, grad, indices, segment_ids,
    output_dim0, name, dtype)
  return sparse_segment_grad_v2_op(graph, "SparseSegmentSqrtNGradV2", grad,
    indices, segment_ids, output_dim0, name, dtype)
end

function Ops.sparse_dense_cwise_add(graph, indices, values, shape, dense, name,
    dtype)
  return sparse_dense_cwise(graph, "SparseDenseCwiseAdd", indices, values,
    shape, dense, name, dtype)
end

function Ops.sparse_dense_cwise_div(graph, indices, values, shape, dense, name,
    dtype)
  return sparse_dense_cwise(graph, "SparseDenseCwiseDiv", indices, values,
    shape, dense, name, dtype)
end

function Ops.sparse_dense_cwise_mul(graph, indices, values, shape, dense, name,
    dtype)
  return sparse_dense_cwise(graph, "SparseDenseCwiseMul", indices, values,
    shape, dense, name, dtype)
end

function Ops.sparse_slice(graph, indices, values, shape, start, size, name,
    dtype)
  name = name or "sparse_slice"
  local value_dtype = input_dtype(values, dtype)
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local function int64_op(value, label)
    if type(value) == "table" then
      return constant(graph, value, name .. "/" .. label, "int64")
    end
    return value
  end
  local desc = graph:new_operation("SparseSlice", name)
  desc:add_input(index_tensor)
  desc:add_input(values)
  desc:add_input(int64_op(shape, "shape"))
  desc:add_input(int64_op(start, "start"))
  desc:add_input(int64_op(size, "size"))
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.sparse_add(graph, a_indices, a_values, a_shape, b_indices,
    b_values, b_shape, threshold, name, dtype)
  name = name or "sparse_add"
  local value_dtype = input_dtype(a_values, dtype)
  local function index_op(value, suffix)
    if input_dtype(value, nil) == "int32" then
      return Ops.cast(graph, value, "int32", "int64",
        name .. "/" .. suffix .. "_indices")
    end
    return value
  end
  local function shape_op(value, suffix)
    if type(value) == "table" then
      return constant(graph, value, name .. "/" .. suffix .. "_shape", "int64")
    end
    return value
  end
  local threshold_op = threshold
  if type(threshold) ~= "table" or threshold.dtype == nil then
    threshold_op = constant(graph, threshold or 0, name .. "/threshold",
      value_dtype)
  end
  local desc = graph:new_operation("SparseAdd", name)
  desc:add_input(index_op(a_indices, "a"))
  desc:add_input(a_values)
  desc:add_input(shape_op(a_shape, "a"))
  desc:add_input(index_op(b_indices, "b"))
  desc:add_input(b_values)
  desc:add_input(shape_op(b_shape, "b"))
  desc:add_input(threshold_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Treal", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.sparse_reorder(graph, indices, values, shape, name, dtype)
  name = name or "sparse_reorder"
  local value_dtype = input_dtype(values, dtype)
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local shape_op = type(shape) == "table" and
    constant(graph, shape, name .. "/shape", "int64") or shape
  local desc = graph:new_operation("SparseReorder", name)
  desc:add_input(index_tensor)
  desc:add_input(values)
  desc:add_input(shape_op)
  desc:set_type("T", value_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

function Ops.sparse_softmax(graph, indices, values, shape, name, dtype)
  name = name or "sparse_softmax"
  local value_dtype = input_dtype(values, dtype)
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local shape_op = type(shape) == "table" and
    constant(graph, shape, name .. "/shape", "int64") or shape
  local desc = graph:new_operation("SparseSoftmax", name)
  desc:add_input(index_tensor)
  desc:add_input(values)
  desc:add_input(shape_op)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_reshape(graph, indices, shape, new_shape, name)
  name = name or "sparse_reshape"
  local index_tensor = indices
  if input_dtype(indices, nil) == "int32" then
    index_tensor = Ops.cast(graph, indices, "int32", "int64",
      name .. "/indices")
  end
  local shape_op = type(shape) == "table" and
    constant(graph, shape, name .. "/shape", "int64") or shape
  local new_shape_op = type(new_shape) == "table" and
    constant(graph, new_shape, name .. "/new_shape", "int64") or new_shape
  local desc = graph:new_operation("SparseReshape", name)
  desc:add_input(index_tensor)
  desc:add_input(shape_op)
  desc:add_input(new_shape_op)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "int64" },
  }
end

function Ops.sparse_reduce_sum_sparse(graph, indices, values, shape, axes,
    name, dtype, keep_dims)
  return sparse_reduce_sparse(graph, "SparseReduceSumSparse", indices,
    values, shape, axes, name, dtype, keep_dims)
end

function Ops.sparse_reduce_max_sparse(graph, indices, values, shape, axes,
    name, dtype, keep_dims)
  return sparse_reduce_sparse(graph, "SparseReduceMaxSparse", indices,
    values, shape, axes, name, dtype, keep_dims)
end

function Ops.scatter_nd(graph, indices, updates, shape, name, dtype,
    indices_dtype)
  if type(shape) ~= "table" or #shape == 0 then
    error("scatter_nd expects a non-empty shape table", 3)
  end
  for i, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error("scatter_nd dimensions must be non-negative integers (dimension " ..
        tostring(i) .. ")", 3)
    end
  end
  name = name or "scatter_nd"
  local value_dtype = input_dtype(updates, dtype)
  local index_dtype = dtype_name(indices_dtype or
    (type(indices) == "table" and indices.dtype) or "int32")
  local shape_op = constant(graph, shape, name .. "/shape", "int32")
  local desc = graph:new_operation("ScatterNd", name)
  desc:add_input(indices)
  desc:add_input(updates)
  desc:add_input(shape_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindices", index_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function tensor_scatter_nd(graph, op_type, tensor, indices, updates, name,
    dtype, indices_dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(tensor, dtype)
  local index_dtype = dtype_name(indices_dtype or
    (type(indices) == "table" and indices.dtype) or "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(tensor)
  desc:add_input(indices)
  desc:add_input(updates)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindices", index_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.tensor_scatter_nd_update(graph, tensor, indices, updates, name,
    dtype, indices_dtype)
  return tensor_scatter_nd(graph, "TensorScatterUpdate", tensor, indices,
    updates, name, dtype, indices_dtype)
end

function Ops.tensor_scatter_nd_add(graph, tensor, indices, updates, name,
    dtype, indices_dtype)
  return tensor_scatter_nd(graph, "TensorScatterAdd", tensor, indices,
    updates, name, dtype, indices_dtype)
end

function Ops.tensor_scatter_nd_sub(graph, tensor, indices, updates, name,
    dtype, indices_dtype)
  return tensor_scatter_nd(graph, "TensorScatterSub", tensor, indices,
    updates, name, dtype, indices_dtype)
end

function Ops.tensor_scatter_nd_min(graph, tensor, indices, updates, name,
    dtype, indices_dtype)
  return tensor_scatter_nd(graph, "TensorScatterMin", tensor, indices,
    updates, name, dtype, indices_dtype)
end

function Ops.tensor_scatter_nd_max(graph, tensor, indices, updates, name,
    dtype, indices_dtype)
  return tensor_scatter_nd(graph, "TensorScatterMax", tensor, indices,
    updates, name, dtype, indices_dtype)
end

local function comparison(graph, op_type, a, b, name, dtype)
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.equal(graph, a, b, name, dtype)
  return comparison(graph, "Equal", a, b, name, dtype)
end

function Ops.not_equal(graph, a, b, name, dtype)
  return comparison(graph, "NotEqual", a, b, name, dtype)
end

function Ops.greater(graph, a, b, name, dtype)
  return comparison(graph, "Greater", a, b, name, dtype)
end

function Ops.greater_equal(graph, a, b, name, dtype)
  return comparison(graph, "GreaterEqual", a, b, name, dtype)
end

function Ops.less(graph, a, b, name, dtype)
  return comparison(graph, "Less", a, b, name, dtype)
end

function Ops.less_equal(graph, a, b, name, dtype)
  return comparison(graph, "LessEqual", a, b, name, dtype)
end

local function logical_binary(graph, op_type, a, b, name)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(a)
  desc:add_input(b)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.logical_and(graph, a, b, name)
  return logical_binary(graph, "LogicalAnd", a, b, name)
end

function Ops.logical_or(graph, a, b, name)
  return logical_binary(graph, "LogicalOr", a, b, name)
end

function Ops.logical_xor(graph, a, b, name)
  return comparison(graph, "NotEqual", a, b, name)
end

function Ops.logical_not(graph, input, name)
  local desc = graph:new_operation("LogicalNot", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.squared_difference(graph, a, b, name, dtype)
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation("SquaredDifference", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function reduction(graph, op_type, input, axes, name, dtype, keep_dims)
  local axis_op = constant(graph, axes or {}, name .. "/axes", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("Tidx", "int32")
  desc:set_bool("keep_dims", keep_dims and true or false)
  return desc:finish()
end

local function bool_reduction(graph, op_type, input, axes, name, dtype,
    keep_dims)
  local value_dtype = dtype and dtype_name(dtype) or
    (type(input) == "table" and input.dtype) or "bool"
  local axis_op = constant(graph, axes or {}, name .. "/axes", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", "int32")
  desc:set_bool("keep_dims", keep_dims and true or false)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

local function add_output(graph, op_type, a, b, name, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", dtype)
  local output = desc:finish()
  output.dtype = dtype
  return output
end

function Ops.add_n(graph, inputs, name, dtype)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("add_n expects a non-empty input list", 3)
  end
  name = name or "add_n"
  local value_dtype = input_dtype(inputs[1], dtype)
  local desc = graph:new_operation("AddN", name)
  desc:add_inputs(inputs)
  desc:set_type("T", value_dtype)
  desc:set_int("N", #inputs)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.reduce_logsumexp(graph, input, axes, name, dtype, keep_dims)
  axes = axes or {}
  if type(axes) ~= "table" then
    error("reduce_logsumexp expects an axes table", 3)
  end
  for _, axis in ipairs(axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("reduce_logsumexp axes must be integers", 3)
    end
  end
  name = name or "reduce_logsumexp"
  local value_dtype = input_dtype(input, dtype)
  local maximum = Ops.reduce_max(graph, input, axes, name .. "/max",
    value_dtype, true)
  local centered = add_output(graph, "Sub", input, maximum,
    name .. "/centered", value_dtype)
  local exponential = Ops.exp(graph, centered, name .. "/exp", value_dtype)
  local total = Ops.reduce_sum(graph, exponential, axes, name .. "/sum",
    value_dtype, keep_dims)
  local logarithm = Ops.log(graph, total, name .. "/log", value_dtype)
  local reduced_max = keep_dims and maximum or Ops.reduce_max(graph, input,
    axes, name .. "/reduced_max", value_dtype, false)
  return add_output(graph, "AddV2", logarithm, reduced_max, name, value_dtype)
end

function Ops.reduce_mean(graph, input, axes, name, dtype, keep_dims)
  return reduction(graph, "Mean", input, axes, name, dtype, keep_dims)
end

function Ops.reduce_sum(graph, input, axes, name, dtype, keep_dims)
  return reduction(graph, "Sum", input, axes, name, dtype, keep_dims)
end

function Ops.reduce_prod(graph, input, axes, name, dtype, keep_dims)
  return reduction(graph, "Prod", input, axes, name, dtype, keep_dims)
end

function Ops.reduce_max(graph, input, axes, name, dtype, keep_dims)
  return reduction(graph, "Max", input, axes, name, dtype, keep_dims)
end

function Ops.reduce_min(graph, input, axes, name, dtype, keep_dims)
  return reduction(graph, "Min", input, axes, name, dtype, keep_dims)
end

function Ops.reduce_all(graph, input, axes, name, dtype, keep_dims)
  return bool_reduction(graph, "All", input, axes, name, dtype, keep_dims)
end

function Ops.reduce_any(graph, input, axes, name, dtype, keep_dims)
  return bool_reduction(graph, "Any", input, axes, name, dtype, keep_dims)
end

local function variance_axes(axes, label)
  axes = axes or {}
  if type(axes) ~= "table" then
    error(label .. " expects an axes table", 3)
  end
  for _, axis in ipairs(axes) do
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error(label .. " axes must be integers", 3)
    end
  end
  return axes
end

function Ops.reduce_variance(graph, input, axes, name, dtype, keep_dims)
  axes = variance_axes(axes, "reduce_variance")
  name = name or "reduce_variance"
  local value_dtype = input_dtype(input, dtype)
  local mean = Ops.reduce_mean(graph, input, axes, name .. "/mean",
    value_dtype, true)
  local squared = Ops.squared_difference(graph, input, mean,
    name .. "/squared", value_dtype)
  local variance = Ops.reduce_mean(graph, squared, axes,
    name .. "/variance", value_dtype, keep_dims)
  variance.dtype = value_dtype
  return variance
end

function Ops.reduce_stddev(graph, input, axes, name, dtype, keep_dims)
  axes = variance_axes(axes, "reduce_stddev")
  name = name or "reduce_stddev"
  local value_dtype = input_dtype(input, dtype)
  local variance = Ops.reduce_variance(graph, input, axes, name .. "/variance",
    value_dtype, keep_dims)
  local output = Ops.sqrt(graph, variance, name .. "/sqrt", value_dtype)
  output.dtype = value_dtype
  return output
end

local function square_value(graph, input, name, dtype)
  local desc = graph:new_operation("Square", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  local output = desc:finish()
  output.dtype = dtype
  return output
end

function Ops.norm(graph, input, axes, ord, name, dtype, keep_dims)
  axes = variance_axes(axes, "norm")
  ord = string.lower(ord or "l2")
  name = name or "norm"
  local value_dtype = input_dtype(input, dtype)
  local output
  if ord == "l1" or ord == "manhattan" then
    local absolute = Ops.abs(graph, input, name .. "/abs")
    output = Ops.reduce_sum(graph, absolute, axes, name, value_dtype, keep_dims)
  elseif ord == "l2" or ord == "euclidean" or ord == "fro" then
    local squared = square_value(graph, input, name .. "/square", value_dtype)
    local total = Ops.reduce_sum(graph, squared, axes, name .. "/sum",
      value_dtype, keep_dims)
    output = Ops.sqrt(graph, total, name, value_dtype)
  else
    error("norm ord must be l1, l2, euclidean, manhattan, or fro", 3)
  end
  output.dtype = value_dtype
  return output
end

function Ops.l2_normalize(graph, input, axis, name, dtype, epsilon)
  if type(axis) == "number" then axis = { axis } end
  local axes = variance_axes(axis or { 0 }, "l2_normalize")
  name = name or "l2_normalize"
  local value_dtype = input_dtype(input, dtype)
  local norm = Ops.norm(graph, input, axes, "l2", name .. "/norm",
    value_dtype, true)
  local epsilon_op = constant(graph, epsilon or 1e-12,
    name .. "/epsilon", value_dtype)
  local denominator = Ops.maximum(graph, norm, epsilon_op,
    name .. "/maximum", value_dtype)
  denominator.dtype = value_dtype
  local output = Ops.div(graph, input, denominator, name, value_dtype)
  output.dtype = value_dtype
  return output
end

function Ops.global_norm(graph, tensors, name, dtype)
  if type(tensors) ~= "table" or #tensors == 0 then
    error("global_norm expects a non-empty tensor list", 3)
  end
  name = name or "global_norm"
  local value_dtype = input_dtype(tensors[1], dtype)
  local tf = require("tensorflow")
  local total
  for i, tensor in ipairs(tensors) do
    local shape = graph:shape(tensor)
    if shape == nil then
      error("global_norm requires tensors with static rank", 3)
    end
    local axes = {}
    for axis = 1, #shape do axes[axis] = axis - 1 end
    local squared = tf.square(graph, tensor, name .. "/squared_" .. i,
      value_dtype)
    local sum = Ops.reduce_sum(graph, squared, axes, name .. "/sum_" .. i,
      value_dtype)
    total = total == nil and sum or tf.add(graph, total, sum,
      name .. "/total_" .. i, value_dtype)
  end
  return Ops.sqrt(graph, total, name, value_dtype)
end

local function unique_outputs(result, name, value_dtype, index_dtype, count)
  local outputs = {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = index_dtype },
  }
  if count then
    outputs[3] = { oper = result.oper, index = 2, name = name .. ":2",
      dtype = index_dtype }
  end
  return outputs
end

function Ops.unique(graph, input, name, dtype, out_idx)
  name = name or "unique"
  local value_dtype = input_dtype(input, dtype)
  local index_dtype = dtype_name(out_idx or "int32")
  local desc = graph:new_operation("Unique", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("out_idx", index_dtype)
  return unique_outputs(desc:finish(), name, value_dtype, index_dtype, false)
end

function Ops.unique_with_counts(graph, input, name, dtype, out_idx)
  name = name or "unique_with_counts"
  local value_dtype = input_dtype(input, dtype)
  local index_dtype = dtype_name(out_idx or "int32")
  local desc = graph:new_operation("UniqueWithCounts", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("out_idx", index_dtype)
  return unique_outputs(desc:finish(), name, value_dtype, index_dtype, true)
end

function Ops.sequence_mask(graph, lengths, maxlen, name, dtype)
  if type(maxlen) ~= "number" or maxlen % 1 ~= 0 or maxlen < 1 then
    error("sequence_mask maxlen must be a positive integer", 3)
  end
  name = name or "sequence_mask"
  local length_dtype = dtype_name(lengths.dtype or "int32")
  if length_dtype ~= "int32" then
    lengths = Ops.cast(graph, lengths, length_dtype, "int32",
      name .. "/lengths_int32")
  end
  local positions = Ops.range(graph, 0, maxlen, 1, name .. "/range", "int32")
  positions = Ops.expand_dims(graph, positions, 0, name .. "/positions",
    "int32")
  positions.dtype = "int32"
  local expanded = Ops.expand_dims(graph, lengths, 1, name .. "/lengths",
    "int32")
  expanded.dtype = "int32"
  local condition = Ops.less(graph, positions, expanded, name .. "/less")
  local mask_dtype = dtype_name(dtype or "float32")
  local output = Ops.cast(graph, condition, "bool", mask_dtype, name)
  output.dtype = mask_dtype
  return output
end

function Ops.histogram_fixed_width(graph, values, value_range, nbins, name,
    dtype)
  name = name or "histogram_fixed_width"
  if type(nbins) ~= "number" or nbins % 1 ~= 0 or nbins < 1 then
    error("histogram_fixed_width nbins must be a positive integer", 3)
  end
  local value_dtype = input_dtype(values, nil)
  local result_dtype = dtype_name(dtype or "int32")
  if result_dtype ~= "int32" and result_dtype ~= "int64" then
    error("histogram_fixed_width dtype must be int32 or int64", 3)
  end
  local range_op = type(value_range) == "table" and
    constant(graph, value_range, name .. "/range", value_dtype) or value_range
  local desc = graph:new_operation("HistogramFixedWidth", name)
  desc:add_input(values)
  desc:add_input(range_op)
  desc:add_input(constant(graph, nbins, name .. "/nbins", "int32"))
  desc:set_type("T", value_dtype)
  desc:set_type("dtype", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.bincount(graph, values, size, weights, name, dtype)
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error("bincount expects a positive integer size", 3)
  end
  name = name or "bincount"
  local values_dtype = input_dtype(values, nil)
  local values_op = values
  if values_dtype ~= "int32" then
    values_op = Ops.cast(graph, values, values_dtype, "int32",
      name .. "/values")
  end
  local weight_dtype = dtype_name(dtype or
    (type(weights) == "table" and weights.dtype) or "int32")
  local size_op = constant(graph, size, name .. "/size", "int32")
  local weights_op
  if weights == nil then
    weights_op = constant(graph, 1, name .. "/weights", weight_dtype)
  elseif type(weights) == "table" and weights.oper ~= nil then
    weights_op = weights
  else
    weights_op = constant(graph, weights, name .. "/weights", weight_dtype)
  end
  local desc = graph:new_operation("Bincount", name)
  desc:add_input(values_op)
  desc:add_input(size_op)
  desc:add_input(weights_op)
  desc:set_type("T", weight_dtype)
  local output = desc:finish()
  output.dtype = weight_dtype
  return output
end

function Ops.dense_bincount(graph, input, size, weights, name, options)
  name = name or "dense_bincount"
  options = options or {}
  local index_dtype = dtype_name(input_dtype(input, nil) == "float32" and
    "int32" or input_dtype(input, "int32"))
  if index_dtype ~= "int32" and index_dtype ~= "int64" then
    index_dtype = "int32"
  end
  local input_op = input
  if input_dtype(input, nil) ~= index_dtype then
    input_op = Ops.cast(graph, input, input_dtype(input, nil), index_dtype,
      name .. "/input")
  end
  local size_op = size
  if type(size) ~= "table" or size.dtype == nil then
    size_op = constant(graph, size, name .. "/size", index_dtype)
  end
  local weight_dtype = dtype_name(options.dtype or
    (type(weights) == "table" and weights.dtype) or "int32")
  local weights_op = weights
  if type(weights) ~= "table" or weights.dtype == nil then
    weights_op = constant(graph, weights or 1, name .. "/weights",
      weight_dtype)
  end
  local desc = graph:new_operation("DenseBincount", name)
  desc:add_input(input_op)
  desc:add_input(size_op)
  desc:add_input(weights_op)
  desc:set_type("Tidx", index_dtype)
  desc:set_type("T", weight_dtype)
  desc:set_bool("binary_output", options.binary_output == true)
  local output = desc:finish()
  output.dtype = weight_dtype
  return output
end

local function unique_v2_op(graph, op_type, input, axis, name, dtype, out_idx)
  name = name or op_type:lower()
  local value_dtype = input_dtype(input, dtype)
  local index_dtype = dtype_name(out_idx or "int32")
  local axis_op = axis
  if type(axis) ~= "table" or axis.dtype == nil then
    axis_op = constant(graph, { axis or 0 }, name .. "/axis", "int64")
  end
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Taxis", "int64")
  desc:set_type("out_idx", index_dtype)
  local result = desc:finish()
  local outputs = {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = index_dtype },
  }
  if op_type == "UniqueWithCountsV2" then
    outputs[3] = { oper = result.oper, index = 2, name = name .. ":2",
      dtype = index_dtype }
  end
  return outputs
end

function Ops.unique_v2(graph, input, axis, name, dtype, out_idx)
  return unique_v2_op(graph, "UniqueV2", input, axis, name, dtype, out_idx)
end

function Ops.unique_with_counts_v2(graph, input, axis, name, dtype, out_idx)
  return unique_v2_op(graph, "UniqueWithCountsV2", input, axis, name, dtype,
    out_idx)
end

local function segment_indices_dtype(indices, explicit)
  return dtype_name(explicit or
    (type(indices) == "table" and indices.dtype) or "int32")
end

local function segment_reduction(graph, op_type, data, segment_ids, name, dtype,
    indices_dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(data, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(data)
  desc:add_input(segment_ids)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindices", segment_indices_dtype(segment_ids, indices_dtype))
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.segment_sum(graph, data, segment_ids, name, dtype, indices_dtype)
  return segment_reduction(graph, "SegmentSum", data, segment_ids, name,
    dtype, indices_dtype)
end

function Ops.segment_mean(graph, data, segment_ids, name, dtype, indices_dtype)
  return segment_reduction(graph, "SegmentMean", data, segment_ids, name,
    dtype, indices_dtype)
end

function Ops.segment_min(graph, data, segment_ids, name, dtype, indices_dtype)
  return segment_reduction(graph, "SegmentMin", data, segment_ids, name,
    dtype, indices_dtype)
end

function Ops.segment_max(graph, data, segment_ids, name, dtype, indices_dtype)
  return segment_reduction(graph, "SegmentMax", data, segment_ids, name,
    dtype, indices_dtype)
end

function Ops.segment_prod(graph, data, segment_ids, name, dtype, indices_dtype)
  return segment_reduction(graph, "SegmentProd", data, segment_ids, name,
    dtype, indices_dtype)
end

local function sparse_segment(graph, op_type, data, indices, segment_ids, name,
    dtype)
  name = name or op_type:lower()
  local value_dtype = input_dtype(data, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(data)
  desc:add_input(indices)
  desc:add_input(segment_ids)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", segment_indices_dtype(indices, nil))
  desc:set_type("Tsegmentids", segment_indices_dtype(segment_ids, nil))
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_segment_sum(graph, data, indices, segment_ids, name, dtype)
  return sparse_segment(graph, "SparseSegmentSum", data, indices, segment_ids,
    name, dtype)
end

function Ops.sparse_segment_mean(graph, data, indices, segment_ids, name,
    dtype)
  return sparse_segment(graph, "SparseSegmentMean", data, indices, segment_ids,
    name, dtype)
end

function Ops.sparse_segment_sqrt_n(graph, data, indices, segment_ids, name,
    dtype)
  return sparse_segment(graph, "SparseSegmentSqrtN", data, indices,
    segment_ids, name, dtype)
end

local function sparse_segment_num(graph, op_type, data, indices, segment_ids,
    num_segments, name, dtype)
  if type(num_segments) ~= "number" or num_segments % 1 ~= 0 or
      num_segments < 1 then
    error(op_type:lower() .. " num_segments must be a positive integer", 3)
  end
  name = name or op_type:lower()
  local value_dtype = input_dtype(data, dtype)
  local num_op = constant(graph, num_segments, name .. "/num_segments",
    "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(data)
  desc:add_input(indices)
  desc:add_input(segment_ids)
  desc:add_input(num_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tidx", segment_indices_dtype(indices, nil))
  desc:set_type("Tsegmentids", segment_indices_dtype(segment_ids, nil))
  desc:set_type("Tnumsegments", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.sparse_segment_sum_with_num_segments(graph, data, indices,
    segment_ids, num_segments, name, dtype)
  return sparse_segment_num(graph, "SparseSegmentSumWithNumSegments", data,
    indices, segment_ids, num_segments, name, dtype)
end

function Ops.sparse_segment_mean_with_num_segments(graph, data, indices,
    segment_ids, num_segments, name, dtype)
  return sparse_segment_num(graph, "SparseSegmentMeanWithNumSegments", data,
    indices, segment_ids, num_segments, name, dtype)
end

function Ops.sparse_segment_sqrt_n_with_num_segments(graph, data, indices,
    segment_ids, num_segments, name, dtype)
  return sparse_segment_num(graph, "SparseSegmentSqrtNWithNumSegments", data,
    indices, segment_ids, num_segments, name, dtype)
end

local function unsorted_segment_reduction(graph, op_type, data, segment_ids,
    num_segments, name, dtype, indices_dtype)
  if type(num_segments) ~= "number" or num_segments % 1 ~= 0 or
      num_segments < 1 then
    error(op_type:lower() .. " num_segments must be a positive integer", 3)
  end
  name = name or op_type:lower()
  local value_dtype = input_dtype(data, dtype)
  local num_op = constant(graph, num_segments, name .. "/num_segments",
    "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(data)
  desc:add_input(segment_ids)
  desc:add_input(num_op)
  desc:set_type("T", value_dtype)
  desc:set_type("Tindices", segment_indices_dtype(segment_ids, indices_dtype))
  desc:set_type("Tnumsegments", "int32")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.unsorted_segment_sum(graph, data, segment_ids, num_segments, name,
    dtype, indices_dtype)
  return unsorted_segment_reduction(graph, "UnsortedSegmentSum", data,
    segment_ids, num_segments, name, dtype, indices_dtype)
end

function Ops.unsorted_segment_min(graph, data, segment_ids, num_segments, name,
    dtype, indices_dtype)
  return unsorted_segment_reduction(graph, "UnsortedSegmentMin", data,
    segment_ids, num_segments, name, dtype, indices_dtype)
end

function Ops.unsorted_segment_max(graph, data, segment_ids, num_segments, name,
    dtype, indices_dtype)
  return unsorted_segment_reduction(graph, "UnsortedSegmentMax", data,
    segment_ids, num_segments, name, dtype, indices_dtype)
end

function Ops.unsorted_segment_prod(graph, data, segment_ids, num_segments,
    name, dtype, indices_dtype)
  return unsorted_segment_reduction(graph, "UnsortedSegmentProd", data,
    segment_ids, num_segments, name, dtype, indices_dtype)
end

function Ops.unsorted_segment_join(graph, inputs, segment_ids, num_segments,
    separator, name, indices_dtype)
  local input_dtype_value = type(inputs) == "table" and inputs.dtype or "string"
  if input_dtype_value ~= "string" then
    error("unsorted_segment_join expects string inputs", 3)
  end
  if type(separator) ~= "string" then
    error("unsorted_segment_join separator must be a string", 3)
  end
  if type(num_segments) ~= "number" or num_segments % 1 ~= 0 or
      num_segments < 1 then
    error("unsorted_segment_join num_segments must be a positive integer", 3)
  end
  name = name or "unsorted_segment_join"
  local num_op = constant(graph, num_segments, name .. "/num_segments",
    "int32")
  local desc = graph:new_operation("UnsortedSegmentJoin", name)
  desc:add_input(inputs)
  desc:add_input(segment_ids)
  desc:add_input(num_op)
  desc:set_string("separator", separator)
  desc:set_type("Tindices", segment_indices_dtype(segment_ids, indices_dtype))
  desc:set_type("Tnumsegments", "int32")
  local output = desc:finish()
  output.dtype = "string"
  return output
end

local function string_unit(unit)
  unit = unit or "BYTE"
  if unit ~= "BYTE" and unit ~= "UTF8_CHAR" then
    error("string unit must be BYTE or UTF8_CHAR", 3)
  end
  return unit
end

local function string_dtype(input)
  return type(input) == "table" and input.dtype or "string"
end

function Ops.string_length(graph, input, name, unit)
  if string_dtype(input) ~= "string" then
    error("string_length expects a string input", 3)
  end
  name = name or "string_length"
  local desc = graph:new_operation("StringLength", name)
  desc:add_input(input)
  desc:set_string("unit", string_unit(unit))
  local output = desc:finish()
  output.dtype = "int32"
  return output
end

function Ops.substr(graph, input, pos, len, name, unit)
  if string_dtype(input) ~= "string" then
    error("substr expects a string input", 3)
  end
  if type(pos) ~= "number" or pos % 1 ~= 0 then
    error("substr position must be an integer", 3)
  end
  if type(len) ~= "number" or len % 1 ~= 0 then
    error("substr length must be an integer", 3)
  end
  name = name or "substr"
  local position = constant(graph, pos, name .. "/position", "int32")
  local length = constant(graph, len, name .. "/length", "int32")
  local desc = graph:new_operation("Substr", name)
  desc:add_input(input)
  desc:add_input(position)
  desc:add_input(length)
  desc:set_type("T", "int32")
  desc:set_string("unit", string_unit(unit))
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.string_to_number(graph, input, name, out_dtype)
  if string_dtype(input) ~= "string" then
    error("string_to_number expects a string input", 3)
  end
  name = name or "string_to_number"
  local output_dtype = dtype_name(out_dtype or "float32")
  local desc = graph:new_operation("StringToNumber", name)
  desc:add_input(input)
  desc:set_type("out_type", output_dtype)
  local output = desc:finish()
  output.dtype = output_dtype
  return output
end

function Ops.bitcast(graph, input, out_dtype, name, dtype)
  name = name or "bitcast"
  local value_dtype = input_dtype(input, dtype)
  local result_dtype = dtype_name(out_dtype)
  local desc = graph:new_operation("Bitcast", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_type("type", result_dtype)
  local output = desc:finish()
  output.dtype = result_dtype
  return output
end

function Ops.approximate_equal(graph, a, b, name, tolerance, dtype)
  name = name or "approximate_equal"
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation("ApproximateEqual", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  desc:set_float("tolerance", tolerance or 1e-5)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.identity_n(graph, inputs, name, dtype)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("identity_n expects a non-empty input list", 3)
  end
  name = name or "identity_n"
  local types = {}
  for i, input in ipairs(inputs) do
    types[i] = input_dtype(input, i == 1 and dtype or nil)
  end
  local desc = graph:new_operation("IdentityN", name)
  desc:add_inputs(inputs)
  desc:set_type_list("T", types)
  local result = desc:finish()
  local outputs = {}
  for i = 1, #inputs do
    outputs[i] = {
      oper = result.oper,
      index = i - 1,
      name = name .. ":" .. (i - 1),
      dtype = types[i],
    }
  end
  return outputs
end

function Ops.prevent_gradient(graph, input, message, name, dtype)
  name = name or "prevent_gradient"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("PreventGradient", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_string("message", message or "prevent gradient")
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.serialize_tensor(graph, tensor, name)
  name = name or "serialize_tensor"
  local value_dtype = input_dtype(tensor, nil)
  local desc = graph:new_operation("SerializeTensor", name)
  desc:add_input(tensor)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.parse_tensor(graph, serialized, name, dtype)
  name = name or "parse_tensor"
  if input_dtype(serialized, nil) ~= "string" then
    error("parse_tensor expects a serialized string tensor", 3)
  end
  local value_dtype = dtype_name(dtype or "float32")
  local desc = graph:new_operation("ParseTensor", name)
  desc:add_input(serialized)
  desc:set_type("out_type", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.decode_compressed(graph, input, compression_type, name)
  if string_dtype(input) ~= "string" then
    error("decode_compressed expects a string input", 3)
  end
  name = name or "decode_compressed"
  local desc = graph:new_operation("DecodeCompressed", name)
  desc:add_input(input)
  desc:set_string("compression_type", compression_type or "")
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.decode_json_example(graph, input, name)
  if string_dtype(input) ~= "string" then
    error("decode_json_example expects a string input", 3)
  end
  name = name or "decode_json_example"
  local desc = graph:new_operation("DecodeJSONExample", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.encode_base64(graph, input, name, pad)
  if string_dtype(input) ~= "string" then
    error("encode_base64 expects a string input", 3)
  end
  name = name or "encode_base64"
  local desc = graph:new_operation("EncodeBase64", name)
  desc:add_input(input)
  desc:set_bool("pad", pad ~= false)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.decode_base64(graph, input, name)
  if string_dtype(input) ~= "string" then
    error("decode_base64 expects a string input", 3)
  end
  name = name or "decode_base64"
  local desc = graph:new_operation("DecodeBase64", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.string_lower(graph, input, name)
  if string_dtype(input) ~= "string" then
    error("string_lower expects a string input", 3)
  end
  name = name or "string_lower"
  local desc = graph:new_operation("StringLower", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.string_upper(graph, input, name)
  if string_dtype(input) ~= "string" then
    error("string_upper expects a string input", 3)
  end
  name = name or "string_upper"
  local desc = graph:new_operation("StringUpper", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.regex_replace(graph, input, pattern, rewrite, replace_global, name)
  if string_dtype(input) ~= "string" then
    error("regex_replace expects a string input", 3)
  end
  if type(pattern) ~= "string" or type(rewrite) ~= "string" then
    error("regex_replace pattern and rewrite must be strings", 3)
  end
  name = name or "regex_replace"
  local pattern_op = constant(graph, pattern, name .. "/pattern", "string")
  local rewrite_op = constant(graph, rewrite, name .. "/rewrite", "string")
  local desc = graph:new_operation("RegexReplace", name)
  desc:add_input(input)
  desc:add_input(pattern_op)
  desc:add_input(rewrite_op)
  desc:set_bool("replace_global", replace_global ~= false)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.regex_full_match(graph, input, pattern, name)
  if string_dtype(input) ~= "string" then
    error("regex_full_match expects a string input", 3)
  end
  if type(pattern) ~= "string" then
    error("regex_full_match pattern must be a string", 3)
  end
  name = name or "regex_full_match"
  local pattern_op = constant(graph, pattern, name .. "/pattern", "string")
  local desc = graph:new_operation("RegexFullMatch", name)
  desc:add_input(input)
  desc:add_input(pattern_op)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.static_regex_replace(graph, input, pattern, rewrite,
    replace_global, name)
  if string_dtype(input) ~= "string" then
    error("static_regex_replace expects a string input", 3)
  end
  if type(pattern) ~= "string" or type(rewrite) ~= "string" then
    error("static_regex_replace pattern and rewrite must be strings", 3)
  end
  name = name or "static_regex_replace"
  local desc = graph:new_operation("StaticRegexReplace", name)
  desc:add_input(input)
  desc:set_string("pattern", pattern)
  desc:set_string("rewrite", rewrite)
  desc:set_bool("replace_global", replace_global ~= false)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.static_regex_full_match(graph, input, pattern, name)
  if string_dtype(input) ~= "string" then
    error("static_regex_full_match expects a string input", 3)
  end
  if type(pattern) ~= "string" then
    error("static_regex_full_match pattern must be a string", 3)
  end
  name = name or "static_regex_full_match"
  local desc = graph:new_operation("StaticRegexFullMatch", name)
  desc:add_input(input)
  desc:set_string("pattern", pattern)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.string_join(graph, inputs, separator, name)
  if type(inputs) ~= "table" or #inputs == 0 then
    error("string_join expects a non-empty input list", 3)
  end
  for i, input in ipairs(inputs) do
    if string_dtype(input) ~= "string" then
      error("string_join input " .. i .. " must be a string", 3)
    end
  end
  if separator ~= nil and type(separator) ~= "string" then
    error("string_join separator must be a string", 3)
  end
  name = name or "string_join"
  local desc = graph:new_operation("StringJoin", name)
  desc:add_inputs(inputs)
  desc:set_int("N", #inputs)
  desc:set_string("separator", separator or "")
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.reduce_join(graph, input, axis, name, separator, keep_dims)
  if string_dtype(input) ~= "string" then
    error("reduce_join expects a string input", 3)
  end
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("reduce_join axis must be an integer", 3)
  end
  if separator ~= nil and type(separator) ~= "string" then
    error("reduce_join separator must be a string", 3)
  end
  name = name or "reduce_join"
  local axis_op = constant(graph, axis, name .. "/axis", "int32")
  local desc = graph:new_operation("ReduceJoin", name)
  desc:add_input(input)
  desc:add_input(axis_op)
  desc:set_bool("keep_dims", keep_dims == true)
  desc:set_string("separator", separator or "")
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.ngrams(graph, data, data_splits, ngram_widths, name, options)
  if string_dtype(data) ~= "string" then
    error("ngrams expects string data", 3)
  end
  local splits_dtype = input_dtype(data_splits, nil)
  if splits_dtype ~= "int32" and splits_dtype ~= "int64" then
    error("ngrams data_splits must be int32 or int64", 3)
  end
  if type(ngram_widths) ~= "table" or #ngram_widths == 0 then
    error("ngrams expects a non-empty width list", 3)
  end
  for i, width in ipairs(ngram_widths) do
    if type(width) ~= "number" or width % 1 ~= 0 or width < 1 then
      error("ngrams widths must be positive integers (index " ..
        tostring(i) .. ")", 3)
    end
  end
  options = options or {}
  name = name or "ngrams"
  local pad_width = options.pad_width or 0
  if type(pad_width) ~= "number" or pad_width % 1 ~= 0 or pad_width < 0 then
    error("ngrams pad_width must be a non-negative integer", 3)
  end
  local desc = graph:new_operation("StringNGrams", name)
  desc:add_input(data)
  desc:add_input(data_splits)
  desc:set_string("separator", options.separator or " ")
  desc:set_int_list("ngram_widths", ngram_widths)
  desc:set_string("left_pad", options.left_pad or "")
  desc:set_string("right_pad", options.right_pad or "")
  desc:set_int("pad_width", pad_width)
  desc:set_bool("preserve_short_sequences",
    options.preserve_short_sequences == true)
  desc:set_type("Tsplits", splits_dtype)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "string" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = splits_dtype },
  }
end

function Ops.string_format(graph, template, inputs, name, options)
  options = options or {}
  if type(template) ~= "string" then
    error("string_format template must be a string", 3)
  end
  if type(inputs) ~= "table" or #inputs == 0 then
    error("string_format expects a non-empty input list", 3)
  end
  local placeholder = options.placeholder or "%d"
  local summarize = options.summarize or 3
  if type(placeholder) ~= "string" then
    error("string_format placeholder must be a string", 3)
  end
  if type(summarize) ~= "number" or summarize % 1 ~= 0 or summarize < 0 then
    error("string_format summarize must be a non-negative integer", 3)
  end
  name = name or "string_format"
  local desc = graph:new_operation("StringFormat", name)
  desc:add_inputs(inputs)
  desc:set_string("template", template)
  desc:set_string("placeholder", placeholder)
  desc:set_int("summarize", summarize)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.bucketize(graph, input, boundaries, name, dtype)
  name = name or "bucketize"
  local value_dtype = input_dtype(input, dtype)
  local desc = graph:new_operation("Bucketize", name)
  desc:add_input(input)
  desc:set_type("T", value_dtype)
  desc:set_float_list("boundaries", boundaries)
  local output = desc:finish()
  output.dtype = "int32"
  return output
end

function Ops.string_split(graph, input, separator, skip_empty, name)
  if string_dtype(input) ~= "string" then
    error("string_split expects a string input", 3)
  end
  if type(separator) ~= "string" then
    error("string_split separator must be a string", 3)
  end
  name = name or "string_split"
  local separator_op = constant(graph, separator, name .. "/separator",
    "string")
  local desc = graph:new_operation("StringSplit", name)
  desc:add_input(input)
  desc:add_input(separator_op)
  desc:set_bool("skip_empty", skip_empty ~= false)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "string" },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.string_split_v2(graph, input, separator, maxsplit, name)
  if string_dtype(input) ~= "string" then
    error("string_split_v2 expects a string input", 3)
  end
  if type(separator) ~= "string" then
    error("string_split_v2 separator must be a string", 3)
  end
  name = name or "string_split_v2"
  local sep_op = constant(graph, separator, name .. "/separator", "string")
  local desc = graph:new_operation("StringSplitV2", name)
  desc:add_input(input)
  desc:add_input(sep_op)
  desc:set_int("maxsplit", maxsplit or -1)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "string" },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.bytes_split(graph, input, name)
  name = name or "bytes_split"
  local split = Ops.string_split(graph, input, "", false, name .. "/split")
  return split[2]
end

function Ops.unicode_decode(graph, input, name, dtype, options)
  if string_dtype(input) ~= "string" then
    error("unicode_decode expects a string input", 3)
  end
  options = options or {}
  name = name or "unicode_decode"
  local value_dtype = dtype_name(dtype or "int32")
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("unicode_decode dtype must be int32 or int64", 3)
  end
  local errors = options.errors or "replace"
  if errors ~= "strict" and errors ~= "replace" and errors ~= "ignore" then
    error("unicode_decode errors must be strict, replace, or ignore", 3)
  end
  local replacement = options.replacement_char or 65533
  if type(replacement) ~= "number" or replacement % 1 ~= 0 then
    error("unicode_decode replacement_char must be an integer", 3)
  end
  local desc = graph:new_operation("UnicodeDecode", name)
  desc:add_input(input)
  desc:set_string("input_encoding", "UTF-8")
  desc:set_string("errors", errors)
  desc:set_int("replacement_char", replacement)
  desc:set_bool("replace_control_characters",
    options.replace_control_characters == true)
  desc:set_type("Tsplits", "int32")
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int32" },
    { oper = result.oper, index = 1, name = name .. ":1",
      dtype = value_dtype },
  }
end

function Ops.unicode_script(graph, input, name)
  name = name or "unicode_script"
  local desc = graph:new_operation("UnicodeScript", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "int32"
  return output
end

function Ops.unicode_decode_with_offsets(graph, input, name, dtype, options)
  if string_dtype(input) ~= "string" then
    error("unicode_decode_with_offsets expects a string input", 3)
  end
  options = options or {}
  name = name or "unicode_decode_with_offsets"
  local value_dtype = dtype_name(dtype or "int32")
  local errors = options.errors or "replace"
  local replacement = options.replacement_char or 65533
  local desc = graph:new_operation("UnicodeDecodeWithOffsets", name)
  desc:add_input(input)
  desc:set_string("input_encoding", "UTF-8")
  desc:set_string("errors", errors)
  desc:set_int("replacement_char", replacement)
  desc:set_bool("replace_control_characters",
    options.replace_control_characters == true)
  desc:set_type("Tsplits", "int64")
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0", dtype = "int64" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = value_dtype },
    { oper = result.oper, index = 2, name = name .. ":2", dtype = "int64" },
  }
end

function Ops.unsorted_segment_join(graph, inputs, segment_ids, num_segments,
    separator, name)
  name = name or "unsorted_segment_join"
  local desc = graph:new_operation("UnsortedSegmentJoin", name)
  desc:add_input(inputs)
  desc:add_input(segment_ids)
  desc:add_input(constant(graph, num_segments, name .. "/num_segments",
    "int32"))
  desc:set_string("separator", separator or "")
  desc:set_type("Tindices", "int32")
  desc:set_type("Tnumsegments", "int32")
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.unicode_split(graph, input, name, options)
  name = name or "unicode_split"
  local decoded = Ops.unicode_decode(graph, input, name .. "/decode", nil,
    options)
  local row_splits, values = decoded[1], decoded[2]
  local one = constant(graph, 1, name .. "/one", "int32")
  local shape_vec = Ops.shape(graph, row_splits, name .. "/shape", "int32")
  local length = Ops.squeeze(graph, Ops.slice(graph, shape_vec, { 0 }, { 1 },
    name .. "/length_slice", "int32"), 0, name .. "/length", "int32")
  local index = require("tensorflow").sub(graph, length, one,
    name .. "/index", "int32")
  local tail = Ops.gather(graph, row_splits, index, 0, name .. "/tail",
    "int32", "int32")
  local limit = require("tensorflow").add(graph, tail, one,
    name .. "/limit", "int32")
  local desc = graph:new_operation("Range", name .. "/splits")
  desc:add_input(constant(graph, 0, name .. "/start", "int32"))
  desc:add_input(limit)
  desc:add_input(one)
  desc:set_type("Tidx", "int32")
  local splits = desc:finish()
  splits.dtype = "int32"
  local characters = Ops.unicode_encode(graph, values, splits, name, options)
  return { characters, row_splits }
end

function Ops.unicode_encode(graph, input_values, input_splits, name, options)
  options = options or {}
  name = name or "unicode_encode"
  local value_dtype = input_dtype(input_values, nil)
  if value_dtype ~= "int32" and value_dtype ~= "int64" then
    error("unicode_encode expects int32 or int64 code points", 3)
  end
  local splits_dtype = input_dtype(input_splits, nil)
  if splits_dtype ~= "int32" and splits_dtype ~= "int64" then
    error("unicode_encode splits must be int32 or int64", 3)
  end
  local errors = options.errors or "replace"
  if errors ~= "strict" and errors ~= "replace" and errors ~= "ignore" then
    error("unicode_encode errors must be strict, replace, or ignore", 3)
  end
  local encoding = options.output_encoding or "UTF-8"
  if encoding ~= "UTF-8" and encoding ~= "UTF-16-BE" and
      encoding ~= "UTF-32-BE" then
    error("unicode_encode output_encoding is unsupported", 3)
  end
  local replacement = options.replacement_char or 65533
  if type(replacement) ~= "number" or replacement % 1 ~= 0 then
    error("unicode_encode replacement_char must be an integer", 3)
  end
  local desc = graph:new_operation("UnicodeEncode", name)
  desc:add_input(input_values)
  desc:add_input(input_splits)
  desc:set_string("errors", errors)
  desc:set_string("output_encoding", encoding)
  desc:set_int("replacement_char", replacement)
  desc:set_type("Tsplits", splits_dtype)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.unicode_transcode(graph, input, name, options)
  if string_dtype(input) ~= "string" then
    error("unicode_transcode expects a string input", 3)
  end
  options = options or {}
  name = name or "unicode_transcode"
  local input_encoding = options.input_encoding or "UTF-8"
  local output_encoding = options.output_encoding or "UTF-8"
  for label, encoding in pairs({ input_encoding = input_encoding,
      output_encoding = output_encoding }) do
    if encoding ~= "UTF-8" and encoding ~= "UTF-16-BE" and
        encoding ~= "UTF-32-BE" then
      error("unicode_transcode " .. label .. " is unsupported", 3)
    end
  end
  local errors = options.errors or "replace"
  if errors ~= "strict" and errors ~= "replace" and errors ~= "ignore" then
    error("unicode_transcode errors must be strict, replace, or ignore", 3)
  end
  local replacement = options.replacement_char or 65533
  if type(replacement) ~= "number" or replacement % 1 ~= 0 then
    error("unicode_transcode replacement_char must be an integer", 3)
  end
  local desc = graph:new_operation("UnicodeTranscode", name)
  desc:add_input(input)
  desc:set_string("input_encoding", input_encoding)
  desc:set_string("output_encoding", output_encoding)
  desc:set_string("errors", errors)
  desc:set_int("replacement_char", replacement)
  desc:set_bool("replace_control_characters",
    options.replace_control_characters == true)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.as_string(graph, input, name, options)
  options = options or {}
  local precision = options.precision or -1
  local width = options.width or -1
  local fill = options.fill or ""
  if type(precision) ~= "number" or precision % 1 ~= 0 then
    error("as_string precision must be an integer", 3)
  end
  if type(width) ~= "number" or width % 1 ~= 0 then
    error("as_string width must be an integer", 3)
  end
  if type(fill) ~= "string" then
    error("as_string fill must be a string", 3)
  end
  name = name or "as_string"
  local desc = graph:new_operation("AsString", name)
  desc:add_input(input)
  desc:set_type("T", input_dtype(input, nil))
  desc:set_int("precision", precision)
  desc:set_bool("scientific", options.scientific == true)
  desc:set_bool("shortest", options.shortest == true)
  desc:set_int("width", width)
  desc:set_string("fill", fill)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.string_strip(graph, input, name)
  if string_dtype(input) ~= "string" then
    error("string_strip expects a string input", 3)
  end
  name = name or "string_strip"
  local desc = graph:new_operation("StringStrip", name)
  desc:add_input(input)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.string_to_hash_bucket(graph, input, num_buckets, name)
  name = name or "string_to_hash_bucket"
  if input_dtype(input, nil) ~= "string" then
    error("string_to_hash_bucket expects a string input", 3)
  end
  if type(num_buckets) ~= "number" or num_buckets % 1 ~= 0 or
      num_buckets < 1 then
    error("string_to_hash_bucket num_buckets must be a positive integer", 3)
  end
  local desc = graph:new_operation("StringToHashBucket", name)
  desc:add_input(input)
  desc:set_int("num_buckets", num_buckets)
  local output = desc:finish()
  output.dtype = "int64"
  return output
end

function Ops.string_to_hash_bucket_fast(graph, input, num_buckets, name)
  if string_dtype(input) ~= "string" then
    error("string_to_hash_bucket_fast expects a string input", 3)
  end
  if type(num_buckets) ~= "number" or num_buckets % 1 ~= 0 or
      num_buckets < 1 then
    error("string_to_hash_bucket_fast num_buckets must be a positive integer",
      3)
  end
  name = name or "string_to_hash_bucket_fast"
  local desc = graph:new_operation("StringToHashBucketFast", name)
  desc:add_input(input)
  desc:set_int("num_buckets", num_buckets)
  local output = desc:finish()
  output.dtype = "int64"
  return output
end

function Ops.string_to_hash_bucket_strong(graph, input, num_buckets, key, name)
  if string_dtype(input) ~= "string" then
    error("string_to_hash_bucket_strong expects a string input", 3)
  end
  if type(num_buckets) ~= "number" or num_buckets % 1 ~= 0 or
      num_buckets < 1 then
    error("string_to_hash_bucket_strong num_buckets must be positive", 3)
  end
  if type(key) ~= "table" or #key ~= 2 then
    error("string_to_hash_bucket_strong key must contain two integers", 3)
  end
  for i, value in ipairs(key) do
    if type(value) ~= "number" or value % 1 ~= 0 or value == 0 then
      error("string_to_hash_bucket_strong key[" .. i ..
        "] must be a non-zero integer", 3)
    end
  end
  name = name or "string_to_hash_bucket_strong"
  local desc = graph:new_operation("StringToHashBucketStrong", name)
  desc:add_input(input)
  desc:set_int("num_buckets", num_buckets)
  desc:set_int_list("key", key)
  local output = desc:finish()
  output.dtype = "int64"
  return output
end

function Ops.cross(graph, a, b, name, dtype)
  name = name or "cross"
  local value_dtype = input_dtype(a, dtype)
  local desc = graph:new_operation("Cross", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function Ops.one_hot(graph, indices, depth, options)
  options = options or {}
  local dtype = dtype_name(options.dtype or "float32")
  local prefix = options.name or "one_hot"
  local depth_op = constant(graph, depth, prefix .. "/depth", "int32")
  local on = constant(graph, options.on_value or 1, prefix .. "/on", dtype)
  local off = constant(graph, options.off_value or 0, prefix .. "/off", dtype)
  local desc = graph:new_operation("OneHot", prefix)
  desc:add_input(indices)
  desc:add_input(depth_op)
  desc:add_input(on)
  desc:add_input(off)
  desc:set_type("T", dtype)
  desc:set_type("TI", options.indices_dtype or "int32")
  desc:set_int("axis", options.axis or -1)
  return desc:finish()
end

local function arg_reduction(graph, op_type, input, axis, name, dtype,
    output_dtype)
  axis = axis or 0
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error(op_type:lower() .. " expects an integer axis", 3)
  end
  local dimension = constant(graph, axis, name .. "/dimension", "int32")
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:add_input(dimension)
  desc:set_type("T", dtype_name(dtype))
  desc:set_type("Tidx", "int32")
  desc:set_type("output_type", output_dtype or "int64")
  local output = desc:finish()
  output.dtype = output_dtype or "int64"
  return output
end

function Ops.argmax(graph, input, axis, name, dtype, output_dtype)
  return arg_reduction(graph, "ArgMax", input, axis, name, dtype, output_dtype)
end

function Ops.argmin(graph, input, axis, name, dtype, output_dtype)
  return arg_reduction(graph, "ArgMin", input, axis, name, dtype, output_dtype)
end

function Ops.top_k(graph, input, k, name, dtype, sorted)
  if type(k) ~= "number" or k % 1 ~= 0 or k < 1 then
    error("top_k expects a positive integer k", 3)
  end
  name = name or "top_k"
  local value_dtype = input_dtype(input, dtype)
  local k_op = constant(graph, k, name .. "/k", "int32")
  local desc = graph:new_operation("TopKV2", name)
  desc:add_input(input)
  desc:add_input(k_op)
  desc:set_type("T", value_dtype)
  desc:set_bool("sorted", sorted ~= false)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = value_dtype },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "int32" },
  }
end

local function sorted_top_k(graph, input, length, name, dtype, descending)
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 then
    error("sort length must be a positive integer", 3)
  end
  local outputs = Ops.top_k(graph, input, length, name .. "/top_k", dtype, true)
  local values, indices = outputs[1], outputs[2]
  if descending ~= true then
    values = Ops.reverse(graph, values, { 0 }, name .. "/values", dtype)
    indices = Ops.reverse(graph, indices, { 0 }, name .. "/indices")
    indices.dtype = "int32"
  end
  return values, indices
end

function Ops.sort(graph, input, length, name, dtype, descending)
  return (sorted_top_k(graph, input, length, name or "sort", dtype,
    descending))
end

function Ops.argsort(graph, input, length, name, dtype, descending)
  local _, indices = sorted_top_k(graph, input, length, name or "argsort",
    dtype, descending)
  return indices
end

function Ops.in_top_k(graph, predictions, targets, k, name, targets_dtype)
  if type(k) ~= "number" or k % 1 ~= 0 or k < 1 then
    error("in_top_k expects a positive integer k", 3)
  end
  name = name or "in_top_k"
  local target_dtype = dtype_name(targets_dtype or
    (type(targets) == "table" and targets.dtype) or "int32")
  local desc = graph:new_operation("InTopK", name)
  desc:add_input(predictions)
  desc:add_input(targets)
  desc:set_type("T", target_dtype)
  desc:set_int("k", k)
  local output = desc:finish()
  output.dtype = "bool"
  return output
end

function Ops.hann_window(graph, length, periodic, name)
  return constant(graph, Signal.window_values("hann", length, periodic, nil),
    name or "hann_window", "float32")
end

function Ops.hamming_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("hamming", length, periodic, nil),
    name or "hamming_window", "float32")
end

function Ops.kaiser_window(graph, length, beta, periodic, name)
  return constant(graph,
    Signal.window_values("kaiser", length, periodic, beta or 0),
    name or "kaiser_window", "float32")
end

function Ops.bartlett_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("bartlett", length, periodic, nil),
    name or "bartlett_window", "float32")
end

function Ops.blackman_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("blackman", length, periodic, nil),
    name or "blackman_window", "float32")
end

function Ops.gaussian_window(graph, length, stddev, name)
  return constant(graph,
    Signal.window_values("gaussian", length, false, nil, stddev or 0.5),
    name or "gaussian_window", "float32")
end

function Ops.bartlett_hann_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("bartlett_hann", length, periodic, nil),
    name or "bartlett_hann_window", "float32")
end

function Ops.bohman_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("bohman", length, periodic, nil),
    name or "bohman_window", "float32")
end

function Ops.nuttall_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("nuttall", length, periodic, nil),
    name or "nuttall_window", "float32")
end

function Ops.flat_top_window(graph, length, periodic, name)
  return constant(graph,
    Signal.window_values("flat_top", length, periodic, nil),
    name or "flat_top_window", "float32")
end

function Ops.vorbis_window(graph, length, name)
  return constant(graph, Signal.window_values("vorbis", length, false, nil),
    name or "vorbis_window", "float32")
end

local function stft_settings(signal_shape, frame_length, frame_step,
    fft_length, label)
  if type(frame_length) ~= "number" or frame_length % 1 ~= 0 or
      frame_length < 1 then
    error(label .. " frame_length must be a positive integer", 3)
  end
  if type(frame_step) ~= "number" or frame_step % 1 ~= 0 or
      frame_step < 1 then
    error(label .. " frame_step must be a positive integer", 3)
  end
  fft_length = fft_length or frame_length
  if type(fft_length) ~= "number" or fft_length % 1 ~= 0 or
      fft_length < frame_length then
    error(label .. " fft_length must be an integer >= frame_length", 3)
  end
  if signal_shape == nil or #signal_shape ~= 2 then
    error(label .. " expects a rank-2 [batch, samples] signal", 3)
  end
  local batch, samples = signal_shape[1], signal_shape[2]
  if batch < 1 or samples < frame_length then
    error(label .. " requires a static batch and enough samples", 3)
  end
  local frames = math.floor((samples - frame_length) / frame_step) + 1
  return batch, samples, frames, fft_length
end

local function stft_indices(frames, frame_length, frame_step)
  local rows = {}
  for frame = 0, frames - 1 do
    local row = {}
    for offset = 0, frame_length - 1 do
      row[#row + 1] = frame * frame_step + offset
    end
    rows[#rows + 1] = row
  end
  return rows
end

local function stft_window(frame_length, options)
  options = options or {}
  return Signal.window_values(options.window or "hann", frame_length,
    options.periodic ~= false, options.window_parameter)
end

function Ops.stft(graph, signal, frame_length, frame_step, fft_length, name,
    dtype, options)
  local tf = require("tensorflow")
  local value_dtype = input_dtype(signal, dtype)
  local shape = graph:shape(signal)
  local _, _, frames, fft = stft_settings(shape, frame_length,
    frame_step, fft_length, "stft")
  name = name or "stft"
  local indices = constant(graph, stft_indices(frames, frame_length,
    frame_step), name .. "/indices", "int32")
  local gathered = Ops.gather(graph, signal, indices, 1, name .. "/frames",
    value_dtype)
  local window = constant(graph, stft_window(frame_length,
    options), name .. "/window", value_dtype)
  local windowed_shape = { 1, 1, frame_length }
  local window3 = Ops.reshape(graph, window, windowed_shape,
    name .. "/window_shape", value_dtype)
  local windowed = tf.mul(graph, gathered, window3, name .. "/windowed",
    value_dtype)
  local pad = fft - frame_length
  if pad > 0 then
    windowed = Ops.pad(graph, windowed,
      { { 0, 0 }, { 0, 0 }, { 0, pad } }, "CONSTANT", name .. "/pad",
      value_dtype)
  end
  return Ops.rfft(graph, windowed, { fft }, name, nil)
end

function Ops.inverse_stft(graph, stft, frame_length, frame_step, fft_length,
    name, dtype, options)
  local tf = require("tensorflow")
  local value_dtype = input_dtype(stft, nil)
  local shape = graph:shape(stft)
  if shape == nil or #shape ~= 3 then
    error("inverse_stft expects a rank-3 [batch, frames, bins] stft", 3)
  end
  local batch, frames, bins = shape[1], shape[2], shape[3]
  if batch < 1 or frames < 1 or bins < 2 then
    error("inverse_stft requires static batch/frames/bins", 3)
  end
  fft_length = fft_length or (2 * (bins - 1))
  if type(fft_length) ~= "number" or fft_length % 1 ~= 0 or
      fft_length < frame_length or math.floor(fft_length / 2) + 1 ~= bins then
    error("inverse_stft fft_length is incompatible with frame_length/bins",
      3)
  end
  local real_dtype = dtype or
    (value_dtype == "complex128" and "float64" or "float32")
  name = name or "inverse_stft"
  local restored = Ops.irfft(graph, stft, { fft_length }, name .. "/irfft",
    real_dtype)
  if fft_length > frame_length then
    restored = Ops.slice(graph, restored, { 0, 0, 0 },
      { batch, frames, frame_length }, name .. "/slice", real_dtype)
  end
  local output_length = (frames - 1) * frame_step + frame_length
  local window_values = stft_window(frame_length, options)
  local window = constant(graph, window_values, name .. "/window",
    real_dtype)
  local window2 = Ops.reshape(graph, window, { 1, frame_length },
    name .. "/window2", real_dtype)
  local window_sq_values = {}
  for index = 1, #window_values do
    window_sq_values[index] = window_values[index] * window_values[index]
  end
  local window_sq = constant(graph, window_sq_values, name .. "/window_sq",
    real_dtype)
  local sum, envelope
  for frame = 0, frames - 1 do
    local piece = Ops.slice(graph, restored, { 0, frame, 0 },
      { batch, 1, frame_length }, name .. "/frame_" .. frame, real_dtype)
    piece = Ops.reshape(graph, piece, { batch, frame_length },
      name .. "/frame2_" .. frame, real_dtype)
    piece = tf.mul(graph, piece, window2, name .. "/frame_window_" .. frame,
      real_dtype)
    local top = frame * frame_step
    local bottom = output_length - top - frame_length
    local padded = Ops.pad(graph, piece, { { 0, 0 }, { top, bottom } },
      "CONSTANT", name .. "/pad_" .. frame, real_dtype)
    local env_piece = Ops.pad(graph, window_sq, { { top, bottom } },
      "CONSTANT", name .. "/env_" .. frame, real_dtype)
    sum = sum == nil and padded or tf.add(graph, sum, padded,
      name .. "/sum_" .. frame, real_dtype)
    envelope = envelope == nil and env_piece or tf.add(graph, envelope,
      env_piece, name .. "/env_sum_" .. frame, real_dtype)
  end
  envelope = Ops.reshape(graph, envelope, { 1, output_length },
    name .. "/env_shape", real_dtype)
  local epsilon = constant(graph, 1e-8, name .. "/epsilon", real_dtype)
  envelope = tf.maximum(graph, envelope, epsilon, name .. "/env_safe",
    real_dtype)
  return tf.div(graph, sum, envelope, name, real_dtype)
end

function Ops.audio_spectrogram(graph, input, window_size, stride, name,
    magnitude_squared)
  for label, value in pairs({ window_size = window_size, stride = stride }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("audio_spectrogram " .. label ..
        " must be a positive integer", 3)
    end
  end
  name = name or "audio_spectrogram"
  local desc = graph:new_operation("AudioSpectrogram", name)
  desc:add_input(input)
  desc:set_int("window_size", window_size)
  desc:set_int("stride", stride)
  desc:set_bool("magnitude_squared", magnitude_squared == true)
  local output = desc:finish()
  output.dtype = "float32"
  return output
end

function Ops.spectrogram(graph, input, window_size, stride, name, _dtype)
  return Ops.audio_spectrogram(graph, input, window_size, stride,
    name or "spectrogram", true)
end

local function db_scale(graph, spectrogram, multiplier, ref, amin, top_db, name,
    dtype)
  name = name or "power_to_db"
  local value_dtype = input_dtype(spectrogram, dtype)
  local api = require("tensorflow")
  local floor = constant(graph, amin or 1e-10, name .. "/amin", value_dtype)
  local clipped = api.maximum(graph, spectrogram, floor, name .. "/clipped",
    value_dtype)
  local reference = api.maximum(graph, constant(graph, ref or 1,
    name .. "/ref", value_dtype), floor, name .. "/reference", value_dtype)
  local log_values = api.log(graph, api.div(graph, clipped, reference,
    name .. "/ratio", value_dtype), name .. "/log", value_dtype)
  local scaled = api.mul(graph, log_values, constant(graph, multiplier,
    name .. "/multiplier", value_dtype), name .. "/scaled", value_dtype)
  if top_db ~= nil then
    local shape = graph:shape(scaled)
    local axes = {}
    if shape ~= nil then
      for axis = 0, #shape - 1 do axes[#axes + 1] = axis end
    end
    local maximum = api.reduce_max(graph, scaled, axes, name .. "/max",
      value_dtype, false)
    local threshold = api.sub(graph, maximum, constant(graph, top_db,
      name .. "/top_db", value_dtype), name .. "/threshold", value_dtype)
    scaled = api.maximum(graph, scaled, threshold, name .. "/clamped",
      value_dtype)
  end
  return scaled
end

function Ops.power_to_db(graph, spectrogram, ref, amin, top_db, name, dtype)
  return db_scale(graph, spectrogram, 10 / math.log(10), ref, amin, top_db,
    name or "power_to_db", dtype)
end

function Ops.amplitude_to_db(graph, spectrogram, ref, amin, top_db, name, dtype)
  return db_scale(graph, spectrogram, 20 / math.log(10), ref, amin, top_db,
    name or "amplitude_to_db", dtype)
end

function Ops.log_mel_spectrogram(graph, spectrogram, num_mel_bins, sample_rate,
    lower_edge_hertz, upper_edge_hertz, name, dtype)
  local value_dtype = dtype_name(dtype or "float32")
  local shape = graph:shape(spectrogram)
  if shape == nil or #shape < 2 then
    error("log_mel_spectrogram expects a ranked spectrogram", 3)
  end
  local bins = shape[#shape]
  local mel = Ops.linear_to_mel_weight_matrix(graph, num_mel_bins, bins,
    sample_rate, lower_edge_hertz, upper_edge_hertz,
    (name or "log_mel_spectrogram") .. "/mel", value_dtype)
  local flat = Ops.reshape(graph, spectrogram, { -1, bins },
    (name or "log_mel_spectrogram") .. "/flat", value_dtype)
  local product = require("tensorflow").matmul(graph, flat, mel,
    (name or "log_mel_spectrogram") .. "/matmul", value_dtype)
  local api = require("tensorflow")
  local epsilon = constant(graph, 1e-10,
    (name or "log_mel_spectrogram") .. "/epsilon", value_dtype)
  return api.log(graph, api.maximum(graph, product, epsilon,
    (name or "log_mel_spectrogram") .. "/clipped", value_dtype),
    name or "log_mel_spectrogram", value_dtype)
end

function Ops.mfccs(graph, spectrogram, num_mel_bins, num_mfccs, sample_rate,
    lower_edge_hertz, upper_edge_hertz, name, dtype)
  local log_mel = Ops.log_mel_spectrogram(graph, spectrogram, num_mel_bins,
    sample_rate, lower_edge_hertz, upper_edge_hertz,
    (name or "mfccs") .. "/log_mel", dtype)
  return Ops.mfccs_from_log_mel_spectrograms(graph, log_mel, num_mfccs,
    name or "mfccs")
end

function Ops.linear_to_mel_weight_matrix(graph, num_mel_bins,
    num_spectrogram_bins, sample_rate, lower_edge_hertz, upper_edge_hertz,
    name, dtype)
  for label, value in pairs({ num_mel_bins = num_mel_bins,
      num_spectrogram_bins = num_spectrogram_bins }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("linear_to_mel_weight_matrix " .. label ..
        " must be a positive integer", 3)
    end
  end
  if type(sample_rate) ~= "number" or sample_rate <= 0 then
    error("linear_to_mel_weight_matrix sample_rate must be positive", 3)
  end
  if type(lower_edge_hertz) ~= "number" or
      type(upper_edge_hertz) ~= "number" or lower_edge_hertz < 0 or
      upper_edge_hertz <= lower_edge_hertz or
      upper_edge_hertz > sample_rate / 2 then
    error("linear_to_mel_weight_matrix frequency range is invalid", 3)
  end
  name = name or "linear_to_mel_weight_matrix"
  local value_dtype = dtype_name(dtype or "float32")
  local function hz_to_mel(hz)
    return 2595 * math.log(1 + hz / 700) / math.log(10)
  end
  local band_points = {}
  local lower_mel = hz_to_mel(lower_edge_hertz)
  local upper_mel = hz_to_mel(upper_edge_hertz)
  for i = 0, num_mel_bins + 1 do
    local mel = lower_mel + (upper_mel - lower_mel) * i /
      (num_mel_bins + 1)
    band_points[i + 1] = mel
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
  return constant(graph, matrix, name, value_dtype)
end

function Ops.mfccs_from_log_mel_spectrograms(graph, log_mel, num_mfccs, name)
  if type(num_mfccs) ~= "number" or num_mfccs % 1 ~= 0 or num_mfccs < 1 then
    error("mfccs num_mfccs must be a positive integer", 3)
  end
  name = name or "mfccs_from_log_mel_spectrograms"
  local shape = graph:shape(log_mel)
  if shape == nil or #shape == 0 then
    error("mfccs requires log-mel input with static shape", 3)
  end
  local bins = shape[#shape]
  if num_mfccs > bins then
    error("mfccs num_mfccs cannot exceed the mel bin count", 3)
  end
  local value_dtype = input_dtype(log_mel, nil)
  if value_dtype ~= "float32" and value_dtype ~= "float64" then
    error("mfccs expects float32 or float64 input", 3)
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
  local dct = constant(graph, matrix, name .. "/dct", value_dtype)
  local rows = 1
  local output_shape = {}
  for i = 1, #shape - 1 do
    rows = rows * shape[i]
    output_shape[#output_shape + 1] = shape[i]
  end
  output_shape[#output_shape + 1] = num_mfccs
  local flat = Ops.reshape(graph, log_mel, { rows, bins },
    name .. "/flat", value_dtype)
  local product = require("tensorflow").matmul(graph, flat, dct,
    name .. "/matmul", value_dtype)
  return Ops.reshape(graph, product, output_shape, name, value_dtype)
end

function Ops.encode_wav(graph, audio, sample_rate, name)
  local value_dtype = input_dtype(audio, nil)
  if value_dtype ~= "float32" then
    error("encode_wav expects float32 audio", 3)
  end
  if type(sample_rate) ~= "number" or sample_rate % 1 ~= 0 or
      sample_rate < 1 then
    error("encode_wav sample_rate must be a positive integer", 3)
  end
  name = name or "encode_wav"
  local rate_op = constant(graph, sample_rate, name .. "/sample_rate",
    "int32")
  local desc = graph:new_operation("EncodeWav", name)
  desc:add_input(audio)
  desc:add_input(rate_op)
  local output = desc:finish()
  output.dtype = "string"
  return output
end

function Ops.decode_wav(graph, contents, name, options)
  if input_dtype(contents, nil) ~= "string" then
    error("decode_wav expects string contents", 3)
  end
  options = options or {}
  name = name or "decode_wav"
  local desc = graph:new_operation("DecodeWav", name)
  desc:add_input(contents)
  desc:set_int("desired_channels", options.desired_channels or -1)
  desc:set_int("desired_samples", options.desired_samples or -1)
  local result = desc:finish()
  return {
    { oper = result.oper, index = 0, name = name .. ":0",
      dtype = "float32" },
    { oper = result.oper, index = 1, name = name .. ":1", dtype = "int32" },
  }
end

return Ops
