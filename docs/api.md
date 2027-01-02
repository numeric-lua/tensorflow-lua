# tensorflow-lua API

## Contents

- [Loading](#loading)
- [Namespaces](#namespaces)
- [Tensors](#tensors)
- [Graphs](#graphs)
- [Losses](#losses)
- [Data batching](#data-batching)
- [Callbacks](#callbacks)
- [Metrics](#metrics)
- [Layers](#layers)
- [Sequential model](#sequential-model)
- [Eager execution (experimental)](#eager-execution-experimental)
- [Training examples](#training-examples)
- [Typed ops](#typed-ops)
- [Sessions](#sessions)
- [Errors](#errors)

## Loading

```lua
local tf = require("tensorflow")
print(tf.version())          -- "2.18.0"
```

The module is available from LuaRocks as `tensorflow-lua` and has been tested
with libtensorflow 2.16.2, 2.18.0, and 2.18.1; see
[docs/compatibility.md](compatibility.md). It loads `libtensorflow.so` from
`TENSORFLOW_LIB`, `TENSORFLOW_ROOT`, `third_party/libtensorflow`, or the dynamic
linker path.

`tf.VERSION` is the binding version (`3.4.0`); `tf.version()` returns
libtensorflow's version.

## Namespaces

Grouped views over the top-level graph ops are available as `tf.math`
(including `tf.math.special`), `tf.linalg`, `tf.strings`, `tf.random`
(including `tf.random.stateless`), `tf.audio`, `tf.bitwise`, `tf.quantization`,
`tf.dtypes`, and `tf.sparse` (in addition to `tf.nn`, `tf.image`, `tf.signal`,
`tf.io`, `tf.debugging`, `tf.layers`, `tf.losses`, `tf.metrics`, and
`tf.schedules`).
They reference the same functions as the top-level API.

## Tensors

### `tf.tensor(value[, opts])`

Converts a scalar or rectangular nested Lua table to a `tf.Tensor` with a
TF_Tensor backing. `opts.dtype` defaults to `float32` for numeric tables. Strings, booleans, and
complex values infer `string`, `bool`, and `complex64`. Numeric dtypes are
converted explicitly; no implicit dtype promotion occurs. `string` tensors accept Lua strings and use
TensorFlow's `TF_TString` layout; raw-byte export is intentionally unsupported
for strings. Quantized `qint8`, `quint8`, `qint16`, `quint16`, and `qint32`
values are stored as their integer bit patterns. Complex tensors use
`tf.complex(real, imag)` values and `totable()` returns objects with `real` and
`imag` fields. `float16` and `bfloat16` tensors convert from and to Lua numbers;
`half` is an alias for `float16`.

```lua
local a = tf.tensor({ { 1, 2 }, { 3, 4 } })
local b = tf.tensor({ 1, 2 }, { dtype = "int64" })
```

### Methods

| Method | Result |
| --- | --- |
| `t:shape()` / `t:sizes()` | Lua array of dimensions |
| `t:dtype()` | dtype name |
| `t:dim()` | rank |
| `t:numel()` | element count |
| `t:nbytes()` | backing byte count |
| `t:totable()` | scalar or nested Lua table |
| `t:bytes()` | raw tensor bytes |
| `t:reshape(shape)` | byte-copy tensor with the same elements |
| `t:flatten()` | byte-copy 1-D tensor |
| `t:take(indices)` | 1-D tensor selecting 1-based flat indices |
| `t:concat_rows(other)` | concatenates rows along the first dimension |
| `t:equals(other)` | dtype/shape/value comparison |
| `t:handle()` | raw `TF_Tensor*` (advanced) |
| `tostring(t)` | shape/dtype summary |

Tensors own their output buffers through `ffi.gc` (which runs on LuaJIT) and
also expose `t:destroy()` for deterministic cleanup.

### `tensor:slice(start, stop)`

Returns rows `start..stop` along the first dimension as a new contiguous tensor.
The copy is byte-level and does not add a graph operation. `tensor:take_rows(indices)`
selects an arbitrary 1-based row order. `reshape`/`flatten`/`take`/`concat_rows`
also perform byte-level copies (non-string dtypes); `equals` compares dtype,
shape, and bytes (or decoded values for strings).

## Graphs

### `tf.Graph.new()`

Creates a TF_Graph.

### `graph:operations()`

Returns the graph's operation names in TensorFlow's iteration order.

### `graph:function_count()` / `graph:function_names()`

Return the number and names of `TF_Function` definitions registered in the graph.
The returned function handles are released after the names are copied.
`graph:function_def(name)` returns the serialized `FunctionDef` bytes for one
registered function.

### `graph:node_def(output)`

Returns the operation's serialized `NodeDef` protobuf bytes. The argument may be
an operation name, `"op:index"`, or a graph output. TensorFlow status errors and
missing operations become Lua errors.

```lua
local bytes = graph:node_def("logits")
```

### `graph:op_def(op_type)`

Returns the registered operation's serialized `OpDef` protobuf bytes for
`op_type`. Missing or unregistered op types raise TensorFlow status errors as
Lua errors.

```lua
local schema = graph:op_def("AddV2")
```

### `graph:version_def()`

Returns the graph's serialized `VersionDef` protobuf bytes through
`TF_GraphVersions`, with `TF_Status` error handling and buffer cleanup.

### `graph:version_info()`

Decodes `Graph:version_def()` into `{ producer, min_consumer, bad_consumers }`.

### `graph:debug_string()`

Returns the graph in TensorFlow's human-readable debug format. The format is
not stable across TensorFlow releases and is intended for inspection.

### `graph:operation_device(output)` / `graph:all_inputs(output)`

`operation_device` returns the device string assigned to an operation, or `nil`
when no device was assigned. `all_inputs` returns the flattened input edges as
`{ input, name, index, dtype }` records, including every tensor in list-valued
inputs such as `Pack` and `AddN`.

### `graph:shape(output)`

Returns the inferred shape of an output (a graph output table, `"op"`, or
`"op:index"`), or `nil` when the rank is unknown. Unknown dimensions are `-1`.
Invalid output indices raise a Lua error before reaching TensorFlow.

### `graph:set_shape(output, shape)`

Merges a refined shape into an operation output and returns the graph. `shape`
is a table of integer dimensions, where `-1` keeps a dimension unknown, or
`nil` for unknown rank. TensorFlow rejects incompatible merges through
`TF_Status`, so an existing `{ -1, 2 }` can become `{ 3, 2 }` but not `{ 4, 2 }`.

```lua
graph:set_shape("images:0", { 8, 224, 224, 3 })
```

### `graph:operation_info(output)`

Returns `{ name, op_type, inputs, outputs, control_inputs, control_outputs }`
for an operation or output. Each input has `input`, `name`, `output`, and
`dtype`; each output has `name`, `index`, `dtype`, `shape` (as returned by
`graph:shape`), `consumers` (a count), and `consumer_ops` (operation names).
Reference dtypes are normalized to their value dtype names.
`control_inputs` and `control_outputs` list the control-edge operation names.

### `graph:attribute_info(output, name)` / `graph:attribute(output, name)`

Reads a named operation attribute directly from a `TF_Operation`.
`attribute_info` returns `{ name, operation, kind, is_list, list_size,
total_size }`, where `kind` is one of `string`, `int`, `float`, `bool`, `type`,
`shape`, `tensor`, `placeholder`, or `func`. `attribute` decodes scalar and
list values for string, int, float, bool, type, and shape attributes, and
returns scalar tensor attributes as `tf.Tensor` objects (tensor-list,
placeholder, and function attributes are not decoded). Dtype attributes are
returned as documented dtype names and shape attributes as tables of
dimensions.

```lua
local info = graph:attribute_info("logits", "T")   -- kind = "type"
local dtype = graph:attribute("logits", "T")      -- "float32"
local dims = graph:attribute("images", "shape")    -- { 2, 3 }
```

### `graph:attribute_names(output)`

Returns the operation's attribute names in TensorFlow's attribute order. The
argument may be an operation name, `"op:index"`, or a graph output. Missing
operations raise a Lua error.

```lua
local names = graph:attribute_names("logits")  -- e.g. { "T", "shape" }
```

### `graph:attributes(output)`

Returns a list of decoded attribute records in attribute-name order. Each record
contains the fields from `attribute_info` plus `value` for string, int, float,
bool, type, shape, and scalar tensor attributes. Tensor-list, placeholder, and
function attributes are returned without `value`. Tensor values returned by
`attribute`/`attributes` are owned by Lua and should be destroyed explicitly
when no longer needed.

```lua
for _, attribute in ipairs(graph:attributes("logits")) do
  print(attribute.name, attribute.kind, attribute.value)
end
```

### `graph:attribute_proto(output, name)`

Returns the raw serialized `AttrValue` protobuf bytes for an operation
attribute, including tensor-list, placeholder, and function kinds that
`graph:attribute` does not decode. Missing attributes raise TensorFlow status
errors as Lua errors.

### `graph:input_list_length(output, name)` / `graph:output_list_length(output, name)`

Return the number of tensors in a list-valued operation argument. `Pack`/`AddN`
inputs and `Split`/`Unpack` outputs are the typical uses. Missing arguments and
non-list arguments raise TensorFlow status errors as Lua errors.

```lua
local count = graph:input_list_length("packed", "values")
local splits = graph:output_list_length("split", "output")
```

### `graph:consumers(output)`

Returns the operations that consume an output as a list of
`{ name, input }`, where `input` is the consumer's input index. Invalid output
indices raise a Lua error.

### `graph:control_inputs(operation)` / `graph:control_outputs(operation)`

Return sorted-by-graph-order lists of operation names connected by control
edges. The argument may be an operation name, `"op:index"`, or a graph output.

### `graph:import_graph_def(bytes[, opts])`

Imports a serialized `GraphDef` protobuf from a Lua string. `opts.prefix`
places every imported operation in a namespace, so the same GraphDef can be
imported more than once into one graph:

```lua
graph:import_graph_def(bytes, { prefix = "left" })
graph:import_graph_def(bytes, { prefix = "right" })
local z = session:run({ ["left/x"] = 1, ["left/y"] = 2 }, "left/z:0")
```

`opts.input_map` maps imported GraphDef input names (`"x"` or `"x:0"`) to
existing graph outputs (a graph output table or an `"op:index"` string):

```lua
local replacement = tf.constant(graph, { 1, 2 }, "replacement")
graph:import_graph_def(bytes, { input_map = { x = replacement } })
```

The imported graph then uses `replacement` instead of a placeholder for `x`.

`opts.return_elements` selects outputs from the imported graph and returns them
as graph outputs instead of the graph itself. Names are resolved after import,
so include any `prefix`:

```lua
local outputs = graph:import_graph_def(bytes, {
  prefix = "left",
  return_elements = { "left/z:0" },
})
local value = session:run({ ["left/x"] = 1, ["left/y"] = 2 }, outputs)[1]
```

Each returned entry has `oper`, `index`, `name`, `dtype`, and `shape`.

`opts.default_device` applies a device to imported operations.
`opts.uniquify_names` renames conflicting operations, and
`opts.uniquify_prefix` uniquifies the supplied namespace prefix so the same
GraphDef can be imported repeatedly without manually changing names.
`opts.return_operations` returns `operation_info` records for selected imported
operations and cannot be combined with `return_elements`.

### `graph:import_file(path[, opts])`

Reads and imports a `.pb` file, accepting the same options as
`import_graph_def`.

### `graph:new_operation(op_type, name)`

Creates an operation description for the generic graph builder. Description
methods return the description and must be finished:

```lua
local desc = graph:new_operation("AddV2", "z")
desc:add_input("x:0")
desc:add_input("y:0")
desc:set_type("T", "float32")
local z = desc:finish()       -- { oper=..., index=0, name="z:0" }
```

Description methods: `add_input`, `add_inputs`, `add_control_input`,
`set_device`, `set_type`, `set_int`, `set_float`, `set_bool`, `set_string`,
`set_shape`, `set_tensor`, and `finish`.

### `tf.placeholder(graph, dtype, shape, name)`

Creates a placeholder output. `shape` may be `nil` for unknown rank or a Lua
array; `-1` denotes an unknown dimension.

### `tf.add(graph, a, b, name[, dtype])`

### `tf.matmul(graph, a, b, name[, dtype[, opts]])`

Accepts optional `transpose_a`/`transpose_b` booleans.

### `tf.sub`, `tf.mul`, `tf.square`

Create `AddV2`, `MatMul`, `Sub`, `Mul`, and `Square` operations. `dtype`
defaults to `float32`.

### `tf.constant(graph, value, name[, dtype])`

Creates a Const output. Values may be Lua scalars/nested tables or an existing
`tf.Tensor`.

### `tf.variable(graph, initial, name[, opts])`

Creates a `VariableV2`, its `Assign` initializer, and an `Identity` read output.
Returns a table with `ref`, `read`, `initializer`, `dtype`, and `shape`.
Supported options: `dtype`, `container`, `shared_name`.

### `tf.train.gradient_descent(graph, loss, variables, lr[, name[, opts]])`

Adds `ApplyGradientDescent` targets for the variables and returns
`targets, gradients, learning_rate`. Initialize variables first with
`session:run({}, {}, { variable.initializer })`, then run the target list once
per training step. Options: `clipnorm` limits the global gradient norm,
`clipvalue` limits each gradient element, `weight_decay`/`wd` applies decoupled
weight decay, and `gradients` supplies precomputed gradients instead of calling
`tf.gradients`. Clipping and decay bounds must be non-negative (clipping bounds
positive). Every optimizer documented here accepts the same
`clipnorm`/`clip_norm`, `clipvalue`/`clip_value`, and `weight_decay`/`wd`
options.

### `tf.train.sgd(graph, loss, variables[, opts])`

Convenience SGD entry point accepting `learning_rate`/`lr` (default `0.01`),
`name`, and the same clipping/weight-decay options as `gradient_descent`.
Supplying `momentum`/`nesterov` routes through `tf.train.momentum`.

### `tf.train.optimizer(kind, graph, loss, variables[, opts])`

Builds an optimizer from a case-insensitive name. Supported kinds are `sgd`/
`gradient_descent`, `adam`, `adamw`, `amsgrad`, `nadam`, `radam`, `lion`,
`yogi`, `adamax`, `rmsprop`, `centered_rmsprop`, `adagrad`, `adadelta`, `ftrl`,
`proximal_adagrad`, and `momentum`. Unknown names raise a Lua error.

### `tf.train.exponential_moving_average(graph, variables, decay[, opts])`

Creates shadow variables for each variable, `initializers` that zero and then
sync each shadow from its variable, and `updates` targets that apply
`shadow = shadow * decay + variable * (1 - decay)`. `decay` must be between 0
and 1. Run variable initializers before `initializers`.

### `tf.train.gradient_accumulation(graph, variables, gradients, steps[, opts])`

Creates accumulator variables initialized to zero plus `accumulate`, `reset`, and
`gradients` targets. `gradients` exposes the accumulated gradients divided by
`steps`, suitable for an optimizer's `gradients` option. `steps` must be a
positive integer and `gradients` must match `variables` in length.

### `tf.train.apply_gradients(kind, graph, variables, gradients[, opts])`

Applies a named optimizer to precomputed gradient graph outputs. `gradients`
must match `variables` in length. The optimizer name accepts the same values as
`tf.train.optimizer`.

### `tf.train.clip_by_norm(graph, gradient, clip_norm[, name[, dtype]])`

Returns `clipped_gradient, gradient_norm`, scaling a single graph-output
gradient so its L2 norm is at most `clip_norm`. `clip_norm` must be positive.

### `tf.train.clip_by_global_norm(graph, gradients, clip_norm[, name[, dtype]])`

Returns `clipped_gradients, global_norm` for a non-empty list of graph-output
gradients, scaling all gradients by the same factor when their combined L2 norm
exceeds `clip_norm`. The returned norm is the pre-clipping norm.

### `tf.train.clip_by_value`, `clip_by_average_norm`

Clip a gradient to a range or by its average element norm.

### `tf.train.global_norm(graph, gradients[, name[, dtype]])`

L2 norm across a non-empty list of gradient tensors.

### `tf.train.compute_gradients(graph, loss, variables[, name])`

Returns gradients of `loss` with respect to the variables' read tensors.

### `tf.train.average_gradients(graph, gradient_sets[, name[, dtype]])`

Averages equal-length lists of gradient tensors elementwise.

### `tf.train.adam(graph, loss, variables[, opts])`

Adds `ApplyAdam` updates and slot variables. Options: `learning_rate`/`lr`
(default `0.001`), `beta1` (0.9), `beta2` (0.999), `epsilon` (1e-8), `name`,
`nesterov` (or `use_nesterov`), `weight_decay`, and `clipvalue`/`clip_value`
(gradient-value clamping, must be positive). Returns
`targets, gradients, state`.
Initialize each variable and every entry in `state.initializers` before
training.

### `tf.train.amsgrad(graph, loss, variables[, opts])`

Adds AMSGrad updates using momentum, variance, and max-variance state variables.
Options: `learning_rate`/`lr` (default `0.001`), `beta1` (0.9), `beta2`
(0.999), `epsilon` (1e-8), `weight_decay`/`wd`, and `name`. Returns
`targets, gradients, state`; initialize each variable and every
`state.initializers` entry before training. This implementation does not apply
bias correction.

### `tf.train.nadam(graph, loss, variables[, opts])`

Adds bias-corrected Nesterov Adam updates with momentum and variance state.
Options: `learning_rate`/`lr` (default `0.001`), `beta1` (0.9), `beta2`
(0.999), `epsilon` (1e-8), `weight_decay`/`wd`, and `name`. Returns
`targets, gradients, state`; initialize each variable and every
`state.initializers` entry before training.

### `tf.train.radam(graph, loss, variables[, opts])`

Adds rectified Adam updates with bias-corrected momentum/variance and adaptive
rectification. Options: `learning_rate`/`lr` (default `0.001`), `beta1` (0.9),
`beta2` (0.999), `epsilon` (1e-8), `weight_decay`/`wd`, and `name`. Returns
`targets, gradients, state`; initialize each variable and every
`state.initializers` entry before training.

### `tf.train.lion(graph, loss, variables[, opts])`

Adds Lion sign-based momentum updates with one momentum state variable per
variable. Options: `learning_rate`/`lr` (default `0.0001`), `beta1` (0.9),
`beta2` (0.99), `weight_decay`/`wd`, and `name`. Returns
`targets, gradients, state`; initialize each variable and every
`state.initializers` entry before training.

### `tf.train.yogi(graph, loss, variables[, opts])`

Adds Yogi adaptive updates with momentum and variance state. Options:
`learning_rate`/`lr` (default `0.01`), `beta1` (0.9), `beta2` (0.999),
`epsilon` (1e-3), `weight_decay`/`wd`, and `name`. Returns
`targets, gradients, state`; initialize each variable and every
`state.initializers` entry before training.

### `tf.train.lamb(graph, loss, variables[, opts])`

Adds LAMB updates with bias-corrected momentum/variance and per-variable trust
ratios. Options: `learning_rate`/`lr` (default `0.001`), `beta1` (0.9),
`beta2` (0.999), `epsilon` (1e-6), `weight_decay`/`wd`, and `name`. Returns
`targets, gradients, state`; initialize each variable and every
`state.initializers` entry before training.

### `tf.train.lookahead(graph, fast, slow, alpha[, name])`

Interpolates matching fast and slow variable lists: both receive
`slow + alpha * (fast - slow)`. `alpha` must be in `[0, 1]`. Returns
`targets, state`.

### `tf.train.adamw(graph, loss, variables[, opts])`

Adam with decoupled weight decay; defaults `weight_decay = 0.01`. Accepts the
same options and returns the same triple as `tf.train.adam`.

### `tf.train.adamax(graph, loss, variables[, opts])`

Adds `ApplyAdaMax` updates with first-moment, infinity-norm, and
`beta1_power` state. Options: `learning_rate`/`lr` (default `0.001`), `beta1`
(0.9), `beta2` (0.999), `epsilon` (1e-8), `weight_decay`/`wd`, `clipvalue`, and
`name`. Returns
`targets, gradients, state`; initialize every `state.initializers` entry
before training. The state table also exposes `state.beta1_power`.

### `tf.train.rmsprop(graph, loss, variables[, opts])`

Adds `ApplyRMSProp` updates and slot variables. Options: `learning_rate`/`lr`
(default `0.001`), `rho` (0.9), `momentum` (0), `epsilon` (1e-10),
`weight_decay`/`wd`, `centered` (route to centered RMSProp), `name`. Returns
`targets, gradients, state`; initialize `state.initializers`.

### `tf.train.Saver.new(graph, variables)`

Reusable native V2 checkpoint saver. `variables` is a list of
`{ name = ..., variable = ... }` entries. Names must be non-empty and unique.
Methods: `save(session, prefix)`, `restore(session, prefix)`, `names()`,
`size()`, `has(name)`, `metadata()`, `entry(name)`, and `variable(name)`;
`metadata`/`entry` return `{ name, dtype, shape }` records. The static
`Saver.exists(prefix)` checks whether `<prefix>.index` exists.

### `tf.train.centered_rmsprop(graph, loss, variables[, opts])`

Adds `ApplyCenteredRMSProp` updates with mean-gradient, variance, and momentum
slots. Options: `learning_rate`/`lr` (default `0.001`), `rho` (0.9),
`momentum` (0), `epsilon` (1e-10), `weight_decay`/`wd`, `name`. Initialize
`state.initializers`.

### `tf.train.adagrad(graph, loss, variables[, opts])`

Adds `ApplyAdagrad` updates and accumulator variables. Options:
`learning_rate`/`lr` (default `0.01`), `weight_decay`/`wd`, `name`. Initialize
`state.initializers`.

### `tf.train.adadelta(graph, loss, variables[, opts])`

Adds `ApplyAdadelta` updates with accumulator and update slots. Options:
`learning_rate`/`lr` (default `1.0`), `rho` (0.95), `epsilon` (1e-8),
`weight_decay`/`wd`, `name`. Initialize `state.initializers`.

### `tf.train.proximal_adagrad(graph, loss, variables[, opts])`

Adds FOBOS/Adagrad updates with an accumulator slot. Options:
`learning_rate`/`lr` (default `0.01`), `l1` (0), `l2` (0), `weight_decay`/`wd`,
`name`. Initialize `state.initializers`.

### `tf.train.ftrl(graph, loss, variables[, opts])`

Adds Ftrl-Proximal updates with accumulator and linear slots. Options:
`learning_rate`/`lr` (default `0.001`), `l1` (0), `l2` (0),
`weight_decay`/`wd`, `lr_power`
(`-0.5`), `name`. Initialize `state.initializers`.

### `tf.train.momentum(graph, loss, variables[, opts])`

Adds `ApplyMomentum` updates and accumulator variables. Options:
`learning_rate`/`lr` (default `0.01`), `momentum` (0.9), `nesterov` (or
`use_nesterov`), `weight_decay`/`wd`, `clipnorm`, `clipvalue`/`clip_value`, and
`name`. Initialize `state.initializers`.

### `tf.save_checkpoint(session, path, variables)`

Writes a portable tensorflow-lua checkpoint. `variables` is a list of
`{ name = ..., variable = ... }` entries. The format stores dtype, shape, and
raw tensor bytes; it is not TensorFlow's native checkpoint format.

### `tf.save_v2(graph, prefix, variables[, name])`

Builds a native TensorFlow `SaveV2` target. `variables` is a list of
`{ name = ..., variable = ... }` entries; values are written to the V2
checkpoint prefix (for example `model.ckpt`). Returns a graph output usable as a
session target.

### `tf.restore_v2(graph, prefix, variables[, name])`

Builds `RestoreV2` reads and `Assign` targets for a native TensorFlow V2
checkpoint. Run the returned target list after creating the session.

### `tf.load_checkpoint(graph, path, variables)`

Builds `Assign` targets from a portable checkpoint saved by
`tf.save_checkpoint`. Returns the target list for `session:run`. Variable dtype
and shape metadata is validated during graph construction.

### `tf.checkpoint_metadata(path)`

Reads a portable tensorflow-lua checkpoint without constructing graph
operations and returns a map of variable names to `{ dtype, shape, bytes }`
metadata. Missing or corrupt files raise Lua errors.

### `tf.CheckpointReader`

Reads official TensorFlow checkpoint files:

```lua
local reader = tf.CheckpointReader.new("model.ckpt")
print(reader:size())
for _, name in ipairs(reader:variables()) do print(name) end
local tensor = reader:tensor(name)
print(reader:dtype(name), table.concat(reader:shape(name), ","))
local info = reader:info(name)  -- { name, dtype, shape }
reader:close()
```

`dtype(name)` and `shape(name)` read checkpoint metadata without
`TF_Tensor` allocation; `info(name)` combines them. Missing variables raise a
Lua error.

## Losses

### `tf.losses.mean_squared_error(graph, predictions, targets[, opts])`

Builds a squared-error mean. Options: `axes` (default `{0}`), `keep_dims`,
`dtype`, `name`.

### `tf.losses.sparse_softmax_cross_entropy(graph, logits, labels[, opts])`

Builds sparse-label softmax cross-entropy. `labels` is an integer tensor of
class indices; options: `labels_dtype` (default `int32`), `axes` (default
`{0}`), `keep_dims`, `dtype`, `name`. The TensorFlow C API does not register a
gradient for this op; `Sequential` converts sparse labels to one-hot and uses
the differentiable dense loss instead.

### `tf.losses.mean_absolute_error(graph, predictions, targets[, opts])`

Builds an absolute-error mean. Options: `axes` (default `{0}`), `keep_dims`,
`dtype`, `name`.

### `tf.losses.binary_cross_entropy(graph, logits, labels[, opts])`

Builds a numerically stable sigmoid binary cross-entropy mean using
`relu(x) - x*y + softplus(-x)`. Options: `axes` (default `{0}`), `keep_dims`,
`dtype`, `name`.

### `tf.losses.softmax_cross_entropy(graph, logits, labels[, opts])`

Builds a `SoftmaxCrossEntropyWithLogits` mean over the batch axis (default
`axes = {0}`). Options: `axes`, `keep_dims`, `dtype`, `name`.

### `tf.losses.huber(graph, predictions, targets[, opts])`

Huber loss with `opts.delta` (default `1`). `opts.axes` defaults to `{ 0 }`.

### `tf.losses.hinge(graph, predictions, targets[, opts])`

Binary hinge loss for `-1`/`1` targets, with `opts.margin` (default `1`).

### `tf.losses.categorical_hinge(graph, logits, targets[, opts])`

Multi-class categorical hinge loss. Pass `per_example = true` to return the
per-example vector instead of the mean.

### `tf.losses.log_loss(graph, predictions, targets[, opts])`

Binary log loss with `opts.epsilon` clipping (default `1e-7`).

### `tf.losses.poisson(graph, predictions, targets[, opts])`

Poisson loss `prediction - target * log(prediction)` with epsilon clipping.

### `tf.losses.kullback_leibler_divergence(graph, predictions, targets[, opts])`

KL divergence using zero-safe `xlogy` over clipped predictions.

### `tf.losses.squared_hinge(graph, predictions, targets[, opts])`

Squared hinge loss with configurable `opts.margin` (default `1`).

### `tf.losses.cosine_distance(graph, predictions, targets[, opts])`

Mean cosine distance `1 - dot(a,b) / (||a|| ||b||)` over the last axis.

### `tf.losses.mean_absolute_percentage_error`

Mean absolute percentage error multiplied by 100.

### `tf.losses.mean_squared_logarithmic_error`

Mean squared difference of `log1p(prediction)` and `log1p(target)`.

### `tf.losses.categorical_focal_cross_entropy`

Categorical focal loss for one-hot labels with `opts.alpha` and `opts.gamma`.

### `tf.losses.sparse_categorical_focal_cross_entropy`

Sparse-label variant of categorical focal loss.

### `tf.losses.categorical_cross_entropy`

Cross entropy over probability predictions with epsilon clipping.

### `tf.losses.binary_focal_cross_entropy`, `sigmoid_cross_entropy`,
`sparse_categorical_cross_entropy`, `kl_divergence`

Convenience aliases mirroring the corresponding existing loss builders.

### `tf.losses.dice(graph, predictions, targets[, opts])`

Soft Dice loss `1 - 2*sum(pred*target)/(sum(pred)+sum(target)+eps)` reduced over
`opts.axes` (default `{ 0 }`).

### `tf.losses.tversky(graph, predictions, targets[, opts])`

Tversky loss with `opts.alpha`/`opts.beta` weights over false positives/false
negatives and reduction over `opts.axes`.

### `tf.losses.categorical_generalized_cross_entropy(graph, predictions,
targets[, opts])`

Noise-robust `(1 - p^q) / q` loss for integer class targets and probability
predictions; `opts.q` must be in `(0, 1)` and `opts.num_classes` sets one-hot
depth (default `10`).

### `tf.losses.quantile_loss(graph, predictions, targets[, opts])`

Pinball loss with `opts.quantile` (or `opts.quantiles`, default `0.5`).

### `tf.losses.cosine_similarity`

Mean cosine similarity over the last axis.

### `tf.losses.mean_pairwise_squared_error(graph, predictions, targets[, opts])`

Mean squared difference over all element pairs, excluding self-pairs.

### `tf.losses.logcosh(graph, predictions, targets[, opts])`

Stable `log(cosh(prediction - target))` computed with `abs` and `log1p`.

### `tf.losses.sigmoid_focal_cross_entropy(graph, logits, labels[, opts])`

Focal loss with `opts.alpha` (default `0.25`) and `opts.gamma` (default `2`).

### `tf.losses.contrastive_loss(graph, predictions, targets, labels[, opts])`

Contrastive loss with `opts.margin` (default `1`) for binary labels.

### `tf.losses.sparse_categorical_hinge(graph, logits, labels[, opts])`

Categorical hinge for integer labels, with configurable `opts.margin`.

### `tf.losses.softmax_cross_entropy` class weights

`softmax_cross_entropy` accepts `opts.class_weights`, a zero-based table of
per-class multipliers. Weighted losses are normalized by the sum of the
per-example weights.

## Data batching

`tf.data.Dataset.from_tensor(x, y)` creates a tensor-backed dataset. Batches
are produced with byte-level row slices and never convert the full tensors to
Lua tables. It supports `batch(size)`, `shuffle(seed)`, `take(count)`,
`repeat_times(count)`, `skip(count)`, `head(count)`, `tail(count)`,
`split(fraction)`, `each()`, and `size()`. `Sequential:fit_dataset`,
`evaluate_dataset`, and
`predict_dataset` detect the tensor dataset and route to the tensor paths;
`predict_tensor` accepts a tensor directly.


```lua
local dataset = tf.data.Dataset.new(x, y):shuffle(7):batch(32)
for batch in dataset:each() do
  -- batch.x and batch.y
end
```

`Dataset.new(x[, y])`, `size()`, `batch(size[, opts])`, `shuffle([seed])`,
`map(fn)`, `filter(fn)`, `split(fraction)`, `repeat_times(count)`,
`take(count)`, `skip(count)`, `cache()`, `prefetch(count)`,
`concatenate(other)`, `flat_map(fn)`, `shard(index, count)`,
`take_while(fn)`, `skip_while(fn)`, `enumerate()`, `from_generator(fn[,
label_fn])`, `unbatch()`, `zip(other)`, `window(size)`, `from_table(x[, y])`,
`padded_batch(size[, opts])`, `cardinality()`, `assert_cardinality(n)`,
`prepend(other)`, `interleave(fn)`, `filter_map(fn)`, `map_batches(fn)`,
`split_at(index)`, `head(n)`, `tail(n)`, `each()`, `get(index)`, `first()`,
`last()`, `for_each(fn)`, `reduce(fn, initial)`, `collect()`, `any(fn)`,
`all(fn)`, `find(fn)`, and `count(fn)` return/iterate batches as
`{ x = ..., y = ... }`.
`opts.drop_last` discards a partial final
batch. (`repeat` is a Lua keyword, so the method is
`repeat_times`.)

`model:fit(dataset, opts)` trains directly from labeled dataset batches;
`fit_dataset(dataset, opts)` is an alias. `Dataset:split(fraction)` returns
train/validation datasets, and `model:evaluate_dataset` /
`model:predict_dataset` accept Dataset objects directly.

## Callbacks

### `tf.callbacks.EarlyStopping(opts)`

Stops when a monitored history entry stops improving. Options: `monitor`
(default `val_loss`), `mode` (`min`/`max`), `patience`, `min_delta`, and
`restore_best_weights`. Records `stopped_epoch`; restoration uses in-memory
weight snapshots.

### `tf.callbacks.ReduceLROnPlateau(opts)`

Multiplies `model._current_lr` when a monitored entry stops improving. Options:
`monitor` (default `val_loss`), `mode`, `factor` (default `0.1`), `patience`
(default `10`), `min_delta`, `min_lr`, and `cooldown`. Learning-rate changes are
fed into the optimizer on the next epoch.

### `tf.callbacks.ModelCheckpoint(path, opts)`

Saves the model after epochs. `path` may contain `{epoch}`. Options: `monitor`,
`mode`, `save_best_only`, `min_delta`, and `save_training` (persist optimizer
slots, BatchNorm state, epoch, and learning rate via `save_training`).

### `tf.callbacks.TerminateOnNaN([opts])`

Stops training when the monitored history entry becomes NaN.

### `tf.callbacks.LambdaCallback(opts)`

Wraps any of `on_train_begin`, `on_train_end`, `on_epoch_begin`,
`on_epoch_end`, `on_batch_begin`, and `on_batch_end`.

### `tf.callbacks.CSVLogger(path[, opts])`

Writes sorted history keys and per-epoch values. Options: `separator` and
`append`.

### `tf.callbacks.LearningRateScheduler(schedule[, opts])`

Sets `model._current_lr` from `schedule(epoch - 1)` at each `on_epoch_begin`.

### `tf.callbacks.StopAtStep(stop_step)`

Stops after the given epoch.

### `tf.callbacks.TimeStopping(seconds)`

Stops once the wall-clock training time reaches `seconds`.

### `tf.callbacks.ProgbarLogger([opts])`

Prints the monitored history value at each epoch; `opts.verbose = false`
disables output.

### `tf.callbacks.BackupAndRestore(path[, opts])`

Saves the model each epoch and at the end; restores at the beginning when
`opts.restore ~= false`.

## Metrics

### `tf.metrics.binary_accuracy(graph, predictions, labels[, opts])`

Thresholds probability predictions (default `0.5`) and compares them with
`0`/`1` labels. Options: `threshold`, `dtype`, `labels_dtype`, `axes`, `name`.

### `tf.metrics.accuracy(graph, predictions, labels[, opts])`

Compares integer class predictions to labels with `Equal`, casts to float32,
and reduces the mean over the batch. Options: `dtype` (default `int32`), `axes`,
`name`.

### `tf.metrics.precision`, `recall`, `f1`

Binary metrics over probabilities (thresholded by `opts.threshold`, default
`0.5`). `opts.axes` defaults to `{ 0 }`; pass `{ 0, 1 }` for `[batch, 1]`
outputs.

### `tf.metrics.mean_absolute_error`, `mean_squared_error`

Mean absolute/squared error over `opts.axes` (default `{ 0 }`).

### `tf.metrics.top_k_accuracy(graph, predictions, labels[, opts])`

Top-k accuracy using `opts.k` (default `1`) and `int32` labels.

### `tf.metrics.top_k_categorical_accuracy`, `sparse_top_k_categorical_accuracy`

Aliases of `top_k_accuracy` and `sparse_top_k_accuracy`.

### `tf.metrics.hamming_loss`, `zero_one_loss`

Mean mismatch rate between integer predictions and labels over `opts.axes`
(default `{ 0 }`).

### `tf.metrics.binary_confusion_matrix(graph, predictions, labels[, opts])`

Returns the `[[tp, fp], [fn, tn]]` matrix from thresholded binary predictions.

### `tf.metrics.multiclass_confusion_matrix(graph, predictions, labels,
num_classes[, opts])`

Returns the row-label/column-prediction count matrix using one-hot encoding.

### `tf.metrics.dice`, `tversky`, `categorical_generalized_cross_entropy`

Aliases of the corresponding loss builders, forwarding options.

### `tf.metrics.weighted_precision`, `weighted_recall`, `weighted_f1`

Multiclass precision/recall/F1 averaged with per-class label support.

### `tf.metrics.false_omission_rate`, `threat_score`

Binary false omission rate (`fn / (tn + fn)`) and threat score
(`tp / (tp + fn + fp)`) over thresholded predictions.

### `tf.metrics.binary_iou(graph, predictions, labels[, opts])`

Binary intersection-over-union after thresholding probabilities.

### `tf.metrics.cosine_proximity(graph, predictions, targets[, opts])`

Mean cosine similarity over the last axis.

### `tf.metrics.true_positive_rate`, `false_positive_rate`, `specificity`

Binary rates from thresholded predictions and boolean labels.

### `tf.metrics.negative_predictive_value`

Negative predictive value `tn / (tn + fn)`.

### `tf.metrics.mean_iou(graph, predictions, labels, num_classes[, opts])`

Mean intersection-over-union across integer classes using one-hot overlaps.

### `tf.metrics.mean_absolute_percentage_error`

Mean absolute percentage error multiplied by 100.

### `tf.metrics.mean_squared_logarithmic_error`

Mean squared difference of `log1p(prediction)` and `log1p(target)`.

### `tf.metrics.precision_at_k`, `recall_at_k`

Top-k precision and recall for integer labels, using `opts.k`.

### `tf.metrics.cohen_kappa(graph, predictions, labels, num_classes[, opts])`

Cohen's kappa from the multiclass confusion matrix.

### `tf.metrics.categorical_accuracy`, `sparse_categorical_accuracy`

Argmax-based accuracy for one-hot and integer labels respectively.

### `tf.metrics.sparse_top_k_accuracy`

Top-k accuracy for integer labels using `opts.k`.

### `tf.metrics.mean_prediction`, `mean_label`

Mean of predictions or labels over `opts.axes` (default `{ 0 }`).

### `tf.metrics.root_mean_squared_error`, `r2_score`, `explained_variance`

Regression scores computed from residual and target variances over `opts.axes`.

### `tf.metrics.median_absolute_error`, `max_error`

Median and maximum absolute error; the median sorts the static last dimension.

### `tf.metrics.balanced_accuracy`, `matthews_corrcoef`, `jaccard_score`

Binary balanced accuracy, Matthews correlation, and Jaccard overlap from
thresholded predictions.

### `tf.metrics.brier_score`, `log_loss`

Mean squared probability error and numerically clipped binary log loss.

### `tf.metrics.huber`, `hinge`, `squared_hinge`, `categorical_hinge`

Loss-style evaluation metrics mirroring the corresponding `tf.losses` builders.

### `tf.metrics.poisson`

Poisson deviance-style metric mirroring `tf.losses.poisson`.

### `tf.metrics.cosine_similarity`, `mean_pairwise_squared_error`, `logcosh`

Similarity and regression metrics mirroring the corresponding losses.

### `tf.metrics.sigmoid_focal_cross_entropy`, `contrastive_loss`

Focal and contrastive metrics mirroring the corresponding losses.

### `tf.metrics.binary_crossentropy`, `categorical_crossentropy`,
`sparse_categorical_crossentropy`, `kullback_leibler_divergence`,
`false_negative_rate`

Cross-entropy/KL evaluation metrics mirroring `tf.losses`, plus the binary
false-negative rate.

### `tf.metrics.positive_predictive_value`, `false_discovery_rate`,
`true_negative_rate`, `false_omission_rate`, `critical_success_index`

Additional binary confusion-matrix metrics.

### `tf.metrics.positive_likelihood_ratio`, `negative_likelihood_ratio`,
`diagnostic_odds_ratio`, `fowlkes_mallows_index`, `prevalence`

Likelihood-ratio, Fowlkes-Mallows, and class-prevalence metrics derived from the
binary confusion matrix.

### `tf.metrics.true_positives`, `false_positives`, `true_negatives`,
`false_negatives`, `total`

Raw binary confusion-matrix counts (floats after reduction).

### `tf.metrics.binary_focal_crossentropy`,
`categorical_focal_crossentropy`,
`sparse_categorical_focal_crossentropy`, `cosine_distance`,
`sparse_categorical_hinge`

Focal, cosine-distance, and sparse-hinge evaluation metrics mirroring the
corresponding losses.

### `tf.metrics.softmax_crossentropy`, `softmax_crossentropy_with_logits`,
`sparse_softmax_crossentropy`, `sigmoid_crossentropy`, `kl_divergence`

Cross-entropy aliases mirroring the corresponding `tf.losses` builders.

### `tf.metrics.binary_cross_entropy`, `categorical_cross_entropy`,
`sigmoid_cross_entropy`, `softmax_cross_entropy`,
`sparse_categorical_cross_entropy`

Underscore aliases matching the corresponding `tf.losses` names.

### `tf.metrics.binary_focal_cross_entropy`,
`categorical_focal_cross_entropy`,
`sparse_categorical_focal_cross_entropy`,
`softmax_cross_entropy_with_logits`, `sparse_softmax_cross_entropy`

Additional underscore aliases matching the `tf.losses` focal/softmax builders.

### `tf.metrics.quantile_loss(graph, predictions, targets[, opts])`

Quantile-loss metric mirroring `tf.losses.quantile_loss`.

### `tf.metrics.macro_precision`, `macro_recall`, `macro_f1`,
`micro_precision`, `micro_recall`, `micro_f1`

Multiclass macro and micro metrics derived from `multiclass_prf` and overall
accuracy.

### `tf.metrics.auc(graph, predictions, labels[, opts])`

Binary ROC AUC using a pairwise comparison matrix; ties count as half a win.
The implementation is exact but O(N^2) in the batch size. Use moderate
evaluation batches.

### `tf.metrics.multiclass_prf(graph, predictions, labels, num_classes[, opts])`

Returns macro precision, recall, F1, and a per-class table for integer class
predictions and labels. Classes are numbered from zero.

## Layers

### `tf.layers.conv2d(graph, input, filters, kernel_size[, opts])`

Builds a bias-enabled 2-D convolution with a learned
`[kh, kw, in_channels, filters]` kernel. Required option: `in_channels`.
Other options: `stride`, `padding` (`SAME`/`VALID`), `dilation`, `use_bias`,
`activation`, `dtype`, `name`. Returns
`{ output, weight, bias, variables, initializers, filters, kernel_size }`.

### `tf.layers.conv2d_transpose(graph, input, filters, kernel_size[, opts])`

Builds a bias-enabled transposed 2-D convolution (`Conv2DBackpropInput`) with
a learned `[kh, kw, filters, in_channels]` kernel. Required option:
`in_channels`. Other options: `stride`, `padding` (`SAME`/`VALID`), `dilation`,
`output_shape`, `data_format` (`NHWC` by default; `NCHW` is forwarded to the
graph op, although CPU TensorFlow only executes NHWC), `use_bias`, `activation`,
`dtype`, `name`. `output_shape` may be
`{ height, width, filters }` or the full `{ batch, height, width, filters }`
(NHWC); when omitted, spatial sizes are derived from `input_shape` or the
input tensor. Returns
`{ output, weight, bias, variables, initializers, filters, in_channels,
kernel_size, stride, padding, output_shape, data_format }`.

### `tf.layers.conv1d(graph, input, filters, kernel_size[, opts])`

Builds a 1-D convolution over `[batch, steps, channels]` input using an
internal 2-D convolution lift. Required option: `in_channels`. Other options:
`stride`, `padding`, `dilation`, `use_bias`, `activation`, `dtype`, `name`.
Returns `{ output, weight, bias, variables, initializers, filters,
kernel_size }`.

### `tf.layers.depthwise_conv1d`, `separable_conv1d`

Depthwise and separable 1-D convolutions over `[batch, steps, channels]`,
implemented with a 2-D lift. Options: `in_channels`, `stride`, `dilation`,
`padding`, `multiplier`, `use_bias`, `activation`.

### `tf.layers.conv1d_transpose(graph, input, filters, kernel_size[, opts])`

Transposed 1-D convolution using `Conv2DBackpropInput`. Requires
`opts.in_channels` and `opts.input_shape = { steps, channels }`; accepts
`opts.stride`, `opts.padding`, `opts.batch_size`, `opts.use_bias`.

### `tf.layers.max_pool2d(graph, input, kernel_size[, opts])`

Builds a `MaxPool` operation. Options: `stride`, `padding` (`VALID` by
default), `name`. Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.batch_normalization(graph, input, channels[, opts])`

Builds gamma/beta variables, moving mean/variance, and runtime-conditional
normalization. Options: `training` (boolean or boolean graph output), `axes`
(default `{0}`), `epsilon` (1e-5), `momentum` (0.99), `dtype`, `name`. The
moving statistics update only while training is true. Returns
`{ output, gamma, beta, moving_mean, moving_variance, variables, initializers }`.

### `tf.layers.avg_pool`, `max_pool`

Generic pooling layer aliases taking `ksize`, `strides`, and `padding` via
`opts`.

### `tf.layers.avg_pool2d(graph, input, kernel_size[, opts])`

Builds an `AvgPool` operation. Options: `stride`, `padding` (`VALID` by
default), `name`. Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.global_avg_pool2d(graph, input[, opts])`

Averages the H/W dimensions and squeezes them, producing `[batch, channels]`.
Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.global_max_pool2d(graph, input[, opts])`

Max-pools the H/W dimensions and squeezes them, producing
`[batch, channels]`. Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.activation(graph, input, activation[, opts])`

Applies a named or functional activation without parameters. Returns
`{ output, variables = {}, initializers = {} }`.

### `tf.layers.reshape(graph, input, shape[, opts])`

Builds a `Reshape` operation. `shape` includes the batch dimension (use `-1`
for it). Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.permute(graph, input, perm[, opts])`

Builds a `Transpose` operation. `perm` includes the batch dimension, e.g.
`{ 0, 2, 1 }`. Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.upsampling2d(graph, input, scale[, opts])`

Nearest-neighbor resizes an NHWC input. Requires `opts.input_shape = { h, w,
c }`. Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.zero_padding2d(graph, input, padding[, opts])`

Pads an NHWC input. `padding` is a number or
`{ top, bottom, left, right }`. Returns `{ output, variables = {},
initializers = {} }`.

### `tf.layers.zero_padding1d`, `cropping1d`, `upsampling1d`

Sequence padding, cropping, and nearest-neighbor upsampling for `[batch, steps,
channels]` inputs. Cropping/upsampling use `opts.input_shape = { steps,
channels }`.

### `tf.layers.cropping2d(graph, input, cropping[, opts])`

Crops an NHWC input by a number or `{ top, bottom, left, right }`; requires
`opts.input_shape = { h, w, c }`.

### `tf.layers.zero_padding3d(graph, input, padding[, opts])`

Pads an NDHWC volume by a number or
`{ d0, d1, h0, h1, w0, w1 }`.

### `tf.layers.depthwise_conv2d(graph, input, multiplier, kernel_size[, opts])`

Depthwise convolution with bias and optional activation. Options include
`in_channels`, `stride`, `padding`, `dilation`, `use_bias`, `activation`,
`dtype`, and `name`. Returns
`{ output, weight, bias, variables, initializers, channels }`.

### `tf.layers.global_max_pool1d(graph, input[, opts])`

Max-pools the time dimension of `[batch, steps, channels]`, returning
`[batch, channels]`. Returns `{ output, variables = {}, initializers = {} }`.

### `tf.layers.max_pool1d`, `avg_pool1d`

Pool a rank-3 `[batch, steps, channels]` tensor. `opts.stride` defaults to the
kernel size and `opts.padding` to `"VALID"`.

### `tf.layers.global_avg_pool1d(graph, input[, opts])`

Reduces a rank-3 `[batch, steps, channels]` tensor over the time axis.

### `tf.layers.global_sum_pool1d`, `global_sum_pool2d`, `global_sum_pool3d`

Sum global pools over the spatial axes, preserving batch and channels.

### `tf.layers.identity`, `scale`

Return the input unchanged or multiply it by a numeric factor.

### `tf.layers.bias`, `scale_parameter`

Add a trainable bias or multiply by a trainable per-channel scale.

### `tf.layers.center`, `rms_normalization`, `instance_normalization`

Per-channel centering, RMS normalization, and per-instance normalization.

### `tf.layers.weight_normalization`, `spectral_normalization`

Normalize weights by row norm with a trainable gain, or by a power-iteration
spectral estimate. `batch_norm`, `layer_norm`, and `group_norm` are aliases.

### `tf.layers.group_normalization`, `local_response_normalization`

Group normalization for NHWC inputs (`opts.groups`) and LRN (`opts.depth_radius`,
`bias`, `alpha`, `beta`).

### `tf.layers.softmax`, `log_softmax`, `gelu`

Activation layers over the last axis.

### `tf.layers.l1_regularization`, `l2_regularization`, `elastic_net`

Graph regularization losses over a weight tensor; return `{ loss }`.

### `tf.layers.orthogonal_regularization`, `total_variation`

Orthogonal weight penalty and image total-variation loss.

### `tf.layers.relu`, `relu6`, `leaky_relu`, `elu`, `selu`

### `tf.layers.softplus`, `swish`, `mish`, `hard_sigmoid`, `hard_swish`

Activation layer wrappers returning `{ output, variables, initializers }`.

### `tf.layers.sigmoid`, `tanh`, `softsign`, `erf`, `erfc`

Additional activation layer wrappers without trainable variables.

### `tf.layers.cast`, `stop_gradient`, `is_nan`, `is_inf`, `is_finite`

Type conversion and tensor inspection layer wrappers. `cast` requires
`opts.dtype`.

### `tf.layers.equal`, `not_equal`, `greater`, `less`, `logical_and`

### `tf.layers.greater_equal`, `less_equal`, `logical_or`, `logical_not`,
`logical_xor`

Comparison and boolean logic layer wrappers returning boolean tensors.

### `tf.layers.reduce_sum`, `reduce_mean`, `reduce_max`, `reduce_min`,
`reduce_variance`

Reduction layer wrappers accepting `opts.axes` (default `{ 0 }`) and
`opts.keep_dims`.

### `tf.layers.reduce_prod`, `reduce_stddev`, `reduce_logsumexp`, `reduce_all`,
`reduce_any`

Additional reduction layer wrappers with `opts.axes` and `opts.keep_dims`.

### `tf.layers.quantize`, `dequantize`, `fake_quant_with_min_max_args`,
`fake_quant_with_min_max_vars`, `fake_quant_with_min_max_vars_per_channel`

Quantization layer wrappers. `quantize` returns `{ outputs }`; range arguments
are passed by tensor through `opts.min_range`/`opts.max_range`.

### `tf.layers.random_uniform_int(graph, opts)`

Bounded integer sampling layer; requires `opts.shape`, `opts.minval`, and
`opts.maxval`, plus optional `opts.dtype`/`opts.seed`.

### `tf.layers.random_gamma_grad`, `stateless_multinomial`

Random helper layers. `random_gamma_grad` requires `opts.alpha`/`opts.sample`;
`stateless_multinomial` requires `opts.logits`, `opts.num_samples`, and
`opts.seed`.

### `tf.layers.stateless_random_uniform_int`,
`stateless_random_uniform_v2`, `stateless_random_normal_v2`,
`stateless_random_truncated_normal_v2`,
`stateless_random_uniform_full_int_v2`, `stateless_random_gamma_v3`

Stateless samplers. Bounded integer sampling requires `opts.shape`,
`opts.seed`, `opts.minval`, and `opts.maxval`; V2/V3 layers require
`opts.shape`, `opts.key`, `opts.counter`, and `opts.alg` (plus `opts.alpha`
for gamma).

### `tf.layers.random_uniform`, `random_normal`, `random_shuffle`,
`random_gamma`, `random_poisson`, `truncated_normal`,
`parameterized_truncated_normal`

Random sampling layer wrappers. Shape-based samplers require `opts.shape`;
`random_gamma` requires `opts.alpha`; `random_poisson` requires `opts.rate`.

### `tf.layers.stateless_uniform`, `stateless_normal`,
`stateless_random_uniform_full_int`, `stateless_random_gamma`,
`stateless_random_poisson`

Stateless random sampling layer wrappers. Require `opts.shape` and `opts.seed`;
gamma/Poisson accept numeric or tensor `opts.alpha`/`opts.lam`.

### `tf.layers.image_transform`, `image_translate`, `image_scale`,
`image_rotate`, `scale_and_translate`

Image transform layer wrappers. Transforms require `opts.output_shape` and the
corresponding transform parameters; `scale_and_translate` requires
`opts.size`/`opts.scale`/`opts.translation`.

### `tf.layers.extract_glimpse`, `draw_bounding_boxes`,
`sample_distorted_bounding_box`, `non_max_suppression_overlaps`,
`resize_with_pad`

Glimpse, bounding-box, overlap suppression, and padded resize layer wrappers.
Operands are passed through `opts`; `sample_distorted_bounding_box` returns
`{ outputs }`.

### `tf.layers.rot90`, `central_crop`, `flip_left_right`, `flip_up_down`,
`transpose_image`

Image rotation, crop, flip, and channel-transpose layer wrappers.
`central_crop` requires `opts.fraction`; `rot90` accepts `opts.k`.

### `tf.layers.rgb_to_hsv`, `hsv_to_rgb`, `rgb_to_yiq`, `yiq_to_rgb`,
`rgb_to_yuv`, `yuv_to_rgb`, `rgba_to_rgb`, `rgb_to_rgba`,
`convert_image_dtype`, `adjust_jpeg_quality`, `per_image_standardization`,
`encode_jpeg_variable_quality`

Color conversion, JPEG round-trip/encode, and standardization layer wrappers.
JPEG helpers require `opts.quality`; `convert_image_dtype` requires
`opts.dtype`.

### `tf.layers.resize_bicubic_grad`, `scale_and_translate_grad`

Image gradient layers. `resize_bicubic_grad` requires `opts.grads` and
`opts.original_image`; `scale_and_translate_grad` also requires `opts.scale`
and `opts.translation` and supports `opts.kernel_type`/`opts.antialias`.

### `tf.layers.is_non_decreasing`, `is_strictly_increasing`, `floor_mod`,
`reciprocal_no_nan`, `cumulative_logsumexp`

Monotonicity checks and numerically stable math layer wrappers.
`cumulative_logsumexp` requires `opts.axis`.

### `tf.layers.stateless_random_binomial`, `stateless_truncated_normal`,
`stateless_shuffle`, `bincount`, `unique_with_counts`

Stateless distribution and counting layer wrappers. `bincount` requires
`opts.size`; `unique_with_counts` returns `{ outputs }`.

### `tf.layers.matrix_diag`, `matrix_logarithm`, `matrix_square_root`,
`matrix_exponential`, `log_matrix_determinant`

Matrix function layer wrappers. `matrix_logarithm` expects a complex input;
`log_matrix_determinant` returns `{ outputs }`.

### `tf.layers.hann_window`, `hamming_window`, `kaiser_window`,
`bartlett_window`, `blackman_window`

Spectral window layer wrappers. Require `opts.length`; `kaiser_window` also
requires `opts.beta`.

### `tf.layers.gaussian_window`, `bartlett_hann_window`, `bohman_window`,
`nuttall_window`, `flat_top_window`

Additional spectral window layer wrappers. Require `opts.length`; the Gaussian
window also requires `opts.stddev`.

### `tf.layers.rint`, `squared_difference`, `atan2`

Rounding, squared-difference, and two-argument arctangent layer wrappers.

### `tf.layers.resize_bilinear`, `resize_nearest_neighbor`,
`resize_bicubic`, `resize_area`, `resize_with_crop_or_pad`,
`resize_bilinear_grad`, `resize_nearest_neighbor_grad`,
`crop_and_resize_grad_image`, `crop_and_resize_grad_boxes`

Image resize layer wrappers. The interpolation variants require `opts.size`;
the crop/pad variant requires `opts.target_height` and `opts.target_width`;
the gradient variants require `opts.grads` plus `opts.original_image`/`opts.size`
or crop operands (`opts.boxes`, `opts.box_ind`, `opts.image_size`/`opts.image`).

### `tf.layers.encode_png`, `decode_png`, `encode_jpeg`, `decode_jpeg`,
`decode_image`, `decode_gif`, `decode_bmp`, `extract_jpeg_shape`

Image encode/decode layer wrappers. Decoders require `opts.contents`;
`encode_*` accept `uint8` images and return scalar strings.

### `tf.layers.sigmoid_cross_entropy_with_logits`,
`softmax_cross_entropy_with_logits`,
`sparse_softmax_cross_entropy_with_logits`, `log_poisson_loss`,
`weighted_cross_entropy_with_logits`

Loss layer wrappers. `weighted_cross_entropy_with_logits` requires
`opts.pos_weight`.

### `tf.layers.spectrogram`, `power_to_db`, `amplitude_to_db`,
`vorbis_window`, `string_split`

Spectrogram and string-splitting layer wrappers. `vorbis_window` requires
`opts.length`; `string_split` requires `opts.separator` and returns
`{ outputs }`.

### `tf.layers.moments`, `embedding_lookup`, `l2_loss`,
`compute_average_loss`, `lrn`

Normalization, embedding, loss, and LRN layer wrappers. `compute_average_loss`
requires `opts.global_batch_size`; `moments` returns `{ outputs }`.

### `tf.layers.bytes_split`, `unicode_split`, `random_brightness`,
`random_contrast`, `bucketize`

String splitting, random color adjustment, and bucketization layer wrappers.
`unicode_split` returns `{ outputs }`; `random_brightness` requires
`opts.max_delta`; `bucketize` requires `opts.boundaries`.

### `tf.layers.encode_base64`, `decode_base64`, `read_file`, `write_file`,
`matching_files`

Base64 and filesystem layer wrappers. File paths/patterns may be strings or
string tensors; `write_file` requires `opts.filename` and `opts.contents`.

### `tf.layers.add_n`, `complex_abs`, `conj`, `real`, `imag`

Tensor addition and complex-number layer wrappers. `complex_*` expect complex
inputs except `add_n`, which sums a list of tensors.

### `tf.layers.searchsorted(graph, sorted_inputs, values[, opts])`

Sorted-sequence search layer wrapper accepting `opts.side` (`left`/`right`).

### `tf.layers.meshgrid(graph, inputs[, opts])`

Meshgrid layer wrapper returning `{ outputs }`; accepts `opts.indexing`
(`xy`/`ij`).

### `tf.layers.zero_fraction(graph, input[, opts])`

Zero-fraction layer wrapper returning the scalar fraction of zero elements.

### `tf.layers.dense_bincount(graph, input, opts)`

Dense bincount layer; requires `opts.size` and accepts optional
`opts.weights`/`opts.binary_output`.

### `tf.layers.histogram_fixed_width(graph, input, opts)`

Histogram layer; requires `opts.value_range` and `opts.nbins`.

### `tf.layers.broadcast_args`, `broadcast_dynamic_shape`

Dynamic broadcast shape layers; take two shape tensors or tables.

### `tf.layers.unique_v2`, `unique_with_counts_v2`

Axis-aware unique layers returning `{ outputs }`; require `opts.axis`.

### `tf.layers.stateless_random_get_key_counter`,
`stateless_random_get_key_counter_alg`, `stateless_random_get_alg`

Layers exposing stateless random key/counter/algorithm derivation; require
`opts.seed` for the key/counter variants.

### `tf.layers.max_pool_grad_grad_v2`

Second-order max-pooling V2 layer; requires `opts.orig_input`,
`opts.orig_output`, and `opts.grad`.

### `tf.layers.count_nonzero`, `lower_bound`, `upper_bound`, `unravel_index`,
`sparse_slice_grad`

Counting, bound, unraveling, and sparse-slice gradient layers. `unravel_index`
requires `opts.dims`; `sparse_slice_grad` requires `opts.backprop`,
`opts.indices`, `opts.start`, and `opts.output_indices`.

### `tf.layers.pad_constant`, `mirror_pad`, `mirror_pad_grad`

Padding layers; require `opts.paddings` plus `opts.value` (`pad_constant`) or
optional `opts.mode` (`mirror_pad`/`mirror_pad_grad`).

### `tf.layers.conjugate_transpose`, `population_count`, `list_diff`,
`igamma_grad_a`, `dawsn`

Complex/bit/special layer wrappers. `conjugate_transpose` requires
`opts.perm`; `list_diff` returns `{ outputs }`.

### `tf.layers.quantize_and_dequantize_v4(graph, opts)`

Quantize/dequantize V4 layer; requires `opts.input`, `opts.input_min`, and
`opts.input_max` and accepts the V4 attributes such as `opts.num_bits`,
`opts.range_given`, `opts.signed_input`, and `opts.round_mode`.

### `tf.layers.quantize_and_dequantize_v3`, `quantize_and_dequantize_v2`,
`quantize_and_dequantize_v4_grad`,
`fake_quant_with_min_max_args_gradient`,
`fake_quant_with_min_max_vars_gradient`,
`fake_quant_with_min_max_vars_per_channel_gradient`

Quantization helpers. QDQ V2/V3/V4-grad require `opts.input`/`opts.input_min`/
`opts.input_max` (and `opts.gradients` for the V4 gradient); fake-quant
gradients require `opts.gradients` and `opts.inputs` (plus `opts.min`/`opts.max`
for the vars variants; per-channel uses rank-1 min/max).

### `tf.layers.expint`, `fresnel_cos`, `fresnel_sin`, `spence`, `lrn_grad`,
`inv_grad`

Special-function and gradient layers. `lrn_grad` requires
`opts.input_grads`, `opts.input_image`, and `opts.output_image`; `inv_grad`
requires `opts.y`/`opts.dy`.

### `tf.layers.dynamic_partition`, `dynamic_stitch`, `parallel_concat`,
`fingerprint`

Dynamic partition/merge and fingerprint layers. `dynamic_partition` requires
`opts.partitions`/`opts.num_partitions` and returns `{ outputs }`;
`dynamic_stitch` requires `opts.indices`/`opts.data`;
`parallel_concat` requires `opts.values`/`opts.shape`.

### `tf.layers.sparse_to_dense(graph, opts)`

Sparse-to-dense layer; requires `opts.indices`, `opts.output_shape`,
`opts.values`, and `opts.default_value`.

### `tf.layers.sparse_reduce_sum`, `sparse_reduce_max`

Sparse reduction layers; require `opts.indices`, `opts.values`, `opts.shape`,
and `opts.axes`.

### `tf.layers.sparse_fill_empty_rows(graph, opts)`

Fills empty sparse rows; requires `opts.indices`, `opts.values`,
`opts.dense_shape`, and `opts.default_value` and returns `{ outputs }`.

### `tf.layers.sparse_segment_sum_grad_v2`,
`sparse_segment_mean_grad_v2`, `sparse_segment_sqrt_n_grad_v2`

Sparse segment gradient V2 layers; require `opts.grad`, `opts.indices`,
`opts.segment_ids`, and `opts.output_dim0`, returning `{ outputs }`.

### `tf.layers.sparse_add_grad`, `sparse_fill_empty_rows_grad`,
`sparse_segment_sum_grad`, `sparse_segment_mean_grad`,
`sparse_segment_sqrt_n_grad`

Sparse gradient layer wrappers. `sparse_add_grad` requires `opts.backprop`,
`opts.a_indices`, `opts.b_indices`, `opts.sum_indices`;
`sparse_fill_empty_rows_grad` requires `opts.reverse_index_map` and
`opts.grad_values`; segment gradient layers require `opts.grad`, `opts.indices`,
`opts.segment_ids`, and `opts.output_dim0`.

### `tf.layers.sparse_reduce_sum_sparse`, `sparse_reduce_max_sparse`

Layers returning sparse reduction components (`{ outputs }`); require
`opts.indices`, `opts.values`, `opts.shape`, and `opts.axes`.

### `tf.layers.sparse_softmax(graph, opts)`

Sparse softmax layer over stored values; requires `opts.indices`,
`opts.values`, and `opts.shape`.

### `tf.layers.sparse_reorder(graph, opts)`

Sparse reorder layer; requires `opts.indices`, `opts.values`, and `opts.shape`
and returns `{ outputs }`.

### `tf.layers.sparse_reshape`, `sparse_add`, `sparse_slice`,
`sparse_dense_cwise_add`, `sparse_dense_cwise_mul`, `sparse_dense_cwise_div`

Additional sparse layer wrappers. `sparse_reshape` requires `opts.indices`,
`opts.shape`, and `opts.new_shape`; `sparse_add` requires both sparse triplets;
`sparse_slice` requires `opts.start`/`opts.size`; the cwise variants require
`opts.dense`. Multi-output variants return `{ outputs }`.

### `tf.layers.sparse_bincount(graph, opts)`

Sparse bincount layer; requires `opts.indices`, `opts.values`,
`opts.dense_shape`, and `opts.size`, plus optional `opts.weights`.

### `tf.layers.dense_count_sparse_output(graph, opts)`

Dense sparse count layer; requires `opts.values` and accepts optional
`opts.weights`, `opts.output_type`, `opts.minlength`, `opts.maxlength`, and
`opts.binary_output`.

### `tf.layers.sparse_count_sparse_output(graph, opts)`

Sparse count layer; requires `opts.indices`, `opts.values`, and
`opts.dense_shape`, returning `{ outputs }`.

### `tf.layers.random_index_shuffle(graph, opts)`

Shuffle layer; requires `opts.index`, `opts.seed`, and `opts.max_index`.

### `tf.layers.sparse_sparse_minimum`, `sparse_sparse_maximum`,
`string_split_v2`

Sparse-sparse min/max layers require both sparse triplets and return
`{ outputs }`; `string_split_v2` requires `opts.separator` and accepts
`opts.maxsplit`.

### `tf.layers.sparse_concat`, `sparse_tensor_dense_matmul`,
`sparse_tensor_dense_add`, `sparse_matmul`

Sparse concat and sparse/dense product layers. `sparse_concat` requires
`opts.indices`, `opts.values`, `opts.shapes` and optional `opts.concat_dim`;
the product/add layers require `opts.indices`, `opts.values`, `opts.shape`,
and `opts.dense`; `sparse_matmul` accepts `opts.a_is_sparse`/`opts.b_is_sparse`
and transpose flags.

### `tf.layers.roll`, `unstack`, `ensure_shape`, `nextafter`, `cross`

Shape, packing, and vector layer wrappers. `unstack` returns `{ outputs }`;
`roll`/`ensure_shape` require `opts.shift`/`opts.axis` and `opts.shape`.

### `tf.layers.argsort`, `invert_permutation`, `norm`, `diag_part`, `vecmat`

Sorting, permutation, norm, diagonal, and vector-matrix layer wrappers.
`argsort` requires `opts.length`.

### `tf.layers.batch_matmul`, `matvec`, `broadcast_to`, `reverse_sequence`,
`tensor_scatter_nd_add`

Matrix, broadcast, sequence reversal, and scatter-add layer wrappers.
`broadcast_to` requires `opts.shape`; `reverse_sequence` requires `opts.lengths`;
`tensor_scatter_nd_add` requires `opts.tensor`, `opts.indices`, `opts.updates`.

### `tf.layers.batch_to_space_nd`, `space_to_batch_nd`,
`tensor_scatter_nd_sub`, `tensor_scatter_nd_min`, `tensor_scatter_nd_max`

Space/batch transform and scatter reduction layer wrappers. Transform layers
require `opts.block_shape` plus `opts.crops`/`opts.paddings`; scatter layers
require `opts.tensor`, `opts.indices`, `opts.updates`.

### `tf.layers.concat`, `einsum`, `unicode_transcode`, `zeros`, `ones`

Concatenation, contraction, Unicode transcoding, and constant-creation layer
wrappers. `concat` requires `opts.axis`; `einsum` requires `opts.equation` and
`opts.inputs`; `zeros`/`ones` require `opts.shape`.

### `tf.layers.serialize_tensor`, `parse_tensor`

Tensor serialization and parsing layer wrappers. `parse_tensor` requires
`opts.serialized`.

Tensor serialization layer wrapper.

### `tf.layers.string_to_hash_bucket`

String bucket-hashing layer wrapper requiring `opts.num_buckets`.

### `tf.layers.bias_add`, `log_sigmoid`, `selu_grad`, `div`, `complex_tensor`

Bias, log-sigmoid, SELU gradient, division, and complex-construction layer
wrappers.

### `tf.layers.bitcast`, `approximate_equal`, `eigvalsh`, `identity_n`,
`prevent_gradient`

Utility layer wrappers. `bitcast` requires `opts.dtype`; `identity_n` returns
`{ outputs }`; `prevent_gradient` accepts `opts.message`.

### `tf.layers.argmax`, `argmin`, `cumsum`, `cumprod`, `sort`

Index, cumulative, and sorting layer wrappers. `argmax`/`argmin` default to the
last axis; `cumsum`/`cumprod` require `opts.axis`; `sort` requires a static last
dimension.

### `tf.layers.expand_dims`, `squeeze`, `transpose`, `split`, `stack`

Shape manipulation layer wrappers. `transpose` requires `opts.perm`, `split`
requires `opts.num_or_size_splits`, and `stack` accepts a list of tensors.

### `tf.layers.tile`, `gather`, `one_hot`, `pad`, `reverse`

Data manipulation layer wrappers. Require `opts.multiples`, `opts.depth`,
`opts.paddings`, or `opts.axes` respectively; `gather` takes explicit indices.

### `tf.layers.range`, `linspace`, `eye`, `fill`, `zeros_like`

Sequence and constant generator layers. Require `opts.limit`, `opts.stop` and
`opts.num`, `opts.size`, or `opts.dims` and `opts.value`.

### `tf.layers.ones_like`, `boolean_mask`, `where`, `unique`, `in_top_k`

Selection and comparison layer wrappers. `unique` returns `{ outputs }` with
values and indices; `in_top_k` returns a boolean tensor.

### `tf.layers.sequence_mask`, `pad_to_bounding_box`, `crop_to_bounding_box`,
`resize_bilinear`, `resize_nearest_neighbor`

Sequence masking and image geometry layer wrappers. Require `opts.maxlen`,
bounding-box fields, or `opts.size`.

### `tf.layers.random_crop`, `random_flip_left_right`, `random_flip_up_down`,
`adjust_brightness`, `adjust_contrast`

Image augmentation layer wrappers. `random_crop` requires `opts.height` and
`opts.width`; brightness/contrast require `opts.delta`/`opts.factor`.

### `tf.layers.random_hue`, `random_saturation`, `random_jpeg_quality`,
`rgb_to_grayscale`, `grayscale_to_rgb`

Image color layer wrappers. JPEG quality requires `opts.min_jpeg_quality` and
`opts.max_jpeg_quality`.

### `tf.layers.adjust_gamma`, `adjust_hue`, `adjust_saturation`,
`resize_bicubic`, `resize_area`

Image adjustment and resize filter layer wrappers. Adjustments require
`opts.gamma`, `opts.delta`, or `opts.factor`; resizes require `opts.size`.

### `tf.layers.crop_and_resize`, `non_max_suppression`,
`non_max_suppression_padded`, `non_max_suppression_with_scores`,
`combined_non_max_suppression`

Detection layer wrappers. NMS helpers return `{ outputs }`; crop requires
`opts.boxes`, `opts.box_ind`, and `opts.crop_size`.

### `tf.layers.l2_normalize`, `clip_by_value`, `clip_by_norm`,
`clip_by_global_norm`, `clip_by_average_norm`

Normalization and gradient-clipping layer wrappers. Clip layers require
`opts.clip_norm`; `clip_by_value` requires `opts.minimum` and `opts.maximum`.

### `tf.layers.slice`, `strided_slice`, `gather_nd`, `scatter_nd`,
`tensor_scatter_nd_update`, `tensor_strided_slice_update`, `decode_padded_raw`,
`decode_compressed`, `decode_json_example`

Advanced indexing and decoding layer wrappers. `slice`/`strided_slice` require
`opts.begin` and `opts.size`/`opts.end`; `scatter_nd` requires `opts.shape`;
`tensor_strided_slice_update` requires input/begin/finish/strides/value;
`decode_padded_raw` requires `opts.fixed_length`; `decode_compressed` accepts
`opts.compression_type`.

### `tf.layers.dilation2d`, `dilation2d_backprop_input`,
`dilation2d_backprop_filter`

Grayscale dilation layers. `dilation2d` requires `opts.input`/`opts.filter`;
gradient layers also require `opts.out_backprop`; strides/rates/padding are
optional.

### `tf.layers.accumulate_n_v2`, `mfcc`

Accumulation/MFCC layers. `accumulate_n_v2` requires `opts.inputs`/`opts.shape`;
`mfcc` requires `opts.sample_rate` and accepts frequency/channel/coefficient
options.

### `tf.layers.data_format_dim_map`, `data_format_vec_permute`,
`euclidean_norm`, `tile_grad`, `check_numerics_v2`

Layout mapping, norm, tile-gradient, and numerics layer wrappers.
`tile_grad` requires `opts.multiples`; data-format layers accept
`opts.src_format`/`opts.dst_format`.

### `tf.layers.depth_to_space`, `space_to_depth`, `batch_to_space`,
`space_to_batch`, `extract_image_patches`

Tensor layout layer wrappers. Require `opts.block_size` or `opts.block_shape`;
patches require `opts.ksizes` and `opts.strides`.

### `tf.layers.rfft`, `rfft2d`, `rfft3d`, `irfft3d`, `fftshift`, `mfccs`,
`log_mel_spectrogram`, `fftnd`, `ifftnd`, `stft`, `inverse_stft`

Spectral and audio layer wrappers. FFTs require `opts.fft_length`; MFCC/log-mel
accept `opts.num_mel_bins`, `opts.sample_rate`, and frequency edges.

### `tf.layers.audio_spectrogram`, `linear_to_mel_weight_matrix`,
`mfccs_from_log_mel_spectrograms`, `encode_wav`, `decode_wav`

Audio processing layer wrappers. WAV encoding requires float32 audio;
`decode_wav` returns `{ outputs }` with audio and sample rate.

### `tf.layers.fft`, `ifft`, `fft2d`, `ifft2d`, `fft3d`

Complex FFT layer wrappers. Inputs must be complex tensors built with
`tf.complex_tensor`. `fftnd`/`ifftnd` require matching `opts.fft_length` and
`opts.axes` lists.

### `tf.layers.ifft3d`, `irfft`, `irfft2d`, `ifftshift`, `angle`

Inverse spectral layer wrappers. `irfft`/`irfft2d`/`irfft3d` require
`opts.fft_length`; `ifftshift` requires `opts.axes`.

### `tf.layers.lbeta`, `lgamma`, `digamma`, `erfinv`, `ndtri`

Special math layer wrappers over the corresponding TensorFlow ops.

### `tf.layers.zeta`, `igamma`, `igammac`, `polygamma`, `betainc`

Binary special math layer wrappers over the corresponding TensorFlow ops.

### `tf.layers.bessel_i0`, `bessel_i1`, `bessel_j0`, `bessel_j1`, `bessel_y0`

### `tf.layers.bessel_y1`, `bessel_k0`, `bessel_k1`, `bessel_i0e`, `bessel_i1e`,
`bessel_k0e`, `bessel_k1e`

Bessel function layer wrappers over the corresponding TensorFlow ops.

### `tf.layers.string_length`, `substr`, `string_join`, `regex_replace`,
`static_regex_replace`, `static_regex_full_match`, `as_string`

String processing layer wrappers. `substr` requires `opts.pos`/`opts.len`;
`string_join` requires `opts.inputs`; `regex_replace` and
`static_regex_replace` require `opts.pattern`/`opts.rewrite`; the static match
layer requires `opts.pattern`.

### `tf.layers.string_lower`, `string_upper`, `string_strip`, `reduce_join`,
`ngrams`

String transform layer wrappers. `reduce_join` requires `opts.axis`; `ngrams`
requires `opts.data_splits`/`opts.ngram_widths` and returns `{ outputs }`.

### `tf.layers.string_format`, `string_to_number`,
`string_to_hash_bucket_fast`, `unicode_encode`, `unicode_decode`

String conversion and Unicode layer wrappers. `unicode_decode` returns
`{ outputs }`.

### `tf.layers.unicode_script`, `unicode_decode_with_offsets`,
`unsorted_segment_join`, `regex_full_match`, `string_to_hash_bucket_strong`

Unicode, segment join, regex, and strong hash layer wrappers.
`unicode_decode_with_offsets` returns `{ outputs }`.

### `tf.layers.xlogy`, `xdivy`, `xlog1py`, `next_after`, `divide_no_nan`

Numerically stable binary math layer wrappers.

### `tf.layers.matmul`, `tensordot`, `outer`, `trace`, `diag`

Linear algebra layer wrappers. `tensordot` requires `opts.axes`.

### `tf.layers.matrix_transpose`, `matrix_determinant`, `matrix_inverse`,
`cholesky`, `qr`, `eigh`

Matrix decomposition layer wrappers. `qr` returns `{ outputs }`.

### `tf.layers.matrix_solve`, `matrix_solve_ls`, `cholesky_solve`,
`matrix_triangular_solve`, `banded_triangular_solve`, `cholesky_grad`,
`matrix_power`

Matrix solve and power layer wrappers. `matrix_power` requires `opts.power`;
`banded_triangular_solve` requires `opts.matrix` and `opts.rhs`.

### `tf.layers.svd`, `lu`, `eig`, `eigvals`, `self_adjoint_eig`

Eigen decomposition layer wrappers; multi-output variants return `{ outputs }`.

### `tf.layers.matrix_rank`, `pinv`, `logdet`, `slogdet`, `global_norm`

Matrix rank, pseudoinverse, log-determinant, and global norm layer wrappers.
`slogdet` returns `{ outputs }`.

### `tf.layers.matrix_diag_part`, `matrix_set_diag`, `matrix_band_part`,
`tridiagonal_solve`, `tridiagonal_matmul`

Diagonal, band, and tridiagonal linear algebra layer wrappers.
`tridiagonal_solve`/`tridiagonal_matmul` take their operands through `opts`.

### `tf.layers.segment_sum`, `segment_mean`, `segment_min`, `segment_max`,
`segment_prod`

Segment reduction layer wrappers over contiguous integer segment IDs.

### `tf.layers.sparse_segment_sum`, `sparse_segment_mean`,
`sparse_segment_sqrt_n`, `unsorted_segment_sum`, `unsorted_segment_prod`

Sparse and unsorted segment reduction layer wrappers; operands are passed via
`opts` (`indices`/`segment_ids`, `num_segments`).

### `tf.layers.unsorted_segment_min`, `unsorted_segment_max`,
`sparse_segment_sum_with_num_segments`,
`sparse_segment_mean_with_num_segments`,
`sparse_segment_sqrt_n_with_num_segments`

Additional unsorted and sparse segment layer wrappers; operands are passed
through `opts`.

### `tf.layers.attention(graph, query, key, value[, opts])`

Scaled dot-product attention over rank-3 `[batch, time, features]` tensors.
Requires `opts.query_shape` and `opts.key_shape` as `{ time, features }`.
Returns `context, weights`. `opts.causal` adds a lower-triangular mask;
`opts.mask` adds an explicit additive mask.

### `tf.layers.multi_head_attention(graph, query, key, value[, opts])`

Projects query/key/value, splits them into `opts.num_heads` heads of
`opts.key_dim`/`opts.value_dim`, applies scaled dot-product attention, and
projects to `opts.output_dim`. Requires `query_shape`, `key_shape`, and
optionally `value_shape`. Returns a table with `output`, `weights`, `variables`,
and `initializers`. The layer is composed from portable ops and is trainable.

### `tf.layers.positional_encoding(graph, input[, opts])`

Adds a fixed sinusoidal encoding to a `[batch, time, features]` tensor.
Requires `opts.input_shape = { time, features }`; feature count must be even.
Returns `{ output, variables, initializers }`.

### `tf.layers.transformer_block(graph, input[, opts])`

Pre-norm transformer block: multi-head self-attention + residual + layer norm,
then a two-layer feed-forward + residual + layer norm. Requires
`opts.input_shape = { time, features }`; accepts `num_heads`, `key_dim`,
`ff_dim`, and `causal`. Returns `{ output, variables, initializers }`.

### `tf.layers.upsampling3d(graph, input, scale[, opts])`

Nearest-neighbor 3-D upsampling for an NDHWC volume. `scale` is a number or
`{ d, h, w }`; requires `opts.input_shape = { d, h, w, c }`. Implemented with
reshape/tile/reshape and trainable through those ops.

### `tf.layers.lstm(graph, input[, hidden[, opts]])`

Unrolled LSTM for fixed-length `[batch, time, input]` sequences. Requires
`opts.input_shape = { time, input }` and `opts.units`. Returns `output`,
`h`, `c`, `variables`, and `initializers`. `hidden` may supply `{ h, c }`
tensors; otherwise zero states are created.

### `tf.layers.gru(graph, input[, hidden_state[, opts]])`

Unrolled GRU with input and recurrent gate projections for static-length
sequences. Requires `opts.input_shape` and `opts.units`; returns `output`, `h`,
`variables`, and `initializers`.

### `tf.layers.conv3d(graph, input, filters, kernel_size[, opts])`

NDHWC 3-D convolution with `opts.in_channels`, strides, dilation, padding,
bias, and activation. It is implemented as a depth-slice composition of
portable Conv2D kernels because the C library's native Conv3D op has no
registered gradient; it supports SAME/VALID padding, strides, and dilation and
is trainable. The tradeoff is one Conv2D per kernel depth slice.

### `tf.layers.max_pool3d`, `avg_pool3d`, `global_avg_pool3d`, `global_max_pool3d`

3-D pooling over NDHWC tensors. The global variants reduce the depth, height,
and width axes.

### `tf.layers.separable_conv2d(graph, input, filters, kernel_size[, opts])`

Depthwise + pointwise convolution. Requires `opts.in_channels` and accepts
`opts.depth_multiplier`, `opts.stride`, `opts.padding`, `opts.dilation`,
`opts.use_bias`, and `opts.activation`. The implementation composes
`DepthwiseConv2dNative` and `Conv2D` because the C library on the supported
hosts does not register the fused `SeparableConv2D` op.

### `tf.layers.layer_normalization(graph, input[, opts])`

Normalizes the last dimensions named by `opts.normalized_shape` and learns
`gamma`/`beta`. `opts.epsilon` defaults to `1e-5`.

### `tf.layers.embedding` padding

`opts.padding_idx` accepts a zero-based row index; that embedding row is
initialized to zero. Indices remain zero-based because they feed `GatherV2`
directly.

### `tf.layers.dense(graph, input, units, opts)`

Builds a Dense layer with a `[input_size, units]` weight variable and optional
bias. Required option: `input_size`. Other options: `use_bias` (true),
`activation` (`"relu"`, `"sigmoid"`, `"tanh"`, a custom function, or nil),
`dtype`, `name`.

Returns `{ output, weight, bias, variables, initializers, input_size, units }`.

### `tf.layers.dropout(graph, input, rate[, opts])`

Builds an inverted-dropout mask from the dynamic input shape. Options:
`training` (default true; false returns the input unchanged; a boolean graph
output switches at runtime), `seed`, `seed2`, `dtype`, `name`. Returns
`{ output }`.

### `tf.layers.gaussian_noise(graph, input, stddev[, opts])`

Adds stateless Gaussian noise; `opts.training = false` returns the input.

### `tf.layers.gaussian_dropout`, `spatial_dropout1d`, `spatial_dropout2d`, `spatial_dropout3d`

Inverted dropout masks for dense, sequence, image, and volume inputs. Accept
`opts.rate`, `opts.seed`, and `opts.training`.

### `tf.layers.alpha_dropout(graph, input, rate[, opts])`

Alpha dropout with the fixed SELU-compatible alpha constants.

### `tf.layers.add`, `subtract`, `multiply`, `average`, `concatenate`

Merge layers over an input list. `concatenate` accepts `opts.axis` (default
`-1`); the others accept `opts.dtype` and `opts.name`.

### `tf.layers.maximum`, `minimum`, `dot`, `cosine_similarity`

Elementwise maximum/minimum and pairwise dot/cosine merge layers.

### `tf.layers.divide`, `floor_divide`, `mod`, `pow`, `negative`

Arithmetic layer wrappers over division, floor-mod, power, and negation.

### `tf.layers.floor_div`, `truncate_div`, `truncate_mod`, `crelu`

Integer division variants and concatenated ReLU layer wrappers.

### `tf.layers.bias_add_grad`, `leaky_relu_grad`

Bias and leaky ReLU gradient layer wrappers.

### `tf.layers.relu_grad`, `relu6_grad`, `elu_grad`, `softplus_grad`,
`tanh_grad`, `sigmoid_grad`, `softsign_grad`, `rsqrt_grad`, `sqrt_grad`,
`reciprocal_grad`

Activation gradient layer wrappers taking gradients and forward features/outputs.

### `tf.layers.max_pool_grad_grad`, `max_pool3d_grad_grad`

Second-order max-pooling gradient layers; require `opts.orig_input`,
`opts.orig_output`, and `opts.grad`.

### `tf.layers.avg_pool_grad`, `max_pool_grad`, `avg_pool3d_grad`,
`max_pool3d_grad`, `max_pool_with_argmax`

Pooling gradient layer wrappers. Operands are passed via `opts`; the argmax
variant returns `{ outputs }`.

### `tf.layers.conv2d_backprop_input`, `conv2d_backprop_filter`,
`depthwise_conv2d_backprop_input`, `depthwise_conv2d_backprop_filter`,
`conv3d_backprop_filter`

Convolution gradient layer wrappers; operands are passed via `opts`.

### `tf.layers.fused_batch_norm`, `fused_batch_norm_v3`,
`fused_batch_norm_grad`, `conv3d_transpose`, `ctc_loss`

Fused batch normalization, 3-D transposed convolution, and CTC loss layer
wrappers. Multi-output variants return `{ outputs }`.

### `tf.layers.top_k`, `nce_loss`, `sampled_softmax_loss`,
`ctc_greedy_decoder`, `ctc_beam_search_decoder`

Top-k selection, sampled classification losses, and CTC decoder layer wrappers.
Operands are passed via `opts`; multi-output variants return `{ outputs }`.

### `tf.layers.exp`, `log`, `sqrt`, `abs`, `sign`

### `tf.layers.sin`, `cos`, `tan`, `floor`, `ceil`

Elementwise math layer wrappers without trainable variables.

### `tf.layers.acos`, `asin`, `atan`, `sinh`, `cosh`

Inverse trigonometric and hyperbolic layer wrappers without trainable
variables.

### `tf.layers.asinh`, `acosh`, `atanh`, `expm1`, `shape`

Inverse hyperbolic and tensor shape layer wrappers without trainable variables.

### `tf.layers.rank`, `size`

Rank and total-element count layer wrappers returning `int32` scalars.

### `tf.layers.bitwise_and`, `bitwise_or`, `bitwise_xor`, `left_shift`,
`right_shift`, `invert`

Integer bitwise layer wrappers without trainable variables.

### `tf.layers.round`, `rsqrt`, `reciprocal`, `square`, `log1p`

Additional elementary math layer wrappers without trainable variables.

### `tf.layers.cropping3d(graph, input, cropping[, opts])`

Crops an NDHWC volume by a number or six values
`{ d0, d1, h0, h1, w0, w1 }`; requires `opts.input_shape`.

### `tf.layers.flatten(graph, input, input_size[, opts])`

Reshapes batched input to `[-1, input_size]`. Options: `name`, `dtype`.
Returns `{ output, input_size, variables = {}, initializers = {} }`.

### `tf.layers.embedding(graph, input, input_dim, output_dim[, opts])`

Builds an embedding table and gathers `input` indices. Options: `indices_dtype`
(default `int32`), `dtype`, `name`. Returns
`{ output, weight, variables, initializers, input_dim, output_dim }`.

### `tf.layers.sequential(graph, input, definitions, input_size)`

Chains Dense layers. Each definition is `{ units = n, options = {...} }`.
Returns the layer list. The caller must run every layer initializer.

## Sequential model

```lua
local model = tf.Sequential.new({ input_shape = { 2 } })
model:add({ units = 4, options = { activation = "relu" } })
model:add({ type = "conv1d", filters = 8, kernel_size = 3,
  options = { padding = "SAME", activation = "relu" } })
model:add({ type = "conv2d", filters = 8, kernel_size = 3,
  options = { padding = "SAME", activation = "relu" } })
model:add({ type = "conv2d_transpose", filters = 8, kernel_size = 3,
  stride = 2, options = { padding = "SAME", activation = "relu" } })
model:add({ type = "max_pool2d", kernel_size = 2, stride = 2 })
model:add({ type = "avg_pool2d", kernel_size = 2, stride = 2 })
model:add({ type = "global_avg_pool2d" })
model:add({ type = "global_max_pool2d" })
model:add({ type = "activation", activation = "relu" })
model:add({ type = "batchnorm" })            -- channels inferred from the stack
model:add({ type = "dropout", rate = 0.2 })  -- train-only; inference is identity
model:add({ type = "flatten" })       -- optional, no parameters
model:add({ units = 1 })
model:compile({ loss = "mse", optimizer = { type = "adam", learning_rate = 0.01 } })
local history = model:fit(x, y, { epochs = 10, batch_size = 32 })
local prediction = model:predict(x)
local probabilities = model:predict_proba(x)  -- softmax probabilities
local classes = model:predict_classes(x)      -- int64 argmax labels
local loss, metrics = model:evaluate(x, y)
model:save("model.ckpt")
model:load("model.ckpt")
model:close()
```

- Inputs are batched Lua tables: `input_shape = { features }` expects
  `{{f1, f2}, ...}`. Convolutional models use NHWC-shaped input:
  `input_shape = { height, width, channels }`; Conv1D uses
  `input_shape = { steps, channels }`; add Flatten before Dense.
- `{ type = "conv2d_transpose", filters = n, kernel_size = k }` builds a
  transposed convolution; its output spatial shape is inferred from `stride`
  and `padding`, or set explicitly with
  `output_shape = { height, width, filters }`.
- `{ type = "embedding", input_dim = n, output_dim = d }` builds text/index
  embeddings; an embedding-first model defaults its input dtype to `int32`.
  Set `input_dtype` explicitly when mixing integer inputs with other layers;
  combine with Flatten before Dense layers.
- Supported losses: `"mse"`/`"mean_squared_error"`,
  `"binary_cross_entropy"`/`"bce"`, `"mae"`/`"mean_absolute_error"`,
  `"softmax_cross_entropy"`/`"cce"`,
  `"sparse_softmax_cross_entropy"`/`"sparse_ce"` (integer labels), or a custom
  function
  `function(graph, predictions, targets) ... end`.
- Supported optimizers: `adam`, `adamw`, `sgd`/`gradient_descent`, `rmsprop`,
  `adagrad`, `adadelta`, `ftrl`, `proximal_adagrad`, `centered_rmsprop`, and
  `momentum`.
- `metrics = { "accuracy" }` adds per-epoch class accuracy; targets are one-hot
  (or integer indices for sparse losses) and the output has class columns.
- `metrics = { "binary_accuracy" }` thresholds probability outputs against
  `0`/`1` targets.
- `class_weight = { [0] = 1, [1] = 2 }` weights sparse class losses; keys are
  TensorFlow class indices (0-based).
- `label_smoothing = 0.1` smooths sparse targets before softmax
  cross-entropy.
- `metrics = { "accuracy", "top_3_accuracy" }` adds top-k accuracy for both
  sparse and one-hot labels.
- `sample_weight = { 1, 2, ... }` scales per-example losses for MSE, MAE,
  BCE, CCE, and sparse CE; pass the same option to `evaluate` for weighted
  validation.
- `fit` accepts `shuffle = true` and `validation_split` (fraction of the tail
  held out when `validation_data` is absent); it returns
  `{ loss = { per_epoch, ... } }`; with
  `validation_data = { x, y }` it also returns `val_loss`.
- `callbacks` may contain tables with `on_train_begin(history, model)`,
  `on_epoch_end(history, epoch, model)`, and `on_train_end(history, model)`
  functions. Set `history.stop_training = true` to end training early.
- `count_params()` returns the total number of weights and biases;
  `layer_count()`, `get_layer(index)`, and `pop_layer()` inspect/modify the
  layer definitions; `set_learning_rate(rate)`/`get_learning_rate()` control
  the current learning rate;
  `summary()` renders the layer stack and total;
- `get_config()` returns a serializable architecture/compile table;
  `save_config(path)` and `load_config(path)` use a trusted Lua-literal file;
  `Sequential.from_config(table)` reconstructs a model;
- `get_weights()` returns variable tensors and `set_weights(list)` assigns them;
- `save`/`load` use the portable tensorflow-lua checkpoint format;
  `save_native`/`load_native` use TensorFlow V2 checkpoints for model weights;
  `save_training`/`load_training` also persist optimizer slots and epoch
  metadata so training can resume (small floating-point drift is possible).
- `export(path)` writes the graph as a GraphDef protobuf.

### Inference-only models

`compile({ optimizer = "none" })` builds a Sequential model without optimizer
updates. It supports `predict`/`evaluate`, and is required for architectures
containing inference-only or unsupported-gradient ops. Calling `fit` then
raises a clear error.

### Tensor mini-batches

`model:compile({ gradient_accumulation_steps = 4 })` accumulates gradients
over micro-batches and applies the optimizer every fourth step, including a
final partial group at epoch end.

`model:fit_tensor(x, y, { batch_size = 32, shuffle = true, seed = 7 })` slices
the first dimension without converting tensors to Lua tables. `evaluate_tensor`
accepts the same options. Row selection is byte-level, so the tensor data must
be contiguous (the normal placeholder/feed path is).

## Functional model

`tf.Functional.new` builds a multi-input, multi-output graph from named inputs.
The builder receives the input table and graph and returns an output table plus
an optional variable list:

```lua
local model = tf.Functional.new({
  inputs = {
    { name = "left", shape = { 1 } },
    { name = "right", shape = { 1 } },
  },
  targets = { sum = { shape = { 1 } } },
  build = function(inputs, graph)
    local scale = tf.variable(graph, 0.5, "scale")
    local sum = tf.add(graph, inputs.left, inputs.right, "sum")
    return { sum = tf.mul(graph, sum, scale.read, "output", "float32") },
      { scale }
  end,
  optimizer = { type = "sgd", learning_rate = 0.01 },
  -- optional loss = function(graph, outputs, targets) return scalar end
})
model:fit({ left = ..., right = ... }, { sum = ... }, { epochs = 10 })
local outputs = model:predict({ left = ..., right = ... })
```

Without a custom loss, the default is the summed mean-squared error over every
declared target. `loss_weights` scales each named output's default loss.

`fit` accepts `callbacks` and `validation_data = { inputs, targets }`.
`get_weights`/`set_weights`, `save(prefix)`/`load(prefix)` (native V2
checkpoints), `export(path)` (GraphDef), `summary()`, `count_params()`, and
`close()` mirror the corresponding Sequential conveniences. This remains a
graph-building API, not a Keras layer registry or architecture serializer.

## Learning-rate schedules

`tf.schedules` returns pure Lua functions of the zero-based step:

```lua
local lr = tf.schedules.exponential_decay(0.1, 1000, 0.5)
local cosine = tf.schedules.cosine_decay(0.1, 1000)
local piecewise = tf.schedules.piecewise_constant(0.1, { 500 }, { 0.1, 0.01 })
```

Additional factories: `inverse_time_decay`, `natural_exp_decay`,
`cosine_decay_restarts`, `linear_cosine_decay`, `cosine_decay_with_warmup`,
`step_decay`, `multi_step_decay`, `cyclic_learning_rate`, `one_cycle`,
`warmup_linear`, `linear_decay`, `triangular_learning_rate`,
`triangular2_learning_rate`, `warmup_constant`, `exponential_decay_with_warmup`,
`r_sqrt_decay`, `noam_schedule`, `polynomial_decay_with_warmup`, and
`exponential_decay_restarts`.

`Sequential:compile({ optimizer = { learning_rate = schedule } })` calls the
schedule once per epoch. Gradient accumulation is not implemented yet.

## Eager execution (experimental)

```lua
local context = tf.eager.Context.new()
local a = context:constant({ { 1, 2 }, { 3, 4 } })
local b = context:constant({ { 10, 20 }, { 30, 40 } })
local sum = context:add(a, b)
print(sum:totable())       -- { { 11, 22 }, { 33, 44 } }
context:close()            -- deferred until live tensors are released
```

`Context:execute(op_type, inputs, { attrs = ... })` runs an arbitrary eager
op. Type-string attributes (`T`, `dtype`, ...), booleans, numbers, and shape
tables are supported. Attribute values may be booleans, numbers (float), dtype strings, shape arrays,
or typed tables such as `{ int = 0 }`, `{ ints = { 0, 2 } }`,
`{ float = 0.5 }`, `{ bool = true }`, `{ type = "float32" }`,
`{ string = "CONSTANT" }`, and `{ shape = { 2, 3 } }`. Multi-output ops accept
`{ num_outputs = N }`; `Context:split` uses it automatically. Convenience
methods: `add`, `sub`, `mul`, `div`, `matmul`, `maximum`, `minimum`, `cast`,
`clip_by_value`, `transpose`, `expand_dims`, `squeeze`, `shape`, `shape_n`,
`rank`, `size`, `ensure_shape`, `stack`, `unstack`,
`concat`, `gather`, `boolean_mask`, `eye`, `top_k`, `in_top_k`, `depth_to_space`,
`space_to_depth`, `space_to_batch_nd`, `batch_to_space_nd`, `gather_nd`,
`scatter_nd`, `tensor_scatter_nd_update`,
`tensor_scatter_nd_add`, `tensor_scatter_nd_sub`, `tensor_scatter_nd_min`,
`tensor_scatter_nd_max`, `unique`, `unique_with_counts`, `sequence_mask`,
`diag`, `diag_part`, `matrix_diag`, `matrix_diag_part`, `matrix_band_part`,
`matrix_set_diag`, `matrix_inverse`, `matrix_square_root`, `matrix_logarithm`,
`matrix_power`, `matrix_exponential`, `matvec`, `vecmat`, `outer`, `tensordot`,
`matrix_transpose`, `matrix_rank`,
`matrix_determinant`, `log_matrix_determinant`,
`logdet`, `slogdet`, `trace`, `matrix_solve`,
`matrix_solve_ls`, `cholesky`, `cholesky_solve`, `matrix_triangular_solve`, `cholesky_grad`,
`banded_triangular_solve`,
`tridiagonal_matmul`, `tridiagonal_solve`,
`qr`, `lu`, `self_adjoint_eig`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `svd`,
`pinv`,
`bincount`, `segment_sum`, `segment_mean`, `segment_min`, `segment_max`,
`segment_prod`, `sparse_segment_sum`, `sparse_segment_mean`,
`sparse_segment_sqrt_n`, `sparse_segment_sum_with_num_segments`,
`sparse_segment_mean_with_num_segments`,
`sparse_segment_sqrt_n_with_num_segments`, `unsorted_segment_sum`,
`unsorted_segment_min`,
`unsorted_segment_max`, `unsorted_segment_prod`, `unsorted_segment_join`,
`norm`, `l2_normalize`, `global_norm`,
`random_uniform`, `random_normal`, `truncated_normal`, `searchsorted`,
`meshgrid`, `unravel_index`, `count_nonzero`, `zero_fraction`, `dense_bincount`,
`unique_v2`, `unique_with_counts_v2`, `histogram_fixed_width`, `pad_constant`,
`sparse_to_dense`, `sparse_reduce_sum`, `sparse_reduce_max`,
`sparse_fill_empty_rows`, `sparse_softmax`, `sparse_reshape`, `sparse_add`,
`sparse_reorder`, `sparse_dense_cwise_add`, `sparse_dense_cwise_mul`,
`sparse_dense_cwise_div`, `sparse_slice`, `sparse_tensor_dense_matmul`, `sparse_tensor_dense_add`,
`sparse_matmul`, `sparse_slice_grad`, `sparse_add_grad`, `sparse_fill_empty_rows_grad`,
`sparse_segment_sum_grad`, `sparse_segment_mean_grad`, `sparse_segment_sqrt_n_grad`,
`sparse_segment_sum_grad_v2`, `sparse_segment_mean_grad_v2`, `sparse_segment_sqrt_n_grad_v2`,
`sparse_bincount`, `sparse_count_sparse_output`, `dense_count_sparse_output`,
`random_index_shuffle`, `random_uniform_int`, `stateless_random_uniform_int`,
`random_gamma_grad`, `stateless_multinomial`, `resize_bicubic_grad`,
`scale_and_translate_grad`, `random_index_shuffle`,
`sparse_count_sparse_output`, `mirror_pad_grad`, `inv_grad`,
`conjugate_transpose`, `population_count`, `list_diff`, `igamma_grad_a`,
`dawsn`, `dynamic_partition`, `dynamic_stitch`, `parallel_concat`,
`fingerprint`, `quantize_and_dequantize_v4`, `quantize_and_dequantize_v3`,
`fake_quant_with_min_max_args_gradient`,
`fake_quant_with_min_max_vars_gradient`,
`fake_quant_with_min_max_vars_per_channel_gradient`, `expint`, `fresnel_cos`,
`fresnel_sin`, `spence`, `lrn_grad`,
`stateless_random_uniform_int`,
`stateless_random_uniform_v2`, `stateless_random_normal_v2`,
`stateless_random_truncated_normal_v2`,
`stateless_random_uniform_full_int_v2`, `stateless_random_gamma_v3`,
`stateless_random_uniform_v2`, `stateless_random_normal_v2`,
`stateless_random_truncated_normal_v2`, `stateless_random_uniform_full_int_v2`,
`stateless_random_gamma_v3`,
`sparse_sparse_minimum`,
`sparse_sparse_maximum`, `string_split_v2`,
`sparse_concat`,
`sparse_reduce_sum_sparse`,
`sparse_reduce_max_sparse`,
`mirror_pad`,
`broadcast_args`, `broadcast_dynamic_shape`,
`parameterized_truncated_normal`, `random_shuffle`, `cumsum`, `cumprod`,
`cumulative_logsumexp`, `complex`, `conj`, `real`, `imag`, `fft`, `ifft`,
`fft2d`, `ifft2d`,
`fft3d`, `ifft3d`, `rfft`, `irfft`, `rfft2d`, `irfft2d`, `rfft3d`,
`irfft3d`, `stft`, `inverse_stft`, `fftshift`,
`ifftshift`, `audio_spectrogram`, `spectrogram`, `power_to_db`,
`amplitude_to_db`, `log_mel_spectrogram`, `mfccs`,
`mfccs_from_log_mel_spectrograms`, `linear_to_mel_weight_matrix`,
`encode_wav`, `decode_wav`, `hann_window`, `hamming_window`,
`kaiser_window`, `bartlett_window`, `blackman_window`, `gaussian_window`,
`bartlett_hann_window`, `bohman_window`, `nuttall_window`, `flat_top_window`,
`vorbis_window`, `adjust_gamma`, `adjust_brightness`, `rgb_to_hsv`,
`hsv_to_rgb`, `rgb_to_yiq`, `yiq_to_rgb`, `rgb_to_yuv`, `yuv_to_rgb`,
`rgba_to_rgb`, `rgb_to_rgba`, `convert_image_dtype`,
`extract_image_patches`,
`extract_glimpse`, `draw_bounding_boxes`, `crop_to_bounding_box`,
`rgb_to_grayscale`, `grayscale_to_rgb`, `pow`, `sin`, `cos`, `tan`, `acos`,
`asin`, `atan`, `bucketize`, `bitcast`, `approximate_equal`, `identity_n`,
`prevent_gradient`, `squared_difference`, `floor_div`, `truncate_div`,
`truncate_mod`, `atan2`, `bitwise_and`, `bitwise_or`,
`bitwise_xor`, `left_shift`, `right_shift`, `strided_slice`, `complex_abs`,
`invert`, `per_image_standardization`,
`sort`, `argsort`, `resize_bilinear`, `resize_bilinear_grad`,
`resize_nearest_neighbor_grad`, `crop_and_resize_grad_image`,
`crop_and_resize_grad_boxes`,
`resize_nearest_neighbor`, `resize_bicubic`, `resize_area`,
`resize_with_crop_or_pad`, `resize_with_pad`, `rot90`, `image_transform`,
`image_translate`, `image_scale`, `image_rotate`, `scale_and_translate`,
`encode_png`, `decode_png`, `encode_jpeg`, `encode_jpeg_variable_quality`,
`decode_jpeg`, `decode_image`, `decode_gif`, `decode_bmp`,
`decode_and_crop_jpeg`, `extract_jpeg_shape`, `string_to_hash_bucket`,
`serialize_tensor`, `parse_tensor`,
`complex_tensor`,
`crop_and_resize`, `central_crop`,
`pad_to_bounding_box`, `flip_left_right`, `flip_up_down`,
`transpose_image`, `adjust_saturation`, `adjust_hue`, `adjust_contrast`,
`non_max_suppression`, `non_max_suppression_with_scores`,
`non_max_suppression_overlaps`, `non_max_suppression_padded`,
`combined_non_max_suppression`, `stateless_uniform`, `stateless_normal`,
`stateless_random_uniform_full_int`, `stateless_random_gamma`,
`stateless_random_poisson`, `stateless_random_binomial`, `stateless_shuffle`,
`stateless_random_get_key_counter`, `stateless_random_get_key_counter_alg`,
`stateless_random_get_alg`, `fused_batch_norm_grad`,
`stateless_truncated_normal`,
`string_length`, `substr`, `string_to_number`, `encode_base64`,
`decode_base64`, `decode_padded_raw`, `decode_compressed`,
`decode_json_example`, `data_format_dim_map`, `data_format_vec_permute`,
`euclidean_norm`, `tile_grad`, `check_numerics_v2`, `accumulate_n_v2`,
`mfcc`, `dilation2d`, `dilation2d_backprop_input`,
`dilation2d_backprop_filter`, `inv_grad`, `quantize_and_dequantize_v2`,
`tensor_strided_slice_update`,
`read_file`, `write_file`, `matching_files`, `random_hue`,
`random_jpeg_quality`, `unicode_script`, `unicode_decode_with_offsets`,
`string_lower`, `string_upper`, `regex_replace`,
`regex_full_match`, `static_regex_replace`, `static_regex_full_match`,
`string_join`, `reduce_join`, `ngrams`, `as_string`, `string_strip`,
`string_to_hash_bucket_fast`,
`string_to_hash_bucket_strong`, `string_format`, `string_split`,
`bytes_split`,
`unicode_decode`, `unicode_split`, `unicode_encode`, `unicode_transcode`,
`cross`,
`einsum`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `log1p`, `expm1`,
`lgamma`, `digamma`, `erfinv`, `ndtri`, `rint`, `angle`, `bessel_i0`,
`bessel_i1`, `bessel_j0`,
`bessel_y0`, `bessel_k0`, `bessel_j1`, `bessel_y1`, `bessel_k1`, `bessel_i0e`,
`bessel_i1e`, `bessel_k0e`, `bessel_k1e`, `zeta`, `igamma`, `igammac`,
`polygamma`, `betainc`, `xlogy`, `xdivy`, `xlog1py`, `next_after`,
`floor_mod`, `divide_no_nan`, `reciprocal_no_nan`, `random_poisson`,
`random_gamma`,
`broadcast_to`, `roll`, `zeros`, `ones`, `slice`, `pad`, `tile`,
`where`, `reverse`, `reverse_sequence`,
`invert_permutation`, `split`,
`one_hot`, `equal`/`not_equal`/`greater`/`greater_equal`/`less`/`less_equal`,
`logical_and`/`logical_or`/`logical_xor`/`logical_not`,
`reduce_sum`/`reduce_mean`/`reduce_max`/`reduce_min`/`reduce_prod`/
`reduce_all`/`reduce_any`/`reduce_logsumexp`/`reduce_variance`/
`reduce_stddev`, `argmax`/`argmin`, `add_n`, `batch_matmul`, `fill`, `range`,
`linspace`, `relu`, `relu6`, `leaky_relu`, `elu`, `softsign`, `selu`,
`sigmoid`, `tanh`, `softmax`,
`log_softmax`, `softplus`, `gelu`, `swish`, `mish`, `hard_sigmoid`,
`hard_swish`, `bias_add`, `l2_loss`, `crelu`, `relu_grad`, `relu6_grad`,
`elu_grad`, `softplus_grad`, `tanh_grad`, `sigmoid_grad`, `softsign_grad`,
`rsqrt_grad`, `sqrt_grad`, `reciprocal_grad`, `bias_add_grad`,
`leaky_relu_grad`, `selu_grad`, `dropout`,
`weighted_cross_entropy_with_logits`, `conv2d`, `conv2d_transpose`, `depthwise_conv2d`,
`separable_conv2d`, `depthwise_conv1d`, `separable_conv1d`, `conv1d`, `conv3d`,
`conv3d_transpose`, `max_pool3d`, `avg_pool3d`, `avg_pool`, `max_pool`,
`conv2d_backprop_input`, `conv2d_backprop_filter`,
`depthwise_conv2d_backprop_input`, `depthwise_conv2d_backprop_filter`,
`max_pool_with_argmax`, `conv3d_backprop_filter`, `avg_pool3d_grad`,
`max_pool3d_grad`, `avg_pool_grad`, `max_pool_grad`, `max_pool_grad_grad`,
`max_pool_grad_grad_v2`, `max_pool3d_grad_grad`,
`adjust_hue`, `adjust_contrast`,
`adjust_saturation`, `sigmoid_cross_entropy_with_logits`,
`sparse_softmax_cross_entropy_with_logits`, `log_poisson_loss`,
`compute_average_loss`, `batch_normalization`, `fused_batch_norm`,
`fused_batch_norm_v3`, `ctc_loss`, `ctc_greedy_decoder`,
`ctc_beam_search_decoder`, `nce_loss`, `sampled_softmax_loss`, `moments`,
`lrn`,
`embedding_lookup`, `softmax_cross_entropy_with_logits`, `nextafter`, `lbeta`,
`is_non_decreasing`, `is_strictly_increasing`, `log_sigmoid`,
`adjust_jpeg_quality`, `random_crop`, `random_flip_left_right`,
`random_flip_up_down`, `random_brightness`, `random_contrast`,
`random_saturation`, `quantize`, `dequantize`,
`fake_quant_with_min_max_args`, `fake_quant_with_min_max_vars`,
`fake_quant_with_min_max_vars_per_channel`, `exp`, `log`, `sqrt`, `floor`,
`ceil`, `round`,
`sign`, `rsqrt`, `reciprocal`, `zeros_like`, `ones_like`, `identity`,
`stop_gradient`, `erf`, `erfc`, `is_nan`, `is_inf`, `is_finite`,
`check_numerics`, `assert_equal`, `assert_near`, `assert_positive`,
`assert_non_negative`, `assert_less`, `abs`,
`square`, and `reshape`.
Reduction methods accept an integer axes table and an optional `keep_dims`
boolean. `pad` accepts `CONSTANT`, `REFLECT`, or `SYMMETRIC`; `split` accepts a
positive split count or a size table and returns an output list. `stack`,
`unstack`, `one_hot`, and comparisons mirror their graph-mode counterparts;
`clip_by_value` accepts numeric bounds. `logical_xor` uses `NotEqual` because
`LogicalXor` is not registered in the supported C libraries.

`ETensor:destroy()` releases a tensor handle immediately; destroying is
idempotent. `Context:close()` marks the context closed and defers its deletion
until every live eager tensor has been released.

## Training examples

`examples/linear_regression.lua` trains `y = 2x + 1` with gradient descent;
`examples/xor.lua` trains a 2-4-1 ReLU/sigmoid MLP with Adam.

## Typed ops

Graph-output arguments can be operation results or `"name:index"` strings.

| function | operation |
| --- | --- |
| `tf.nn.relu(graph, x, name[, dtype])` | Relu |
| `tf.nn.relu6(graph, x, name[, dtype])` | Relu6 |
| `tf.nn.leaky_relu(graph, x, name[, dtype[, alpha]])` | LeakyRelu |
| `tf.nn.elu(graph, x, name[, dtype])` | Elu |
| `tf.nn.softsign(graph, x, name[, dtype])` | Softsign |
| `tf.nn.selu(graph, x, name[, dtype])` | Selu |
| `tf.nn.gelu(graph, x, name[, dtype])` | exact erf GELU |
| `tf.nn.swish(graph, x, name[, dtype])` | x * sigmoid(x) |
| `tf.nn.mish(graph, x, name[, dtype])` | x * tanh(softplus(x)) |
| `tf.nn.hard_sigmoid(graph, x, name[, dtype])` | clipped linear sigmoid |
| `tf.nn.hard_swish(graph, x, name[, dtype])` | x * hard_sigmoid(x) |
| `tf.nn.bias_add(graph, value, bias[, name[, data_format[, dtype]]])` | BiasAdd |
| `tf.nn.l2_loss(graph, x, name[, dtype])` | sum(x^2) / 2 |
| `tf.nn.crelu(graph, x, name[, dtype])` | concatenated ReLU pair |
| `tf.relu_grad`, `relu6_grad`, `elu_grad`, `softplus_grad`, `tanh_grad` | activation gradients |
| `tf.sigmoid_grad`, `softsign_grad`, `rsqrt_grad`, `sqrt_grad`, `reciprocal_grad` | additional activation gradients |
| `tf.bias_add_grad`, `leaky_relu_grad`, `selu_grad` | bias and activation gradients |
| `tf.nn.dropout(graph, x, rate[, name[, opts]])` | scaled random mask |
| `tf.nn.weighted_cross_entropy_with_logits(graph, logits, targets, pos_weight[, name[, dtype]])` | weighted sigmoid CE |
| `tf.nn.l2_normalize(graph, x, axes[, name[, dtype[, epsilon]]])` | L2 normalization |
| `tf.nn.moments(graph, x, axes[, name[, dtype[, keep_dims]]])` | mean and variance |
| `tf.nn.lrn(graph, x[, name[, dtype[, opts]]])` | LocalResponseNorm |
| `tf.nn.embedding_lookup(graph, params, ids[, name[, dtype[, ids_dtype]]])` | Gather |
| `tf.nn.softmax_cross_entropy_with_logits(graph, logits, labels[, name[, dtype]])` | softmax CE |
| `tf.nn.conv2d(graph, input, filter, strides, padding[, name[, dtype[, opts]]])` | Conv2D |
| `tf.nn.depthwise_conv2d(graph, input, filter, strides, padding[, name[, dtype[, opts]]])` | DepthwiseConv2dNative |
| `tf.conv2d_transpose(graph, input, filter, output_shape, strides, padding[, name[, dtype[, opts]]])` | Conv2DBackpropInput |
| `tf.conv2d`, `tf.depthwise_conv2d` | top-level aliases of `tf.nn` convs |
| `tf.nn.separable_conv2d(graph, input, depthwise, pointwise, strides, padding[, name[, dtype[, opts]]])` | depthwise + pointwise |
| `tf.nn.avg_pool(graph, input, ksize, strides, padding[, name[, dtype[, opts]]])` | AvgPool |
| `tf.nn.max_pool(graph, input, ksize, strides, padding[, name[, dtype[, opts]]])` | MaxPool |
| `tf.nn.conv2d_backprop_input`, `conv2d_backprop_filter` | conv gradients |
| `tf.nn.depthwise_conv2d_backprop_input`, `..._filter` | depthwise gradients |
| `tf.nn.max_pool_with_argmax(graph, input, ksize, strides, padding[, name[, dtype[, opts]]])` | pooled values and indices |
| `tf.nn.conv3d_backprop_filter`, `avg_pool3d_grad`, `max_pool3d_grad` | 3-D gradients |
| `tf.nn.avg_pool_grad`, `max_pool_grad` | 2-D pooling gradients |
| `tf.nn.max_pool_grad_grad` | second-order max-pool gradient |
| `tf.nn.max_pool_grad_grad_v2`, `max_pool3d_grad_grad` | tensor-ksize and 3-D second-order gradients |
| `tf.nn.conv1d(graph, input, filter, stride, padding[, name[, dtype]])` | Conv2D lift |
| `tf.nn.conv3d(graph, input, filter, strides, padding[, name[, dtype[, opts]]])` | Conv3D |
| `tf.nn.conv3d_transpose(graph, input, filter, output_shape, strides, padding[, name[, dtype[, opts]]])` | Conv3DBackpropInputV2 |
| `tf.nn.max_pool3d`, `tf.nn.avg_pool3d` | 3-D pooling |
| `tf.nn.sigmoid_cross_entropy_with_logits(graph, logits, labels[, name[, dtype]])` | sigmoid CE |
| `tf.nn.sparse_softmax_cross_entropy_with_logits(graph, logits, labels[, name[, dtype]])` | sparse softmax CE |
| `tf.nn.log_poisson_loss(graph, logits, targets[, name[, dtype]])` | Poisson deviance |
| `tf.nn.compute_average_loss(graph, loss, global_batch_size[, name[, dtype]])` | scaled sum |
| `tf.nn.batch_normalization(graph, input, mean, variance, offset, scale[, name[, dtype[, opts]]])` | normalization |
| `tf.nn.fused_batch_norm`, `fused_batch_norm_v3` | fused batch norm outputs |
| `tf.nn.fused_batch_norm_grad` | fused batch norm gradients |
| `tf.nn.ctc_loss(graph, inputs, indices, values, lengths[, name[, dtype[, opts]]])` | CTCLoss |
| `tf.nn.ctc_greedy_decoder`, `ctc_beam_search_decoder` | CTC decoders |
| `tf.nn.nce_loss`, `sampled_softmax_loss` | sampled classification losses |
| `tf.nn.sigmoid(graph, x, name[, dtype])` | Sigmoid |
| `tf.nn.tanh(graph, x, name[, dtype])` | Tanh |
| `tf.nn.softmax(graph, x, name[, dtype])` | Softmax |
| `tf.softmax`, `tf.log_softmax`, `tf.relu`, `tf.relu6`, `tf.elu`, `tf.selu`,
`tf.gelu`, `tf.softplus`, `tf.dropout`, `tf.l2_loss`, `tf.bias_add`,
`tf.moments`, `tf.lrn`, `tf.embedding_lookup`, `tf.crelu`,
`tf.log_sigmoid`, `tf.sigmoid_cross_entropy_with_logits`,
`tf.softmax_cross_entropy_with_logits`,
`tf.sparse_softmax_cross_entropy_with_logits`,
`tf.weighted_cross_entropy_with_logits`, `tf.sigmoid`, `tf.tanh`,
`tf.leaky_relu`, `tf.softsign`, `tf.hard_sigmoid`, `tf.avg_pool`, `tf.max_pool`,
`tf.avg_pool3d`, `tf.max_pool3d`, `tf.max_pool_with_argmax`, `tf.conv1d`,
`tf.conv3d`, `tf.separable_conv2d`, `tf.ctc_loss`, `tf.nce_loss`,
`tf.avg_pool_grad`, `tf.max_pool_grad`, `tf.conv2d_backprop_input`,
`tf.conv2d_backprop_filter`, `tf.fused_batch_norm`, `tf.compute_average_loss`,
`tf.batch_normalization`, `tf.fused_batch_norm_v3`,
`tf.fused_batch_norm_grad`, `tf.avg_pool3d_grad`,
`tf.depthwise_conv2d_backprop_input`, `tf.depthwise_conv2d_backprop_filter`,
`tf.max_pool3d_grad`, `tf.max_pool_grad_grad`, `tf.max_pool3d_grad_grad`,
`tf.ctc_greedy_decoder`, `tf.ctc_beam_search_decoder`,
`tf.sampled_softmax_loss`, `tf.conv3d_transpose`,
`tf.conv3d_backprop_filter`, `tf.hard_swish`, `tf.log_poisson_loss`,
`tf.max_pool_grad_grad_v2`, `tf.mish`, `tf.swish` | top-level nn aliases |
| `tf.nn.log_softmax(graph, x, name[, dtype])` | LogSoftmax |
| `tf.nn.log_sigmoid(graph, x, name[, dtype])` | -softplus(-x) |
| `tf.exp`, `tf.log`, `tf.sqrt`, `tf.floor`, `tf.ceil`, `tf.round`, `tf.sign`, `tf.rsqrt`, `tf.reciprocal` | elementwise unary ops |
| `tf.erf`, `tf.erfc` | elementwise error functions |
| `tf.lgamma`, `tf.digamma`, `tf.erfinv`, `tf.ndtri` | elementwise log-gamma, digamma, inverse error/normal |
| `tf.rint`, `tf.angle` | nearest integer and complex phase |
| `tf.sin`, `tf.cos`, `tf.tan`, `tf.acos`, `tf.asin`, `tf.atan`, `tf.atan2` | trigonometric functions |
| `tf.sinh`, `tf.cosh`, `tf.asinh`, `tf.acosh`, `tf.atanh`, `tf.log1p`, `tf.expm1` | hyperbolic and stable elementary functions |
| `tf.bessel_i0`, `tf.bessel_i1`, `tf.bessel_j0`, `tf.bessel_y0`, `tf.bessel_k0`, `tf.bessel_j1`, `tf.bessel_y1`, `tf.bessel_k1` | elementwise Bessel functions |
| `tf.bessel_i0e`, `tf.bessel_i1e`, `tf.bessel_k0e`, `tf.bessel_k1e` | exponentially scaled Bessel functions |
| `tf.zeta`, `tf.igamma`, `tf.igammac`, `tf.polygamma` | binary special functions |
| `tf.betainc(graph, a, b, x[, name[, dtype]])` | regularized incomplete beta |
| `tf.xlogy`, `tf.xdivy`, `tf.xlog1py`, `tf.divide_no_nan`, `tf.reciprocal_no_nan` | zero-safe binary math |
| `tf.next_after`, `tf.nextafter`, `tf.floor_mod` | next representable float and floor modulo |
| `tf.lbeta(graph, a, b[, name[, dtype]])` | log beta |
| `tf.is_non_decreasing`, `tf.is_strictly_increasing` | monotonic vector checks |
| `tf.quantize(graph, x, min, max[, name[, opts]])` | QuantizeV2 outputs |
| `tf.dequantize(graph, x, min, max[, name[, opts]])` | Dequantize |
| `tf.fake_quant_with_min_max_args`, `..._vars`, `..._vars_per_channel` | fake quantization |
| `tf.is_nan`, `tf.is_inf`, `tf.is_finite` | boolean numeric predicates |
| `tf.debugging.check_numerics(graph, x, message[, name[, dtype]])` | CheckNumerics |
| `tf.debugging.assert_equal`, `assert_near`, `assert_less` | runtime assertions |
| `tf.debugging.assert_positive`, `assert_non_negative` | positivity assertions |
| `tf.debugging.assert_greater`, `assert_less_equal` | ordering assertions |
| `tf.debugging.assert_rank`, `assert_shapes`, `assert_integer` | static checks |
| `tf.zeros_like(graph, x[, name[, dtype]])` | ZerosLike |
| `tf.ones_like(graph, x[, name[, dtype]])` | OnesLike |
| `tf.identity(graph, x[, name[, dtype]])` | Identity |
| `tf.stop_gradient(graph, x[, name[, dtype]])` | StopGradient |
| `tf.prevent_gradient(graph, x[, message[, name[, dtype]]])` | PreventGradient |
| `tf.approximate_equal(graph, a, b[, name[, tolerance[, dtype]]])` | ApproximateEqual |
| `tf.identity_n(graph, inputs[, name[, dtype]])` | IdentityN (output list) |
| `tf.reshape(graph, x, shape, name[, dtype])` | Reshape |
| `tf.transpose(graph, x, perm[, name[, dtype]])` | Transpose |
| `tf.expand_dims(graph, x, axis[, name[, dtype]])` | ExpandDims |
| `tf.squeeze(graph, x[, axis[, name[, dtype]]])` | Squeeze |
| `tf.gather(graph, params, indices[, axis[, name[, dtype[, indices_dtype[, opts]]]]])` | GatherV2 |
| `tf.boolean_mask(graph, x, mask[, name[, dtype]])` | Where + Reshape + GatherV2 |
| `tf.depth_to_space(graph, x, block_size[, name[, dtype[, data_format]]])` | DepthToSpace |
| `tf.space_to_depth(graph, x, block_size[, name[, dtype[, data_format]]])` | SpaceToDepth |
| `tf.gather_nd(graph, params, indices[, name[, dtype[, indices_dtype]]])` | GatherNd |
| `tf.scatter_nd(graph, indices, updates, shape[, name[, dtype[, indices_dtype]]])` | ScatterNd |
| `tf.sparse_to_dense(graph, indices, output_shape, values, default[, name[, dtype[, opts]]])` | SparseToDense |
| `tf.sparse_reduce_sum(graph, indices, values, shape, axes[, name[, dtype[, keep_dims]]])` | SparseReduceSum |
| `tf.sparse_reduce_max(graph, indices, values, shape, axes[, name[, dtype[, keep_dims]]])` | SparseReduceMax |
| `tf.sparse_fill_empty_rows(graph, indices, values, dense_shape, default[, name])` | SparseFillEmptyRows (4 outputs) |
| `tf.sparse_reduce_sum_sparse`, `tf.sparse_reduce_max_sparse` | sparse reductions returning SparseTensor pieces |
| `tf.sparse_softmax(graph, indices, values, shape[, name[, dtype]])` | SparseSoftmax values |
| `tf.sparse_reshape(graph, indices, shape, new_shape[, name])` | SparseReshape (indices, shape) |
| `tf.sparse_add(graph, a_indices, a_values, a_shape, b_indices, b_values, b_shape, threshold[, name[, dtype]])` | SparseAdd (3 outputs) |
| `tf.sparse_reorder(graph, indices, values, shape[, name[, dtype]])` | SparseReorder (2 outputs) |
| `tf.sparse_dense_cwise_add`, `tf.sparse_dense_cwise_mul`, `tf.sparse_dense_cwise_div` | sparse/dense elementwise combination |
| `tf.sparse_slice(graph, indices, values, shape, start, size[, name[, dtype]])` | SparseSlice (3 outputs) |
| `tf.sparse_tensor_dense_matmul(graph, indices, values, shape, b[, name[, dtype[, opts]]])` | SparseTensorDenseMatMul |
| `tf.sparse_tensor_dense_add(graph, indices, values, shape, b[, name[, dtype]])` | SparseTensorDenseAdd |
| `tf.sparse_concat(graph, indices, values, shapes, concat_dim[, name[, dtype]])` | SparseConcat (3 outputs) |
| `tf.sparse_matmul(graph, a, b[, name[, opts]])` | SparseMatMul |
| `tf.sparse_slice_grad(graph, backprop, indices, start, output_indices[, name[, dtype]])` | SparseSliceGrad |
| `tf.sparse_add_grad(graph, backprop, a_indices, b_indices, sum_indices[, name[, dtype]])` | SparseAddGrad (2 outputs) |
| `tf.sparse_fill_empty_rows_grad(graph, reverse_index_map, grad_values[, name[, dtype]])` | SparseFillEmptyRowsGrad (2 outputs) |
| `tf.sparse_segment_sum_grad`, `sparse_segment_mean_grad`, `sparse_segment_sqrt_n_grad` | sparse segment gradients |
| `tf.sparse_segment_sum_grad_v2`, `sparse_segment_mean_grad_v2`, `sparse_segment_sqrt_n_grad_v2` | sparse segment gradient pairs (values, sorted indices) |
| `tf.sparse_bincount(graph, indices, values, dense_shape, size[, weights[, name[, dtype[, opts]]]])` | SparseBincount |
| `tf.dense_count_sparse_output(graph, values[, weights[, name[, opts]]])` | DenseCountSparseOutput (3 outputs) |
| `tf.random_index_shuffle(graph, index, seed, max_index[, name[, opts]])` | RandomIndexShuffle |
| `tf.random_uniform_int(graph, shape, minval, maxval[, name[, dtype[, seed]]])` | RandomUniformInt |
| `tf.stateless_random_uniform_int(graph, shape, seed, minval, maxval[, name[, dtype]])` | StatelessRandomUniformInt |
| `tf.random_gamma_grad(graph, alpha, sample[, name[, dtype]])` | RandomGammaGrad |
| `tf.stateless_multinomial(graph, logits, num_samples, seed[, name[, out_dtype]])` | StatelessMultinomial |
| `tf.stateless_random_uniform_v2`, `stateless_random_normal_v2`, `stateless_random_truncated_normal_v2`, `stateless_random_uniform_full_int_v2` | key/counter/alg V2 samplers |
| `tf.stateless_random_gamma_v3` | key/counter/alg gamma sampler |
| `tf.sparse_count_sparse_output(graph, indices, values, dense_shape, weights[, name[, opts]])` | SparseCountSparseOutput (3 outputs) |
| `tf.sparse_sparse_minimum`, `tf.sparse_sparse_maximum` | sparse-sparse min/max (2 outputs) |
| `tf.tensor_strided_slice_update(graph, input, begin, end, strides, value[, name[, dtype[, opts]]])` | TensorStridedSliceUpdate |
| `tf.decode_padded_raw(graph, input, fixed_length[, name[, out_type[, little_endian]]])` | DecodePaddedRaw |
| `tf.decode_compressed`, `tf.decode_json_example` | compressed/JSON Example string decoding |
| `tf.data_format_dim_map`, `tf.data_format_vec_permute`, `tf.euclidean_norm`, `tf.tile_grad`, `tf.check_numerics_v2` | layout, norm, tile gradient, and numerics V2 helpers |
| `tf.accumulate_n_v2`, `tf.mfcc` | shaped accumulation and raw MFCC op |
| `tf.mirror_pad_grad`, `tf.inv_grad` | padding/reciprocal gradients |
| `tf.conjugate_transpose`, `tf.population_count`, `tf.list_diff`, `tf.igamma_grad_a`, `tf.dawsn` | complex/bit/special helpers |
| `tf.dynamic_partition`, `tf.dynamic_stitch`, `tf.parallel_concat`, `tf.fingerprint` | dynamic split/merge and fingerprint helpers |
| `tf.expint`, `tf.fresnel_cos`, `tf.fresnel_sin`, `tf.spence`, `tf.lrn_grad` | special functions and LRN gradient |
| `tf.quantize_and_dequantize_v4`, `tf.quantize_and_dequantize_v4_grad` | quantize/dequantize V4 and its 3-output gradient |
| `tf.quantize_and_dequantize_v2` | quantize/dequantize V2 |
| `tf.dilation2d`, `tf.dilation2d_backprop_input`, `tf.dilation2d_backprop_filter` | grayscale dilation and gradients |
| `tf.quantize_and_dequantize_v3` | quantize/dequantize V3 with dynamic `num_bits` |
| `tf.fake_quant_with_min_max_args_gradient`, `fake_quant_with_min_max_vars_gradient`, `fake_quant_with_min_max_vars_per_channel_gradient` | fake-quant gradients |
| `tf.resize_bicubic_grad`, `tf.scale_and_translate_grad` | image resampling gradients |
| `tf.tensor_scatter_nd_update(graph, tensor, indices, updates[, name[, dtype[, indices_dtype]]])` | TensorScatterUpdate |
| `tf.tensor_scatter_nd_add(graph, tensor, indices, updates[, name[, dtype[, indices_dtype]]])` | TensorScatterAdd |
| `tf.tensor_scatter_nd_sub(graph, tensor, indices, updates[, name[, dtype[, indices_dtype]]])` | TensorScatterSub |
| `tf.tensor_scatter_nd_min(graph, tensor, indices, updates[, name[, dtype[, indices_dtype]]])` | TensorScatterMin |
| `tf.tensor_scatter_nd_max(graph, tensor, indices, updates[, name[, dtype[, indices_dtype]]])` | TensorScatterMax |
| `tf.sequence_mask(graph, lengths, maxlen[, name[, dtype]])` | Range + Less + Cast |
| `tf.unique(graph, x[, name[, dtype[, out_idx]]])` | Unique (values, indices) |
| `tf.unique_v2(graph, x, axis[, name[, dtype[, out_idx]]])` | UniqueV2 |
| `tf.unique_with_counts_v2(graph, x, axis[, name[, dtype[, out_idx]]])` | UniqueWithCountsV2 |
| `tf.unique_with_counts(graph, x[, name[, dtype[, out_idx]]])` | UniqueWithCounts (values, indices, counts) |
| `tf.diag(graph, x[, name[, dtype]])` | Diag |
| `tf.diag_part(graph, x[, name[, dtype]])` | DiagPart |
| `tf.matrix_diag(graph, x[, name[, dtype]])` | MatrixDiag |
| `tf.matrix_diag_part(graph, x[, name[, dtype]])` | MatrixDiagPart |
| `tf.eye(graph, size[, name[, dtype]])` | identity matrix via Fill + MatrixDiag |
| `tf.matrix_band_part(graph, x, num_lower, num_upper[, name[, dtype]])` | MatrixBandPart |
| `tf.matrix_set_diag(graph, x, diagonal[, name[, dtype]])` | MatrixSetDiag |
| `tf.matrix_inverse(graph, x[, name[, dtype[, adjoint]]])` | MatrixInverse |
| `tf.matrix_square_root(graph, x[, name[, dtype]])` | MatrixSquareRoot |
| `tf.matrix_logarithm(graph, x[, name[, dtype]])` | MatrixLogarithm (complex input) |
| `tf.matrix_power(graph, x, power[, name[, dtype]])` | repeated MatMul |
| `tf.matrix_exponential(graph, x[, name[, dtype[, opts]]])` | scaled Taylor series |
| `tf.matvec(graph, matrix, vector[, name[, dtype]])` | matrix-vector product |
| `tf.vecmat(graph, vector, matrix[, name[, dtype]])` | vector-matrix product |
| `tf.outer(graph, a, b[, name[, dtype]])` | outer product |
| `tf.tensordot(graph, a, b, axes[, name[, dtype]])` | composed tensor contraction |
| `tf.matrix_transpose(graph, x[, name[, dtype]])` | swap last two axes |
| `tf.matrix_rank(graph, x[, name[, dtype[, tol]]])` | SVD-based rank |
| `tf.matrix_determinant(graph, x[, name[, dtype]])` | MatrixDeterminant |
| `tf.eigh(graph, x[, name[, dtype]])` | SelfAdjointEigV2 (eigenvalues, eigenvectors) |
| `tf.eigvalsh(graph, x[, name[, dtype]])` | symmetric eigenvalues only |
| `tf.log_matrix_determinant(graph, x[, name[, dtype]])` | LogMatrixDeterminant (sign, log_abs_det) |
| `tf.logdet(graph, x[, name[, dtype]])` | log absolute determinant |
| `tf.slogdet(graph, x[, name[, dtype]])` | sign and log absolute determinant |
| `tf.trace(graph, x[, name[, dtype]])` | sum of diagonal via MatrixDiagPart + Sum |
| `tf.matrix_solve(graph, matrix, rhs[, name[, dtype[, adjoint]]])` | MatrixSolve |
| `tf.matrix_solve_ls(graph, matrix, rhs[, l2_regularizer[, name[, dtype[, fast]]]])` | MatrixSolveLs |
| `tf.cholesky(graph, x[, name[, dtype]])` | Cholesky |
| `tf.cholesky_grad(graph, cholesky, grad[, name[, dtype]])` | CholeskyGrad |
| `tf.cholesky_solve(graph, cholesky, rhs[, name[, dtype]])` | two triangular solves |
| `tf.matrix_triangular_solve(graph, matrix, rhs[, lower[, adjoint[, name[, dtype]]]])` | MatrixTriangularSolve |
| `tf.banded_triangular_solve(graph, matrix, rhs[, name[, dtype[, opts]]])` | BandedTriangularSolve |
| `tf.tridiagonal_matmul(graph, superdiag, diag, subdiag, rhs[, name[, dtype]])` | TridiagonalMatMul |
| `tf.tridiagonal_solve(graph, diagonals, rhs[, name[, dtype[, opts]]])` | TridiagonalSolve |
| `tf.qr(graph, x[, full_matrices[, name[, dtype]]])` | Qr (q, r) |
| `tf.lu(graph, x[, name[, dtype[, index_dtype]]])` | Lu (lu, p) |
| `tf.self_adjoint_eig(graph, x[, compute_v[, name[, dtype]]])` | SelfAdjointEigV2 (values, vectors) |
| `tf.eig(graph, x[, name[, dtype[, out_dtype]]])` | Eig (values, vectors) |
| `tf.eigvals(graph, x[, name[, dtype[, out_dtype]]])` | eigenvalues only |
| `tf.svd(graph, x[, compute_uv[, full_matrices[, name[, dtype]]]])` | Svd (s, u, v) |
| `tf.pinv(graph, x[, name[, dtype[, tol]]])` | SVD-based pseudoinverse |
| `tf.bincount(graph, values, size[, weights[, name[, dtype]]])` | Bincount |
| `tf.dense_bincount(graph, input, size[, weights[, name[, opts]]])` | DenseBincount |
| `tf.histogram_fixed_width(graph, values, value_range, nbins[, name[, dtype]])` | HistogramFixedWidth |
| `tf.segment_sum`, `tf.segment_mean`, `tf.segment_min`, `tf.segment_max`, `tf.segment_prod` | sorted segment reductions |
| `tf.sparse_segment_sum`, `tf.sparse_segment_mean`, `tf.sparse_segment_sqrt_n` | sparse segment reductions |
| `tf.sparse_segment_sum_with_num_segments`, `tf.sparse_segment_mean_with_num_segments`, `tf.sparse_segment_sqrt_n_with_num_segments` | sparse reductions with explicit size |
| `tf.unsorted_segment_sum`, `tf.unsorted_segment_min`, `tf.unsorted_segment_max`, `tf.unsorted_segment_prod` | unsorted segment reductions |
| `tf.unsorted_segment_join(graph, inputs, segment_ids, num_segments, separator[, name[, indices_dtype]])` | UnsortedSegmentJoin |
| `tf.string_length(graph, x[, name[, unit]])` | StringLength |
| `tf.substr(graph, x, pos, len[, name[, unit]])` | Substr |
| `tf.string_to_number(graph, x[, name[, out_dtype]])` | StringToNumber |
| `tf.encode_base64(graph, x[, name[, pad]])` | EncodeBase64 |
| `tf.io.serialize_tensor(graph, x[, name])` | SerializeTensor |
| `tf.io.parse_tensor(graph, serialized[, name[, dtype]])` | ParseTensor |
| `tf.bucketize(graph, x, boundaries[, name[, dtype]])` | Bucketize |
| `tf.decode_base64(graph, x[, name])` | DecodeBase64 |
| `tf.io.encode_base64`, `tf.io.decode_base64` | base64 helpers |
| `tf.io.read_file(graph, filename[, name])` | ReadFile |
| `tf.io.write_file(graph, filename, contents[, name])` | WriteFile target |
| `tf.io.matching_files(graph, pattern[, name])` | MatchingFiles |
| `tf.string_lower(graph, x[, name])` | StringLower |
| `tf.string_upper(graph, x[, name])` | StringUpper |
| `tf.regex_replace(graph, x, pattern, rewrite[, replace_global[, name]])` | RegexReplace |
| `tf.string_split_v2(graph, x, separator[, maxsplit[, name]])` | StringSplitV2 (3 outputs) |
| `tf.regex_full_match(graph, x, pattern[, name])` | RegexFullMatch |
| `tf.static_regex_replace(graph, x, pattern, rewrite[, replace_global[, name]])` | StaticRegexReplace |
| `tf.static_regex_full_match(graph, x, pattern[, name])` | StaticRegexFullMatch |
| `tf.string_join(graph, inputs[, separator[, name]])` | StringJoin |
| `tf.reduce_join(graph, x, axis[, name[, separator[, keep_dims]]])` | ReduceJoin |
| `tf.ngrams(graph, data, splits, widths[, name[, opts]])` | StringNGrams |
| `tf.as_string(graph, x[, name[, opts]])` | AsString |
| `tf.string_strip(graph, x[, name])` | StringStrip |
| `tf.string_to_hash_bucket(graph, x, num_buckets[, name])` | StringToHashBucket |
| `tf.string_to_hash_bucket_fast(graph, x, num_buckets[, name])` | StringToHashBucketFast |
| `tf.string_to_hash_bucket_strong(graph, x, num_buckets, key[, name])` | StringToHashBucketStrong |
| `tf.string_format(graph, template, inputs[, name[, opts]])` | StringFormat |
| `tf.string_split(graph, x, separator[, skip_empty[, name]])` | StringSplit (indices, values, shape) |
| `tf.bytes_split(graph, x[, name])` | split strings into bytes |
| `tf.unicode_decode(graph, x[, name[, dtype[, opts]]])` | UnicodeDecode (row_splits, values) |
| `tf.unicode_script(graph, x[, name])` | UnicodeScript |
| `tf.unicode_decode_with_offsets(graph, x[, name[, dtype[, opts]]])` | decoded values and offsets |
| `tf.unsorted_segment_join(graph, inputs, segment_ids, n, separator[, name])` | segment join |
| `tf.unicode_split(graph, x[, name[, opts]])` | per-character strings and row splits |
| `tf.unicode_encode(graph, values, splits[, name[, opts]])` | UnicodeEncode |
| `tf.unicode_transcode(graph, x[, name[, opts]])` | UnicodeTranscode |
| `tf.cross(graph, a, b[, name[, dtype]])` | Cross |
| `tf.einsum(graph, equation, inputs[, name[, dtype]])` | Einsum |
| `tf.registered_ops()` | serialized TensorFlow OpList |
| `tf.random_uniform(graph, shape[, name[, dtype[, seed]]])` | RandomUniform |
| `tf.random_normal(graph, shape[, name[, dtype[, seed]]])` | RandomStandardNormal |
| `tf.truncated_normal(graph, shape[, name[, dtype[, seed]]])` | TruncatedNormal |
| `tf.parameterized_truncated_normal(graph, shape, means, stdevs, minvals, maxvals[, name[, dtype[, seed]]])` | ParameterizedTruncatedNormal |
| `tf.random_shuffle(graph, x[, name[, seed]])` | RandomShuffle |
| `tf.random_poisson(graph, shape, rate[, name[, dtype[, seed]]])` | RandomPoissonV2 |
| `tf.random_gamma(graph, shape, alpha[, name[, dtype[, seed]]])` | RandomGamma |
| `tf.stateless_uniform(graph, shape, seed[, name[, dtype]])` | StatelessRandomUniform |
| `tf.stateless_normal(graph, shape, seed[, name[, dtype[, mean[, stddev]]]])` | StatelessRandomNormal |
| `tf.stateless_random_uniform_full_int(graph, shape, seed[, name[, dtype]])` | StatelessRandomUniformFullInt |
| `tf.stateless_random_gamma(graph, shape, seed, alpha[, name[, dtype]])` | StatelessRandomGammaV2 |
| `tf.stateless_random_poisson(graph, shape, seed, lam[, name[, dtype]])` | StatelessRandomPoisson |
| `tf.stateless_random_binomial(graph, shape, seed, counts, probs[, name[, dtype[, out_dtype]]])` | StatelessRandomBinomial |
| `tf.stateless_truncated_normal(graph, shape, seed[, name[, dtype]])` | StatelessTruncatedNormal |
| `tf.stateless_shuffle(graph, value[, key[, counter[, name[, alg]]]])` | StatelessShuffle |
| `tf.stateless_random_get_key_counter(graph, seed[, name[, seed_dtype]])` | StatelessRandomGetKeyCounter |
| `tf.stateless_random_get_key_counter_alg(graph, seed[, name[, seed_dtype]])` | StatelessRandomGetKeyCounterAlg |
| `tf.stateless_random_get_alg(graph[, name])` | StatelessRandomGetAlg |
| `tf.cumsum(graph, x, axis[, name[, dtype[, exclusive[, reverse]]]])` | Cumsum |
| `tf.cumprod(graph, x, axis[, name[, dtype[, exclusive[, reverse]]]])` | Cumprod |
| `tf.cumulative_logsumexp(graph, x, axis[, name[, dtype[, exclusive[, reverse]]]])` | CumulativeLogsumexp |
| `tf.complex_tensor(graph, real, imag[, name[, out_dtype]])` | Complex |
| `tf.conj(graph, x[, name])` | Conj |
| `tf.complex_abs(graph, x[, name[, out_dtype]])` | ComplexAbs |
| `tf.real(graph, x[, name[, out_dtype]])` | Real |
| `tf.imag(graph, x[, name[, out_dtype]])` | Imag |
| `tf.fft(graph, x[, name[, dtype]])` | FFT |
| `tf.ifft(graph, x[, name[, dtype]])` | IFFT |
| `tf.fft2d`, `tf.ifft2d`, `tf.fft3d`, `tf.ifft3d` | multidimensional complex FFTs |
| `tf.rfft(graph, x, fft_length[, name[, dtype]])` | RFFT |
| `tf.irfft(graph, x, fft_length[, name[, dtype]])` | IRFFT |
| `tf.rfft2d`, `tf.irfft2d` | 2-D real FFT pairs |
| `tf.rfft3d`, `tf.irfft3d` | 3-D real FFT pairs |
| `tf.fftnd`, `tf.ifftnd` | N-D complex FFT pairs composed from per-axis FFTs |
| `tf.stft`, `tf.inverse_stft` | static STFT / inverse STFT composition |
| `tf.fftshift(graph, x[, axes[, name[, dtype]]])` | frequency-bin shift |
| `tf.ifftshift(graph, x[, axes[, name[, dtype]]])` | inverse frequency-bin shift |
| `tf.signal.hz_to_mel(hz)`, `mel_to_hz(mel)` | scalar mel/hertz conversions |
| `tf.signal.hz_to_mels(table)`, `mels_to_hz(table)` | table mel/hertz conversions |
| `tf.signal.window_values(kind, length[, periodic[, beta[, param]]])` | pure-Lua window coefficients |
| `tf.signal.stft(graph, signal, frame_length, frame_step[, fft_length[, name[, dtype[, opts]]]])` | STFT composition |
| `tf.signal.inverse_stft(graph, stft, frame_length, frame_step[, fft_length[, name[, dtype[, opts]]]])` | inverse STFT composition |
| `tf.signal.hann_window(graph, length[, periodic[, name]])` | Hann window constant |
| `tf.signal.hamming_window(graph, length[, periodic[, name]])` | Hamming window constant |
| `tf.signal.kaiser_window(graph, length, beta[, periodic[, name]])` | Kaiser window constant |
| `tf.signal.bartlett_window(graph, length[, periodic[, name]])` | Bartlett window constant |
| `tf.signal.blackman_window(graph, length[, periodic[, name]])` | Blackman window constant |
| `tf.signal.gaussian_window(graph, length[, stddev[, name]])` | Gaussian window constant |
| `tf.signal.bartlett_hann_window(graph, length[, periodic[, name]])` | Bartlett-Hann window constant |
| `tf.signal.bohman_window(graph, length[, periodic[, name]])` | Bohman window constant |
| `tf.signal.nuttall_window(graph, length[, periodic[, name]])` | Nuttall window constant |
| `tf.signal.flat_top_window(graph, length[, periodic[, name]])` | flat-top window constant |
| `tf.signal.vorbis_window(graph, length[, name])` | Vorbis window constant |
| `tf.signal.audio_spectrogram(graph, x, window_size, stride[, name[, squared]])` | AudioSpectrogram |
| `tf.signal.spectrogram(graph, x, window_size, stride[, name])` | squared audio spectrogram |
| `tf.signal.power_to_db`, `tf.signal.amplitude_to_db` | dB conversion |
| `tf.signal.log_mel_spectrogram(graph, x, bins, rate, low, high[, name[, dtype]])` | log mel |
| `tf.signal.mfccs(graph, x, bins, mfccs, rate, low, high[, name[, dtype]])` | log-mel MFCCs |
| `tf.signal.encode_wav(graph, audio, sample_rate[, name])` | EncodeWav |
| `tf.signal.decode_wav(graph, contents[, name[, opts]])` | DecodeWav (audio, sample_rate) |
| `tf.signal.mfccs_from_log_mel_spectrograms(graph, x, num_mfccs[, name])` | orthonormal DCT-II |
| `tf.signal.linear_to_mel_weight_matrix(graph, mels, bins, rate, lo, hi[, name[, dtype]])` | triangular mel filterbank |
| `tf.norm(graph, x, axes[, ord[, name[, dtype[, keep_dims]]]])` | composed L1/L2 norm |
| `tf.l2_normalize(graph, x[, axis[, name[, dtype[, epsilon]]]])` | composed L2 normalization |
| `tf.global_norm(graph, {a, b, ...}[, name[, dtype]])` | composed global L2 norm |
| `tf.broadcast_to(graph, x, shape[, name[, dtype]])` | BroadcastTo |
| `tf.broadcast_args(graph, shape_a, shape_b[, name[, dtype]])` | BroadcastArgs |
| `tf.broadcast_dynamic_shape(graph, shape_a, shape_b[, name[, dtype]])` | BroadcastArgs alias |
| `tf.roll(graph, x, shift, axis[, name[, dtype]])` | Roll |
| `tf.image.resize_bilinear(graph, images, size[, name[, dtype[, opts]]])` | ResizeBilinear |
| `tf.image.resize_nearest_neighbor(graph, images, size[, name[, dtype[, opts]]])` | ResizeNearestNeighbor |
| `tf.image.resize_bicubic(graph, images, size[, name[, dtype[, opts]]])` | ResizeBicubic |
| `tf.image.resize_area(graph, images, size[, name[, dtype[, opts]]])` | ResizeArea |
| `tf.image.resize_with_crop_or_pad(graph, images, h, w[, name[, dtype]])` | centered crop or pad |
| `tf.image.resize_with_pad(graph, images, h, w[, name[, dtype[, opts]]])` | aspect-preserving resize plus pad |
| `tf.image.resize_bilinear_grad(graph, grads, original_image[, name[, dtype[, opts]]])` | ResizeBilinearGrad |
| `tf.image.resize_nearest_neighbor_grad(graph, grads, size[, name[, dtype[, opts]]])` | ResizeNearestNeighborGrad |
| `tf.image.crop_and_resize_grad_image(graph, grads, boxes, box_ind, image_size[, name[, dtype[, opts]]])` | CropAndResizeGradImage |
| `tf.image.crop_and_resize_grad_boxes(graph, grads, image, boxes, box_ind[, name[, opts]])` | CropAndResizeGradBoxes |
| `tf.image.rot90(graph, images, k[, name[, dtype]])` | 90-degree rotations |
| `tf.image.image_transform(graph, images, transforms, shape[, name[, dtype[, opts]]])` | ImageProjectiveTransformV3 |
| `tf.image.image_translate(graph, images, dx, dy, shape[, name[, dtype[, opts]]])` | projective translation |
| `tf.image.image_scale(graph, images, sx, sy, shape[, name[, dtype[, opts]]])` | projective scale |
| `tf.image.image_rotate(graph, images, angle, shape[, name[, dtype[, opts]]])` | projective rotation |
| `tf.image.scale_and_translate(graph, images, size, scale, translation[, name[, dtype[, opts]]])` | ScaleAndTranslate |
| `tf.image.encode_png`, `tf.image.decode_png` | PNG encoding pair |
| `tf.image.encode_jpeg`, `tf.image.decode_jpeg` | JPEG encoding pair |
| `tf.image.decode_image(graph, contents[, name[, opts]])` | DecodeImage |
| `tf.image.decode_gif(graph, contents[, name])` | DecodeGif |
| `tf.image.decode_bmp(graph, contents[, name[, channels]])` | DecodeBmp |
| `tf.image.decode_and_crop_jpeg(graph, contents, crop_window[, name[, opts]])` | DecodeAndCropJpeg |
| `tf.image.extract_jpeg_shape(graph, contents[, name[, out_dtype]])` | ExtractJpegShape |
| `tf.image.crop_and_resize(graph, images, boxes, box_ind, crop_size[, name[, dtype[, opts]]])` | CropAndResize |
| `tf.image.central_crop(graph, images, fraction[, name[, dtype]])` | central Slice |
| `tf.image.pad_to_bounding_box(graph, images, top, left, target_height, target_width[, name[, dtype]])` | Pad |
| `tf.image.flip_left_right(graph, images[, name[, dtype]])` | ReverseV2 axis 2 |
| `tf.image.flip_up_down(graph, images[, name[, dtype]])` | ReverseV2 axis 1 |
| `tf.image.transpose_image(graph, images[, name[, dtype]])` | Transpose NHWC→NWHC |
| `tf.image.adjust_saturation(graph, images, factor[, name[, dtype]])` | AdjustSaturation |
| `tf.image.adjust_hue(graph, images, delta[, name[, dtype]])` | AdjustHue |
| `tf.image.adjust_contrast(graph, images, factor[, name[, dtype]])` | AdjustContrastv2 |
| `tf.image.adjust_gamma(graph, images, gamma[, name[, dtype]])` | Pow |
| `tf.image.adjust_brightness(graph, images, delta[, name[, dtype]])` | composed brightness offset |
| `tf.image.random_flip_left_right(graph, images[, name[, dtype[, seed]]])` | random horizontal flip |
| `tf.image.random_flip_up_down(graph, images[, name[, dtype[, seed]]])` | random vertical flip |
| `tf.image.random_brightness(graph, images, max_delta[, name[, dtype[, seed]]])` | random brightness |
| `tf.image.random_contrast(graph, images, lower, upper[, name[, dtype[, seed]]])` | random contrast |
| `tf.image.random_saturation(graph, images, lower, upper[, name[, dtype[, seed]]])` | random saturation |
| `tf.image.random_hue(graph, images, max_delta[, name[, dtype[, seed]]])` | random hue |
| `tf.image.encode_jpeg_variable_quality(graph, image, quality[, name])` | variable-quality JPEG |
| `tf.image.adjust_jpeg_quality(graph, image, quality[, name[, opts]])` | JPEG round trip |
| `tf.image.random_jpeg_quality(graph, image, min, max[, name[, dtype[, seed]]])` | random JPEG quality |
| `tf.image.random_crop(graph, image, height, width[, name[, dtype[, seed]]])` | random crop |
| `tf.image.rgb_to_hsv`, `tf.image.hsv_to_rgb` | RGB/HSV conversion |
| `tf.image.rgb_to_yiq`, `tf.image.yiq_to_rgb` | RGB/YIQ conversion |
| `tf.image.rgb_to_yuv`, `tf.image.yuv_to_rgb` | RGB/YUV conversion |
| `tf.image.rgba_to_rgb`, `tf.image.rgb_to_rgba` | alpha channel conversion |
| `tf.image.convert_image_dtype` | image dtype scaling conversion |
| `tf.image.extract_image_patches(graph, images, ksizes, strides, rates[, name[, dtype[, padding]]])` | ExtractImagePatches |
| `tf.image.extract_glimpse(graph, image, size, offsets[, name[, dtype[, opts]]])` | ExtractGlimpse |
| `tf.image.draw_bounding_boxes(graph, images, boxes[, name[, dtype]])` | DrawBoundingBoxes |
| `tf.image.crop_to_bounding_box(graph, images, offset_h, offset_w, target_h, target_w[, name[, dtype]])` | Slice crop |
| `tf.image.rgb_to_grayscale`, `tf.image.grayscale_to_rgb` | grayscale conversion |
| `tf.image.per_image_standardization(graph, images[, name[, dtype[, epsilon]]])` | composed standardization |
| `tf.image.non_max_suppression(graph, boxes, scores, max_output_size, iou_threshold, score_threshold[, name[, dtype[, pad]]])` | NonMaxSuppressionV4 |
| `tf.image.non_max_suppression_with_scores(graph, boxes, scores, max_output_size, iou_threshold, score_threshold, soft_nms_sigma[, name[, dtype[, pad]]])` | NonMaxSuppressionV5 |
| `tf.image.non_max_suppression_overlaps(graph, overlaps, scores, max_output_size, overlap_threshold, score_threshold[, name])` | NonMaxSuppressionWithOverlaps |
| `tf.image.non_max_suppression_padded(graph, boxes, scores, max_output_size, iou_threshold, score_threshold[, name[, dtype]])` | padded NonMaxSuppressionV4 |
| `tf.image.sample_distorted_bounding_box(graph, image_size, boxes, min_covered[, name[, opts]])` | SampleDistortedBoundingBoxV2 |
| `tf.image.combined_non_max_suppression(graph, boxes, scores, max_per_class, max_total, iou_threshold, score_threshold[, name[, dtype[, opts]]])` | CombinedNonMaxSuppression |
| `tf.reduce_mean(graph, x, axes[, name[, dtype[, keep_dims]]])` | Mean |
| `tf.reduce_sum`, `tf.reduce_max`, `tf.reduce_min` | Sum/Max/Min reductions |
| `tf.reduce_prod(graph, x, axes[, name[, dtype[, keep_dims]]])` | Prod |
| `tf.reduce_all`, `tf.reduce_any` | All/Any boolean reductions |
| `tf.reduce_variance(graph, x, axes[, name[, dtype[, keep_dims]]])` | composed variance |
| `tf.reduce_stddev(graph, x, axes[, name[, dtype[, keep_dims]]])` | composed standard deviation |
| `tf.equal`, `tf.not_equal`, `tf.greater`, `tf.greater_equal`, `tf.less`, `tf.less_equal` | elementwise comparisons returning bool |
| `tf.logical_and`, `tf.logical_or`, `tf.logical_xor`, `tf.logical_not` | boolean logic |
| `tf.squared_difference(graph, a, b[, name[, dtype]])` | SquaredDifference |
| `tf.add_n(graph, inputs[, name[, dtype]])` | AddN |
| `tf.batch_matmul(graph, a, b[, name[, dtype[, opts]]])` | BatchMatMulV2 |
| `tf.fill(graph, dims, value[, name[, dtype]])` | Fill |
| `tf.zeros(graph, shape[, name[, dtype]])` | Fill(0) |
| `tf.ones(graph, shape[, name[, dtype]])` | Fill(1) |
| `tf.range(graph, start, limit, delta[, name[, dtype]])` | Range |
| `tf.linspace(graph, start, stop, num[, name[, dtype]])` | LinSpace |
| `tf.reduce_logsumexp(graph, x, axes[, name[, dtype[, keep_dims]]])` | stable composed log-sum-exp |
| `tf.argmax(graph, x, axis[, name[, dtype[, output_dtype]]])` | ArgMax |
| `tf.argmin(graph, x, axis[, name[, dtype[, output_dtype]]])` | ArgMin |
| `tf.top_k(graph, x, k[, name[, dtype[, sorted]]])` | TopKV2 (values, indices) |
| `tf.sort(graph, x, length[, name[, dtype[, descending]]])` | sorted values via TopKV2 |
| `tf.argsort(graph, x, length[, name[, dtype[, descending]]])` | sorted indices via TopKV2 |
| `tf.in_top_k(graph, predictions, targets, k[, name[, targets_dtype]])` | InTopK |
| `tf.space_to_batch_nd(graph, x, block_shape, paddings[, name[, dtype]])` | SpaceToBatchND |
| `tf.batch_to_space_nd(graph, x, block_shape, crops[, name[, dtype]])` | BatchToSpaceND |
| `tf.one_hot(graph, indices, depth[, opts])` | OneHot |
| `tf.cast(graph, x, src_dtype, dst_dtype, name)` | Cast |
| `tf.clip_by_value(graph, x, min, max[, name[, dtype]])` | ClipByValue |
| `tf.shape(graph, x[, name[, dtype]])` | Shape |
| `tf.rank(graph, x[, name[, out_dtype]])` | Rank |
| `tf.size(graph, x[, name[, out_dtype]])` | Size |
| `tf.ensure_shape(graph, x, shape[, name[, dtype]])` | EnsureShape |
| `tf.div(graph, a, b[, name[, dtype]])` | RealDiv |
| `tf.floor_div`, `tf.truncate_div`, `tf.truncate_mod` | integer division variants |
| `tf.pow(graph, a, b[, name[, dtype]])` | Pow |
| `tf.bitwise_and`, `bitwise_or`, `bitwise_xor`, `left_shift`, `right_shift` | integer bitwise ops |
| `tf.bitcast(graph, x, out_dtype[, name[, dtype]])` | Bitcast |
| `tf.invert(graph, x[, name[, dtype]])` | Invert |
| `tf.concat(graph, {a, b}, axis[, name[, dtype]])` | ConcatV2 |
| `tf.split(graph, x, count_or_sizes[, axis[, name[, dtype]]])` | Split/SplitV |
| `tf.pad(graph, x, paddings[, mode[, name[, dtype]]])` | Pad/MirrorPad |
| `tf.pad_constant(graph, x, paddings, value[, name[, dtype]])` | PadV2 |
| `tf.mirror_pad(graph, x, paddings[, mode[, name[, dtype]]])` | MirrorPad |
| `tf.tile(graph, x, multiples[, name[, dtype]])` | Tile |
| `tf.where(graph, condition, x, y[, name[, dtype]])` | SelectV2 |
| `tf.searchsorted(graph, sorted, values[, name[, side[, out_dtype]]])` | LowerBound/UpperBound |
| `tf.lower_bound(graph, sorted, values[, name[, out_dtype]])` | LowerBound |
| `tf.upper_bound(graph, sorted, values[, name[, out_dtype]])` | UpperBound |
| `tf.meshgrid(graph, inputs[, indexing[, name]])` | broadcasted Tile grid |
| `tf.unravel_index(graph, indices, dims[, name[, out_dtype]])` | UnravelIndex |
| `tf.count_nonzero(graph, x[, axes[, name[, dtype[, keep_dims]]]])` | nonzero count via NotEqual/Sum |
| `tf.zero_fraction(graph, x[, name])` | scalar zero fraction via Equal/Mean |
| `tf.stack(graph, inputs[, axis[, name[, dtype]]])` | Pack |
| `tf.unstack(graph, x, num[, axis[, name[, dtype]]])` | Unpack |
| `tf.slice(graph, x, begin, size[, name[, dtype]])` | Slice |
| `tf.reverse(graph, x, axis[, name[, dtype]])` | ReverseV2 |
| `tf.reverse_sequence(graph, x, lengths[, seq_dim[, batch_dim[, name[, dtype[, lengths_dtype]]]]])` | ReverseSequence |
| `tf.invert_permutation(graph, x[, name[, dtype]])` | InvertPermutation |
| `tf.nn.softplus(graph, x, name[, dtype])` | Softplus |

`tf.split` and `tf.unstack` return lists of outputs; a numeric split count uses
`Split` and a size table uses `SplitV`. `tf.unique` returns
`{ values, indices }`; `tf.unique_with_counts` returns
`{ values, indices, counts }`. Their `out_idx` defaults to `int32` and applies
to the index/count outputs. `tf.boolean_mask` expects a rank-1 boolean mask and
gathers matching slices along axis 0; `tf.depth_to_space` and
`tf.space_to_depth` accept `NHWC` or `NCHW` and a positive `block_size`.
`tf.sequence_mask` builds a `[batch, maxlen]` mask with a positive integer
`maxlen` and casts the result to `dtype` (default `float32`). `tf.top_k` returns
`{ values, indices }`; `tf.in_top_k` expects rank-2 prediction scores and a
rank-1 target vector. `tf.space_to_batch_nd` and `tf.batch_to_space_nd` validate
that the padding/crop rows match the block shape rank. `tf.pad` accepts
`CONSTANT` (zero
padding), `REFLECT`, or `SYMMETRIC`; `tf.where` uses broadcasting `SelectV2`.
`tf.slice` accepts matching `begin` and `size` tables where a size of `-1`
selects all remaining elements in that dimension. `tf.reverse` accepts an
integer axis or a table of axes. `tf.add_n` sums a non-empty output list.
`tf.batch_matmul` accepts `opts.adj_x`/`opts.adj_y` (aliases
`transpose_a`/`transpose_b`). `tf.fill` requires non-negative integer
dimensions; `tf.range` follows TensorFlow's scalar start/limit/delta rules;
`tf.linspace` requires a positive integer `num` and a float32/float64 dtype.
`tf.reduce_logsumexp` subtracts the per-axis maximum before exponentiating, so
it stays finite for large inputs, and is composed of differentiable ops rather
than a fused kernel. `tf.reduce_variance` and `tf.reduce_stddev` are composed
from `Mean`/`SquaredDifference`/`Sqrt`, support `keep_dims`, and infer their
dtype from the input unless one is supplied. `tf.zeros_like`/`ones_like` keep
the input shape and dtype, and `tf.stop_gradient` maps to `StopGradient`.
`tf.erf`/`erfc` preserve the input floating dtype, while `tf.is_nan`,
`tf.is_inf`, and `tf.is_finite` return `bool` tensors. `tf.argmax`/`tf.argmin`
validate that the axis is an integer. `tf.logical_xor` is built from `NotEqual`
because the `LogicalXor` op is not registered in the supported C libraries;
comparison and logical ops return `bool` outputs.

### `tf.gradients(graph, outputs, inputs[, grad_ys])`

Adds TensorFlow gradient operations for a list of output graph outputs with
respect to a list of input outputs. Returns one graph output per input. When
`grad_ys` is supplied, it must contain one upstream gradient output per entry
in `outputs`; otherwise TensorFlow uses an `OnesLike` seed for each output.
This wraps `TF_AddGradients`; TensorFlow's C API gradient coverage is more
limited than Python's.

### `graph:operation(name)`

Returns the raw operation handle; raises a Lua error if absent.

### `graph:graph_def()`

Serializes the graph to bytes.

### `graph:delete()`

Deletes the TF_Graph immediately. Any live session must be closed first; raw
operation handles become invalid.

## Deployment bundles

A portable bundle contains `graph.pb`, a native V2 checkpoint at `variables`,
and a `manifest.lua`:

```lua
model:save_bundle("/tmp/model.bundle")
local bundle = tf.load_bundle("/tmp/model.bundle")
local output = bundle.session:run({
  [bundle.inputs[1]] = input_tensor,
}, { bundle.outputs[1] })[1]
```

`tf.save_bundle(directory, graph, session, variables, metadata)` is the
low-level form. `tf.load_bundle` returns `{ graph, session, manifest, inputs,
outputs }`. This is not official SavedModel export; the C API does not expose
the MetaGraphDef writer.

## Sessions

### `tf.Session.new(graph[, opts])`

Creates a session. `opts.target` sets the TensorFlow target string.

### `session:run(feeds, fetches[, targets])`

- `feeds` maps operation names to `tf.Tensor` values or Lua tables. When the
  feed key is a placeholder graph output, its dtype is used for table
  conversion.
- `fetches` is a `"op:index"` string, a list of such strings, or a named map
  `{ result = "op:index" }`.
- `targets` is a single operation name or a list.

A single string fetch returns one Tensor; a list returns an array; a named map
returns a table keyed by the names. Feed tensors remain owned by Lua.

```lua
local z = session:run({ x = { 1, 2 }, y = { 3, 4 } }, "z:0")
local named = session:run({ x = { 1 }, y = { 2 } }, { sum = "z:0" })
```

### `session:close()`

Closes and deletes the underlying TF_Session. Idempotent, and safe to call
explicitly. An `ffi.gc` finalizer is a fallback; explicit close is preferred.
The session keeps its graph handle alive.

### `tf.load_saved_model(path[, tags[, opts]])`

Returns a `Session`, `Graph`, and decoded `signatures` table loaded from a
SavedModel export directory. Default tags are `{ "serve" }`.

```lua
local session, graph, signatures = tf.load_saved_model("model")
-- signatures.serving_default.inputs.x.name == "serving_default_x:0"
local outputs = session:run_signature("serving_default",
  { x = { 1, 2 }, y = { 10, 20 } })
```

### `session:run_signature(name, feeds)`

Maps signature input names to operation names, runs the graph, and returns a
table keyed by the signature output names. Feeds may be `tf.Tensor` objects or
rectangular Lua tables. The SavedModel initializer is run by TensorFlow during
session loading.

## Errors

All C API calls check `TF_Status`. Failures raise Lua errors with TensorFlow's
message; malformed tensors and bad operation names are rejected before the C
call where possible.
