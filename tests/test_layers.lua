local tf = require("tensorflow")

test("builds and runs a dense layer", function()
  math.randomseed(11)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3 }, "dense_input")
  local layer = tf.layers.dense(graph, input, 4, { input_size = 3,
    activation = "relu", name = "fc" })
  assert_eq(#layer.variables, 2)
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local output = session:run({ [input] = { { 1, 2, 3 }, { 4, 5, 6 } } },
    { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "2,4")
  session:close()
end)

test("builds a sequential stack", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "seq_input")
  local layers = tf.layers.sequential(graph, input, {
    { units = 3, options = { activation = "relu" } },
    { units = 1, options = {} },
  }, 2)
  assert_eq(#layers, 2)
  assert_eq(layers[1].input_size, 2)
  assert_eq(layers[2].input_size, 3)
  assert_eq(layers[2].output.index, 0)
end)

test("dense validates input size", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", nil, "bad_dense")
  assert_error(function() tf.layers.dense(graph, input, 4, {}) end,
    "input_size")
end)

test("builds and runs an embedding layer", function()
  math.randomseed(15)
  local graph = tf.Graph.new()
  local indices = tf.placeholder(graph, "int32", { 2 }, "emb_indices")
  local layer = tf.layers.embedding(graph, indices, 5, 3, { name = "emb" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local output = session:run({ [indices] = { 0, 4 } }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "2,3")
  session:close()
end)

test("flattens per-sample features", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2, 2 }, "flat_input")
  local layer = tf.layers.flatten(graph, input, 4, { name = "flat" })
  local session = tf.Session.new(graph)
  local values = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  local output = session:run({ [input] = values }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "2,4")
  assert_eq(output:totable()[2][4], 8)
  session:close()
end)

test("flatten validates input size", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1 }, "flat_bad")
  assert_error(function() tf.layers.flatten(graph, input, 0) end, "input_size")
end)

test("dropout with zero rate is identity", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "drop_input")
  local layer = tf.layers.dropout(graph, input, 0, { training = true,
    seed = 1 })
  local session = tf.Session.new(graph)
  local values = { { 1, 2 }, { 3, 4 } }
  local output = session:run({ [input] = values }, { layer.output })[1]
  assert_eq(output:totable()[2][1], 3)
  session:close()
end)

test("dropout in inference mode returns input", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1 }, "drop_eval")
  local layer = tf.layers.dropout(graph, input, 0.5, { training = false })
  assert_true(layer.output == input)
end)

test("dropout masks or scales values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "drop_mask_input")
  local layer = tf.layers.dropout(graph, input, 0.5, { training = true,
    seed = 3 })
  local session = tf.Session.new(graph)
  local values = { 1, 2, 3, 4 }
  local output = session:run({ [input] = values }, { layer.output })[1]:totable()
  assert_eq(#output, 4)
  for i = 1, 4 do
    assert_true(output[i] == 0 or math.abs(output[i] - values[i] * 2) < 1e-5,
      tostring(output[i]))
  end
  session:close()
end)

test("runs a Conv2D layer", function()
  math.randomseed(28)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 }, "conv_input")
  local layer = tf.layers.conv2d(graph, input, 2, 3,
    { in_channels = 1, padding = "SAME", name = "conv" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = {}
  for y = 1, 4 do
    values[y] = {}
    for x = 1, 4 do values[y][x] = { y + x } end
  end
  local output = session:run({ [input] = { values } }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,4,4,2")
  session:close()
end)

test("runs a Conv2DTranspose layer with deterministic weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "deconv_input")
  local layer = tf.layers.conv2d_transpose(graph, input, 1, 2,
    { in_channels = 1, stride = 1, padding = "VALID", use_bias = false,
      output_shape = { 1, 3, 3, 1 }, name = "deconv" })
  assert_eq(table.concat(layer.weight.shape, ","), "2,2,1,1")
  local weight_values = {
    { { { 1 } }, { { 2 } } },
    { { { 3 } }, { { 4 } } },
  }
  local assign = graph:new_operation("Assign", "set_deconv_weight")
  assign:add_input(layer.weight.ref)
  assign:add_input(tf.constant(graph, weight_values, "deconv_weight",
    "float32"))
  assign:set_type("T", "float32")
  assign:set_bool("use_locking", true)
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  session:run({}, {}, { assign:finish() })
  local values = { { { { 1 }, { 1 } }, { { 1 }, { 1 } } } }
  local output = session:run({ [input] = values }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,3,3,1")
  local expected = { { 1, 3, 2 }, { 4, 10, 6 }, { 3, 7, 4 } }
  local actual = output:totable()[1]
  for y = 1, 3 do
    for x = 1, 3 do
      assert_true(math.abs(actual[y][x][1] - expected[y][x]) < 1e-6,
        string.format("output[%d][%d]=%f", y, x, actual[y][x][1]))
    end
  end
  session:close()
end)

test("runs a MaxPool2D layer", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 2 }, "pool_input")
  local layer = tf.layers.max_pool2d(graph, input, 2, { stride = 2 })
  local session = tf.Session.new(graph)
  local values = {}
  for y = 1, 4 do
    values[y] = {}
    for x = 1, 4 do values[y][x] = { y, x } end
  end
  local output = session:run({ [input] = { values } }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,2,2,2")
  session:close()
end)

test("runs BatchNormalization in training and inference modes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4, 3 }, "bn_input")
  local training = tf.placeholder(graph, "bool", { }, "bn_training")
  local layer = tf.layers.batch_normalization(graph, input, 3,
    { training = training, axes = { 0 }, name = "bn" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = { { 1, 2, 3 }, { 2, 3, 4 }, { 3, 4, 5 }, { 4, 5, 6 } }
  local trained = session:run({ [input] = values, [training] = true },
    { layer.output })[1]
  assert_eq(table.concat(trained:shape(), ","), "4,3")
  local inferred = session:run({ [input] = values, [training] = false },
    { layer.output })[1]
  assert_eq(table.concat(inferred:shape(), ","), "4,3")
  local mean = 0
  for _, row in ipairs(trained:totable()) do
    for _, value in ipairs(row) do mean = mean + value end
  end
  assert_true(math.abs(mean) < 1e-3, "mean=" .. tostring(mean))
  session:close()
end)

test("runs average and global average pooling", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 2 }, "avg_input")
  local avg = tf.layers.avg_pool2d(graph, input, 2, { stride = 2 })
  local global_avg = tf.layers.global_avg_pool2d(graph, input,
    { name = "global" })
  local session = tf.Session.new(graph)
  local values = {}
  for y = 1, 4 do
    values[y] = {}
    for x = 1, 4 do values[y][x] = { y, x } end
  end
  local pooled = session:run({ [input] = { values } }, { avg.output })[1]
  assert_eq(table.concat(pooled:shape(), ","), "1,2,2,2")
  local global_values = session:run({ [input] = { values } },
    { global_avg.output })[1]
  assert_eq(table.concat(global_values:shape(), ","), "1,2")
  session:close()
end)

test("runs a Conv1D layer", function()
  math.randomseed(36)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 2 }, "conv1_input")
  local layer = tf.layers.conv1d(graph, input, 3, 3,
    { in_channels = 2, padding = "SAME", stride = 2 })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = {}
  for s = 1, 5 do values[s] = { s, s + 1 } end
  local output = session:run({ [input] = { values } }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,3,3")
  session:close()
end)

test("runs global max pooling and activation layers", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 2 }, "max_input")
  local max = tf.layers.global_max_pool2d(graph, input, { name = "gmax" })
  local relu = tf.layers.activation(graph, max.output, "relu",
    { name = "relu" })
  local session = tf.Session.new(graph)
  local values = {}
  for y = 1, 4 do
    values[y] = {}
    for x = 1, 4 do values[y][x] = { y, -x } end
  end
  local pooled = session:run({ [input] = { values } }, { relu.output })[1]
  assert_eq(table.concat(pooled:shape(), ","), "1,2")
  local flat = pooled:totable()[1]
  assert_eq(flat[1], 4)
  assert_eq(flat[2], 0)
  session:close()
end)

test("runs reshape and permute layers", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 6 }, "shape_input")
  local reshape = tf.layers.reshape(graph, input, { 2, 2, 3 },
    { name = "reshape" })
  local permute = tf.layers.permute(graph, reshape.output, { 0, 2, 1 },
    { name = "permute" })
  local session = tf.Session.new(graph)
  local values = { { 1, 2, 3, 4, 5, 6 }, { 7, 8, 9, 10, 11, 12 } }
  local output = session:run({ [input] = values }, { permute.output })[1]
  assert_eq(table.concat(output:shape(), ","), "2,3,2")
  session:close()
end)

test("runs padding, upsampling, and depthwise convolution", function()
  math.randomseed(43)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 2 }, "diff_input")
  local padded = tf.layers.zero_padding2d(graph, input, 1,
    { name = "pad" })
  local depthwise = tf.layers.depthwise_conv2d(graph, padded.output, 2, 3,
    { in_channels = 2, padding = "SAME", name = "depthwise" })
  local upsampled = tf.layers.upsampling2d(graph, depthwise.output, 2,
    { input_shape = { 6, 6, 4 }, name = "upsample" })
  local session = tf.Session.new(graph)
  session:run({}, {}, depthwise.initializers)
  local values = {}
  for y = 1, 4 do
    values[y] = {}
    for x = 1, 4 do values[y][x] = { y, x } end
  end
  local output = session:run({ [input] = { values } },
    { upsampled.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,12,12,4")
  session:close()
end)

test("runs global max-pooling over time", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 5, 3 }, "gm1_input")
  local layer = tf.layers.global_max_pool1d(graph, input, { name = "gmp1" })
  local session = tf.Session.new(graph)
  local values = {}
  for n = 1, 2 do
    values[n] = {}
    for t = 1, 5 do values[n][t] = { t, -t, n } end
  end
  local output = session:run({ [input] = values }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "2,3")
  local flat = output:totable()
  assert_eq(flat[1][1], 5)
  assert_eq(flat[1][2], -1)
  session:close()
end)

test("runs 1-D pooling and global average pooling", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 2 }, "pool1d")
  local pooled = tf.layers.max_pool1d(graph, input, 2, { name = "max1" })
  local average = tf.layers.avg_pool1d(graph, input, 2,
    { name = "avg1" })
  local global = tf.layers.global_avg_pool1d(graph, input,
    { name = "global1" })
  local session = tf.Session.new(graph)
  local values = { { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 } } }
  local results = session:run({ [input] = values },
    { pooled.output, average.output, global.output })
  local first, second, third = results[1], results[2], results[3]
  assert_eq(table.concat(first:shape(), ","), "1,2,2")
  assert_eq(table.concat(second:shape(), ","), "1,2,2")
  assert_eq(table.concat(third:shape(), ","), "1,2")
  assert_eq(first:totable()[1][1][1], 3)
  session:close()
end)

test("runs separable convolution and layer normalization", function()
  local graph = tf.Graph.new()
  local image = tf.placeholder(graph, "float32", { 1, 4, 4, 2 }, "sep_in")
  local layer = tf.layers.separable_conv2d(graph, image, 3, 3, {
    in_channels = 2, padding = "SAME", name = "sep",
  })
  local flat = tf.placeholder(graph, "float32", { 2, 4 }, "ln_in")
  local norm = tf.layers.layer_normalization(graph, flat, {
    normalized_shape = { 4 }, name = "ln",
  })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  session:run({}, {}, norm.initializers)
  local image_values = {}
  for y = 1, 4 do
    image_values[y] = {}
    for x = 1, 4 do image_values[y][x] = { y, x } end
  end
  local output = session:run({ [image] = { image_values } },
    { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,4,4,3")
  local normalized = session:run({ [flat] = { { 1, 2, 3, 4 }, { 2, 4, 6, 8 } } },
    { norm.output })[1]:totable()
  local mean = (normalized[1][1] + normalized[1][2] + normalized[1][3] +
    normalized[1][4]) / 4
  assert_true(math.abs(mean) < 1e-5)
  session:close()
end)

test("embedding padding_idx returns a zero row", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "int32", { 3 }, "embed_idx")
  local layer = tf.layers.embedding(graph, input, 5, 4, {
    padding_idx = 2, name = "embed",
  })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local output = session:run({ [input] = { 0, 2, 3 } },
    { layer.output })[1]:totable()
  for column = 1, 4 do assert_eq(output[2][column], 0) end
  session:close()
end)

test("runs 3-D convolution, pooling, and global pooling", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 4, 2 }, "vol")
  local conv = tf.layers.conv3d(graph, input, 3, 3, {
    in_channels = 2, input_shape = { 4, 4, 4, 2 }, padding = "SAME",
    name = "conv3",
  })
  local pool = tf.layers.max_pool3d(graph, conv.output, 2,
    { name = "pool3" })
  local global_avg = tf.layers.global_avg_pool3d(graph, conv.output,
    { name = "global3" })
  local session = tf.Session.new(graph)
  session:run({}, {}, conv.initializers)
  local values = {}
  for d = 1, 4 do
    values[d] = {}
    for y = 1, 4 do
      values[d][y] = {}
      for x = 1, 4 do values[d][y][x] = { d / 4, y / 4 } end
    end
  end
  local outputs = session:run({ [input] = { values } },
    { conv.output, pool.output, global_avg.output })
  assert_eq(table.concat(outputs[1]:shape(), ","), "1,4,4,4,3")
  assert_eq(table.concat(outputs[2]:shape(), ","), "1,2,2,2,3")
  assert_eq(table.concat(outputs[3]:shape(), ","), "1,3")
  session:close()
end)

test("composed Conv3D honors VALID padding and strides", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 5, 2 }, "valid_vol")
  local layer = tf.layers.conv3d(graph, input, 2, 3, {
    in_channels = 2, input_shape = { 5, 5, 5, 2 }, padding = "VALID",
    stride = 2, name = "valid_conv3",
  })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local volume = {}
  for d = 1, 5 do
    volume[d] = {}
    for y = 1, 5 do
      volume[d][y] = {}
      for x = 1, 5 do volume[d][y][x] = { 1, 0 } end
    end
  end
  local output = session:run({ [input] = { volume } },
    { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,2,2,2,2")
  session:close()
end)

test("scaled dot-product attention returns context and weights", function()
  local graph = tf.Graph.new()
  local query = tf.placeholder(graph, "float32", { 1, 4, 8 }, "q")
  local key = tf.placeholder(graph, "float32", { 1, 4, 8 }, "k")
  local value = tf.placeholder(graph, "float32", { 1, 4, 8 }, "v")
  local output, weights = tf.layers.attention(graph, query, key, value, {
    query_shape = { 4, 8 }, key_shape = { 4, 8 }, causal = true,
    name = "attn",
  })
  local session = tf.Session.new(graph)
  local values = {}
  for i = 1, 4 do values[i] = {}; for j = 1, 8 do values[i][j] = i + j end end
  local result = session:run({
    [query] = { values }, [key] = { values }, [value] = { values },
  }, { output, weights })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,8")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4")
  local first = result[2]:totable()[1][1]
  assert_true(math.abs(first[2]) < 1e-6)
  assert_true(math.abs(first[3]) < 1e-6)
  session:close()
end)

test("multi-head attention is trainable", function()
  local graph = tf.Graph.new()
  local query = tf.placeholder(graph, "float32", { 1, 4, 8 }, "mha_q")
  local key = tf.placeholder(graph, "float32", { 1, 4, 8 }, "mha_k")
  local value = tf.placeholder(graph, "float32", { 1, 4, 8 }, "mha_v")
  local layer = tf.layers.multi_head_attention(graph, query, key, value, {
    query_shape = { 4, 8 }, key_shape = { 4, 8 },
    num_heads = 2, key_dim = 4, output_dim = 8, name = "mha",
  })
  local loss = tf.reduce_sum(graph, layer.output, { 0, 1, 2 }, "mha_loss",
    "float32")
  local refs = {}
  for index, variable in ipairs(layer.variables) do refs[index] = variable.ref end
  local gradients = tf.gradients(graph, { loss }, refs)
  assert_eq(#gradients, #refs)
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = {}
  for i = 1, 4 do values[i] = {}; for j = 1, 8 do values[i][j] = i * j / 8 end end
  local result = session:run({
    [query] = { values }, [key] = { values }, [value] = { values },
  }, { layer.output, gradients[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,8")
  assert_true(result[2] ~= nil)
  session:close()
end)

test("positional encoding and transformer block are trainable", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 8 }, "tf_in")
  local encoded = tf.layers.positional_encoding(graph, input, {
    input_shape = { 4, 8 }, name = "pos",
  })
  local block = tf.layers.transformer_block(graph, encoded.output, {
    input_shape = { 4, 8 }, num_heads = 2, key_dim = 4, ff_dim = 16,
    name = "block",
  })
  assert_true(#block.variables > 0)
  local loss = tf.reduce_sum(graph, block.output, { 0, 1, 2 }, "tf_loss",
    "float32")
  local refs = {}
  for index, variable in ipairs(block.variables) do refs[index] = variable.ref end
  local gradients = tf.gradients(graph, { loss }, refs)
  assert_eq(#gradients, #refs)
  local session = tf.Session.new(graph)
  session:run({}, {}, block.initializers)
  local values = {}
  for i = 1, 4 do values[i] = {}; for j = 1, 8 do values[i][j] = i / 4 end end
  local result = session:run({ [input] = { values } },
    { block.output, gradients[1] })[1]
  assert_eq(table.concat(result:shape(), ","), "1,4,8")
  session:close()
end)

test("upsampling3d repeats voxels and preserves shapes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 }, "up3_in")
  local layer = tf.layers.upsampling3d(graph, input, 2, {
    input_shape = { 2, 2, 2, 1 }, name = "up3",
  })
  local session = tf.Session.new(graph)
  local values = { { { { { 1 } }, { { 2 } } }, { { { 3 } }, { { 4 } } } },
    { { { { 5 } }, { { 6 } } }, { { { 7 } }, { { 8 } } } } }
  local output = session:run({ [input] = values }, { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,4,4,4,1")
  local flat = output:totable()
  assert_eq(flat[1][1][1][1][1], 1)
  assert_eq(flat[1][1][1][2][1], 1)
  assert_eq(flat[1][2][1][1][1], 1)
  session:close()
end)

test("unrolled LSTM and GRU are trainable", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3, 4 }, "rnn_in")
  local lstm = tf.layers.lstm(graph, input, nil, { input_shape = { 3, 4 },
    units = 5, name = "lstm" })
  local gru = tf.layers.gru(graph, input, nil, { input_shape = { 3, 4 },
    units = 5, name = "gru" })
  local loss = tf.add(graph, tf.reduce_sum(graph, lstm.output, { 0, 1, 2 },
    "lstm_loss", "float32"), tf.reduce_sum(graph, gru.output, { 0, 1, 2 },
    "gru_loss", "float32"), "rnn_loss", "float32")
  local refs = {}
  for _, group in ipairs({ lstm.variables, gru.variables }) do
    for _, variable in ipairs(group) do refs[#refs + 1] = variable.ref end
  end
  local gradients = tf.gradients(graph, { loss }, refs)
  assert_eq(#gradients, #refs)
  local session = tf.Session.new(graph)
  session:run({}, {}, lstm.initializers)
  session:run({}, {}, gru.initializers)
  local values = {}
  for i = 1, 2 do
    values[i] = {}
    for j = 1, 3 do values[i][j] = { 0.1, 0.2, 0.3, 0.4 } end
  end
  local outputs = session:run({ [input] = values },
    { lstm.output, lstm.h, lstm.c, gru.output, gradients[1] })
  assert_eq(table.concat(outputs[1]:shape(), ","), "2,3,5")
  assert_eq(table.concat(outputs[2]:shape(), ","), "2,5")
  assert_eq(table.concat(outputs[3]:shape(), ","), "2,5")
  assert_eq(table.concat(outputs[4]:shape(), ","), "2,3,5")
  assert_true(outputs[5] ~= nil)
  session:close()
end)

test("builds 1-D and 3-D padding, cropping, and upsampling layers", function()
  local graph = tf.Graph.new()
  local sequence = tf.constant(graph, { { { 1 }, { 2 } } }, "seq",
    "float32")
  local padded1 = tf.layers.zero_padding1d(graph, sequence, 1,
    { input_shape = { 2, 1 } })
  local cropped1 = tf.layers.cropping1d(graph, sequence, { 1, 0 },
    { input_shape = { 2, 1 } })
  local upsampled1 = tf.layers.upsampling1d(graph, sequence, 2,
    { input_shape = { 2, 1 } })
  local image = tf.constant(graph, {
    { { { 1 }, { 2 }, { 3 } }, { { 4 }, { 5 }, { 6 } },
      { { 7 }, { 8 }, { 9 } } },
  }, "image", "float32")
  local cropped2 = tf.layers.cropping2d(graph, image, 1,
    { input_shape = { 3, 3, 1 } })
  local volume = tf.constant(graph, {
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
      { { { 5 }, { 6 } }, { { 7 }, { 8 } } } },
  }, "volume", "float32")
  local padded3 = tf.layers.zero_padding3d(graph, volume, 1,
    { input_shape = { 2, 2, 2, 1 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { padded1.output, cropped1.output,
    upsampled1.output, cropped2.output, padded3.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,4,4,4,1")
  session:close()
end)

test("builds noise and dropout layers", function()
  local graph = tf.Graph.new()
  local sequence = tf.constant(graph, { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    "drop_seq", "float32")
  local image = tf.constant(graph, {
    { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    { { { 5 }, { 6 } }, { { 7 }, { 8 } } },
  }, "drop_image", "float32")
  local identity = tf.layers.gaussian_noise(graph, sequence, 0.1,
    { training = false })
  local gaussian = tf.layers.gaussian_dropout(graph, sequence, 0.5,
    { seed = { 1, 2 } })
  local spatial1 = tf.layers.spatial_dropout1d(graph, sequence, 0.5,
    { seed = { 3, 4 } })
  local spatial2 = tf.layers.spatial_dropout2d(graph, image, 0.5,
    { seed = { 5, 6 } })
  local alpha = tf.layers.alpha_dropout(graph, sequence, 0.5,
    { seed = { 7, 8 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { identity.output, gaussian.output,
    spatial1.output, spatial2.output, alpha.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2,1")
  assert_eq(result[1]:totable()[1][1][1], 1)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "2,2,1")
  session:close()
end)

test("builds merge layers", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 1, 2 }, "merge_a", "float32")
  local b = tf.constant(graph, { 3, 4 }, "merge_b", "float32")
  local added = tf.layers.add(graph, { a, b })
  local subtracted = tf.layers.subtract(graph, { a, b })
  local multiplied = tf.layers.multiply(graph, { a, b })
  local averaged = tf.layers.average(graph, { a, b })
  local concatenated = tf.layers.concatenate(graph, { a, b }, { axis = 0 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { added.output, subtracted.output,
    multiplied.output, averaged.output, concatenated.output })
  assert_eq(table.concat(result[1]:totable(), ","), "4,6")
  assert_eq(table.concat(result[2]:totable(), ","), "-2,-2")
  assert_eq(table.concat(result[3]:totable(), ","), "3,8")
  assert_eq(table.concat(result[4]:totable(), ","), "2,3")
  assert_eq(table.concat(result[5]:totable(), ","), "1,2,3,4")
  session:close()
end)

test("builds max, min, dot, cosine, and 3-D crop layers", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { { 1, 4 } }, "merge2_a", "float32")
  local b = tf.constant(graph, { { 3, 2 } }, "merge2_b", "float32")
  local maximum = tf.layers.maximum(graph, { a, b })
  local minimum = tf.layers.minimum(graph, { a, b })
  local dot = tf.layers.dot(graph, { a, b })
  local cosine = tf.layers.cosine_similarity(graph, { a, b })
  local volume = tf.zeros(graph, { 1, 1, 3, 3, 1 }, "crop_volume", "float32")
  local cropped = tf.layers.cropping3d(graph, volume,
    { 0, 0, 1, 1, 1, 1 }, { input_shape = { 1, 3, 3, 1 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { maximum.output, minimum.output,
    dot.output, cosine.output, cropped.output })
  assert_eq(table.concat(result[1]:totable()[1], ","), "3,4")
  assert_eq(table.concat(result[2]:totable()[1], ","), "1,2")
  assert_true(math.abs(result[3]:totable()[1][1] - 11) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1][1] -
    11 / (math.sqrt(17) * math.sqrt(13))) < 1e-6)
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1,1")
  session:close()
end)

test("builds global sum, identity, and scale layers", function()
  local graph = tf.Graph.new()
  local sequence = tf.constant(graph, { { { 1 }, { 2 } } }, "sum_seq",
    "float32")
  local image = tf.constant(graph, {
    { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
  }, "sum_image", "float32")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "sum_volume", "float32")
  local sum1 = tf.layers.global_sum_pool1d(graph, sequence)
  local sum2 = tf.layers.global_sum_pool2d(graph, image)
  local sum3 = tf.layers.global_sum_pool3d(graph, volume)
  local identity = tf.layers.identity(graph, sequence)
  local scaled = tf.layers.scale(graph, sequence, 2)
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum1.output, sum2.output, sum3.output,
    identity.output, scaled.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1")
  assert_true(math.abs(result[1]:totable()[1][1] - 3) < 1e-6)
  assert_eq(table.concat(result[2]:shape(), ","), "1,1")
  assert_true(math.abs(result[2]:totable()[1][1] - 10) < 1e-6)
  assert_eq(table.concat(result[3]:shape(), ","), "1,1")
  assert_true(math.abs(result[3]:totable()[1][1] - 8) < 1e-6)
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,1")
  assert_true(math.abs(result[5]:totable()[1][2][1] - 4) < 1e-6)
  session:close()
end)

test("builds 3-D spatial dropout", function()
  local graph = tf.Graph.new()
  local volume = tf.ones(graph, { 2, 2, 2, 2, 3 }, "drop_volume_3d",
    "float32")
  local layer = tf.layers.spatial_dropout3d(graph, volume, 0.5,
    { seed = { 9, 10 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { layer.output })[1]
  assert_eq(table.concat(result:shape(), ","), "2,2,2,2,3")
  session:close()
end)

test("builds depthwise, separable, and transposed 1-D convolutions", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2 }, "conv1d_x", "float32")
  local depthwise = tf.layers.depthwise_conv1d(graph, input, 1, 3,
    { in_channels = 2, use_bias = false })
  local separable = tf.layers.separable_conv1d(graph, input, 3, 3,
    { in_channels = 2, use_bias = false })
  local transposed = tf.layers.conv1d_transpose(graph, input, 2, 3,
    { in_channels = 2, input_shape = { 2, 2 }, stride = 2, use_bias = false })
  local session = tf.Session.new(graph)
  session:run({}, {}, { depthwise.initializers[1], separable.initializers[1],
    separable.initializers[2], transposed.initializers[1] })
  local result = session:run({}, { depthwise.output, separable.output,
    transposed.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,3")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,2")
  session:close()
end)

test("builds bias, scale, center, and normalization layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "norm_x",
    "float32")
  local bias = tf.layers.bias(graph, input, { channels = 2 })
  local scale = tf.layers.scale_parameter(graph, input, { channels = 2 })
  local center = tf.layers.center(graph, input)
  local rms = tf.layers.rms_normalization(graph, input, { affine = false })
  local image = tf.constant(graph,
    { { { { 1 }, { 3 } }, { { 2 }, { 4 } } } }, "instance_x", "float32")
  local instance = tf.layers.instance_normalization(graph, image)
  local session = tf.Session.new(graph)
  session:run({}, {}, { bias.initializers[1], scale.initializers[1] })
  local result = session:run({}, { bias.output, scale.output, center.output,
    rms.output, instance.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,1")
  assert_true(math.abs(result[3]:totable()[1][1] + 1) < 1e-6)
  session:close()
end)

test("builds group norm, LRN, softmax, and GELU layers", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 4 }, "group_x", "float32")
  local group = tf.layers.group_normalization(graph, input, { groups = 2 })
  local lrn = tf.layers.local_response_normalization(graph, input)
  local softmax = tf.layers.softmax(graph, input)
  local log_softmax = tf.layers.log_softmax(graph, input)
  local gelu = tf.layers.gelu(graph, input)
  local session = tf.Session.new(graph)
  local result = session:run({}, { group.output, lrn.output, softmax.output,
    log_softmax.output, gelu.output })
  for i = 1, #result do
    assert_eq(table.concat(result[i]:shape(), ","), "1,2,2,4")
  end
  session:close()
end)

test("builds regularization losses", function()
  local graph = tf.Graph.new()
  local weights = tf.constant(graph, { 1, -2 }, "reg_weights", "float32")
  local l2_weights = tf.constant(graph, { 3, 4 }, "reg_l2_weights", "float32")
  local l1 = tf.layers.l1_regularization(graph, weights)
  local l2 = tf.layers.l2_regularization(graph, l2_weights)
  local elastic = tf.layers.elastic_net(graph, l2_weights,
    { l1_ratio = 0.5 })
  local orthogonal = tf.layers.orthogonal_regularization(graph,
    tf.eye(graph, 2, "reg_identity", "float32"))
  local variation = tf.layers.total_variation(graph,
    tf.ones(graph, { 1, 2, 2, 1 }, "reg_image", "float32"))
  local session = tf.Session.new(graph)
  local values = session:run({}, { l1.loss, l2.loss, elastic.loss,
    orthogonal.loss, variation.loss })
  assert_true(math.abs(values[1]:totable() - 3) < 1e-6)
  assert_true(math.abs(values[2]:totable() - 12.5) < 1e-6)
  assert_true(math.abs(values[3]:totable() - 9.75) < 1e-6)
  assert_true(math.abs(values[4]:totable()) < 1e-6)
  assert_true(math.abs(values[5]:totable()) < 1e-6)
  session:close()
end)

test("builds activation layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { -1, 2 }, "activation_x", "float32")
  local relu = tf.layers.relu(graph, values)
  local relu6 = tf.layers.relu6(graph,
    tf.constant(graph, { 7 }, "relu6_x", "float32"))
  local leaky = tf.layers.leaky_relu(graph, values, { alpha = 0.1 })
  local elu = tf.layers.elu(graph, values)
  local selu = tf.layers.selu(graph, values)
  local session = tf.Session.new(graph)
  local result = session:run({}, { relu.output, relu6.output, leaky.output,
    elu.output, selu.output })
  assert_eq(table.concat(result[1]:totable(), ","), "0,2")
  assert_true(math.abs(result[2]:totable()[1] - 6) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] + 0.1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] + 0.63212055) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1] + 1.1113307) < 1e-5)
  session:close()
end)

test("builds modern activation layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "modern_x", "float32")
  local zero = tf.constant(graph, { 0 }, "modern_zero", "float32")
  local softplus = tf.layers.softplus(graph, zero)
  local swish = tf.layers.swish(graph, one)
  local mish = tf.layers.mish(graph, one)
  local hard_sigmoid = tf.layers.hard_sigmoid(graph, one)
  local hard_swish = tf.layers.hard_swish(graph, one)
  local session = tf.Session.new(graph)
  local values = session:run({}, { softplus.output, swish.output, mish.output,
    hard_sigmoid.output, hard_swish.output })
  assert_true(math.abs(values[1]:totable()[1] - math.log(2)) < 1e-6)
  assert_true(math.abs(values[2]:totable()[1] - 0.7310586) < 1e-5)
  assert_true(math.abs(values[3]:totable()[1] - 0.8650984) < 1e-5)
  assert_true(math.abs(values[4]:totable()[1] - 0.7) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1] - 0.7) < 1e-6)
  session:close()
end)

test("builds weight and spectral normalization", function()
  local graph = tf.Graph.new()
  local weight = tf.constant(graph, { { 3, 4 }, { 0, 5 } }, "wn_weight",
    "float32")
  local weight_norm = tf.layers.weight_normalization(graph, weight)
  local spectral = tf.layers.spectral_normalization(graph, weight)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight_norm.initializers[1],
    spectral.initializers[1], spectral.initializers[2] })
  local result = session:run({}, { weight_norm.output, spectral.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(tf.layers.batch_norm, tf.layers.batch_normalization)
  assert_eq(tf.layers.layer_norm, tf.layers.layer_normalization)
  assert_eq(tf.layers.group_norm, tf.layers.group_normalization)
  session:close()
end)

test("builds reduction layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, 2, 3 }, "reduce_x", "float32")
  local sum = tf.layers.reduce_sum(graph, input)
  local mean = tf.layers.reduce_mean(graph, input)
  local maximum = tf.layers.reduce_max(graph, input)
  local minimum = tf.layers.reduce_min(graph, input)
  local variance = tf.layers.reduce_variance(graph, input)
  local session = tf.Session.new(graph)
  local values = session:run({}, { sum.output, mean.output, maximum.output,
    minimum.output, variance.output })
  assert_true(math.abs(values[1]:totable() - 6) < 1e-6)
  assert_true(math.abs(values[2]:totable() - 2) < 1e-6)
  assert_true(math.abs(values[3]:totable() - 3) < 1e-6)
  assert_true(math.abs(values[4]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[5]:totable() - 2 / 3) < 1e-6)
  session:close()
end)

test("builds index, cumulative, and sort layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 3, 2 }, "select_x", "float32")
  local argmax = tf.layers.argmax(graph, values)
  local argmin = tf.layers.argmin(graph, values)
  local cumsum = tf.layers.cumsum(graph, values, { axis = 0 })
  local cumprod = tf.layers.cumprod(graph, values, { axis = 0 })
  local sorted = tf.layers.sort(graph, values)
  local session = tf.Session.new(graph)
  local result = session:run({}, { argmax.output, argmin.output,
    cumsum.output, cumprod.output, sorted.output })
  assert_eq(result[1]:totable(), 1)
  assert_eq(result[2]:totable(), 0)
  assert_eq(table.concat(result[3]:totable(), ","), "1,4,6")
  assert_eq(table.concat(result[4]:totable(), ","), "1,3,6")
  assert_eq(table.concat(result[5]:totable(), ","), "1,2,3")
  session:close()
end)

test("builds shape manipulation layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 3, 4 }, "shape_x", "float32")
  local expanded = tf.layers.expand_dims(graph, values, { axis = 0 })
  local squeezed = tf.layers.squeeze(graph, expanded.output, { axis = 0 })
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "shape_matrix",
    "float32")
  local transposed = tf.layers.transpose(graph, matrix, { perm = { 1, 0 } })
  local split = tf.layers.split(graph, values, { num_or_size_splits = 2,
    axis = 0 })
  local stacked = tf.layers.stack(graph, { values, values }, { axis = 0 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { expanded.output, squeezed.output,
    transposed.output, split.outputs[1], split.outputs[2], stacked.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4")
  assert_eq(table.concat(result[2]:shape(), ","), "4")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:totable(), ","), "1,2")
  assert_eq(table.concat(result[5]:totable(), ","), "3,4")
  assert_eq(table.concat(result[6]:shape(), ","), "2,4")
  session:close()
end)

test("builds tile, gather, one-hot, pad, and reverse layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2 }, "data_x", "float32")
  local tiled = tf.layers.tile(graph, values, { multiples = { 2 } })
  local source = tf.constant(graph, { 10, 20, 30 }, "gather_x", "float32")
  local gathered = tf.layers.gather(graph, source,
    tf.constant(graph, { 2, 0 }, "gather_indices", "int32"))
  local one_hot = tf.layers.one_hot(graph,
    tf.constant(graph, { 0, 2 }, "one_hot_indices", "int32"), { depth = 3 })
  local padded = tf.layers.pad(graph,
    tf.constant(graph, { { 1, 2 } }, "pad_x", "float32"),
    { paddings = { { 0, 0 }, { 1, 1 } } })
  local reversed = tf.layers.reverse(graph, source, { axes = { 0 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { tiled.output, gathered.output,
    one_hot.output, padded.output, reversed.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2,1,2")
  assert_eq(table.concat(result[2]:totable(), ","), "30,10")
  assert_eq(table.concat(result[3]:shape(), ","), "2,3")
  assert_eq(table.concat(result[4]:totable()[1], ","), "0,1,2,0")
  assert_eq(table.concat(result[5]:totable(), ","), "30,20,10")
  session:close()
end)

test("builds constant and sequence generator layers", function()
  local graph = tf.Graph.new()
  local range = tf.layers.range(graph, { limit = 3 })
  local linspace = tf.layers.linspace(graph, { stop = 1, num = 3 })
  local eye = tf.layers.eye(graph, { size = 2 })
  local fill = tf.layers.fill(graph, { dims = { 2 }, value = 7 })
  local zeros = tf.layers.zeros_like(graph,
    tf.constant(graph, { 1, 2 }, "generator_x", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { range.output, linspace.output, eye.output,
    fill.output, zeros.output })
  assert_eq(table.concat(result[1]:totable(), ","), "0,1,2")
  assert_true(math.abs(result[2]:totable()[2] - 0.5) < 1e-6)
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:totable(), ","), "7,7")
  assert_eq(table.concat(result[5]:totable(), ","), "0,0")
  session:close()
end)

test("builds selection and comparison layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 3 }, "selection_x", "float32")
  local ones = tf.layers.ones_like(graph, values)
  local masked = tf.layers.boolean_mask(graph, values,
    tf.constant(graph, { true, false, true }, "selection_mask", "bool"))
  local selected = tf.layers.where(graph,
    tf.constant(graph, { true, false }, "selection_condition", "bool"),
    tf.constant(graph, { 1, 2 }, "selection_a", "float32"),
    tf.constant(graph, { 3, 4 }, "selection_b", "float32"))
  local unique = tf.layers.unique(graph,
    tf.constant(graph, { 1, 2, 1 }, "selection_unique", "int32"))
  local top = tf.layers.in_top_k(graph,
    tf.constant(graph, { { 0.1, 0.9 } }, "selection_logits", "float32"),
    tf.constant(graph, { 1 }, "selection_targets", "int32"), 1)
  local session = tf.Session.new(graph)
  local result = session:run({}, { ones.output, masked.output, selected.output,
    unique.outputs[1], unique.outputs[2], top.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,1,1")
  assert_eq(table.concat(result[2]:totable(), ","), "1,3")
  assert_eq(table.concat(result[3]:totable(), ","), "1,4")
  assert_eq(table.concat(result[4]:totable(), ","), "1,2")
  assert_eq(table.concat(result[5]:totable(), ","), "0,1,0")
  assert_eq(result[6]:totable()[1], true)
  session:close()
end)

test("builds sequence mask and image geometry layers", function()
  local graph = tf.Graph.new()
  local mask = tf.layers.sequence_mask(graph,
    tf.constant(graph, { 2 }, "mask_lengths", "int32"), { maxlen = 3 })
  local image = tf.ones(graph, { 1, 1, 1, 1 }, "geometry_image", "float32")
  local padded = tf.layers.pad_to_bounding_box(graph, image, { top = 0,
    left = 0, target_height = 2, target_width = 2 })
  local cropped = tf.layers.crop_to_bounding_box(graph,
    tf.ones(graph, { 1, 2, 2, 1 }, "geometry_crop", "float32"), {
      offset_height = 0, offset_width = 0, target_height = 1, target_width = 1,
    })
  local bilinear = tf.layers.resize_bilinear(graph,
    tf.ones(graph, { 1, 2, 2, 1 }, "geometry_resize", "float32"),
    { size = { 4, 4 } })
  local nearest = tf.layers.resize_nearest_neighbor(graph,
    tf.ones(graph, { 1, 2, 2, 1 }, "geometry_nearest", "float32"),
    { size = { 4, 4 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { mask.output, padded.output, cropped.output,
    bilinear.output, nearest.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,3")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,4,4,1")
  session:close()
end)

test("builds image augmentation layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "augment_x", "float32")
  local crop = tf.layers.random_crop(graph,
    tf.ones(graph, { 4, 4, 1 }, "augment_crop", "float32"),
    { height = 2, width = 2, seed = 1 })
  local flip_left = tf.layers.random_flip_left_right(graph, image,
    { seed = 3 })
  local flip_up = tf.layers.random_flip_up_down(graph, image,
    { seed = 5 })
  local brightness = tf.layers.adjust_brightness(graph, image, { delta = 0.5 })
  local contrast = tf.layers.adjust_contrast(graph, image, { factor = 1.5 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { crop.output, flip_left.output,
    flip_up.output, brightness.output, contrast.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,4,4,1")
  session:close()
end)

test("builds image color layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 3 }, "color_x", "float32")
  local hue = tf.layers.random_hue(graph, image, { seed = 1 })
  local saturation = tf.layers.random_saturation(graph, image, { seed = 2 })
  local jpeg = tf.layers.random_jpeg_quality(graph,
    tf.ones(graph, { 4, 4, 3 }, "color_jpeg_x", "uint8"),
    { min_jpeg_quality = 70, max_jpeg_quality = 90, seed = 3 })
  local gray = tf.layers.rgb_to_grayscale(graph, image)
  local rgb = tf.layers.grayscale_to_rgb(graph,
    tf.ones(graph, { 1, 4, 4, 1 }, "color_gray_x", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { hue.output, saturation.output,
    jpeg.output, gray.output, rgb.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,3")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4,3")
  assert_eq(table.concat(result[3]:shape(), ","), "4,4,3")
  assert_eq(table.concat(result[4]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,4,4,3")
  session:close()
end)

test("builds image adjustment and resize filter layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 3 }, "adjust_x", "float32")
  local gamma = tf.layers.adjust_gamma(graph, image, { gamma = 0.5 })
  local hue = tf.layers.adjust_hue(graph, image, { delta = 0.1 })
  local saturation = tf.layers.adjust_saturation(graph, image, { factor = 1.5 })
  local bicubic = tf.layers.resize_bicubic(graph, image, { size = { 2, 2 } })
  local area = tf.layers.resize_area(graph, image, { size = { 2, 2 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { gamma.output, hue.output,
    saturation.output, bicubic.output, area.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,3")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4,3")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,4,3")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,3")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,3")
  session:close()
end)

test("builds detection and crop layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "detect_image", "float32")
  local cropped = tf.layers.crop_and_resize(graph, image, {
    boxes = tf.constant(graph, { { 0, 0, 1, 1 } }, "detect_boxes", "float32"),
    box_ind = tf.constant(graph, { 0 }, "detect_indices", "int32"),
    crop_size = { 2, 2 },
  })
  local boxes = tf.constant(graph,
    { { 0, 0, 1, 1 }, { 0, 0, 0.9, 0.9 }, { 0.5, 0.5, 1, 1 } },
    "detect_nms_boxes", "float32")
  local scores = tf.constant(graph, { 0.9, 0.8, 0.7 }, "detect_scores",
    "float32")
  local nms = tf.layers.non_max_suppression(graph, boxes, scores, {
    max_output_size = 2,
  })
  local padded = tf.layers.non_max_suppression_padded(graph, boxes, scores, {
    max_output_size = 2,
  })
  local with_scores = tf.layers.non_max_suppression_with_scores(graph, boxes,
    scores, { max_output_size = 2 })
  local combined = tf.layers.combined_non_max_suppression(graph,
    tf.reshape(graph, boxes, { 1, 3, 1, 4 }, "detect_batch_boxes", "float32"),
    tf.reshape(graph, scores, { 1, 3, 1 }, "detect_batch_scores", "float32"),
    { max_output_size_per_class = 2, max_total_size = 2 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { cropped.output, nms.outputs[1],
    padded.outputs[1], with_scores.outputs[1], combined.outputs[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "2")
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,4")
  session:close()
end)

test("builds normalization and clipping layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 3, 4 }, "clip_x", "float32")
  local normalized = tf.layers.l2_normalize(graph, values)
  local clipped = tf.layers.clip_by_value(graph, values, { minimum = 0,
    maximum = 3.5 })
  local by_norm = tf.layers.clip_by_norm(graph, values, { clip_norm = 2 })
  local global = tf.layers.clip_by_global_norm(graph, { values, values },
    { clip_norm = 2 })
  local by_average = tf.layers.clip_by_average_norm(graph, values,
    { clip_norm = 2 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { normalized.output, clipped.output,
    by_norm.output, global.outputs[1], by_average.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:totable(), ","), "3,3.5")
  assert_true(math.abs(result[3]:totable()[1] - 1.2) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1] - 3 * 2 / math.sqrt(50)) < 1e-5)
  assert_eq(table.concat(result[5]:shape(), ","), "2")
  session:close()
end)

test("builds advanced indexing layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 10, 20, 30, 40 }, "index_x",
    "float32")
  local slice = tf.layers.slice(graph, values, { begin = { 1 }, size = { 2 } })
  local strided = tf.layers.strided_slice(graph, values, { begin = { 0 },
    ["end"] = { 4 }, strides = { 2 } })
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "index_matrix",
    "float32")
  local gathered = tf.layers.gather_nd(graph, matrix,
    tf.constant(graph, { { 0, 1 } }, "index_gather", "int32"))
  local scattered = tf.layers.scatter_nd(graph,
    tf.constant(graph, { { 0 } }, "index_scatter", "int32"),
    tf.constant(graph, { 5 }, "index_updates", "float32"), { shape = { 3 } })
  local updated = tf.layers.tensor_scatter_nd_update(graph,
    tf.constant(graph, { 1, 2, 3 }, "index_base", "float32"),
    tf.constant(graph, { { 1 } }, "index_update", "int32"),
    tf.constant(graph, { 9 }, "index_values", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { slice.output, strided.output,
    gathered.output, scattered.output, updated.output })
  assert_eq(table.concat(result[1]:totable(), ","), "20,30")
  assert_eq(table.concat(result[2]:totable(), ","), "10,30")
  assert_eq(result[3]:totable()[1], 2)
  assert_eq(table.concat(result[4]:totable(), ","), "5,0,0")
  assert_eq(table.concat(result[5]:totable(), ","), "1,9,3")
  session:close()
end)

test("builds tensor layout layers", function()
  local graph = tf.Graph.new()
  local depth = tf.layers.depth_to_space(graph,
    tf.ones(graph, { 1, 2, 2, 4 }, "layout_depth", "float32"),
    { block_size = 2 })
  local space = tf.layers.space_to_depth(graph,
    tf.ones(graph, { 1, 4, 4, 1 }, "layout_space", "float32"),
    { block_size = 2 })
  local batch_to_space = tf.layers.batch_to_space(graph,
    tf.ones(graph, { 4, 2, 2, 1 }, "layout_batch", "float32"),
    { block_shape = { 2, 2 } })
  local space_to_batch = tf.layers.space_to_batch(graph,
    tf.ones(graph, { 1, 4, 4, 1 }, "layout_space_batch", "float32"),
    { block_shape = { 2, 2 } })
  local patches = tf.layers.extract_image_patches(graph,
    tf.ones(graph, { 1, 4, 4, 1 }, "layout_patches", "float32"),
    { ksizes = { 1, 2, 2, 1 }, strides = { 1, 2, 2, 1 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { depth.output, space.output,
    batch_to_space.output, space_to_batch.output, patches.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,4")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[4]:shape(), ","), "4,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,4")
  session:close()
end)

test("builds spectral and audio layers", function()
  local graph = tf.Graph.new()
  local signal = tf.ones(graph, { 4 }, "audio_signal", "float32")
  local rfft = tf.layers.rfft(graph, signal, { fft_length = { 4 } })
  local rfft2d = tf.layers.rfft2d(graph,
    tf.ones(graph, { 2, 2 }, "audio_signal2d", "float32"),
    { fft_length = { 2, 2 } })
  local shifted = tf.layers.fftshift(graph, signal, { axes = { 0 } })
  local spectrogram = tf.ones(graph, { 1, 4, 8 }, "audio_spectrogram",
    "float32")
  local mfcc = tf.layers.mfccs(graph, spectrogram, { num_mel_bins = 4,
    num_mfccs = 2, sample_rate = 8000, upper_edge_hertz = 4000 })
  local log_mel = tf.layers.log_mel_spectrogram(graph, spectrogram,
    { num_mel_bins = 4, sample_rate = 8000, upper_edge_hertz = 4000 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { rfft.output, rfft2d.output, shifted.output,
    mfcc.output, log_mel.output })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:shape(), ","), "4")
  assert_eq(table.concat(result[4]:shape(), ","), "4,2")
  assert_eq(table.concat(result[5]:shape(), ","), "4,4")
  session:close()
end)

test("builds audio processing layers", function()
  local graph = tf.Graph.new()
  local spectrogram = tf.layers.audio_spectrogram(graph,
    tf.ones(graph, { 1, 16 }, "signal_audio", "float32"))
  local mel = tf.layers.linear_to_mel_weight_matrix(graph, {
    num_mel_bins = 4, num_spectrogram_bins = 5, sample_rate = 8000,
    upper_edge_hertz = 4000,
  })
  local mfcc = tf.layers.mfccs_from_log_mel_spectrograms(graph,
    tf.ones(graph, { 1, 4, 5 }, "signal_log_mel", "float32"),
    { num_mfccs = 2 })
  local wav = tf.layers.encode_wav(graph,
    tf.ones(graph, { 1, 100 }, "signal_wav", "float32"),
    { sample_rate = 8000 })
  local decoded = tf.layers.decode_wav(graph, wav.output)
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrogram.output, mel.output,
    mfcc.output, wav.output, decoded.outputs[1] })
  assert_eq(#result[1]:shape(), 3)
  assert_eq(table.concat(result[2]:shape(), ","), "5,4")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,2")
  assert_eq(#result[4]:shape(), 0)
  assert_eq(#result[5]:shape(), 2)
  session:close()
end)

test("builds complex FFT layers", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 2 }, "fft_real", "float32")
  local imaginary = tf.constant(graph, { 0, 0 }, "fft_imag", "float32")
  local complex = tf.complex_tensor(graph, real, imaginary, "fft_complex")
  local fft = tf.layers.fft(graph, complex)
  local ifft = tf.layers.ifft(graph, complex)
  local matrix = tf.complex_tensor(graph,
    tf.ones(graph, { 2, 2 }, "fft_real2d", "float32"),
    tf.zeros(graph, { 2, 2 }, "fft_imag2d", "float32"), "fft_complex2d")
  local fft2d = tf.layers.fft2d(graph, matrix)
  local ifft2d = tf.layers.ifft2d(graph, matrix)
  local volume = tf.complex_tensor(graph,
    tf.ones(graph, { 2, 2, 2 }, "fft_real3d", "float32"),
    tf.zeros(graph, { 2, 2, 2 }, "fft_imag3d", "float32"), "fft_complex3d")
  local fft3d = tf.layers.fft3d(graph, volume)
  local session = tf.Session.new(graph)
  local result = session:run({}, { fft.output, ifft.output, fft2d.output,
    ifft2d.output, fft3d.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2")
  assert_eq(table.concat(result[5]:shape(), ","), "2,2,2")
  session:close()
end)

test("builds inverse spectral layers", function()
  local graph = tf.Graph.new()
  local volume = tf.complex_tensor(graph,
    tf.ones(graph, { 2, 2, 2 }, "ispec_real3d", "float32"),
    tf.zeros(graph, { 2, 2, 2 }, "ispec_imag3d", "float32"), "ispec_3d")
  local ifft3d = tf.layers.ifft3d(graph, volume)
  local vector = tf.complex_tensor(graph,
    tf.ones(graph, { 3 }, "ispec_real", "float32"),
    tf.zeros(graph, { 3 }, "ispec_imag", "float32"), "ispec_vec")
  local irfft = tf.layers.irfft(graph, vector, { fft_length = { 4 } })
  local matrix = tf.complex_tensor(graph,
    tf.ones(graph, { 2, 2 }, "ispec_real2d", "float32"),
    tf.zeros(graph, { 2, 2 }, "ispec_imag2d", "float32"), "ispec_2d")
  local irfft2d = tf.layers.irfft2d(graph, matrix, { fft_length = { 2, 2 } })
  local shifted = tf.layers.ifftshift(graph, vector, { axes = { 0 } })
  local angle = tf.layers.angle(graph, vector)
  local session = tf.Session.new(graph)
  local result = session:run({}, { ifft3d.output, irfft.output,
    irfft2d.output, shifted.output, angle.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "4")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "3")
  assert_eq(table.concat(result[5]:shape(), ","), "3")
  session:close()
end)

test("builds special math layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "special_one", "float32")
  local zero = tf.constant(graph, { 0 }, "special_zero", "float32")
  local half = tf.constant(graph, { 0.5 }, "special_half", "float32")
  local beta = tf.layers.lbeta(graph, one, one)
  local gamma = tf.layers.lgamma(graph, one)
  local digamma = tf.layers.digamma(graph, one)
  local erfinv = tf.layers.erfinv(graph, zero)
  local ndtri = tf.layers.ndtri(graph, half)
  local session = tf.Session.new(graph)
  local values = session:run({}, { beta.output, gamma.output,
    digamma.output, erfinv.output, ndtri.output })
  assert_true(math.abs(values[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[3]:totable()[1] + 0.57721566) < 1e-5)
  assert_true(math.abs(values[4]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1]) < 1e-6)
  session:close()
end)

test("builds binary special math layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "special_binary_one", "float32")
  local two = tf.constant(graph, { 2 }, "special_binary_two", "float32")
  local half = tf.constant(graph, { 0.5 }, "special_binary_half", "float32")
  local zeta = tf.layers.zeta(graph, two, one)
  local igamma = tf.layers.igamma(graph, one, one)
  local igammac = tf.layers.igammac(graph, one, one)
  local polygamma = tf.layers.polygamma(graph,
    tf.constant(graph, { 0 }, "special_binary_order", "float32"), one)
  local betainc = tf.layers.betainc(graph, one, one, half)
  local session = tf.Session.new(graph)
  local values = session:run({}, { zeta.output, igamma.output,
    igammac.output, polygamma.output, betainc.output })
  assert_true(math.abs(values[1]:totable()[1] - math.pi ^ 2 / 6) < 1e-5)
  assert_true(math.abs(values[2]:totable()[1] - (1 - math.exp(-1))) < 1e-5)
  assert_true(math.abs(values[3]:totable()[1] - math.exp(-1)) < 1e-5)
  assert_true(math.abs(values[4]:totable()[1] + 0.57721566) < 1e-5)
  assert_true(math.abs(values[5]:totable()[1] - 0.5) < 1e-5)
  session:close()
end)

test("builds Bessel math layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "bessel_one", "float32")
  local zero = tf.constant(graph, { 0 }, "bessel_zero", "float32")
  local i0 = tf.layers.bessel_i0(graph, zero)
  local i1 = tf.layers.bessel_i1(graph, zero)
  local j0 = tf.layers.bessel_j0(graph, zero)
  local j1 = tf.layers.bessel_j1(graph, zero)
  local y0 = tf.layers.bessel_y0(graph, one)
  local session = tf.Session.new(graph)
  local values = session:run({}, { i0.output, i1.output, j0.output,
    j1.output, y0.output })
  assert_true(math.abs(values[1]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(values[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[3]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(values[4]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1] - 0.08825696) < 1e-5)
  session:close()
end)

test("builds additional Bessel layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "bessel_extra_one", "float32")
  local y1 = tf.layers.bessel_y1(graph, one)
  local k0 = tf.layers.bessel_k0(graph, one)
  local k1 = tf.layers.bessel_k1(graph, one)
  local i0e = tf.layers.bessel_i0e(graph, one)
  local i1e = tf.layers.bessel_i1e(graph, one)
  local session = tf.Session.new(graph)
  local values = session:run({}, { y1.output, k0.output, k1.output,
    i0e.output, i1e.output })
  assert_true(math.abs(values[1]:totable()[1] + 0.7812128) < 1e-5)
  assert_true(math.abs(values[2]:totable()[1] - 0.4210244) < 1e-5)
  assert_true(math.abs(values[3]:totable()[1] - 0.6019072) < 1e-5)
  assert_true(math.abs(values[4]:totable()[1] - 0.4657596) < 1e-5)
  assert_true(math.abs(values[5]:totable()[1] - 0.2079104) < 1e-5)
  session:close()
end)

test("builds common activation math layers", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "activation_math_zero", "float32")
  local one = tf.constant(graph, { 1 }, "activation_math_one", "float32")
  local sigmoid = tf.layers.sigmoid(graph, zero)
  local tanh = tf.layers.tanh(graph, zero)
  local softsign = tf.layers.softsign(graph, one)
  local erf = tf.layers.erf(graph, zero)
  local erfc = tf.layers.erfc(graph, zero)
  local session = tf.Session.new(graph)
  local values = session:run({}, { sigmoid.output, tanh.output,
    softsign.output, erf.output, erfc.output })
  assert_true(math.abs(values[1]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(values[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[3]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(values[4]:totable()[1]) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds cast and tensor inspection layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2 }, "inspect_x", "float32")
  local cast = tf.layers.cast(graph, values, { dtype = "int32" })
  local stopped = tf.layers.stop_gradient(graph, values)
  local nan = tf.layers.is_nan(graph,
    tf.constant(graph, { 0 / 0 }, "inspect_nan", "float32"))
  local inf = tf.layers.is_inf(graph,
    tf.constant(graph, { 1 / 0 }, "inspect_inf", "float32"))
  local finite = tf.layers.is_finite(graph, values)
  local session = tf.Session.new(graph)
  local result = session:run({}, { cast.output, stopped.output, nan.output,
    inf.output, finite.output })
  assert_eq(result[1]:dtype(), "int32")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2")
  assert_eq(result[3]:totable()[1], true)
  assert_eq(result[4]:totable()[1], true)
  assert_eq(result[5]:totable()[1], true)
  session:close()
end)

test("builds comparison and logical layers", function()
  local graph = tf.Graph.new()
  local left = tf.constant(graph, { 1, 2 }, "compare_left", "float32")
  local right = tf.constant(graph, { 1, 3 }, "compare_right", "float32")
  local equal = tf.layers.equal(graph, left, right)
  local not_equal = tf.layers.not_equal(graph, left, right)
  local greater = tf.layers.greater(graph, left, right)
  local less = tf.layers.less(graph, left, right)
  local logical = tf.layers.logical_and(graph,
    tf.constant(graph, { true, true }, "compare_a", "bool"),
    tf.constant(graph, { false, true }, "compare_b", "bool"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { equal.output, not_equal.output,
    greater.output, less.output, logical.output })
  assert_eq(result[1]:totable()[1], true)
  assert_eq(result[1]:totable()[2], false)
  assert_eq(result[2]:totable()[1], false)
  assert_eq(result[3]:totable()[2], false)
  assert_eq(result[4]:totable()[2], true)
  assert_eq(result[5]:totable()[1], false)
  session:close()
end)

test("builds equality and logical combinator layers", function()
  local graph = tf.Graph.new()
  local two = tf.constant(graph, { 2 }, "logic_two", "float32")
  local three = tf.constant(graph, { 3 }, "logic_three", "float32")
  local greater_equal = tf.layers.greater_equal(graph, two, three)
  local less_equal = tf.layers.less_equal(graph, two, three)
  local a = tf.constant(graph, { true }, "logic_a", "bool")
  local b = tf.constant(graph, { false }, "logic_b", "bool")
  local logical_or = tf.layers.logical_or(graph, a, b)
  local logical_not = tf.layers.logical_not(graph, b)
  local logical_xor = tf.layers.logical_xor(graph, a, b)
  local session = tf.Session.new(graph)
  local result = session:run({}, { greater_equal.output, less_equal.output,
    logical_or.output, logical_not.output, logical_xor.output })
  assert_eq(result[1]:totable()[1], false)
  assert_eq(result[2]:totable()[1], true)
  assert_eq(result[3]:totable()[1], true)
  assert_eq(result[4]:totable()[1], true)
  assert_eq(result[5]:totable()[1], true)
  session:close()
end)

test("builds arithmetic layer wrappers", function()
  local graph = tf.Graph.new()
  local seven = tf.constant(graph, { 7 }, "arith_seven", "float32")
  local two = tf.constant(graph, { 2 }, "arith_two", "float32")
  local divide = tf.layers.divide(graph, seven, two)
  local floor_divide = tf.layers.floor_divide(graph, seven, two)
  local mod = tf.layers.mod(graph, seven, two)
  local pow = tf.layers.pow(graph, two, seven)
  local negative = tf.layers.negative(graph, seven)
  local session = tf.Session.new(graph)
  local result = session:run({}, { divide.output, floor_divide.output,
    mod.output, pow.output, negative.output })
  assert_true(math.abs(result[1]:totable()[1] - 3.5) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 128) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] + 7) < 1e-6)
  session:close()
end)

test("builds elementwise math layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "math_one", "float32")
  local four = tf.constant(graph, { 4 }, "math_four", "float32")
  local negative = tf.constant(graph, { -2 }, "math_negative", "float32")
  local exp = tf.layers.exp(graph, one)
  local log = tf.layers.log(graph, one)
  local sqrt = tf.layers.sqrt(graph, four)
  local abs = tf.layers.abs(graph, negative)
  local sign = tf.layers.sign(graph, negative)
  local session = tf.Session.new(graph)
  local result = session:run({}, { exp.output, log.output, sqrt.output,
    abs.output, sign.output })
  assert_true(math.abs(result[1]:totable()[1] - math.exp(1)) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] + 1) < 1e-6)
  session:close()
end)

test("builds trigonometric and rounding layers", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "trig_zero", "float32")
  local half = tf.constant(graph, { 0.5 }, "trig_half", "float32")
  local value = tf.constant(graph, { 1.7 }, "trig_value", "float32")
  local sin = tf.layers.sin(graph, zero)
  local cos = tf.layers.cos(graph, zero)
  local tan = tf.layers.tan(graph, zero)
  local floor = tf.layers.floor(graph, value)
  local ceil = tf.layers.ceil(graph, half)
  local session = tf.Session.new(graph)
  local result = session:run({}, { sin.output, cos.output, tan.output,
    floor.output, ceil.output })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds elementary unary math layers", function()
  local graph = tf.Graph.new()
  local four = tf.constant(graph, { 4 }, "unary_four", "float32")
  local half = tf.constant(graph, { 0.5 }, "unary_half", "float32")
  local near_zero = tf.constant(graph, { 0.1 }, "unary_near_zero", "float32")
  local round = tf.layers.round(graph, tf.constant(graph, { 1.6 },
    "unary_round", "float32"))
  local rsqrt = tf.layers.rsqrt(graph, four)
  local reciprocal = tf.layers.reciprocal(graph, four)
  local square = tf.layers.square(graph, half)
  local log1p = tf.layers.log1p(graph, near_zero)
  local session = tf.Session.new(graph)
  local result = session:run({}, { round.output, rsqrt.output,
    reciprocal.output, square.output, log1p.output })
  assert_true(math.abs(result[1]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 0.25) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 0.25) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - math.log(1.1)) < 1e-5)
  session:close()
end)

test("builds inverse trig and hyperbolic layers", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "invtrig_zero", "float32")
  local one = tf.constant(graph, { 1 }, "invtrig_one", "float32")
  local acos = tf.layers.acos(graph, one)
  local asin = tf.layers.asin(graph, zero)
  local atan = tf.layers.atan(graph, zero)
  local sinh = tf.layers.sinh(graph, zero)
  local cosh = tf.layers.cosh(graph, zero)
  local session = tf.Session.new(graph)
  local result = session:run({}, { acos.output, asin.output, atan.output,
    sinh.output, cosh.output })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds inverse hyperbolic and shape layers", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "hyper_zero", "float32")
  local one = tf.constant(graph, { 1 }, "hyper_one", "float32")
  local asinh = tf.layers.asinh(graph, zero)
  local acosh = tf.layers.acosh(graph, one)
  local atanh = tf.layers.atanh(graph, zero)
  local expm1 = tf.layers.expm1(graph, zero)
  local shape = tf.layers.shape(graph,
    tf.ones(graph, { 2, 3 }, "hyper_matrix", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { asinh.output, acosh.output, atanh.output,
    expm1.output, shape.output })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1]) < 1e-6)
  assert_eq(table.concat(result[5]:totable(), ","), "2,3")
  session:close()
end)

test("builds rank and size layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.ones(graph, { 2, 3 }, "rank_matrix", "float32")
  local rank = tf.layers.rank(graph, matrix)
  local size = tf.layers.size(graph, matrix)
  local ensured = tf.ensure_shape(graph, matrix, { 2, 3 }, "rank_ensured")
  local session = tf.Session.new(graph)
  local result = session:run({}, { rank.output, size.output, ensured })
  assert_eq(result[1]:totable(), 2)
  assert_eq(result[2]:totable(), 6)
  assert_eq(table.concat(result[3]:shape(), ","), "2,3")
  session:close()
end)

test("builds bitwise layers", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 6 }, "bit_layer_a", "int32")
  local b = tf.constant(graph, { 3 }, "bit_layer_b", "int32")
  local and_op = tf.layers.bitwise_and(graph, a, b)
  local or_op = tf.layers.bitwise_or(graph, a, b)
  local xor_op = tf.layers.bitwise_xor(graph, a, b)
  local shift = tf.layers.left_shift(graph, tf.constant(graph, { 1 },
    "bit_layer_one", "int32"), b)
  local invert = tf.layers.invert(graph, tf.constant(graph, { 0 },
    "bit_layer_zero", "int32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { and_op.output, or_op.output,
    xor_op.output, shift.output, invert.output })
  assert_eq(result[1]:totable()[1], 2)
  assert_eq(result[2]:totable()[1], 7)
  assert_eq(result[3]:totable()[1], 5)
  assert_eq(result[4]:totable()[1], 8)
  assert_eq(result[5]:totable()[1], -1)
  session:close()
end)

test("builds right shift layer", function()
  local graph = tf.Graph.new()
  local shift = tf.layers.right_shift(graph,
    tf.constant(graph, { 8 }, "rshift_value", "int32"),
    tf.constant(graph, { 1 }, "rshift_amount", "int32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { shift.output })
  assert_eq(result[1]:totable()[1], 4)
  session:close()
end)

test("builds scaled Bessel K layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "bessel_k_one", "float32")
  local k0e = tf.layers.bessel_k0e(graph, one)
  local k1e = tf.layers.bessel_k1e(graph, one)
  local session = tf.Session.new(graph)
  local result = session:run({}, { k0e.output, k1e.output })
  assert_true(math.abs(result[1]:totable()[1] - 1.1444631) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 1.6361531) < 1e-5)
  session:close()
end)

test("builds string layer wrappers", function()
  local graph = tf.Graph.new()
  local text = tf.constant(graph, { "abcdef" }, "string_x", "string")
  local length = tf.layers.string_length(graph, text)
  local sub = tf.layers.substr(graph, text, { pos = 1, len = 3 })
  local joined = tf.layers.string_join(graph, {
    inputs = { tf.constant(graph, { "a" }, "string_a", "string"),
      tf.constant(graph, { "b" }, "string_b", "string") },
    separator = "-",
  })
  local replaced = tf.layers.regex_replace(graph, text,
    { pattern = "b", rewrite = "X" })
  local formatted = tf.layers.as_string(graph,
    tf.constant(graph, { 1 }, "string_number", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { length.output, sub.output, joined.output,
    replaced.output, formatted.output })
  assert_eq(result[1]:totable()[1], 6)
  assert_eq(result[2]:totable()[1], "bcd")
  assert_eq(result[3]:totable()[1], "a-b")
  assert_eq(result[4]:totable()[1], "aXcdef")
  assert_eq(result[5]:totable()[1], "1.000000")
  session:close()
end)

test("builds additional string layers", function()
  local graph = tf.Graph.new()
  local lower = tf.layers.string_lower(graph,
    tf.constant(graph, { "ABC" }, "string_upper_in", "string"))
  local upper = tf.layers.string_upper(graph,
    tf.constant(graph, { "abc" }, "string_lower_in", "string"))
  local stripped = tf.layers.string_strip(graph,
    tf.constant(graph, { " abc " }, "string_strip_in", "string"))
  local joined = tf.layers.reduce_join(graph,
    tf.constant(graph, { "a", "b" }, "string_join_in", "string"),
    { axis = 0, separator = "-" })
  local ngrams = tf.layers.ngrams(graph,
    tf.constant(graph, { "a", "b", "c" }, "string_ngrams_in", "string"),
    { data_splits = { 0, 3 }, ngram_widths = { 2 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { lower.output, upper.output,
    stripped.output, joined.output, ngrams.outputs[1] })
  assert_eq(result[1]:totable()[1], "abc")
  assert_eq(result[2]:totable()[1], "ABC")
  assert_eq(result[3]:totable()[1], "abc")
  assert_eq(result[4]:totable(), "a-b")
  assert_eq(table.concat(result[5]:totable(), ","), "a b,b c")
  session:close()
end)

test("builds string conversion and Unicode layers", function()
  local graph = tf.Graph.new()
  local formatted = tf.layers.string_format(graph, {
    template = "%d", inputs = { tf.constant(graph, { 7 }, "strfmt_x",
      "int32") },
  })
  local number = tf.layers.string_to_number(graph,
    tf.constant(graph, { "42" }, "strnum_x", "string"), { out_dtype = "int32" })
  local hashed = tf.layers.string_to_hash_bucket_fast(graph,
    tf.constant(graph, { "value" }, "strhash_x", "string"),
    { num_buckets = 10 })
  local encoded = tf.layers.unicode_encode(graph,
    tf.constant(graph, { 97, 98 }, "unicode_values", "int32"),
    { splits = tf.constant(graph, { 0, 2 }, "unicode_splits", "int32") })
  local decoded = tf.layers.unicode_decode(graph,
    tf.constant(graph, { "ab" }, "unicode_text", "string"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { formatted.output, number.output,
    hashed.output, encoded.output, decoded.outputs[2] })
  assert_eq(result[1]:totable(), "[7]")
  assert_eq(result[2]:totable()[1], 42)
  assert_eq(result[3]:dtype(), "int64")
  assert_eq(result[4]:totable()[1], "ab")
  assert_eq(table.concat(result[5]:totable(), ","), "97,98")
  session:close()
end)

test("builds Unicode, regex, and hash layers", function()
  local graph = tf.Graph.new()
  local text = tf.constant(graph, { "ab" }, "unicode_layer_text", "string")
  local script = tf.layers.unicode_script(graph,
    tf.constant(graph, { 97, 98 }, "unicode_layer_codes", "int32"))
  local offsets = tf.layers.unicode_decode_with_offsets(graph, text)
  local joined = tf.layers.unsorted_segment_join(graph,
    tf.constant(graph, { "a", "b", "c" }, "unicode_layer_join", "string"),
    tf.constant(graph, { 0, 1, 0 }, "unicode_layer_ids", "int32"),
    { num_segments = 2, separator = "-" })
  local matched = tf.layers.regex_full_match(graph, text, { pattern = "a." })
  local hashed = tf.layers.string_to_hash_bucket_strong(graph, text,
    { num_buckets = 10, key = { 1, 2 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { script.output, offsets.outputs[2],
    joined.output, matched.output, hashed.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:totable(), ","), "97,98")
  assert_eq(table.concat(result[3]:totable(), ","), "a-c,b")
  assert_eq(result[4]:totable()[1], true)
  assert_eq(result[5]:dtype(), "int64")
  session:close()
end)

test("builds stable math binary layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "stable_one", "float32")
  local two = tf.constant(graph, { 2 }, "stable_two", "float32")
  local zero = tf.constant(graph, { 0 }, "stable_zero", "float32")
  local xlogy = tf.layers.xlogy(graph, one, one)
  local xdivy = tf.layers.xdivy(graph, one, two)
  local xlog1py = tf.layers.xlog1py(graph, one, zero)
  local next_after = tf.layers.next_after(graph, one, two)
  local divide_no_nan = tf.layers.divide_no_nan(graph, one, zero)
  local session = tf.Session.new(graph)
  local result = session:run({}, { xlogy.output, xdivy.output,
    xlog1py.output, next_after.output, divide_no_nan.output })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-6)
  assert_true(result[4]:totable()[1] > 1)
  assert_true(math.abs(result[5]:totable()[1]) < 1e-6)
  session:close()
end)

test("builds linear algebra layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "linalg_matrix",
    "float32")
  local identity = tf.eye(graph, 2, "linalg_identity", "float32")
  local product = tf.layers.matmul(graph, matrix, identity)
  local trace = tf.layers.trace(graph, matrix)
  local diagonal = tf.layers.diag(graph,
    tf.constant(graph, { 1, 2 }, "linalg_vector", "float32"))
  local outer = tf.layers.outer(graph,
    tf.constant(graph, { 1, 2 }, "linalg_a", "float32"),
    tf.constant(graph, { 3, 4 }, "linalg_b", "float32"))
  local contracted = tf.layers.tensordot(graph, matrix, identity,
    { axes = { { 1 }, { 0 } } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { product.output, trace.output,
    diagonal.output, outer.output, contracted.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_true(math.abs(result[2]:totable() - 5) < 1e-6)
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2")
  assert_eq(table.concat(result[5]:shape(), ","), "2,2")
  session:close()
end)

test("builds matrix decomposition layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "matrix_x",
    "float32")
  local transpose = tf.layers.matrix_transpose(graph, matrix)
  local determinant = tf.layers.matrix_determinant(graph, matrix)
  local inverse = tf.layers.matrix_inverse(graph, matrix)
  local cholesky = tf.layers.cholesky(graph,
    tf.constant(graph, { { 4, 2 }, { 2, 3 } }, "matrix_spd", "float32"))
  local qr = tf.layers.qr(graph, matrix)
  local session = tf.Session.new(graph)
  local result = session:run({}, { transpose.output, determinant.output,
    inverse.output, cholesky.output, qr.outputs[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_true(math.abs(result[2]:totable() + 2) < 1e-6)
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2")
  assert_eq(table.concat(result[5]:shape(), ","), "2,2")
  session:close()
end)

test("builds matrix solve layers", function()
  local graph = tf.Graph.new()
  local identity = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "solve_matrix",
    "float32")
  local rhs = tf.constant(graph, { { 1 }, { 2 } }, "solve_rhs", "float32")
  local solved = tf.layers.matrix_solve(graph, identity, rhs)
  local least_squares = tf.layers.matrix_solve_ls(graph, identity, rhs)
  local cholesky = tf.layers.cholesky_solve(graph, identity, rhs)
  local triangular = tf.layers.matrix_triangular_solve(graph, identity, rhs)
  local power = tf.layers.matrix_power(graph, identity, { power = 2 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { solved.output, least_squares.output,
    cholesky.output, triangular.output, power.output })
  for i = 1, 4 do
    assert_eq(table.concat(result[i]:shape(), ","), "2,1")
  end
  assert_eq(table.concat(result[5]:shape(), ","), "2,2")
  assert_true(math.abs(result[1]:totable()[1][1] - 1) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2][1] - 2) < 1e-6)
  session:close()
end)

test("builds matrix decomposition layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "decomp_matrix",
    "float32")
  local svd = tf.layers.svd(graph, matrix)
  local lu = tf.layers.lu(graph, matrix)
  local eig = tf.layers.eig(graph, matrix)
  local eigvals = tf.layers.eigvals(graph, matrix)
  local symmetric = tf.layers.self_adjoint_eig(graph, matrix)
  local session = tf.Session.new(graph)
  local result = session:run({}, { svd.outputs[1], lu.outputs[1],
    eig.outputs[1], eigvals.output, symmetric.outputs[1] })
  for i = 1, 5 do
    assert_eq(#result[i]:shape() >= 1, true)
  end
  session:close()
end)

test("builds matrix rank and determinant layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "rank_matrix",
    "float32")
  local rank = tf.layers.matrix_rank(graph, matrix)
  local pseudoinverse = tf.layers.pinv(graph, matrix)
  local logdet = tf.layers.logdet(graph, matrix)
  local slogdet = tf.layers.slogdet(graph, matrix)
  local norm = tf.layers.global_norm(graph, {
    tf.constant(graph, { 3, 4 }, "rank_vector", "float32"),
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { rank.output, pseudoinverse.output,
    logdet.output, slogdet.outputs[2], norm.output })
  assert_eq(result[1]:totable(), 2)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_true(math.abs(result[3]:totable() - math.log(6)) < 1e-5)
  assert_true(math.abs(result[4]:totable() - math.log(6)) < 1e-5)
  assert_true(math.abs(result[5]:totable() - 5) < 1e-5)
  session:close()
end)

test("builds diagonal and tridiagonal layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "diag_matrix",
    "float32")
  local diagonal = tf.layers.matrix_diag_part(graph, matrix)
  local set_diag = tf.layers.matrix_set_diag(graph, matrix,
    { diagonal = tf.constant(graph, { 5, 6 }, "diag_values", "float32") })
  local band = tf.layers.matrix_band_part(graph, matrix, { lower = 0,
    upper = 0 })
  local rhs = tf.constant(graph, { { 1 }, { 2 }, { 3 } }, "tridiag_rhs",
    "float32")
  local solve = tf.layers.tridiagonal_solve(graph, {
    diagonals = tf.constant(graph, {
      { 0, 0, 1 }, { 1, 1, 1 }, { 1, 0, 0 },
    }, "tridiag_diagonals", "float32"),
    rhs = rhs,
  })
  local product = tf.layers.tridiagonal_matmul(graph, {
    superdiag = tf.constant(graph, { { 0, 0, 0 } }, "tridiag_super", "float32"),
    diag = tf.constant(graph, { { 1, 1, 1 } }, "tridiag_diag", "float32"),
    subdiag = tf.constant(graph, { { 0, 0, 0 } }, "tridiag_sub", "float32"),
    rhs = rhs,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { diagonal.output, set_diag.output,
    band.output, solve.output, product.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,4")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:totable()[1], ","), "1,0")
  assert_eq(table.concat(result[4]:shape(), ","), "3,1")
  assert_eq(table.concat(result[5]:shape(), ","), "3,1")
  assert_true(math.abs(result[4]:totable()[2][1] - 2) < 1e-5)
  session:close()
end)

test("builds segment reduction layers", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { 1, 2, 3 }, "segment_data", "float32")
  local ids = tf.constant(graph, { 0, 0, 1 }, "segment_ids", "int32")
  local sum = tf.layers.segment_sum(graph, data, ids)
  local mean = tf.layers.segment_mean(graph, data, ids)
  local minimum = tf.layers.segment_min(graph, data, ids)
  local maximum = tf.layers.segment_max(graph, data, ids)
  local product = tf.layers.segment_prod(graph, data, ids)
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum.output, mean.output, minimum.output,
    maximum.output, product.output })
  assert_eq(table.concat(result[1]:totable(), ","), "3,3")
  assert_eq(table.concat(result[2]:totable(), ","), "1.5,3")
  assert_eq(table.concat(result[3]:totable(), ","), "1,3")
  assert_eq(table.concat(result[4]:totable(), ","), "2,3")
  assert_eq(table.concat(result[5]:totable(), ","), "2,3")
  session:close()
end)

test("builds sparse and unsorted segment layers", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { 1, 2, 3 }, "sparse_data", "float32")
  local indices = tf.constant(graph, { 0, 2 }, "sparse_indices", "int32")
  local segment_ids = tf.constant(graph, { 0, 1 }, "sparse_segment_ids",
    "int32")
  local sparse_sum = tf.layers.sparse_segment_sum(graph, data, {
    indices = indices, segment_ids = segment_ids,
  })
  local sparse_mean = tf.layers.sparse_segment_mean(graph, data, {
    indices = indices, segment_ids = segment_ids,
  })
  local sparse_sqrt = tf.layers.sparse_segment_sqrt_n(graph, data, {
    indices = indices, segment_ids = segment_ids,
  })
  local unsorted_sum = tf.layers.unsorted_segment_sum(graph, data, {
    segment_ids = tf.constant(graph, { 0, 0, 1 }, "unsorted_ids", "int32"),
    num_segments = 2,
  })
  local unsorted_prod = tf.layers.unsorted_segment_prod(graph, data, {
    segment_ids = tf.constant(graph, { 0, 0, 1 }, "unsorted_prod_ids",
      "int32"),
    num_segments = 2,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sparse_sum.output, sparse_mean.output,
    sparse_sqrt.output, unsorted_sum.output, unsorted_prod.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "1,3")
  assert_eq(table.concat(result[3]:totable(), ","), "1,3")
  assert_eq(table.concat(result[4]:totable(), ","), "3,3")
  assert_eq(table.concat(result[5]:totable(), ","), "2,3")
  session:close()
end)

test("builds unsorted min/max and sparse num-segment layers", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { 1, 2, 3 }, "segment_num_data", "float32")
  local ids = tf.constant(graph, { 0, 0, 1 }, "segment_num_ids", "int32")
  local minimum = tf.layers.unsorted_segment_min(graph, data, {
    segment_ids = ids, num_segments = 2,
  })
  local maximum = tf.layers.unsorted_segment_max(graph, data, {
    segment_ids = ids, num_segments = 2,
  })
  local sparse_data = tf.constant(graph, { 1, 2, 3 }, "sparse_num_data",
    "float32")
  local indices = tf.constant(graph, { 0, 2 }, "sparse_num_indices", "int32")
  local sparse_ids = tf.constant(graph, { 0, 2 }, "sparse_num_ids", "int32")
  local sparse_sum = tf.layers.sparse_segment_sum_with_num_segments(graph,
    sparse_data, { indices = indices, segment_ids = sparse_ids,
      num_segments = 3 })
  local sparse_mean = tf.layers.sparse_segment_mean_with_num_segments(graph,
    sparse_data, { indices = indices, segment_ids = sparse_ids,
      num_segments = 3 })
  local sparse_sqrt = tf.layers.sparse_segment_sqrt_n_with_num_segments(graph,
    sparse_data, { indices = indices, segment_ids = sparse_ids,
      num_segments = 3 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { minimum.output, maximum.output,
    sparse_sum.output, sparse_mean.output, sparse_sqrt.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "2,3")
  assert_eq(table.concat(result[3]:totable(), ","), "1,0,3")
  assert_eq(table.concat(result[4]:totable(), ","), "1,0,3")
  assert_eq(table.concat(result[5]:totable(), ","), "1,0,3")
  session:close()
end)

test("builds additional reduction layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 3 }, "reduction_x", "float32")
  local zeros = tf.constant(graph, { 0, 0 }, "reduction_zero", "float32")
  local booleans = tf.constant(graph, { true, false }, "reduction_bool",
    "bool")
  local product = tf.layers.reduce_prod(graph, values)
  local stddev = tf.layers.reduce_stddev(graph, values)
  local logsumexp = tf.layers.reduce_logsumexp(graph, zeros)
  local all = tf.layers.reduce_all(graph, booleans)
  local any = tf.layers.reduce_any(graph, booleans)
  local session = tf.Session.new(graph)
  local result = session:run({}, { product.output, stddev.output,
    logsumexp.output, all.output, any.output })
  assert_true(math.abs(result[1]:totable() - 6) < 1e-6)
  assert_true(math.abs(result[2]:totable() - math.sqrt(2 / 3)) < 1e-5)
  assert_true(math.abs(result[3]:totable() - math.log(2)) < 1e-5)
  assert_eq(result[4]:totable(), false)
  assert_eq(result[5]:totable(), true)
  session:close()
end)

test("builds quantization layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 0.5 }, { -0.5 } }, "quant_x", "float32")
  local min_range = tf.constant(graph, -1, "quant_min", "float32")
  local max_range = tf.constant(graph, 1, "quant_max", "float32")
  local quantized = tf.layers.quantize(graph, input, {
    min_range = min_range, max_range = max_range,
  })
  local restored = tf.layers.dequantize(graph, quantized.outputs[1], {
    min_range = quantized.outputs[2], max_range = quantized.outputs[3],
  })
  local fake_args = tf.layers.fake_quant_with_min_max_args(graph, input)
  local fake_vars = tf.layers.fake_quant_with_min_max_vars(graph, input, {
    min_range = min_range, max_range = max_range,
  })
  local fake_channel = tf.layers.fake_quant_with_min_max_vars_per_channel(
    graph, tf.constant(graph, { { 0.5 }, { -0.5 } }, "quant_channel_x",
      "float32"), {
      min_range = tf.constant(graph, { -1 }, "quant_channel_min", "float32"),
      max_range = tf.constant(graph, { 1 }, "quant_channel_max", "float32"),
    })
  local session = tf.Session.new(graph)
  local result = session:run({}, { quantized.outputs[1], restored.output,
    fake_args.output, fake_vars.output, fake_channel.output })
  assert_eq(result[1]:dtype(), "qint8")
  assert_eq(table.concat(result[2]:shape(), ","), "2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "2,1")
  session:close()
end)

test("builds random sampling layers", function()
  local graph = tf.Graph.new()
  local uniform = tf.layers.random_uniform(graph, { shape = { 2 }, seed = 1 })
  local normal = tf.layers.random_normal(graph, { shape = { 2 }, seed = 2 })
  local shuffled = tf.layers.random_shuffle(graph,
    tf.constant(graph, { 1, 2, 3 }, "random_shuffle_x", "float32"),
    { seed = 3 })
  local gamma = tf.layers.random_gamma(graph, { shape = { 2 },
    alpha = 1, seed = 4 })
  local poisson = tf.layers.random_poisson(graph, { shape = { 2 },
    rate = 1, seed = 5 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { uniform.output, normal.output,
    shuffled.output, gamma.output, poisson.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "3")
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(table.concat(result[5]:shape(), ","), "2")
  session:close()
end)

test("builds stateless random layers", function()
  local graph = tf.Graph.new()
  local uniform = tf.layers.stateless_uniform(graph, { shape = { 2 },
    seed = { 1, 2 } })
  local normal = tf.layers.stateless_normal(graph, { shape = { 2 },
    seed = { 3, 4 } })
  local full_int = tf.layers.stateless_random_uniform_full_int(graph, {
    shape = { 2 }, seed = { 5, 6 }, dtype = "int32",
  })
  local gamma = tf.layers.stateless_random_gamma(graph, { shape = { 2 },
    seed = { 7, 8 }, alpha = 1 })
  local poisson = tf.layers.stateless_random_poisson(graph, { shape = { 2 },
    seed = { 9, 10 }, lam = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { uniform.output, normal.output,
    full_int.output, gamma.output, poisson.output })
  for i = 1, 5 do
    assert_eq(table.concat(result[i]:shape(), ","), "2")
  end
  session:close()
end)

test("builds image transform layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "transform_x", "float32")
  local transform = tf.layers.image_transform(graph, image, {
    transforms = tf.constant(graph, { { 1, 0, 0, 0, 1, 0, 0, 0 } },
      "transform_matrix", "float32"),
    output_shape = { 2, 2 },
  })
  local translated = tf.layers.image_translate(graph, image, { dx = 0, dy = 0,
    output_shape = { 2, 2 } })
  local scaled = tf.layers.image_scale(graph, image, { sx = 1, sy = 1,
    output_shape = { 2, 2 } })
  local rotated = tf.layers.image_rotate(graph, image, { angle = 0,
    output_shape = { 2, 2 } })
  local sampled = tf.layers.scale_and_translate(graph, image, {
    size = { 2, 2 }, scale = { 1, 1 }, translation = { 0, 0 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { transform.output, translated.output,
    scaled.output, rotated.output, sampled.output })
  for i = 1, 5 do
    assert_eq(table.concat(result[i]:shape(), ","), "1,2,2,1")
  end
  session:close()
end)

test("builds glimpse, bounding box, and pad layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "glimpse_image", "float32")
  local glimpse = tf.layers.extract_glimpse(graph, image, {
    size = { 2, 2 },
    offsets = tf.constant(graph, { { 0, 0 } }, "glimpse_offsets", "float32"),
  })
  local boxes = tf.constant(graph, { { { 0, 0, 1, 1 } } }, "draw_boxes",
    "float32")
  local drawn = tf.layers.draw_bounding_boxes(graph, image, { boxes = boxes })
  local distorted = tf.layers.sample_distorted_bounding_box(graph, {
    image_size = { 4, 4, 1 }, bounding_boxes = boxes,
    min_object_covered = 0.1,
  })
  local overlaps = tf.layers.non_max_suppression_overlaps(graph, {
    overlaps = tf.constant(graph, { { 1 } }, "nms_overlaps", "float32"),
    scores = tf.constant(graph, { 0.9 }, "nms_scores", "float32"),
    max_output_size = 1,
  })
  local padded = tf.layers.resize_with_pad(graph, image, {
    target_height = 3, target_width = 3,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { glimpse.output, drawn.output,
    distorted.outputs[1], overlaps.output, padded.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[3]:shape(), ","), "3")
  assert_eq(table.concat(result[4]:shape(), ","), "1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,3,3,1")
  session:close()
end)

test("builds image flip, crop, and rotation layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "image_op_x", "float32")
  local rotated = tf.layers.rot90(graph, image, { k = 1 })
  local cropped = tf.layers.central_crop(graph, image, { fraction = 0.5 })
  local flipped = tf.layers.flip_left_right(graph, image)
  local flipped_up = tf.layers.flip_up_down(graph, image)
  local transposed = tf.layers.transpose_image(graph, image)
  local session = tf.Session.new(graph)
  local result = session:run({}, { rotated.output, cropped.output,
    flipped.output, flipped_up.output, transposed.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,4,4,1")
  session:close()
end)

test("builds image color conversion and quality layers", function()
  local graph = tf.Graph.new()
  local color = tf.ones(graph, { 1, 2, 2, 3 }, "hsv_x", "float32")
  local hsv = tf.layers.rgb_to_hsv(graph, color)
  local rgb = tf.layers.hsv_to_rgb(graph, color)
  local jpeg_input = tf.ones(graph, { 2, 2, 3 }, "jpeg_x", "uint8")
  local adjusted = tf.layers.adjust_jpeg_quality(graph, jpeg_input, {
    quality = 80,
  })
  local standardized = tf.layers.per_image_standardization(graph, color)
  local encoded = tf.layers.encode_jpeg_variable_quality(graph, jpeg_input, {
    quality = 80,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { hsv.output, rgb.output, adjusted.output,
    standardized.output, encoded.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,3")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,3")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2,3")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,3")
  assert_eq(#result[5]:shape(), 0)
  session:close()
end)

test("builds monotonic and stable math layers", function()
  local graph = tf.Graph.new()
  local increasing = tf.constant(graph, { 1, 2, 2 }, "mono_x", "float32")
  local strict = tf.constant(graph, { 1, 2, 3 }, "strict_x", "float32")
  local seven = tf.constant(graph, { 7 }, "mod_x", "float32")
  local two = tf.constant(graph, { 2 }, "mod_y", "float32")
  local zero = tf.constant(graph, { 0 }, "recip_zero", "float32")
  local log_values = tf.constant(graph, { 0, 0 }, "logsum_x", "float32")
  local monotonic = tf.layers.is_non_decreasing(graph, increasing)
  local strictly = tf.layers.is_strictly_increasing(graph, strict)
  local mod = tf.layers.floor_mod(graph, seven, two)
  local reciprocal = tf.layers.reciprocal_no_nan(graph, zero)
  local logsum = tf.layers.cumulative_logsumexp(graph, log_values, { axis = 0 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { monotonic.output, strictly.output,
    mod.output, reciprocal.output, logsum.output })
  assert_eq(result[1]:totable(), true)
  assert_eq(result[2]:totable(), true)
  assert_true(math.abs(result[3]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[5]:totable()[2] - math.log(2)) < 1e-5)
  session:close()
end)

test("builds stateless distribution and counting layers", function()
  local graph = tf.Graph.new()
  local binomial = tf.layers.stateless_random_binomial(graph, {
    shape = { 2 }, seed = { 1, 2 },
    counts = tf.constant(graph, 10, "layer_counts", "float32"),
    probs = tf.constant(graph, 0.5, "layer_probs", "float32"),
  })
  local truncated = tf.layers.stateless_truncated_normal(graph, {
    shape = { 2 }, seed = { 3, 4 },
  })
  local shuffled = tf.layers.stateless_shuffle(graph,
    tf.constant(graph, { 1, 2 }, "layer_shuffle_x", "float32"),
    { key = 1, counter = 2 })
  local counts = tf.layers.bincount(graph,
    tf.constant(graph, { 0, 1, 1 }, "layer_bincount_x", "int32"),
    { size = 3, weights = tf.constant(graph, { 1, 1, 1 },
      "layer_bincount_w", "int32") })
  local unique = tf.layers.unique_with_counts(graph,
    tf.constant(graph, { 1, 2, 1 }, "layer_unique_x", "int32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { binomial.output, truncated.output,
    shuffled.output, counts.output, unique.outputs[3] })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "2")
  assert_eq(table.concat(result[4]:totable(), ","), "1,2,0")
  assert_eq(table.concat(result[5]:totable(), ","), "2,1")
  session:close()
end)

test("builds matrix function layers", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 1, 2 }, "matrix_func_vector",
    "float32")
  local identity = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "matrix_func_identity", "float32")
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } },
    "matrix_func_matrix", "float32")
  local diag = tf.layers.matrix_diag(graph, vector)
  local complex_identity = tf.complex_tensor(graph, identity,
    tf.zeros(graph, { 2, 2 }, "matrix_func_zeros", "float32"),
    "matrix_func_complex")
  local logarithm = tf.layers.matrix_logarithm(graph, complex_identity)
  local square_root = tf.layers.matrix_square_root(graph, identity)
  local exponential = tf.layers.matrix_exponential(graph, identity)
  local logdet = tf.layers.log_matrix_determinant(graph, matrix)
  local session = tf.Session.new(graph)
  local result = session:run({}, { diag.output, logarithm.output,
    square_root.output, exponential.output, logdet.outputs[2] })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2")
  assert_true(math.abs(result[5]:totable() - math.log(6)) < 1e-5)
  session:close()
end)

test("builds spectral window layers", function()
  local graph = tf.Graph.new()
  local hann = tf.layers.hann_window(graph, { length = 4 })
  local hamming = tf.layers.hamming_window(graph, { length = 4 })
  local kaiser = tf.layers.kaiser_window(graph, { length = 4, beta = 5 })
  local bartlett = tf.layers.bartlett_window(graph, { length = 4 })
  local blackman = tf.layers.blackman_window(graph, { length = 4 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { hann.output, hamming.output,
    kaiser.output, bartlett.output, blackman.output })
  for i = 1, 5 do
    assert_eq(table.concat(result[i]:shape(), ","), "4")
  end
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  session:close()
end)

test("builds additional spectral window layers", function()
  local graph = tf.Graph.new()
  local gaussian = tf.layers.gaussian_window(graph, { length = 4,
    stddev = 1 })
  local bartlett_hann = tf.layers.bartlett_hann_window(graph, { length = 4 })
  local bohman = tf.layers.bohman_window(graph, { length = 4 })
  local nuttall = tf.layers.nuttall_window(graph, { length = 4 })
  local flat_top = tf.layers.flat_top_window(graph, { length = 4 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { gaussian.output, bartlett_hann.output,
    bohman.output, nuttall.output, flat_top.output })
  for i = 1, 5 do
    assert_eq(table.concat(result[i]:shape(), ","), "4")
  end
  session:close()
end)

test("builds IO and base64 layers", function()
  local graph = tf.Graph.new()
  local text = tf.constant(graph, { "abc" }, "io_text", "string")
  local encoded = tf.layers.encode_base64(graph, text)
  local decoded = tf.layers.decode_base64(graph, encoded.output)
  local path = (os.getenv("TMPDIR") or "/tmp") .. "/tf_layers_io_test.txt"
  local written = tf.layers.write_file(graph, {
    filename = path, contents = "YWJj",
  })
  local read = tf.layers.read_file(graph, { filename = path })
  local matched = tf.layers.matching_files(graph, { pattern = path })
  local session = tf.Session.new(graph)
  session:run({}, {}, { written.output })
  local result = session:run({}, { decoded.output, read.output,
    matched.output })
  assert_eq(result[1]:totable()[1], "abc")
  assert_eq(result[2]:totable(), "YWJj")
  assert_eq(result[3]:totable()[1], path)
  session:close()
end)

test("builds atan2, rint, and squared difference layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "extra_one", "float32")
  local three = tf.constant(graph, { 3 }, "extra_three", "float32")
  local decimal = tf.constant(graph, { 1.6 }, "extra_decimal", "float32")
  local atan2 = tf.layers.atan2(graph, one, one)
  local rounded = tf.layers.rint(graph, decimal)
  local squared = tf.layers.squared_difference(graph, three, one)
  local session = tf.Session.new(graph)
  local result = session:run({}, { atan2.output, rounded.output,
    squared.output })
  assert_true(math.abs(result[1]:totable()[1] - math.pi / 4) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 4) < 1e-6)
  session:close()
end)

test("builds image encode and decode layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 2, 2, 3 }, "image_io_x", "uint8")
  local png = tf.layers.encode_png(graph, image)
  local decoded_png = tf.layers.decode_png(graph,
    { contents = png.output, channels = 3 })
  local jpeg = tf.layers.encode_jpeg(graph, image)
  local decoded_jpeg = tf.layers.decode_jpeg(graph,
    { contents = jpeg.output, channels = 3 })
  local decoded_image = tf.layers.decode_image(graph,
    { contents = jpeg.output, channels = 3 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { png.output, decoded_png.output,
    jpeg.output, decoded_jpeg.output, decoded_image.output })
  assert_eq(#result[1]:shape(), 0)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2,3")
  assert_eq(#result[3]:shape(), 0)
  assert_eq(table.concat(result[4]:shape(), ","), "2,2,3")
  assert_eq(table.concat(result[5]:shape(), ","), "2,2,3")
  session:close()
end)

test("builds cross entropy and Poisson loss layers", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "loss_zero", "float32")
  local one = tf.constant(graph, { 1 }, "loss_one", "float32")
  local logits = tf.constant(graph, { { 0, 0 } }, "loss_logits", "float32")
  local one_hot = tf.constant(graph, { { 1, 0 } }, "loss_one_hot",
    "float32")
  local sparse_labels = tf.constant(graph, { 0 }, "loss_sparse", "int32")
  local sigmoid = tf.layers.sigmoid_cross_entropy_with_logits(graph, zero, one)
  local softmax = tf.layers.softmax_cross_entropy_with_logits(graph, logits,
    one_hot)
  local sparse = tf.layers.sparse_softmax_cross_entropy_with_logits(graph,
    logits, sparse_labels)
  local poisson = tf.layers.log_poisson_loss(graph, zero, one)
  local weighted = tf.layers.weighted_cross_entropy_with_logits(graph, zero,
    one, { pos_weight = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sigmoid.output, softmax.output,
    sparse.output, poisson.output, weighted.output })
  assert_true(math.abs(result[1]:totable()[1] - math.log(2)) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - math.log(2)) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1] - math.log(2)) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1] - 1) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1] - math.log(2)) < 1e-5)
  session:close()
end)

test("builds spectrogram and string split layers", function()
  local graph = tf.Graph.new()
  local signal = tf.ones(graph, { 1, 16 }, "spec_signal", "float32")
  local spectrogram = tf.layers.spectrogram(graph, signal)
  local power = tf.layers.power_to_db(graph, spectrogram.output)
  local amplitude = tf.layers.amplitude_to_db(graph, spectrogram.output)
  local vorbis = tf.layers.vorbis_window(graph, { length = 4 })
  local split = tf.layers.string_split(graph,
    tf.constant(graph, { "a,b" }, "split_text", "string"),
    { separator = "," })
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrogram.output, power.output,
    amplitude.output, vorbis.output, split.outputs[2] })
  assert_eq(#result[1]:shape(), 3)
  assert_eq(table.concat(result[2]:shape(), ","),
    table.concat(result[1]:shape(), ","))
  assert_eq(table.concat(result[3]:shape(), ","),
    table.concat(result[1]:shape(), ","))
  assert_eq(table.concat(result[4]:shape(), ","), "4")
  assert_eq(table.concat(result[5]:totable(), ","), "a,b")
  session:close()
end)

test("builds normalization and embedding layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 3 }, "nn_x", "float32")
  local moments = tf.layers.moments(graph, values, { axes = { 0 } })
  local embedding = tf.layers.embedding_lookup(graph,
    tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "nn_embedding", "float32"),
    tf.constant(graph, { 0 }, "nn_ids", "int32"))
  local l2 = tf.layers.l2_loss(graph, tf.constant(graph, { 3, 4 }, "nn_l2",
    "float32"))
  local average = tf.layers.compute_average_loss(graph,
    tf.constant(graph, { 1, 3 }, "nn_losses", "float32"),
    { global_batch_size = 2 })
  local lrn = tf.layers.lrn(graph,
    tf.ones(graph, { 1, 2, 2, 1 }, "nn_lrn_x", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { moments.outputs[1], embedding.output,
    l2.output, average.output, lrn.output })
  assert_true(math.abs(result[1]:totable() - 2) < 1e-6)
  assert_eq(table.concat(result[2]:shape(), ","), "1,2")
  assert_true(math.abs(result[3]:totable() - 12.5) < 1e-6)
  assert_true(math.abs(result[4]:totable() - 2) < 1e-6)
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("builds split, random color, and bucketize layers", function()
  local graph = tf.Graph.new()
  local text = tf.constant(graph, { "a,b" }, "layer_split_text", "string")
  local bytes = tf.layers.bytes_split(graph,
    tf.constant(graph, { "ab" }, "layer_bytes_text", "string"))
  local unicode = tf.layers.unicode_split(graph, text)
  local image = tf.ones(graph, { 1, 2, 2, 3 }, "layer_random_x", "float32")
  local brightness = tf.layers.random_brightness(graph, image, {
    max_delta = 0.1, seed = 1,
  })
  local contrast = tf.layers.random_contrast(graph, image, { seed = 2 })
  local bucket = tf.layers.bucketize(graph,
    tf.constant(graph, { 0.5 }, "layer_bucket_x", "float32"),
    { boundaries = { 0, 1 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bytes.output, unicode.outputs[1],
    brightness.output, contrast.output, bucket.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "3")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,3")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,3")
  assert_eq(result[5]:totable()[1], 1)
  session:close()
end)

test("builds division variants and crelu layer", function()
  local graph = tf.Graph.new()
  local seven = tf.constant(graph, { 7 }, "div_layer_seven", "int32")
  local minus_seven = tf.constant(graph, { -7 }, "div_layer_minus_seven",
    "int32")
  local two = tf.constant(graph, { 2 }, "div_layer_two", "int32")
  local floor_div = tf.layers.floor_div(graph, seven, two)
  local truncate_div = tf.layers.truncate_div(graph, minus_seven, two)
  local truncate_mod = tf.layers.truncate_mod(graph, minus_seven, two)
  local crelu = tf.layers.crelu(graph,
    tf.constant(graph, { 1, -1 }, "crelu_x", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { floor_div.output, truncate_div.output,
    truncate_mod.output, crelu.output })
  assert_eq(result[1]:totable()[1], 3)
  assert_eq(result[2]:totable()[1], -3)
  assert_eq(result[3]:totable()[1], -1)
  assert_eq(table.concat(result[4]:shape(), ","), "4")
  session:close()
end)

test("builds activation gradient layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "grad_one", "float32")
  local zero = tf.constant(graph, { 0 }, "grad_zero", "float32")
  local relu = tf.layers.relu_grad(graph, one,
    tf.constant(graph, { -1 }, "grad_relu_x", "float32"))
  local relu6 = tf.layers.relu6_grad(graph, one,
    tf.constant(graph, { 7 }, "grad_relu6_x", "float32"))
  local elu = tf.layers.elu_grad(graph, one, zero)
  local softplus = tf.layers.softplus_grad(graph, one, zero)
  local tanh = tf.layers.tanh_grad(graph, one, zero)
  local session = tf.Session.new(graph)
  local result = session:run({}, { relu.output, relu6.output, elu.output,
    softplus.output, tanh.output })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 0.5) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds additional activation gradient layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "more_grad_one", "float32")
  local zero = tf.constant(graph, { 0 }, "more_grad_zero", "float32")
  local half = tf.constant(graph, { 0.5 }, "more_grad_half", "float32")
  local sigmoid = tf.layers.sigmoid_grad(graph, one, half)
  local softsign = tf.layers.softsign_grad(graph, one, zero)
  local rsqrt = tf.layers.rsqrt_grad(graph, one, one)
  local sqrt = tf.layers.sqrt_grad(graph, one, one)
  local reciprocal = tf.layers.reciprocal_grad(graph, one, one)
  local session = tf.Session.new(graph)
  local result = session:run({}, { sigmoid.output, softsign.output,
    rsqrt.output, sqrt.output, reciprocal.output })
  assert_true(math.abs(result[1]:totable()[1] - 0.25) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] + 0.5) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] + 1) < 1e-6)
  session:close()
end)

test("builds pooling gradient layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "pool_grad_x", "float32")
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "pool_grad_small", "float32")
  local avg2 = tf.layers.avg_pool_grad(graph, {
    orig_input_shape = { 1, 2, 2, 1 }, grad = small,
  })
  local max2 = tf.layers.max_pool_grad(graph, {
    orig_input = image, orig_output = small, grad = small,
  })
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "pool_grad_volume",
    "float32")
  local small_volume = tf.ones(graph, { 1, 1, 1, 1, 1 }, "pool_grad_sv",
    "float32")
  local avg3 = tf.layers.avg_pool3d_grad(graph, {
    orig_input_shape = { 1, 2, 2, 2, 1 }, grad = small_volume,
  })
  local max3 = tf.layers.max_pool3d_grad(graph, {
    orig_input = volume, orig_output = small_volume, grad = small_volume,
  })
  local pooled = tf.layers.max_pool_with_argmax(graph, image)
  local session = tf.Session.new(graph)
  local result = session:run({}, { avg2.output, max2.output, avg3.output,
    max3.output, pooled.outputs[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1")
  session:close()
end)

test("builds convolution gradient layers", function()
  local graph = tf.Graph.new()
  local gradient = tf.ones(graph, { 1, 2, 2, 1 }, "conv_grad_g", "float32")
  local filter = tf.ones(graph, { 1, 1, 1, 1 }, "conv_grad_filter", "float32")
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "conv_grad_input", "float32")
  local input_grad = tf.layers.conv2d_backprop_input(graph, {
    output_shape = { 1, 2, 2, 1 }, filter = filter, out_backprop = gradient,
  })
  local filter_grad = tf.layers.conv2d_backprop_filter(graph, {
    input = input, filter_sizes = { 1, 1, 1, 1 }, out_backprop = gradient,
  })
  local depthwise_grad = tf.layers.depthwise_conv2d_backprop_input(graph, {
    input_sizes = { 1, 2, 2, 1 }, filter = filter, out_backprop = gradient,
  })
  local depthwise_filter = tf.layers.depthwise_conv2d_backprop_filter(graph, {
    input = input, filter_sizes = { 1, 1, 1, 1 }, out_backprop = gradient,
  })
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "conv_grad_volume",
    "float32")
  local conv3_filter = tf.layers.conv3d_backprop_filter(graph, {
    input = volume, filter_sizes = { 1, 1, 1, 1, 1 }, out_backprop = volume,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { input_grad.output, filter_grad.output,
    depthwise_grad.output, depthwise_filter.output, conv3_filter.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1,1")
  session:close()
end)

test("builds fused batch norm, conv3d transpose, and CTC layers", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "layer_fused_x", "float32")
  local scale = tf.ones(graph, { 1 }, "layer_fused_scale", "float32")
  local offset = tf.zeros(graph, { 1 }, "layer_fused_offset", "float32")
  local mean = tf.zeros(graph, { 1 }, "layer_fused_mean", "float32")
  local variance = tf.ones(graph, { 1 }, "layer_fused_var", "float32")
  local fused = tf.layers.fused_batch_norm(graph, input, {
    scale = scale, offset = offset, mean = mean, variance = variance,
  })
  local fused3 = tf.layers.fused_batch_norm_v3(graph, input, {
    scale = scale, offset = offset, mean = mean, variance = variance,
  })
  local grad = tf.layers.fused_batch_norm_grad(graph, {
    y_backprop = input, x = input, scale = scale, mean = mean,
    variance = variance,
  })
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "layer_conv3d_x", "float32")
  local filter = tf.ones(graph, { 1, 1, 1, 1, 1 }, "layer_conv3d_filter",
    "float32")
  local transposed = tf.layers.conv3d_transpose(graph, volume, filter, {
    output_shape = { 1, 2, 2, 2, 1 },
  })
  local ctc = tf.layers.ctc_loss(graph, {
    inputs = tf.ones(graph, { 2, 1, 3 }, "layer_ctc_inputs", "float32"),
    labels_indices = tf.constant(graph, { { 0, 0 } }, "layer_ctc_indices",
      "int64"),
    labels_values = tf.constant(graph, { 1 }, "layer_ctc_values", "int32"),
    sequence_length = tf.constant(graph, { 1 }, "layer_ctc_lengths", "int32"),
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { fused.outputs[1], fused3.outputs[1],
    grad.outputs[1], transposed.output, ctc.outputs[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1")
  session:close()
end)

test("builds top-k, sampled loss, and CTC decoder layers", function()
  local graph = tf.Graph.new()
  local top = tf.layers.top_k(graph,
    tf.constant(graph, { 1, 3, 2 }, "layer_top_x", "float32"), { k = 2 })
  local inputs = tf.ones(graph, { 1, 2 }, "layer_sampled_x", "float32")
  local weights = tf.ones(graph, { 3, 2 }, "layer_sampled_w", "float32")
  local biases = tf.zeros(graph, { 3 }, "layer_sampled_b", "float32")
  local labels = tf.constant(graph, { { 0 } }, "layer_sampled_l", "int32")
  local nce = tf.layers.nce_loss(graph, { inputs = inputs, weights = weights,
    biases = biases, labels = labels, num_sampled = 1 })
  local sampled = tf.layers.sampled_softmax_loss(graph, { inputs = inputs,
    weights = weights, biases = biases, labels = labels, num_sampled = 1 })
  local ctc_inputs = tf.ones(graph, { 2, 1, 3 }, "layer_decoder_x",
    "float32")
  local lengths = tf.constant(graph, { 1 }, "layer_decoder_l", "int32")
  local greedy = tf.layers.ctc_greedy_decoder(graph, { inputs = ctc_inputs,
    sequence_length = lengths })
  local beam = tf.layers.ctc_beam_search_decoder(graph, { inputs = ctc_inputs,
    sequence_length = lengths, beam_width = 1, top_paths = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { top.outputs[1], nce.output, sampled.output,
    greedy.outputs[1], beam.outputs[1] })
  assert_eq(table.concat(result[1]:totable(), ","), "3,2")
  assert_eq(#result[2]:shape(), 0)
  assert_eq(#result[3]:shape(), 0)
  assert_eq(#result[4]:shape(), 2)
  assert_eq(#result[5]:shape(), 2)
  session:close()
end)

test("builds bias and leaky relu gradient layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.ones(graph, { 2, 3 }, "layer_bias_grad_x", "float32")
  local bias_grad = tf.layers.bias_add_grad(graph, matrix)
  local one = tf.constant(graph, { 1 }, "layer_leaky_grad_g", "float32")
  local negative = tf.constant(graph, { -1 }, "layer_leaky_grad_f",
    "float32")
  local leaky = tf.layers.leaky_relu_grad(graph, one, negative,
    { alpha = 0.1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bias_grad.output, leaky.output })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_true(math.abs(result[2]:totable()[1] - 0.1) < 1e-6)
  session:close()
end)

test("builds GIF decode layer", function()
  local graph = tf.Graph.new()
  local hex = "47494638396101000100800000ffffff00000021f90401000000002c" ..
    "00000000010001000002024401003b"
  local gif = hex:gsub("%x%x", function(h)
    return string.char(tonumber(h, 16))
  end)
  local contents = tf.constant(graph, gif, "layer_gif_bytes", "string")
  local decoded = tf.layers.decode_gif(graph, { contents = contents })
  local session = tf.Session.new(graph)
  local result = session:run({}, { decoded.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,1,3")
  session:close()
end)

test("builds BMP decode and JPEG shape layers", function()
  local graph = tf.Graph.new()
  local bmp_hex = "424d3a000000000000003600000028000000010000000100000001" ..
    "0018000000000004000000000000000000000000000000000000000000ff00"
  local bmp = bmp_hex:gsub("%x%x", function(h)
    return string.char(tonumber(h, 16))
  end)
  local decoded = tf.layers.decode_bmp(graph, {
    contents = tf.constant(graph, bmp, "layer_bmp_bytes", "string"),
    channels = 3,
  })
  local image = tf.ones(graph, { 2, 2, 3 }, "layer_jpeg_shape_x", "uint8")
  local encoded = tf.image.encode_jpeg(graph, image, "layer_jpeg_shape_enc")
  local shape = tf.layers.extract_jpeg_shape(graph, { contents = encoded })
  local session = tf.Session.new(graph)
  local result = session:run({}, { decoded.output, shape.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "2,2,3")
  session:close()
end)

test("builds add_n and complex layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "complex_layer_one", "float32")
  local two = tf.constant(graph, { 2 }, "complex_layer_two", "float32")
  local sum = tf.layers.add_n(graph, { one, two })
  local real = tf.constant(graph, { 3 }, "complex_layer_real", "float32")
  local imag = tf.constant(graph, { 4 }, "complex_layer_imag", "float32")
  local value = tf.complex_tensor(graph, real, imag, "complex_layer_value")
  local absolute = tf.layers.complex_abs(graph, value)
  local conjugate = tf.layers.conj(graph, value)
  local real_part = tf.layers.real(graph, value)
  local imag_part = tf.layers.imag(graph, value)
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum.output, absolute.output,
    conjugate.output, real_part.output, imag_part.output })
  assert_true(math.abs(result[1]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 5) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1].imag + 4) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 4) < 1e-6)
  session:close()
end)

test("builds roll, unstack, ensure shape, nextafter, and cross layers", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 1, 2, 3 }, "misc_vector", "float32")
  local rolled = tf.layers.roll(graph, vector, { shift = 1, axis = 0 })
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "misc_matrix",
    "float32")
  local unstacked = tf.layers.unstack(graph, matrix, { num = 2, axis = 0 })
  local ensured = tf.layers.ensure_shape(graph, matrix, { shape = { 2, 2 } })
  local next_after = tf.layers.nextafter(graph, vector, vector)
  local x = tf.constant(graph, { 1, 0, 0 }, "misc_x", "float32")
  local y = tf.constant(graph, { 0, 1, 0 }, "misc_y", "float32")
  local crossed = tf.layers.cross(graph, x, y)
  local session = tf.Session.new(graph)
  local result = session:run({}, { rolled.output, unstacked.outputs[1],
    ensured.output, next_after.output, crossed.output })
  assert_eq(table.concat(result[1]:totable(), ","), "3,1,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_true(result[4]:totable()[1] == 1)
  assert_eq(table.concat(result[5]:totable(), ","), "0,0,1")
  session:close()
end)

test("builds argsort, permutation, norm, and vector-matrix layers", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 1, 2 }, "perm_vector", "float32")
  local sorted = tf.layers.argsort(graph, vector,
    { length = 3, descending = true })
  local permutation = tf.layers.invert_permutation(graph,
    tf.constant(graph, { 2, 0, 1 }, "perm_values", "int32"))
  local norm = tf.layers.norm(graph, vector, { axes = { 0 }, ord = "l1" })
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "perm_matrix",
    "float32")
  local diagonal = tf.layers.diag_part(graph, matrix)
  local product = tf.layers.vecmat(graph,
    tf.constant(graph, { 1, 2 }, "perm_row", "float32"), matrix)
  local session = tf.Session.new(graph)
  local result = session:run({}, { sorted.output, permutation.output,
    norm.output, diagonal.output, product.output })
  assert_eq(table.concat(result[1]:totable(), ","), "0,2,1")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2,0")
  assert_true(math.abs(result[3]:totable() - 6) < 1e-6)
  assert_eq(table.concat(result[4]:totable(), ","), "1,4")
  assert_eq(table.concat(result[5]:totable(), ","), "7,10")
  session:close()
end)

test("builds batch matmul, broadcast, reverse, and scatter layers", function()
  local graph = tf.Graph.new()
  local batch = tf.ones(graph, { 2, 2, 2 }, "misc_batch", "float32")
  local batch_product = tf.layers.batch_matmul(graph, batch, batch)
  local matvec = tf.layers.matvec(graph,
    tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "misc_matvec_m", "float32"),
    tf.constant(graph, { 1, 1 }, "misc_matvec_v", "float32"))
  local broadcast = tf.layers.broadcast_to(graph,
    tf.constant(graph, { 1, 2 }, "misc_broadcast_x", "float32"),
    { shape = { 2, 2 } })
  local reversed = tf.layers.reverse_sequence(graph,
    tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "misc_reverse_x", "float32"),
    { lengths = tf.constant(graph, { 2, 2 }, "misc_reverse_len", "int32"),
      seq_dim = 1, batch_dim = 0 })
  local scattered = tf.layers.tensor_scatter_nd_add(graph, {
    tensor = tf.constant(graph, { 1, 2, 3 }, "misc_scatter_x", "float32"),
    indices = tf.constant(graph, { { 1 } }, "misc_scatter_i", "int32"),
    updates = tf.constant(graph, { 5 }, "misc_scatter_u", "float32"),
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { batch_product.output, matvec.output,
    broadcast.output, reversed.output, scattered.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2,2")
  assert_eq(table.concat(result[2]:totable(), ","), "3,7")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  assert_eq(result[4]:totable()[1][1], 2)
  assert_eq(table.concat(result[5]:totable(), ","), "1,7,3")
  session:close()
end)

test("builds space/batch transforms and scatter reduction layers", function()
  local graph = tf.Graph.new()
  local expanded = tf.layers.batch_to_space_nd(graph,
    tf.ones(graph, { 4, 1, 1, 1 }, "space_layer_x", "float32"),
    { block_shape = { 2, 2 },
      crops = { { 0, 0 }, { 0, 0 } } })
  local packed = tf.layers.space_to_batch_nd(graph,
    tf.ones(graph, { 1, 2, 2, 1 }, "batch_layer_x", "float32"),
    { block_shape = { 2, 2 },
      paddings = { { 0, 0 }, { 0, 0 } } })
  local base = tf.constant(graph, { 1, 2, 3 }, "scatter_layer_base",
    "float32")
  local indices = tf.constant(graph, { { 1 } }, "scatter_layer_i", "int32")
  local updates = tf.constant(graph, { 5 }, "scatter_layer_u", "float32")
  local subtracted = tf.layers.tensor_scatter_nd_sub(graph, {
    tensor = tf.identity(graph, base, "scatter_layer_base2"),
    indices = indices, updates = updates,
  })
  local zero = tf.constant(graph, { 0 }, "scatter_layer_zero", "float32")
  local minimum = tf.layers.tensor_scatter_nd_min(graph, {
    tensor = tf.identity(graph, base, "scatter_layer_base3"),
    indices = indices, updates = zero,
  })
  local nine = tf.constant(graph, { 9 }, "scatter_layer_nine", "float32")
  local maximum = tf.layers.tensor_scatter_nd_max(graph, {
    tensor = tf.identity(graph, base, "scatter_layer_base4"),
    indices = indices, updates = nine,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { expanded.output, packed.output,
    subtracted.output, minimum.output, maximum.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "4,1,1,1")
  assert_eq(table.concat(result[3]:totable(), ","), "1,-3,3")
  assert_eq(table.concat(result[4]:totable(), ","), "1,0,3")
  assert_eq(table.concat(result[5]:totable(), ","), "1,9,3")
  session:close()
end)

test("builds concat, einsum, transcode, and constant layers", function()
  local graph = tf.Graph.new()
  local concatenated = tf.layers.concat(graph, {
    tf.constant(graph, { 1 }, "join_layer_a", "float32"),
    tf.constant(graph, { 2 }, "join_layer_b", "float32"),
  }, { axis = 0 })
  local contracted = tf.layers.einsum(graph, {
    equation = "i,i->",
    inputs = {
      tf.constant(graph, { 1, 2 }, "join_layer_x", "float32"),
      tf.constant(graph, { 3, 4 }, "join_layer_y", "float32"),
    },
  })
  local transcoded = tf.layers.unicode_transcode(graph,
    tf.constant(graph, { "A" }, "join_layer_text", "string"),
    { output_encoding = "UTF-16-BE" })
  local zeros = tf.layers.zeros(graph, { shape = { 2 } })
  local ones = tf.layers.ones(graph, { shape = { 2 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { concatenated.output, contracted.output,
    transcoded.output, zeros.output, ones.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2")
  assert_true(math.abs(result[2]:totable() - 11) < 1e-6)
  assert_eq(#result[3]:totable()[1], 2)
  assert_eq(table.concat(result[4]:totable(), ","), "0,0")
  assert_eq(table.concat(result[5]:totable(), ","), "1,1")
  session:close()
end)

test("builds bias add, log sigmoid, selu grad, div, and complex layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.ones(graph, { 2, 2 }, "misc_nn_x", "float32")
  local bias = tf.constant(graph, { 1, 2 }, "misc_nn_bias", "float32")
  local added = tf.layers.bias_add(graph, matrix, bias)
  local log_sigmoid = tf.layers.log_sigmoid(graph,
    tf.constant(graph, { 0 }, "misc_nn_zero", "float32"))
  local selu = tf.layers.selu_grad(graph,
    tf.constant(graph, { 1 }, "misc_nn_one", "float32"),
    tf.constant(graph, { 1 }, "misc_nn_feature", "float32"))
  local quotient = tf.layers.div(graph,
    tf.constant(graph, { 6 }, "misc_nn_six", "float32"),
    tf.constant(graph, { 2 }, "misc_nn_two", "float32"))
  local complex = tf.layers.complex_tensor(graph,
    tf.constant(graph, { 3 }, "misc_nn_real", "float32"),
    tf.constant(graph, { 4 }, "misc_nn_imag", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { added.output, log_sigmoid.output,
    selu.output, quotient.output, complex.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_true(math.abs(result[2]:totable()[1] + math.log(2)) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1] - 1.0507009) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1].imag - 4) < 1e-6)
  session:close()
end)

test("builds string hash bucket layer", function()
  local graph = tf.Graph.new()
  local text = tf.constant(graph, { "a" }, "layer_hash_text", "string")
  local hashed = tf.layers.string_to_hash_bucket(graph, text,
    { num_buckets = 10 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { hashed.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1")
  assert_true(result[1]:totable()[1] >= 0 and result[1]:totable()[1] < 10)
  session:close()
end)

test("builds serialize tensor layer", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, { 5 }, "layer_serialize_x", "float32")
  local serialized = tf.layers.serialize_tensor(graph, value)
  local parsed = tf.io.parse_tensor(graph, serialized.output,
    "layer_serialize_parse", "float32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { parsed })
  assert_true(math.abs(result[1]:totable()[1] - 5) < 1e-6)
  session:close()
end)

test("builds parse tensor layer", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, { 7 }, "layer_parse_x", "float32")
  local serialized = tf.io.serialize_tensor(graph, value, "layer_parse_ser")
  local parsed = tf.layers.parse_tensor(graph, {
    serialized = serialized, dtype = "float32",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { parsed.output })
  assert_true(math.abs(result[1]:totable()[1] - 7) < 1e-6)
  session:close()
end)

test("builds avg_pool and max_pool layer aliases", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "layer_pool_x", "float32")
  local average = tf.layers.avg_pool(graph, image)
  local maximum = tf.layers.max_pool(graph, image)
  local session = tf.Session.new(graph)
  local result = session:run({}, { average.output, maximum.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("builds determinant and eigen layers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "layer_eigh_x",
    "float64")
  local determinant = tf.layers.matrix_determinant(graph, matrix)
  local decomposition = tf.layers.eigh(graph, matrix)
  local session = tf.Session.new(graph)
  local result = session:run({}, { determinant.output,
    decomposition.outputs[1] })
  assert_true(math.abs(result[1]:totable() - 6) < 1e-6)
  assert_eq(table.concat(result[2]:totable(), ","), "2,3")
  session:close()
end)

test("builds banded triangular solve layer", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 4 }, { 0, 1 } }, "layer_banded_x",
    "float64")
  local rhs = tf.constant(graph, { { 2 }, { 8 } }, "layer_banded_rhs",
    "float64")
  local solved = tf.layers.banded_triangular_solve(graph, {
    matrix = matrix, rhs = rhs,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { solved.output })
  local values = result[1]:totable()
  assert_true(math.abs(values[1][1] - 1) < 1e-6)
  assert_true(math.abs(values[2][1] - 1.75) < 1e-6)
  session:close()
end)

test("builds image resize layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "resize_layer_x", "float32")
  local bilinear = tf.layers.resize_bilinear(graph, image, { size = { 4, 4 } })
  local nearest = tf.layers.resize_nearest_neighbor(graph, image,
    { size = { 4, 4 } })
  local bicubic = tf.layers.resize_bicubic(graph, image, { size = { 4, 4 } })
  local area = tf.layers.resize_area(graph, image, { size = { 4, 4 } })
  local cropped = tf.layers.resize_with_crop_or_pad(graph, image,
    { target_height = 1, target_width = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bilinear.output, nearest.output,
    bicubic.output, area.output, cropped.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1")
  session:close()
end)

test("builds resize gradient layers", function()
  local graph = tf.Graph.new()
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "layered_grad_small",
    "float32")
  local original = tf.ones(graph, { 1, 2, 2, 1 }, "layered_grad_original",
    "float32")
  local bilinear = tf.layers.resize_bilinear_grad(graph, {
    grads = small, original_image = original,
  })
  local nearest = tf.layers.resize_nearest_neighbor_grad(graph, {
    grads = small, size = { 2, 2 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bilinear.output, nearest.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("builds crop-and-resize gradient layers", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "layer_crop_grad_image",
    "float32")
  local boxes = tf.constant(graph, { { 0, 0, 1, 1 } }, "layer_crop_grad_boxes",
    "float32")
  local box_ind = tf.constant(graph, { 0 }, "layer_crop_grad_ind", "int32")
  local grads = tf.ones(graph, { 1, 1, 1, 1 }, "layer_crop_grad_grads",
    "float32")
  local grad_image = tf.layers.crop_and_resize_grad_image(graph, {
    grads = grads, boxes = boxes, box_ind = box_ind,
    image_size = { 1, 2, 2, 1 },
  })
  local grad_boxes = tf.layers.crop_and_resize_grad_boxes(graph, {
    grads = grads, image = image, boxes = boxes, box_ind = box_ind,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { grad_image.output, grad_boxes.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4")
  session:close()
end)

test("builds Cholesky gradient layer", function()
  local graph = tf.Graph.new()
  local identity = tf.eye(graph, 2, "layer_chol_grad_eye", "float32")
  local cholesky_grad = tf.layers.cholesky_grad(graph, identity, identity)
  local session = tf.Session.new(graph)
  local result = session:run({}, { cholesky_grad.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  session:close()
end)

test("builds max-pool second-order gradient layers", function()
  local graph = tf.Graph.new()
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "layer_pool_gg_small",
    "float32")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "layer_pool_gg_x", "float32")
  local v2 = tf.layers.max_pool_grad_grad(graph, {
    orig_input = image, orig_output = small, grad = image,
  })
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "layer_pool_gg3_x",
    "float32")
  local small_volume = tf.ones(graph, { 1, 1, 1, 1, 1 }, "layer_pool_gg3_s",
    "float32")
  local v3 = tf.layers.max_pool3d_grad_grad(graph, {
    orig_input = volume, orig_output = small_volume, grad = volume,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { v2.output, v3.output })
  assert_eq(#result[1]:shape(), 4)
  assert_eq(#result[2]:shape(), 5)
  session:close()
end)

test("builds bitcast, equality, eigenvalue, identity, and gradient layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "misc_layers_one", "float32")
  local two = tf.constant(graph, { 2 }, "misc_layers_two", "float32")
  local bits = tf.layers.bitcast(graph, one, { dtype = "int32" })
  local near = tf.layers.approximate_equal(graph, one,
    tf.constant(graph, { 1.000001 }, "misc_layers_near", "float32"),
    { tolerance = 1e-4 })
  local diagonal = tf.constant(graph, { { 2, 0 }, { 0, 3 } },
    "misc_layers_diag", "float64")
  local values = tf.layers.eigvalsh(graph, diagonal)
  local identity = tf.layers.identity_n(graph, { one, two })
  local prevented = tf.layers.prevent_gradient(graph, one,
    { message = "stop" })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bits.output, near.output, values.output,
    identity.outputs[1], identity.outputs[2], prevented.output })
  assert_eq(result[1]:totable()[1], 1065353216)
  assert_eq(result[2]:totable()[1], true)
  assert_eq(table.concat(result[3]:totable(), ","), "2,3")
  assert_true(math.abs(result[4]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[6]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds truncated normal layer", function()
  local graph = tf.Graph.new()
  local sample = tf.layers.truncated_normal(graph, { shape = { 3 },
    seed = { 1, 2 } })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sample.output })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  session:close()
end)

test("builds searchsorted layer", function()
  local graph = tf.Graph.new()
  local sorted = tf.constant(graph, { 1, 3, 5 }, "layer_search_sorted",
    "float32")
  local values = tf.constant(graph, { 0, 3, 6 }, "layer_search_values",
    "float32")
  local found = tf.layers.searchsorted(graph, sorted, values, {
    side = "right",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { found.output })
  assert_eq(table.concat(result[1]:totable(), ","), "0,2,3")
  session:close()
end)

test("builds meshgrid layer", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1 }, "layer_mesh_x", "float32")
  local y = tf.constant(graph, { 10, 20 }, "layer_mesh_y", "float32")
  local grid = tf.layers.meshgrid(graph, { x, y }, { indexing = "ij" })
  local session = tf.Session.new(graph)
  local result = session:run({}, { grid.outputs[1], grid.outputs[2] })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  session:close()
end)

test("builds zero_fraction layer", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 0, 2 }, "layer_zero_frac_x",
    "float32")
  local fraction = tf.layers.zero_fraction(graph, values)
  local session = tf.Session.new(graph)
  local result = session:run({}, { fraction.output })
  assert_true(math.abs(result[1]:totable() - 0.5) < 1e-6)
  session:close()
end)

test("builds dynamic broadcast shape layers", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 2, 1 }, "layer_broadcast_first",
    "int32")
  local second = tf.constant(graph, { 3 }, "layer_broadcast_second",
    "int32")
  local args = tf.layers.broadcast_args(graph, first, second)
  local dynamic = tf.layers.broadcast_dynamic_shape(graph, first, second)
  local session = tf.Session.new(graph)
  local result = session:run({}, { args.output, dynamic.output })
  assert_eq(table.concat(result[1]:totable(), ","), "2,3")
  assert_eq(table.concat(result[2]:totable(), ","), "2,3")
  session:close()
end)

test("builds pad_constant and mirror_pad layers", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 1, 2 }, "layer_pad_x", "float32")
  local constant = tf.layers.pad_constant(graph, vector,
    { paddings = { { 1, 1 } }, value = 5 })
  local source = tf.constant(graph, { 1, 2, 3 }, "layer_mirror_x", "float32")
  local mirrored = tf.layers.mirror_pad(graph, source,
    { paddings = { { 0, 2 } }, mode = "REFLECT" })
  local session = tf.Session.new(graph)
  local result = session:run({}, { constant.output, mirrored.output })
  assert_eq(table.concat(result[1]:totable(), ","), "5,1,2,5")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2,3,2,1")
  session:close()
end)

test("builds sparse_to_dense layer", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "layer_sparse_indices", "int32")
  local values = tf.constant(graph, { 1, 2 }, "layer_sparse_values",
    "float32")
  local dense = tf.layers.sparse_to_dense(graph, {
    indices = indices, output_shape = { 2, 2 }, values = values,
    default_value = 0,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { dense.output })
  assert_eq(result[1]:totable()[1][1], 1)
  assert_eq(result[1]:totable()[2][2], 2)
  session:close()
end)

test("builds sparse reduction layers", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "layer_smax_indices", "int32")
  local values = tf.constant(graph, { 1, 2 }, "layer_smax_values",
    "float32")
  local sum = tf.layers.sparse_reduce_sum(graph, {
    indices = indices, values = values, shape = { 2, 2 }, axes = { 0, 1 },
  })
  local maximum = tf.layers.sparse_reduce_max(graph, {
    indices = indices, values = values, shape = { 2, 2 }, axes = { 0, 1 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum.output, maximum.output })
  assert_true(math.abs(result[1]:totable() - 3) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 2) < 1e-6)
  session:close()
end)

test("builds sparse_fill_empty_rows layer", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 } }, "layer_sfill_indices",
    "int32")
  local values = tf.constant(graph, { 1 }, "layer_sfill_values", "float32")
  local filled = tf.layers.sparse_fill_empty_rows(graph, {
    indices = indices, values = values, dense_shape = { 2, 1 },
    default_value = 0,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { filled.outputs[1], filled.outputs[2] })
  assert_eq(result[1]:dtype(), "int64")
  assert_true(result[2]:totable()[2] == 0)
  session:close()
end)

test("builds sparse reduction sparse layers", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "layer_srs_indices", "int32")
  local values = tf.constant(graph, { 1, 2 }, "layer_srs_values", "float32")
  local sum = tf.layers.sparse_reduce_sum_sparse(graph, {
    indices = indices, values = values, shape = { 2, 2 }, axes = { 0, 1 },
  })
  local maximum = tf.layers.sparse_reduce_max_sparse(graph, {
    indices = indices, values = values, shape = { 2, 2 }, axes = { 0, 1 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum.outputs[2], maximum.outputs[2] })
  assert_true(math.abs(result[1]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 2) < 1e-6)
  session:close()
end)

test("builds sparse_softmax layer", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 0, 1 } },
    "layer_ssoft_indices", "int32")
  local values = tf.zeros(graph, { 2 }, "layer_ssoft_values", "float32")
  local softmax = tf.layers.sparse_softmax(graph, {
    indices = indices, values = values, shape = { 1, 2 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { softmax.output })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 0.5) < 1e-6)
  session:close()
end)

test("builds sparse_reorder layer", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "layer_sreorder_indices", "int32")
  local values = tf.constant(graph, { 3, 2 }, "layer_sreorder_values",
    "float32")
  local reordered = tf.layers.sparse_reorder(graph, {
    indices = indices, values = values, shape = { 2, 2 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { reordered.outputs[1], reordered.outputs[2] })
  assert_eq(result[1]:totable()[1][1], 0)
  assert_true(math.abs(result[2]:totable()[1] - 2) < 1e-6)
  session:close()
end)

test("builds sparse reshape, add, slice, and cwise layers", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "layer_sr_indices", "int32")
  local values = tf.constant(graph, { 1, 2 }, "layer_sr_values", "float32")
  local reshaped = tf.layers.sparse_reshape(graph, {
    indices = indices, shape = { 2, 2 }, new_shape = { 4 },
  })
  local added = tf.layers.sparse_add(graph, {
    a_indices = indices, a_values = values, a_shape = { 2, 2 },
    b_indices = tf.constant(graph, { { 0, 1 } }, "layer_sr_b_indices",
      "int32"),
    b_values = tf.constant(graph, { 3 }, "layer_sr_b_values", "float32"),
    b_shape = { 2, 2 },
  })
  local sliced = tf.layers.sparse_slice(graph, {
    indices = indices, values = values, shape = { 2, 2 },
    start = { 0, 0 }, size = { 1, 2 },
  })
  local dense = tf.ones(graph, { 2, 2 }, "layer_sr_dense", "float32")
  local cwise_add = tf.layers.sparse_dense_cwise_add(graph, {
    indices = indices, values = values, shape = { 2, 2 }, dense = dense,
  })
  local cwise_mul = tf.layers.sparse_dense_cwise_mul(graph, {
    indices = indices, values = values, shape = { 2, 2 }, dense = dense,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { reshaped.outputs[1], added.outputs[2],
    sliced.outputs[1], cwise_add.output, cwise_mul.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2,1")
  assert_eq(#result[2]:totable(), 3)
  assert_eq(result[3]:dtype(), "int64")
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(table.concat(result[5]:shape(), ","), "2")
  session:close()
end)

test("builds sparse concat, matmul, add, and cwise div layers", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 0, 1 } },
    "layer_sc_indices", "int32")
  local values = tf.constant(graph, { 1, 2 }, "layer_sc_values", "float32")
  local concatenated = tf.layers.sparse_concat(graph, {
    indices = {
      tf.constant(graph, { { 0, 0 } }, "layer_sc_i1", "int32"),
      tf.constant(graph, { { 0, 0 } }, "layer_sc_i2", "int32"),
    },
    values = {
      tf.constant(graph, { 1 }, "layer_sc_v1", "float32"),
      tf.constant(graph, { 2 }, "layer_sc_v2", "float32"),
    },
    shapes = { { 1, 1 }, { 1, 1 } },
  })
  local matrix = tf.constant(graph, { { 1 }, { 2 } }, "layer_sc_matrix",
    "float32")
  local product = tf.layers.sparse_tensor_dense_matmul(graph, {
    indices = indices, values = values, shape = { 1, 2 }, dense = matrix,
  })
  local dense = tf.constant(graph, { { 10, 20 } }, "layer_sc_dense",
    "float32")
  local added = tf.layers.sparse_tensor_dense_add(graph, {
    indices = indices, values = values, shape = { 1, 2 }, dense = dense,
  })
  local divided = tf.layers.sparse_dense_cwise_div(graph, {
    indices = indices, values = values, shape = { 1, 2 },
    dense = tf.constant(graph, { { 1, 2 } }, "layer_sc_div_dense", "float32"),
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { concatenated.outputs[2], product.output,
    added.output, divided.output })
  assert_eq(#result[1]:totable(), 2)
  assert_true(math.abs(result[2]:totable()[1][1] - 5) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1][1] - 11) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds sparse_matmul layer", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { { 1, 2 } }, "layer_spmm_a", "float32")
  local b = tf.constant(graph, { { 3 }, { 4 } }, "layer_spmm_b", "float32")
  local product = tf.layers.sparse_matmul(graph, a, b,
    { a_is_sparse = true })
  local session = tf.Session.new(graph)
  local result = session:run({}, { product.output })
  assert_true(math.abs(result[1]:totable()[1][1] - 11) < 1e-6)
  session:close()
end)

test("builds counting, bound, unravel, and sparse-slice-grad layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 2, 0 }, "layer_cnz_x", "float32")
  local count = tf.layers.count_nonzero(graph, values)
  local sorted = tf.constant(graph, { { 1, 3, 5 } }, "layer_lb_sorted",
    "float32")
  local queries = tf.constant(graph, { { 0, 3, 6 } }, "layer_lb_queries",
    "float32")
  local lower = tf.layers.lower_bound(graph, sorted, queries)
  local upper = tf.layers.upper_bound(graph, sorted, queries)
  local indices = tf.constant(graph, { 1 }, "layer_ui_indices", "int32")
  local unraveled = tf.layers.unravel_index(graph, indices, { dims = { 2, 3 } })
  local backprop = tf.constant(graph, { 5 }, "layer_ssg_backprop", "float32")
  local input_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "layer_ssg_indices", "int32")
  local output_indices = tf.constant(graph, { { 0, 0 } },
    "layer_ssg_out_indices", "int32")
  local grad = tf.layers.sparse_slice_grad(graph, {
    backprop = backprop, indices = input_indices, start = { 0, 0 },
    output_indices = output_indices,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { count.output, lower.output, upper.output,
    unraveled.output, grad.output })
  assert_true(math.abs(result[1]:totable() - 2) < 1e-6)
  assert_eq(table.concat(result[2]:totable()[1], ","), "0,1,3")
  assert_eq(table.concat(result[3]:totable()[1], ","), "0,2,3")
  assert_eq(result[4]:totable()[1][1], 0)
  assert_eq(result[4]:totable()[2][1], 1)
  assert_true(math.abs(result[5]:totable()[1] - 5) < 1e-6)
  session:close()
end)

test("builds parameterized normal and stateless key layers", function()
  local graph = tf.Graph.new()
  local means = tf.constant(graph, { 1, 1 }, "layer_ptn_means", "float32")
  local stdevs = tf.constant(graph, { 0.1, 0.1 }, "layer_ptn_stdevs",
    "float32")
  local mins = tf.zeros(graph, { 2 }, "layer_ptn_mins", "float32")
  local maxs = tf.constant(graph, { 2, 2 }, "layer_ptn_maxs", "float32")
  local normal = tf.layers.parameterized_truncated_normal(graph, {
    shape = { 2 }, means = means, stdevs = stdevs, minvals = mins,
    maxvals = maxs, seed = { 1, 2 },
  })
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "layer_mpgg_small",
    "float32")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "layer_mpgg_x", "float32")
  local pool = tf.layers.max_pool_grad_grad_v2(graph, {
    orig_input = image, orig_output = small, grad = image,
  })
  local pair = tf.layers.stateless_random_get_key_counter(graph, {
    seed = tf.constant(graph, { 1, 2 }, "layer_key_seed", "int32"),
  })
  local triple = tf.layers.stateless_random_get_key_counter_alg(graph, {
    seed = tf.constant(graph, { 1, 2 }, "layer_key_seed2", "int32"),
  })
  local alg = tf.layers.stateless_random_get_alg(graph)
  local session = tf.Session.new(graph)
  local result = session:run({}, { normal.output, pool.output,
    pair.outputs[1], pair.outputs[2], triple.outputs[3], alg.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(#result[2]:shape(), 4)
  assert_eq(result[3]:dtype(), "uint64")
  assert_eq(result[4]:dtype(), "uint64")
  assert_eq(result[5]:dtype(), "int32")
  assert_eq(result[6]:dtype(), "int32")
  session:close()
end)

test("builds dense_bincount layer", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 1 }, "layer_dbct_x", "int32")
  local weights = tf.constant(graph, { 1, 1, 1 }, "layer_dbct_w", "float32")
  local bins = tf.layers.dense_bincount(graph, values, {
    size = 3, weights = weights,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bins.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2,0")
  session:close()
end)

test("builds unique axis layers", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 1 }, "layer_uv2_x", "float32")
  local unique = tf.layers.unique_v2(graph, values, { axis = 0 })
  local counted = tf.layers.unique_with_counts_v2(graph, values,
    { axis = 0 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { unique.outputs[1], unique.outputs[2],
    counted.outputs[3] })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2")
  assert_eq(table.concat(result[2]:totable(), ","), "0,1,0")
  assert_eq(table.concat(result[3]:totable(), ","), "2,1")
  session:close()
end)

test("builds histogram_fixed_width layer", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 2, 3, 4 }, "layer_hist_values",
    "float32")
  local histogram = tf.layers.histogram_fixed_width(graph, values, {
    value_range = { 0, 4 }, nbins = 4,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { histogram.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,1,1,2")
  session:close()
end)

test("builds 3D real FFT layers", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 2 }, "layer_rfft3d_in", "float32")
  local spectrum = tf.layers.rfft3d(graph, input, {
    fft_length = { 2, 2, 2 },
  })
  local restored = tf.layers.irfft3d(graph, spectrum.output, {
    fft_length = { 2, 2, 2 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrum.output, restored.output })
  assert_eq(result[1]:dtype(), "complex64")
  assert_true(math.abs(result[2]:totable()[1][1][1][1] - 1) < 1e-4)
  session:close()
end)

test("builds N-D FFT layers", function()
  local graph = tf.Graph.new()
  local real = tf.ones(graph, { 2, 2 }, "layer_fftnd_real", "float32")
  local zeros = tf.zeros(graph, { 2, 2 }, "layer_fftnd_imag", "float32")
  local input = tf.complex_tensor(graph, real, zeros, "layer_fftnd_input")
  local spectrum = tf.layers.fftnd(graph, input, {
    fft_length = { 2, 2 }, axes = { 0, 1 },
  })
  local restored = tf.layers.ifftnd(graph, spectrum.output, {
    fft_length = { 2, 2 }, axes = { 0, 1 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrum.output, restored.output })
  assert_eq(result[1]:dtype(), "complex64")
  assert_true(math.abs(result[2]:totable()[1][1].real - 1) < 1e-4)
  session:close()
end)

test("builds STFT and inverse STFT layers", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { { 1, 2, 3, 4 } }, "layer_stft_signal",
    "float32")
  local spectrum = tf.layers.stft(graph, signal, {
    frame_length = 2, frame_step = 1, fft_length = 2,
  })
  local restored = tf.layers.inverse_stft(graph, spectrum.output, {
    frame_length = 2, frame_step = 1, fft_length = 2,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrum.output, restored.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,3,2")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4")
  session:close()
end)

test("builds static regex layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, {"aaa", "bbb"}, "layer_sregex_input",
    "string")
  local matched = tf.layers.static_regex_full_match(graph, input,
    { pattern = "a+" })
  local replaced = tf.layers.static_regex_replace(graph, input,
    { pattern = "a+", rewrite = "x" })
  local session = tf.Session.new(graph)
  local result = session:run({}, { matched.output, replaced.output })
  assert_true(result[1]:totable()[1])
  assert_eq(result[2]:totable()[1], "x")
  session:close()
end)

test("builds color conversion layers", function()
  local graph = tf.Graph.new()
  local red = tf.constant(graph, { { { { 1, 0, 0 } } } }, "layer_cc_red",
    "float32")
  local yiq = tf.layers.rgb_to_yiq(graph, red)
  local back = tf.layers.yiq_to_rgb(graph, yiq.output)
  local yuv = tf.layers.rgb_to_yuv(graph, red)
  local back_yuv = tf.layers.yuv_to_rgb(graph, yuv.output)
  local session = tf.Session.new(graph)
  local result = session:run({}, { yiq.output, back.output, yuv.output,
    back_yuv.output })
  assert_true(math.abs(result[1]:totable()[1][1][1][1] - 0.299) < 1e-4)
  assert_true(math.abs(result[2]:totable()[1][1][1][1] - 1) < 1e-4)
  assert_true(math.abs(result[3]:totable()[1][1][1][1] - 0.299) < 1e-4)
  assert_true(math.abs(result[4]:totable()[1][1][1][1] - 1) < 1e-4)
  session:close()
end)

test("builds RGBA and image dtype layers", function()
  local graph = tf.Graph.new()
  local rgba = tf.constant(graph, { { { { 1, 0, 0, 0.5 } } } },
    "layer_rgba_in", "float32")
  local rgb = tf.layers.rgba_to_rgb(graph, rgba)
  local alpha = tf.layers.rgb_to_rgba(graph, rgb.output)
  local scaled = tf.layers.convert_image_dtype(graph, rgb.output,
    { dtype = "uint8" })
  local session = tf.Session.new(graph)
  local result = session:run({}, { rgb.output, alpha.output, scaled.output })
  assert_eq(result[1]:totable()[1][1][1][1], 1)
  assert_eq(result[2]:totable()[1][1][1][4], 1)
  assert_eq(result[3]:dtype(), "uint8")
  session:close()
end)

test("builds sparse segment gradient V2 layers", function()
  local graph = tf.Graph.new()
  local grad = tf.constant(graph, { 10, 20 }, "layer_sgv2_grad", "float32")
  local indices = tf.constant(graph, { 0, 1 }, "layer_sgv2_indices",
    "int32")
  local segments = tf.constant(graph, { 0, 1 }, "layer_sgv2_segments",
    "int32")
  local sum_grad = tf.layers.sparse_segment_sum_grad_v2(graph, {
    grad = grad, indices = indices, segment_ids = segments, output_dim0 = 2,
  })
  local mean_grad = tf.layers.sparse_segment_mean_grad_v2(graph, {
    grad = grad, indices = indices, segment_ids = segments, output_dim0 = 2,
  })
  local sqrt_grad = tf.layers.sparse_segment_sqrt_n_grad_v2(graph, {
    grad = grad, indices = indices, segment_ids = segments, output_dim0 = 2,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum_grad.outputs[1],
    mean_grad.outputs[1], sqrt_grad.outputs[1] })
  assert_true(math.abs(result[1]:totable()[1] - 10) < 1e-6)
  assert_true(math.abs(result[2]:totable()[2] - 20) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 10) < 1e-6)
  session:close()
end)

test("builds sparse gradient layers", function()
  local graph = tf.Graph.new()
  local a_indices = tf.constant(graph, { { 0, 0 } }, "layer_sag_a", "int32")
  local b_indices = tf.constant(graph, { { 1, 1 } }, "layer_sag_b", "int32")
  local sum_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "layer_sag_s",
    "int32")
  local backprop = tf.constant(graph, { 2, 3 }, "layer_sag_bp", "float32")
  local add_grad = tf.layers.sparse_add_grad(graph, {
    backprop = backprop, a_indices = a_indices, b_indices = b_indices,
    sum_indices = sum_indices,
  })
  local fill_grad = tf.layers.sparse_fill_empty_rows_grad(graph, {
    reverse_index_map = tf.constant(graph, { 0 }, "layer_sfg_r", "int32"),
    grad_values = tf.constant(graph, { 5, 6 }, "layer_sfg_g", "float32"),
  })
  local grad = tf.constant(graph, { 10, 20 }, "layer_ssg_g", "float32")
  local indices = tf.constant(graph, { 0, 1 }, "layer_ssg_i", "int32")
  local segments = tf.constant(graph, { 0, 1 }, "layer_ssg_s", "int32")
  local sum_grad = tf.layers.sparse_segment_sum_grad(graph, {
    grad = grad, indices = indices, segment_ids = segments, output_dim0 = 2,
  })
  local mean_grad = tf.layers.sparse_segment_mean_grad(graph, {
    grad = grad, indices = indices, segment_ids = segments, output_dim0 = 2,
  })
  local sqrt_grad = tf.layers.sparse_segment_sqrt_n_grad(graph, {
    grad = grad, indices = indices, segment_ids = segments, output_dim0 = 2,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { add_grad.outputs[1], fill_grad.outputs[2],
    sum_grad.output, mean_grad.output, sqrt_grad.output })
  assert_true(math.abs(result[1]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 6) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 10) < 1e-6)
  assert_true(math.abs(result[4]:totable()[2] - 20) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 10) < 1e-6)
  session:close()
end)

test("builds sparse_bincount layer", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 0, 1 }, { 1, 0 } },
    "layer_sbinc_indices", "int64")
  local values = tf.constant(graph, { 0, 1, 1 }, "layer_sbinc_values",
    "int32")
  local shape = tf.constant(graph, { 2, 2 }, "layer_sbinc_shape", "int64")
  local weights = tf.constant(graph, { 1, 1, 1 }, "layer_sbinc_weights",
    "float32")
  local bincount = tf.layers.sparse_bincount(graph, {
    indices = indices, values = values, dense_shape = shape, size = 2,
    weights = weights,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bincount.output })
  assert_eq(result[1]:shape()[1], 2)
  session:close()
end)

test("builds sparse min/max and string split V2 layers", function()
  local graph = tf.Graph.new()
  local a_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "layer_ssm_a_i",
    "int64")
  local a_values = tf.constant(graph, { 1, 2 }, "layer_ssm_a_v", "float32")
  local b_indices = tf.constant(graph, { { 0, 0 } }, "layer_ssm_b_i", "int64")
  local b_values = tf.constant(graph, { 3 }, "layer_ssm_b_v", "float32")
  local minimum = tf.layers.sparse_sparse_minimum(graph, {
    a_indices = a_indices, a_values = a_values, a_shape = { 2, 2 },
    b_indices = b_indices, b_values = b_values, b_shape = { 2, 2 },
  })
  local maximum = tf.layers.sparse_sparse_maximum(graph, {
    a_indices = a_indices, a_values = a_values, a_shape = { 2, 2 },
    b_indices = b_indices, b_values = b_values, b_shape = { 2, 2 },
  })
  local split = tf.layers.string_split_v2(graph,
    tf.constant(graph, { "a,b,c" }, "layer_ssm_text", "string"),
    { separator = ",", maxsplit = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { minimum.outputs[2], maximum.outputs[2],
    split.outputs[2] })
  assert_true(math.abs(result[1]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 3) < 1e-6)
  assert_eq(result[3]:totable()[2], "b,c")
  session:close()
end)

test("builds dense_count_sparse_output layer", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 2 }, "layer_dcso_values",
    "int32")
  local weights = tf.constant(graph, { 1, 1, 1 }, "layer_dcso_weights",
    "int64")
  local counted = tf.layers.dense_count_sparse_output(graph, {
    values = values, weights = weights, output_type = "int64",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { counted.outputs[2] })
  assert_eq(result[1]:totable()[1], 1)
  session:close()
end)

test("builds random_uniform_int layer", function()
  local graph = tf.Graph.new()
  local sampled = tf.layers.random_uniform_int(graph, {
    shape = { 4 }, minval = 1, maxval = 4, dtype = "int32", seed = 7,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sampled.output })
  assert_eq(result[1]:dtype(), "int32")
  for index = 1, 4 do
    local value = result[1]:totable()[index]
    assert_true(value >= 1 and value < 4)
  end
  session:close()
end)

test("builds gamma grad and stateless multinomial layers", function()
  local graph = tf.Graph.new()
  local alpha = tf.constant(graph, { 2, 3 }, "layer_rgg_alpha", "float32")
  local sample = tf.constant(graph, { 1.5, 2.5 }, "layer_rgg_sample",
    "float32")
  local grad = tf.layers.random_gamma_grad(graph, {
    alpha = alpha, sample = sample,
  })
  local logits = tf.constant(graph, { { 1, 2, 3 } }, "layer_sm_logits",
    "float32")
  local sampled = tf.layers.stateless_multinomial(graph, {
    logits = logits, num_samples = 3, seed = { 1, 2 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { grad.output, sampled.output })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "1,3")
  session:close()
end)

test("builds strided slice update and padded decode layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, 2, 3, 4 }, "layer_ssu_input",
    "float32")
  local value = tf.constant(graph, { 8, 9 }, "layer_ssu_value", "float32")
  local updated = tf.layers.tensor_strided_slice_update(graph, {
    input = input, begin = { 1 }, finish = { 3 }, strides = { 1 },
    value = value,
  })
  local bytes = tf.constant(graph, string.char(1, 2), "layer_dpr_bytes",
    "string")
  local decoded = tf.layers.decode_padded_raw(graph, bytes, {
    fixed_length = 2, out_type = "uint8",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { updated.output, decoded.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,8,9,4")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2")
  session:close()
end)

test("builds resize bicubic and scale-translate gradient layers", function()
  local graph = tf.Graph.new()
  local original = tf.ones(graph, { 1, 2, 2, 1 }, "layer_rsg_original",
    "float32")
  local grads = tf.ones(graph, { 1, 4, 4, 1 }, "layer_rsg_grads", "float32")
  local bicubic = tf.layers.resize_bicubic_grad(graph, {
    grads = grads, original_image = original,
  })
  local scaled = tf.layers.scale_and_translate_grad(graph, {
    grads = tf.ones(graph, { 1, 2, 2, 1 }, "layer_rsg_same", "float32"),
    original_image = original, scale = { 1, 1 }, translation = { 0, 0 },
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bicubic.output, scaled.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("builds dense/sparse count and stateless random layers", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 0, 1 }, { 1, 0 } },
    "layer_scso_indices", "int64")
  local values = tf.constant(graph, { 1, 2, 2 }, "layer_scso_values",
    "int32")
  local dense_shape = tf.constant(graph, { 2, 2 }, "layer_scso_shape",
    "int64")
  local counted = tf.layers.sparse_count_sparse_output(graph, {
    indices = indices, values = values, dense_shape = dense_shape,
    weights = { 1, 1, 1 }, output_type = "int64",
  })
  local shuffled = tf.layers.random_index_shuffle(graph, {
    index = tf.constant(graph, 0, "layer_ris_index", "int64"),
    seed = { 1, 2, 3 }, max_index = 10,
  })
  local bounded = tf.layers.stateless_random_uniform_int(graph, {
    shape = { 3 }, seed = { 1, 2 }, minval = 1, maxval = 4,
  })
  local seed = tf.constant(graph, { 1, 2 }, "layer_sr_seed", "int32")
  local pair = tf.stateless_random_get_key_counter(graph, seed, "layer_sr_key")
  local alg = tf.stateless_random_get_alg(graph, "layer_sr_alg")
  local uniform = tf.layers.stateless_random_uniform_v2(graph, {
    shape = { 2 }, key = pair[1], counter = pair[2], alg = alg,
    dtype = "float32",
  })
  local normal = tf.layers.stateless_random_normal_v2(graph, {
    shape = { 2 }, key = pair[1], counter = pair[2], alg = alg,
    dtype = "float32",
  })
  local truncated = tf.layers.stateless_random_truncated_normal_v2(graph, {
    shape = { 2 }, key = pair[1], counter = pair[2], alg = alg,
    dtype = "float32",
  })
  local full_int = tf.layers.stateless_random_uniform_full_int_v2(graph, {
    shape = { 2 }, key = pair[1], counter = pair[2], alg = alg,
    dtype = "int32",
  })
  local gamma = tf.layers.stateless_random_gamma_v3(graph, {
    shape = { 2 }, key = pair[1], counter = pair[2], alg = alg,
    alpha = tf.constant(graph, { 2, 2 }, "layer_sr_alpha", "float32"),
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { counted.outputs[2], shuffled.output,
    bounded.output, uniform.output, normal.output, truncated.output,
    full_int.output, gamma.output })
  assert_eq(result[1]:totable()[1], 1)
  assert_eq(result[3]:dtype(), "int32")
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(table.concat(result[8]:shape(), ","), "2")
  session:close()
end)

test("builds mirror_pad_grad layer", function()
  local graph = tf.Graph.new()
  local padded = tf.ones(graph, { 5 }, "layer_mpg_input", "float32")
  local grad = tf.layers.mirror_pad_grad(graph, {
    input = padded, paddings = { { 0, 2 } }, mode = "REFLECT",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { grad.output })
  assert_eq(table.concat(result[1]:totable(), ","), "2,2,1")
  session:close()
end)

test("builds conjugate, bitcount, diff, and special layers", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { { 1 } }, "layer_ct_real", "float32")
  local imag = tf.constant(graph, { { 2 } }, "layer_ct_imag", "float32")
  local complex_input = tf.complex_tensor(graph, real, imag, "layer_ct_in")
  local transposed = tf.layers.conjugate_transpose(graph, complex_input,
    { perm = { 1, 0 } })
  local bits = tf.layers.population_count(graph,
    tf.constant(graph, { 7 }, "layer_pc_in", "int32"))
  local diff = tf.layers.list_diff(graph,
    tf.constant(graph, { 1, 2, 3 }, "layer_ld_x", "int32"),
    tf.constant(graph, { 2 }, "layer_ld_y", "int32"))
  local igamma = tf.layers.igamma_grad_a(graph,
    tf.constant(graph, { 2 }, "layer_iga_a", "float32"),
    tf.constant(graph, { 1 }, "layer_iga_x", "float32"))
  local dawsn = tf.layers.dawsn(graph,
    tf.constant(graph, { 0 }, "layer_dawsn_x", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { transposed.output, bits.output,
    diff.outputs[1], igamma.output, dawsn.output })
  assert_true(math.abs(result[1]:totable()[1][1].imag + 2) < 1e-5)
  assert_eq(result[2]:totable()[1], 3)
  assert_eq(table.concat(result[3]:totable(), ","), "1,3")
  assert_eq(table.concat(result[4]:shape(), ","), "1")
  assert_true(math.abs(result[5]:totable()[1]) < 1e-6)
  session:close()
end)

test("builds partition, stitch, concat, and fingerprint layers", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { 1, 2, 3 }, "layer_dp_data", "int32")
  local split = tf.layers.dynamic_partition(graph, data, {
    partitions = tf.constant(graph, { 0, 1, 0 }, "layer_dp_parts", "int32"),
    num_partitions = 2,
  })
  local stitch = tf.layers.dynamic_stitch(graph, {
    indices = {
      tf.constant(graph, { 0, 1 }, "layer_ds_i1", "int32"),
      tf.constant(graph, { 2 }, "layer_ds_i2", "int32"),
    },
    data = {
      tf.constant(graph, { 1, 2 }, "layer_ds_v1", "int32"),
      tf.constant(graph, { 3 }, "layer_ds_v2", "int32"),
    },
  })
  local concat = tf.layers.parallel_concat(graph, {
    values = {
      tf.constant(graph, { 1, 2 }, "layer_pc_v1", "int32"),
      tf.constant(graph, { 3, 4 }, "layer_pc_v2", "int32"),
    },
    shape = { 4 },
  })
  local printed = tf.layers.fingerprint(graph,
    tf.constant(graph, { 1, 2 }, "layer_fp_data", "int32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { split.outputs[1], stitch.output,
    concat.output, printed.output })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2,3")
  assert_eq(table.concat(result[3]:totable(), ","), "1,2,3,4")
  assert_eq(result[4]:dtype(), "uint8")
  session:close()
end)

test("builds special unary and LRN gradient layers", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "layer_su_one", "float32")
  local zero = tf.constant(graph, { 0 }, "layer_su_zero", "float32")
  local expint = tf.layers.expint(graph, one)
  local fcos = tf.layers.fresnel_cos(graph, zero)
  local fsin = tf.layers.fresnel_sin(graph, zero)
  local spence = tf.layers.spence(graph, one)
  local image = tf.ones(graph, { 1, 2, 2, 2 }, "layer_lrng_image", "float32")
  local lrn_grad = tf.layers.lrn_grad(graph, {
    input_grads = image, input_image = image, output_image = image,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { expint.output, fcos.output, fsin.output,
    spence.output, lrn_grad.output })
  assert_true(result[1]:totable()[1] == result[1]:totable()[1])
  assert_true(math.abs(result[2]:totable()[1]) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-5)
  assert_true(result[4]:totable()[1] == result[4]:totable()[1])
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,2")
  session:close()
end)

test("builds quantize_and_dequantize_v4 layer", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0.5, -0.5 }, "layer_qdq_input",
    "float32")
  local minimum = tf.constant(graph, -1, "layer_qdq_min", "float32")
  local maximum = tf.constant(graph, 1, "layer_qdq_max", "float32")
  local quantized = tf.layers.quantize_and_dequantize_v4(graph, {
    input = input, input_min = minimum, input_max = maximum,
    range_given = true,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { quantized.output })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 0.02)
  session:close()
end)

test("builds QDQ V3 and fake-quant gradient layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0.5, -0.5 }, "layer_q3_input",
    "float32")
  local minimum = tf.constant(graph, -1, "layer_q3_min", "float32")
  local maximum = tf.constant(graph, 1, "layer_q3_max", "float32")
  local quantized = tf.layers.quantize_and_dequantize_v3(graph, {
    input = input, input_min = minimum, input_max = maximum, num_bits = 8,
    range_given = true,
  })
  local gradients = tf.ones(graph, { 2 }, "layer_fq_grads", "float32")
  local args_grad = tf.layers.fake_quant_with_min_max_args_gradient(graph, {
    gradients = gradients, inputs = input, min = -1, max = 1,
  })
  local vars_grad = tf.layers.fake_quant_with_min_max_vars_gradient(graph, {
    gradients = gradients, inputs = input, min = minimum, max = maximum,
  })
  local per_channel =
    tf.layers.fake_quant_with_min_max_vars_per_channel_gradient(graph, {
      gradients = gradients, inputs = input,
      min = tf.constant(graph, { -1, -1 }, "layer_fq_min_vec", "float32"),
      max = tf.constant(graph, { 1, 1 }, "layer_fq_max_vec", "float32"),
    })
  local session = tf.Session.new(graph)
  local result = session:run({}, { quantized.output, args_grad.output,
    vars_grad.outputs[1], per_channel.outputs[3] })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 0.02)
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "2")
  assert_eq(result[4]:dtype(), "float32")
  session:close()
end)

test("builds decode compressed and JSON example layers", function()
  local graph = tf.Graph.new()
  local decoded = tf.layers.decode_compressed(graph,
    tf.constant(graph, "abc", "layer_dc_data", "string"),
    { compression_type = "" })
  local binary = tf.layers.decode_json_example(graph,
    tf.constant(graph, '{"features":{"feature":{}}}', "layer_dj_json", "string"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { decoded.output, binary.output })
  assert_eq(result[1]:totable(), "abc")
  assert_eq(result[2]:dtype(), "string")
  session:close()
end)

test("builds data format, norm, tile grad, and numerics layers", function()
  local graph = tf.Graph.new()
  local dims = tf.constant(graph, { 0, 1, 2, 3 }, "layer_df_dims", "int32")
  local mapped = tf.layers.data_format_dim_map(graph, dims,
    { src_format = "NHWC", dst_format = "NCHW" })
  local permuted = tf.layers.data_format_vec_permute(graph,
    tf.constant(graph, { 1, 2, 3, 4 }, "layer_df_vec", "int32"),
    { src_format = "NHWC", dst_format = "NCHW" })
  local norm = tf.layers.euclidean_norm(graph,
    tf.constant(graph, { { 3, 4 } }, "layer_en_matrix", "float32"),
    { axes = { 1 } })
  local tile_grad = tf.layers.tile_grad(graph,
    tf.ones(graph, { 4 }, "layer_tg_input", "float32"),
    { multiples = { 2 } })
  local checked = tf.layers.check_numerics_v2(graph,
    tf.constant(graph, { 1 }, "layer_cn_input", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { mapped.output, permuted.output, norm.output,
    tile_grad.output, checked.output })
  assert_eq(table.concat(result[1]:totable(), ","), "0,2,3,1")
  assert_eq(table.concat(result[2]:totable(), ","), "1,4,2,3")
  assert_true(math.abs(result[3]:totable()[1] - 5) < 1e-6)
  assert_eq(table.concat(result[4]:totable(), ","), "2,2")
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("builds accumulate_n_v2 and mfcc layers", function()
  local graph = tf.Graph.new()
  local sum = tf.layers.accumulate_n_v2(graph, {
    inputs = {
      tf.constant(graph, { 1, 2 }, "layer_anv_a", "float32"),
      tf.constant(graph, { 3, 4 }, "layer_anv_b", "float32"),
    },
    shape = { 2 },
  })
  local spectrogram = tf.ones(graph, { 1, 1, 16 }, "layer_mfcc_spec",
    "float32")
  local coeffs = tf.layers.mfcc(graph, spectrogram, {
    sample_rate = 16000, filterbank_channel_count = 4,
    dct_coefficient_count = 2,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum.output, coeffs.output })
  assert_eq(table.concat(result[1]:totable(), ","), "4,6")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,2")
  session:close()
end)

test("builds inv_grad, QDQ V4 grad, and QDQ V2 layers", function()
  local graph = tf.Graph.new()
  local y = tf.constant(graph, { 2 }, "layer_inv_y", "float32")
  local dy = tf.ones(graph, { 1 }, "layer_inv_dy", "float32")
  local inv = tf.layers.inv_grad(graph, { y = y, dy = dy })
  local input = tf.constant(graph, { 0.5, -0.5 }, "layer_q2_input",
    "float32")
  local minimum = tf.constant(graph, -1, "layer_q2_min", "float32")
  local maximum = tf.constant(graph, 1, "layer_q2_max", "float32")
  local q2 = tf.layers.quantize_and_dequantize_v2(graph, {
    input = input, input_min = minimum, input_max = maximum,
    range_given = true,
  })
  local q4_grad = tf.layers.quantize_and_dequantize_v4_grad(graph, {
    gradients = tf.ones(graph, { 2 }, "layer_q4_grads", "float32"),
    input = input, input_min = minimum, input_max = maximum,
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { inv.output, q2.output, q4_grad.outputs[1] })
  assert_true(math.abs(result[1]:totable()[1] + 4) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 0.5) < 0.02)
  assert_eq(table.concat(result[3]:shape(), ","), "2")
  session:close()
end)

test("builds dilation2d and gradient layers", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "layer_d2_input", "float32")
  local filter = tf.ones(graph, { 2, 2, 1 }, "layer_d2_filter", "float32")
  local output = tf.layers.dilation2d(graph, {
    input = input, filter = filter, strides = { 1, 1, 1, 1 },
    rates = { 1, 1, 1, 1 }, padding = "VALID",
  })
  local grad_input = tf.layers.dilation2d_backprop_input(graph, {
    input = input, filter = filter, out_backprop = output.output,
    strides = { 1, 1, 1, 1 }, rates = { 1, 1, 1, 1 }, padding = "VALID",
  })
  local grad_filter = tf.layers.dilation2d_backprop_filter(graph, {
    input = input, filter = filter, out_backprop = output.output,
    strides = { 1, 1, 1, 1 }, rates = { 1, 1, 1, 1 }, padding = "VALID",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { output.output, grad_input.output,
    grad_filter.output })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2,1")
  session:close()
end)
