local tf = require("tensorflow")

test("batches datasets without shuffling", function()
  local dataset = tf.data.Dataset.new({ 1, 2, 3, 4, 5 }, { 10, 20, 30, 40,
    50 }):batch(2)
  local batches = {}
  for batch in dataset:each() do batches[#batches + 1] = batch end
  assert_eq(#batches, 3)
  assert_eq(#batches[1].x, 2)
  assert_eq(batches[1].x[2], 2)
  assert_eq(batches[2].y[1], 30)
  assert_eq(#batches[3].x, 1)
end)

test("shuffles deterministically with a seed", function()
  local first = tf.data.Dataset.new({ 1, 2, 3, 4 }):shuffle(5):batch(4)
  local second = tf.data.Dataset.new({ 1, 2, 3, 4 }):shuffle(5):batch(4)
  local first_batch = first:each()()
  local second_batch = second:each()()
  local a = first_batch.x
  local b = second_batch.x
  assert_eq(table.concat(a, ","), table.concat(b, ","))
end)

test("validates dataset arguments", function()
  assert_error(function() tf.data.Dataset.new({ 1 }, { 1, 2 }) end, "length")
  local dataset = tf.data.Dataset.new({ 1 })
  assert_error(function() dataset:batch(0) end, "positive")
end)

test("splits datasets into train and validation partitions", function()
  local train, validation = tf.data.Dataset.new({ 1, 2, 3, 4 },
    { 10, 20, 30, 40 }):split(0.75)
  assert_eq(train:size(), 3)
  assert_eq(validation:size(), 1)
  local batch = train:each()()
  assert_eq(batch.y[3], 30)
end)

test("repeats and truncates dataset iteration", function()
  local dataset = tf.data.Dataset.new({ 1, 2, 3 }):repeat_times(2):take(4):batch(2)
  local batches = {}
  for batch in dataset:each() do batches[#batches + 1] = batch end
  assert_eq(#batches, 2)
  assert_eq(#batches[2].x, 2)
  assert_eq(batches[2].x[2], 1)
end)

test("validates repeat and take counts", function()
  local dataset = tf.data.Dataset.new({ 1 })
  assert_error(function() dataset:repeat_times(0) end, "positive")
  assert_error(function() dataset:take(-1) end, "non-negative")
end)

test("drops partial batches when requested", function()
  local dataset = tf.data.Dataset.new({ 1, 2, 3, 4, 5 }):batch(2,
    { drop_last = true })
  local batches = {}
  for batch in dataset:each() do batches[#batches + 1] = batch end
  assert_eq(#batches, 2)
  assert_eq(#batches[2].x, 2)
end)

test("maps and filters dataset samples", function()
  local dataset = tf.data.Dataset.new({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
  local mapped = dataset:map(function(x, y) return x * 2, y + 1 end)
  local batch = mapped:each()()
  assert_eq(batch.x[1], 2)
  assert_eq(batch.y[1], 11)
  local filtered = dataset:filter(function(x) return x % 2 == 0 end)
  assert_eq(filtered:size(), 2)
  local filtered_batch = filtered:each()()
  assert_eq(filtered_batch.x[1], 2)
end)

test("tensor-backed Dataset batches and feeds fit_dataset", function()
  local x = tf.tensor({ { 1 }, { 2 }, { 3 }, { 4 } })
  local y = tf.tensor({ { 2 }, { 4 }, { 6 }, { 8 } })
  local dataset = tf.data.Dataset.from_tensor(x, y):batch(2):shuffle(7)
  assert_eq(dataset:size(), 4)
  local seen = 0
  local iterator = dataset:each()
  while true do
    local batch = iterator()
    if batch == nil then break end
    assert_eq(table.concat(batch.x:shape(), ","), "2,1")
    seen = seen + 1
    batch.x:destroy(); batch.y:destroy()
  end
  assert_eq(seen, 2)

  local model = tf.Sequential.new({ input_shape = { 1 } })
  model:add({ units = 1 })
  model:compile({ optimizer = { type = "sgd", learning_rate = 0.001 }, loss = "mse" })
  local clean = tf.data.Dataset.from_tensor(x, y):batch(2)
  local history = model:fit_dataset(clean, { epochs = 3 })
  assert_eq(#history.loss, 3)
  local loss = model:evaluate_dataset(clean)
  assert_true(loss >= 0)
  local prediction = model:predict_dataset(clean)
  assert_eq(prediction:shape()[1], 4)
  prediction:destroy()
  x:destroy(); y:destroy(); model:close()
end)

test("skips, concatenates, and flat-maps datasets", function()
  local skipped = tf.data.Dataset.new({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
    :skip(2):batch(2)
  local batch = skipped:each()()
  assert_eq(table.concat(batch.x, ","), "3,4")
  assert_eq(table.concat(batch.y, ","), "30,40")

  local first = tf.data.Dataset.new({ 1, 2 }, { 10, 20 })
  local second = tf.data.Dataset.new({ 3 }, { 30 })
  local joined = first:concatenate(second)
  assert_eq(joined:size(), 3)
  local all = joined:each()()
  assert_eq(table.concat(all.x, ","), "1,2,3")
  assert_eq(table.concat(all.y, ","), "10,20,30")

  local expanded = tf.data.Dataset.new({ 1, 2 }):flat_map(function(value)
    return tf.data.Dataset.new({ value, value * 10 })
  end)
  assert_eq(expanded:size(), 4)
  local values = expanded:each()()
  assert_eq(table.concat(values.x, ","), "1,10,2,20")

  assert_eq(first:cache(), first)
  assert_eq(first:prefetch(2), first)
end)

test("shards, filters, generates, and enumerates datasets", function()
  local dataset = tf.data.Dataset.new({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
  local shard = dataset:shard(1, 2)
  local shard_batch = shard:each()()
  assert_eq(table.concat(shard_batch.x, ","), "2,4")
  assert_eq(table.concat(shard_batch.y, ","), "20,40")

  local taken = dataset:take_while(function(value) return value < 3 end)
  assert_eq(table.concat(taken:each()().x, ","), "1,2")
  local skipped = dataset:skip_while(function(value) return value < 3 end)
  assert_eq(table.concat(skipped:each()().x, ","), "3,4")

  local generated = tf.data.Dataset.from_generator(function(i)
    if i > 3 then return nil end
    return i * i
  end, function(i) return i end)
  local generated_batch = generated:each()()
  assert_eq(table.concat(generated_batch.x, ","), "1,4,9")
  assert_eq(table.concat(generated_batch.y, ","), "1,2,3")

  local enumerated = dataset:enumerate():each()()
  assert_eq(enumerated.x[3].index, 3)
  assert_eq(enumerated.x[3].value, 3)
end)

test("zips, windows, unbatch, and builds from tables", function()
  local left = tf.data.Dataset.new({ 1, 2, 3 }, { 10, 20, 30 })
  local right = tf.data.Dataset.new({ 4, 5, 6 }, { 40, 50, 60 })
  local zipped = left:zip(right)
  local zipped_batch = zipped:each()()
  assert_eq(zipped_batch.x[1].left, 1)
  assert_eq(zipped_batch.x[1].right, 4)
  assert_eq(zipped_batch.y[2].left, 20)
  assert_eq(zipped_batch.y[2].right, 50)

  local windowed = left:window(2)
  local window_batch = windowed:each()()
  assert_eq(table.concat(window_batch.x[1], ","), "1,2")
  assert_eq(table.concat(window_batch.x[2], ","), "2,3")
  assert_eq(window_batch.y[2], 30)

  local single = left:batch(2):unbatch():each()()
  assert_eq(#single.x, 1)
  assert_eq(single.x[1], 1)

  local built = tf.data.Dataset.from_table({ 1, 2 }, { 3, 4 })
  assert_eq(built:size(), 2)
end)

test("pads batches, asserts cardinality, and prepends", function()
  local rows = tf.data.Dataset.new({ { 1 }, { 2, 3 }, { 4 } },
    { 10, 20, 30 })
  local padded = rows:padded_batch(2)
  local batch = padded:each()()
  assert_eq(table.concat(batch.x[1], ","), "1,0")
  assert_eq(table.concat(batch.x[2], ","), "2,3")
  assert_eq(#batch.x, 2)
  assert_eq(padded:cardinality(), 3)
  padded:assert_cardinality(3)
  assert_error(function() padded:assert_cardinality(4) end, "mismatch")

  local first = tf.data.Dataset.new({ 1 })
  local second = tf.data.Dataset.new({ 2 })
  local prepended = second:prepend(first)
  assert_eq(prepended:size(), 2)
  assert_eq(table.concat(prepended:each()().x, ","), "1,2")

  local interleaved = first:interleave(function(value)
    return tf.data.Dataset.new({ value, value * 2 })
  end)
  assert_eq(interleaved:size(), 2)
end)

test("filters, maps batches, splits, and slices datasets", function()
  local dataset = tf.data.Dataset.new({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
  local filtered = dataset:filter_map(function(value)
    if value % 2 == 0 then return value * 10 end
  end)
  assert_eq(table.concat(filtered:each()().x, ","), "20,40")

  local mapped = dataset:map_batches(function(batch)
    local x = {}
    for i, value in ipairs(batch.x) do x[i] = value * 2 end
    return { x = x, y = batch.y }
  end)
  assert_eq(table.concat(mapped:each()().x, ","), "2,4,6,8")

  local left, right = dataset:split_at(2)
  assert_eq(table.concat(left:each()().x, ","), "1,2")
  assert_eq(table.concat(right:each()().x, ","), "3,4")

  assert_eq(table.concat(dataset:head(2):each()().x, ","), "1,2")
  assert_eq(table.concat(dataset:tail(2):each()().x, ","), "3,4")
end)

test("slices and repeats tensor datasets", function()
  local x = tf.tensor({ { 1 }, { 2 }, { 3 }, { 4 } })
  local base = tf.data.Dataset.from_tensor(x)
  local head = tf.data.Dataset.from_tensor(x):head(2):each()().x:totable()
  assert_eq(#head, 2)
  assert_eq(head[1][1], 1)
  assert_eq(head[2][1], 2)
  local tail = tf.data.Dataset.from_tensor(x):tail(2):each()().x:totable()
  assert_eq(tail[1][1], 3)
  assert_eq(tail[2][1], 4)
  local skipped = tf.data.Dataset.from_tensor(x):skip(2):each()().x:totable()
  assert_eq(skipped[1][1], 3)
  assert_eq(skipped[2][1], 4)
  local repeated = tf.data.Dataset.from_tensor(x):repeat_times(2):each()().x:totable()
  assert_eq(#repeated, 4)
  local train, validation = base:split(0.5)
  assert_eq(train:size(), 2)
  assert_eq(validation:size(), 2)
  x:destroy()
end)

test("supports dataset sample access, for_each, and reduce", function()
  local dataset = tf.data.Dataset.new(
    { { 1 }, { 2 }, { 3 } }, { 10, 20, 30 })
  local first = dataset:first()
  local last = dataset:last()
  local middle = dataset:get(2)
  assert_eq(first.x[1], 1)
  assert_eq(first.y, 10)
  assert_eq(middle.x[1], 2)
  assert_eq(middle.y, 20)
  assert_eq(last.x[1], 3)
  assert_eq(last.y, 30)

  local visited = 0
  local seen = 0
  local seen_y = 0
  local count = dataset:batch(2):for_each(function(batch)
    visited = visited + #batch.x
    for index = 1, #batch.x do
      seen = seen + batch.x[index][1]
      seen_y = seen_y + batch.y[index]
    end
  end)
  assert_eq(count, 2)
  assert_eq(visited, 3)
  assert_eq(seen, 6)
  assert_eq(seen_y, 60)

  local total = dataset:batch(2):reduce(function(accumulator, batch)
    for index = 1, #batch.y do accumulator = accumulator + batch.y[index] end
    return accumulator
  end, 0)
  assert_eq(total, 60)
end)

test("collects dataset samples and evaluates predicates", function()
  local dataset = tf.data.Dataset.new(
    { { 1 }, { 2 }, { 3 } }, { 10, 20, 30 }):batch(2)
  local xs, ys = dataset:collect()
  assert_eq(#xs, 3)
  assert_eq(xs[2][1], 2)
  assert_eq(ys[3], 30)
  assert_true(dataset:any(function(x, y) return x[1] == 2 and y == 20 end))
  assert_true(not dataset:any(function(x) return x[1] > 5 end))
  assert_true(dataset:all(function(x) return x[1] >= 1 end))
  assert_true(not dataset:all(function(x) return x[1] > 1 end))
  local found, found_y, position = dataset:find(function(x)
    return x[1] == 3
  end)
  assert_eq(found[1], 3)
  assert_eq(found_y, 30)
  assert_eq(position, 3)
  assert_eq(dataset:count(function(x) return x[1] % 2 == 1 end), 2)
end)
