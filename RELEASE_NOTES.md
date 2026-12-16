# tensorflow-lua 3.2.0

Native LuaJIT bindings for the TensorFlow C API.

3.2.0 is an additive feature release over 3.1.0:

- **Signal processing.** `tf.signal.spectrogram`, `power_to_db`,
  `amplitude_to_db`, `log_mel_spectrogram`, and `mfccs`, plus eager
  `Context` equivalents.
- **Datasets.** `Dataset:filter_map`, `map_batches`, `split_at`, `head`, and
  `tail`; `TensorDataset:repeat_times`, `skip`, `head`, `tail`, and `split`.
- **Metrics and losses.** `tf.metrics.cosine_similarity`,
  `mean_pairwise_squared_error`, `logcosh`, `sigmoid_focal_cross_entropy`, and
  `contrastive_loss`; `tf.losses.categorical_cross_entropy`,
  `binary_focal_cross_entropy`, `sparse_categorical_cross_entropy`,
  `sigmoid_cross_entropy`, and `kl_divergence`.
- **Quantization.** `tf.quantize`, `dequantize`, `fake_quant_with_min_max_args`,
  `fake_quant_with_min_max_vars`, and the per-channel variant, with eager
  equivalents.
- **IO.** `tf.io.read_file`, `write_file`, `matching_files`, `encode_base64`,
  and `decode_base64`, plus eager file and image helpers.
- **Debugging.** `tf.debugging.assert_equal`, `assert_near`, `assert_positive`,
  `assert_non_negative`, `assert_less`, `assert_greater`, `assert_less_equal`,
  `assert_rank`, `assert_shapes`, and `assert_integer`, plus eager forms.
- **Convolutions, pooling, and training ops.** `tf.nn.conv1d`, `conv3d`,
  `conv3d_transpose`, `max_pool3d`, and `avg_pool3d`, plus 2-D/3-D gradient
  ops, `fused_batch_norm`/`_v3`/`_grad`, `ctc_loss`/`ctc_greedy_decoder`/
  `ctc_beam_search_decoder`, and `nce_loss`/`sampled_softmax_loss`.
- **String and shape helpers.** `tf.unicode_script`,
  `unicode_decode_with_offsets`, `unsorted_segment_join`, `tf.rank`,
  `tf.size`, and `tf.ensure_shape`, plus `tf.layers.string_length`, `substr`,
  `string_join`, `regex_replace`, `as_string`, `string_lower`, `string_upper`,
  `string_strip`, `reduce_join`, `ngrams`, `string_format`, `string_to_number`,
  `string_to_hash_bucket_fast`, `unicode_encode`, `unicode_decode`, and
  `regex_full_match`/`string_to_hash_bucket_strong`.
- **Stateless random.** `tf.stateless_random_binomial`,
  `stateless_truncated_normal`, and `stateless_shuffle`.
- **`tf.layers` building blocks.** Activations (`relu`, `relu6`, `leaky_relu`,
  `elu`, `selu`, `softplus`, `swish`, `mish`, `hard_sigmoid`, `hard_swish`),
  normalization (`group_normalization`, `instance_normalization`,
  `local_response_normalization`, `rms_normalization`,
  `weight_normalization`, `spectral_normalization`), regularizers, and
  parameter helpers (`bias`, `scale_parameter`, `center`).
- **`tf.layers` tensor ops.** Reductions, indexing (`argmax`, `argmin`,
  `cumsum`, `cumprod`, `sort`), shape ops (`expand_dims`, `squeeze`,
  `transpose`, `split`, `stack`, `tile`, `gather`, `one_hot`, `pad`,
  `reverse`, `rank`, `size`), constructors (`range`, `linspace`, `eye`,
  `fill`, `zeros_like`, `ones_like`), masking, image geometry (crops, flips,
  adjustments, resizes, non-max suppression), slicing/scatter, and FFT ops.
- **Complex and FFT ops.** `tf.complex_tensor`, `tf.conj`, `tf.complex_abs`,
  eager `Context:complex`/`conj`, and `tf.layers.fft`, `ifft`, `fft2d`,
  `ifft2d`, `fft3d`, `ifft3d`, `irfft`, `irfft2d`, `ifftshift`, and `angle`.
- **Bitwise ops.** `tf.bitwise_and`, `bitwise_or`, `bitwise_xor`,
  `left_shift`, `right_shift`, and `invert`, with eager and `tf.layers`
  equivalents.
- **Math and special functions.** Hyperbolic and inverse-trig wrappers
  (`sinh`, `cosh`, `asinh`, `acosh`, `atanh`), additional trig/rounding
  helpers (`sin`, `cos`, `tan`, `acos`, `asin`, `atan`, `round`, `rsqrt`,
  `reciprocal`, `square`, `log1p`, `expm1`), and special functions (`lbeta`,
  `lgamma`, `digamma`, `erfinv`, `ndtri`, `zeta`, `igamma`, `igammac`,
  `polygamma`, `betainc`, Bessel family).
- 542 dependency-free tests.

# tensorflow-lua 3.1.0

Native LuaJIT bindings for the TensorFlow C API.

3.1.0 is an additive feature release over 3.0.0:

- **1-D convolutions.** `tf.layers.depthwise_conv1d`,
  `tf.layers.separable_conv1d`, `tf.layers.conv1d_transpose`, plus eager
  depthwise/separable `Context` equivalents.
- **Eager math and losses.** `nextafter`, `lbeta`, `monotonic`, `log_sigmoid`,
  moments, NN loss helpers, LRN/lookup/softmax cross-entropy.
- **Images.** JPEG coding, crops, flips, adjustments, random image operations.
- **Datasets.** `padded_batch`, `cardinality`, `unbatch`, `zip`, `window`,
  `from_table`, `shard`, generator/enumerate filters, `skip`, `concatenate`,
  `flat_map`, `cache`, and `prefetch`.
- 462 tests passing.

# tensorflow-lua 3.0.0

Native LuaJIT bindings for the TensorFlow C API.

3.0.0 is the first major release since 2.0.0 and the first release after
v2.8.0. It consolidates the 2.9.0 cycle — 424 commits prepared as 2.9.0 but
never tagged or published — and marks the API-stability milestone for the
documented surface built across the 2.x line. The major number is a
stability/milestone statement, not a breaking API redesign: no documented API
was removed, renamed, or given a new required argument in this release.

## Highlights

- **Graph and eager coverage.** Graph operations and eager `Context`
  equivalents expanded across math, linear algebra, FFT, image, signal,
  string, random, segment, and sparse-segment families, including matrix
  decompositions, PNG/JPEG codecs, audio spectrograms, window functions,
  non-max suppression, and stateless random ops.
- **Training.** Seven optimizers join the trainer (`amsgrad`, `nadam`, `radam`,
  `lion`, `yogi`, `lamb`, `lookahead`), with decoupled `weight_decay` across
  the existing optimizers, exponential moving averages, gradient accumulation,
  precomputed-gradient application, clipping helpers, additional callbacks,
  and native learning-rate schedules.
- **Layers and metrics.** Zero-padding, cropping, upsampling, noise/dropout,
  merge, global-pool, identity, and scale layers arrived alongside more than
  thirty metrics covering error, ranking, classification, and probabilistic
  evaluation.
- **Graph introspection.** `Graph:node_def`/`op_def`, `version_def`,
  `attribute_proto`, `debug_string`, `version_info`, function metadata, and
  `tf.registered_ops` expose graph metadata that previously required C.
- **Checkpointing.** `tf.checkpoint_metadata` reports dtype, shape, and byte
  size per variable; `tf.load_checkpoint` validates portable checkpoint tensor
  shapes; `Saver` exposes metadata and rejects missing or duplicate variable
  names.
- **Losses and ops.** Fifteen loss functions, scalar-tensor attribute decoding,
  `top_k`/`in_top_k`, scatter/boolean-mask/depth-space ops, `batch_dims` for
  gather, and `transpose_a`/`transpose_b` for `tf.matmul`.
- **GraphDef import.** `default_device`, `uniquify_names`, `uniquify_prefix`,
  and the related prefix options control imported graph placement and naming.

The complete addition list is in the
[changelog](https://github.com/numeric-lua/tensorflow-lua/blob/v3.0.0/CHANGELOG.md).

## Why 3.0.0

The 2.9.0 line was prepared but never released: it has no Git tag, GitHub
Release, or LuaRocks artifact. Its planned work ships here as 3.0.0, which also
sets the compatibility baseline for the next major cycle. Treat 3.0.0 as the
successor to 2.8.0, not to an installable 2.9.0.

## Compatibility and migration

- **No documented API removals.** Every function documented for 2.8.0 remains
  documented in 3.0.0. The documented surface is a superset; `tf.matmul` only
  gained an optional trailing `opts` table. Code that uses documented 2.8.0
  APIs should run unchanged after the version pin is updated.
- **No 2.9.0 artifact to migrate from.** Replace any reference to `2.9.0` or
  `tensorflow-lua-2.9.0-1.rockspec` with `3.0.0` and
  `tensorflow-lua-3.0.0-1.rockspec`.
- **Stricter runtime validation.** Two existing paths now reject malformed
  input instead of proceeding: `tf.load_checkpoint` checks portable checkpoint
  tensor shapes, and `Saver` rejects duplicate or missing variable names.
  Code with valid checkpoints is unaffected.
- **Stability policy.** Per
  [docs/stability.md](https://github.com/numeric-lua/tensorflow-lua/blob/v3.0.0/docs/stability.md),
  future 3.x minor releases add APIs without removing documented functions;
  removals require a new major version and a deprecation cycle. The
  experimental `tf.eager` surface remains experimental and may change in minor
  releases.
- **Platform requirements are unchanged.** LuaJIT 2.1 on Linux x86-64 with
  libtensorflow 2.16.2, 2.18.0, or 2.18.1; no new mandatory Lua rocks.

## Verification

- 447 dependency-free tests;
- full suite run against the checkout's libtensorflow 2.18.0;
- `./scripts/lint.sh` reports 0 errors;
- `./scripts/package.sh tensorflow-lua-3.0.0-1.rockspec` installs the versioned
  rock into a fresh tree;
- CI matrix remains Ubuntu 22.04/24.04 with libtensorflow 2.16.2/2.18.0/2.18.1.

## Limits

Linux x86-64 CPU; no GPU placement; no official SavedModel export; composed
Conv3D is slower than a fused kernel. libtensorflow 2.19/2.20 are unsupported
because Google stopped publishing Linux x86-64 C archives after 2.18.

## Install

```sh
./scripts/fetch_libtensorflow.sh
./scripts/test.sh
luarocks --lua-version=5.1 make tensorflow-lua-3.0.0-1.rockspec
```
