# Model builder

`ModelBuilder` creates layers from a description. Use it to count parameters
and to check that a weight file fits an architecture.

It is not for inference. A transformer built here holds the right layers but
has no residual connections, and calling it raises an error.

## Build a transformer

```python
from weightlab import ModelBuilder, create_transformer_spec

builder = ModelBuilder()
builder.build_from_spec(create_transformer_spec(
    vocab_size=50257, hidden_size=768, num_layers=12,
    num_heads=12, intermediate_size=3072, max_seq_len=1024,
))
print(builder.get_model_info()["total_parameters"])   # 162250752
```

This is more than the 124 million of GPT-2, because the output layer has its
own weights here. Position embeddings are not included.

## Check weights against it

```python
from weightlab import TensorEngine

weights = TensorEngine().load_safetensors("model.safetensors")
report = builder.load_weights(weights, strict=False)
print(report["loaded_count"], report["missing_keys"], report["shape_mismatches"])
```

| Key | Meaning |
|---|---|
| `loaded_count` | Tensors that fit and were loaded |
| `missing_keys` | Expected by the model, not in the file |
| `unexpected_keys` | In the file, not expected by the model |
| `shape_mismatches` | Right name, wrong shape |

With `strict=True`, the default, any problem raises an error.

Names must match exactly. The transformer uses `embedding`, `layer0_ln1`,
`layer0_attention`, `layer0_ln2`, `layer0_mlp_fc1`, `layer0_mlp_fc2`,
`final_ln` and `lm_head`. Rename the tensors of other formats first.

## Describe your own layers

```python
from weightlab import LayerSpec, ModelBuilder, ModelSpec

spec = ModelSpec("classifier", "custom", layers=[
    LayerSpec("fc1", "linear", {"in_features": 768, "out_features": 512}),
    LayerSpec("act", "gelu", {}),
    LayerSpec("fc2", "linear", {"in_features": 512, "out_features": 10}),
])
model = ModelBuilder().build_from_spec(spec)
```

Layers run one after the other. A layer name cannot contain a dot.

| Type | Required parameters | Optional |
|---|---|---|
| `linear` | `in_features`, `out_features` | `bias` |
| `conv2d` | `in_channels`, `out_channels`, `kernel_size` | `stride`, `padding`, `bias` |
| `layernorm` | `normalized_shape` | `eps` |
| `embedding` | `num_embeddings`, `embedding_dim` | |
| `multihead_attention` | `embed_dim`, `num_heads` | `dropout`, `batch_first` |
| `gelu`, `relu` | | |
| `dropout` | | `p` |

## Other methods

| Method | Does |
|---|---|
| `detect_missing_tensors(expected, weights)` | Lists expected names that are missing |
| `detect_corrupted_tensors(weights)` | Lists tensors that are empty or contain NaN or Inf |
| `save_model(path)`, `load_model(path)` | Saves and loads the model with its description |
