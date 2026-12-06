# Model Builder

Reconstruct models from architecture specifications and load weights.

## Classes

### `ModelBuilder(device: str = "cuda")`

```python
from weightlab import ModelBuilder, create_transformer_spec

builder = ModelBuilder(device="cuda")
```

### `ModelSpec`

Complete model specification:

```python
ModelSpec(
    name: str,
    architecture: str,      # "transformer", "custom"
    layers: List[LayerSpec],
    config: Dict[str, Any]  # Hyperparameters
)
```

### `LayerSpec`

Individual layer specification:

```python
LayerSpec(
    name: str,              # Unique layer name (no dots!)
    type: str,              # Layer type
    params: Dict[str, Any], # Constructor arguments
    weight_names: List[str] # Expected weight names
)
```

## Supported Layer Types

| Type | Params | Weight Names |
|------|--------|--------------|
| `linear` | `in_features`, `out_features`, `bias` | `weight`, `bias` |
| `conv2d` | `in_channels`, `out_channels`, `kernel_size`, `stride`, `padding`, `bias` | `weight`, `bias` |
| `layernorm` | `normalized_shape`, `eps` | `weight`, `bias` |
| `embedding` | `num_embeddings`, `embedding_dim` | `weight` |
| `multihead_attention` | `embed_dim`, `num_heads`, `dropout`, `batch_first` | `in_proj_weight`, `in_proj_bias`, `out_proj.weight`, `out_proj.bias` |
| `gelu` | - | - |
| `relu` | - | - |
| `dropout` | `p` | - |

## Build Transformer from Spec

```python
spec = create_transformer_spec(
    vocab_size=50257,
    hidden_size=768,
    num_layers=12,
    num_heads=12,
    intermediate_size=3072,
    max_seq_len=1024
)

model = builder.build_from_spec(spec)
print(builder.get_model_info())
# {'total_parameters': 124M, 'trainable_parameters': 124M, 'layers': 50, 'device': 'cuda'}
```

## Load Weights with Report

```python
# Load generated/pretrained weights
weights = engine.load_safetensors("weights.safetensors")

result = builder.load_weights(weights, strict=False)

print(f"Loaded: {result['loaded_count']}")
print(f"Missing: {len(result['missing_keys'])}")
print(f"Unexpected: {len(result['unexpected_keys'])}")
print(f"Shape mismatches: {len(result['shape_mismatches'])}")

for mismatch in result['shape_mismatches']:
    print(f"  {mismatch['name']}: expected {mismatch['expected']}, got {mismatch['got']}")
```

## Detect Missing/Corrupted Tensors

```python
# Expected tensor specs
expected_specs = [
    {"name": "embedding.weight", "shape": (50000, 768)},
    {"name": "layer_0.attention.q_proj.weight", "shape": (768, 768)},
    # ...
]

missing = builder.detect_missing_tensors(expected_specs, weights)
corrupted = builder.detect_corrupted_tensors(weights)

print(f"Missing: {missing}")
print(f"Corrupted (NaN/Inf/empty): {corrupted}")
```

## Save/Load Complete Model

```python
# Save with spec
builder.save_model("my_model.pt")

# Load
builder.load_model("my_model.pt")
model = builder.model
```

## Custom Architecture Example

```python
from weightlab import ModelBuilder, ModelSpec, LayerSpec

# Simple MLP
spec = ModelSpec(
    name="mlp_classifier",
    architecture="custom",
    layers=[
        LayerSpec("fc1", "linear", {"in_features": 768, "out_features": 512}, ["fc1.weight", "fc1.bias"]),
        LayerSpec("gelu", "gelu", {}, []),
        LayerSpec("dropout", "dropout", {"p": 0.1}, []),
        LayerSpec("fc2", "linear", {"in_features": 512, "out_features": 10}, ["fc2.weight", "fc2.bias"]),
    ],
    config={"task": "classification", "num_classes": 10}
)

builder = ModelBuilder()
model = builder.build_from_spec(spec)
```

## CLI Usage

```bash
# Build transformer
weightlab build --arch transformer \
  --vocab-size 50257 --hidden-size 768 \
  --num-layers 12 --num-heads 12 \
  --intermediate-size 3072 --max-seq-len 1024
```

## Weight Name Mapping

When loading weights from different formats, map names:

```python
# HF GPT-2 uses different naming
name_mapping = {
    "transformer.wte.weight": "embedding.weight",
    "transformer.wpe.weight": "position_embeddings.weight",
    "transformer.h.0.ln_1.weight": "layer_0.ln1.weight",
    "transformer.h.0.attn.c_attn.weight": "layer_0.attention.qkv_proj.weight",
    # ...
}

mapped_weights = {name_mapping.get(k, k): v for k, v in hf_weights.items()}
builder.load_weights(mapped_weights)
```