# Tensor Engine

Mathematical weight generation engine supporting multiple initialization methods and precisions.

## Classes

### `TensorEngine(device: str = "cuda")`

Main engine for weight generation.

```python
from weightlab import TensorEngine, TensorSpec, DType, InitMethod

engine = TensorEngine(device="cuda")  # or "cpu"
engine.set_seed(42)  # Global seed
```

**Methods:**

- `create_tensor(spec: TensorSpec) -> torch.Tensor` - Create single tensor
- `create_tensors(specs: List[TensorSpec]) -> Dict[str, torch.Tensor]` - Batch create
- `save_safetensors(path: str, tensors: Dict)` - Save to safetensors format
- `load_safetensors(path: str) -> Dict[str, torch.Tensor]` - Load from safetensors
- `get_tensor_info(tensor: torch.Tensor) -> Dict` - Get statistics

### `TensorSpec`

Specification for a tensor to generate.

```python
TensorSpec(
    name: str,                    # Tensor name
    shape: Tuple[int, ...],       # Shape (e.g., (768, 768))
    dtype: DType = DType.FP32,    # Precision
    init_method: InitMethod = InitMethod.XAVIER_UNIFORM,  # Initialization
    seed: Optional[int] = None    # Per-tensor seed
)
```

### `DType` (Enum)

Supported precisions:
- `FP32` - torch.float32 (default)
- `BF16` - torch.bfloat16
- `FP16` - torch.float16
- `INT8` - torch.int8

### `InitMethod` (Enum)

Initialization algorithms:
- `RANDOM` - Normal(0, 0.02)
- `XAVIER_UNIFORM` - Xavier/Glorot uniform
- `XAVIER_NORMAL` - Xavier/Glorot normal
- `KAIMING_UNIFORM` - He/Kaiming uniform (ReLU)
- `KAIMING_NORMAL` - He/Kaiming normal (ReLU)
- `ORTHOGONAL` - Orthogonal initialization
- `ZEROS` - All zeros
- `ONES` - All ones

## Example: Generate GPT-2 Style Weights

```python
engine = TensorEngine(device="cuda")
engine.set_seed(42)

specs = [
    # Embeddings
    TensorSpec("wte.weight", (50257, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
    TensorSpec("wpe.weight", (1024, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43),
    
    # Layer 0
    TensorSpec("h.0.ln_1.weight", (768,), DType.FP32, InitMethod.ONES, seed=44),
    TensorSpec("h.0.ln_1.bias", (768,), DType.FP32, InitMethod.ZEROS, seed=45),
    TensorSpec("h.0.attn.c_attn.weight", (2304, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=46),
    TensorSpec("h.0.attn.c_attn.bias", (2304,), DType.FP32, InitMethod.ZEROS, seed=47),
    TensorSpec("h.0.attn.c_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=48),
    TensorSpec("h.0.attn.c_proj.bias", (768,), DType.FP32, InitMethod.ZEROS, seed=49),
    TensorSpec("h.0.ln_2.weight", (768,), DType.FP32, InitMethod.ONES, seed=50),
    TensorSpec("h.0.ln_2.bias", (768,), DType.FP32, InitMethod.ZEROS, seed=51),
    TensorSpec("h.0.mlp.c_fc.weight", (3072, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=52),
    TensorSpec("h.0.mlp.c_fc.bias", (3072,), DType.FP32, InitMethod.ZEROS, seed=53),
    TensorSpec("h.0.mlp.c_proj.weight", (768, 3072), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=54),
    TensorSpec("h.0.mlp.c_proj.bias", (768,), DType.FP32, InitMethod.ZEROS, seed=55),
    
    # ... repeat for 12 layers
    
    # Final
    TensorSpec("ln_f.weight", (768,), DType.FP32, InitMethod.ONES, seed=100),
    TensorSpec("ln_f.bias", (768,), DType.FP32, InitMethod.ZEROS, seed=101),
]

tensors = engine.create_tensors(specs)
engine.save_safetensors("gpt2_weights.safetensors", tensors)
```

## Mixed Precision Example

```python
# Use BF16 for memory efficiency
specs_bf16 = [
    TensorSpec("large_weight", (8192, 8192), DType.BF16, InitMethod.KAIMING_NORMAL, seed=42),
    TensorSpec("small_bias", (8192,), DType.FP32, InitMethod.ZEROS),  # Keep bias in FP32
]

tensors = engine.create_tensors(specs_bf16)
```

## Reproducibility

```python
# Global seed affects all tensors without explicit seed
engine.set_seed(42)
t1 = engine.create_tensor(TensorSpec("a", (100,), DType.FP32, InitMethod.RANDOM))
t2 = engine.create_tensor(TensorSpec("b", (100,), DType.FP32, InitMethod.RANDOM))

# Per-tensor seed overrides global
t3 = engine.create_tensor(TensorSpec("c", (100,), DType.FP32, InitMethod.RANDOM, seed=123))
t4 = engine.create_tensor(TensorSpec("d", (100,), DType.FP32, InitMethod.RANDOM, seed=123))
# t3 == t4 (same seed)
# t1 != t3 (different seeds)
```

## CLI Usage

```bash
weightlab generate -o weights.safetensors \
  --specs "w1:768,768:FP32:XAVIER_UNIFORM" \
  --specs "b1:768:FP32:ZEROS" \
  --seed 42
```

Format: `name:shape:dtype:init_method`
- shape: comma-separated (e.g., `768,768` or `768`)
- dtype: FP32, BF16, FP16, INT8
- init: RANDOM, XAVIER_UNIFORM, XAVIER_NORMAL, KAIMING_UNIFORM, KAIMING_NORMAL, ORTHOGONAL, ZEROS, ONES