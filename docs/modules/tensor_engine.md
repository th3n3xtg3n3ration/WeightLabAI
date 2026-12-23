# Tensor engine

`TensorEngine` creates tensors with a chosen shape, precision and
initialization, and saves them as safetensors.

```python
from weightlab import DType, InitMethod, TensorEngine, TensorSpec

engine = TensorEngine()   # the GPU if there is one, otherwise the CPU
specs = [
    TensorSpec("fc.weight", (512, 768), DType.FP32, InitMethod.KAIMING_NORMAL, seed=1),
    TensorSpec("fc.bias", (512,), DType.FP32, InitMethod.ZEROS),
]
tensors = engine.create_tensors(specs)
engine.save_safetensors("fc.safetensors", tensors)
```

## `TensorSpec`

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Name of the tensor in the file |
| `shape` | required | For example `(512, 768)` |
| `dtype` | `FP32` | Precision |
| `init_method` | `XAVIER_UNIFORM` | How values are chosen |
| `seed` | `None` | Seed for this tensor |

**`DType`:** `FP32`, `BF16`, `FP16`, `INT8`. `INT8` works only with `ZEROS` and
`ONES`.

**`InitMethod`:**

| Value | Result |
|---|---|
| `RANDOM` | Normal, mean 0, standard deviation 0.02 |
| `XAVIER_UNIFORM`, `XAVIER_NORMAL` | Xavier (Glorot) |
| `KAIMING_UNIFORM`, `KAIMING_NORMAL` | Kaiming (He), for ReLU |
| `ORTHOGONAL` | Orthogonal matrix |
| `ZEROS`, `ONES` | Constant |

Xavier, Kaiming and orthogonal need at least two dimensions. Use `ZEROS`,
`ONES` or `RANDOM` for a bias.

## Methods

| Method | Does |
|---|---|
| `create_tensor(spec)` | Creates one tensor |
| `create_tensors(specs)` | Creates several and returns them by name |
| `save_safetensors(path, tensors)` | Saves tensors. Without `tensors`, saves all created so far |
| `load_safetensors(path)` | Loads tensors by name |
| `get_tensor_info(tensor)` | Returns shape, dtype, mean, std, min and max |
| `set_seed(seed)` | Sets the global seed |

`save_safetensors` stops with an error if two names share the same memory, as
in models with tied embeddings.

## Repeatable results

A spec with a `seed` gives the same tensor every time on the same device. A
spec without one continues from the global random state, so the order of
creation matters.
