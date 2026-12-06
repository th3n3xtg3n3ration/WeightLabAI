# Weight Scanner

Analyze weight files for patterns, anomalies, and statistical properties.

## Classes

### `WeightScanner(device: str = "cuda")`

Main scanner for weight analysis.

```python
from weightlab import WeightScanner

scanner = WeightScanner(device="cuda")
result = scanner.scan_file("model.safetensors")
```

### `ScanResult`

Contains analysis results:

```python
ScanResult(
    tensors: Dict[str, TensorInfo],      # Per-tensor info
    total_params: int,                    # Total parameters
    total_size_mb: float,                 # File size in MB
    duplicate_tensors: List[Tuple[str, str]],  # (tensor_a, tensor_b) identical pairs
    suspicious_patterns: List[str]        # Human-readable warnings
)
```

### `TensorInfo`

Per-tensor statistics:

```python
TensorInfo(
    name: str,
    shape: Tuple[int, ...],
    dtype: str,
    numel: int,
    mean: float,
    std: float,
    min_val: float,
    max_val: float,
    entropy: float,           # Shannon entropy (higher = more random)
    unique_ratio: float,      # Unique values / total values
    hash_md5: str             # MD5 for duplicate detection
)
```

## Analysis Features

### 1. Entropy Analysis

Measures randomness of weight distributions. Low entropy indicates patterns or constants.

```python
result = scanner.scan_file("model.safetensors")

for name, info in result.tensors.items():
    if info.entropy < 1.0:
        print(f"⚠ {name}: Low entropy ({info.entropy:.4f}) - possible pattern")
    elif info.entropy > 10.0:
        print(f"✓ {name}: High entropy ({info.entropy:.4f}) - well distributed")
```

### 2. Duplicate Detection

Finds identical tensors (same values, not just shape).

```python
for tensor_a, tensor_b in result.duplicate_tensors:
    print(f"Duplicate: {tensor_a} == {tensor_b}")
```

Common in LayerNorm weights (all 1.0) and biases (all 0.0).

### 3. Unique Value Ratio

Fraction of unique values. Very low ratio = constant or highly quantized.

```python
for name, info in result.tensors.items():
    if info.unique_ratio < 0.01:
        print(f"⚠ {name}: Only {info.unique_ratio*100:.2f}% unique values")
```

### 4. Statistical Summary

```python
for name, info in result.tensors.items():
    print(f"{name}:")
    print(f"  Shape: {info.shape}")
    print(f"  Mean: {info.mean:.4f}, Std: {info.std:.4f}")
    print(f"  Range: [{info.min_val:.4f}, {info.max_val:.4f}]")
    print(f"  Entropy: {info.entropy:.4f}")
    print(f"  Unique: {info.unique_ratio:.4f}")
```

## Compare Two Models

```python
diff = scanner.compare_weights("model_a.safetensors", "model_b.safetensors")

print(f"Only in A: {diff['only_in_1']}")
print(f"Only in B: {diff['only_in_2']}")
print(f"Common: {len(diff['common_keys'])}")

for key, d in diff['differences'].items():
    if d['mean_abs_diff'] > 1e-4:
        print(f"{key}:")
        print(f"  Mean abs diff: {d['mean_abs_diff']:.2e}")
        print(f"  Max abs diff: {d['max_abs_diff']:.2e}")
        print(f"  Cosine sim: {d['cosine_sim']:.6f}")
        print(f"  RMSE: {d['rmse']:.2e}")
```

## Detecting Synthetic vs Trained Weights

```python
# Trained weights typically have:
# - Higher entropy (> 5.0 for most layers)
# - Higher unique ratio (> 0.5 for weights, ~0.0 for biases)
# - Non-zero std
# - Mean close to 0 (for centered init)

# Synthetic/random weights typically have:
# - Lower entropy (deterministic patterns)
# - Very low unique ratio for biases/ln
# - Exact zeros for constant tensors

result = scanner.scan_file("unknown_weights.safetensors")

synthetic_indicators = 0
for name, info in result.tensors.items():
    if info.entropy < 2.0:
        synthetic_indicators += 1
    if "bias" in name and info.unique_ratio < 0.001:
        synthetic_indicators += 1
    if info.std == 0:
        synthetic_indicators += 1

if synthetic_indicators > len(result.tensors) * 0.3:
    print("⚠ Likely synthetic/random weights")
else:
    print("✓ Likely trained weights")
```

## CLI Usage

```bash
# Basic scan
weightlab scan model.safetensors

# Verbose (per-tensor details)
weightlab scan model.safetensors --verbose

# Compare
weightlab compare model_a.safetensors model_b.safetensors
```

## Output Format

```json
{
  "total_params": 123456789,
  "total_size_mb": 470.5,
  "tensors": {
    "layer.0.weight": {
      "shape": [768, 768],
      "dtype": "torch.float32",
      "mean": 0.0012,
      "std": 0.0234,
      "entropy": 8.5432,
      "unique_ratio": 0.9876
    }
  },
  "duplicate_tensors": [["ln1.weight", "ln2.weight"]],
  "suspicious_patterns": [
    "layer.0.bias: Zero standard deviation - constant tensor"
  ]
}
```