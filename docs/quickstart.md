# Quick start

In this guide you generate two small weight files, scan one, compare them and
check one. It runs on a CPU and downloads nothing. First
[install WeightLab](installation.md).

## 1. Generate two files

Each spec has four parts: `name:shape:dtype:init`. List all specs after one
`--specs`. If you repeat the option, only the last one counts.

```bash
weightlab generate -o a.safetensors --seed 42 \
  --specs embedding.weight:1000,64:FP32:XAVIER_UNIFORM \
          layer.weight:64,64:FP32:ORTHOGONAL \
          layer.bias:64:FP32:ZEROS
```

Run it again with `-o b.safetensors --seed 7` for the second file.

## 2. Scan a file

```
$ weightlab scan a.safetensors --verbose
File: a.safetensors
Total params: 68,160
Total size: 0.26 MB
Tensors: 3

Suspicious patterns (2):
  layer.bias: Low entropy (0.0000) - possible constant/pattern
  layer.bias: Zero standard deviation - constant tensor

Tensor details:
  embedding.weight: (1000, 64) torch.float32 entropy=7.997 unique_ratio=0.998
  layer.bias: (64,) torch.float32 entropy=0.000 unique_ratio=0.016
  layer.weight: (64, 64) torch.float32 entropy=7.145 unique_ratio=1.000
```

"Suspicious" means "look at this", not "broken". Here the bias is constant
because you asked for zeros. The [weight scanner](modules/weight_scanner.md)
page explains each number.

## 3. Compare two files

```
$ weightlab compare a.safetensors b.safetensors
Only in a.safetensors: []
Only in b.safetensors: []
Common keys: 3
  embedding.weight: mean_diff=5.02e-02 max_diff=1.50e-01 cos_sim=-0.003347
  layer.weight: mean_diff=1.41e-01 max_diff=6.44e-01 cos_sim=0.000286
```

A cosine similarity near 0 means the tensors are unrelated, as expected from
two seeds. Two checkpoints of the same training run are usually close to 1. The
bias is not listed because it did not change.

## 4. Check a file

```
$ weightlab check a.safetensors
...
✓ [PASS] file_hash: SHA256 computed
✓ [PASS] tensor_shapes: All 3 tensors have valid shapes
⚠ [WARN] tensor_values: Found 2 suspicious tensors
✓ [PASS] nan_inf_check: No NaN or Inf values
✓ [PASS] dtype_consistency: Found 1 unique dtypes
✓ [PASS] safetensors_format: Valid safetensors format
...
Total: 6 | Passed: 5 | Warnings: 1 | Failed: 0
```

To confirm that a file is the one you expect, add `--expected-hash` and its
SHA256. If they differ, the command exits with code 1.

## 5. Do the same from Python

```python
from weightlab import IntegrityChecker, WeightScanner

result = WeightScanner().scan_file("a.safetensors")
print(f"{result.total_params:,} parameters")
for warning in result.suspicious_patterns:
    print(warning)

checker = IntegrityChecker()
checker.check_file("a.safetensors")
print(checker.summary()["failed"], "checks failed")
```

## Next

- [Command reference](cli.md): every command and option
- [Model builder](modules/model_builder.md): check weights against an architecture
- [Pre-training](research/pretrain.md): train a model and follow its weights
