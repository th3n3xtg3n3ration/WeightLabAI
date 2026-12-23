# Weight scanner

`WeightScanner` measures every tensor in a file and points out the unusual
ones. It can also compare two files.

```python
from weightlab import WeightScanner

result = WeightScanner().scan_file("a.safetensors")
for name, info in result.tensors.items():
    print(name, info.shape, f"std={info.std:.4f} entropy={info.entropy:.2f}")
```

## What a scan returns

| Field of `ScanResult` | Meaning |
|---|---|
| `tensors` | Statistics of each tensor, by name |
| `total_params` | Number of values in the file |
| `total_size_mb` | Size of the tensors in MB |
| `duplicate_tensors` | Pairs of tensors with the same content |
| `suspicious_patterns` | Warnings in plain text |

Each tensor has `shape`, `dtype`, `numel`, `mean`, `std`, `min_val`, `max_val`,
`entropy`, `unique_ratio` and `hash_md5`.

## How to read the numbers

**Entropy** tells how evenly the values are spread. The scanner sorts them into
256 equal bins between the smallest and the largest value and measures the
result in bits. The scale runs from 0 to 8:

| Tensor | Entropy |
|---|---|
| All values equal | 0 |
| Normal distribution, 768 × 768 | about 6.8 |
| Uniform distribution, 768 × 768 | about 8 |

A few extreme values lower the entropy, because they stretch the bins.

**Unique ratio** is the number of different values divided by the number of
values. It is low for constant and quantized tensors.

For tensors with more than one million values, both numbers are estimated from
100,000 random values.

## Warnings

| Warning | Condition |
|---|---|
| Very low unique value ratio | Below 0.01 |
| Low entropy | Below 1 |
| Zero standard deviation | All values equal |
| Unusually large mean | Above 100 or below -100 |

A warning is a reason to look, not proof of an error. New biases and
normalization weights are constant, so they always appear.

## Limits

- For tensors with more than one million values, duplicates are found from the
  shape and the first and last 1,000 values. Two such tensors can be reported
  as equal although the middle differs.
- A scan cannot prove that weights were trained. Random and trained weights can
  have similar statistics.

## Compare two files

```python
diff = WeightScanner().compare_weights("a.safetensors", "b.safetensors")
for name, d in diff["differences"].items():
    print(name, d["mean_abs_diff"], d["cosine_sim"])
```

| Key | Meaning |
|---|---|
| `only_in_1`, `only_in_2` | Names found in one file only |
| `common_keys` | Names found in both |
| `differences` | Per tensor: `mean_abs_diff`, `max_abs_diff`, `rmse`, `cosine_sim` |

Tensors with the same name need the same shape.
