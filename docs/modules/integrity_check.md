# Integrity checker

`IntegrityChecker` tells whether a safetensors file is complete, readable and
free of broken values.

```python
from weightlab import IntegrityChecker

checker = IntegrityChecker()
checker.check_file("a.safetensors")
checker.print_report()
```

## The checks

| Check | Fails if | Warns if |
|---|---|---|
| `file_hash` | The SHA256 differs from `expected_hash` | |
| `tensor_shapes` | A tensor is empty | |
| `tensor_values` | | A tensor is constant, has values above 1e6 or is over 99% zeros |
| `nan_inf_check` | A tensor contains NaN or Inf | |
| `dtype_consistency` | Never, it lists the dtypes | |
| `safetensors_format` | The file is not valid safetensors | |

If the file cannot be opened, the result is a single failed check called
`file_load`.

Without `expected_hash`, `file_hash` only computes the hash and always passes.

## Check a downloaded file

Take the SHA256 from the publisher of the model, not from the place where you
downloaded the file:

```bash
weightlab check model.safetensors --expected-hash <sha256>
```

## Use it in CI

The command exits with code 1 if a check fails, so no script is needed. From
Python, read the summary:

```python
summary = checker.summary()
if summary["failed"]:
    raise SystemExit("The weight file is not valid")
```

`summary()` returns `total_checks`, `passed`, `warnings`, `failed` and a list
of `results`, each with `check`, `status` and `message`.
