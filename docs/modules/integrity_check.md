# Integrity Checker

Verify weight files for corruption, validity, and security.

## Classes

### `IntegrityChecker(device: str = "cuda")`

```python
from weightlab import IntegrityChecker, CheckStatus

checker = IntegrityChecker(device="cuda")
results = checker.check_file("model.safetensors", expected_hash="sha256...")
checker.print_report()
```

### `CheckStatus` (Enum)

- `PASS` - Check passed
- `WARN` - Warning (suspicious but not fatal)
- `FAIL` - Check failed (corruption/invalid)

### `IntegrityResult`

```python
IntegrityResult(
    check_name: str,
    status: CheckStatus,
    message: str,
    details: Dict
)
```

## Checks Performed

### 1. File Hash (SHA256)

```python
# With expected hash
checker.check_file("model.safetensors", expected_hash="a1b2c3...")

# Without (computes and reports)
checker.check_file("model.safetensors")
```

### 2. Tensor Shapes

Validates no empty tensors exist.

```python
# FAIL if any tensor has numel == 0
```

### 3. Tensor Values

Detects suspicious value patterns:
- Constant tensors (std = 0)
- Extremely large values (> 1e6)
- >99% zeros (possible uninitialized)

### 4. NaN / Inf Detection

```python
# FAIL if any NaN or Inf found
# Reports which tensors contain them
```

### 5. Dtype Consistency

Reports all unique dtypes in file.

### 6. Safetensors Format Validation

Verifies file is valid safetensors format.

## Usage in CI/CD

```python
checker = IntegrityChecker()
results = checker.check_file("model.safetensors", expected_hash=EXPECTED_HASH)

summary = checker.summary()
if summary['failed'] > 0:
    print("❌ Integrity check FAILED")
    exit(1)
elif summary['warnings'] > 0:
    print("⚠ Integrity check passed with warnings")
    exit(0)
else:
    print("✅ Integrity check PASSED")
    exit(0)
```

## JSON Output

```bash
weightlab check model.safetensors --json
```

```json
{
  "total_checks": 6,
  "passed": 5,
  "warnings": 1,
  "failed": 0,
  "results": [
    {"check": "file_hash", "status": "pass", "message": "SHA256 computed"},
    {"check": "tensor_shapes", "status": "pass", "message": "All 148 tensors have valid shapes"},
    {"check": "tensor_values", "status": "warn", "message": "Found 5 suspicious tensors"},
    {"check": "nan_inf_check", "status": "pass", "message": "No NaN or Inf values"},
    {"check": "dtype_consistency", "status": "pass", "message": "Found 1 unique dtypes"},
    {"check": "safetensors_format", "status": "pass", "message": "Valid safetensors format"}
  ]
}
```

## Security: Verify Downloaded Weights

```python
# Known good hashes for popular models
KNOWN_HASHES = {
    "gpt2": "a1b2c3...",
    "llama-7b": "d4e5f6...",
}

def verify_model(model_path: str, model_name: str) -> bool:
    expected = KNOWN_HASHES.get(model_name)
    if not expected:
        print(f"No known hash for {model_name}")
        return False
    
    checker = IntegrityChecker()
    results = checker.check_file(model_path, expected_hash=expected)
    
    return checker.summary()['failed'] == 0
```

## CLI Usage

```bash
# Basic check
weightlab check model.safetensors

# With expected hash
weightlab check model.safetensors --expected-hash a1b2c3...

# JSON for automation
weightlab check model.safetensors --json
```