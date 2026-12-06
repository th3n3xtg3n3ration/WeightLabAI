# Quick Start

## 1. Generate Weights

```python
from weightlab import TensorEngine, TensorSpec, DType, InitMethod

engine = TensorEngine(device="cuda")

specs = [
    TensorSpec("embedding.weight", (50000, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
    TensorSpec("layer_0.attention.q_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43),
    TensorSpec("layer_0.attention.k_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=44),
    TensorSpec("layer_0.attention.v_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=45),
    TensorSpec("layer_0.attention.out_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=46),
    TensorSpec("lm_head.weight", (50000, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=47),
]

tensors = engine.create_tensors(specs)
engine.save_safetensors("my_weights.safetensors", tensors)
```

**CLI:**
```bash
weightlab generate -o my_weights.safetensors \
  --specs "embedding.weight:50000,768:FP32:XAVIER_UNIFORM" \
  --specs "layer_0.attention.q_proj.weight:768,768:FP32:XAVIER_UNIFORM" \
  --seed 42
```

## 2. Scan & Analyze Weights

```python
from weightlab import WeightScanner

scanner = WeightScanner(device="cuda")
result = scanner.scan_file("my_weights.safetensors")

print(f"Total params: {result.total_params:,}")
print(f"Size: {result.total_size_mb:.2f} MB")
print(f"Duplicates: {len(result.duplicate_tensors)}")
print(f"Suspicious patterns: {len(result.suspicious_patterns)}")

for pattern in result.suspicious_patterns:
    print(f"  ⚠ {pattern}")
```

**CLI:**
```bash
weightlab scan my_weights.safetensors --verbose
```

## 3. Integrity Check

```python
from weightlab import IntegrityChecker

checker = IntegrityChecker(device="cuda")
checker.check_file("my_weights.safetensors", expected_hash="abc123...")
checker.print_report()

# JSON output for CI/CD
import json
print(json.dumps(checker.summary(), indent=2))
```

**CLI:**
```bash
weightlab check my_weights.safetensors --json
weightlab check my_weights.safetensors --expected-hash abc123...
```

## 4. Load into Hugging Face Model

```python
from weightlab import TensorEngine
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load reference model to get architecture
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Load your generated weights
engine = TensorEngine()
weights = engine.load_safetensors("my_weights.safetensors")

# Map and load
model_dict = model.state_dict()
for name, param in weights.items():
    if name in model_dict and model_dict[name].shape == param.shape:
        model_dict[name].copy_(param)

model.load_state_dict(model_dict, strict=False)

# Generate text
inputs = tokenizer("The future of AI is", return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 5. Run Full Example

```bash
# Basic workflow
python examples/full_workflow.py

# Pre-training from scratch
python examples/pretrain_example.py

# Knowledge injection (LoRA)
python examples/injection_example.py --method lora --steps 1000

# GPT-2 inference with generated weights
python examples/gpt2_inference.py
```

## 6. Compare Two Weight Files

```python
from weightlab import WeightScanner

scanner = WeightScanner()
diff = scanner.compare_weights("model_a.safetensors", "model_b.safetensors")

print(f"Only in A: {len(diff['only_in_1'])}")
print(f"Only in B: {len(diff['only_in_2'])}")
print(f"Common: {len(diff['common_keys'])}")

for key, d in diff['differences'].items():
    if d['mean_abs_diff'] > 1e-4:
        print(f"  {key}: mean_diff={d['mean_abs_diff']:.2e}, cos_sim={d['cosine_sim']:.6f}")
```

**CLI:**
```bash
weightlab compare model_a.safetensors model_b.safetensors
```

## Next Steps

- [Pre-training Guide](research/pretrain.md) - Train from scratch
- [Knowledge Injection](research/injection.md) - LoRA, Continual, Editing
- [Model Merging](merging.md) - Combine multiple models
- [Quantization](quantization.md) - Compress models
- [Evaluation](evaluation.md) - Run benchmarks