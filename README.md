<div align="center">

<img src="assets/logo.svg" alt="WeightLab AI Logo" width="120" />

# WeightLab AI

**Comprehensive Research Platform for LLM Weight Analysis, Generation, Training & Optimization**

[![PyPI version](https://img.shields.io/pypi/v/weightlab.svg)](https://pypi.org/project/weightlab/)
[![Python Version](https://img.shields.io/pypi/pyversions/weightlab.svg)](https://pypi.org/project/weightlab/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/github/actions/workflow/status/th3n3xtg3n3ration/WeightLabAI/ci.yml?branch=main)](https://github.com/th3n3xtg3n3ration/WeightLabAI/actions)
[![Coverage](https://img.shields.io/codecov/c/github/th3n3xtg3n3ration/WeightLabAI)](https://codecov.io/gh/th3n3xtg3n3ration/WeightLabAI)
[![Code Style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://th3n3xtg3n3ration.github.io/WeightLabAI)

</div>

---

## 🎯 Overview

WeightLab AI is a **production-ready research platform** for working with Large Language Model weights. It provides a unified toolkit for:

| Category | Capabilities |
|----------|--------------|
| **🔬 Generation** | Mathematical weight initialization (Xavier, Kaiming, Orthogonal) with FP32/BF16/FP16/INT8 precision |
| **🔍 Analysis** | Entropy, duplicate detection, statistical patterns, synthetic vs trained detection |
| **✅ Validation** | SHA256, NaN/Inf detection, shape/dtype consistency, safetensors format verification |
| **🏗️ Reconstruction** | Build models from specs, load weights with detailed missing/unexpected reports |
| **🚀 Pre-training** | From-scratch training with periodic WeightLab analysis checkpoints |
| **💉 Knowledge Injection** | LoRA, Continual Pre-training, Model Editing (ROME/MEMIT) |
| **🔤 Tokenizer Training** | BPE, WordPiece, Unigram from corpus/datasets |
| **⚡ Distributed Training** | DDP, DeepSpeed ZeRO, FSDP with torchrun/SLURM launchers |
| **📊 Evaluation** | Perplexity, MMLU, GSM8K, HumanEval, TruthfulQA |
| **🔀 Model Merging** | Linear, SLERP, DARE, TIES, Task Arithmetic |
| **📦 Quantization** | RTN, GPTQ, AWQ, SmoothQuant, GGUF export |
| **📈 Visualization** | Weight distributions, training curves, diff plots, HTML reports |

---

## 📦 Installation

### Core (Required)
```bash
pip install weightlab
```

### With Research Extras
```bash
# All research features
pip install "weightlab[all]"

# Specific features
pip install "weightlab[research]"      # Pre-train, injection, distributed
pip install "weightlab[quantization]"  # GPTQ, AWQ, SmoothQuant
pip install "weightlab[distributed]"   # DeepSpeed, FSDP
pip install "weightlab[visualization]" # Plots, HTML reports
pip install "weightlab[dev]"           # Development tools
```

### From Source
```bash
git clone https://github.com/th3n3xtg3n3ration/WeightLabAI.git
cd WeightLabAI
pip install -e ".[all]"
pre-commit install
```

---

## 🚀 Quick Start

### 1. Generate & Analyze Weights (30 seconds)
```python
from weightlab import TensorEngine, WeightScanner, IntegrityChecker
from weightlab.tensor_engine import TensorSpec, DType, InitMethod

# Generate
engine = TensorEngine(device="cuda")
engine.set_seed(42)

specs = [
    TensorSpec("embedding.weight", (50000, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
    TensorSpec("layer_0.attn.q_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43),
    TensorSpec("layer_0.attn.k_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=44),
    TensorSpec("layer_0.attn.v_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=45),
    TensorSpec("layer_0.attn.out_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=46),
    TensorSpec("lm_head.weight", (50000, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=47),
]

tensors = engine.create_tensors(specs)
engine.save_safetensors("my_weights.safetensors", tensors)

# Analyze
scanner = WeightScanner(device="cuda")
result = scanner.scan_file("my_weights.safetensors")
print(f"Params: {result.total_params:,} | Size: {result.total_size_mb:.1f}MB")
print(f"Duplicates: {len(result.duplicate_tensors)} | Suspicious: {len(result.suspicious_patterns)}")

# Validate
checker = IntegrityChecker(device="cuda")
checker.check_file("my_weights.safetensors")
checker.print_report()
```

### 2. Load into Hugging Face Model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Load your weights
weights = engine.load_safetensors("my_weights.safetensors")
model_dict = model.state_dict()
for name, param in weights.items():
    if name in model_dict and model_dict[name].shape == param.shape:
        model_dict[name].copy_(param)
model.load_state_dict(model_dict, strict=False)

# Generate
inputs = tokenizer("The future of AI is", return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 3. CLI Commands
```bash
# Generate weights
weightlab generate -o weights.safetensors \
  --specs "w1:768,768:FP32:XAVIER_UNIFORM" "b1:768:FP32:ZEROS" \
  --seed 42

# Scan & analyze
weightlab scan weights.safetensors --verbose

# Compare two models
weightlab compare model_a.safetensors model_b.safetensors

# Integrity check (CI/CD ready)
weightlab check weights.safetensors --json --expected-hash abc123...

# Build transformer
weightlab build --arch transformer --vocab-size 50000 --hidden-size 1024 --num-layers 24
```

---

## 🧪 Research Pipelines

### Pre-training from Scratch
```python
from weightlab import create_pretrain_config, WeightLabResearcher

config = create_pretrain_config(
    model_type="custom",
    hidden_size=1024, num_layers=24, num_heads=16,  # Llama-7B
    max_steps=100000,
    dataset="Salesforce/wikitext",
    dataset_config="wikitext-103-raw-v1",
    fp16=True,
    experiment_name="llama7b_pretrain",
    scan_every_n_steps=10000
)

researcher = WeightLabResearcher(config)
researcher.build_model()  # From scratch
researcher.run_pretrain()  # Auto-analyzes every 10k steps
```

### Knowledge Injection (LoRA)
```python
from weightlab import create_injection_config, WeightLabResearcher

config = create_injection_config(
    model_type="meta-llama/Llama-2-7b-hf",
    method="lora",
    lora_rank=32,
    lora_alpha=64,
    max_steps=5000,
    experiment_name="lora_legal_domain"
)

researcher = WeightLabResearcher(config)
researcher.build_model(from_pretrained="meta-llama/Llama-2-7b-hf")
researcher.setup_lora()
# researcher.run_injection_experiment("legal_corpus.txt")
```

### Model Merging
```python
from weightlab import merge_models

# TIES merge (recommended)
merged = merge_models(
    ["model_a", "model_b", "model_c"],
    method="ties",
    weights=[0.5, 0.3, 0.2],
    ties_trim_ratio=0.3,
    output_dir="./merged_ties"
)

# SLERP (2 models)
merged = merge_models(["model_1", "model_2"], method="slerp", slerp_t=0.5)

# Task Arithmetic (base + finetunes)
merged = merge_models(["base", "ft_math", "ft_code"], method="task_arithmetic")
```

### Quantization
```python
from weightlab import QuantizationResearcher, QuantConfig

config = QuantConfig(
    method="gptq",      # rtn, gptq, awq, smoothquant, gguf
    bits=4,
    group_size=128,
    output_dir="./quantized_4bit"
)

researcher = QuantizationResearcher(config)
researcher.load_model("meta-llama/Llama-2-7b-hf")
researcher.quantize()
researcher.evaluate_quantization(["perplexity", "mmlu", "gsm8k"])  # vs FP16
researcher.measure_model_size()
```

### Custom Tokenizer
```python
from weightlab import TokenizerTrainer, train_turkish_tokenizer

# Turkish optimized BPE
tokenizer = train_turkish_tokenizer(
    vocab_size=64000,
    output_dir="./turkish_tokenizer"
)

# Or from any corpus
trainer = TokenizerTrainer("./my_tokenizer")
trainer.train_from_dataset(
    "Salesforce/wikitext", "wikitext-103-raw-v1",
    tokenizer_type="bpe", vocab_size=50000
)
tokenizer = trainer.to_hf_tokenizer("custom_bpe")
```

### Distributed Training
```bash
# 8 GPU single node
torchrun --nproc_per_node=8 examples/pretrain_example.py

# SLURM cluster (auto-generates sbatch)
# sbatch train.slurm
```

### Evaluation
```python
from weightlab import EvaluationHarness, EvalConfig

config = EvalConfig(
    model_path="./my_model",
    tasks=["perplexity", "mmlu", "gsm8k", "humaneval", "truthfulqa"],
    device="cuda",
    dtype="float16"
)

harness = EvaluationHarness(config)
harness.run_all()
harness.print_summary()
```

### Visualization & Reports
```bash
# Generate all plots + HTML report
python -m weightlab.visualization --experiment-dir research_output/pretrain_llama7b
```

Outputs:
- `weight_evolution.png` - Mean/std/entropy over training steps
- `training_curves.png` - Loss, LR, grad norm
- `model_diff.png` - Baseline vs final comparison
- `quant_comparison.png` - FP16 vs quantized benchmarks
- `report.html` - Complete interactive report

---

## 📚 Documentation

| Guide | Link |
|-------|------|
| **Installation** | [docs/installation.md](docs/installation.md) |
| **Quick Start** | [docs/quickstart.md](docs/quickstart.md) |
| **Tensor Engine** | [docs/modules/tensor_engine.md](docs/modules/tensor_engine.md) |
| **Weight Scanner** | [docs/modules/weight_scanner.md](docs/modules/weight_scanner.md) |
| **Integrity Checker** | [docs/modules/integrity_check.md](docs/modules/integrity_check.md) |
| **Model Builder** | [docs/modules/model_builder.md](docs/modules/model_builder.md) |
| **Pre-training** | [docs/research/pretrain.md](docs/research/pretrain.md) |
| **Knowledge Injection** | [docs/research/injection.md](docs/research/injection.md) |
| **Tokenizer Training** | [docs/research/tokenizer.md](docs/research/tokenizer.md) |
| **Distributed Training** | [docs/research/distributed.md](docs/research/distributed.md) |
| **Evaluation** | [docs/evaluation.md](docs/evaluation.md) |
| **Model Merging** | [docs/merging.md](docs/merging.md) |
| **Quantization** | [docs/quantization.md](docs/quantization.md) |
| **Visualization** | [docs/visualization.md](docs/visualization.md) |
| **CLI Reference** | [docs/cli.md](docs/cli.md) |

---

## 🏗️ Architecture

```
weightlab/
├── __init__.py              # Unified exports (all modules)
├── tensor_engine.py         # Weight generation (Xavier, Kaiming, etc.)
├── weight_scanner.py        # Pattern analysis, entropy, duplicates
├── integrity_check.py       # SHA256, NaN/Inf, format validation
├── model_builder.py         # Model reconstruction from specs
├── research.py              # Pre-train + Injection framework
├── tokenizer_trainer.py     # Custom tokenizer training
├── distributed_train.py     # Multi-GPU/Node utilities
├── evaluation.py            # MMLU, GSM8K, HumanEval, TruthfulQA
├── model_merging.py         # SLERP, DARE, TIES, Task Arithmetic
├── quantization.py          # RTN, GPTQ, AWQ, SmoothQuant, GGUF
├── visualization.py         # Plots + HTML reports
└── cli.py                   # weightlab command-line interface

examples/
├── full_workflow.py         # Basic workflow demo
├── gpt2_inference.py        # Generate → HF load → Generate
├── pretrain_example.py      # From-scratch pre-training
└── injection_example.py     # LoRA/Continual/Editing injection

tests/
├── conftest.py              # Fixtures (device, engines, tensors)
├── test_core.py             # Core module unit tests
└── test_research.py         # Research framework tests

docs/
├── index.md                 # Documentation home
├── installation.md          # Install guide
├── quickstart.md            # 5-min tutorial
├── modules/                 # Core module references
├── research/                # Research pipeline guides
└── *.md                     # Feature-specific guides
```

---

## 🔬 Research Applications

| Application | Description |
|-------------|-------------|
| **Leaked Weight Forensics** | Verify authenticity of allegedly leaked model weights via entropy/pattern analysis |
| **Synthetic Detection** | Distinguish trained vs randomly initialized weights |
| **Initialization Research** | Study convergence effects of Xavier vs Kaiming vs Orthogonal |
| **Quantization Analysis** | Compare FP32/BF16/FP16/INT4 weight distributions & accuracy drop |
| **Model Merging Strategies** | Benchmark Linear/SLERP/DARE/TIES/Task Arithmetic |
| **Knowledge Injection** | Measure LoRA vs Continual vs Editing efficiency |
| **Tokenizer Optimization** | Compare BPE/WordPiece/Unigram for target languages |

---

## 🧪 Testing

```bash
# All tests
pytest tests/ -v

# Core only
pytest tests/test_core.py -v

# Research only
pytest tests/test_research.py -v

# With coverage
pytest tests/ --cov=weightlab --cov-report=html

# Skip slow/GPU tests
pytest tests/ -m "not slow and not gpu"
```

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Quick Contribution Flow
```bash
# 1. Fork & clone
git clone https://github.com/your-username/weightlab.git

# 2. Install dev deps
pip install -e ".[dev]"
pre-commit install

# 3. Create branch
git checkout -b feat/your-feature

# 4. Make changes + tests
# 5. Run checks
ruff check weightlab/
black weightlab/
mypy weightlab/
pytest tests/

# 6. Commit (conventional commits)
git commit -m "feat: add new initialization method"

# 7. Push & PR
git push origin feat/your-feature
```

### Commit Convention
```
feat: add new weight initialization method
fix: resolve NaN detection in integrity checker
docs: update CLI reference for merge command
refactor: simplify SLERP implementation
test: add tests for INT8 dtype
perf: optimize duplicate detection
chore: update transformers dependency
```

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 📖 Citation

If you use WeightLab AI in your research, please cite:

```bibtex
@software{weightlab2026,
  title = {WeightLab AI: Comprehensive Research Platform for LLM Weight Analysis},
  author = {WeightLab AI Team},
  year = {2026},
  url = {https://github.com/th3n3xtg3n3ration/WeightLabAI},
  version = {0.2.0}
}
```

---

## 🙏 Acknowledgments

- Hugging Face Transformers, Accelerate, PEFT
- Microsoft DeepSpeed, FairScale
- AutoGPTQ, AutoAWQ teams
- Llama.cpp for GGUF format
- All open-source contributors

---

<div align="center">

**Made with ❤️ for the LLM Research Community**

[⭐ Star us on GitHub](https://github.com/th3n3xtg3n3ration/WeightLabAI) • [🐛 Report Issues](https://github.com/th3n3xtg3n3ration/WeightLabAI/issues)

</div>