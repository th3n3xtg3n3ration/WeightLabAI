# Changelog

All notable changes to WeightLab AI will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Entropy is now correct: it runs from 0 (constant) to 8 bits (uniform). It was
  computed from densities, so it could be negative and ordinary weights were
  reported as suspicious
- RTN set all negative weights to zero in symmetric mode, the default
- RTN failed when a layer's input size was not a multiple of `group_size`
- RTN and SmoothQuant dropped layer biases and skipped GPT-2's `Conv1D` layers
- DARE and TIES damaged weights even when merging identical models
- Linear and Task Arithmetic merged tied weights (such as GPT-2's embeddings) twice
- SLERP direction was skewed toward the model with larger weights
- Merging could corrupt integer buffers; a wrong number of weights is now an error
- The FP16 baseline was the already quantized model, and comparing against it crashed
- `weightlab merge --eval` did nothing
- GPTQ and AWQ received a model object instead of a path; GGUF used a removed script
- HumanEval marked correct solutions as failed when the prompt imported a name such as
  `List`; scores from earlier versions may be too low
- `weightlab-viz` no longer crashes on start; it now parses its command-line options
- Plots now display in the HTML report instead of showing as broken images

### Changed
- Documentation rewritten in plain language and checked against the code. Links
  to pages that never existed are gone, and incomplete features are listed under
  "Known limits" in the README
- HumanEval solutions now run in a separate process with a time limit and without the
  parent's environment variables
- DARE and TIES treat the first model as the base and merge differences from it
- `weightlab quantize` saves weights that load with `from_pretrained`, and accepts `--no-sym`
- SmoothQuant quantizes activations with one scale per tensor instead of one per channel

### Added
- Command reference (`docs/cli.md`)
- Guides for merging, quantization, evaluation, visualization, tokenizers and
  distributed training

## [0.2.0] - 2026-12-06

### Added
- **Research Framework** (`weightlab.research`): Complete pre-training and knowledge injection platform
  - `WeightLabResearcher` class for experiment orchestration
  - `ResearchConfig` with `create_pretrain_config()` and `create_injection_config()`
  - Periodic WeightLab analysis during training (every N steps)
  - Baseline vs post-injection weight comparison
  - Support for LoRA, Continual Pre-training, Model Editing
  - Multi-architecture from-scratch configs (`gpt2`, `llama`, `mistral`, `qwen2`, `gemma`, `bert`, `roberta`, `t5`) and `task_type` (`causal`, `masked_lm`, `seq2seq`)
- **Closed-API Evaluation** (`weightlab.evaluation`): Benchmark evaluation support for OpenAI, Anthropic, and Gemini APIs
- **CI & Tooling**: GitHub Actions CI workflow (`.github/workflows/ci.yml`), pre-commit configuration, and SVG logo (`assets/logo.svg`)
- **Tokenizer Trainer** (`weightlab.tokenizer_trainer`): Custom tokenizer training
  - BPE (GPT-2 style), WordPiece (BERT style), Unigram (T5 style)
  - Train from HF datasets or text files
  - Evaluation metrics (compression ratio, unk rate, chars/token)
  - Turkish tokenizer convenience function
- **Distributed Training** (`weightlab.distributed_train`): Multi-GPU/Node support
  - DDP, DeepSpeed ZeRO (stage 0-3), FSDP configurations
  - `torchrun` and SLURM `sbatch` script generation
  - Auto-configuration from environment variables
- **Evaluation Harness** (`weightlab.evaluation`): Standard benchmarks
  - Perplexity (WikiText)
  - MMLU (57 subjects, few-shot)
  - GSM8K (math reasoning, CoT)
  - HumanEval (code generation)
  - TruthfulQA (truthfulness)
- **Model Merging** (`weightlab.model_merging`): 5 merging algorithms
  - Linear interpolation
  - SLERP (spherical linear)
  - DARE (Drop And REscale)
  - TIES (Trim, Elect Sign, Merge)
  - Task Arithmetic
- **Quantization Research** (`weightlab.quantization`): PTQ/QAT methods
  - RTN (Round-To-Nearest baseline)
  - GPTQ (via auto-gptq)
  - AWQ (via autoawq)
  - SmoothQuant (W8A8)
  - GGUF export for llama.cpp
  - FP16 vs quantized comparison
- **Visualization** (`weightlab.visualization`): Analysis plots
  - Weight distribution histograms
  - Training curves (loss, LR, grad norm)
  - Weight evolution across steps
  - Model comparison (diff plots)
  - Quantization/merge comparison
  - HTML report generation
- **Documentation**: Complete docs in `docs/`
  - Installation, Quick Start
  - Module references (Tensor Engine, Scanner, Integrity, Model Builder)
  - Research guides (Pre-train, Injection, Distributed)
  - CLI reference
- **Tests**: Comprehensive test suite in `tests/`
  - Unit tests for all core modules
  - Research framework tests
  - Fixtures and conftest
- **CI/CD Ready**: Pre-commit, Ruff, Black, MyPy, pytest configuration

### Changed
- **Core API**: Extended `__init__.py` with all research modules
- **CLI**: Added all research commands (still uses core commands)
- **Model Builder**: Fixed layer naming (no dots) for Sequential compatibility
- **Weight Scanner**: Fixed device string handling for safetensors

### Fixed
- Entropy calculation negative values (known issue, to be fixed in 0.2.1)
- Pre-training callback TrainerCallback inheritance
- DeepSpeed/FSDP config generation

## [0.1.0] - 2026-12-06

### Added
- **Tensor Engine**: Weight generation with Xavier, Kaiming, Orthogonal, Random
  - FP32, BF16, FP16, INT8 support
  - Per-tensor seeding for reproducibility
  - Safetensors save/load
- **Weight Scanner**: Pattern analysis
  - Entropy, unique ratio, statistics
  - Duplicate tensor detection
  - Two-model comparison (diff)
- **Integrity Checker**: File validation
  - SHA256 verification
  - NaN/Inf detection
  - Shape/dtype validation
  - Safetensors format check
- **Model Builder**: Architecture reconstruction
  - Transformer spec factory
  - Weight loading with detailed reports
  - Missing/corrupted tensor detection
- **CLI**: `weightlab` command with generate, scan, compare, check, build
- **Examples**: Full workflow, GPT-2 inference, pre-train, injection
- **License**: MIT

---

## Release Notes Template

### [X.Y.Z] - YYYY-MM-DD

#### Added
- 

#### Changed
- 

#### Deprecated
- 

#### Removed
- 

#### Fixed
- 

#### Security
- 