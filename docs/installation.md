# Installation

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU acceleration)

## Install from Source

```bash
git clone https://github.com/th3n3xtg3n3ration/WeightLabAI.git
cd WeightLabAI
pip install -e .
```

## Install with Optional Dependencies

```bash
# Development tools
pip install -e ".[dev]"

# Distributed training (DeepSpeed)
pip install deepspeed

# Quantization (GPTQ, AWQ)
pip install auto-gptq autoawq

# Model editing (ROME/MEMIT)
pip install rome memit

# Visualization
pip install matplotlib seaborn tensorboard
```

## Verify Installation

```python
from weightlab import TensorEngine, WeightScanner, IntegrityChecker, ModelBuilder

# Test core imports
engine = TensorEngine()
scanner = WeightScanner()
checker = IntegrityChecker()
builder = ModelBuilder()

print("WeightLab AI installed successfully!")
print(f"Version: {weightlab.__version__}")
```

## Docker

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app
COPY . .
RUN pip install -e ".[dev]"

CMD ["python", "examples/pretrain_example.py"]
```

```bash
docker build -t weightlab .
docker run --gpus all weightlab
```

## Troubleshooting

### CUDA Issues
```bash
# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall with correct CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Protobuf Version Conflict
```bash
# If tensorboard fails
pip install --upgrade protobuf
```

### MPS (Apple Silicon)
```bash
# Use CPU or MPS
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## Development Setup

```bash
# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v

# Type check
mypy weightlab/

# Lint
ruff check weightlab/
```