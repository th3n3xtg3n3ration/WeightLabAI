# Quantization

```bash
pip install -e ".[quantization]"   # GPTQ and AWQ backends
```

```python
from weightlab import QuantConfig, QuantizationResearcher

config = QuantConfig(method="gptq", bits=4, group_size=128, output_dir="./quantized_4bit")

researcher = QuantizationResearcher(config)
researcher.load_model("./my_model")
researcher.quantize()
researcher.save_quantized()
researcher.measure_model_size()
researcher.evaluate_quantization(["perplexity"], compare_fp16=True)
```

## Methods

| Method | Description | Related options |
|--------|-------------|-----------------|
| `rtn` | Round to nearest, no calibration data | `bits`, `group_size`, `sym` |
| `gptq` | Calibrated post-training quantization | `gptq_dataset`, `gptq_samples`, `gptq_seqlen`, `gptq_damp` |
| `awq` | Activation-aware weight quantization | `awq_dataset`, `awq_samples`, `awq_seqlen` |
| `smoothquant` | Activation smoothing | `smoothquant_alpha` |
| `gguf` | Saves the model and a llama.cpp conversion script | `output_dir`, `bits` |

## Notes

- RTN and SmoothQuant are research implementations that dequantize on the fly. They support
  2 to 8 bits. `save_quantized` stores their result as ordinary weights, so it loads with
  `from_pretrained` but is not smaller; `measure_model_size` reports the size as if packed.
- SmoothQuant calibrates on random inputs. Its activation quantization is not saved.
- An output head tied to the embedding is not quantized.
- The model is kept in memory twice, so that the original can serve as the baseline.
- GGUF models are quantized by llama.cpp and cannot be evaluated here.

## Common defaults

| Option | Default |
|--------|---------|
| `method` | `"gptq"` |
| `bits` | `4` |
| `group_size` | `128` |
| `sym` | `True` |
| `dtype` | `"float16"` |
| `device` | `"cuda"` |
| `output_dir` | `"./quantized_model"` |

CLI equivalent: [`weightlab quantize`](cli.md#quantize).
