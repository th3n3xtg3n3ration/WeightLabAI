#!/usr/bin/env python3
"""
Quantization Research for WeightLab
PTQ (Post-Training Quantization): RTN, SmoothQuant, GPTQ, AWQ, GGUF export
"""
import copy
import json
import shlex
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)
from transformers.pytorch_utils import Conv1D


@dataclass
class QuantConfig:
    """Configuration for quantization."""
    method: str = "gptq"  # gptq, awq, rtn, smoothquant, gguf
    bits: int = 4  # 2, 3, 4, 8
    group_size: int = 128
    sym: bool = True
    dtype: str = "float16"
    device: str = "cuda"

    # GPTQ specific
    gptq_dataset: str = "wikitext"
    gptq_samples: int = 128
    gptq_seqlen: int = 2048
    gptq_damp: float = 0.01

    # AWQ specific
    awq_dataset: str = "wikitext"
    awq_samples: int = 128
    awq_seqlen: int = 512

    # SmoothQuant
    smoothquant_alpha: float = 0.5

    # Output
    task_type: str = "causal"  # causal, masked_lm, seq2seq, base
    output_dir: str = "./quantized_model"


class QuantizationResearcher:
    """Research and compare quantization methods."""

    def __init__(self, config: QuantConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = None
        self.model_path = None
        self.tokenizer = None
        self.quantized_model = None
        self.results = {}

    def load_model(self, model_path: str):
        """Load FP16/BF16 model for quantization."""

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        torch_dtype = dtype_map.get(self.config.dtype, torch.float16)

        print(f"Loading model from {model_path}...")
        self.model_path = model_path

        model_cls_map = {
            "causal": AutoModelForCausalLM,
            "masked_lm": AutoModelForMaskedLM,
            "seq2seq": AutoModelForSeq2SeqLM,
            "base": AutoModel,
        }
        model_cls = model_cls_map.get(self.config.task_type.lower())
        if model_cls is None:
            raise ValueError(f"Unsupported task_type: {self.config.task_type}")

        self.model = model_cls.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map="auto" if self.config.device == "cuda" else None,
            trust_remote_code=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        print(f"Model loaded: {sum(p.numel() for p in self.model.parameters()):,} params")

    def quantize(self) -> AutoModelForCausalLM:
        """Run quantization based on configured method."""

        method = self.config.method.lower()

        if method == "rtn":
            return self._quantize_rtn()
        elif method == "gptq":
            return self._quantize_gptq()
        elif method == "awq":
            return self._quantize_awq()
        elif method == "smoothquant":
            return self._quantize_smoothquant()
        elif method == "gguf":
            return self._quantize_gguf()
        else:
            raise ValueError(f"Unknown quantization method: {method}")

    def _quantize_rtn(self) -> AutoModelForCausalLM:
        """Round-To-Nearest (RTN) - simple baseline."""

        print(f"RTN Quantization: {self.config.bits}-bit, group_size={self.config.group_size}")

        self.quantized_model = rtn_quantize(
            copy.deepcopy(self.model),  # keep the original as the baseline
            bits=self.config.bits,
            group_size=self.config.group_size,
            sym=self.config.sym
        )

        return self.quantized_model

    def _quantize_gptq(self) -> AutoModelForCausalLM:
        """GPTQ Quantization (requires auto-gptq)."""

        try:
            from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        except ImportError:
            raise ImportError("Install auto-gptq: pip install auto-gptq")

        print(f"GPTQ Quantization: {self.config.bits}-bit, group_size={self.config.group_size}")

        quantize_config = BaseQuantizeConfig(
            bits=self.config.bits,
            group_size=self.config.group_size,
            damp_percent=self.config.gptq_damp,
            desc_act=False,
            static_groups=False,
            sym=self.config.sym,
            true_sequential=True
        )

        texts = self._calibration_texts(self.config.gptq_dataset, self.config.gptq_samples)
        calibration_data = [
            dict(
                self.tokenizer(
                    text, truncation=True, max_length=self.config.gptq_seqlen, return_tensors="pt"
                )
            )
            for text in texts
        ]

        self.quantized_model = AutoGPTQForCausalLM.from_pretrained(
            self.model_path, quantize_config=quantize_config, trust_remote_code=True
        )
        self.quantized_model.quantize(calibration_data)

        return self.quantized_model

    @staticmethod
    def _calibration_texts(dataset_name: str, num_samples: int) -> List[str]:
        """Return up to num_samples non-empty texts from the calibration dataset."""
        from datasets import load_dataset

        dataset = load_dataset(dataset_name, "wikitext-2-raw-v1", split="train").shuffle(seed=42)
        texts = []
        for item in dataset:
            if len(texts) >= num_samples:
                break
            if item["text"].strip():
                texts.append(item["text"])
        return texts

    def _quantize_awq(self) -> AutoModelForCausalLM:
        """AWQ Quantization (requires autoawq)."""

        try:
            from awq import AutoAWQForCausalLM
        except ImportError:
            raise ImportError("Install autoawq: pip install autoawq")

        print(f"AWQ Quantization: {self.config.bits}-bit, group_size={self.config.group_size}")

        quant_config = {
            "zero_point": True,
            "q_group_size": self.config.group_size,
            "w_bit": self.config.bits,
            "version": "GEMM"
        }

        texts = self._calibration_texts(self.config.awq_dataset, self.config.awq_samples)

        self.quantized_model = AutoAWQForCausalLM.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.quantized_model.quantize(
            self.tokenizer,
            quant_config=quant_config,
            calib_data=texts,
            max_calib_samples=self.config.awq_samples,
            max_calib_seq_len=self.config.awq_seqlen,
        )

        return self.quantized_model

    def _quantize_smoothquant(self) -> AutoModelForCausalLM:
        """SmoothQuant: W8A8 quantization with channel migration."""

        print(f"SmoothQuant: W{self.config.bits}A{self.config.bits}, alpha={self.config.smoothquant_alpha}")

        self.quantized_model = smoothquant_quantize(
            copy.deepcopy(self.model),  # keep the original as the baseline
            bits=self.config.bits,
            alpha=self.config.smoothquant_alpha
        )

        return self.quantized_model

    def _quantize_gguf(self) -> AutoModelForCausalLM:
        """GGUF quantization for llama.cpp compatibility."""

        quant_types = {2: "Q2_K", 3: "Q3_K_M", 4: "Q4_K_M", 5: "Q5_K_M", 6: "Q6_K", 8: "Q8_0"}
        quant_type = quant_types.get(self.config.bits)
        if quant_type is None:
            raise ValueError(f"GGUF supports {sorted(quant_types)} bits, got {self.config.bits}")

        print(f"GGUF Export: {self.config.bits}-bit")

        # Save model for llama.cpp conversion
        output_dir = Path(self.config.output_dir) / "gguf_source"
        output_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(output_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(output_dir)

        # Generate conversion commands
        gguf_dir = Path(self.config.output_dir).resolve()
        source = shlex.quote(str(output_dir.resolve()))
        f16_file = shlex.quote(str(gguf_dir / "model-f16.gguf"))
        quant_file = shlex.quote(str(gguf_dir / f"model-{quant_type}.gguf"))
        cmd = f"""
# Convert to GGUF, then quantize (run in a built llama.cpp repo)
python convert_hf_to_gguf.py {source} --outfile {f16_file} --outtype f16
./build/bin/llama-quantize {f16_file} {quant_file} {quant_type}
"""
        with open(Path(self.config.output_dir) / "convert_gguf.sh", "w") as f:
            f.write(cmd)

        print("Model saved for GGUF conversion. Run:")
        print(cmd)

        self.quantized_model = self.model  # Return original for evaluation
        return self.quantized_model

    def save_quantized(self, output_dir: str = None) -> str:
        """Save the quantized model so that it can be loaded with from_pretrained.

        RTN and SmoothQuant results are saved as ordinary weights that include the
        quantization error, so the files are not smaller. SmoothQuant's activation
        quantization is not saved.
        """
        if self.quantized_model is None:
            raise ValueError("Call quantize() before saving")

        output_dir = str(output_dir or self.config.output_dir)
        if hasattr(self.quantized_model, "save_quantized"):  # GPTQ and AWQ wrappers
            self.quantized_model.save_quantized(output_dir)
        else:
            model = self.model
            if self.quantized_model is not self.model:
                model = copy.deepcopy(self.model)
                with torch.no_grad():
                    for name, module in self.quantized_model.named_modules():
                        if isinstance(module, (QuantizedLinear, SmoothQuantLinear)):
                            target = model.get_submodule(name)
                            weight = module.dequantized_weight()
                            target.weight.copy_(weight.t() if isinstance(target, Conv1D) else weight)
            model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        return output_dir

    def _evaluate(self, name: str, tasks: List[str], model=None, model_path: str = "") -> Dict:
        """Evaluate a model in memory, or load it from model_path if none is given."""
        from weightlab.evaluation import EvalConfig, EvaluationHarness

        harness = EvaluationHarness(EvalConfig(
            model_path=model_path,
            tasks=tasks,
            device=self.config.device,
            dtype=self.config.dtype,
            output_dir=str(Path(self.config.output_dir) / f"eval_{name}")
        ))
        if model is not None:
            harness.model = model.eval()
            harness.tokenizer = copy.deepcopy(self.tokenizer)
            harness.tokenizer.padding_side = "left"
        harness.run_all()
        return harness.results

    def evaluate_quantization(
        self,
        eval_tasks: List[str] = None,
        compare_fp16: bool = True
    ) -> Dict[str, Any]:
        """Evaluate quantized model vs FP16 baseline."""

        if self.config.method.lower() == "gguf":
            raise ValueError("GGUF models are quantized by llama.cpp; evaluate them there")
        if self.quantized_model is None:
            self.quantize()

        tasks = eval_tasks or ["perplexity", "mmlu"]
        results = {"quantized": {}, "fp16": {}}

        print("Evaluating quantized model...")
        if hasattr(self.quantized_model, "save_quantized"):  # GPTQ and AWQ wrappers
            path = self.save_quantized(str(Path(self.config.output_dir) / "temp_quantized"))
            results["quantized"] = self._evaluate("quantized", tasks, model_path=path)
        else:
            results["quantized"] = self._evaluate("quantized", tasks, model=self.quantized_model)

        if compare_fp16 and self.model is not None:
            print("Evaluating FP16 baseline...")
            results["fp16"] = self._evaluate("fp16", tasks, model=self.model)

        # Compare
        self._compare_results(results)

        # Save results
        with open(Path(self.config.output_dir) / "quantization_results.json", "w") as f:
            json.dump(results, f, indent=2)

        return results

    def _compare_results(self, results: Dict):
        """Print comparison between quantized and FP16."""

        print("\n" + "=" * 60)
        print("QUANTIZATION COMPARISON")
        print("=" * 60)

        for task in results["quantized"]:
            if task in results["fp16"]:
                q = results["quantized"][task]
                f = results["fp16"][task]

                if task == "perplexity":
                    deg = (q["perplexity"] - f["perplexity"]) / f["perplexity"] * 100
                    print(f"  Perplexity: FP16={f['perplexity']:.4f} | {self.config.bits}bit={q['perplexity']:.4f} | Δ={deg:+.2f}%")
                elif task == "mmlu":
                    deg = (q["overall_accuracy"] - f["overall_accuracy"]) * 100
                    print(f"  MMLU: FP16={f['overall_accuracy']:.4f} | {self.config.bits}bit={q['overall_accuracy']:.4f} | Δ={deg:+.2f}%")
                elif task == "gsm8k":
                    deg = (q["accuracy"] - f["accuracy"]) * 100
                    print(f"  GSM8K: FP16={f['accuracy']:.4f} | {self.config.bits}bit={q['accuracy']:.4f} | Δ={deg:+.2f}%")

        print("=" * 60)

    def measure_model_size(self) -> Dict[str, float]:
        """Compare the size of the weights before and after quantization.

        RTN and SmoothQuant weights are counted at their nominal bit width, as if packed.
        """
        if self.quantized_model is None:
            raise ValueError("Call quantize() before measuring the model size")

        fp16_size = _weight_bytes(self.model) / (1024**3)
        quant_size = _weight_bytes(self.quantized_model) / (1024**3)

        compression = fp16_size / quant_size if quant_size > 0 else 0

        size_info = {
            "fp16_size_gb": fp16_size,
            "quantized_size_gb": quant_size,
            "compression_ratio": compression,
            "size_reduction_percent": (1 - quant_size/fp16_size) * 100 if fp16_size > 0 else 0
        }

        print(f"Model Size: FP16={fp16_size:.2f}GB | {self.config.bits}bit={quant_size:.2f}GB | Compression={compression:.2f}x")

        return size_info


def _weight_bytes(model: nn.Module) -> float:
    """Total size of a model's tensors, counting shared tensors once."""
    total = 0.0
    seen = set()
    for module in model.modules():
        tensors = [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]
        for name, tensor in tensors:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            if name == "weight" and isinstance(module, (QuantizedLinear, SmoothQuantLinear)):
                total += tensor.numel() * module.bits / 8
            else:
                total += tensor.numel() * tensor.element_size()
    return total


# Lightweight quantization kernels (no external deps)
def _check_bits(bits: int) -> None:
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be between 2 and 8, got {bits}")


def _quantizable_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """List linear layers, skipping those that share their weight with an embedding.

    A tied output head is skipped because the embedding keeps the full-precision weight anyway.
    """
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    return [
        (name, module)
        for name, module in model.named_modules()
        if name and isinstance(module, (nn.Linear, Conv1D)) and id(module.weight) not in embeddings
    ]


def _linear_weight(module: nn.Module) -> torch.Tensor:
    """Return the weight as [out_features, in_features]; GPT-2's Conv1D stores it transposed."""
    weight = module.weight.data
    return weight.t() if isinstance(module, Conv1D) else weight


def _replace_module(model: nn.Module, name: str, new_module: nn.Module) -> None:
    parent_name, _, child_name = name.rpartition(".")
    setattr(model.get_submodule(parent_name), child_name, new_module)


class QuantizedLinear(nn.Module):
    """Linear layer with group-wise quantized weights, dequantized on the fly (research only)."""

    def __init__(self, weight, scale, zero_point, bits, group_size, bias=None):
        super().__init__()
        self.register_buffer("weight", weight)  # int8 [out_features, in_features]
        self.register_buffer("scale", scale)  # [out_features, num_groups]
        self.register_buffer("zero_point", zero_point)  # int8 [out_features, num_groups]
        self.register_buffer("bias", bias)
        self.bits = bits
        self.group_size = group_size
        self.out_features, self.in_features = weight.shape

    def _per_weight(self, values: torch.Tensor) -> torch.Tensor:
        """Expand one value per group to one value per weight."""
        expanded = values.float().repeat_interleave(self.group_size, dim=1)
        return expanded[:, : self.in_features]

    def dequantized_weight(self) -> torch.Tensor:
        return (self.weight.float() - self._per_weight(self.zero_point)) * self._per_weight(
            self.scale
        )

    def forward(self, x):
        return F.linear(x, self.dequantized_weight().to(x.dtype), self.bias)


class SmoothQuantLinear(nn.Module):
    """Linear layer with smoothed int8 weights and dynamically quantized inputs."""

    def __init__(self, weight, w_scale, x_scale, bits, bias=None):
        super().__init__()
        self.register_buffer("weight", weight)  # int8 [out_features, in_features]
        self.register_buffer("w_scale", w_scale)  # [out_features, 1]
        self.register_buffer("x_scale", x_scale)  # [in_features]
        self.register_buffer("bias", bias)
        self.bits = bits
        self.out_features, self.in_features = weight.shape

    def dequantized_weight(self) -> torch.Tensor:
        """Weight for unscaled inputs. Activation quantization is not represented."""
        return self.weight.float() * self.w_scale.float() * self.x_scale.float()

    def forward(self, x):
        qmax = 2 ** (self.bits - 1) - 1
        # float32 avoids overflow when a scaling factor is large
        x_scaled = x.float() * self.x_scale.float()
        # One scale for the whole tensor: smoothing exists to make this accurate
        step = x_scaled.abs().amax().clamp(min=1e-8) / qmax
        x_dq = torch.round(x_scaled / step).clamp(-qmax, qmax) * step

        bias = self.bias.float() if self.bias is not None else None
        out = F.linear(x_dq, self.weight.float() * self.w_scale.float(), bias)
        return out.to(x.dtype)


def rtn_quantize(model, bits: int = 4, group_size: int = 128, sym: bool = True):
    """Simple Round-To-Nearest quantization. Replaces the model's linear layers in place."""

    _check_bits(bits)
    if group_size < 1:
        raise ValueError(f"group_size must be positive, got {group_size}")

    for name, module in _quantizable_layers(model):
        weight = _linear_weight(module).float()
        out_features, in_features = weight.shape

        # Zero padding makes the last group full; it does not change the group's range
        padded = F.pad(weight, (0, -in_features % group_size))
        grouped = padded.view(out_features, -1, group_size)

        qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        if sym:
            qmin = -qmax
            scale = grouped.abs().amax(dim=2, keepdim=True) / qmax
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            zero_point = torch.zeros_like(scale)
        else:
            # The range must include 0 so that the zero point fits in the integer range
            min_val = grouped.amin(dim=2, keepdim=True).clamp(max=0)
            max_val = grouped.amax(dim=2, keepdim=True).clamp(min=0)
            scale = (max_val - min_val) / (qmax - qmin)
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            zero_point = torch.round(qmin - min_val / scale).clamp(qmin, qmax)

        quantized = torch.round(grouped / scale + zero_point).clamp(qmin, qmax)
        quantized = quantized.view(out_features, -1)[:, :in_features]

        bias = module.bias.data.clone() if module.bias is not None else None
        _replace_module(model, name, QuantizedLinear(
            quantized.to(torch.int8).contiguous(),
            scale.squeeze(2),
            zero_point.squeeze(2).to(torch.int8),
            bits,
            group_size,
            bias,
        ))

    return model


def _collect_activation_max(model, layers, num_samples: int) -> Dict[str, torch.Tensor]:
    """Run random inputs through the model and record the largest input per channel."""
    activations_max = {}

    def hook_fn(name):
        def hook(module, inputs, output):
            act = inputs[0].detach()
            channel_max = act.abs().reshape(-1, act.shape[-1]).amax(dim=0)
            if name in activations_max:
                channel_max = torch.maximum(activations_max[name], channel_max)
            activations_max[name] = channel_max
        return hook

    handles = [module.register_forward_hook(hook_fn(name)) for name, module in layers]

    parameter = next(model.parameters())
    config = getattr(model, "config", None)
    embedding = next((m for m in model.modules() if isinstance(m, nn.Embedding)), None)
    vocab_size = (
        getattr(config, "vocab_size", None)
        or getattr(model, "vocab_size", None)
        or (embedding.num_embeddings if embedding is not None else 32000)
    )
    hidden_size = getattr(config, "hidden_size", None) or 768
    seq_len = min(128, getattr(config, "max_position_embeddings", None) or 128)

    def token_input():
        return torch.randint(0, vocab_size, (1, seq_len), device=parameter.device)

    def hidden_input():
        return torch.randn(1, seq_len, hidden_size, device=parameter.device, dtype=parameter.dtype)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            # Models take token IDs or hidden states; use the first input type that works
            for make_input in (token_input, hidden_input):
                try:
                    for _ in range(num_samples):
                        model(make_input())
                    break
                except Exception:
                    continue
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return activations_max


def smoothquant_quantize(model, bits: int = 8, alpha: float = 0.5, num_calibration_samples: int = 128):
    """SmoothQuant W8A8 quantization with channel migration. Modifies the model in place.

    1. Collect the largest activation per input channel, using random calibration inputs
    2. Compute scaling factors per input channel: s = x_max^alpha / w_max^(1-alpha)
    3. Migrate scaling: W' = W * s, X' = X / s
    4. Quantize weights (per output channel) and activations (per tensor)

    Args:
        model: The model to quantize
        bits: Quantization bits (8 for W8A8)
        alpha: Migration strength (0.5 = balanced)
        num_calibration_samples: Number of calibration samples for activation stats
    """

    _check_bits(bits)
    print(f"SmoothQuant: W{bits}A{bits} quantization with alpha={alpha}")

    layers = _quantizable_layers(model)
    activations_max = _collect_activation_max(model, layers, num_calibration_samples)
    missing = [name for name, _ in layers if name not in activations_max]
    if missing:
        warnings.warn(
            f"No activation statistics for {len(missing)} of {len(layers)} layers; "
            "they are quantized without smoothing",
            stacklevel=2,
        )

    qmax = 2 ** (bits - 1) - 1
    for name, module in layers:
        weight = _linear_weight(module).float()

        # Scaling factor per input channel
        if name in activations_max:
            x_max = activations_max[name].float().to(weight.device).clamp(min=1e-5)
            w_max = weight.abs().amax(dim=0).clamp(min=1e-5)
            s = (x_max.pow(alpha) / w_max.pow(1 - alpha)).clamp(min=1e-5)
        else:
            s = torch.ones(weight.shape[1], device=weight.device)

        weight_scaled = weight * s
        w_scale = (weight_scaled.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
        weight_q = torch.round(weight_scaled / w_scale).clamp(-qmax, qmax)

        bias = module.bias.data.clone() if module.bias is not None else None
        _replace_module(
            model, name, SmoothQuantLinear(weight_q.to(torch.int8), w_scale, 1.0 / s, bits, bias)
        )

    print("SmoothQuant quantization complete.")
    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=["rtn", "gptq", "awq", "smoothquant", "gguf"], default="rtn")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--output", default="./quantized_model")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--device", default="cuda")

    args = parser.parse_args()

    config = QuantConfig(
        method=args.method,
        bits=args.bits,
        group_size=args.group_size,
        output_dir=args.output,
        device=args.device
    )

    researcher = QuantizationResearcher(config)
    researcher.load_model(args.model)
    researcher.quantize()
    researcher.save_quantized()

    if args.eval:
        researcher.evaluate_quantization()

    researcher.measure_model_size()
