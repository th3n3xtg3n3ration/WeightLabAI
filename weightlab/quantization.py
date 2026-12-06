#!/usr/bin/env python3
"""
Quantization Research for WeightLab
PTQ (Post-Training Quantization), QAT (Quantization-Aware Training), GPTQ, AWQ, GGUF
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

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


@dataclass
class QuantConfig:
    """Configuration for quantization."""
    method: str = "gptq"  # gptq, awq, rtn, smoothquant, qat, gguf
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
        self.tokenizer = None
        self.quantized_model = None
        self.results = {}

    def load_model(self, model_path: str):
        """Load FP16/BF16 model for quantization."""

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        torch_dtype = dtype_map.get(self.config.dtype, torch.float16)

        print(f"Loading model from {model_path}...")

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
            self.model,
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

        # Prepare calibration data
        from datasets import load_dataset
        dataset = load_dataset(self.config.gptq_dataset, "wikitext-2-raw-v1", split="train")
        dataset = dataset.shuffle(seed=42).select(range(self.config.gptq_samples))

        def tokenize_fn(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=self.config.gptq_seqlen,
                padding="max_length",
                return_tensors="pt"
            )

        calibration_data = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
        calibration_data.set_format(type="torch", columns=["input_ids", "attention_mask"])

        # Quantize
        self.quantized_model = AutoGPTQForCausalLM.from_pretrained(
            self.config.model_path if hasattr(self.config, 'model_path') else self.model,
            quantize_config=quantize_config,
            device_map="auto"
        )

        self.quantized_model.quantize(calibration_data)

        return self.quantized_model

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

        # Calibration data
        from datasets import load_dataset
        dataset = load_dataset(self.config.awq_dataset, "wikitext-2-raw-v1", split="train")
        dataset = dataset.shuffle(seed=42).select(range(self.config.awq_samples))

        calib_data = []
        for item in dataset:
            tokens = self.tokenizer(item["text"], truncation=True, max_length=self.config.awq_seqlen, return_tensors="pt")
            calib_data.append(tokens.input_ids)

        # Quantize
        self.quantized_model = AutoAWQForCausalLM.from_pretrained(
            self.model,
            **quant_config
        )

        self.quantized_model.quantize(calib_data)

        return self.quantized_model

    def _quantize_smoothquant(self) -> AutoModelForCausalLM:
        """SmoothQuant: W8A8 quantization with channel migration."""

        print(f"SmoothQuant: W{self.config.bits}A{self.config.bits}, alpha={self.config.smoothquant_alpha}")

        # This is a simplified version - real SmoothQuant needs per-channel scaling

        self.quantized_model = smoothquant_quantize(
            self.model,
            bits=self.config.bits,
            alpha=self.config.smoothquant_alpha
        )

        return self.quantized_model

    def _quantize_gguf(self) -> AutoModelForCausalLM:
        """GGUF quantization for llama.cpp compatibility."""

        print(f"GGUF Export: {self.config.bits}-bit")

        # Save model for llama.cpp conversion
        output_dir = Path(self.config.output_dir) / "gguf_source"
        output_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(output_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(output_dir)

        # Generate conversion command
        cmd = f"""
# Convert to GGUF (run in llama.cpp repo)
python convert.py {output_dir} \\
    --outfile {self.config.output_dir}/model.q{self.config.bits}_K.gguf \\
    --outtype q{self.config.bits}_K
"""
        with open(Path(self.config.output_dir) / "convert_gguf.sh", "w") as f:
            f.write(cmd)

        print("Model saved for GGUF conversion. Run:")
        print(cmd)

        self.quantized_model = self.model  # Return original for evaluation
        return self.quantized_model

    def evaluate_quantization(
        self,
        eval_tasks: List[str] = None,
        compare_fp16: bool = True
    ) -> Dict[str, Any]:
        """Evaluate quantized model vs FP16 baseline."""

        from weightlab.evaluation import EvalConfig, EvaluationHarness

        if self.quantized_model is None:
            self.quantize()

        # Save quantized model temporarily
        temp_dir = Path(self.config.output_dir) / "temp_quantized"
        temp_dir.mkdir(parents=True, exist_ok=True)
        self.quantized_model.save_pretrained(temp_dir)
        self.tokenizer.save_pretrained(temp_dir)

        results = {"quantized": {}, "fp16": {}}

        # Evaluate quantized
        print("Evaluating quantized model...")
        config = EvalConfig(
            model_path=str(temp_dir),
            tasks=eval_tasks or ["perplexity", "mmlu"],
            device=self.config.device,
            dtype=self.config.dtype,
            output_dir=str(Path(self.config.output_dir) / "eval_quantized")
        )

        harness = EvaluationHarness(config)
        harness.run_all()
        results["quantized"] = harness.results

        # Evaluate FP16 baseline
        if compare_fp16 and self.model is not None:
            print("Evaluating FP16 baseline...")
            fp16_dir = Path(self.config.output_dir) / "temp_fp16"
            fp16_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(fp16_dir)
            self.tokenizer.save_pretrained(fp16_dir)

            config.model_path = str(fp16_dir)
            config.output_dir = str(Path(self.config.config.output_dir) / "eval_fp16")

            harness_fp16 = EvaluationHarness(config)
            harness_fp16.run_all()
            results["fp16"] = harness_fp16.results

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
        """Measure model size before/after quantization."""


        # FP16 size
        fp16_dir = Path(self.config.output_dir) / "temp_fp16"
        fp16_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(fp16_dir)

        fp16_size = sum(f.stat().st_size for f in fp16_dir.rglob("*.safetensors")) / (1024**3)

        # Quantized size
        quant_dir = Path(self.config.output_dir) / "temp_quantized"
        quant_dir.mkdir(parents=True, exist_ok=True)
        self.quantized_model.save_pretrained(quant_dir)

        quant_size = sum(f.stat().st_size for f in quant_dir.rglob("*.safetensors")) / (1024**3)

        compression = fp16_size / quant_size if quant_size > 0 else 0

        size_info = {
            "fp16_size_gb": fp16_size,
            "quantized_size_gb": quant_size,
            "compression_ratio": compression,
            "size_reduction_percent": (1 - quant_size/fp16_size) * 100 if fp16_size > 0 else 0
        }

        print(f"Model Size: FP16={fp16_size:.2f}GB | {self.config.bits}bit={quant_size:.2f}GB | Compression={compression:.2f}x")

        return size_info


# Lightweight quantization kernels (no external deps)
def rtn_quantize(model, bits: int = 4, group_size: int = 128, sym: bool = True):
    """Simple Round-To-Nearest quantization."""

    class QuantizedLinear(nn.Module):
        def __init__(self, weight, scale, zero_point, bits, group_size):
            super().__init__()
            self.register_buffer("weight", weight)  # quantized weight [out_features, in_features]
            self.register_buffer("scale", scale)    # [out_features, num_groups, 1]
            self.register_buffer("zero_point", zero_point)  # [out_features, num_groups, 1]
            self.bits = bits
            self.group_size = group_size
            self.in_features = weight.shape[1]
            self.out_features = weight.shape[0]
            self.num_groups = (self.in_features + group_size - 1) // group_size

        def forward(self, x):
            # Dequantize on the fly (slow, for research only)
            # weight: [out_features, in_features]
            # scale/zero_point: [out_features, num_groups, 1]

            # Pad weight if needed to make it divisible by group_size
            pad_size = self.num_groups * self.group_size - self.in_features
            if pad_size > 0:
                weight_padded = F.pad(self.weight, (0, pad_size), value=0)
            else:
                weight_padded = self.weight

            # Reshape weight to groups: [out_features, num_groups, group_size]
            w_grouped = weight_padded.view(self.out_features, self.num_groups, self.group_size)
            # scale/zero_point: [out_features, num_groups, 1] -> [out_features, num_groups, group_size]
            scale_expanded = self.scale.expand(-1, -1, self.group_size)
            zp_expanded = self.zero_point.expand(-1, -1, self.group_size)

            # Dequantize: (weight - zp) * scale
            w_dequant = (w_grouped.float() - zp_expanded.float()) * scale_expanded.float()

            # Flatten back to [out_features, in_features] (remove padding)
            w_dequant = w_dequant.view(self.out_features, -1)[:, :self.in_features]

            return F.linear(x, w_dequant.to(x.dtype))

    quantized_model = model

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data

            # Group quantization PER OUTPUT FEATURE
            orig_shape = weight.shape
            out_features, in_features = orig_shape
            num_groups = (in_features + group_size - 1) // group_size

            # Pad weight if needed for group quantization
            pad_size = num_groups * group_size - in_features
            if pad_size > 0:
                weight_padded = F.pad(weight, (0, pad_size), value=0)
            else:
                weight_padded = weight

            # Reshape to [out_features, num_groups, group_size]
            weight_grouped = weight_padded.view(out_features, num_groups, group_size)

            if sym:
                max_val = weight_grouped.abs().max(dim=2, keepdim=True).values  # [out_features, num_groups, 1]
                scale = max_val / (2**(bits-1) - 1)
                zero_point = torch.zeros_like(scale)
            else:
                min_val = weight_grouped.min(dim=2, keepdim=True).values
                max_val = weight_grouped.max(dim=2, keepdim=True).values
                scale = (max_val - min_val) / (2**bits - 1)
                zero_point = -min_val / scale

            quantized = torch.round(weight_grouped / scale + zero_point).clamp(0, 2**bits - 1)
            quantized = quantized.view(orig_shape)

            # Replace module
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model

            setattr(parent, child_name, QuantizedLinear(
                quantized, scale, zero_point, bits, group_size
            ))

    return quantized_model


def smoothquant_quantize(model, bits: int = 8, alpha: float = 0.5, num_calibration_samples: int = 128):
    """SmoothQuant W8A8 quantization with channel migration.
    
    Implements the core SmoothQuant algorithm:
    1. Collect activation statistics (per-channel max abs) using calibration data
    2. Compute per-channel scaling factors: s = (x_max^alpha) / (w_max^(1-alpha))
    3. Migrate scaling: W' = W * s, X' = X / s
    4. Quantize both weights and activations to INT8
    
    Args:
        model: The model to quantize
        bits: Quantization bits (8 for W8A8)
        alpha: Migration strength (0.5 = balanced, 0 = weight-only, 1 = activation-only)
        num_calibration_samples: Number of calibration samples for activation stats
    """

    print(f"SmoothQuant: W{bits}A{bits} quantization with alpha={alpha}")

    device = next(model.parameters()).device

    # Step 1: Collect activation statistics
    # We need to run forward passes to get activation ranges
    activations_max = {}  # name -> max activation per channel (input to linear)

    def hook_fn(name):
        def hook(module, input, output):
            # input[0] shape: [..., in_features] - this is what we need for SmoothQuant
            # We want per-channel (in_features) max over batch/sequence dims
            act = input[0]
            if act.dim() >= 3:
                # Per-channel max over batch and sequence dimensions
                channel_max = act.abs().amax(dim=tuple(range(act.dim() - 1)))
            else:
                channel_max = act.abs().amax(dim=0)
            if name not in activations_max:
                activations_max[name] = channel_max.detach()
            else:
                activations_max[name] = torch.maximum(activations_max[name], channel_max.detach())
        return hook

    # Register hooks on all Linear layers
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handle = module.register_forward_hook(hook_fn(name))
            handles.append(handle)

    # Generate dummy calibration data
    model.eval()
    with torch.no_grad():
        # Determine vocab_size and input shape for calibration
        vocab_size = 32000
        seq_len = 128
        batch_size = 1

        # Try to get vocab_size from model config if available
        if hasattr(model, 'config') and hasattr(model.config, 'vocab_size'):
            vocab_size = model.config.vocab_size
        elif hasattr(model, 'vocab_size'):
            vocab_size = model.vocab_size

        # Try to run forward with dummy input
        for _ in range(num_calibration_samples):
            try:
                # For transformers models
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
                _ = model(input_ids)
            except Exception:
                # For simple models or models needing different inputs
                try:
                    # Try with random hidden states
                    hidden_size = 768
                    if hasattr(model, 'config') and hasattr(model.config, 'hidden_size'):
                        hidden_size = model.config.hidden_size
                    x = torch.randn(batch_size, seq_len, hidden_size, device=device)
                    _ = model(x)
                except Exception:
                    pass

    # Remove hooks
    for handle in handles:
        handle.remove()

    # Step 2-4: Apply SmoothQuant to each Linear layer
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data  # [out_features, in_features]

            # Get activation max for this layer's input
            # The input to this linear layer comes from the previous layer's output
            # We need to find which activation corresponds to this layer's input
            # For simplicity, we use the activation max of this layer's output
            # (which is the input to the NEXT layer)
            act_max = activations_max.get(name)
            if act_max is None:
                # Fallback: use weight statistics (per input channel)
                act_max = weight.abs().amax(dim=0)

            # Ensure act_max has correct dimension (in_features)
            if act_max.numel() != weight.shape[1]:
                # Fallback to weight statistics
                act_max = weight.abs().amax(dim=0)

            # Compute per-channel scaling factors
            # w_max: max per output channel (out_features)
            w_max = weight.abs().amax(dim=1)  # [out_features]
            # x_max: max per input channel (in_features)
            x_max = act_max.clamp(min=1e-8)  # Avoid division by zero

            # SmoothQuant scaling: s = x_max^alpha / w_max^(1-alpha)
            # s_weight is per input channel (in_features)
            s_weight = (x_max.pow(alpha) / w_max.mean().clamp(min=1e-8).pow(1 - alpha)).clamp(min=1e-8)

            # Apply scaling to weight
            # weight: [out_features, in_features]
            # s_weight: [in_features] - broadcast to weight
            weight_scaled = weight * s_weight.view(1, -1)

            # Quantize weight to INT8 (symmetric)
            w_scale = weight_scaled.abs().amax(dim=1, keepdim=True) / (2**(bits-1) - 1)
            w_scale = w_scale.clamp(min=1e-8)
            weight_q = torch.round(weight_scaled / w_scale).clamp(-(2**(bits-1)), 2**(bits-1)-1)
            weight_dq = weight_q * w_scale

            # For activations, we need to scale by 1/s_weight
            # This is applied during forward pass

            # Replace with quantized linear module
            class SmoothQuantLinear(nn.Module):
                def __init__(self, weight_q, w_scale, x_scale):
                    super().__init__()
                    self.register_buffer("weight", weight_q.to(torch.int8))
                    self.register_buffer("w_scale", w_scale)  # [out_features, 1]
                    self.register_buffer("x_scale", x_scale)  # [in_features]
                    self.in_features = weight_q.shape[1]
                    self.out_features = weight_q.shape[0]

                def forward(self, x):
                    # x: [..., in_features]
                    # Scale input
                    x_scaled = x * self.x_scale.view(*([1] * (x.dim() - 1)), -1)
                    # Quantize input to INT8
                    x_max = x_scaled.abs().amax(dim=tuple(range(x.dim() - 1)), keepdim=True).clamp(min=1e-8)
                    x_scale_act = x_max / (2**(bits-1) - 1)
                    x_q = torch.round(x_scaled / x_scale_act).clamp(-(2**(bits-1)), 2**(bits-1)-1)
                    x_dq = x_q * x_scale_act

                    # Dequantize weight and compute
                    w_dq = self.weight.float() * self.w_scale.float()
                    return F.linear(x_dq, w_dq.to(x.dtype))

            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model

            # x_scale is 1/s_weight for activation scaling
            x_scale = 1.0 / s_weight
            setattr(parent, child_name, SmoothQuantLinear(weight_q, w_scale, x_scale))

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

    if args.eval:
        researcher.evaluate_quantization()

    researcher.measure_model_size()
