#!/usr/bin/env python3
"""
Model Merging for WeightLab
SLERP, DARE, TIES, Linear, Task Arithmetic merging methods
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


@dataclass
class MergeConfig:
    """Configuration for model merging."""
    method: str = "linear"  # linear, slerp, dare, ties, task_arithmetic
    models: List[str] = None  # List of model paths
    weights: List[float] = None  # Weights for each model (sum=1)

    # DARE/TIES params
    dare_prune_ratio: float = 0.5  # Fraction of params to reset
    ties_trim_ratio: float = 0.3  # Fraction of smallest magnitude to trim
    ties_elect_sign: str = "sum"  # sum, max_freq

    # SLERP params
    slerp_t: float = 0.5  # Interpolation factor [0,1]

    # General
    task_type: str = "causal"  # causal, masked_lm, seq2seq, base
    dtype: str = "float16"
    device: str = "cuda"
    output_dir: str = "./merged_model"


class ModelMerger:
    """Merge multiple models using various algorithms."""

    def __init__(self, config: MergeConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[config.dtype]
        self.models = []
        self.tokenizer = None

    def load_models(self):
        """Load all models to merge."""
        print(f"Loading {len(self.config.models)} models...")
        model_cls_map = {
            "causal": AutoModelForCausalLM,
            "masked_lm": AutoModelForMaskedLM,
            "seq2seq": AutoModelForSeq2SeqLM,
            "base": AutoModel,
        }
        model_cls = model_cls_map.get(self.config.task_type.lower())
        if model_cls is None:
            raise ValueError(f"Unsupported task_type: {self.config.task_type}")

        for i, path in enumerate(self.config.models):
            print(f"  [{i+1}/{len(self.config.models)}] {path}")
            model = model_cls.from_pretrained(
                path,
                torch_dtype=self.dtype,
                device_map="auto" if self.config.device == "cuda" else None,
                trust_remote_code=True
            )
            model.eval()
            self.models.append(model)

        # Load tokenizer from first model
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.models[0], trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        # Verify same architecture
        self._verify_architecture()

    def _verify_architecture(self):
        """Check all models have same architecture."""
        base_keys = set(self.models[0].state_dict().keys())
        base_shapes = {k: v.shape for k, v in self.models[0].state_dict().items()}

        for i, model in enumerate(self.models[1:], 1):
            keys = set(model.state_dict().keys())
            if keys != base_keys:
                raise ValueError(f"Model {i} has different keys: {keys ^ base_keys}")

            for k, v in model.state_dict().items():
                if v.shape != base_shapes[k]:
                    raise ValueError(f"Model {i} param {k} shape mismatch: {v.shape} vs {base_shapes[k]}")

        print("All models have matching architecture ✓")

    def merge(self) -> AutoModelForCausalLM:
        """Execute merge based on configured method."""

        method = self.config.method.lower()

        if method == "linear":
            return self._merge_linear()
        elif method == "slerp":
            return self._merge_slerp()
        elif method == "dare":
            return self._merge_dare()
        elif method == "ties":
            return self._merge_ties()
        elif method == "task_arithmetic":
            return self._merge_task_arithmetic()
        else:
            raise ValueError(f"Unknown merge method: {method}")

    def _merge_linear(self) -> AutoModelForCausalLM:
        """Linear interpolation: θ_merged = Σ w_i * θ_i"""

        weights = self.config.weights or [1.0 / len(self.models)] * len(self.models)
        weights = torch.tensor(weights, device=self.device, dtype=torch.float32)

        print(f"Linear merge with weights: {weights.tolist()}")

        merged_model = self.models[0]
        merged_state = merged_model.state_dict()

        with torch.no_grad():
            for key in merged_state.keys():
                # Stack all model params
                stacked = torch.stack([
                    model.state_dict()[key].to(self.device, dtype=torch.float32)
                    for model in self.models
                ], dim=0)

                # Weighted average
                merged_state[key].copy_(
                    (stacked * weights.view(-1, *[1]*len(stacked.shape[1:]))).sum(dim=0).to(self.dtype)
                )

        merged_model.load_state_dict(merged_state)
        return merged_model

    def _merge_slerp(self) -> AutoModelForCausalLM:
        """Spherical Linear Interpolation (SLERP) between 2 models."""

        if len(self.models) != 2:
            raise ValueError("SLERP requires exactly 2 models")

        t = self.config.slerp_t
        print(f"SLERP merge with t={t}")

        merged_model = self.models[0]
        merged_state = merged_model.state_dict()

        model_a = self.models[0].state_dict()
        model_b = self.models[1].state_dict()

        with torch.no_grad():
            for key in merged_state.keys():
                a = model_a[key].to(self.device, dtype=torch.float32).flatten()
                b = model_b[key].to(self.device, dtype=torch.float32).flatten()

                # Normalize
                a_norm = a / (a.norm() + 1e-8)
                b_norm = b / (b.norm() + 1e-8)

                # Compute angle
                dot = (a_norm * b_norm).sum().clamp(-1 + 1e-6, 1 - 1e-6)
                omega = torch.acos(dot)
                sin_omega = torch.sin(omega)

                # SLERP formula
                if sin_omega > 1e-6:
                    slerped = (torch.sin((1 - t) * omega) / sin_omega) * a + \
                              (torch.sin(t * omega) / sin_omega) * b
                else:
                    # Fallback to linear if vectors are parallel
                    slerped = (1 - t) * a + t * b

                # Rescale to original magnitude
                mag_a = a.norm()
                mag_b = b.norm()
                mag_interp = (1 - t) * mag_a + t * mag_b
                slerped = slerped / (slerped.norm() + 1e-8) * mag_interp

                merged_state[key].copy_(slerped.view(model_a[key].shape).to(self.dtype))

        merged_model.load_state_dict(merged_state)
        return merged_model

    def _merge_dare(self) -> AutoModelForCausalLM:
        """DARE: Drop And REscale (merge with pruning)."""

        weights = self.config.weights or [1.0 / len(self.models)] * len(self.models)
        prune_ratio = self.config.dare_prune_ratio

        print(f"DARE merge: weights={weights}, prune_ratio={prune_ratio}")

        merged_model = self.models[0]
        merged_state = merged_model.state_dict()

        with torch.no_grad():
            for key in merged_state.keys():
                # Stack params
                stacked = torch.stack([
                    model.state_dict()[key].to(self.device, dtype=torch.float32)
                    for model in self.models
                ], dim=0)

                # DARE: randomly zero out weights then rescale
                # For each model, keep (1 - prune_ratio) fraction
                mask = torch.rand_like(stacked) > prune_ratio
                pruned = stacked * mask.float()

                # Rescale to compensate for dropped weights
                rescaled = pruned / (1 - prune_ratio)

                # Weighted average
                weight_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)
                merged_state[key].copy_(
                    (rescaled * weight_tensor.view(-1, *[1]*len(rescaled.shape[1:]))).sum(dim=0).to(self.dtype)
                )

        merged_model.load_state_dict(merged_state)
        return merged_model

    def _merge_ties(self) -> AutoModelForCausalLM:
        """TIES: Trim, Elect Sign, Merge."""

        weights = self.config.weights or [1.0 / len(self.models)] * len(self.models)
        trim_ratio = self.config.ties_trim_ratio

        print(f"TIES merge: weights={weights}, trim_ratio={trim_ratio}")

        merged_model = self.models[0]
        merged_state = merged_model.state_dict()

        model_states = [m.state_dict() for m in self.models]

        with torch.no_grad():
            for key in merged_state.keys():
                # Stack all model params
                stacked = torch.stack([
                    model_states[i][key].to(self.device, dtype=torch.float32)
                    for i in range(len(self.models))
                ], dim=0)  # [n_models, *shape]

                flat_shape = stacked.shape[1:]
                n_params = np.prod(flat_shape)
                n_trim = int(n_params * trim_ratio)

                # Process each model's params
                processed = []
                for i in range(len(self.models)):
                    param = stacked[i].flatten()

                    # TRIM: zero out smallest magnitude values
                    if n_trim > 0:
                        abs_vals = param.abs()
                        threshold = abs_vals.kthvalue(n_trim).values
                        mask = abs_vals > threshold
                        param = param * mask.float()

                    processed.append(param.view(flat_shape))

                stacked_trimmed = torch.stack(processed, dim=0)

                # ELECT SIGN: determine consensus sign
                if self.config.ties_elect_sign == "sum":
                    sign = torch.sign(stacked_trimmed.sum(dim=0))
                elif self.config.ties_elect_sign == "max_freq":
                    signs = torch.sign(stacked_trimmed)
                    sign = (signs == 1).sum(dim=0) > (signs == -1).sum(dim=0)
                    sign = sign.float() * 2 - 1
                else:
                    sign = torch.ones_like(stacked_trimmed[0])

                # Apply sign consensus
                aligned = stacked_trimmed * sign

                # MERGE: weighted average of magnitude, then apply sign
                weight_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)
                merged_mag = (aligned.abs() * weight_tensor.view(-1, *[1]*len(aligned.shape[1:]))).sum(dim=0)
                merged = merged_mag * sign

                merged_state[key].copy_(merged.to(self.dtype))

        merged_model.load_state_dict(merged_state)
        return merged_model

    def _merge_task_arithmetic(self) -> AutoModelForCausalLM:
        """Task Arithmetic: θ_pre + Σ w_i * (θ_ft_i - θ_pre)."""

        if len(self.models) < 2:
            raise ValueError("Task Arithmetic needs base model + at least 1 finetuned model")

        # First model is base, rest are finetuned
        base_model = self.models[0]
        ft_models = self.models[1:]
        weights = self.config.weights or [1.0 / len(ft_models)] * len(ft_models)

        print(f"Task Arithmetic: base + {len(ft_models)} tasks, weights={weights}")

        base_state = base_model.state_dict()
        ft_states = [m.state_dict() for m in ft_models]

        merged_state = base_state.copy()
        weight_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)

        with torch.no_grad():
            for key in merged_state.keys():
                base_param = base_state[key].to(self.device, dtype=torch.float32)

                # Compute task vectors (ft - base)
                task_vectors = []
                for ft_state in ft_states:
                    ft_param = ft_state[key].to(self.device, dtype=torch.float32)
                    task_vectors.append(ft_param - base_param)

                stacked = torch.stack(task_vectors, dim=0)

                # Weighted sum of task vectors
                delta = (stacked * weight_tensor.view(-1, *[1]*len(stacked.shape[1:]))).sum(dim=0)

                # Apply to base
                merged_state[key].copy_((base_param + delta).to(self.dtype))

        base_model.load_state_dict(merged_state)
        return base_model

    def save_merged(self, merged_model, output_dir: str = None):
        """Save merged model."""

        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        print(f"Saving merged model to {output_dir}...")

        merged_model.save_pretrained(output_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(output_dir)

        # Save merge config
        import json
        with open(Path(output_dir) / "merge_config.json", "w") as f:
            json.dump({
                "method": self.config.method,
                "models": self.config.models,
                "weights": self.config.weights,
                "dare_prune_ratio": self.config.dare_prune_ratio,
                "ties_trim_ratio": self.config.ties_trim_ratio,
                "ties_elect_sign": self.config.ties_elect_sign,
                "slerp_t": self.config.slerp_t
            }, f, indent=2)

        print(f"Merged model saved to {output_dir}")

    def evaluate_merged(self, merged_model, eval_tasks: List[str] = None):
        """Quick evaluation of merged model."""
        from weightlab.evaluation import EvalConfig, EvaluationHarness

        output_dir = Path(self.config.output_dir)
        merged_model.save_pretrained(output_dir / "temp_merged")

        config = EvalConfig(
            model_path=str(output_dir / "temp_merged"),
            tasks=eval_tasks or ["perplexity", "mmlu"],
            device=self.config.device,
            dtype=self.config.dtype,
            output_dir=str(output_dir / "eval_merged")
        )

        harness = EvaluationHarness(config)
        harness.run_all()
        harness.print_summary()


def merge_models(
    model_paths: List[str],
    method: str = "linear",
    weights: List[float] = None,
    output_dir: str = "./merged_model",
    **kwargs
) -> AutoModelForCausalLM:
    """Convenience function for model merging."""

    config = MergeConfig(
        method=method,
        models=model_paths,
        weights=weights,
        output_dir=output_dir,
        **kwargs
    )

    merger = ModelMerger(config)
    merger.load_models()
    merged = merger.merge()
    merger.save_merged(merged)

    return merged


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="Model paths to merge")
    parser.add_argument("--method", choices=["linear", "slerp", "dare", "ties", "task_arithmetic"], default="linear")
    parser.add_argument("--weights", nargs="+", type=float, help="Weights for each model")
    parser.add_argument("--output", default="./merged_model")
    parser.add_argument("--dare-prune", type=float, default=0.5)
    parser.add_argument("--ties-trim", type=float, default=0.3)
    parser.add_argument("--slerp-t", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")

    args = parser.parse_args()

    config = MergeConfig(
        method=args.method,
        models=args.models,
        weights=args.weights,
        output_dir=args.output,
        dare_prune_ratio=args.dare_prune,
        ties_trim_ratio=args.ties_trim,
        slerp_t=args.slerp_t,
        device=args.device,
        dtype=args.dtype
    )

    merger = ModelMerger(config)
    merger.load_models()
    merged = merger.merge()
    merger.save_merged(merged)
