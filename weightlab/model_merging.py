#!/usr/bin/env python3
"""
Model Merging for WeightLab
SLERP, DARE, TIES, Linear, Task Arithmetic merging methods
"""
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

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
    # One weight per model (sum=1); for task_arithmetic, one per finetuned model.
    # dare, ties and task_arithmetic treat the first model as the base.
    weights: List[float] = None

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


def _weighted_sum(tensors: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    """Return Σ w_i * t_i."""
    total = torch.zeros_like(tensors[0])
    for tensor, weight in zip(tensors, weights):
        total += weight * tensor
    return total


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
        if method in ("dare", "ties") and len(self.models) < 2:
            raise ValueError(f"{method.upper()} needs a base model + at least 1 other model")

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

    def _model_weights(self, count: int) -> List[float]:
        """Return the configured weights, or equal weights, after checking their number."""
        weights = self.config.weights or [1.0 / count] * count
        if len(weights) != count:
            raise ValueError(f"Expected {count} weights, got {len(weights)}")
        return weights

    def _merge_tensors(
        self, merge_fn: Callable[[List[torch.Tensor]], torch.Tensor]
    ) -> AutoModelForCausalLM:
        """Apply merge_fn to each floating-point tensor and load the result into the first model.

        Results go into new tensors. Writing in place would merge tied weights twice, because
        several state dict keys can share the same storage. Integer and boolean buffers are
        kept from the first model.
        """
        merged_model = self.models[0]
        states = [model.state_dict() for model in self.models]
        merged_state = {}

        with torch.no_grad():
            for key, base in states[0].items():
                if not base.is_floating_point():
                    merged_state[key] = base
                    continue
                tensors = [state[key].to(self.device, dtype=torch.float32) for state in states]
                merged_state[key] = merge_fn(tensors).to(base.device, dtype=base.dtype)

        merged_model.load_state_dict(merged_state)
        return merged_model

    def _merge_linear(self) -> AutoModelForCausalLM:
        """Linear interpolation: θ_merged = Σ w_i * θ_i"""

        weights = self._model_weights(len(self.models))
        if abs(sum(weights) - 1.0) > 1e-3:
            warnings.warn(
                f"Linear merge weights sum to {sum(weights):.4g}, not 1; "
                "this rescales the merged model",
                stacklevel=2,
            )
        print(f"Linear merge with weights: {weights}")

        return self._merge_tensors(lambda tensors: _weighted_sum(tensors, weights))

    def _merge_slerp(self) -> AutoModelForCausalLM:
        """Spherical Linear Interpolation (SLERP) between 2 models."""

        if len(self.models) != 2:
            raise ValueError("SLERP requires exactly 2 models")

        t = self.config.slerp_t
        print(f"SLERP merge with t={t}")

        def slerp(tensors: List[torch.Tensor]) -> torch.Tensor:
            a, b = tensors
            mag_a, mag_b = a.norm(), b.norm()

            # Interpolate direction and magnitude separately
            a_unit = a / (mag_a + 1e-8)
            b_unit = b / (mag_b + 1e-8)
            dot = (a_unit * b_unit).sum().clamp(-1 + 1e-6, 1 - 1e-6)
            omega = torch.acos(dot)
            direction = torch.sin((1 - t) * omega) * a_unit + torch.sin(t * omega) * b_unit

            magnitude = (1 - t) * mag_a + t * mag_b
            return direction / (direction.norm() + 1e-8) * magnitude

        return self._merge_tensors(slerp)

    def _merge_dare(self) -> AutoModelForCausalLM:
        """DARE: Drop And REscale the differences from the first (base) model."""

        weights = self._model_weights(len(self.models))
        prune_ratio = self.config.dare_prune_ratio
        if not 0 <= prune_ratio < 1:
            raise ValueError(f"dare_prune_ratio must be in [0, 1), got {prune_ratio}")

        print(f"DARE merge: weights={weights}, prune_ratio={prune_ratio}")

        def dare(tensors: List[torch.Tensor]) -> torch.Tensor:
            base = tensors[0]
            deltas = []
            for tensor in tensors[1:]:
                delta = tensor - base
                mask = torch.rand_like(delta) >= prune_ratio
                deltas.append(delta * mask / (1 - prune_ratio))
            return base + _weighted_sum(deltas, weights[1:])

        return self._merge_tensors(dare)

    def _merge_ties(self) -> AutoModelForCausalLM:
        """TIES: Trim, Elect Sign, Merge the differences from the first (base) model."""

        weights = self._model_weights(len(self.models))
        trim_ratio = self.config.ties_trim_ratio
        elect_sign = self.config.ties_elect_sign
        if not 0 <= trim_ratio <= 1:
            raise ValueError(f"ties_trim_ratio must be in [0, 1], got {trim_ratio}")
        if elect_sign not in ("sum", "max_freq"):
            raise ValueError(f"Unknown ties_elect_sign: {elect_sign}")

        print(f"TIES merge: weights={weights}, trim_ratio={trim_ratio}")

        def ties(tensors: List[torch.Tensor]) -> torch.Tensor:
            base = tensors[0]

            # TRIM: zero out the smallest differences of each model
            deltas = []
            for tensor in tensors[1:]:
                delta = (tensor - base).flatten()
                n_trim = int(delta.numel() * trim_ratio)
                if n_trim > 0:
                    delta[delta.abs().topk(n_trim, largest=False).indices] = 0
                deltas.append(delta.view(base.shape))
            stacked = torch.stack(deltas)

            # ELECT SIGN: by total value, or by majority with the total breaking ties
            sign = torch.sign(stacked.sum(dim=0))
            if elect_sign == "max_freq":
                majority = torch.sign(torch.sign(stacked).sum(dim=0))
                sign = torch.where(majority != 0, majority, sign)

            # MERGE: only differences that agree with the elected sign contribute
            agreeing = stacked * (torch.sign(stacked) == sign)
            return base + _weighted_sum(list(agreeing), weights[1:])

        return self._merge_tensors(ties)

    def _merge_task_arithmetic(self) -> AutoModelForCausalLM:
        """Task Arithmetic: θ_pre + Σ w_i * (θ_ft_i - θ_pre)."""

        if len(self.models) < 2:
            raise ValueError("Task Arithmetic needs base model + at least 1 finetuned model")

        # First model is base, rest are finetuned
        weights = self._model_weights(len(self.models) - 1)
        print(f"Task Arithmetic: base + {len(weights)} tasks, weights={weights}")

        def task_arithmetic(tensors: List[torch.Tensor]) -> torch.Tensor:
            base = tensors[0]
            return base + _weighted_sum([t - base for t in tensors[1:]], weights)

        return self._merge_tensors(task_arithmetic)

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
        self.tokenizer.save_pretrained(output_dir / "temp_merged")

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
