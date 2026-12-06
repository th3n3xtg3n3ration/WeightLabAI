"""
Model Builder - Reconstruct models from weights and architecture
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class LayerSpec:
    name: str
    type: str
    params: Dict[str, Any]
    weight_names: List[str] = field(default_factory=list)


@dataclass
class ModelSpec:
    name: str
    architecture: str
    layers: List[LayerSpec]
    config: Dict[str, Any] = field(default_factory=dict)


class ModelBuilder:
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        self.model: Optional[nn.Module] = None
        self.spec: Optional[ModelSpec] = None

    def build_from_spec(self, spec: ModelSpec) -> nn.Module:
        self.spec = spec
        layers = OrderedDict()

        for layer_spec in spec.layers:
            layer = self._create_layer(layer_spec)
            layers[layer_spec.name] = layer

        self.model = nn.Sequential(layers).to(self.device)
        return self.model

    def _create_layer(self, spec: LayerSpec) -> nn.Module:
        layer_type = spec.type.lower()
        params = spec.params

        if layer_type == "linear":
            return nn.Linear(params["in_features"], params["out_features"], bias=params.get("bias", True))
        elif layer_type == "conv2d":
            return nn.Conv2d(
                params["in_channels"], params["out_channels"],
                kernel_size=params["kernel_size"],
                stride=params.get("stride", 1),
                padding=params.get("padding", 0),
                bias=params.get("bias", True)
            )
        elif layer_type == "layernorm":
            return nn.LayerNorm(params["normalized_shape"], eps=params.get("eps", 1e-5))
        elif layer_type == "embedding":
            return nn.Embedding(params["num_embeddings"], params["embedding_dim"])
        elif layer_type == "multihead_attention":
            return nn.MultiheadAttention(
                params["embed_dim"], params["num_heads"],
                dropout=params.get("dropout", 0.0),
                batch_first=params.get("batch_first", True)
            )
        elif layer_type == "gelu":
            return nn.GELU()
        elif layer_type == "relu":
            return nn.ReLU()
        elif layer_type == "dropout":
            return nn.Dropout(params.get("p", 0.1))
        else:
            raise ValueError(f"Unknown layer type: {spec.type}")

    def load_weights(self, weights: Dict[str, torch.Tensor], strict: bool = True) -> Dict[str, Any]:
        if self.model is None:
            raise ValueError("Model not built yet. Call build_from_spec first.")

        model_dict = self.model.state_dict()
        missing = []
        unexpected = []
        shape_mismatch = []

        for name, param in weights.items():
            if name in model_dict:
                if model_dict[name].shape == param.shape:
                    model_dict[name].copy_(param.to(self.device))
                else:
                    shape_mismatch.append({
                        "name": name,
                        "expected": model_dict[name].shape,
                        "got": param.shape
                    })
            else:
                unexpected.append(name)

        for name in model_dict:
            if name not in weights:
                missing.append(name)

        if strict and (missing or unexpected or shape_mismatch):
            raise RuntimeError(f"Weight loading issues: missing={len(missing)}, unexpected={len(unexpected)}, shape_mismatch={len(shape_mismatch)}")

        self.model.load_state_dict(model_dict, strict=False)

        return {
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "shape_mismatches": shape_mismatch,
            "loaded_count": len(weights) - len(unexpected) - len(shape_mismatch)
        }

    def detect_missing_tensors(self, expected_specs: List[Dict], weights: Dict[str, torch.Tensor]) -> List[str]:
        expected_names = {s["name"] for s in expected_specs}
        found_names = set(weights.keys())
        return list(expected_names - found_names)

    def detect_corrupted_tensors(self, weights: Dict[str, torch.Tensor]) -> List[str]:
        corrupted = []
        for name, tensor in weights.items():
            if torch.isnan(tensor).any() or torch.isinf(tensor).any() or tensor.numel() == 0:
                corrupted.append(name)
        return corrupted

    def save_model(self, path: str):
        if self.model is None:
            raise ValueError("No model to save")
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "spec": self.spec.__dict__ if self.spec else None
        }, path)

    def load_model(self, path: str) -> nn.Module:
        import torch.serialization

        from weightlab.model_builder import LayerSpec, ModelSpec
        torch.serialization.add_safe_globals([LayerSpec, ModelSpec])
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if "spec" in checkpoint and checkpoint["spec"]:
            self.spec = ModelSpec(**checkpoint["spec"])
            self.build_from_spec(self.spec)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        return self.model

    def get_model_info(self) -> Dict[str, Any]:
        if self.model is None:
            return {}

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "layers": len(list(self.model.modules())) - 1,
            "device": str(self.device)
        }


def create_transformer_spec(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    intermediate_size: int,
    max_seq_len: int
) -> ModelSpec:
    layers = []

    layers.append(LayerSpec(
        name="embedding",
        type="embedding",
        params={"num_embeddings": vocab_size, "embedding_dim": hidden_size},
        weight_names=["embedding.weight"]
    ))

    for i in range(num_layers):
        layers.append(LayerSpec(
            name=f"layer{i}_ln1",
            type="layernorm",
            params={"normalized_shape": hidden_size},
            weight_names=[f"layer{i}_ln1.weight", f"layer{i}_ln1.bias"]
        ))
        layers.append(LayerSpec(
            name=f"layer{i}_attention",
            type="multihead_attention",
            params={"embed_dim": hidden_size, "num_heads": num_heads, "batch_first": True},
            weight_names=[
                f"layer{i}_attention.in_proj_weight",
                f"layer{i}_attention.in_proj_bias",
                f"layer{i}_attention.out_proj.weight",
                f"layer{i}_attention.out_proj.bias"
            ]
        ))
        layers.append(LayerSpec(
            name=f"layer{i}_ln2",
            type="layernorm",
            params={"normalized_shape": hidden_size},
            weight_names=[f"layer{i}_ln2.weight", f"layer{i}_ln2.bias"]
        ))
        layers.append(LayerSpec(
            name=f"layer{i}_mlp_fc1",
            type="linear",
            params={"in_features": hidden_size, "out_features": intermediate_size},
            weight_names=[f"layer{i}_mlp_fc1.weight", f"layer{i}_mlp_fc1.bias"]
        ))
        layers.append(LayerSpec(
            name=f"layer{i}_mlp_fc2",
            type="linear",
            params={"in_features": intermediate_size, "out_features": hidden_size},
            weight_names=[f"layer{i}_mlp_fc2.weight", f"layer{i}_mlp_fc2.bias"]
        ))

    layers.append(LayerSpec(
        name="final_ln",
        type="layernorm",
        params={"normalized_shape": hidden_size},
        weight_names=["final_ln.weight", "final_ln.bias"]
    ))
    layers.append(LayerSpec(
        name="lm_head",
        type="linear",
        params={"in_features": hidden_size, "out_features": vocab_size, "bias": False},
        weight_names=["lm_head.weight"]
    ))

    return ModelSpec(
        name="transformer_lm",
        architecture="transformer",
        layers=layers,
        config={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "intermediate_size": intermediate_size,
            "max_seq_len": max_seq_len
        }
    )
