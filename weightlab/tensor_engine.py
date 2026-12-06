"""
Tensor Engine - Mathematical weight generation for AI models
"""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import safetensors.torch
import torch


class DType(Enum):
    FP32 = torch.float32
    BF16 = torch.bfloat16
    FP16 = torch.float16
    INT8 = torch.int8


class InitMethod(Enum):
    RANDOM = "random"
    XAVIER_UNIFORM = "xavier_uniform"
    XAVIER_NORMAL = "xavier_normal"
    KAIMING_UNIFORM = "kaiming_uniform"
    KAIMING_NORMAL = "kaiming_normal"
    ORTHOGONAL = "orthogonal"
    ZEROS = "zeros"
    ONES = "ones"


# Initializers that require float dtype
_FLOAT_INIT_METHODS = {
    InitMethod.RANDOM,
    InitMethod.XAVIER_UNIFORM,
    InitMethod.XAVIER_NORMAL,
    InitMethod.KAIMING_UNIFORM,
    InitMethod.KAIMING_NORMAL,
    InitMethod.ORTHOGONAL,
}

# Initializers compatible with integer dtypes
_INT_COMPATIBLE_METHODS = {
    InitMethod.ZEROS,
    InitMethod.ONES,
}


@dataclass
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: DType = DType.FP32
    init_method: InitMethod = InitMethod.XAVIER_UNIFORM
    seed: Optional[int] = None

    def __post_init__(self):
        """Validate dtype and init_method compatibility."""
        if self.dtype == DType.INT8 and self.init_method in _FLOAT_INIT_METHODS:
            raise ValueError(
                f"Init method {self.init_method.value} requires float dtype. "
                f"Use ZEROS, ONES, or a float dtype (FP32/BF16/FP16) with {self.init_method.value}."
            )


class TensorEngine:
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        self.generated_tensors: Dict[str, torch.Tensor] = {}

    def set_seed(self, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def create_tensor(self, spec: TensorSpec) -> torch.Tensor:
        if spec.seed is not None:
            self.set_seed(spec.seed)

        tensor = torch.empty(spec.shape, dtype=spec.dtype.value, device=self.device)

        if spec.init_method == InitMethod.RANDOM:
            torch.nn.init.normal_(tensor, mean=0.0, std=0.02)
        elif spec.init_method == InitMethod.XAVIER_UNIFORM:
            torch.nn.init.xavier_uniform_(tensor)
        elif spec.init_method == InitMethod.XAVIER_NORMAL:
            torch.nn.init.xavier_normal_(tensor)
        elif spec.init_method == InitMethod.KAIMING_UNIFORM:
            torch.nn.init.kaiming_uniform_(tensor, nonlinearity='relu')
        elif spec.init_method == InitMethod.KAIMING_NORMAL:
            torch.nn.init.kaiming_normal_(tensor, nonlinearity='relu')
        elif spec.init_method == InitMethod.ORTHOGONAL:
            torch.nn.init.orthogonal_(tensor)
        elif spec.init_method == InitMethod.ZEROS:
            torch.nn.init.zeros_(tensor)
        elif spec.init_method == InitMethod.ONES:
            torch.nn.init.ones_(tensor)

        self.generated_tensors[spec.name] = tensor
        return tensor

    def create_tensors(self, specs: List[TensorSpec]) -> Dict[str, torch.Tensor]:
        return {spec.name: self.create_tensor(spec) for spec in specs}

    def save_safetensors(self, path: str, tensors: Optional[Dict[str, torch.Tensor]] = None):
        tensors = tensors or self.generated_tensors
        safetensors.torch.save_file(
            {k: v.cpu() for k, v in tensors.items()},
            path
        )

    def load_safetensors(self, path: str) -> Dict[str, torch.Tensor]:
        return safetensors.torch.load_file(path, device=str(self.device))

    def get_tensor_info(self, tensor: torch.Tensor) -> Dict:
        return {
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "numel": tensor.numel(),
            "mean": tensor.float().mean().item(),
            "std": tensor.float().std().item(),
            "min": tensor.float().min().item(),
            "max": tensor.float().max().item(),
        }
