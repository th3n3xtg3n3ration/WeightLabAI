"""
Weight Scanner - Analyze weight files for patterns and anomalies
"""
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import safetensors.torch
import torch


@dataclass
class TensorInfo:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    numel: int
    mean: float
    std: float
    min_val: float
    max_val: float
    entropy: float
    unique_ratio: float
    hash_md5: str


@dataclass
class ScanResult:
    tensors: Dict[str, TensorInfo]
    total_params: int
    total_size_mb: float
    duplicate_tensors: List[Tuple[str, str]]
    suspicious_patterns: List[str]


class WeightScanner:
    """Scan weight files with memory-efficient chunked processing."""

    # Chunk size for large tensor processing (elements per chunk)
    CHUNK_SIZE = 1_000_000

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)

    def scan_file(self, path: str) -> ScanResult:
        tensors = safetensors.torch.load_file(path, device=str(self.device))
        return self.scan_tensors(tensors)

    def scan_tensors(self, tensors: Dict[str, torch.Tensor]) -> ScanResult:
        tensor_infos = {}
        total_params = 0
        total_bytes = 0

        for name, tensor in tensors.items():
            info = self._analyze_tensor(name, tensor)
            tensor_infos[name] = info
            total_params += info.numel
            total_bytes += tensor.element_size() * tensor.numel()

        duplicates = self._find_duplicates(tensors)
        suspicious = self._detect_suspicious_patterns(tensor_infos)

        return ScanResult(
            tensors=tensor_infos,
            total_params=total_params,
            total_size_mb=total_bytes / (1024 * 1024),
            duplicate_tensors=duplicates,
            suspicious_patterns=suspicious
        )

    def _analyze_tensor(self, name: str, tensor: torch.Tensor) -> TensorInfo:
        """Memory-efficient tensor analysis using chunked processing."""
        numel = tensor.numel()

        # For small tensors, use fast path
        if numel <= self.CHUNK_SIZE:
            return self._analyze_tensor_full(tensor, name)

        # For large tensors, use chunked streaming
        return self._analyze_tensor_chunked(tensor, name)

    @staticmethod
    def _entropy(values: np.ndarray) -> float:
        """Shannon entropy in bits of a 256-bin histogram: 0 (constant) to 8 (uniform)."""
        counts, _ = np.histogram(values, bins=256)
        p = counts[counts > 0] / counts.sum()
        return float(np.sum(p * np.log2(1 / p)))

    def _analyze_tensor_full(self, tensor: torch.Tensor, name: str) -> TensorInfo:
        """Analyze small tensor in one go."""
        flat = tensor.flatten().float().cpu().numpy()

        _, counts = np.unique(flat, return_counts=True)
        unique_ratio = len(counts) / len(flat)

        entropy = self._entropy(flat)

        tensor_bytes = tensor.cpu().numpy().tobytes()
        hash_md5 = hashlib.md5(tensor_bytes).hexdigest()

        return TensorInfo(
            name=name,
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
            numel=tensor.numel(),
            mean=float(tensor.float().mean()),
            std=float(tensor.float().std()),
            min_val=float(tensor.float().min()),
            max_val=float(tensor.float().max()),
            entropy=float(entropy),
            unique_ratio=float(unique_ratio),
            hash_md5=hash_md5
        )

    def _analyze_tensor_chunked(self, tensor: torch.Tensor, name: str) -> TensorInfo:
        """Analyze large tensor in chunks to avoid memory issues."""
        flat = tensor.flatten().float()
        numel = flat.numel()

        # Statistics accumulators
        sum_val = 0.0
        sum_sq = 0.0
        min_val = float('inf')
        max_val = float('-inf')

        # For entropy/unique: sample-based estimation
        sample_size = min(100000, numel)
        sample_indices = torch.randperm(numel)[:sample_size]
        samples = flat[sample_indices].cpu().numpy()

        _, counts = np.unique(samples, return_counts=True)
        unique_ratio = len(counts) / sample_size

        entropy = self._entropy(samples)

        # Full pass for exact mean/std/min/max (streaming)
        for i in range(0, numel, self.CHUNK_SIZE):
            chunk = flat[i:i + self.CHUNK_SIZE]
            chunk_np = chunk.cpu().numpy()

            sum_val += chunk_np.sum()
            sum_sq += (chunk_np ** 2).sum()
            min_val = min(min_val, chunk_np.min())
            max_val = max(max_val, chunk_np.max())

        mean = sum_val / numel
        std = np.sqrt(max(0.0, sum_sq / numel - mean ** 2))

        # Hash: use streaming MD5 over full tensor for correctness
        md5_hash = hashlib.md5()
        for i in range(0, numel, self.CHUNK_SIZE):
            chunk = flat[i:i + self.CHUNK_SIZE]
            md5_hash.update(chunk.cpu().numpy().tobytes())
        md5_hash.update(str(tensor.shape).encode())
        hash_md5 = md5_hash.hexdigest()

        return TensorInfo(
            name=name,
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
            numel=tensor.numel(),
            mean=float(mean),
            std=float(std),
            min_val=float(min_val),
            max_val=float(max_val),
            entropy=float(entropy),
            unique_ratio=float(unique_ratio),
            hash_md5=hash_md5
        )

    def _find_duplicates(self, tensors: Dict[str, torch.Tensor]) -> List[Tuple[str, str]]:
        """Find duplicate tensors using hash comparison."""
        hashes = {}
        duplicates = []

        for name, tensor in tensors.items():
            # Use chunked hash for large tensors
            if tensor.numel() > self.CHUNK_SIZE:
                flat = tensor.flatten()
                first = flat[:min(1000, flat.numel())].cpu().numpy()
                last = flat[-min(1000, flat.numel()):].cpu().numpy()
                hash_data = first.tobytes() + last.tobytes() + str(tensor.shape).encode()
                h = hashlib.md5(hash_data).hexdigest()
            else:
                tensor_bytes = tensor.cpu().numpy().tobytes()
                h = hashlib.md5(tensor_bytes).hexdigest()

            if h in hashes:
                duplicates.append((hashes[h], name))
            else:
                hashes[h] = name

        return duplicates

    def _detect_suspicious_patterns(self, tensor_infos: Dict[str, TensorInfo]) -> List[str]:
        patterns = []

        for name, info in tensor_infos.items():
            if info.unique_ratio < 0.01:
                patterns.append(f"{name}: Very low unique value ratio ({info.unique_ratio:.4f})")

            if info.entropy < 1.0:
                patterns.append(f"{name}: Low entropy ({info.entropy:.4f}) - possible constant/pattern")

            if info.std == 0:
                patterns.append(f"{name}: Zero standard deviation - constant tensor")

            if abs(info.mean) > 100:
                patterns.append(f"{name}: Unusually large mean ({info.mean:.2f})")

        return patterns

    def compare_weights(self, path1: str, path2: str) -> Dict[str, Any]:
        t1 = safetensors.torch.load_file(path1, device=str(self.device))
        t2 = safetensors.torch.load_file(path2, device=str(self.device))

        all_keys = set(t1.keys()) | set(t2.keys())
        common_keys = set(t1.keys()) & set(t2.keys())

        results = {
            "only_in_1": list(set(t1.keys()) - set(t2.keys())),
            "only_in_2": list(set(t2.keys()) - set(t1.keys())),
            "common_keys": list(common_keys),
            "differences": {}
        }

        for key in common_keys:
            diff = (t1[key] - t2[key]).float()
            results["differences"][key] = {
                "mean_abs_diff": diff.abs().mean().item(),
                "max_abs_diff": diff.abs().max().item(),
                "rmse": torch.sqrt((diff ** 2).mean()).item(),
                "cosine_sim": torch.nn.functional.cosine_similarity(
                    t1[key].flatten().float().unsqueeze(0),
                    t2[key].flatten().float().unsqueeze(0)
                ).item(),
                "shapes_match": t1[key].shape == t2[key].shape,
                "dtypes_match": t1[key].dtype == t2[key].dtype
            }

        return results
