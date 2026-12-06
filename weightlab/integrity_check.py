"""
Integrity Check - Verify weight files for corruption and validity
"""
import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import safetensors.torch
import torch


class CheckStatus(Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class IntegrityResult:
    check_name: str
    status: CheckStatus
    message: str
    details: Dict[str, Any]


class IntegrityChecker:
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        self.results: List[IntegrityResult] = []

    def check_file(self, path: str, expected_hash: Optional[str] = None) -> List[IntegrityResult]:
        self.results = []

        try:
            tensors = safetensors.torch.load_file(path, device=str(self.device))
        except Exception as e:
            self.results.append(IntegrityResult(
                check_name="file_load",
                status=CheckStatus.FAIL,
                message=f"Failed to load file: {e}",
                details={"error": str(e)}
            ))
            return self.results

        self._check_file_hash(path, expected_hash)
        self._check_tensor_shapes(tensors)
        self._check_tensor_values(tensors)
        self._check_nan_inf(tensors)
        self._check_dtype_consistency(tensors)
        self._check_safetensors_format(path)

        return self.results

    def _check_file_hash(self, path: str, expected_hash: Optional[str]):
        with open(path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        if expected_hash:
            status = CheckStatus.PASS if file_hash == expected_hash else CheckStatus.FAIL
            self.results.append(IntegrityResult(
                check_name="file_hash",
                status=status,
                message=f"SHA256 {'matches' if status == CheckStatus.PASS else 'mismatch'}",
                details={"expected": expected_hash, "actual": file_hash}
            ))
        else:
            self.results.append(IntegrityResult(
                check_name="file_hash",
                status=CheckStatus.PASS,
                message="SHA256 computed",
                details={"sha256": file_hash}
            ))

    def _check_tensor_shapes(self, tensors: Dict[str, torch.Tensor]):
        empty_tensors = [k for k, v in tensors.items() if v.numel() == 0]

        if empty_tensors:
            self.results.append(IntegrityResult(
                check_name="tensor_shapes",
                status=CheckStatus.FAIL,
                message=f"Found {len(empty_tensors)} empty tensors",
                details={"empty_tensors": empty_tensors}
            ))
        else:
            self.results.append(IntegrityResult(
                check_name="tensor_shapes",
                status=CheckStatus.PASS,
                message=f"All {len(tensors)} tensors have valid shapes",
                details={"tensor_count": len(tensors)}
            ))

    def _check_tensor_values(self, tensors: Dict[str, torch.Tensor]):
        suspicious = []

        for name, tensor in tensors.items():
            flat = tensor.flatten().float()

            if flat.std() == 0:
                suspicious.append(f"{name}: Constant tensor (std=0)")

            if flat.abs().max() > 1e6:
                suspicious.append(f"{name}: Very large values (max={flat.abs().max():.2e})")

            if (flat == 0).float().mean() > 0.99:
                suspicious.append(f"{name}: >99% zeros")

        status = CheckStatus.WARN if suspicious else CheckStatus.PASS
        self.results.append(IntegrityResult(
            check_name="tensor_values",
            status=status,
            message=f"Found {len(suspicious)} suspicious tensors" if suspicious else "All tensor values look normal",
            details={"suspicious": suspicious}
        ))

    def _check_nan_inf(self, tensors: Dict[str, torch.Tensor]):
        nan_tensors = []
        inf_tensors = []

        for name, tensor in tensors.items():
            flat = tensor.flatten().float()
            if torch.isnan(flat).any():
                nan_tensors.append(name)
            if torch.isinf(flat).any():
                inf_tensors.append(name)

        status = CheckStatus.FAIL if (nan_tensors or inf_tensors) else CheckStatus.PASS
        self.results.append(IntegrityResult(
            check_name="nan_inf_check",
            status=status,
            message=f"NaN: {len(nan_tensors)}, Inf: {len(inf_tensors)}" if status == CheckStatus.FAIL else "No NaN or Inf values",
            details={"nan_tensors": nan_tensors, "inf_tensors": inf_tensors}
        ))

    def _check_dtype_consistency(self, tensors: Dict[str, torch.Tensor]):
        dtypes = Counter(str(t.dtype) for t in tensors.values())

        self.results.append(IntegrityResult(
            check_name="dtype_consistency",
            status=CheckStatus.PASS,
            message=f"Found {len(dtypes)} unique dtypes",
            details={"dtypes": dict(dtypes)}
        ))

    def _check_safetensors_format(self, path: str):
        try:
            import safetensors
            metadata = safetensors.torch.load_file(path, device="cpu")
            self.results.append(IntegrityResult(
                check_name="safetensors_format",
                status=CheckStatus.PASS,
                message="Valid safetensors format",
                details={"tensor_count": len(metadata)}
            ))
        except Exception as e:
            self.results.append(IntegrityResult(
                check_name="safetensors_format",
                status=CheckStatus.FAIL,
                message=f"Invalid safetensors format: {e}",
                details={"error": str(e)}
            ))

    def summary(self) -> Dict[str, Any]:
        return {
            "total_checks": len(self.results),
            "passed": sum(1 for r in self.results if r.status == CheckStatus.PASS),
            "warnings": sum(1 for r in self.results if r.status == CheckStatus.WARN),
            "failed": sum(1 for r in self.results if r.status == CheckStatus.FAIL),
            "results": [
                {"check": r.check_name, "status": r.status.value, "message": r.message}
                for r in self.results
            ]
        }

    def print_report(self):
        print("=" * 60)
        print("INTEGRITY CHECK REPORT")
        print("=" * 60)
        for r in self.results:
            icon = "✓" if r.status == CheckStatus.PASS else ("⚠" if r.status == CheckStatus.WARN else "✗")
            print(f"{icon} [{r.status.value.upper()}] {r.check_name}: {r.message}")
        print("=" * 60)
        s = self.summary()
        print(f"Total: {s['total_checks']} | Passed: {s['passed']} | Warnings: {s['warnings']} | Failed: {s['failed']}")


from collections import Counter
