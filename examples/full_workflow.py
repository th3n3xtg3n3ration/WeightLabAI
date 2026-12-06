#!/usr/bin/env python3
"""
Example: Full WeightLab AI workflow
"""
import torch

from weightlab.integrity_check import IntegrityChecker
from weightlab.model_builder import ModelBuilder, create_transformer_spec
from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec
from weightlab.weight_scanner import WeightScanner


def main():
    print("=" * 60)
    print("WeightLab AI - Example Workflow")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Generate weights
    print("\n[1] Generating weights...")
    engine = TensorEngine(device=device)
    engine.set_seed(42)

    specs = [
        TensorSpec("embedding.weight", (32000, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
        TensorSpec("layer_0.attention.in_proj_weight", (2304, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43),
        TensorSpec("layer_0.attention.in_proj_bias", (2304,), DType.FP32, InitMethod.ZEROS, seed=44),
        TensorSpec("layer_0.attention.out_proj.weight", (768, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=45),
        TensorSpec("layer_0.ln1.weight", (768,), DType.FP32, InitMethod.ONES, seed=46),
        TensorSpec("layer_0.ln1.bias", (768,), DType.FP32, InitMethod.ZEROS, seed=47),
        TensorSpec("lm_head.weight", (32000, 768), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=48),
    ]

    tensors = engine.create_tensors(specs)
    output_path = "example_weights.safetensors"
    engine.save_safetensors(output_path, tensors)
    print(f"  Saved {len(tensors)} tensors to {output_path}")

    # 2. Scan weights
    print("\n[2] Scanning weights...")
    scanner = WeightScanner(device=device)
    result = scanner.scan_file(output_path)
    print(f"  Total params: {result.total_params:,}")
    print(f"  Total size: {result.total_size_mb:.2f} MB")
    print(f"  Duplicate tensors: {len(result.duplicate_tensors)}")
    print(f"  Suspicious patterns: {len(result.suspicious_patterns)}")
    for p in result.suspicious_patterns:
        print(f"    - {p}")

    # 3. Integrity check
    print("\n[3] Integrity check...")
    checker = IntegrityChecker(device=device)
    checker.check_file(output_path)
    checker.print_report()

    # 4. Build model and load weights
    print("\n[4] Building model and loading weights...")
    builder = ModelBuilder(device=device)
    spec = create_transformer_spec(
        vocab_size=32000,
        hidden_size=768,
        num_layers=1,
        num_heads=12,
        intermediate_size=3072,
        max_seq_len=2048
    )
    model = builder.build_from_spec(spec)

    # Load our generated weights
    load_result = builder.load_weights(tensors, strict=False)
    print(f"  Loaded: {load_result['loaded_count']} tensors")
    print(f"  Missing: {len(load_result['missing_keys'])}")
    print(f"  Unexpected: {len(load_result['unexpected_keys'])}")
    print(f"  Shape mismatches: {len(load_result['shape_mismatches'])}")

    # Model info
    info = builder.get_model_info()
    print(f"  Model params: {info['total_parameters']:,}")
    print(f"  Trainable: {info['trainable_parameters']:,}")

    # 5. Test forward pass (using a simple linear layer test)
    print("\n[5] Testing model components...")
    model.eval()
    with torch.no_grad():
        # Test embedding
        x = torch.randint(0, 32000, (2, 128), device=device)
        emb = model.embedding(x)
        print(f"  Embedding output shape: {emb.shape}")

        # Test a linear layer
        ln1 = model.layer0_ln1
        out = ln1(emb)
        print(f"  LayerNorm output shape: {out.shape}")

    print("\n" + "=" * 60)
    print("Workflow completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
