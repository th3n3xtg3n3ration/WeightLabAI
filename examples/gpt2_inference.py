#!/usr/bin/env python3
"""
WeightLab + Hugging Face: Generate weights -> Load into GPT-2 -> Inference
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightlab.integrity_check import IntegrityChecker
from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec
from weightlab.weight_scanner import WeightScanner


def generate_gpt2_weights(model_name="gpt2", seed=42):
    """Generate weights matching GPT-2 architecture."""
    # Load reference model to get shapes
    ref_model = AutoModelForCausalLM.from_pretrained(model_name)
    state_dict = ref_model.state_dict()

    print(f"Reference model: {model_name}")
    print(f"Total tensors: {len(state_dict)}")
    print(f"Total params: {sum(p.numel() for p in state_dict.values()):,}")

    # Create TensorSpecs matching GPT-2 shapes
    engine = TensorEngine(device="cpu")
    engine.set_seed(seed)

    specs = []
    for name, tensor in state_dict.items():
        # Skip position embeddings (fixed sinusoidal in some models)
        if "wpe" in name:
            continue

        dtype = DType.FP32
        if "ln" in name and ("weight" in name or "bias" in name):
            init = InitMethod.ONES if "weight" in name else InitMethod.ZEROS
        elif "embed" in name or "attn.c_attn.weight" in name or "attn.c_proj.weight" in name or "mlp.c_fc.weight" in name or "mlp.c_proj.weight" in name:
            init = InitMethod.XAVIER_UNIFORM
        elif "bias" in name:
            init = InitMethod.ZEROS
        else:
            init = InitMethod.XAVIER_UNIFORM

        specs.append(TensorSpec(
            name=name,
            shape=tuple(tensor.shape),
            dtype=dtype,
            init_method=init,
            seed=seed + len(specs)
        ))

    print(f"\nGenerating {len(specs)} tensors...")
    tensors = engine.create_tensors(specs)

    # Save
    output_path = f"generated_{model_name}_weights.safetensors"
    engine.save_safetensors(output_path, tensors)
    print(f"Saved to {output_path}")

    return tensors, state_dict


def load_into_hf_model(tensors, model_name="gpt2"):
    """Load generated weights into HF model."""
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Map and load weights
    model_dict = model.state_dict()
    loaded = 0
    missing = []
    shape_mismatch = []

    for name, param in tensors.items():
        if name in model_dict:
            if model_dict[name].shape == param.shape:
                model_dict[name].copy_(param)
                loaded += 1
            else:
                shape_mismatch.append((name, model_dict[name].shape, param.shape))
        else:
            missing.append(name)

    model.load_state_dict(model_dict, strict=False)

    print("\nWeight loading report:")
    print(f"  Loaded: {loaded}")
    print(f"  Missing: {len(missing)}")
    print(f"  Shape mismatch: {len(shape_mismatch)}")
    if shape_mismatch:
        for n, exp, got in shape_mismatch[:5]:
            print(f"    {n}: expected {exp}, got {got}")

    return model, tokenizer


def run_inference(model, tokenizer, prompt="The future of AI is"):
    """Run text generation."""
    print(f"\nPrompt: '{prompt}'")
    print("Generating...")

    inputs = tokenizer(prompt, return_tensors="pt")
    model.eval()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.8,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Output: {generated}")

    return generated


def verify_weights(tensors):
    """Run scanner and integrity check."""
    print("\n" + "="*50)
    print("WEIGHT ANALYSIS")
    print("="*50)

    # Scanner
    scanner = WeightScanner(device="cpu")
    # Save temp for scanning
    from weightlab.tensor_engine import TensorEngine
    engine = TensorEngine()
    engine.generated_tensors = tensors
    engine.save_safetensors("temp_scan.safetensors", tensors)

    result = scanner.scan_file("temp_scan.safetensors")
    print(f"Total params: {result.total_params:,}")
    print(f"Duplicates: {len(result.duplicate_tensors)}")
    print(f"Suspicious: {len(result.suspicious_patterns)}")

    # Integrity
    checker = IntegrityChecker(device="cpu")
    checker.check_file("temp_scan.safetensors")
    checker.print_report()


def main():
    print("="*60)
    print("WeightLab -> HF Model -> Inference Pipeline")
    print("="*60)

    # 1. Generate weights matching GPT-2
    tensors, ref_state_dict = generate_gpt2_weights("gpt2", seed=42)

    # 2. Verify generated weights
    verify_weights(tensors)

    # 3. Load into HF model
    model, tokenizer = load_into_hf_model(tensors, "gpt2")

    # 4. Run inference
    run_inference(model, tokenizer, "The future of AI is")
    run_inference(model, tokenizer, "Once upon a time")
    run_inference(model, tokenizer, "Python is a programming language that")

    print("\n" + "="*60)
    print("Pipeline completed!")
    print("="*60)


if __name__ == "__main__":
    main()
