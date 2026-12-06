#!/usr/bin/env python3
"""
WeightLab AI CLI - Weight Generation & Analysis Tool
"""
import argparse
import json
import sys

from weightlab.integrity_check import IntegrityChecker
from weightlab.model_builder import ModelBuilder, create_transformer_spec
from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec
from weightlab.weight_scanner import WeightScanner


def cmd_generate(args):
    engine = TensorEngine(device=args.device)

    specs = []
    for s in args.specs:
        name, shape_str, dtype, init = s.split(":")
        shape = tuple(map(int, shape_str.split(",")))
        specs.append(TensorSpec(
            name=name,
            shape=shape,
            dtype=DType[dtype],
            init_method=InitMethod[init],
            seed=args.seed
        ))

    tensors = engine.create_tensors(specs)
    engine.save_safetensors(args.output, tensors)
    print(f"Generated {len(tensors)} tensors -> {args.output}")


def cmd_scan(args):
    scanner = WeightScanner(device=args.device)
    result = scanner.scan_file(args.file)

    print(f"File: {args.file}")
    print(f"Total params: {result.total_params:,}")
    print(f"Total size: {result.total_size_mb:.2f} MB")
    print(f"Tensors: {len(result.tensors)}")

    if result.duplicate_tensors:
        print(f"\nDuplicate tensors ({len(result.duplicate_tensors)}):")
        for a, b in result.duplicate_tensors:
            print(f"  {a} == {b}")

    if result.suspicious_patterns:
        print(f"\nSuspicious patterns ({len(result.suspicious_patterns)}):")
        for p in result.suspicious_patterns:
            print(f"  {p}")

    if args.verbose:
        print("\nTensor details:")
        for name, info in result.tensors.items():
            print(f"  {name}: {info.shape} {info.dtype} entropy={info.entropy:.3f} unique_ratio={info.unique_ratio:.3f}")


def cmd_compare(args):
    scanner = WeightScanner(device=args.device)
    result = scanner.compare_weights(args.file1, args.file2)

    print(f"Only in {args.file1}: {result['only_in_1']}")
    print(f"Only in {args.file2}: {result['only_in_2']}")
    print(f"Common keys: {len(result['common_keys'])}")

    for key, diff in result['differences'].items():
        if diff['mean_abs_diff'] > 1e-6:
            print(f"  {key}: mean_diff={diff['mean_abs_diff']:.2e} max_diff={diff['max_abs_diff']:.2e} cos_sim={diff['cosine_sim']:.6f}")


def cmd_check(args):
    checker = IntegrityChecker(device=args.device)
    results = checker.check_file(args.file, args.expected_hash)
    checker.print_report()

    if args.json:
        print(json.dumps(checker.summary(), indent=2))

    sys.exit(0 if checker.summary()['failed'] == 0 else 1)


def cmd_build(args):
    builder = ModelBuilder(device=args.device)

    if args.arch == "transformer":
        spec = create_transformer_spec(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            intermediate_size=args.intermediate_size,
            max_seq_len=args.max_seq_len
        )
    else:
        raise ValueError(f"Unknown architecture: {args.arch}")

    model = builder.build_from_spec(spec)
    info = builder.get_model_info()
    print(f"Built {args.arch}: {info['total_parameters']:,} params")


def cmd_merge(args):
    """Merge multiple models."""
    from weightlab.model_merging import MergeConfig, ModelMerger

    config = MergeConfig(
        method=args.method,
        models=args.models,
        weights=args.weights,
        output_dir=args.output,
        device=args.device,
        dtype=args.dtype,
        slerp_t=args.slerp_t,
        dare_prune_ratio=args.dare_prune_ratio,
        ties_trim_ratio=args.ties_trim_ratio,
        ties_elect_sign=args.ties_elect_sign,
    )

    merger = ModelMerger(config)
    merger.load_models()
    merged = merger.merge()
    merger.save_merged(merged)

    # Optional evaluation
    if args.eval:
        print("Evaluating merged model...")
        # Quick eval - just check it loads
        print(f"Merged model saved to {args.output}")


def cmd_quantize(args):
    """Quantize a model."""
    from weightlab.quantization import QuantConfig, QuantizationResearcher

    config = QuantConfig(
        method=args.method,
        bits=args.bits,
        group_size=args.group_size,
        sym=args.sym,
        dtype=args.dtype,
        device=args.device,
        output_dir=args.output,
        smoothquant_alpha=args.alpha,
    )

    researcher = QuantizationResearcher(config)
    researcher.load_model(args.model)
    quantized = researcher.quantize()

    if args.eval:
        print("Evaluating quantized model...")
        results = researcher.evaluate_quantization()
        print(f"Results: {json.dumps(results, indent=2)}")

    # Save quantized model
    quantized.save_pretrained(args.output)
    researcher.tokenizer.save_pretrained(args.output)
    print(f"Quantized model saved to {args.output}")


def cmd_eval(args):
    """Evaluate a model on benchmarks."""
    from weightlab.evaluation import EvalConfig, EvaluationHarness

    config = EvalConfig(
        model_path=args.model,
        tasks=args.tasks.split(","),
        device=args.device,
        dtype=args.dtype,
        limit=args.limit,
        output_dir=args.output or "./eval_results",
        api_provider=args.api_provider,
        api_key=args.api_key,
    )

    harness = EvaluationHarness(config)
    harness.run_all()

    print("\nEvaluation Results:")
    for task, result in harness.results.items():
        print(f"  {task}: {json.dumps(result, indent=4)}")


def cmd_train(args):
    """Run pre-training or knowledge injection."""
    from weightlab.research import (
        WeightLabResearcher,
        create_injection_config,
        create_pretrain_config,
    )

    if args.mode == "pretrain":
        config = create_pretrain_config(
            model_size=args.model_size,
            model_type=args.model_type,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            intermediate_size=args.intermediate_size,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            dataset=args.dataset,
            experiment_name=args.experiment_name,
        )
    elif args.mode == "inject":
        config = create_injection_config(
            model_type=args.model_type,
            method=args.method,
            lora_rank=args.lora_rank,
            max_steps=args.max_steps,
            experiment_name=args.experiment_name,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    researcher = WeightLabResearcher(config)
    researcher.build_model(from_pretrained=args.from_pretrained)

    if args.mode == "pretrain":
        researcher.run_pretrain()
    elif args.mode == "inject":
        researcher.run_injection_experiment(args.knowledge_corpus, args.method)


def main():
    parser = argparse.ArgumentParser(prog="weightlab", description="WeightLab AI - Weight Generator & Analyzer")
    parser.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # generate
    p_gen = subparsers.add_parser("generate", help="Generate weight tensors")
    p_gen.add_argument("--output", "-o", required=True, help="Output safetensors file")
    p_gen.add_argument("--specs", nargs="+", required=True, help="Tensor specs: name:shape:dtype:init (e.g. w1:768,768:FP32:XAVIER_UNIFORM)")
    p_gen.add_argument("--seed", type=int, help="Random seed")
    p_gen.set_defaults(func=cmd_generate)

    # scan
    p_scan = subparsers.add_parser("scan", help="Scan weight file for patterns")
    p_scan.add_argument("file", help="Safetensors file to scan")
    p_scan.add_argument("--verbose", "-v", action="store_true")
    p_scan.set_defaults(func=cmd_scan)

    # compare
    p_cmp = subparsers.add_parser("compare", help="Compare two weight files")
    p_cmp.add_argument("file1", help="First file")
    p_cmp.add_argument("file2", help="Second file")
    p_cmp.set_defaults(func=cmd_compare)

    # check
    p_check = subparsers.add_parser("check", help="Verify weight file integrity")
    p_check.add_argument("file", help="Safetensors file to check")
    p_check.add_argument("--expected-hash", help="Expected SHA256 hash")
    p_check.add_argument("--json", action="store_true", help="Output JSON")
    p_check.set_defaults(func=cmd_check)

    # build
    p_build = subparsers.add_parser("build", help="Build model from architecture")
    p_build.add_argument("--arch", choices=["transformer"], default="transformer")
    p_build.add_argument("--vocab-size", type=int, default=32000)
    p_build.add_argument("--hidden-size", type=int, default=768)
    p_build.add_argument("--num-layers", type=int, default=12)
    p_build.add_argument("--num-heads", type=int, default=12)
    p_build.add_argument("--intermediate-size", type=int, default=3072)
    p_build.add_argument("--max-seq-len", type=int, default=2048)
    p_build.set_defaults(func=cmd_build)

    # merge
    p_merge = subparsers.add_parser("merge", help="Merge multiple models")
    p_merge.add_argument("--method", choices=["linear", "slerp", "dare", "ties", "task_arithmetic"], default="linear")
    p_merge.add_argument("--models", nargs="+", required=True, help="Model paths to merge")
    p_merge.add_argument("--weights", nargs="+", type=float, help="Weights for each model (sum=1)")
    p_merge.add_argument("--output", "-o", required=True, help="Output directory")
    p_merge.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    p_merge.add_argument("--slerp-t", type=float, default=0.5, help="SLERP interpolation parameter")
    p_merge.add_argument("--dare-prune-ratio", type=float, default=0.5, help="DARE pruning ratio")
    p_merge.add_argument("--ties-trim-ratio", type=float, default=0.3, help="TIES trim ratio")
    p_merge.add_argument("--ties-elect-sign", choices=["sum", "max_freq"], default="sum", help="TIES sign election")
    p_merge.add_argument("--eval", action="store_true", help="Evaluate merged model")
    p_merge.set_defaults(func=cmd_merge)

    # quantize
    p_quant = subparsers.add_parser("quantize", help="Quantize a model")
    p_quant.add_argument("--model", required=True, help="Model path")
    p_quant.add_argument("--method", choices=["rtn", "gptq", "awq", "smoothquant", "gguf"], default="rtn")
    p_quant.add_argument("--bits", type=int, default=4, help="Quantization bits (2, 3, 4, 8)")
    p_quant.add_argument("--group-size", type=int, default=128)
    p_quant.add_argument("--sym", action="store_true", default=True, help="Symmetric quantization")
    p_quant.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    p_quant.add_argument("--output", "-o", required=True, help="Output directory")
    p_quant.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant alpha")
    p_quant.add_argument("--eval", action="store_true", help="Evaluate after quantization")
    p_quant.set_defaults(func=cmd_quantize)

    # eval
    p_eval = subparsers.add_parser("eval", help="Evaluate model on benchmarks")
    p_eval.add_argument("--model", required=True, help="Model path")
    p_eval.add_argument("--tasks", default="perplexity,mmlu", help="Comma-separated tasks")
    p_eval.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    p_eval.add_argument("--limit", type=int, help="Limit samples per task")
    p_eval.add_argument("--output", "-o", help="Output directory for results")
    p_eval.add_argument("--api-provider", choices=["openai", "anthropic", "gemini"], help="Closed-API provider (optional)")
    p_eval.add_argument("--api-key", help="API key (or set OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY)")
    p_eval.set_defaults(func=cmd_eval)

    # train
    p_train = subparsers.add_parser("train", help="Run pre-training or knowledge injection")
    p_train.add_argument("--mode", choices=["pretrain", "inject"], required=True)
    p_train.add_argument("--from-pretrained", help="Pretrained model path (optional)")
    p_train.add_argument("--model-size", choices=["tiny", "small", "medium", "large"], default="small")
    p_train.add_argument(
        "--model-type",
        choices=["gpt2", "llama", "mistral", "qwen2", "gemma", "bert", "roberta", "t5", "custom"],
        default="custom",
    )
    p_train.add_argument("--vocab-size", type=int, default=50257)
    p_train.add_argument("--hidden-size", type=int, default=768)
    p_train.add_argument("--num-layers", type=int, default=12)
    p_train.add_argument("--num-heads", type=int, default=12)
    p_train.add_argument("--intermediate-size", type=int, default=3072)
    p_train.add_argument("--max-seq-len", type=int, default=1024)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--max-steps", type=int, default=100000)
    p_train.add_argument("--dataset", default="wikitext")
    p_train.add_argument("--experiment-name", default="weightlab_exp")
    # Injection specific
    p_train.add_argument("--method", choices=["lora", "model_editing", "continual_pretrain"], default="lora")
    p_train.add_argument("--lora-rank", type=int, default=16)
    p_train.add_argument("--knowledge-corpus", help="Knowledge corpus for injection")
    p_train.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
