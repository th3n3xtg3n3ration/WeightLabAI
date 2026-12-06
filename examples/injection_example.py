#!/usr/bin/env python3
"""
Example: Knowledge Injection into existing model (LoRA / Continued Pretrain)
"""
import torch
from datasets import load_dataset
from transformers import DataCollatorForLanguageModeling

from weightlab.research import WeightLabResearcher, create_injection_config


def prepare_injection_data(tokenizer, corpus_path: str, max_len: int = 512):
    """Prepare knowledge corpus for injection."""
    # Option 1: Text file
    if corpus_path.endswith(".txt"):
        with open(corpus_path) as f:
            texts = [line.strip() for line in f if line.strip()]
    # Option 2: Dataset
    else:
        dataset = load_dataset("text", data_files=corpus_path)
        texts = dataset["train"]["text"]

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt"
        )

    # Create dataset
    from datasets import Dataset
    ds = Dataset.from_dict({"text": texts})
    ds = ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    return ds


def run_lora_injection(
    base_model: str = "gpt2",
    knowledge_corpus: str = "wikitext",
    lora_rank: int = 16,
    steps: int = 1000,
    output_dir: str = "./injection_output"
):
    """Inject knowledge using LoRA (efficient, preserves base model)."""

    config = create_injection_config(
        model_type=base_model,
        method="lora",
        lora_rank=lora_rank,
        lora_alpha=32,
        max_steps=steps,
        batch_size=4,
        fp16=torch.cuda.is_available(),
        experiment_name=f"lora_inject_{base_model}_r{lora_rank}",
        output_dir=output_dir
    )

    researcher = WeightLabResearcher(config)
    researcher.build_model(from_pretrained=base_model)
    researcher.setup_lora()

    # Prepare knowledge data
    if knowledge_corpus == "wikitext":
        train_ds, eval_ds, collator = researcher.prepare_data()
    else:
        train_ds = prepare_injection_data(researcher.tokenizer, knowledge_corpus, config.max_seq_len)
        eval_ds = train_ds.select(range(min(1000, len(train_ds))))
        collator = DataCollatorForLanguageModeling(researcher.tokenizer, mlm=False)

    researcher.create_trainer(train_ds, eval_ds, collator)

    # Baseline analysis
    print("Baseline analysis...")
    researcher.analyze_checkpoint("baseline")

    # Train LoRA (knowledge injection)
    print("Injecting knowledge via LoRA...")
    researcher.trainer.train()

    # Post-injection analysis
    print("Post-injection analysis...")
    researcher.analyze_checkpoint("post_lora")

    # Compare
    researcher._compare_weights("baseline", "post_lora")

    # Save LoRA adapter
    researcher.model.save_pretrained(config.output_dir / config.experiment_name / "lora_adapter")

    print("\nLoRA injection complete!")
    print(f"Adapter saved to: {config.output_dir}/{config.experiment_name}/lora_adapter")
    print("Merge with base model: model = PeftModel.from_pretrained(base_model, adapter_path)")


def run_continual_pretrain(
    base_model: str = "gpt2",
    knowledge_corpus: str = "wikitext",
    steps: int = 5000,
    output_dir: str = "./injection_output"
):
    """Continued pre-training (updates all weights, more capacity but catastrophic forgetting risk)."""

    config = create_injection_config(
        model_type=base_model,
        method="full_finetune",
        max_steps=steps,
        batch_size=2,
        gradient_accumulation=8,
        fp16=torch.cuda.is_available(),
        experiment_name=f"continual_pretrain_{base_model}",
        output_dir=output_dir
    )

    researcher = WeightLabResearcher(config)
    researcher.build_model(from_pretrained=base_model)
    # No LoRA - full fine-tune

    if knowledge_corpus == "wikitext":
        train_ds, eval_ds, collator = researcher.prepare_data()
    else:
        train_ds = prepare_injection_data(researcher.tokenizer, knowledge_corpus, config.max_seq_len)
        eval_ds = train_ds.select(range(min(1000, len(train_ds))))
        collator = DataCollatorForLanguageModeling(researcher.tokenizer, mlm=False)

    researcher.create_trainer(train_ds, eval_ds, collator)

    # Baseline
    researcher.analyze_checkpoint("baseline")

    # Continued pretraining
    print("Continued pre-training...")
    researcher.trainer.train()

    # Post
    researcher.analyze_checkpoint("post_continual")
    researcher._compare_weights("baseline", "post_continual")

    # Save full model
    researcher.model.save_pretrained(config.output_dir / config.experiment_name / "full_model")

    print("\nContinued pre-training complete!")
    print(f"Full model saved to: {config.output_dir}/{config.experiment_name}/full_model")


def run_model_editing(
    base_model: str = "gpt2",
    facts: list = None,
    output_dir: str = "./injection_output"
):
    """Direct model editing (ROME/MEMIT style) - surgical fact injection."""
    from weightlab.model_builder import ModelBuilder

    config = create_injection_config(
        model_type=base_model,
        method="model_editing",
        experiment_name=f"model_editing_{base_model}",
        output_dir=output_dir
    )

    researcher = WeightLabResearcher(config)
    researcher.build_model(from_pretrained=base_model)
    researcher.analyze_checkpoint("baseline")

    builder = ModelBuilder(device=researcher.device)

    # Load weights for surgical editing
    weights = researcher.model.state_dict()

    # Example: Edit specific MLP layer to inject fact
    # This is simplified - real ROME/MEMIT needs more sophisticated computation
    if facts:
        for fact in facts:
            print(f"Injecting fact: {fact}")
            # Target: MLP weights in specific layer
            # key = "transformer.h.{layer}.mlp.c_fc.weight"
            # Compute edit using ROME algorithm
            pass

    researcher.analyze_checkpoint("post_editing")
    researcher._compare_weights("baseline", "post_editing")

    print("Model editing complete (simplified). For production use ROME/MEMIT implementations.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Knowledge Injection Experiments")
    parser.add_argument("--method", choices=["lora", "continual", "editing"], default="lora")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--corpus", default="wikitext", help="Knowledge corpus path or 'wikitext'")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--output", default="./injection_output")

    args = parser.parse_args()

    if args.method == "lora":
        run_lora_injection(args.model, args.corpus, args.rank, args.steps, args.output)
    elif args.method == "continual":
        run_continual_pretrain(args.model, args.corpus, args.steps, args.output)
    elif args.method == "editing":
        run_model_editing(args.model, output_dir=args.output)
