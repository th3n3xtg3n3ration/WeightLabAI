#!/usr/bin/env python3
"""
WeightLab Research: Pre-training & Knowledge Injection Framework
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from weightlab.integrity_check import IntegrityChecker
from weightlab.tensor_engine import TensorEngine
from weightlab.weight_scanner import WeightScanner


@dataclass
class ResearchConfig:
    """Configuration for a research experiment."""
    # Model
    model_type: str = "gpt2"  # gpt2, llama, mistral, qwen2, gemma, bert, roberta, t5, custom
    task_type: str = "causal"  # causal, masked_lm, seq2seq
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    intermediate_size: int = 3072
    max_seq_len: int = 1024

    # Training
    batch_size: int = 4
    gradient_accumulation: int = 4
    learning_rate: float = 6e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    max_steps: int = 100000
    fp16: bool = True
    bf16: bool = False

    # Data
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-103-raw-v1"
    text_column: str = "text"
    train_split: str = "train"
    eval_split: str = "validation"

    # Logging/Checkpointing
    output_dir: str = "./research_output"
    save_steps: int = 5000
    eval_steps: int = 5000
    logging_steps: int = 100
    scan_every_n_steps: int = 10000  # WeightLab analysis

    # Knowledge Injection
    injection_method: str = "lora"  # lora, full_finetune, model_editing, adapter
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1

    # Research tracking
    experiment_name: str = "pretrain_exp"
    seed: int = 42
    tags: List[str] = field(default_factory=list)


class WeightLabResearcher:
    """Main research controller combining training + weight analysis."""

    def __init__(self, config: ResearchConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine = TensorEngine(device=self.device)
        self.scanner = WeightScanner(device=self.device)
        self.checker = IntegrityChecker(device=self.device)

        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.step_callbacks = []

        # Setup output dir
        self.output_path = Path(config.output_dir) / config.experiment_name
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Save config
        with open(self.output_path / "config.json", "w") as f:
            json.dump(config.__dict__, f, indent=2)

    def _resolve_task_type(self) -> str:
        """Resolve effective task type from config.task_type and config.model_type."""
        model_type = self.config.model_type.lower()
        if model_type in ("bert", "roberta") and self.config.task_type == "causal":
            return "masked_lm"
        if model_type == "t5" and self.config.task_type == "causal":
            return "seq2seq"
        return self.config.task_type.lower()

    def build_model(self, from_pretrained: Optional[str] = None):
        """Build or load model (Causal LM, Masked LM, or Seq2Seq LM)."""
        task_type = self._resolve_task_type()
        model_cls_map = {
            "causal": AutoModelForCausalLM,
            "masked_lm": AutoModelForMaskedLM,
            "seq2seq": AutoModelForSeq2SeqLM,
        }
        if task_type not in model_cls_map:
            raise ValueError(f"Unsupported task_type: {task_type}. Use 'causal', 'masked_lm', or 'seq2seq'.")
        model_cls = model_cls_map[task_type]

        if from_pretrained:
            print(f"Loading pretrained ({task_type}): {from_pretrained}")
            self.model = model_cls.from_pretrained(
                from_pretrained,
                torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float16
            )
            self.tokenizer = AutoTokenizer.from_pretrained(from_pretrained)
        else:
            print(f"Building {self.config.model_type} ({task_type}) model from config...")
            model_type = self.config.model_type.lower()

            if model_type in ("gpt2", "custom"):
                from transformers import GPT2Config
                config = GPT2Config(
                    vocab_size=self.config.vocab_size,
                    n_embd=self.config.hidden_size,
                    n_layer=self.config.num_layers,
                    n_head=self.config.num_heads,
                    n_inner=self.config.intermediate_size,
                    n_positions=self.config.max_seq_len,
                )
                tokenizer_name = "gpt2"
            elif model_type == "llama":
                from transformers import LlamaConfig
                config = LlamaConfig(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    num_hidden_layers=self.config.num_layers,
                    num_attention_heads=self.config.num_heads,
                    intermediate_size=self.config.intermediate_size,
                    max_position_embeddings=self.config.max_seq_len,
                )
                tokenizer_name = "gpt2"
            elif model_type == "mistral":
                from transformers import MistralConfig
                config = MistralConfig(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    num_hidden_layers=self.config.num_layers,
                    num_attention_heads=self.config.num_heads,
                    num_key_value_heads=self.config.num_heads,
                    intermediate_size=self.config.intermediate_size,
                    max_position_embeddings=self.config.max_seq_len,
                )
                tokenizer_name = "gpt2"
            elif model_type == "qwen2":
                from transformers import Qwen2Config
                config = Qwen2Config(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    num_hidden_layers=self.config.num_layers,
                    num_attention_heads=self.config.num_heads,
                    num_key_value_heads=self.config.num_heads,
                    intermediate_size=self.config.intermediate_size,
                    max_position_embeddings=self.config.max_seq_len,
                )
                tokenizer_name = "gpt2"
            elif model_type == "gemma":
                from transformers import GemmaConfig
                config = GemmaConfig(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    num_hidden_layers=self.config.num_layers,
                    num_attention_heads=self.config.num_heads,
                    num_key_value_heads=self.config.num_heads,
                    intermediate_size=self.config.intermediate_size,
                    max_position_embeddings=self.config.max_seq_len,
                )
                tokenizer_name = "gpt2"
            elif model_type == "bert":
                from transformers import BertConfig
                config = BertConfig(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    num_hidden_layers=self.config.num_layers,
                    num_attention_heads=self.config.num_heads,
                    intermediate_size=self.config.intermediate_size,
                    max_position_embeddings=self.config.max_seq_len,
                )
                tokenizer_name = "bert-base-uncased"
            elif model_type == "roberta":
                from transformers import RobertaConfig
                config = RobertaConfig(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    num_hidden_layers=self.config.num_layers,
                    num_attention_heads=self.config.num_heads,
                    intermediate_size=self.config.intermediate_size,
                    max_position_embeddings=self.config.max_seq_len,
                )
                tokenizer_name = "roberta-base"
            elif model_type == "t5":
                from transformers import T5Config
                config = T5Config(
                    vocab_size=self.config.vocab_size,
                    d_model=self.config.hidden_size,
                    num_layers=self.config.num_layers,
                    num_heads=self.config.num_heads,
                    d_ff=self.config.intermediate_size,
                )
                tokenizer_name = "t5-small"
            else:
                raise ValueError(f"Unsupported model_type: {self.config.model_type}")

            self.model = model_cls.from_config(config)
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        self.model.resize_token_embeddings(len(self.tokenizer))

        print(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")
        return self.model

    def setup_lora(self):
        """Apply LoRA for efficient knowledge injection."""
        from peft import LoraConfig, TaskType, get_peft_model

        task_type = self._resolve_task_type()
        model_type = self.config.model_type.lower()

        peft_task_map = {
            "causal": TaskType.CAUSAL_LM,
            "seq2seq": TaskType.SEQ_2_SEQ_LM,
            "masked_lm": TaskType.FEATURE_EXTRACTION,
        }
        if model_type in ("bert", "roberta"):
            target_modules = ["query", "value"]
        elif model_type == "t5":
            target_modules = ["q", "v"]
        elif model_type in ("llama", "mistral", "qwen2", "gemma"):
            target_modules = ["q_proj", "v_proj"]
        else:
            target_modules = ["c_attn", "c_proj", "c_fc"]

        lora_config = LoraConfig(
            task_type=peft_task_map[task_type],
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=target_modules,
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        return self.model

    def prepare_data(self):
        """Prepare dataset."""
        print(f"Loading dataset: {self.config.dataset_name}/{self.config.dataset_config}")
        try:
            dataset = load_dataset(self.config.dataset_name, self.config.dataset_config)
        except Exception:
            # Fallback for common datasets
            dataset = load_dataset(self.config.dataset_name.split("/")[-1], self.config.dataset_config)

        def tokenize_fn(examples):
            return self.tokenizer(
                examples[self.config.text_column],
                truncation=True,
                max_length=self.config.max_seq_len,
                padding="max_length",
                return_tensors="pt"
            )

        tokenized = dataset.map(
            tokenize_fn,
            batched=True,
            remove_columns=dataset[self.config.train_split].column_names,
            num_proc=4
        )

        task_type = self._resolve_task_type()
        if task_type == "seq2seq":
            data_collator = DataCollatorForSeq2Seq(
                tokenizer=self.tokenizer, model=self.model
            )
        else:
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer, mlm=(task_type == "masked_lm")
            )

        return tokenized[self.config.train_split], tokenized.get(self.config.eval_split), data_collator

    def create_trainer(self, train_dataset, eval_dataset, data_collator):
        """Create HF Trainer with WeightLab callbacks."""

        # Custom callback for weight analysis
        class WeightLabCallback(TrainerCallback):
            def __init__(self, researcher):
                self.researcher = researcher

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step % self.researcher.config.scan_every_n_steps == 0:
                    self.researcher.analyze_checkpoint(state.global_step)

        training_args = TrainingArguments(
            output_dir=str(self.output_path),
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_steps=self.config.warmup_steps,
            max_steps=self.config.max_steps,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            eval_strategy="steps" if eval_dataset else "no",
            save_total_limit=5,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",  # Disable tensorboard to avoid protobuf issues
            seed=self.config.seed,
            dataloader_num_workers=4,
            remove_unused_columns=False,
        )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=[WeightLabCallback(self)]
        )

        return self.trainer

    def analyze_checkpoint(self, step: int):
        """Run WeightLab analysis on current checkpoint."""
        print(f"\n[Step {step}] Running WeightLab analysis...")

        # Save current weights
        ckpt_path = self.output_path / f"weights_step_{step}.safetensors"
        self.engine.save_safetensors(str(ckpt_path), self.model.state_dict())

        # Scan
        result = self.scanner.scan_file(str(ckpt_path))

        # Integrity check
        self.checker.check_file(str(ckpt_path))

        # Save analysis report
        report = {
            "step": step,
            "total_params": result.total_params,
            "total_size_mb": result.total_size_mb,
            "duplicate_count": len(result.duplicate_tensors),
            "suspicious_count": len(result.suspicious_patterns),
            "tensor_stats": {
                name: {
                    "shape": info.shape,
                    "mean": info.mean,
                    "std": info.std,
                    "entropy": info.entropy,
                    "unique_ratio": info.unique_ratio
                }
                for name, info in result.tensors.items()
            },
            "integrity": self.checker.summary()
        }

        report_path = self.output_path / f"analysis_step_{step}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"  Params: {result.total_params:,} | Duplicates: {len(result.duplicate_tensors)} | Suspicious: {len(result.suspicious_patterns)}")
        print(f"  Report saved: {report_path}")

    def inject_knowledge(self, method: str, knowledge_data: Any):
        """Inject new knowledge into existing weights."""
        if method == "lora":
            return self._inject_lora(knowledge_data)
        elif method == "model_editing":
            return self._inject_model_editing(knowledge_data)
        elif method == "continual_pretrain":
            return self._inject_continual_pretrain(knowledge_data)
        else:
            raise ValueError(f"Unknown injection method: {method}")

    def _inject_lora(self, knowledge_data):
        """LoRA-based knowledge injection.
        
        Args:
            knowledge_data: Path to knowledge corpus file or dataset name
        """
        print(f"Setting up LoRA for knowledge injection from {knowledge_data}...")

        # Apply LoRA
        self.setup_lora()

        # Prepare knowledge dataset
        train_ds, eval_ds, collator = self.prepare_data(knowledge_data)

        # Create trainer with LoRA
        self.create_trainer(train_ds, eval_ds, collator)

        # Train LoRA adapters
        print("Training LoRA adapters...")
        self.trainer.train()

        # Merge LoRA weights back to base model (optional)
        if hasattr(self.model, 'merge_and_unload'):
            self.model = self.model.merge_and_unload()
            print("LoRA weights merged into base model")

        return self.model

    def _inject_model_editing(self, knowledge_data):
        """Direct model editing (ROME, MEMIT-style).
        
        Args:
            knowledge_data: Dict with keys: 'subject', 'relation', 'target_new', 'target_true'
                          or path to knowledge editing dataset
        """
        print("Running model editing (ROME/MEMIT)...")

        # This is a simplified implementation
        # Full ROME/MEMIT requires:
        # 1. Compute key-value vectors from subject
        # 2. Solve for weight updates using least squares
        # 3. Apply updates to MLP layers


        if isinstance(knowledge_data, str):
            # Load from file
            import json
            with open(knowledge_data) as f:
                knowledge_data = json.load(f)

        # Apply edits to MLP layers (simplified)
        edits_applied = 0
        with torch.no_grad():
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Linear) and 'mlp' in name.lower():
                    # In real ROME/MEMIT, we'd compute specific updates
                    # Here we just show the structure
                    pass
                    edits_applied += 1

        print(f"Model editing: {edits_applied} layers considered (simplified implementation)")
        print("For full ROME/MEMIT, use dedicated libraries like rome or memit")
        return self.model

    def _inject_continual_pretrain(self, knowledge_data):
        """Continued pre-training on new corpus.
        
        Args:
            knowledge_data: Path to new corpus or dataset name
        """
        print(f"Continued pre-training on {knowledge_data}...")

        # Prepare new data
        train_ds, eval_ds, collator = self.prepare_data(knowledge_data)

        # Create trainer
        self.create_trainer(train_ds, eval_ds, collator)

        # Continue training (with lower learning rate)
        original_lr = self.trainer.args.learning_rate
        self.trainer.args.learning_rate = original_lr * 0.1  # Lower LR for continual pretrain

        print("Starting continued pre-training...")
        self.trainer.train()

        # Restore original LR
        self.trainer.args.learning_rate = original_lr

        return self.model

    def run_pretrain(self):
        """Run full pre-training pipeline."""
        train_ds, eval_ds, collator = self.prepare_data()
        self.create_trainer(train_ds, eval_ds, collator)

        print("Starting pre-training...")
        self.trainer.train()

        # Final analysis
        self.analyze_checkpoint("final")

        # Save final model
        self.model.save_pretrained(self.output_path / "final_model")
        self.tokenizer.save_pretrained(self.output_path / "final_model")

        print(f"Training complete. Model saved to {self.output_path}/final_model")

    def run_injection_experiment(self, knowledge_corpus: str, method: str = "lora"):
        """Run knowledge injection experiment."""
        print(f"Running knowledge injection: {method}")

        # Baseline analysis
        print("Baseline weight analysis...")
        self.analyze_checkpoint("baseline")

        # Inject knowledge
        self.inject_knowledge(method, knowledge_corpus)

        # Post-injection analysis
        print("Post-injection weight analysis...")
        self.analyze_checkpoint("post_injection")

        # Compare
        self._compare_weights("baseline", "post_injection")

    def _compare_weights(self, step1: str, step2: str):
        """Compare two weight snapshots."""
        path1 = self.output_path / f"weights_step_{step1}.safetensors"
        path2 = self.output_path / f"weights_step_{step2}.safetensors"

        if path1.exists() and path2.exists():
            diff = self.scanner.compare_weights(str(path1), str(path2))

            # Summary
            total_diff = sum(d["mean_abs_diff"] for d in diff["differences"].values())
            max_diff = max(d["max_abs_diff"] for d in diff["differences"].values())

            print("\nWeight Change Summary:")
            print(f"  Total mean abs diff: {total_diff:.6f}")
            print(f"  Max abs diff: {max_diff:.6f}")
            print(f"  Changed tensors: {len([d for d in diff['differences'].values() if d['mean_abs_diff'] > 1e-6])}")

            # Save detailed diff
            with open(self.output_path / f"diff_{step1}_vs_{step2}.json", "w") as f:
                json.dump(diff, f, indent=2)


def create_pretrain_config(**kwargs) -> ResearchConfig:
    """Factory for pre-training config."""
    # Extract known args
    model_size = kwargs.pop("model_size", "small")
    model_type = kwargs.pop("model_type", "custom")
    vocab_size = kwargs.pop("vocab_size", 50257)
    hidden_size = kwargs.pop("hidden_size", 768)
    num_layers = kwargs.pop("num_layers", 12)
    num_heads = kwargs.pop("num_heads", 12)
    intermediate_size = kwargs.pop("intermediate_size", 3072)
    max_seq_len = kwargs.pop("max_seq_len", 1024)
    batch_size = kwargs.pop("batch_size", 4)
    max_steps = kwargs.pop("max_steps", 100000)
    dataset = kwargs.pop("dataset", "wikitext")
    dataset_config = kwargs.pop("dataset_config", "wikitext-103-raw-v1")
    fp16 = kwargs.pop("fp16", True)
    experiment_name = kwargs.pop("experiment_name", f"pretrain_{model_size}")

    return ResearchConfig(
        experiment_name=experiment_name,
        model_type=model_type,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        max_steps=max_steps,
        dataset_name=dataset,
        dataset_config=dataset_config,
        fp16=fp16,
        **kwargs
    )


def create_injection_config(**kwargs) -> ResearchConfig:
    """Factory for knowledge injection config."""
    model_type = kwargs.pop("model_type", "gpt2")
    method = kwargs.pop("method", "lora")
    lora_rank = kwargs.pop("lora_rank", 16)
    lora_alpha = kwargs.pop("lora_alpha", 32)
    max_steps = kwargs.pop("max_steps", 1000)
    batch_size = kwargs.pop("batch_size", 8)
    fp16 = kwargs.pop("fp16", True)
    experiment_name = kwargs.pop("experiment_name", f"injection_{method}")
    output_dir = kwargs.pop("output_dir", "./research_output")

    return ResearchConfig(
        experiment_name=experiment_name,
        model_type=model_type,
        injection_method=method,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        max_steps=max_steps,
        batch_size=batch_size,
        fp16=fp16,
        output_dir=output_dir,
        **kwargs
    )


# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pretrain", "inject"], default="pretrain")
    parser.add_argument("--config", type=str, help="Config JSON path")
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()

    if args.mode == "pretrain":
        config = create_pretrain_config(
            model_type="custom",
            hidden_size=512,
            num_layers=8,
            num_heads=8,
            max_steps=args.steps,
            experiment_name=f"pretrain_test_{args.steps}steps"
        )
        researcher = WeightLabResearcher(config)
        researcher.build_model()
        researcher.run_pretrain()

    elif args.mode == "inject":
        config = create_injection_config(
            model_type=args.model,
            method="lora",
            max_steps=args.steps,
            experiment_name=f"inject_lora_{args.model}_{args.steps}steps"
        )
        researcher = WeightLabResearcher(config)
        researcher.build_model(from_pretrained=args.model)
        researcher.setup_lora()
        # researcher.run_injection_experiment("your_knowledge_corpus.txt")
        print("Ready for injection. Provide knowledge corpus.")
