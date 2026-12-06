#!/usr/bin/env python3
"""
Tokenizer Training Module for WeightLab
Train custom BPE/WordPiece/Unigram tokenizers from corpus
"""
import json
from pathlib import Path
from typing import List, Optional

from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer, Tokenizer
from tokenizers.models import Unigram, WordPiece
from tokenizers.pre_tokenizers import Metaspace, Whitespace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import UnigramTrainer, WordPieceTrainer
from transformers import PreTrainedTokenizerFast


class TokenizerTrainer:
    """Train and manage custom tokenizers for research."""

    def __init__(self, output_dir: str = "./tokenizer_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = None
        self.hf_tokenizer = None

    def train_bpe(
        self,
        corpus_files: List[str],
        vocab_size: int = 50000,
        min_frequency: int = 2,
        special_tokens: List[str] = None,
        max_token_length: int = 16
    ) -> ByteLevelBPETokenizer:
        """Train a Byte-Level BPE tokenizer (GPT-2 style)."""

        special_tokens = special_tokens or ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]

        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train(
            files=corpus_files,
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=True
        )

        # Add post-processing for GPT-2 style
        tokenizer._tokenizer.post_processor = TemplateProcessing(
            single="<s> $A </s>",
            pair="<s> $A </s> </s> $B </s>",
            special_tokens=[
                ("<s>", tokenizer.token_to_id("<s>")),
                ("</s>", tokenizer.token_to_id("</s>")),
            ]
        )

        self.tokenizer = tokenizer
        return tokenizer

    def train_wordpiece(
        self,
        corpus_files: List[str],
        vocab_size: int = 50000,
        min_frequency: int = 2,
        special_tokens: List[str] = None
    ) -> Tokenizer:
        """Train a WordPiece tokenizer (BERT style)."""

        special_tokens = special_tokens or ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

        tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=True
        )

        tokenizer.train(files=corpus_files, trainer=trainer)

        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[
                ("[CLS]", tokenizer.token_to_id("[CLS]")),
                ("[SEP]", tokenizer.token_to_id("[SEP]")),
            ]
        )

        self.tokenizer = tokenizer
        return tokenizer

    def train_unigram(
        self,
        corpus_files: List[str],
        vocab_size: int = 50000,
        special_tokens: List[str] = None
    ) -> Tokenizer:
        """Train a Unigram tokenizer (T5/Marian style)."""

        special_tokens = special_tokens or ["<pad>", "<unk>", "<s>", "</s>", "<mask>"]

        tokenizer = Tokenizer(Unigram())
        tokenizer.pre_tokenizer = Metaspace()

        trainer = UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True
        )

        tokenizer.train(files=corpus_files, trainer=trainer)

        self.tokenizer = tokenizer
        return tokenizer

    def train_from_dataset(
        self,
        dataset_name: str,
        dataset_config: str,
        text_column: str = "text",
        tokenizer_type: str = "bpe",
        vocab_size: int = 50000,
        num_samples: Optional[int] = None,
        **kwargs
    ):
        """Train tokenizer directly from HF dataset."""

        print(f"Loading dataset: {dataset_name}/{dataset_config}")
        dataset = load_dataset(dataset_name, dataset_config, split="train")

        if num_samples:
            dataset = dataset.select(range(min(num_samples, len(dataset))))

        # Save to temporary text files
        temp_dir = self.output_dir / "temp_corpus"
        temp_dir.mkdir(exist_ok=True)

        corpus_files = []
        chunk_size = 100000
        for i in range(0, len(dataset), chunk_size):
            chunk = dataset.select(range(i, min(i + chunk_size, len(dataset))))
            file_path = temp_dir / f"corpus_{i//chunk_size}.txt"
            with open(file_path, "w", encoding="utf-8") as f:
                for item in chunk:
                    text = item[text_column].strip()
                    if text:
                        f.write(text + "\n")
            corpus_files.append(str(file_path))

        print(f"Training {tokenizer_type.upper()} tokenizer on {len(corpus_files)} files...")

        if tokenizer_type.lower() == "bpe":
            return self.train_bpe(corpus_files, vocab_size=vocab_size, **kwargs)
        elif tokenizer_type.lower() == "wordpiece":
            return self.train_wordpiece(corpus_files, vocab_size=vocab_size, **kwargs)
        elif tokenizer_type.lower() == "unigram":
            return self.train_unigram(corpus_files, vocab_size=vocab_size, **kwargs)
        else:
            raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")

    def to_hf_tokenizer(self, name: str = "custom_tokenizer") -> PreTrainedTokenizerFast:
        """Convert to HuggingFace PreTrainedTokenizerFast."""

        if self.tokenizer is None:
            raise ValueError("No tokenizer trained yet. Call train_* first.")

        # Save tokenizer files
        save_dir = self.output_dir / name
        save_dir.mkdir(exist_ok=True)

        if hasattr(self.tokenizer, 'save_model'):
            self.tokenizer.save_model(str(save_dir))
        else:
            self.tokenizer.save(str(save_dir / "tokenizer.json"))

        # Create HF tokenizer
        if isinstance(self.tokenizer, ByteLevelBPETokenizer):
            hf_tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=self.tokenizer._tokenizer,
                bos_token="<s>",
                eos_token="</s>",
                pad_token="<pad>",
                unk_token="<unk>",
                mask_token="<mask>"
            )
        else:
            hf_tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=str(save_dir / "tokenizer.json"),
                pad_token="<pad>",
                unk_token="<unk>",
                bos_token="<s>",
                eos_token="</s>",
                mask_token="<mask>"
            )

        hf_tokenizer.save_pretrained(str(save_dir))
        self.hf_tokenizer = hf_tokenizer

        print(f"HF Tokenizer saved to: {save_dir}")
        print(f"Vocab size: {hf_tokenizer.vocab_size}")

        return hf_tokenizer

    def evaluate_tokenizer(self, test_texts: List[str]) -> dict:
        """Evaluate tokenizer quality metrics."""

        if self.hf_tokenizer is None:
            self.to_hf_tokenizer()

        total_chars = 0
        total_tokens = 0
        total_words = 0
        unk_count = 0

        for text in test_texts:
            total_chars += len(text)
            total_words += len(text.split())

            encoding = self.hf_tokenizer(text, add_special_tokens=False)
            tokens = encoding.input_ids
            total_tokens += len(tokens)
            unk_count += tokens.count(self.hf_tokenizer.unk_token_id)

        return {
            "total_chars": total_chars,
            "total_tokens": total_tokens,
            "total_words": total_words,
            "chars_per_token": total_chars / total_tokens if total_tokens > 0 else 0,
            "tokens_per_word": total_tokens / total_words if total_words > 0 else 0,
            "unk_rate": unk_count / total_tokens if total_tokens > 0 else 0,
            "vocab_size": self.hf_tokenizer.vocab_size,
            "compression_ratio": total_chars / total_tokens if total_tokens > 0 else 0
        }

    def save_config(self, name: str, config: dict):
        """Save tokenizer training config."""
        config_path = self.output_dir / name / "tokenizer_config.json"
        config_path.parent.mkdir(exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)


def train_turkish_tokenizer(
    corpus_path: str = None,
    vocab_size: int = 50000,
    output_dir: str = "./turkish_tokenizer"
) -> PreTrainedTokenizerFast:
    """Convenience function for Turkish tokenizer training."""

    trainer = TokenizerTrainer(output_dir)

    if corpus_path:
        corpus_files = [corpus_path]
    else:
        # Use Turkish Wikipedia + OSCAR
        from datasets import load_dataset
        print("Loading Turkish corpora...")
        wiki = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train")
        oscar = load_dataset("oscar-corpus/oscar-2301", "tr", split="train", streaming=True)

        # Save to files
        import tempfile
        temp_dir = Path(tempfile.mkdtemp())
        corpus_files = []

        for i, (name, ds) in enumerate([("wiki", wiki), ("oscar", oscar.take(100000))]):
            file_path = temp_dir / f"{name}.txt"
            with open(file_path, "w", encoding="utf-8") as f:
                for item in ds:
                    text = item.get("text", "").strip()
                    if text:
                        f.write(text + "\n")
            corpus_files.append(str(file_path))

    # Train BPE (best for Turkish agglutinative morphology)
    tokenizer = trainer.train_bpe(
        corpus_files=corpus_files,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    )

    # Convert to HF
    hf_tokenizer = trainer.to_hf_tokenizer("turkish_bpe")

    # Evaluate
    test_texts = [
        "Türkiye Cumhuriyeti'nin başkenti Ankara'dır.",
        "Yapay zeka modelleri büyük veri setleriyle eğitilir.",
        "Tokenizasyon, metni modele verilebilecek formata dönüştürür."
    ]
    metrics = trainer.evaluate_tokenizer(test_texts)
    print(f"Evaluation: {metrics}")

    return hf_tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train custom tokenizer")
    parser.add_argument("--corpus", nargs="+", help="Corpus file paths")
    parser.add_argument("--dataset", help="HF dataset name")
    parser.add_argument("--dataset-config", help="HF dataset config")
    parser.add_argument("--type", choices=["bpe", "wordpiece", "unigram"], default="bpe")
    parser.add_argument("--vocab-size", type=int, default=50000)
    parser.add_argument("--output", default="./tokenizer_output")
    parser.add_argument("--lang", help="Language code for auto corpus")

    args = parser.parse_args()

    trainer = TokenizerTrainer(args.output)

    if args.lang == "tr":
        train_turkish_tokenizer(output_dir=args.output)
    elif args.dataset:
        trainer.train_from_dataset(
            args.dataset, args.dataset_config or "default",
            tokenizer_type=args.type,
            vocab_size=args.vocab_size
        )
        trainer.to_hf_tokenizer(f"custom_{args.type}")
    elif args.corpus:
        if args.type == "bpe":
            trainer.train_bpe(args.corpus, vocab_size=args.vocab_size)
        elif args.type == "wordpiece":
            trainer.train_wordpiece(args.corpus, vocab_size=args.vocab_size)
        elif args.type == "unigram":
            trainer.train_unigram(args.corpus, vocab_size=args.vocab_size)
        trainer.to_hf_tokenizer(f"custom_{args.type}")
    else:
        print("Provide --corpus, --dataset, or --lang")
