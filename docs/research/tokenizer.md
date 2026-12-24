# Tokenizer Training

## From text files

```python
from weightlab import TokenizerTrainer

trainer = TokenizerTrainer("./my_tokenizer")
trainer.train_bpe(["corpus.txt"], vocab_size=32000, min_frequency=2)
tokenizer = trainer.to_hf_tokenizer("custom_bpe")
```

| Method | Algorithm |
|--------|-----------|
| `train_bpe` | Byte-level BPE |
| `train_wordpiece` | WordPiece |
| `train_unigram` | Unigram |

All three accept `corpus_files`, `vocab_size` (default 50000) and `special_tokens`.
BPE and WordPiece also accept `min_frequency` (default 2).

## From a dataset

```python
trainer.train_from_dataset(
    "Salesforce/wikitext",
    "wikitext-103-raw-v1",
    tokenizer_type="bpe",
    vocab_size=50000,
    num_samples=100000,  # optional
)
```

## Turkish tokenizer

```python
from weightlab import train_turkish_tokenizer

tokenizer = train_turkish_tokenizer(
    corpus_path="corpus_tr.txt",
    vocab_size=64000,
    output_dir="./turkish_tokenizer",
)
```

## Evaluate

```python
stats = trainer.evaluate_tokenizer(["Example sentence.", "Another one."])
```
