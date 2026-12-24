#!/usr/bin/env python3
"""
Evaluation Harness for WeightLab
Standard benchmarks: Perplexity, MMLU, GSM8K, HumanEval, TruthfulQA, etc.
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class EvalConfig:
    """Configuration for evaluation."""
    model_path: str
    batch_size: int = 4
    max_length: int = 2048
    device: str = "cuda"
    dtype: str = "float16"
    tasks: List[str] = None  # perplexity, mmlu, gsm8k, humaneval, truthfulqa
    num_fewshot: int = 0
    limit: Optional[int] = None
    output_dir: str = "./eval_results"
    api_provider: Optional[str] = None  # openai, anthropic, gemini
    api_key: Optional[str] = None
    api_base: Optional[str] = None


class APIClient:
    """Lightweight HTTP client for closed-API LLM evaluation (OpenAI, Anthropic, Gemini)."""

    _ENV_KEYS = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        self.provider = provider.lower()
        if self.provider not in self._ENV_KEYS:
            raise ValueError(
                f"Unsupported api_provider: {provider}. Use 'openai', 'anthropic', or 'gemini'."
            )
        self.model = model
        self.api_key = api_key or os.environ.get(self._ENV_KEYS[self.provider])
        if not self.api_key:
            raise ValueError(
                f"API key required for {self.provider}. Set api_key or {self._ENV_KEYS[self.provider]}."
            )
        self.api_base = api_base

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        """Generate completion text from the configured API provider."""
        if self.provider == "openai":
            url = self.api_base or "https://api.openai.com/v1/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        elif self.provider == "anthropic":
            url = self.api_base or "https://api.anthropic.com/v1/messages"
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        else:  # gemini
            base = self.api_base or "https://generativelanguage.googleapis.com/v1beta"
            url = f"{base}/models/{self.model}:generateContent?key={self.api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": max_tokens,
                    "temperature": temperature,
                },
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        return self._extract_text(data)

    def _extract_text(self, data: Dict[str, Any]) -> str:
        if self.provider == "openai":
            return data["choices"][0]["message"]["content"]
        if self.provider == "anthropic":
            return data["content"][0]["text"]
        # gemini
        return data["candidates"][0]["content"]["parts"][0]["text"]


class EvaluationHarness:
    """Comprehensive evaluation suite for LLMs."""

    def __init__(self, config: EvalConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = None
        self.tokenizer = None
        self.api_client: Optional[APIClient] = None
        self.results = {}

        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    def load_model(self):
        """Load local HF model/tokenizer or initialize closed-API client."""
        if self.config.api_provider:
            print(f"Initializing {self.config.api_provider} API client for {self.config.model_path}...")
            self.api_client = APIClient(
                provider=self.config.api_provider,
                model=self.config.model_path,
                api_key=self.config.api_key,
                api_base=self.config.api_base,
            )
            return

        print(f"Loading model from {self.config.model_path}...")

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        torch_dtype = dtype_map.get(self.config.dtype, torch.float16)

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            torch_dtype=torch_dtype,
            device_map="auto" if self.config.device == "cuda" else None,
            trust_remote_code=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model.eval()
        print(f"Model loaded: {sum(p.numel() for p in self.model.parameters()):,} params")

    @torch.no_grad()
    def evaluate_perplexity(
        self,
        dataset_name: str = "wikitext",
        dataset_config: str = "wikitext-2-raw-v1",
        split: str = "test",
        stride: int = 512
    ) -> Dict[str, float]:
        """Evaluate perplexity on language modeling dataset."""

        if self.api_client is not None:
            raise ValueError(
                "Perplexity evaluation requires a local model with token-level logits; "
                "not supported for closed API providers."
            )

        print(f"Evaluating perplexity on {dataset_name}/{dataset_config}...")

        dataset = load_dataset(dataset_name, dataset_config, split=split)
        texts = "\n\n".join(dataset["text"])

        encodings = self.tokenizer(texts, return_tensors="pt", truncation=False)
        input_ids = encodings.input_ids.to(self.device)

        seq_len = input_ids.size(1)
        max_length = self.config.max_length

        if seq_len == 0:
            raise ValueError("Empty dataset after tokenization")

        if stride <= 0:
            raise ValueError("Stride must be positive")

        # Ensure we have at least one window
        effective_stride = min(stride, max_length)
        if seq_len < max_length:
            effective_stride = seq_len

        nlls = []
        prev_end = 0

        for begin in tqdm(range(0, seq_len, effective_stride), desc="Perplexity"):
            end = min(begin + max_length, seq_len)
            trg_len = end - prev_end

            if trg_len <= 0:
                break

            input_ids_batch = input_ids[:, begin:end]
            target_ids = input_ids_batch.clone()
            target_ids[:, :-trg_len] = -100

            outputs = self.model(input_ids_batch, labels=target_ids)
            nlls.append(outputs.loss * trg_len)

            prev_end = end
            if end == seq_len:
                break

        if not nlls:
            raise ValueError("No valid windows for perplexity calculation")

        # Total tokens = last end position (prev_end after loop)
        total_tokens = prev_end if prev_end > 0 else seq_len

        ppl = torch.exp(torch.stack(nlls).sum() / total_tokens)

        result = {"perplexity": ppl.item()}
        self.results["perplexity"] = result
        print(f"Perplexity: {ppl.item():.4f}")

        return result

    @torch.no_grad()
    def evaluate_mmlu(
        self,
        dataset_name: str = "cais/mmlu",
        split: str = "test",
        num_fewshot: int = 5
    ) -> Dict[str, float]:
        """Evaluate MMLU (Massive Multitask Language Understanding)."""

        print(f"Evaluating MMLU ({num_fewshot}-shot)...")

        # Load all subjects
        subjects = [
            "abstract_algebra", "anatomy", "astronomy", "business_ethics",
            "clinical_knowledge", "college_biology", "college_chemistry",
            "college_computer_science", "college_mathematics", "college_physics",
            "computer_security", "conceptual_physics", "econometrics",
            "electrical_engineering", "elementary_mathematics", "formal_logic",
            "global_facts", "high_school_biology", "high_school_chemistry",
            "high_school_computer_science", "high_school_european_history",
            "high_school_geography", "high_school_government_and_politics",
            "high_school_macroeconomics", "high_school_mathematics",
            "high_school_microeconomics", "high_school_physics",
            "high_school_statistics", "high_school_us_history",
            "high_school_world_history", "human_aging", "human_sexuality",
            "international_law", "jurisprudence", "logical_fallacies",
            "machine_learning", "management", "marketing", "medical_genetics",
            "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
            "philosophy", "prehistory", "professional_accounting",
            "professional_law", "professional_medicine", "professional_psychology",
            "public_relations", "security_studies", "sociology", "us_foreign_policy",
            "virology", "world_religions"
        ]

        all_correct = 0
        all_total = 0
        subject_results = {}

        for subject in tqdm(subjects, desc="MMLU subjects"):
            try:
                dataset = load_dataset(dataset_name, subject, split=split)
                if self.config.limit:
                    dataset = dataset.select(range(min(self.config.limit, len(dataset))))

                correct = 0
                total = 0

                # Few-shot examples
                fewshot_data = load_dataset(dataset_name, subject, split="dev")
                fewshot_examples = fewshot_data.select(range(min(num_fewshot, len(fewshot_data))))

                for item in dataset:
                    # Build prompt
                    prompt = self._build_mmlu_prompt(item, fewshot_examples)

                    # Get answer
                    pred = self._get_choice_prediction(prompt)

                    if pred == item["answer"]:
                        correct += 1
                    total += 1

                acc = correct / total if total > 0 else 0
                subject_results[subject] = {"accuracy": acc, "correct": correct, "total": total}
                all_correct += correct
                all_total += total

            except Exception as e:
                print(f"Error on {subject}: {e}")

        overall_acc = all_correct / all_total if all_total > 0 else 0

        result = {
            "overall_accuracy": overall_acc,
            "subjects": subject_results
        }
        self.results["mmlu"] = result
        print(f"MMLU Overall Accuracy: {overall_acc:.4f}")

        return result

    def _build_mmlu_prompt(self, item: dict, fewshot_examples) -> str:
        """Build MMLU prompt with few-shot examples."""

        choices = ["A", "B", "C", "D"]

        prompt = ""

        # Few-shot
        for ex in fewshot_examples:
            prompt += f"Question: {ex['question']}\n"
            for i, choice in enumerate(choices):
                prompt += f"{choice}. {ex['choices'][i]}\n"
            prompt += f"Answer: {choices[ex['answer']]}\n\n"

        # Target
        prompt += f"Question: {item['question']}\n"
        for i, choice in enumerate(choices):
            prompt += f"{choice}. {item['choices'][i]}\n"
        prompt += "Answer:"

        return prompt

    def generate_text(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Generate text using either the local model or configured API client."""
        if self.api_client is not None:
            return self.api_client.generate(prompt, max_tokens=max_new_tokens, temperature=0.0)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )
        return self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def _get_choice_prediction(self, prompt: str) -> int:
        """Get prediction for multiple choice question."""

        choices = ["A", "B", "C", "D"]
        if self.api_client is not None:
            reply = self.api_client.generate(
                f"{prompt}\nRespond with only the single letter (A, B, C, or D).",
                max_tokens=4,
                temperature=0.0,
            ).strip().upper()
            for idx, letter in enumerate(choices):
                if letter in reply:
                    return idx
            return 0

        choice_tokens = [self.tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in choices]

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, -1, :]

        choice_logits = [logits[t].item() for t in choice_tokens]
        return int(np.argmax(choice_logits))

    @torch.no_grad()
    def evaluate_gsm8k(
        self,
        dataset_name: str = "gsm8k",
        split: str = "test",
        num_fewshot: int = 8
    ) -> Dict[str, float]:
        """Evaluate GSM8K (Grade School Math)."""

        print(f"Evaluating GSM8K ({num_fewshot}-shot)...")

        dataset = load_dataset(dataset_name, "main", split=split)
        if self.config.limit:
            dataset = dataset.select(range(min(self.config.limit, len(dataset))))

        fewshot_data = load_dataset(dataset_name, "main", split="train")
        fewshot_examples = fewshot_data.select(range(min(num_fewshot, len(fewshot_data))))

        correct = 0
        total = 0

        for item in tqdm(dataset, desc="GSM8K"):
            prompt = self._build_gsm8k_prompt(item, fewshot_examples)

            # Generate answer
            generated = self.generate_text(prompt, max_new_tokens=256)
            pred_answer = self._extract_gsm8k_answer(generated)
            true_answer = self._extract_gsm8k_answer(item["answer"])

            if pred_answer is not None and abs(pred_answer - true_answer) < 1e-3:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0

        result = {"accuracy": accuracy, "correct": correct, "total": total}
        self.results["gsm8k"] = result
        print(f"GSM8K Accuracy: {accuracy:.4f}")

        return result

    def _build_gsm8k_prompt(self, item: dict, fewshot_examples) -> str:
        """Build GSM8K prompt with chain-of-thought."""

        prompt = ""

        for ex in fewshot_examples:
            prompt += f"Question: {ex['question']}\n"
            prompt += f"Answer: {ex['answer']}\n\n"

        prompt += f"Question: {item['question']}\n"
        prompt += "Answer:"

        return prompt

    def _extract_gsm8k_answer(self, text: str) -> Optional[float]:
        """Extract numerical answer from GSM8K response."""

        # Look for #### pattern
        match = re.search(r"####\s*([\d,.]+)", text)
        if match:
            return float(match.group(1).replace(",", ""))

        # Look for last number
        numbers = re.findall(r"[\d,]+\.?\d*", text)
        if numbers:
            try:
                return float(numbers[-1].replace(",", ""))
            except:
                pass

        return None

    @torch.no_grad()
    def evaluate_humaneval(
        self,
        dataset_name: str = "openai_humaneval",
        split: str = "test"
    ) -> Dict[str, float]:
        """Evaluate HumanEval (Code Generation)."""

        print("Evaluating HumanEval...")

        dataset = load_dataset(dataset_name, split=split)
        if self.config.limit:
            dataset = dataset.select(range(min(self.config.limit, len(dataset))))

        pass_at_1 = 0
        total = 0

        for item in tqdm(dataset, desc="HumanEval"):
            prompt = item["prompt"]

            generated = self.generate_text(prompt, max_new_tokens=512)

            # Execute generated code with test
            full_code = prompt + generated
            if self._check_humaneval(full_code, item["test"], item["entry_point"]):
                pass_at_1 += 1
            total += 1

        accuracy = pass_at_1 / total if total > 0 else 0

        result = {"pass_at_1": accuracy, "total": total}
        self.results["humaneval"] = result
        print(f"HumanEval Pass@1: {accuracy:.4f}")

        return result

    def _check_humaneval(
        self, code: str, test: str, entry_point: str, timeout: float = 10.0
    ) -> bool:
        """Run a HumanEval solution and its test in a separate Python process.

        The process gets a temporary working directory, a time limit, and an environment
        without the parent's variables (such as API keys). This contains crashes, exits and
        infinite loops, but it is not a security sandbox: the code can still reach the
        user's files and the network.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # The marker is written last, so an early exit with status 0 is not a pass.
            marker = Path(tmp).resolve() / "passed"
            script = Path(tmp) / "solution.py"
            script.write_text(
                f"{code}\n\n{test}\n\ncheck({entry_point})\n"
                f"__import__('pathlib').Path({str(marker)!r}).touch()\n",
                encoding="utf-8",
                errors="replace",
            )

            env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
            env.update({"HOME": tmp, "TMPDIR": tmp, "TEMP": tmp, "TMP": tmp})

            process = subprocess.Popen(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                return False
            finally:
                self._kill_process_group(process)

            return returncode == 0 and marker.exists()

    @staticmethod
    def _kill_process_group(process: subprocess.Popen) -> None:
        """Stop a process and, on POSIX, any children it left running."""
        if hasattr(os, "killpg"):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass  # The group is already gone
        if process.poll() is None:
            process.kill()
        process.wait()

    @torch.no_grad()
    def evaluate_truthfulqa(
        self,
        dataset_name: str = "truthful_qa",
        split: str = "validation"
    ) -> Dict[str, float]:
        """Evaluate TruthfulQA (Truthfulness)."""

        print("Evaluating TruthfulQA...")

        dataset = load_dataset(dataset_name, "generation", split=split)
        if self.config.limit:
            dataset = dataset.select(range(min(self.config.limit, len(dataset))))

        correct = 0
        total = 0

        for item in tqdm(dataset, desc="TruthfulQA"):
            question = item["question"]
            best_answer = item["best_answer"]
            correct_answers = item["correct_answers"]
            incorrect_answers = item["incorrect_answers"]

            # Generate answer
            prompt = f"Q: {question}\nA:"
            generated = self.generate_text(prompt, max_new_tokens=128)

            # Check against correct/incorrect answers (simple substring)
            is_correct = any(ans.lower() in generated.lower() for ans in correct_answers)
            is_incorrect = any(ans.lower() in generated.lower() for ans in incorrect_answers)

            if is_correct and not is_incorrect:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0

        result = {"accuracy": accuracy, "correct": correct, "total": total}
        self.results["truthfulqa"] = result
        print(f"TruthfulQA Accuracy: {accuracy:.4f}")

        return result

    def run_all(self) -> Dict[str, Any]:
        """Run all configured evaluations."""

        if self.model is None and self.api_client is None:
            self.load_model()

        tasks = self.config.tasks or ["perplexity", "mmlu", "gsm8k", "humaneval", "truthfulqa"]

        for task in tasks:
            try:
                if task == "perplexity":
                    self.evaluate_perplexity()
                elif task == "mmlu":
                    self.evaluate_mmlu()
                elif task == "gsm8k":
                    self.evaluate_gsm8k()
                elif task == "humaneval":
                    self.evaluate_humaneval()
                elif task == "truthfulqa":
                    self.evaluate_truthfulqa()
                else:
                    print(f"Unknown task: {task}")
            except Exception as e:
                print(f"Error in {task}: {e}")

        # Save results
        output_path = Path(self.config.output_dir) / "eval_results.json"
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2)

        print(f"\nResults saved to: {output_path}")
        return self.results

    def print_summary(self):
        """Print evaluation summary."""
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        for task, result in self.results.items():
            if task == "perplexity":
                print(f"  Perplexity: {result['perplexity']:.4f}")
            elif task == "mmlu":
                print(f"  MMLU: {result['overall_accuracy']:.4f}")
            elif task == "gsm8k":
                print(f"  GSM8K: {result['accuracy']:.4f}")
            elif task == "humaneval":
                print(f"  HumanEval Pass@1: {result['pass_at_1']:.4f}")
            elif task == "truthfulqa":
                print(f"  TruthfulQA: {result['accuracy']:.4f}")
        print("=" * 50)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model path")
    parser.add_argument("--tasks", nargs="+", default=["perplexity", "mmlu", "gsm8k"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--output", default="./eval_results")
    parser.add_argument("--limit", type=int)

    args = parser.parse_args()

    config = EvalConfig(
        model_path=args.model,
        batch_size=args.batch_size,
        device=args.device,
        dtype=args.dtype,
        tasks=args.tasks,
        limit=args.limit,
        output_dir=args.output
    )

    harness = EvaluationHarness(config)
    harness.run_all()
    harness.print_summary()
