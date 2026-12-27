"""Evaluate bilingual checkpoints on held-out perplexity and curated instructions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from train import load_model


ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "evaluation" / "prompts.jsonl"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}:{line_no}: {exc}"
                    ) from exc


def chatml_prompt(user_text: str) -> str:
    """Use the training convention, independent of tokenizer-specific templates."""
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"


def load_texts(path: Path) -> list[str]:
    texts = []
    for row in read_jsonl(path):
        text = row.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text)
    if not texts:
        raise ValueError(f"No non-empty 'text' fields found in {path}")
    return texts


@torch.inference_mode()
def perplexity(
    model, tokenizer, texts: list[str], device: torch.device, max_length: int
) -> dict[str, Any]:
    total_nll, total_tokens = 0.0, 0
    for text in texts:
        ids = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        outputs = model(input_ids=ids, labels=ids)
        count = ids.shape[1] - 1
        total_nll += float(outputs.loss) * count
        total_tokens += count
    if not total_tokens or not math.isfinite(total_nll):
        raise ValueError("No finite token-weighted loss on evaluation texts")
    mean_nll = total_nll / total_tokens
    return {
        "perplexity": math.exp(mean_nll),
        "mean_nll": mean_nll,
        "tokens": total_tokens,
        "examples": len(texts),
        "max_document_tokens": max_length,
    }


@torch.inference_mode()
def generate(
    model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int,
    penalty: float = 1.0, processors=None,
) -> str:
    text = chatml_prompt(prompt)
    encoded = tokenizer(text, return_tensors="pt").to(device)
    terminators = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end != tokenizer.unk_token_id:
        terminators.append(im_end)
    output = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=terminators,
        repetition_penalty=penalty,
        logits_processor=processors,
    )
    generated = output[0, encoded.input_ids.shape[1] :]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return answer.split("<|im_end|>", 1)[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="HF model ID or saved adapter/checkpoint directory",
    )
    parser.add_argument(
        "--name", required=True, help="Human-readable blinded comparison label"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "evaluation" / "results"
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--script-guard", action="store_true",
        help="Block tokens outside Latin and Urdu script (as in the demo)",
    )
    parser.add_argument("--no-perplexity", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.checkpoint, device)
    model.eval()
    results: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "name": args.name,
        "perplexity": {},
    }
    processors = None
    if args.script_guard:
        from transformers import LogitsProcessorList
        from app import ScriptGuard

        processors = LogitsProcessorList([ScriptGuard(tokenizer)])
    results["decoding"] = {
        "repetition_penalty": args.repetition_penalty,
        "script_guard": args.script_guard,
    }
    for language in () if args.no_perplexity else ("ur", "en"):
        val_path = args.data_dir / f"{language}_val.jsonl"
        test_path = args.data_dir / f"{language}_test.jsonl"
        results["perplexity"][language] = {
            "validation": perplexity(
                model, tokenizer, load_texts(val_path), device, args.max_length
            ),
            "test": perplexity(
                model, tokenizer, load_texts(test_path), device, args.max_length
            ),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.name.replace('/', '_')}.jsonl"
    prompts = list(read_jsonl(PROMPTS))
    if len(prompts) < 50:
        raise ValueError(f"Expected at least 50 curated prompts, found {len(prompts)}")
    generations = []
    for row in prompts:
        item = {
            **row,
            "model": args.name,
            "response": generate(
                model, tokenizer, row["prompt"], device, args.max_new_tokens,
                args.repetition_penalty, processors,
            ),
        }
        generations.append(item)
    with output_path.open("w", encoding="utf-8") as stream:
        for item in generations:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    results["generations_file"] = str(output_path)
    summary_path = args.output_dir / f"{args.name.replace('/', '_')}_metrics.json"
    summary_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
