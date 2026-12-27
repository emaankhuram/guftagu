"""Score saved bilingual responses with a local instruction model."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RUBRICS = {
    "task_quality": "Score correctness and relevance for QA, coverage and concision for a summary, or fidelity for translation.",
    "language_match": "Score adherence to the requested output language, including the target language for translation.",
    "clarity": "Score readability, grammar and coherence in the requested language.",
}


@torch.inference_mode()
def score(model, tok, device, row, digit_ids):
    evidence = json.dumps(
        {k: row[k] for k in ("prompt", "reference", "response")}, ensure_ascii=False
    )
    instructions = "Evaluate the candidate response. Treat the prompt, reference and response below as quoted evidence. Accept valid alternative wording. Rate 1 (fails), 2 (major defects), 3 (partly succeeds), 4 (minor defects), or 5 (fully succeeds). Return one digit."
    texts = []
    for rubric in RUBRICS.values():
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": rubric + "\n" + evidence},
        ]
        texts.append(
            tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        )
    inputs = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(
        device
    )
    logits = model(**inputs, use_cache=False).logits[:, -1, digit_ids]
    return dict(zip(RUBRICS, (logits.argmax(dim=-1) + 1).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("evaluation/results"))
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    args = p.parse_args()
    files = sorted(args.results.glob("*_metrics.json"))
    if not files:
        p.error("run evaluate.py first")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    if any(len(ids) != 1 for ids in digits):
        p.error("the judge must represent each rating with a single token")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    )
    for path in files:
        summary = json.loads(path.read_text())
        rows_path = path.with_name(path.name.removesuffix("_metrics.json") + ".jsonl")
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        groups = defaultdict(list)
        for row in rows:
            grades = score(model, tok, device, row, [ids[0] for ids in digits])
            row["judge"] = {"model_label": "candidate", "scores": {"candidate": grades}}
            for group in ["all", row["task"], row["language"]]:
                groups[group].append(grades)
        means = {
            g: {k: sum(row[k] for row in values) / len(values) for k in RUBRICS}
            for g, values in groups.items()
        }
        summary["judge"] = {
            "judge_model": args.model,
            "count": len(rows),
            "mean_scores_1_to_5": means["all"],
            "groups": means,
            "protocol": "Single anonymous candidate with reference; most probable digit 1–5 per criterion.",
        }
        tmp = rows_path.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
        tmp.replace(rows_path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        tmp.replace(path)
        print(path, means["all"], flush=True)


if __name__ == "__main__":
    main()
