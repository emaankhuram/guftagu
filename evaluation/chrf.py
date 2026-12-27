"""Add reference-based chrF scores to every *_metrics.json in evaluation/results.

The LLM judge (judge.py) is unreliable on translation: it gave 5/5 to fluent
English sentences unrelated to the source and 4/5 to answers that only copied
the English input. chrF compares each answer with the reference translation or
summary character by character, so it cannot be fooled that way.

    python evaluation/chrf.py
"""

import argparse
import json
from pathlib import Path

import sacrebleu

GROUPS = {
    "ur_to_en": ("en", "translation"),
    "en_to_ur": ("ur", "translation"),
    "summary_en": ("en", "summarization"),
    "summary_ur": ("ur", "summarization"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    for metrics in sorted(args.results.glob("*_metrics.json")):
        rows_path = metrics.with_name(metrics.name.removesuffix("_metrics.json") + ".jsonl")
        if not rows_path.exists():
            continue
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        scores = {}
        for name, (language, task) in GROUPS.items():
            group = [r for r in rows if r["language"] == language and r["task"] == task]
            if group:
                scores[name] = round(sacrebleu.corpus_chrf(
                    [r["response"] for r in group], [[r["reference"] for r in group]]).score, 1)
        data = json.loads(metrics.read_text(encoding="utf-8"))
        data["chrf"] = scores
        metrics.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{metrics.name.removesuffix('_metrics.json'):10}", scores)


if __name__ == "__main__":
    main()
