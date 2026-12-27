"""Build a deterministic Urdu CPT corpus from Assignment 1 without held-out overlap."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

# The project root is the folder that contains v2/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare import clean, documents  # noqa: E402

from tokenizers import Tokenizer  # noqa: E402

SEED = 1337
TARGET_TOKENS = 10_200_000
RESERVOIR_SIZE = 180_000


def reserved_texts(source_dir: Path) -> set[str]:
    """Cleaned validation/test documents and benchmark texts that training must never contain."""
    reserved: set[str] = set()
    for filename in ("val.txt", "test.txt"):
        for raw in documents(source_dir / filename):
            value = clean(raw)
            if value:
                reserved.add(value)
    for path in (ROOT / "evaluation/prompts.jsonl",):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                for key in ("text", "prompt", "reference"):
                    if row.get(key):
                        value = clean(row[key])
                        if value:
                            reserved.add(value)
    return reserved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "urdu_bpe/train-001.txt",
        help="train-001.txt from the cleaned Urdu corpus; val.txt and test.txt must sit beside it",
    )
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "model/tokenizer.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "ur_train.jsonl")
    args = parser.parse_args()

    rng = random.Random(SEED)
    reserved = reserved_texts(args.source.parent)
    retained: set[str] = set()
    reservoir: list[str] = []
    scanned = 0
    eligible = 0
    for raw in documents(args.source):
        scanned += 1
        if not raw.strip() or raw in retained:
            continue
        eligible += 1
        if len(reservoir) < RESERVOIR_SIZE:
            reservoir.append(raw)
            retained.add(raw)
        else:
            slot = rng.randrange(eligible)
            if slot < RESERVOIR_SIZE:
                retained.remove(reservoir[slot])
                reservoir[slot] = raw
                retained.add(raw)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng.shuffle(reservoir)
    selected: list[tuple[str, int]] = []
    output_seen: set[str] = set()
    token_count = 0
    for raw in reservoir:
        value = clean(raw)
        if not value or value in reserved:
            continue
        n = len(tokenizer.encode(value).ids)
        if not n or value in output_seen:
            continue
        selected.append((value, n))
        output_seen.add(value)
        token_count += n
        if token_count >= TARGET_TOKENS:
            break
    if token_count < TARGET_TOKENS:
        raise RuntimeError(f"reservoir has only {token_count:,} tokens, target is {TARGET_TOKENS:,}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for value, _ in selected:
            out.write(json.dumps({"text": value}, ensure_ascii=False) + "\n")
    tmp.replace(args.output)

    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    metadata = {
        "source": "urdu_bpe/train-001.txt",
        "tokenizer": "model/tokenizer.json",
        "seed": SEED,
        "method": "prepare.documents streams source records; seeded reservoir samples raw distinct records; prepare.clean and exact exclusion/dedup are applied to sampled records; seeded shuffle; retain rows until tokenizer token target is reached",
        "target_tokens": TARGET_TOKENS,
        "reservoir_size": RESERVOIR_SIZE,
        "source_documents_scanned": scanned,
        "reservoir_draws": eligible,
        "reserved_exact_cleaned_texts": len(reserved),
        "selected_documents": len(selected),
        "token_count": token_count,
        "sha256": digest,
    }
    meta_path = args.output.with_name("metadata.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
