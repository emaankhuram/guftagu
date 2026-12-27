"""Prepare Urdu and English text and instruction pairs."""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import unicodedata
from pathlib import Path

END = "<|endoftext|>"
DEFAULT_SOURCE = Path(__file__).resolve().parent.parent / "Assignment 1" / "urdu_bpe"


def clean(text: str | None) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        c for c in text if unicodedata.category(c) not in {"Cf", "Cc"} or c in "\n\t"
    )
    return re.sub(r"\s+", " ", text).strip()


def documents(path: Path):
    """Stream document records from the Assignment 1 text format."""
    buf = []
    with path.open(encoding="utf-8", errors="strict") as stream:
        for line in stream:
            parts = line.split(END)
            for i, part in enumerate(parts):
                buf.append(part)
                if i < len(parts) - 1:
                    value = "".join(buf).strip()
                    if value:
                        yield value
                    buf = []
        value = "".join(buf).strip()
        if value:
            yield value


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sample_urdu(source: Path, output: Path, counts: tuple[int, int, int], seed: int):
    # Preserve the source partition and reserve held-out documents first.
    rng = random.Random(seed)
    used = set()
    for split, filename, count in (
        ("test", "test.txt", counts[2]),
        ("val", "val.txt", counts[1]),
        ("train", "train-001.txt", counts[0]),
    ):
        reservoir = []
        n = 0
        for raw in documents(source / filename):
            n += 1
            j = rng.randrange(n) if n > count else n - 1
            if j >= count:
                continue
            text = clean(raw)
            if not text or text in used:
                continue
            if j < len(reservoir):
                used.remove(reservoir[j])
                reservoir[j] = text
            else:
                reservoir.append(text)
            used.add(text)
        if len(reservoir) != count:
            raise ValueError(f"Only {len(reservoir)} samples available for {split}")
        rng.shuffle(reservoir)
        write_jsonl(output / f"ur_{split}.jsonl", ({"text": t} for t in reservoir))


def external_data(output: Path, seed: int, en_count: int, sft_train: int, sft_val: int):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install datasets to download the external corpora.") from exc

    rng = random.Random(seed)
    wiki = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        streaming=True,
    )
    selected = []
    seen = set()
    for row in wiki:
        text = clean(row.get("text", ""))
        if len(text) >= 80 and text not in seen:
            seen.add(text)
            selected.append(text)
            if len(selected) >= en_count:
                break
    if len(selected) < en_count:
        raise ValueError(
            f"English replay source yielded {len(selected)} of {en_count} requested records"
        )
    rng.shuffle(selected)
    train_end = en_count * 8 // 10
    val_end = en_count * 9 // 10
    for split, start, end in (
        ("train", 0, train_end),
        ("val", train_end, val_end),
        ("test", val_end, en_count),
    ):
        write_jsonl(
            output / f"en_{split}.jsonl", ({"text": t} for t in selected[start:end])
        )

    ur = load_dataset(
        "large-traversaal/urdu-instruct",
        split="train",
        revision="ef3bd1c37d13702335f57801d459f8c3818152c7",
        streaming=True,
    )
    ur_rows = []
    seen = set()
    for row in ur:
        prompt = clean(row.get("instruction"))
        response = clean(row.get("output"))
        if prompt and response and prompt not in seen:
            seen.add(prompt)
            ur_rows.append((prompt, response))
            if len(ur_rows) >= sft_train + sft_val:
                break
    en = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split="train_sft",
        revision="8049631c405ae6576f93f445c6b8166f76f5505a",
        streaming=True,
    )
    en_rows = []
    for row in en:
        msgs = row.get("messages") or []
        prompt = next(
            (clean(m.get("content")) for m in msgs if m.get("role") == "user"), ""
        )
        response = next(
            (clean(m.get("content")) for m in msgs if m.get("role") == "assistant"), ""
        )
        if prompt and response and prompt not in seen:
            seen.add(prompt)
            en_rows.append((prompt, response))
            if len(en_rows) >= sft_train + sft_val:
                break
    if min(len(ur_rows), len(en_rows)) < sft_train + sft_val:
        raise ValueError("Instruction source has fewer usable records than requested")
    for group in (ur_rows, en_rows):
        rng.shuffle(group)
    train_ur, val_ur = sft_train // 2, sft_val // 2
    train = ur_rows[:train_ur] + en_rows[: sft_train - train_ur]
    val = (
        ur_rows[train_ur : train_ur + val_ur]
        + en_rows[sft_train - train_ur : sft_train - train_ur + sft_val - val_ur]
    )
    for split, batch in (("train", train), ("val", val)):
        rng.shuffle(batch)
        write_jsonl(
            output / f"sft_{split}.jsonl",
            ({"prompt": p, "response": r} for p, r in batch),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--ur-train", type=int, default=4000)
    parser.add_argument("--ur-val", type=int, default=100)
    parser.add_argument("--ur-test", type=int, default=100)
    parser.add_argument("--en-count", type=int, default=1000)
    parser.add_argument("--sft-train", type=int, default=4000)
    parser.add_argument("--sft-val", type=int, default=500)
    parser.add_argument(
        "--local-only", action="store_true", help="Prepare only the local Urdu CPT data"
    )
    parser.add_argument(
        "--external-only",
        action="store_true",
        help="Prepare English replay and bilingual SFT only",
    )
    args = parser.parse_args()
    if not args.external_only:
        source = args.source_dir
        if not source.is_dir():
            raise SystemExit(f"Missing Urdu corpus file: {source}")
        sample_urdu(
            source,
            args.output_dir,
            (args.ur_train, args.ur_val, args.ur_test),
            args.seed,
        )
    if not args.local_only:
        external_data(
            args.output_dir, args.seed, args.en_count, args.sft_train, args.sft_val
        )


if __name__ == "__main__":
    main()
