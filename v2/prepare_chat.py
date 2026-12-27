"""Build the 4,800-example bilingual instruction set used by eos80 and V2.

Run from anywhere: python v2/prepare_chat.py
Inputs: data/sft_train.jsonl, data/sft_val.jsonl, evaluation/prompts.jsonl, model/tokenizer.json
and v2/urdu-instruct.parquet (from the project's Google Drive folder).
Output: rebuilt/data/sft_train.jsonl, identical to v2/data/sft_train.jsonl in v2-training.zip.
"""
import os, random, json, re
from pathlib import Path

# All paths below are relative to the project root (the folder that contains v2/).
os.chdir(Path(__file__).resolve().parents[1])
import pyarrow.parquet as pq
from tokenizers import Tokenizer

out = Path("rebuilt")
(out / "data").mkdir(exist_ok=True, parents=True)
tok = Tokenizer.from_file("model/tokenizer.json")
rng = random.Random(1337)


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


blocked = {
    norm(x["prompt"])
    for f in ["evaluation/prompts.jsonl", "data/sft_val.jsonl"]
    for x in rows(f)
}


def ur(s):
    return len(re.findall("[ا-ی]", s)) > 3


source = pq.read_table(Path(__file__).with_name("urdu-instruct.parquet")).to_pylist()
rng.shuffle(source)
pool = {
    k: []
    for k in ["qa", "generation", "to_ur", "to_en", "english", "follow", "reasoning"]
}
seen = set(blocked)
answers = set()


def add(k, q, a, h=None):
    q, a = q.strip(), a.strip()
    if (
        norm(q) in seen
        or norm(a) in answers
        or not norm(a)
        or "<|" in q + a
        or "Redirect" in a
    ):
        return
    if len(tok.encode(q + a).ids) > 480:
        return
    seen.add(norm(q))
    answers.add(norm(a))
    pool[k].append(dict(prompt=q, response=a))


for x in source:
    q, a = x["instruction"], x["output"]
    k = x["category"]
    if k in ("qa", "generation") and ur(q) and ur(a) and len(a) > 15:
        add(k, q, a)
    if k == "reasoning" and ur(q) and "Answer:" in a and re.search("[0-9]", a):
        add(k, q, a.replace("Reasoning:", "حل:").replace("Answer:", "جواب:"))
    if k == "translation" and ur(q) != ur(a):
        add("to_ur" if ur(a) else "to_en", q, a)
for x in rows("data/sft_train.jsonl"):
    if not ur(x["prompt"] + x["response"]):
        add("english", x["prompt"], x["response"])
follow = [
    "Urdu mein batayen",
    "اردو میں بتائیں۔",
    "Urdu mein btao",
    "In Urdu please",
    "اردو میں ترجمہ کریں۔",
]
for x in pool["to_ur"][1100:]:
    m = re.search("'([^']+)'[.? ]*$", x["prompt"])
    if m and len(m[1]) > 12 and norm(m[1]) not in blocked:
        pool["follow"].append(
            dict(
                history=[
                    ["user", "Write an example sentence in English."],
                    ["assistant", m[1]],
                ],
                prompt=rng.choice(follow),
                response=x["response"],
            )
        )
print({k: len(v) for k, v in pool.items()})
counts = dict(
    qa=1650,
    generation=450,
    reasoning=200,
    to_ur=900,
    to_en=500,
    english=500,
    follow=400,
)
train = []
for k, n in counts.items():
    assert len(pool[k]) >= n, k
    train.extend(pool[k][:n])
for row in train:
    q = row["prompt"]
    if "history" not in row and "translat" in q.lower() and rng.random() < 0.55:
        m = re.search("'([^']+)'[.? ]*$", q)
        if m and ur(m[1]) != ur(row["response"]):
            new = (
                "Translate into English. "
                if ur(m[1])
                else rng.choice(["اردو میں ترجمہ کریں۔ ", "Translate into Urdu: "])
            ) + m[1]
            if norm(new) not in seen:
                row["prompt"] = new
                seen.add(norm(new))
for en, ur_name in [
    ("Lahore", "لاہور"),
    ("Karachi", "کراچی"),
    ("Multan", "ملتان"),
    ("Quetta", "کوئٹہ"),
    ("Islamabad", "اسلام آباد"),
]:
    for place, site in [
        ("library", "لائبریری"),
        ("market", "بازار"),
        ("museum", "عجائب گھر"),
        ("park", "پارک"),
        ("station", "اسٹیشن"),
    ]:
        for delta in ["earlier", "later"]:
            t = "پہلے" if delta == "earlier" else "دیر سے"
            train.extend(
                [
                    dict(
                        prompt=f"Summarize in one sentence: The {place} in {en} has changed its hours. It now opens an hour {delta}. Closing time is unchanged.",
                        response=f"The {en} {place} opens an hour {delta} and closes at the usual time.",
                    ),
                    dict(
                        prompt=f"ایک جملے میں خلاصہ لکھیں۔ {ur_name} میں {site} کے اوقات بدل گئے ہیں۔ اب کھلنے کا وقت ایک گھنٹہ {t} ہے۔ بند ہونے کا وقت وہی ہے۔",
                        response=f"{ur_name} میں {site} کے کھلنے کا وقت ایک گھنٹہ {t} ہے مگر بند ہونے کا وقت نہیں بدلا۔",
                    ),
                ]
            )
        for cause, reason in [("heavy rain", "تیز بارش"), ("repairs", "مرمت")]:
            train.extend(
                [
                    dict(
                        prompt=f"Summarize briefly. The {place} in {en} closed on Friday because of {cause}. Visitors were asked to return on Sunday. It reopened that morning.",
                        response=f"The {en} {place} reopened Sunday after closing Friday due to {cause}.",
                    ),
                    dict(
                        prompt=f"مختصر خلاصہ لکھیں۔ {ur_name} میں {reason} کی وجہ سے جمعے کو {site} کو بند کر دیا گیا۔ لوگوں کو اتوار کو آنے کو کہا گیا۔ اتوار کی صبح دروازے کھول دیے گئے۔",
                        response=f"{ur_name} میں {reason} کے باعث جمعے کو بند ہونے والے مقام ({site}) کو اتوار کی صبح دوبارہ کھول دیا گیا۔",
                    ),
                ]
            )
assert len(train) == 4800
assert not any(norm(x["prompt"]) in blocked for x in train)
rng.shuffle(train)
(out / "data/sft_train.jsonl").write_text(
    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train),
    encoding="utf-8",
    newline="\n",
)
