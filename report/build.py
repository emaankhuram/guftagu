"""Render the semester report as a six-page Letter PDF."""

import difflib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RUNS = ROOT / "runs"
RESULTS = ROOT / "evaluation" / "results"
CPT = ("cpt70", "cpt80")
SFT = ("direct", "sft70", "sft80")
MODELS = ("base", "instruct", *CPT, *SFT)
LABELS = dict(zip(MODELS, ("Base", "Official Instruct", *CPT, *SFT)))
LABELS.update(eos80="eos80", v2="V2 (final)", v2cpt="V2 CPT")
FINAL = (*MODELS, "eos80", "v2")
AUTHORS = (
    ("Muhammad Hunain Ashraf", "463395"),
    ("Arfa Abdul Nasir", "456634"),
    ("Emaan Afroz Khuram", "481852"),
    ("Eshal Fatima", "474658"),
)
WIDTH, HEIGHT = 612, 792
LEFT, RIGHT = 90, 577
SANS = ["Noto Sans", "DejaVu Sans"]
SERIF = ["Liberation Serif", "DejaVu Serif"]
TITLE = ["Noto Serif", *SERIF]
COLORS = ("#365f91", "#aa4e29", "#376f55")
MEASURE = RendererAgg(WIDTH, HEIGHT, 72)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Page:
    def __init__(self, title=None):
        self.fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
        for inset in (24.25, 25.25):
            self.rectangle(inset, inset, WIDTH - 2 * inset, HEIGHT - 2 * inset,
                           edgecolor="black", facecolor="none", linewidth=0.5)
        self.y = 86
        if title:
            self.text(LEFT, self.y, title, 14, weight="bold")
            self.y += 29

    def rectangle(self, x, top, width, height, **style):
        self.fig.add_artist(Rectangle((x / WIDTH, 1 - (top + height) / HEIGHT),
                                      width / WIDTH, height / HEIGHT,
                                      transform=self.fig.transFigure, **style))

    def line(self, x1, y1, x2, y2, color="black"):
        self.fig.add_artist(Line2D((x1 / WIDTH, x2 / WIDTH),
                                  (1 - y1 / HEIGHT, 1 - y2 / HEIGHT),
                                  color=color, linewidth=0.5,
                                  transform=self.fig.transFigure))

    def text(self, x, y, value, size=11, family=SANS, weight="normal", **style):
        artist = self.fig.text(x / WIDTH, 1 - y / HEIGHT, str(value),
                               fontproperties=FontProperties(family=family, size=size, weight=weight),
                               va="baseline", **style)
        artist.set_parse_math(False)

    def heading(self, title):
        self.text(LEFT, self.y, title, weight="bold")
        self.y += 24

    def paragraph(self, value, size=11):
        font = FontProperties(family=SANS, size=size)
        line = ""
        for word in value.split():
            candidate = f"{line} {word}" if line else word
            width, _, _ = MEASURE.get_text_width_height_descent(candidate, font, False)
            if width > RIGHT - LEFT - 14:
                self.text(LEFT, self.y, line, size)
                self.y += size * 1.56
                line = word
            else:
                line = candidate
        self.text(LEFT, self.y, line, size)
        self.y += size * 1.56 + 8

    def table(self, headers, records, widths, row_height=24):
        top = self.y - 14
        bottom = top + (len(records) + 1) * row_height
        self.rectangle(LEFT, top, sum(widths), row_height, linewidth=0, facecolor="#e6ebf3")
        for row, values in enumerate([headers, *records]):
            y = top + row * row_height
            self.line(LEFT, y, LEFT + sum(widths), y, "#929292")
            x = LEFT
            for width, value in zip(widths, values, strict=True):
                self.text(x + 5, y + 15, value, size=10, weight="bold" if row == 0 else "normal")
                x += width
        self.line(LEFT, bottom, LEFT + sum(widths), bottom, "#929292")
        x = LEFT
        for width in (*widths, 0):
            self.line(x, top, x, bottom, "#929292")
            x += width
        self.y = bottom + 23

    def save(self, pdf):
        if self.y > 752:
            raise ValueError(f"Report content exceeds the page at y={self.y:.1f}")
        pdf.savefig(self.fig)
        plt.close(self.fig)


def cover(pdf):
    page = Page()
    seal = page.fig.add_axes([210 / WIDTH, 504.05 / HEIGHT, 192 / WIDTH, 192 / HEIGHT])
    seal.imshow(plt.imread(REPORT / "nust-seal.png"), interpolation="none")
    seal.set_axis_off()
    page.text(306, 340, "Large Language Model", 24, TITLE, "bold", color="#365f91", ha="center")
    for y in (370.15, 396.25, 422.45, 448.55, 474.75):
        page.line(136.9, y, 475.2, y)
    for x in (136.9, 374.8, 475.2):
        page.line(x, 370.15, x, 474.75)
    for row, (name, identifier) in enumerate(AUTHORS):
        y = 381.5 + row * 26.15
        page.text(142.35, y, name, 12, SERIF, "bold")
        page.text(380.3, y, identifier, 12, SERIF)
    page.text(306, 497, "Semester Group Project", 13, SERIF, "bold", color="#4f81bd", ha="center")
    page.text(306, 512, "Building a bilingual Urdu-English compact language model",
              11, SERIF, "bold", ha="center")
    page.text(306, 527, "Continual pre-training and instruction tuning", 11, SERIF, ha="center")
    page.text(306, 548, "Report date: December 26, 2026", 11, SERIF, ha="center")
    page.save(pdf)


def count_lines(path):
    with path.open("rb") as stream:
        return f"{sum(1 for line in stream if line.strip()):,}"


def echo_rate(name):
    """Share of answers that mostly copy the prompt (longest shared span >= 60% of the answer)."""
    rows = read_jsonl(RESULTS / f"{name}.jsonl")
    hits = 0
    for row in rows:
        answer = row["response"].strip()
        match = difflib.SequenceMatcher(None, row["prompt"], answer, autojunk=False).find_longest_match(
            0, len(row["prompt"]), 0, len(answer))
        hits += bool(answer) and match.size >= 25 and match.size >= 0.6 * len(answer)
    return 100 * hits / len(rows)


def data_page(pdf):
    page = Page("Adapting Qwen2.5-0.5B for Urdu and English")
    page.heading("1. Experimental design")
    page.paragraph(
        "Round 1 compared two Urdu shares in continual pre-training (CPT), 70% and 80% of input "
        "tokens, with English replay as the rest. We then ran supervised fine-tuning (SFT) from the "
        "untouched base and from each CPT checkpoint, with the same examples in the same order. "
        "Round 2 (V2) kept the 80% mixture and scaled CPT from 256 thousand to 12 million tokens. "
        "Baselines were Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct."
    )
    page.heading("2. Data preparation")
    data = ROOT / "data"
    corpus = read_json(ROOT / "v2" / "corpus.json")
    records = [
        ("Assignment 1 Urdu source", "1,247,487", "12,746", "12,650"),
        ("Round 1 Urdu sample", *(count_lines(data / f"ur_{s}.jsonl") for s in ("train", "val", "test"))),
        ("V2 Urdu sample", f"{corpus['selected_documents']:,}", "same", "same"),
        ("English Wikipedia replay", *(count_lines(data / f"en_{s}.jsonl") for s in ("train", "val", "test"))),
        ("Round 1 bilingual SFT", count_lines(data / "sft_train.jsonl"), count_lines(data / "sft_val.jsonl"), "-"),
        ("Extended SFT (eos80, V2)", "4,800", count_lines(data / "sft_val.jsonl"), "-"),
    ]
    page.table(("Dataset (documents or examples)", "Train", "Validation", "Test"), records,
               (210, 90, 97, 90), row_height=22)
    page.paragraph(
        "The Assignment 1 audit found no exact duplicates within or across partitions. We removed "
        "HTML tags and control characters, applied NFKC and standardized whitespace. Held-out "
        "documents were reserved first and exact matches excluded from training. English replay "
        "used 1,000 Wikipedia articles split 80/10/10. Round 1 SFT paired 1,000 Urdu Instruct and "
        "1,000 UltraChat examples. The extended set adds translations, summaries and 400 Urdu "
        "follow-up turns.", size=10,
    )
    page.paragraph(
        f"V2 drew {corpus['selected_documents']:,} further documents ({corpus['token_count'] / 1e6:.1f}M tokens) "
        "from the Assignment 1 training partition only, with a seeded reservoir sample over "
        f"{corpus['source_documents_scanned']:,} records and exact exclusion of every held-out text.",
        size=10,
    )
    page.heading("3. Run settings")
    page.paragraph(
        "Round 1 trained LoRA on the query and value projections (rank 8, alpha 16, 540,672 "
        "parameters) for 250 updates of batch 2 per stage. V2 trained rank-8 LoRA on all seven "
        "attention and feed-forward projections (4,399,104 parameters): 5,860 CPT updates of "
        "batch 4, then 2,400 SFT updates of batch 2 ending each answer with the native "
        "<|endoftext|> token, keeping the lowest validation loss. All runs used 512-token "
        "sequences, AdamW at 0.0001, clipping at 1.0, seed 1337 and a Kaggle Tesla T4 in FP16.",
        size=10,
    )
    page.save(pdf)


def training_page(pdf, histories, runs):
    page = Page("4. Training and validation loss")
    page.paragraph(
        "CPT packed 512-token sequences with an EOS token after each document and predicted the "
        "next token. SFT used ChatML, masked the user prompt and scored the assistant answer "
        "and end token. Each SFT run started with a fresh optimizer.", size=10,
    )
    starts = dict(cpt70="Base", cpt80="Base", direct="Base", sft70="cpt70", sft80="cpt80",
                  v2cpt="Base", v2="V2 CPT")
    records = [
        (LABELS[name], starts[name], f"{histories[name][-1]['step']:,}",
         f"{runs[name]['input_tokens']:,}", f"{runs[name]['supervised_tokens']:,}")
        for name in (*CPT, *SFT, "v2cpt", "v2")
    ]
    page.table(("Run", "Start", "Updates", "Input tokens", "Scored tokens"), records,
               (86, 99, 78, 112, 112), row_height=21)
    plots = (
        (("cpt70", "cpt80", "v2cpt"), "Continual pre-training", "Tokens seen (millions, log scale)"),
        (("direct", "sft80", "v2"), "Supervised fine-tuning", "Optimizer update (log scale)"),
    )
    for names, title, xlabel in plots:
        top = page.y + 6
        ax = page.fig.add_axes([126 / WIDTH, 1 - (top + 112) / HEIGHT, 439 / WIDTH, 112 / HEIGHT])
        for name, color, marker in zip(names, COLORS, ("o", "s", "^")):
            history = histories[name]
            scale = runs[name]["input_tokens"] / history[-1]["step"] / 1e6 if "Tokens" in xlabel else 1
            validation = [row for row in history if "val_loss" in row]
            ax.plot([row["step"] * scale for row in history], [row["loss"] for row in history],
                    linewidth=0.5, color=color, alpha=0.18)
            ax.plot([row["step"] * scale for row in validation], [row["val_loss"] for row in validation],
                    linewidth=1.3, marker=marker, markersize=2.3, color=color, label=LABELS[name])
        ax.set_xscale("log")
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Token loss", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        page.y += 166
    page.paragraph(
        "Faint lines show batch loss; solid lines show token-weighted validation loss. V2 CPT kept "
        "improving through 12M tokens, which the 0.26M-token round 1 runs never approached. The CPT "
        "validation mixtures differ by run, so Section 5 compares the same per-language documents.",
        size=10,
    )
    page.save(pdf)


def perplexity_page(pdf, metrics):
    page = Page("5. Held-out perplexity by language")
    page.paragraph(
        "We scored the first 512 tokens of 100 held-out documents per language and split, weighted "
        "next-token loss by scored positions and exponentiated the mean. Lower is better.", size=10,
    )

    def ppl(name, language, split):
        value = metrics[name]["perplexity"].get(language, {}).get(split)
        return value["perplexity"] if value else None

    columns = [("ur", "validation"), ("ur", "test"), ("en", "validation"), ("en", "test")]
    names = (*MODELS, "v2cpt", "v2")
    page.table(
        ("Model", "Urdu val", "Urdu test", "English val", "English test"),
        [(LABELS[name], *(f"{v:.2f}" if (v := ppl(name, *key)) else "-" for key in columns)) for name in names],
        (119, 92, 92, 92, 92), row_height=22,
    )
    page.heading("Q1. Does more Urdu data help Urdu at the expense of English?")
    ur_val, ur_test, en_val, en_test = (100 * (ppl("cpt80", *k) / ppl("cpt70", *k) - 1) for k in columns)
    ceiling = ppl("base", "en", "validation") * 1.05
    v2_ur = 100 * (1 - ppl("v2cpt", "ur", "validation") / ppl("base", "ur", "validation"))
    v2_en = 100 * (ppl("v2cpt", "en", "validation") / ppl("base", "en", "validation") - 1)
    page.paragraph(
        f"Yes, in both directions. Moving from 70% to 80% Urdu lowered Urdu perplexity {abs(ur_val):.2f}% "
        f"(validation) and {abs(ur_test):.2f}% (test), while English rose {en_val:.2f}% and {en_test:.2f}%. "
        f"Scaling the Urdu tokens had a far larger effect: V2 CPT cut Urdu validation perplexity "
        f"{v2_ur:.0f}% below the base ({ppl('base', 'ur', 'validation'):.2f} to {ppl('v2cpt', 'ur', 'validation'):.2f}), "
        f"and English validation perplexity rose {v2_en:.1f}% to {ppl('v2cpt', 'en', 'validation'):.2f}."
    )
    page.paragraph(
        f"That V2 CPT value is just above our 5% forgetting ceiling ({ceiling:.2f}); round 1 stayed "
        f"inside it. After SFT, V2 English test perplexity was {ppl('v2', 'en', 'test'):.2f} against "
        f"{ppl('base', 'en', 'test'):.2f} for the base, while Urdu test perplexity stayed at "
        f"{ppl('v2', 'ur', 'test'):.2f}, 45% below the base. The trade-off is real but small: a larger "
        "English replay share or mixed-in English SFT data are the obvious levers."
    )
    page.heading("Demo checkpoint")
    page.paragraph(
        "The Gradio demo and the Hugging Face upload use V2, the instruction-tuned adapter with the "
        "lowest Urdu perplexity and the best reference-based scores in Section 6. The demo can switch to "
        "sft80 or eos80 and show the untouched base model side by side."
    )
    page.save(pdf)


def instruction_page(pdf, metrics):
    page = Page("6. Bilingual instruction following")
    page.paragraph(
        "Each checkpoint answered the same 60 held-out prompts (10 per task and target language for "
        "QA, summarization and translation), decoded greedily up to 160 tokens. Qwen2.5-3B-Instruct "
        "rated one anonymous answer against its reference; we took the most probable digit from 1 to 5.",
        size=10,
    )

    def score(name, criterion, group="all"):
        return metrics[name]["judge"]["groups"][group][criterion]

    page.table(("Model", "Task quality", "Language", "Clarity", "Urdu", "English"),
               [(LABELS[name], *(f"{score(name, key):.2f}" for key in ("task_quality", "language_match", "clarity")),
                 *(f"{score(name, 'task_quality', g):.2f}" for g in ("ur", "en"))) for name in FINAL],
               (119, 84, 74, 62, 74, 74), row_height=20)
    page.heading("Reference-based scores (chrF, higher is better) and prompt echo")
    keys = ("ur_to_en", "en_to_ur", "summary_en", "summary_ur")
    page.table(("Model", "UR to EN", "EN to UR", "EN summary", "UR summary", "Echo"),
               [(LABELS[name], *(f"{metrics[name]['chrf'][k]:.1f}" for k in keys), f"{echo_rate(name):.0f}%")
                for name in FINAL], (119, 72, 72, 84, 84, 56), row_height=20)
    gain = score("sft80", "task_quality") - score("direct", "task_quality")
    page.paragraph(
        f"Q2. CPT then SFT beat direct SFT: sft80 gained {gain:.2f} judge points over direct SFT under "
        "the same SFT budget and scored higher chrF on Urdu-to-English and English summaries. V2 led every chrF column, "
        "including both translation directions where copying the prompt cannot help, and doubled "
        "the Instruct model's EN-to-UR score. On the judge, eos80 (2.95) and V2 (2.87) were "
        "statistically tied and below Instruct (3.13).", size=10,
    )
    page.save(pdf)


def failure_page(pdf):
    page = Page("7. Failure cases and limits")
    responses = {row["id"]: row for row in read_jsonl(RESULTS / "v2.jsonl")}

    def quality(prompt_id):
        return responses[prompt_id]["judge"]["scores"]["candidate"]["task_quality"]

    page.heading("The judge rewards copying and fluent errors")
    page.paragraph(
        f"V2 answered 65% of QA prompts by repeating part of the question, and the judge still gave "
        f"ur-qa-04 (twelve pencils shared by three children) {quality('ur-qa-04')}/5 for restating it "
        f"without the answer. On en-translation-01, V2 wrote \"The farmer said that he should leave the "
        f"field to grow vegetables.\" for a request to buy a dozen eggs, rated {quality('en-translation-01')}/5. "
        "eos80 received 5/5 on six of ten Urdu-to-English prompts with fluent sentences that did not translate the source. We "
        "therefore report chrF and echo rates beside the judge and treat judge gaps below 0.3 as ties.",
        size=10,
    )
    page.heading("Model errors")
    page.paragraph(
        "Meaning drift in translation: V2 rendered a sentence about the speaker's sister travelling to "
        "Lahore as \"I will go to Lahore tomorrow\", changing the subject. Arithmetic: it said four "
        f"250 ml cups hold \"1000 liters\" (en-qa-04, {quality('en-qa-04')}/5). Code-switching and "
        "hallucination: open Urdu questions produce fluent but often factually empty sentences, and "
        "English-to-Urdu translation remains weak (chrF 15). Round 1 adapters also appended Chinese, "
        "Polish or code fragments; native EOS removed most of them, and the demo blocks tokens outside "
        "Latin and Urdu script.", size=10,
    )
    page.heading("Scope and reproduction")
    page.paragraph(
        "Each configuration ran once with one seed; 60 prompts give wide intervals (V2 versus eos80 "
        "paired bootstrap 95% interval -0.52 to +0.35). The judge shares the Qwen family with the "
        "candidates. A human audit and a larger English-to-Urdu translation set are the next steps.",
        size=10,
    )
    page.paragraph(
        "Code: github.com/emaankhuram/guftagu. Weights: huggingface.co/emaankhuram/guftagu. "
        "Data too large for the repository (the exact V2 bundle v2-training.zip, the Urdu Instruct "
        "source and the cleaned corpus): drive.google.com/drive/folders/1RhOSzTgU8FrztEcfBTJr2LYkACZHsDee. "
        "Kaggle.ipynb reproduces the experiments and v2/Kaggle-V2.ipynb reproduces V2; v2/prepare_v2_corpus.py "
        "builds its Urdu corpus and v2/prepare_chat.py rebuilds the 4,800 SFT examples byte for byte. eos80 "
        "fine-tuned the cpt80 adapter on those 4,800 examples for 2,400 updates with the native end token "
        "(runs/eos80 holds its notebook, settings and logs). runs/ holds the loss logs and "
        "evaluation/results/ every answer and score.", size=10,
    )
    page.heading("Data sources")
    page.paragraph(
        "Assignment 1 Urdu corpus (news, CC-100, Urdu Wikipedia). Hugging Face datasets "
        "wikimedia/wikipedia (20231101.en), large-traversaal/urdu-instruct and "
        "HuggingFaceH4/ultrachat_200k, with pinned revisions.", size=10,
    )
    page.save(pdf)


def main():
    available = {font.name for font in fontManager.ttflist}
    for families in (SANS, SERIF, TITLE):
        families[:] = [family for family in families if family in available]
    matplotlib.rcParams.update({"font.family": SANS, "pdf.fonttype": 42})
    metrics = {name: read_json(RESULTS / f"{name}_metrics.json") for name in FINAL}
    metrics["v2cpt"] = {"perplexity": {lang: {"validation": value} for lang, value in
                                       read_json(ROOT / "v2" / "cpt-validation.json").items()}}
    folders = {**{name: RUNS / name for name in (*CPT, *SFT)},
               "v2cpt": RUNS / "v2" / "cpt", "v2": RUNS / "v2" / "sft"}
    histories = {name: read_jsonl(path / "metrics.jsonl") for name, path in folders.items()}
    runs = {name: read_json(path / "training_summary.json") for name, path in folders.items()}
    with PdfPages(REPORT / "technical-report.pdf",
                  metadata={"Title": "Building a bilingual Urdu-English compact language model",
                            "Author": ", ".join(name for name, _ in AUTHORS)}) as pdf:
        cover(pdf)
        data_page(pdf)
        training_page(pdf, histories, runs)
        perplexity_page(pdf, metrics)
        instruction_page(pdf, metrics)
        failure_page(pdf)
    print(REPORT / "technical-report.pdf")


if __name__ == "__main__":
    main()
