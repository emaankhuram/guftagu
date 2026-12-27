# Guftagu: bilingual Urdu–English Qwen2.5-0.5B

LLM semester project, NUST, December 2026: Muhammad Hunain Ashraf, Arfa Abdul Nasir, Emaan Afroz Khuram and Eshal Fatima.

We adapted the base model [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) into an Urdu–English instruction-following assistant in two stages: LoRA continual pre-training (CPT) on Urdu text with an English replay buffer, then supervised fine-tuning (SFT) on bilingual ChatML conversations. Small controlled experiments answered the two research questions; the final model (V2) applies the best setting at a larger scale.

| Deliverable | Where |
|---|---|
| Code repository | https://github.com/emaankhuram/guftagu |
| Model weights (LoRA adapter) | https://huggingface.co/emaankhuram/guftagu |
| Data too large for the repository | [Google Drive folder](https://drive.google.com/drive/folders/1RhOSzTgU8FrztEcfBTJr2LYkACZHsDee) |
| Technical report (6 pages) | [report/technical-report.pdf](report/technical-report.pdf) |
| Live demo | `python app.py` (Gradio) |
| Presentation | [presentation/](presentation/) |

## Results

All models answered the same 60 held-out bilingual prompts (QA, summarization and translation; 10 per language and task). chrF compares each answer with the reference answer (0–100, higher is better). Perplexity is on the held-out test splits (lower is better).

| Model | Judge (1–5) | chrF UR→EN | chrF EN→UR | chrF EN summary | chrF UR summary | Urdu PPL | English PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 1.98 | 6.3 | 5.0 | 27.2 | 51.2 | 14.43 | 11.21 |
| Qwen2.5-0.5B-Instruct | **3.13** | 17.8 | 7.7 | 55.4 | 32.1 | 15.68 | 11.78 |
| sft80 (experiment) | 2.70 | 9.4 | 1.0 | 32.7 | 43.8 | 13.97 | 11.15 |
| eos80 (experiment) | 2.95 | 14.0 | 7.8 | 55.5 | 61.8 | – | – |
| **V2 (final)** | 2.87 | **21.4** | **15.1** | **61.3** | **62.0** | **7.91** | 11.92 |

The LLM judge (Qwen2.5-3B-Instruct) proved unreliable on translation: it gave 5/5 to fluent sentences unrelated to the source and 4/5 to answers that only copied the input, so we report chrF beside it. Judged on its own, V2 was not better than eos80 (paired bootstrap 95% interval −0.52 to +0.35). The report answers both research questions and analyses failure cases.

## Demo

Python 3.12. The first launch downloads the base model, and the V2 adapter from Hugging Face if `model/` has no weights. Open the local URL that Gradio prints.

```sh
python -m pip install -r requirements.txt
python app.py                                   # V2, with sft80 and eos80 in the picker
python app.py --checkpoint adapters/eos80       # one adapter only
```

The app streams replies, has task presets (chat, translation both ways, summaries in each language) that use the prompt wording from training, and can show the untouched base model side by side. By default it blocks tokens outside Latin and Urdu script and applies a repetition penalty of 1.1; both can be changed under *Generation settings*.

## Repository layout

| Path | Contents |
|---|---|
| `prepare.py` | Stage 1: cleaning, normalisation, deduplication and splits for the experiments |
| `train.py` | CPT and SFT with transformers and peft (LoRA); used for every experiment |
| `evaluate.py`, `evaluation/` | Perplexity, LLM-as-a-judge (`judge.py`), chrF (`chrf.py`), the 60 prompts and every model's answers and scores |
| `Kaggle.ipynb` | Runs all experiments (Q1: 70% vs 80% Urdu; Q2: CPT→SFT vs direct SFT) |
| `data/` | Exact splits used by the experiments (4,000 Urdu documents, 2,000 SFT examples) |
| `v2/` | Final model: `train.py`, `Kaggle-V2.ipynb`, `prepare_v2_corpus.py` (Urdu CPT corpus), `prepare_chat.py` (4,800 SFT examples), manifest and checks |
| `runs/` | Settings and loss logs for every run, including `runs/eos80/` and `runs/v2/` |
| `model/` | Final V2 adapter and model card (same as on Hugging Face) |
| `adapters/` | sft80 and eos80 adapters for comparison in the demo |
| `report/` | Technical report and `build.py`, which rebuilds it from `runs/` and `evaluation/results/` |

## Reproduce

All training ran on a Kaggle Tesla T4 with seed 1337 and 512-token sequences.

**Data.** `data/` holds the exact experiment splits. To rebuild them, download `urdu-source.zip` (the cleaned Assignment 1 corpus; link in the [Drive folder](https://drive.google.com/drive/folders/1RhOSzTgU8FrztEcfBTJr2LYkACZHsDee)), extract it into the project root and run:

```sh
python prepare.py --source-dir urdu_bpe --en-count 1000 --sft-train 2000 --sft-val 200
```

The Urdu text comes from news, CC-100 and Urdu Wikipedia. English replay comes from [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia); instruction data from [Urdu Instruct](https://huggingface.co/datasets/large-traversaal/urdu-instruct) and [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). The preparation script pins all three dataset revisions.

**Experiments (Q1, Q2).** Upload this repository as a private Kaggle dataset, import `Kaggle.ipynb`, enable Internet, select a GPU and run all cells.

**eos80.** `runs/eos80/Kaggle-EOS.ipynb` instruction-tunes the experiment's 80% Urdu CPT adapter (`runs/cpt80/`) on the 4,800-example set for 2,400 updates, ending each answer with the native `<|endoftext|>` token (`train.py sft80 --native-eos --best --steps 2400 --batch 2`). `runs/eos80/` holds its settings, loss log and end-token checks.

**Final model (V2).** The V2 data is too large for this repository. Download `v2-training.zip` (link and SHA-256 in the [Drive folder](https://drive.google.com/drive/folders/1RhOSzTgU8FrztEcfBTJr2LYkACZHsDee)), attach it to `v2/Kaggle-V2.ipynb` on Kaggle and run all cells; the notebook checks every file against `v2-manifest.json`. The bundle contains the 14,437-document Urdu CPT corpus (built by `v2/prepare_v2_corpus.py` from `urdu_bpe/train-001.txt`) and the 4,800 instruction examples. To rebuild those examples, put `urdu-instruct.parquet` from the Drive folder in `v2/` and run `python v2/prepare_chat.py`; its output is byte-identical to the file in the bundle.

**Scores and report.** `python evaluate.py --checkpoint <adapter> --name <name>`, then `python evaluation/judge.py` and `python evaluation/chrf.py`. `python report/build.py` rebuilds the PDF.
