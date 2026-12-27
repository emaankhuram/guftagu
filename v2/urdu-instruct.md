---
dataset_info:
  features:
  - name: instruction
    dtype: string
  - name: output
    dtype: string
  - name: category
    dtype: string
  splits:
  - name: train
    num_bytes: 14710506
    num_examples: 51686
  - name: test
    num_bytes: 282808
    num_examples: 1084
  download_size: 7595432
  dataset_size: 14993314
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: test
    path: data/test-*
license: cc-by-sa-4.0
---

# Urdu-Instruct Dataset

### Dataset Summary

The **Urdu-Instruct** dataset is a high-quality multilingual synthetic corpus containing **51,686 training** and **1,084 test** examples. It was generated using **GPT-4o** under a **modified self-instruction framework** to improve instruction-following, reasoning, and bilingual understanding in Urdu.
This dataset is part of the **Alif-1.0-8B-Instruct** project and was created by the **Traversaal.AI Research Team**. It supports seven essential Urdu-language tasks: Generation, Reasoning, Ethics, Question Answering, Translation, Classification, and Sentiment Analysis.



### Dataset Structure
| Split | # Examples |
|:------|:-----------:|
| Train | 51,686 |
| Test  | 1,084 |

| Column | Type | Description |
|:--------|:------|:-------------|
| `instruction` | string | Input instruction or prompt provided to the model |
| `output` | string | Model-generated response |
| `category` | string | Task category (one of seven Urdu NLP types) |

| Category | # Examples |
|:----------|:-----------:|
| Generation | 5,907 |
| Ethics | 9,002 |
| QA | 8,177 |
| Reasoning | 9,590 |
| Translation | 10,001 |
| Classification | 4,662 |
| Sentiment Analysis | 4,347 |

### Dataset Creation

The dataset was produced through a **modified self-instruct pipeline**, where unique seed prompts and multilingual task pools were used to generate Urdu-English examples. This ensures both **cultural nuance** and **chain-of-thought reasoning** alignment, enabling better low-resource model adaptation.
A complementary Urdu evaluation set (~150 examples per task) was developed for downstream benchmarking.

### Example Usage

```python
from datasets import load_dataset

dataset = load_dataset("large-traversaal/urdu-instruct")

print(dataset["train"][0])
```
```bash
{
  "instruction": "صبح کی سیر کے فوائد پر مضمون لکھیں۔",
  "output": "صبح کی سیر انسان کی صحت کے لئے بہت فائدہ مند ہے۔ یہ موٹاپا کم کرتی ہے، دماغ کو تروتازہ کرتی ہے، اور دل کی بیماریوں کے خطرے کو کم کرتی ہے۔ صبح کے تازہ ہوا میں سانس لینے سے انسان کا موڈ بھی خوشگوار رہتا ہے۔",
  "category": "generation"
}
```
### Citation
```bash
@article{ShafiqueAlif2025,
  title        = {Alif: Advancing Urdu Large Language Models via Multilingual Synthetic Data Distillation},
  author       = {Muhammad Ali Shafique and Kanwal Mehreen and Muhammad Arham and Maaz Amjad and Sabur Butt and Hamza Farooq},
  journal      = {arXiv preprint arXiv:2510.09051},
  year         = {2025},
  url          = {https://arxiv.org/abs/2510.09051}
}
```