---
base_model: Qwen/Qwen2.5-0.5B
library_name: peft
pipeline_tag: text-generation
language: [ur, en]
license: apache-2.0
tags: [lora, urdu, bilingual, continual-pretraining, sft]
---

# Guftagu: Urdu–English Qwen2.5-0.5B (LoRA, V2)

A LoRA adapter for [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), trained in two stages for bilingual Urdu–English chat.

LLM semester project, NUST, December 2026: Muhammad Hunain Ashraf, Arfa Abdul Nasir, Emaan Afroz Khuram and Eshal Fatima. Code, data and report: https://github.com/emaankhuram/guftagu

1. **Continual pre-training (CPT):** 12.0M tokens (80% Urdu, 20% English Wikipedia replay) over 5,860 updates. The Urdu text came from cleaned news, CC-100 and Urdu Wikipedia.
2. **Supervised fine-tuning (SFT):** 4,800 ChatML examples (Urdu Instruct, UltraChat, translation, summaries and 400 Urdu follow-up turns) over 2,400 updates. Each answer ends with the base model's native `<|endoftext|>` token. The checkpoint with the lowest validation loss was kept.

Both stages train rank-8 LoRA (alpha 16) on all seven attention and feed-forward projections, about 4.4M trainable parameters. Training ran on a single Tesla T4.

## Results

All models answered the same 60 held-out bilingual prompts (QA, summarization and translation; 10 per language and task).

| Model | Judge (1–5) | chrF UR→EN | chrF EN→UR | chrF EN summary | chrF UR summary | Urdu PPL | English PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 1.98 | 6.3 | 5.0 | 27.2 | 51.2 | 14.43 | 11.21 |
| Qwen2.5-0.5B-Instruct | 3.13 | 17.8 | 7.7 | 55.4 | 32.1 | 15.68 | 11.78 |
| First-round adapter (sft80) | 2.70 | 9.4 | 1.0 | 32.7 | 43.8 | 13.97 | 11.15 |
| sft80 + native EOS (eos80) | 2.95 | 14.0 | 7.8 | 55.5 | 61.8 | – | – |
| **This adapter (V2)** | 2.87 | **21.4** | **15.1** | **61.3** | **62.0** | **7.91** | 11.92 |

* **Judge:** task-quality rating from Qwen2.5-3B-Instruct. On translation it proved unreliable: it rated fluent sentences unrelated to the source 5/5 and copies of the English input 4/5. We therefore also report chrF against the reference answers.
* **Perplexity** is on the held-out Urdu and English test splits. CPT cut Urdu perplexity by 43% compared with the first round, while English perplexity rose by about 7% (11.15 → 11.92).

## Limitations

The adapter writes fluent Urdu more often than the earlier ones, but it often gets facts, numbers and meaning wrong. Translation into Urdu is weak, and it sometimes changes the subject of a sentence ("میری بہن کل لاہور جائے گی" → "I will go to Lahore tomorrow"). Do not rely on its answers.

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B"), "emaankhuram/guftagu")
prompt = "<|im_start|>user\nTranslate into English: آج موسم بہت اچھا ہے۔<|im_end|>\n<|im_start|>assistant\n"
ids = tok(prompt, return_tensors="pt")
out = model.generate(**ids, max_new_tokens=80, eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")])
print(tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
```

The project's Gradio demo (`app.py`) adds task presets, streaming, a base-model comparison and a filter against stray non-Urdu or non-Latin scripts.
