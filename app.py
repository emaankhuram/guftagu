"""Guftagu: a local Urdu and English chat demo for the Qwen2.5-0.5B LoRA adapters.

    python app.py                       # V2 adapter in model/, plus adapters/* in the picker
    python app.py --checkpoint DIR      # a single adapter directory
    python app.py --adapter v2=model --adapter eos80=adapters/eos80

With several --adapter options the interface offers a model picker, so the
ablation checkpoints can be compared live against each other and the base model.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import unicodedata
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList, TextIteratorStreamer

from train import load_model

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------- prompt helpers
TASKS = {
    "Chat": "{}",
    "Translate → Urdu": "Translate this sentence into Urdu: '{}'",
    "Translate → English": "اس اردو جملے کا انگریزی میں ترجمہ کریں: '{}'",
    "Summarize (English)": "Summarize in one sentence: {}",
    "Summarize (Urdu)": "ایک جملے میں خلاصہ لکھیں۔ {}",
}

# Follow-ups such as "urdu mein btayen" after an English answer: the model was
# trained on these turns, but a 0.5B model drifts off topic, so the previous answer
# is restated as an explicit translation request.
FOLLOW_UP = {
    "Translate this sentence into Urdu: '{}'": re.compile(
        r"(?:urdu (?:mein|me|main) (?:btayen|batayen|batao|btao|batain|batayein|likhen|likho)|"
        r"(?:say it |answer )?in urdu(?: please)?|اردو میں(?: بتائیں| لکھیں| ترجمہ کریں)?)[.!۔؟? ]*",
        re.I,
    ),
    "اس اردو جملے کا انگریزی میں ترجمہ کریں: '{}'": re.compile(
        r"(?:english (?:mein|me|main) (?:btayen|batayen|batao|btao|batain)|(?:say it |answer )?in english(?: please)?|"
        r"انگریزی میں(?: بتائیں| لکھیں| ترجمہ کریں)?)[.!۔؟? ]*",
        re.I,
    ),
}


def text_of(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def build_prompt(message: str, history: list[dict], task: str) -> str:
    turns = [(t["role"], text_of(t["content"])) for t in history
             if t.get("role") in ("user", "assistant") and text_of(t["content"])]
    message = message.strip()
    if task != "Chat":
        message, turns = TASKS[task].format(message), []
    elif turns and turns[-1][0] == "assistant":
        for template, pattern in FOLLOW_UP.items():
            if pattern.fullmatch(message):
                message, turns = template.format(turns[-1][1]), []
                break
    turns = turns[-6:] + [("user", message)]
    return "".join(f"<|im_start|>{r}\n{s}<|im_end|>\n" for r, s in turns) + "<|im_start|>assistant\n"


# ------------------------------------------------------------- decoding helpers
ALLOWED_RANGES = (
    (0x0000, 0x007F),  # ASCII
    (0x00A0, 0x00BF),  # Latin-1 punctuation and symbols
    (0x00D7, 0x00D7), (0x00F7, 0x00F7),
    (0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),  # Arabic script (Urdu)
    (0xFB50, 0xFDFF), (0xFE70, 0xFEFF),  # Arabic presentation forms
    (0x2000, 0x206F),  # General punctuation
    (0x20A0, 0x20CF),  # Currency
    (0x2190, 0x22FF),  # Arrows and mathematical operators
    (0xFFFD, 0xFFFD),  # Partial UTF-8 byte tokens, needed to spell rarer Urdu letters
)


def _allowed(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in ALLOWED_RANGES) or unicodedata.category(ch).startswith("Z")


class ScriptGuard(LogitsProcessor):
    """Forbid tokens containing characters outside Latin, Urdu and punctuation.

    The 0.5B adapters sometimes end an answer with fragments in Chinese, Polish,
    Cyrillic or Japanese. Neither language in this demo uses those scripts.
    """

    def __init__(self, tokenizer):
        banned = []
        for token, index in tokenizer.get_vocab().items():
            text = tokenizer.convert_tokens_to_string([token])
            if text and not all(_allowed(c) for c in text):
                banned.append(index)
        self.banned = torch.tensor(banned, dtype=torch.long)

    def __call__(self, input_ids, scores):
        scores[:, self.banned.to(scores.device)] = -float("inf")
        return scores


GARBAGE = re.compile(r"(?:\n?<\|im_(?:start|end)\|>|\n(?:user|assistant)\n|(?<=\.),[a-zA-Z]).*", re.S)


# A word glued to the final full stop ("on time.forgettable") is a sign the model
# missed its end token and started a new, unrelated sequence.
GLUED_TAIL = re.compile(r"(?<=[.!?۔؟])[^\s\d.!?۔؟\"')\]]\S*\s*$")


# A lone lowercase code word after the last sentence ("It's red. endwhile").
LONE_TAIL = re.compile(r"(?<=[.!?۔؟])\s+[a-z_]{3,}$")


def tidy(text: str, message: str) -> str:
    text = GARBAGE.sub("", text).strip()
    text = GLUED_TAIL.sub("", text).strip()
    text = LONE_TAIL.sub("", text).strip()
    if text.startswith(message.strip()):
        text = text[len(message.strip()):].strip()
    return text


_GUARDS: dict[int, ScriptGuard] = {}


@torch.inference_mode()
def answer(model, tokenizer, device, message, history, limit, penalty=1.1, temperature=0, guard=True,
           task="Chat"):
    """Non-streaming reply, used by the notebooks and experiments/test_chat.py."""
    prompt = build_prompt(message, history, task)
    tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    tokens = {k: v[:, -2048:] for k, v in tokens.items()}
    processors = []
    if guard:
        processors.append(_GUARDS.setdefault(id(tokenizer), ScriptGuard(tokenizer)))
    stop = [tokenizer.eos_token_id, *tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|im_start|>"])]
    sampling = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature else dict(do_sample=False)
    out = model.generate(**tokens, max_new_tokens=int(limit), repetition_penalty=penalty, no_repeat_ngram_size=6,
                         eos_token_id=stop, pad_token_id=tokenizer.eos_token_id,
                         logits_processor=LogitsProcessorList(processors), **sampling)
    text = tokenizer.decode(out[0, tokens["input_ids"].shape[1]:], skip_special_tokens=True)
    return tidy(text, message) or "The model returned no usable answer. Try rephrasing your question."


class Engine:
    def __init__(self, adapters: dict[str, Path], device: str):
        self.device = device
        names = list(adapters)
        self.model, self.tok = load_model(adapters[names[0]], device)
        # PeftModel names the first adapter "default"; register the rest by name.
        for name in names[1:]:
            self.model.load_adapter(str(adapters[name]), adapter_name=name)
        self.names = {name: ("default" if i == 0 else name) for i, name in enumerate(names)}
        self.model.eval()
        self.guard = ScriptGuard(self.tok)
        self.stop = [self.tok.eos_token_id, *self.tok.convert_tokens_to_ids(["<|im_end|>", "<|im_start|>"])]
        self.lock = threading.Lock()

    def stream(self, prompt: str, adapter: str | None, limit: int, temperature: float,
               penalty: float, guard: bool):
        """Yield the growing reply. adapter=None runs the untouched base model."""
        inputs = self.tok(prompt, add_special_tokens=False, return_tensors="pt").to(self.device)
        inputs = {k: v[:, -2048:] for k, v in inputs.items()}
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
        options = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature else dict(do_sample=False)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(limit), repetition_penalty=penalty,
                      no_repeat_ngram_size=6, eos_token_id=self.stop, pad_token_id=self.tok.eos_token_id,
                      logits_processor=LogitsProcessorList([self.guard] if guard else []), **options)

        def run():
            with self.lock, torch.inference_mode():
                if adapter is None:
                    with self.model.disable_adapter():
                        self.model.generate(**kwargs)
                else:
                    self.model.set_adapter(self.names[adapter])
                    self.model.generate(**kwargs)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        thread.join()


# ---------------------------------------------------------------- results table
def results_table() -> str:
    folder = ROOT / "evaluation" / "results"
    labels = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct", "direct": "Direct SFT",
              "sft70": "CPT 70% → SFT", "sft80": "CPT 80% → SFT (sft80)", "eos80": "sft80 + native EOS (eos80)",
              "v2": "**V2: 12M-token CPT → SFT (final)**"}
    rows = []
    for name in labels:
        path = folder / f"{name}_metrics.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        judge = data.get("judge", {}).get("groups", {}).get("all", {}).get("task_quality")
        chrf = data.get("chrf", {})
        ppl = data.get("perplexity", {}).get("ur", {}).get("test", {}).get("perplexity")
        f = lambda v, d=1: f"{v:.{d}f}" if v is not None else "–"
        rows.append(f"| {labels[name]} | {f(judge, 2)} | {f(chrf.get('ur_to_en'))} | {f(chrf.get('en_to_ur'))} | "
                    f"{f(chrf.get('summary_ur'))} | {f(ppl)} |")
    if not rows:
        return ""
    return ("| Model | Judge (1–5) | chrF UR→EN | chrF EN→UR | chrF Urdu summary | Urdu PPL ↓ |\n"
            "|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows) +
            "\n\n60 held-out prompts. Judge: Qwen2.5-3B-Instruct task quality. chrF compares answers with the "
            "reference (higher is better). Perplexity is on the held-out Urdu test split.")


EXAMPLES = [  # (button label, task, text)
    ("🌦 Explain evaporation", "Chat", "Explain evaporation in two sentences."),
    ("🔢 Word problem", "Chat", "Answer in English. Sara has 12 stamps. She gives 5 away and buys 2. How many stamps remain?"),
    ("🥗 Health tips", "Chat", "Give three tips for staying healthy."),
    ("💧 پانی کیوں ضروری ہے؟", "Chat", "پانی کیوں ضروری ہے؟"),
    ("EN → UR", "Translate → Urdu", "The children are reading books."),
    ("UR → EN", "Translate → English", "میں کل بازار جاؤں گا۔"),
    ("📝 Summary (EN)", "Summarize (English)", "Lahore hosted a book fair this week. Thousands of students visited. Entry was free."),
    ("📝 خلاصہ", "Summarize (Urdu)", "لاہور میں کتاب میلہ شروع ہو گیا ہے۔ میلہ پانچ دن جاری رہے گا۔ داخلہ مفت ہے۔"),
]

CSS = """
.gradio-container {max-width: 1100px !important; margin: auto}
#mast {display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap;
  padding:4px 2px 12px; border-bottom:1px solid var(--border-color-primary)}
#mast h1 {margin:0; font:600 30px/1.1 Georgia, serif; letter-spacing:-.5px}
#mast h1 span {font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq','Urdu Typesetting',serif;
  font-weight:400; margin-left:14px; font-size:28px}
#mast p {margin:6px 0 0; opacity:.75; font-size:14px}
#mast .chips span {display:inline-block; font-size:12px; padding:3px 10px; margin-left:6px;
  border:1px solid var(--border-color-primary); border-radius:999px; opacity:.85}
.chat .message, .chat .message p, textarea {unicode-bidi:plaintext; text-align:start}
.chat .message p {font-size:16px; line-height:1.9}
.chat [dir=rtl], .chat .message:has(p:first-child:lang(ur)) {font-family:'Noto Nastaliq Urdu',serif}
#examples {display:grid !important; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px}
#examples button {font-size:13px; border-radius:999px; min-width:0 !important; width:100%}
@media (max-width:640px) {#examples {grid-template-columns:repeat(2,minmax(0,1fr))}}
#examples-label p {margin:4px 0 0; font-size:13px; opacity:.7}
footer {display:none !important}
"""


# Always show the light theme, even when the browser or OS prefers dark mode.
FORCE_LIGHT = """() => {
  document.body.classList.remove('dark');
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url);
  }
}"""

def light_theme(gr):
    return gr.themes.Soft(primary_hue="emerald", neutral_hue="slate").set(
        body_background_fill="#FFFFFF",
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#F6F8FA",
        block_background_fill="#FFFFFF",
        block_border_color="#E2E8F0",
        block_label_background_fill="#ECFDF5",
        block_label_text_color="#047857",
        input_background_fill="#FFFFFF",
        border_color_primary="#E2E8F0",
        body_text_color="#1F2933",
        button_secondary_background_fill="#F1F5F9",
        button_secondary_background_fill_hover="#E2E8F0",
        button_secondary_border_color="#E2E8F0",
        checkbox_border_color="#94A3B8",
    )


HF_REPO = "emaankhuram/guftagu"


def discover(args) -> dict[str, Path]:
    adapters: dict[str, Path] = {}
    for spec in args.adapter or []:
        name, _, path = spec.partition("=")
        adapters[name.strip()] = Path(path.strip())
    if args.checkpoint:
        adapters = {Path(args.checkpoint).name: Path(args.checkpoint), **adapters}
    if not adapters:
        # Final adapter first, then the earlier checkpoints for live comparison.
        final = ROOT / "model"
        if not (final / "adapter_model.safetensors").is_file():
            # A fresh clone of the code repository has no weights: fetch the final adapter.
            from huggingface_hub import snapshot_download
            snapshot_download(HF_REPO, local_dir=final)
        adapters["V2 (final)"] = final
        for path in sorted((ROOT / "adapters").glob("*/adapter_config.json")):
            adapters[path.parent.name] = path.parent
    for name, path in adapters.items():
        if not (path / "adapter_config.json").is_file():
            raise SystemExit(f"{name}: no LoRA adapter in {path}")
    return adapters


def main():
    import gradio as gr

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="Local adapter directory")
    parser.add_argument("--adapter", action="append", metavar="NAME=DIR", help="Extra adapter for the model picker")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    adapters = discover(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = Engine(adapters, device)
    names = list(adapters)
    table = results_table()

    def respond(message, ours, base, task, adapter, compare, limit, temperature, penalty, guard):
        message = (message or "").strip()
        if not message:
            raise gr.Error("Type a question or pick an example first.")
        prompt = build_prompt(message, ours, task)
        shown = message if task == "Chat" else f"**{task}:** {message}"
        ours = ours + [{"role": "user", "content": shown}, {"role": "assistant", "content": ""}]
        base = base + [{"role": "user", "content": shown}, {"role": "assistant", "content": ""}] if compare else base
        yield "", ours, base
        reply = ""
        for reply in engine.stream(prompt, adapter, limit, temperature, penalty, guard):
            ours[-1]["content"] = tidy(reply, message)
            yield gr.skip(), ours, gr.skip()
        ours[-1]["content"] = tidy(reply, message) or "_(no answer — try rephrasing)_"
        yield gr.skip(), ours, gr.skip()
        if compare:
            # The base model sees the same conversation as the adapter.
            reply = ""
            for reply in engine.stream(prompt, None, limit, temperature, penalty, guard):
                base[-1]["content"] = tidy(reply, message)
                yield gr.skip(), gr.skip(), base
            base[-1]["content"] = tidy(reply, message) or "_(no answer)_"
            yield gr.skip(), gr.skip(), base

    with gr.Blocks(title="Guftagu · Urdu–English assistant") as demo:
        gr.HTML(f"""<header id="mast"><div><h1>Guftagu<span lang="ur" dir="rtl">گفتگو</span></h1>
            <p>A bilingual Urdu–English assistant: Qwen2.5-0.5B with LoRA continual pre-training on Urdu,
            then instruction tuning.</p></div>
            <div class="chips"><span>Qwen2.5-0.5B</span><span>LoRA · 12M-token Urdu CPT</span><span>{device.upper()}</span></div></header>""")
        with gr.Row(equal_height=True):
            task = gr.Radio(list(TASKS), value="Chat", label="Task", scale=3)
            adapter = gr.Dropdown(names, value=names[0], label="Adapter", visible=len(names) > 1, scale=1)
            compare = gr.Checkbox(label="Compare with base model", value=False, scale=1)
        with gr.Row():
            ours = gr.Chatbot(label="Fine-tuned", elem_classes="chat", height=440, buttons=["copy"],
                              placeholder="<b>Ask in Urdu or English</b><br>اردو یا انگریزی میں سوال کریں")
            base = gr.Chatbot(label="Base Qwen2.5-0.5B (no adapter)", elem_classes="chat", height=440,
                              visible=False, buttons=["copy"])
        with gr.Row(equal_height=True):
            box = gr.Textbox(placeholder="Message… / پیغام لکھیں…", show_label=False, lines=1, max_lines=6,
                             scale=8, autofocus=True)
            send = gr.Button("Send", variant="primary", scale=1, min_width=90)
            clear = gr.Button("Clear", scale=1, min_width=90)
        gr.Markdown("Try an example — it fills the box and picks the task:", elem_id="examples-label")
        with gr.Row(elem_id="examples"):
            for label, kind, text in EXAMPLES:
                b = gr.Button(label, size="sm", min_width=120)
                b.click(lambda k=kind, t=text: (k, t), None, [task, box], queue=False)
        with gr.Accordion("Generation settings", open=False):
            with gr.Row():
                limit = gr.Slider(32, 384, 192, step=16, label="Max new tokens")
                temperature = gr.Slider(0, 1.0, 0, step=0.05, label="Temperature (0 = greedy)")
                penalty = gr.Slider(1.0, 1.3, 1.1, step=0.01, label="Repetition penalty")
            guard = gr.Checkbox(True, label="Block tokens outside Latin and Urdu script "
                                "(stops stray Chinese, Cyrillic or Polish fragments)")
        with gr.Accordion("About this model", open=False):
            gr.Markdown(
                "**Pipeline.** Stage 1 continues pre-training Qwen2.5-0.5B on a mixed corpus of cleaned Urdu "
                "news, CC-100 and Urdu Wikipedia, with an English Wikipedia replay buffer against forgetting. "
                "Stage 2 instruction-tunes the same LoRA adapter on bilingual ChatML conversations.\n\n"
                "**Tips.** Use the *Task* selector for translation and summaries: it applies the prompt wording "
                "the model was trained on. After an English answer, reply *urdu mein btayen* to get it in Urdu.\n\n"
                "**Limits.** A 0.5B model makes factual and grammatical mistakes, especially in Urdu. "
                "Do not rely on its answers.\n\n" + table
            )

        inputs = [box, ours, base, task, adapter, compare, limit, temperature, penalty, guard]
        box.submit(respond, inputs, [box, ours, base], concurrency_limit=1)
        send.click(respond, inputs, [box, ours, base], concurrency_limit=1)
        clear.click(lambda: ("", [], []), None, [box, ours, base], queue=False)
        compare.change(lambda on: gr.update(visible=on), compare, base, queue=False)

    demo.queue().launch(share=args.share, server_port=args.port, css=CSS, js=FORCE_LIGHT,
                        theme=light_theme(gr))


if __name__ == "__main__":
    main()
