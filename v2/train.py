"""Controlled LoRA experiments on Qwen2.5-0.5B."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"
PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model(checkpoint, device, *, expand=False):
    from peft import PeftModel

    path = Path(checkpoint)
    adapter = path.joinpath("adapter_config.json")
    source = (
        json.loads(adapter.read_text())["base_model_name_or_path"]
        if adapter.exists()
        else checkpoint
    )
    dtype = torch.float32
    if str(device).startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(device)
    if expand:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file

        config = LoraConfig.from_pretrained(path)
        config.target_modules = set(PROJECTIONS)
        config.inference_mode = False
        model = get_peft_model(model, config)
        weights = load_file(path / "adapter_model.safetensors")
        result = set_peft_model_state_dict(model, weights)
        if result.unexpected_keys or any(
            "lora_" in k and (".q_proj." in k or ".v_proj." in k) for k in result.missing_keys
        ):
            raise ValueError("CPT weights did not match the expanded adapter")
    elif adapter.exists():
        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=True)
    return model, AutoTokenizer.from_pretrained(source)


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def blocks(path, tok, length, count):
    result, buffer = [], []
    for row in rows(path):
        buffer.extend(tok.encode(row["text"], add_special_tokens=False))
        buffer.append(tok.eos_token_id)
        end = len(buffer) // length * length
        result.extend(buffer[i : i + length] for i in range(0, end, length))
        buffer = buffer[end:]
        if len(result) >= count:
            return result[:count]
    if not result:
        raise ValueError(f"No complete sequences in {path}")
    return result


def examples(args, tok, split, count):
    rng = random.Random(args.seed + int(split == "val"))
    if args.run.startswith("cpt"):
        ur = int(args.run[-2:]) * count // 100
        result = []
        for lang, n in (("ur", ur), ("en", count - ur)):
            pool = blocks(
                args.data / f"{lang}_{split}.jsonl", tok, args.length, max(n, 1)
            )
            if getattr(args, "all_projections", False) and len(pool) < n:
                raise ValueError(f"Need {n} distinct {lang} blocks, got {len(pool)}")
            result.extend((pool[i % len(pool)], pool[i % len(pool)]) for i in range(n))
    else:
        result = []
        end = tok.eos_token_id if getattr(args, "native_eos", False) else tok.convert_tokens_to_ids("<|im_end|>")
        for row in rows(args.data / f"sft_{split}.jsonl"):
            history = "".join(
                f"<|im_start|>{role}\n{text}<|im_end|>\n"
                for role, text in row.get("history", [])
            )
            prefix = tok.encode(
                history + "<|im_start|>user\n"
                + row["prompt"]
                + "<|im_end|>\n<|im_start|>assistant\n",
                add_special_tokens=False,
            )
            answer = tok.encode(row["response"], add_special_tokens=False)
            ids = prefix + answer + [end]
            if answer and len(ids) <= args.length:
                result.append((ids, [-100] * len(prefix) + ids[len(prefix) :]))
        if not result:
            raise ValueError(f"No SFT examples fit length {args.length}")
        rng.shuffle(result)
        result = [result[i % len(result)] for i in range(count)]
    rng.shuffle(result)
    return result


def batch_loss(model, batch, pad, device):
    width = max(len(ids) for ids, _ in batch)
    ids, targets, masks = [], [], []
    for seq, labels in batch:
        padding = width - len(seq)
        ids.append(seq + [pad] * padding)
        masks.append([1] * len(seq) + [0] * padding)
        targets.append(labels + [-100] * padding)
    return model(
        input_ids=torch.tensor(ids, device=device),
        attention_mask=torch.tensor(masks, device=device),
        labels=torch.tensor(targets, device=device),
        use_cache=False,
    ).loss


def main():
    from peft import LoraConfig, get_peft_model

    p = argparse.ArgumentParser()
    p.add_argument("run", choices=["cpt70", "cpt80", "sft70", "sft80", "direct"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--base", default=BASE)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--best", action="store_true", help="Export the lowest validation loss adapter")
    p.add_argument("--native-eos", action="store_true", help="End supervised answers with the base model EOS")
    p.add_argument("--expand", action="store_true", help="Extend CPT LoRA to attention and feed-forward projections")
    p.add_argument("--all-projections", action="store_true", help="Train all seven LoRA projections from the start of CPT")
    a = p.parse_args()
    if a.all_projections and not a.run.startswith("cpt"):
        p.error("--all-projections is for CPT. SFT inherits the adapter configuration.")
    if a.expand and not a.run.startswith("sft"):
        p.error("--expand requires a CPT checkpoint for SFT")
    if min(a.steps, a.batch, a.length) < 1:
        p.error("steps, batch and length must be positive")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if not a.best:
        del config["best"]
    if not a.native_eos:
        del config["native_eos"]
    if not a.expand:
        del config["expand"]
    if not a.all_projections:
        del config["all_projections"]
    names = ["ur", "en"] if a.run.startswith("cpt") else ["sft"]
    config["inputs"] = {}
    for name in names:
        for split in ("train", "val"):
            path = a.data / f"{name}_{split}.jsonl"
            with path.open("rb") as stream:
                config["inputs"][path.name] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    out = a.runs / a.run
    out.mkdir(parents=True, exist_ok=True)
    state = out / "resume.pt"
    meta = out / "settings.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        p.error("settings changed; use a new --runs directory")
    meta.write_text(json.dumps(config, indent=2))
    if (out / "DONE").exists():
        return
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = a.runs / ("cpt" + a.run[-2:]) if a.run.startswith("sft") else a.base
    if a.run.startswith("sft") and not (source / "DONE").exists():
        p.error(f"finish {source} first")
    model, tok = load_model(source, device, expand=a.expand)
    if not a.run.startswith("sft"):
        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=PROJECTIONS if a.all_projections else ["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    train = examples(a, tok, "train", a.steps * a.batch)
    val = examples(a, tok, "val", 50 if a.best else 20)
    params = {n: w for n, w in model.named_parameters() if w.requires_grad}
    metadata = {
        "model_revision": getattr(model.config, "_commit_hash", None),
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "parameter_dtype": str(next(model.parameters()).dtype),
        "trainable_parameters": sum(w.numel() for w in params.values()),
        "training_sequences": len(train),
        "input_tokens": sum(len(ids) for ids, _ in train),
        "supervised_tokens": sum(
            sum(y != -100 for y in labels[1:]) for _, labels in train
        ),
    }
    (out / "training_summary.json").write_text(json.dumps(metadata, indent=2))
    opt = torch.optim.AdamW(params.values(), lr=1e-4)
    interval = 250 if a.all_projections else (100 if a.best else 25)
    start = 0
    history = []
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for n, w in params.items():
                w.copy_(saved["weights"][n])
        opt.load_state_dict(saved["optimizer"])
        start, history = saved["step"], saved["history"]
    for i in range(start, a.steps):
        model.train()
        loss = batch_loss(
            model, train[i * a.batch : (i + 1) * a.batch], tok.eos_token_id, device
        )
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite loss at step {i + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad()
        record = {"step": i + 1, "loss": loss.item()}
        history.append(record)
        if i == 0 or (i + 1) % interval == 0 or i + 1 == a.steps:
            model.eval()
            with torch.no_grad():
                losses = [
                    batch_loss(model, [sample], tok.eos_token_id, device).item()
                    for sample in val
                ]
            weights = [sum(label != -100 for label in labels[1:]) for _, labels in val]
            record["val_loss"] = sum(
                loss * n for loss, n in zip(losses, weights)
            ) / sum(weights)
            print(record, flush=True)
            if a.best and record["val_loss"] < min(
                (r["val_loss"] for r in history[:-1] if "val_loss" in r), default=float("inf")
            ):
                model.save_pretrained(out)
                (out / "best.json").write_text(json.dumps(record))
            torch.save(
                {
                    "step": i + 1,
                    "weights": {n: w.detach().cpu() for n, w in params.items()},
                    "optimizer": opt.state_dict(),
                    "history": history,
                },
                out / "resume.tmp",
            )
            os.replace(out / "resume.tmp", state)
            (out / "metrics.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in history)
            )
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
    if not a.best:
        model.save_pretrained(out)
    elif not (out / "adapter_model.safetensors").is_file():
        raise RuntimeError("No validated adapter was saved")
    tok.save_pretrained(out)
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
