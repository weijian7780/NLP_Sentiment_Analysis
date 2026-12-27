"""Fine-tune Qwen2.5 1.5B on NusaX-Senti (English and Indonesian) with QLoRA.

QLoRA keeps the original model frozen in a compressed 4-bit form and trains only
small added layers (LoRA adapters). That is why it fits on a 6 GB laptop GPU.

    python finetune_qlora.py --trial    a few steps on the longest texts, to check it works
    python finetune_qlora.py            the full training run

The model is scored on the validation set before training and after every epoch,
and the best epoch is saved. The test set is never used here.
"""
import argparse
import csv
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig,
                          get_cosine_schedule_with_warmup)

# The prompt, data loading and scoring are shared with the evaluation, so results are comparable.
from evaluate_ollama import HERE, LABELS, PROMPT, load_texts, score

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"  # exact version, so everyone trains from the same model
END = "<|im_end|>"  # the token Qwen uses to finish an answer

# English training rows that hold a proofreading note (136, 169, 363) or a cut-off translation.
BAD_ROWS = {"English": {"136", "169", "363", "300", "302", "316", "392"}, "Indonesian": set()}


def load_model(rank):
    """Load Qwen in 4-bit and add the trainable LoRA layers."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        device_map={"": 0},
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    # Always pick the most likely word, like temperature 0 in Ollama.
    model.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=5, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.convert_tokens_to_ids(END), tokenizer.pad_token_id],
    )
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    # Saves GPU memory by recomputing some values instead of storing them.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tokenizer, model


def chat_prompt(tokenizer, text):
    """Wrap one text in our prompt and Qwen's chat format."""
    message = [{"role": "user", "content": PROMPT.format(text)}]
    return tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)


def make_batch(tokenizer, rows):
    """Turn rows into tensors. Only the answer (label + end token) counts towards the loss."""
    items = []
    for row in rows:
        question = tokenizer(chat_prompt(tokenizer, row["text"]), add_special_tokens=False)["input_ids"]
        answer = tokenizer(row["label"] + END, add_special_tokens=False)["input_ids"]
        items.append((question, answer))
    width = max(len(q) + len(a) for q, a in items)
    ids, mask, targets = [], [], []
    for question, answer in items:
        pad = width - len(question) - len(answer)
        ids.append([tokenizer.pad_token_id] * pad + question + answer)
        mask.append([0] * pad + [1] * (len(question) + len(answer)))
        targets.append([-100] * (pad + len(question)) + answer)  # -100 means "ignore"
    longest_answer = max(len(a) for _, a in items)
    return (*(torch.tensor(x, device="cuda") for x in (ids, mask, targets)), longest_answer)


def training_loss(model, tokenizer, rows):
    """How wrong the model is on the answers of one batch."""
    ids, mask, targets, n = make_batch(tokenizer, rows)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=n + 1, use_cache=False).logits
    # The output at each position predicts the next token, so shift by one.
    return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), targets[:, -n:].flatten(), ignore_index=-100)


@torch.inference_mode()
def evaluate(model, tokenizer, data, batch_size=16):
    """Let the model answer every validation text and score the answers per language."""
    model.eval()
    predictions, scores = [], {}
    for language, texts in data.items():
        rows = []
        for start in range(0, len(texts), batch_size):
            part = texts[start:start + batch_size]
            inputs = tokenizer([chat_prompt(tokenizer, row["text"]) for row in part],
                               return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model.generate(**inputs, use_cache=True)
            answers = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for row, answer in zip(part, answers):
                cleaned = answer.strip().lower()
                prediction = cleaned if cleaned in LABELS else ""
                rows.append({"language": language, "id": row["id"], "expected": row["label"],
                             "prediction": prediction, "correct": prediction == row["label"]})
        correct, accuracy, macro_f1, f1 = score(rows)
        scores[language] = {"texts": len(rows), "correct": correct, "accuracy": round(accuracy, 4),
                            "macro_f1": round(macro_f1, 4), **{f"f1_{k}": round(v, 4) for k, v in f1.items()},
                            "invalid_answers": sum(not row["prediction"] for row in rows)}
        predictions += rows
    model.train()
    return scores, predictions


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5 1.5B on NusaX-Senti with QLoRA.")
    parser.add_argument("--epochs", type=int, default=4, help="times the model sees every training text")
    parser.add_argument("--batch", type=int, default=8, help="texts per training step")
    parser.add_argument("--lr", type=float, default=2e-4, help="learning rate")
    parser.add_argument("--rank", type=int, default=16, help="size of the LoRA layers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="output folder (default: a new folder in finetuned/)")
    parser.add_argument("--trial", action="store_true", help="quick check with few but long texts")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA GPU found. Use the Python environment with GPU PyTorch.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = [dict(row, language=language) for language, rows in load_texts("train").items()
             for row in rows if row["id"] not in BAD_ROWS[language]]
    valid = load_texts("valid")
    if args.trial:  # the longest texts show the highest memory use
        train = sorted(train, key=lambda row: len(row["text"]), reverse=True)[:4 * args.batch]
        valid = {language: rows[:16] for language, rows in valid.items()}
        args.epochs = 1

    out = args.out or HERE / "finetuned" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    tokenizer, model = load_model(args.rank)
    trainable = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, total_steps // 20), total_steps)
    print(f"Training texts: {len(train)} | steps: {total_steps} | "
          f"trainable parameters: {sum(p.numel() for p in trainable) / 1e6:.1f} million", flush=True)

    log, epochs, best = [], [], {"mean_f1": -1.0}
    before = None
    train_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs + 1):  # epoch 0 is the original model, before any training
        if epoch:
            random.shuffle(train)
            started = time.perf_counter()
            for start in range(0, len(train), args.batch):
                loss = training_loss(model, tokenizer, train[start:start + args.batch])
                if not torch.isfinite(loss):
                    raise SystemExit("Training stopped: the loss is no longer a valid number.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                log.append({"epoch": epoch, "step": len(log) + 1, "loss": round(loss.item(), 5)})
                if len(log) % 25 == 0:
                    recent = [row["loss"] for row in log[-25:]]
                    print(f"  step {len(log)}/{total_steps} | loss {sum(recent) / len(recent):.4f}", flush=True)
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - started

        scores, predictions = evaluate(model, tokenizer, valid)
        mean_f1 = sum(s["macro_f1"] for s in scores.values()) / len(scores)
        epochs += [{"epoch": epoch, "language": language, **values} for language, values in scores.items()]
        print(f"Epoch {epoch} | " + " | ".join(
            f"{language}: {s['correct']}/{s['texts']}, macro-F1 {s['macro_f1']:.3f}, neutral F1 {s['f1_neutral']:.3f}"
            for language, s in scores.items()), flush=True)
        if epoch == 0:
            before = predictions
        elif mean_f1 > best["mean_f1"]:  # keep only the best trained version
            best = {"mean_f1": round(mean_f1, 4), "epoch": epoch, "scores": scores}
            model.save_pretrained(out / "adapter")
            tokenizer.save_pretrained(out / "adapter")
            save_csv(out / "valid_predictions.csv", [
                {"language": b["language"], "id": b["id"], "expected": b["expected"],
                 "before": b["prediction"], "after": a["prediction"]} for b, a in zip(before, predictions)])

    save_csv(out / "training_log.csv", log)
    save_csv(out / "validation_by_epoch.csv", epochs)
    info = {
        "model": MODEL, "model_version": REVISION, "trial": args.trial,
        "training_texts": len(train), "left_out": {k: sorted(v) for k, v in BAD_ROWS.items()},
        "epochs": args.epochs, "batch": args.batch, "learning_rate": args.lr, "lora_rank": args.rank,
        "lora_alpha": 2 * args.rank, "lora_dropout": 0.05, "seed": args.seed, "best": best,
        "training_minutes": round(train_seconds / 60, 2),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Best epoch: {best['epoch']} | training time: {info['training_minutes']} min | "
          f"peak GPU memory: {info['peak_gpu_memory_gb']} GB\nSaved to {out}")


if __name__ == "__main__":
    main()
