"""Compare Qwen2.5 1.5B and 3B on NusaX-Senti (English and Indonesian) with Ollama.

Open Ollama first, then run this from the Group Project folder:

    python evaluate_ollama.py --split valid    100 texts per language, for choosing a model
    python evaluate_ollama.py --split test     400 texts per language, for the final scores

To test other models, such as the fine-tuned one, name them:

    python evaluate_ollama.py --split valid --models qwen2.5-nusax:1.5b

Each run saves two files in the results folder: every single prediction, and a
summary with accuracy, macro-F1, response time and GPU memory.

This extends our first evaluation script. The prompt and model settings are the
same, so the scores can be compared.
"""
import argparse
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "nusax" / "sentiment"
OLLAMA = "http://127.0.0.1:11434"
MODELS = ("qwen2.5:1.5b", "qwen2.5:3b")
LANGUAGES = {"English": "english", "Indonesian": "indonesian"}
LABELS = ("positive", "neutral", "negative")
EXPECTED_ROWS = {"train": 500, "valid": 100, "test": 400}

# Must stay the same everywhere (evaluation, fine-tuning and app), or scores are not comparable.
PROMPT = (
    "Classify the overall sentiment of this review. Return exactly one word: "
    'positive, neutral, or negative. Review: "{}"'
)


def load_texts(split):
    """Read one split for both languages and stop if the data looks wrong."""
    data = {}
    for language, folder in LANGUAGES.items():
        path = DATA / folder / f"{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        if len({row["id"] for row in rows}) != EXPECTED_ROWS[split] or len(rows) != EXPECTED_ROWS[split]:
            raise ValueError(f"{path}: expected {EXPECTED_ROWS[split]} different IDs")
        if any(row["label"] not in LABELS or not row["text"].strip() for row in rows):
            raise ValueError(f"{path}: found a blank text or an unknown label")
        data[language] = rows
    return data


def call(path, payload=None):
    """Send a request to the local Ollama server and return its JSON answer."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(OLLAMA + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def ask(model, text):
    """Classify one text. Returns the raw answer and the time taken in milliseconds."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(text)}],
        "stream": False,
        "options": {"temperature": 0, "seed": 42},  # no randomness, so runs can be repeated
    }
    start = perf_counter()
    answer = call("/api/chat", payload)
    return answer["message"]["content"], (perf_counter() - start) * 1000


def unload_all():
    """Remove loaded models from memory so each model is measured on its own."""
    for loaded in call("/api/ps")["models"]:
        call("/api/generate", {"model": loaded["model"], "keep_alive": 0})
    for _ in range(60):
        if not call("/api/ps")["models"]:
            return
        sleep(0.5)
    raise OSError("Ollama did not unload the previous model")


def nvidia(field):
    """Read one value from the NVIDIA driver, or return an empty string if there is none."""
    try:
        command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def score(rows):
    """Accuracy, macro-F1 and the F1 score of each label."""
    f1 = {}
    for label in LABELS:
        hits = sum(row["expected"] == row["prediction"] == label for row in rows)
        total = sum(row["expected"] == label for row in rows) + sum(row["prediction"] == label for row in rows)
        f1[label] = 2 * hits / total if total else 0
    correct = sum(row["correct"] for row in rows)
    return correct, correct / len(rows), sum(f1.values()) / len(LABELS), f1


def main():
    parser = argparse.ArgumentParser(description="Compare two Qwen2.5 models on NusaX-Senti.")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--models", nargs="+", default=list(MODELS), help="names of the Ollama models to test")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--limit", type=int, help="use only the first N texts, for a quick check")
    args = parser.parse_args()

    data = load_texts(args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = call("/api/version")["version"]
    predictions, summary = [], []

    for model in args.models:
        unload_all()
        before = nvidia("memory.used")
        ask(model, "The parcel arrived this morning.")  # loads the model, so loading is not timed
        loaded = call("/api/ps")["models"][0]
        after = nvidia("memory.used")

        for language, texts in data.items():
            rows = []
            for item in texts[: args.limit]:
                raw, elapsed = ask(model, item["text"])
                cleaned = raw.strip().lower()
                valid = cleaned in LABELS
                rows.append({
                    "model": model, "language": language, "id": item["id"], "text": item["text"],
                    "expected": item["label"], "raw_response": raw,
                    "prediction": cleaned if valid else "", "valid_label": valid,
                    "correct": valid and cleaned == item["label"], "elapsed_ms": round(elapsed, 3),
                })
            predictions += rows
            correct, accuracy, macro_f1, f1 = score(rows)
            summary.append({
                "split": args.split, "model": model, "language": language, "texts": len(rows),
                "correct": correct, "accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
                **{f"f1_{label}": round(f1[label], 4) for label in LABELS},
                "invalid_answers": sum(not row["valid_label"] for row in rows),
                "median_ms": round(median(row["elapsed_ms"] for row in rows), 1),
                "model_memory_mb": round(loaded["size"] / 1e6),
                "model_memory_on_gpu_mb": round(loaded["size_vram"] / 1e6),
                "gpu_used_before_mib": before, "gpu_used_after_mib": after,
                "gpu": nvidia("name"), "ollama_version": version,
            })
            print(f"{model} | {language} | {correct}/{len(rows)} | accuracy {accuracy:.2%} | "
                  f"macro-F1 {macro_f1:.3f} | median {summary[-1]['median_ms']} ms", flush=True)
    unload_all()

    for name, rows in (("predictions", predictions), ("summary", summary)):
        path = args.out / f"{args.split}_{stamp}_{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Stopped: {error}. Is Ollama open, and are the models downloaded?")
