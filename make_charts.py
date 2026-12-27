"""Draw the pictures for Sections 5 and 6 of the report.

    python make_charts.py

The charts are drawn from the saved files in results/ and finetuned/. The pictures go to figures/.
"""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save pictures without opening a window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
TEST = HERE / "results" / "test_20261219_150702_predictions.csv"
EPOCHS = HERE / "finetuned" / "20261219_145037" / "validation_by_epoch.csv"
FIGURES = HERE / "figures"

LABELS = ("positive", "neutral", "negative")
LANGUAGES = ("English", "Indonesian")
MODELS = {"qwen2.5:1.5b": "Qwen2.5 1.5B", "qwen2.5:3b": "Qwen2.5 3B", "qwen2.5-nusax:1.5b": "Fine-tuned 1.5B"}
# Macro-F1 from Winata et al. (2023), Table 3: models trained on the same training set.
PUBLISHED = {"Logistic Regression*": (0.759, 0.747), "XLM-R Large*": (0.926, 0.916)}

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b9c0c8"
INK, SOFT, GRID = "#191919", "#666666", "#e6e8eb"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def count_answers(rows, model, language):
    """How often each correct label got each answer."""
    return Counter((r["expected"], r["prediction"]) for r in rows if r["model"] == model and r["language"] == language)


def macro_f1(counts):
    scores = []
    for label in LABELS:
        total = sum(n for (right, answer), n in counts.items() for x in (right, answer) if x == label)
        scores.append(2 * counts[label, label] / total)
    return sum(scores) / len(LABELS)


def clean(axis):
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)


def chart_scores(rows):
    """Figure 1: macro-F1 of every model, with the fine-tuned one highlighted."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True)
    for i, (axis, language) in enumerate(zip(axes, LANGUAGES)):
        ours = {name: macro_f1(count_answers(rows, model, language)) for model, name in MODELS.items()}
        bars = {"Logistic Regression*": PUBLISHED["Logistic Regression*"][i], **ours,
                "XLM-R Large*": PUBLISHED["XLM-R Large*"][i]}
        names, values = list(bars)[::-1], list(bars.values())[::-1]
        axis.barh(names, values, height=0.56, color=[BLUE if n == "Fine-tuned 1.5B" else GRAY for n in names])
        for y, (name, value) in enumerate(zip(names, values)):
            axis.text(value + 0.015, y, f"{value:.3f}", va="center", fontweight="bold" if name == "Fine-tuned 1.5B" else "normal")
        axis.set_title(language, loc="left", fontsize=11, fontweight="bold")
        axis.set_xlim(0, 1.08)
        axis.set_xticks([])
        clean(axis)
    figure.tight_layout(w_pad=2)
    figure.savefig(FIGURES / "figure1_macro_f1.png", dpi=200, facecolor="white")


def chart_mistakes(rows):
    """Figure 2: what each model answered for each correct label."""
    shades = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9cc4f2", "#257de0", "#124a8f"])
    figure, axes = plt.subplots(2, 3, figsize=(8.6, 5.4), sharex=True, sharey=True)
    for line, language in zip(axes, LANGUAGES):
        for axis, (model, name) in zip(line, MODELS.items()):
            counts = count_answers(rows, model, language)
            table = [[counts[right, answer] for answer in LABELS] for right in LABELS]
            share = [[n / sum(row) for n in row] for row in table]
            axis.imshow(share, cmap=shades, vmin=0, vmax=1, aspect="auto")
            for y in range(3):
                for x in range(3):
                    axis.text(x, y, table[y][x], ha="center", va="center", fontsize=11,
                              color="white" if share[y][x] > 0.55 else INK, fontweight="bold" if x == y else "normal")
            axis.set_xticks(range(3), LABELS)
            axis.set_yticks(range(3), LABELS)
            axis.set_xticks([0.5, 1.5], minor=True)
            axis.set_yticks([0.5, 1.5], minor=True)
            axis.grid(which="minor", color="white", linewidth=2)
            axis.tick_params(which="both", length=0)
            axis.spines[:].set_visible(False)
            axis.set_title(f"{name}, {language}", loc="left", fontsize=10, fontweight="bold")
    figure.supxlabel("Model's answer", fontsize=10, color=SOFT)
    figure.supylabel("Correct label", fontsize=10, color=SOFT)
    figure.tight_layout()
    figure.savefig(FIGURES / "figure2_confusion.png", dpi=200, facecolor="white")


def chart_training():
    """Figure 3: validation macro-F1 before training and after every epoch."""
    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    rows = read(EPOCHS)
    for language, color in zip(LANGUAGES, (BLUE, ORANGE)):
        points = [(int(r["epoch"]), float(r["macro_f1"])) for r in rows if r["language"] == language]
        axis.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                  markeredgewidth=1.5, label=language, zorder=3)
        best = dict(points)[2]
        axis.annotate(f"{best:.2f}", (2, best), textcoords="offset points",
                      xytext=(-8, 8) if language == "English" else (10, -15), ha="right" if language == "English" else "left")
    axis.axvline(2, color=SOFT, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    axis.text(2.06, 0.712, "saved version", color=SOFT)
    axis.set_ylim(0.7, 1.0)
    axis.set_xticks(range(5), ["0\n(before)", "1", "2", "3", "4"])
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation macro-F1")
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    clean(axis)
    axis.legend(frameon=False, loc="upper left", ncols=2)
    figure.tight_layout()
    figure.savefig(FIGURES / "figure3_training.png", dpi=200, facecolor="white")


def draw_architecture():
    """Section 5: how the model is built, and how the app answers a text."""
    figure, axis = plt.subplots(figsize=(8.8, 4.3))
    axis.set_xlim(0, 8.8)
    axis.set_ylim(0, 4.3)
    axis.axis("off")

    def box(x, y, width, title, text, color="#f2f5f9"):
        axis.add_patch(FancyBboxPatch((x, y), width, 1.15, boxstyle="round,pad=0,rounding_size=0.08",
                                      facecolor=color, edgecolor="#c3ccd6", linewidth=1))
        axis.text(x + width / 2, y + 0.86, title, ha="center", va="center", fontsize=10, fontweight="bold")
        axis.text(x + width / 2, y + 0.4, text, ha="center", va="center", fontsize=8.5, color="#444444", linespacing=1.35)

    def arrow(start, end, style="-|>", color=SOFT):
        axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": style, "color": color, "linewidth": 1.4,
                                                            "shrinkA": 2, "shrinkB": 2, "mutation_scale": 12})

    axis.text(0.1, 4.1, "Building the model (done once)", fontsize=10, color=SOFT, va="center")
    box(0.1, 2.7, 1.85, "Training data", "NusaX-Senti\n993 labelled texts")
    box(2.35, 2.7, 1.85, "Fine-tuning", "QLoRA with PyTorch\non an RTX 4050")
    box(4.6, 2.7, 1.85, "Export", "merge, convert and\ncompress (llama.cpp)")
    box(6.85, 2.7, 1.85, "Model file", "GGUF, 4-bit\n986 MB", color="#dfecfc")
    for x in (1.95, 4.2, 6.45):
        arrow((x, 3.27), (x + 0.4, 3.27))

    axis.text(0.1, 1.72, "Using the app (for every text)", fontsize=10, color=SOFT, va="center")
    box(0.1, 0.3, 1.85, "Browser", "visitor types a text\nand picks a model")
    box(2.35, 0.3, 1.85, "Streamlit page", "builds the prompt and\nchecks the answer")
    box(4.6, 0.3, 4.1, "Engine", "Ollama, on the same computer\n(on the GPU, if there is one)", color="#dfecfc")
    arrow((1.95, 0.87), (2.35, 0.87), style="<|-|>")
    arrow((4.2, 0.87), (4.6, 0.87), style="<|-|>")
    arrow((7.78, 2.7), (7.78, 1.45), color=BLUE)
    axis.text(7.88, 2.08, "loaded by", fontsize=8.5, color=SOFT, va="center")
    figure.savefig(FIGURES / "figure_architecture.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)


def main():
    FIGURES.mkdir(exist_ok=True)
    rows = read(TEST)
    chart_scores(rows)
    chart_mistakes(rows)
    chart_training()
    draw_architecture()
    print(f"Saved 4 pictures in {FIGURES}")


if __name__ == "__main__":
    main()
