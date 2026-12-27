"""Print the saved results of the final test, without running the models again.

    python show_results.py
"""
import csv
from pathlib import Path

FILE = Path(__file__).resolve().parent / "results" / "test_20261219_150702_summary.csv"

with FILE.open(encoding="utf-8-sig", newline="") as source:
    rows = list(csv.DictReader(source))

print("\nFINAL TEST RESULTS (saved on 19 December 2026, 15:07)")
print(f"{rows[0]['gpu']}, Ollama {rows[0]['ollama_version']}\n")
print(f"{'Model':<20}{'Language':<13}{'Correct':<11}{'Accuracy':<11}{'Macro-F1':<11}{'Time':<10}GPU memory")
print("-" * 86)
for row in rows:
    correct = f"{row['correct']}/{row['texts']}"
    accuracy = f"{float(row['accuracy']):.2%}"
    macro_f1 = f"{float(row['macro_f1']):.3f}"
    time = f"{row['median_ms']} ms"
    memory = f"{int(row['model_memory_on_gpu_mb']) / 1000:.2f} GB"
    print(f"{row['model']:<20}{row['language']:<13}{correct:<11}{accuracy:<11}{macro_f1:<11}{time:<10}{memory}")
print(f"\nRead from results/{FILE.name}\n")
