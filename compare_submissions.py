import csv
from pathlib import Path

print("=" * 80)
print("SUBMISSION FILES COMPARISON")
print("=" * 80)

files = [
    ("submission_high_precision.csv", "High Precision (0.25)"),
    ("submission_high_recall.csv", "High Recall (0.10)"),
    ("submission_balanced.csv", "Balanced (0.18)"),
    ("submission.csv", "Default (balanced)")
]

print(f"\n{'Strategy':<30} {'Predictions':>10} {'Size':>10}")
print("-" * 80)

for file, desc in files:
    if Path(file).exists():
        with open(file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            lines = list(reader)
            predictions = len(lines) - 1
        
        size = Path(file).stat().st_size
        size_kb = size / 1024
        
        print(f"{desc:<30} {predictions:10d} {size_kb:8.1f} KB")
    else:
        print(f"{desc:<30} {'(missing)':>20}")

print("\n" + "=" * 80)
print("\nRecommendation:")
print("- Start with balanced submission")
print("- If score is low, try high recall")
print("- If too many false positives, try high precision")