import csv
from pathlib import Path

print("=" * 90)
print("ALL SUBMISSION FILES STATISTICS")
print("=" * 90)

all_files = [
    "submission.csv",
    "submission_balanced.csv", 
    "submission_high_precision.csv",
    "submission_high_recall.csv",
    "submission_high_conf.csv",
    "submission_optimal.csv",
    "submission_optimized.csv",
    "submission_ultimate.csv",
    "submission_smart.csv",
    "submission_final.csv"
]

print(f"\n{'Filename':<30} {'Predictions':>12} {'Size':>10}")
print("-" * 90)

for file in all_files:
    if Path(file).exists():
        try:
            with open(file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                lines = list(reader)
                preds = len(lines) - 1
            
            size = Path(file).stat().st_size / 1024
            print(f"{file:<30} {preds:12d} {size:9.1f} KB")
        except Exception as e:
            print(f"{file:<30} {'error':>12}")
    else:
        print(f"{file:<30} {'(missing)':>20}")

print("\n" + "=" * 90)
print("\n🏆 RECOMMENDED SUBMISSION ORDER:")
print("1️⃣ submission.csv (balanced default)")
print("2️⃣ submission_high_precision.csv (if precision is low)")
print("3️⃣ submission_high_recall.csv (if recall is low)")
print("4️⃣ submission_balanced.csv (backup balanced)")