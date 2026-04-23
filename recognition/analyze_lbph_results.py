import csv
from collections import defaultdict

RESULTS_CSV = r"data/lbph_recognition_results.csv"

def main():
    stats = defaultdict(lambda: {"total": 0, "correct": 0})

    with open(RESULTS_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            identity = row["true_identity"]
            stats[identity]["total"] += 1
            if row["correct"] == "1":
                stats[identity]["correct"] += 1

    print("\n=== PER-IDENTITY LBPH ACCURACY ===")
    for identity in sorted(stats.keys()):
        total = stats[identity]["total"]
        correct = stats[identity]["correct"]
        acc = correct / total if total > 0 else 0
        print(f"{identity}: {correct}/{total} = {acc:.4f}")

if __name__ == "__main__":
    main()