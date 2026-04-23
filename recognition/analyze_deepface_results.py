import csv
from collections import defaultdict

RESULTS_CSV = r"data/deepface_results.csv"

def main():
    stats = defaultdict(lambda: {"total": 0, "correct": 0, "unknown": 0})

    with open(RESULTS_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            identity = row["true_identity"]
            pred = row["predicted_identity"]
            correct = row["correct"]

            stats[identity]["total"] += 1
            if pred == "unknown":
                stats[identity]["unknown"] += 1
            if correct == "1":
                stats[identity]["correct"] += 1

    print("\n=== PER-IDENTITY DEEPFACE ACCURACY ===")
    for identity in sorted(stats.keys()):
        total = stats[identity]["total"]
        correct = stats[identity]["correct"]
        unknown = stats[identity]["unknown"]
        acc = correct / total if total > 0 else 0
        print(f"{identity}: correct={correct}/{total}, unknown={unknown}, acc={acc:.4f}")

if __name__ == "__main__":
    main()