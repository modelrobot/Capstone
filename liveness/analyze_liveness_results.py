import csv
from collections import defaultdict

RESULT_CSV = r"data/liveness_results.csv"

def main():
    live_total = 0
    live_rejected = 0

    spoof_total = 0
    spoof_accepted = 0

    category_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    with open(RESULT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            category = row["category"]
            true_label = row["true_label"]
            predicted = row["predicted_label"]
            correct = int(row["correct"])

            category_stats[category]["total"] += 1
            category_stats[category]["correct"] += correct

            if true_label == "live":
                live_total += 1
                if predicted != "live":
                    live_rejected += 1
            else:
                spoof_total += 1
                if predicted == "live":
                    spoof_accepted += 1

    frr = live_rejected / live_total if live_total > 0 else 0
    far = spoof_accepted / spoof_total if spoof_total > 0 else 0

    print("\n=== LIVENESS SUMMARY ===")
    print(f"Live total: {live_total}")
    print(f"Live rejected: {live_rejected}")
    print(f"FRR: {frr:.4f}")
    print()
    print(f"Spoof total: {spoof_total}")
    print(f"Spoof accepted: {spoof_accepted}")
    print(f"FAR: {far:.4f}")

    print("\n=== PER-CATEGORY ACCURACY ===")
    for category in sorted(category_stats.keys()):
        total = category_stats[category]["total"]
        correct = category_stats[category]["correct"]
        acc = correct / total if total > 0 else 0
        print(f"{category}: {correct}/{total} = {acc:.4f}")

if __name__ == "__main__":
    main()