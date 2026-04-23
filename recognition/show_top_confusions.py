import csv
from collections import Counter

RESULTS_CSV = r"data/lbph_recognition_results.csv"

def main():
    confusions = Counter()

    with open(RESULTS_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            true_id = row["true_identity"]
            pred_id = row["predicted_identity"]
            correct = row["correct"]

            if correct == "0":
                confusions[(true_id, pred_id)] += 1

    print("\n=== TOP CONFUSIONS ===")
    for (true_id, pred_id), count in confusions.most_common(30):
        print(f"{true_id} -> {pred_id}: {count}")

if __name__ == "__main__":
    main()