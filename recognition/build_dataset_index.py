import os
import csv

ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"
OUTPUT_CSV = r"data/dataset_index.csv"

def collect_images(root_dir, subset_name):
    rows = []
    if not os.path.exists(root_dir):
        return rows

    for identity in sorted(os.listdir(root_dir)):
        identity_path = os.path.join(root_dir, identity)
        if not os.path.isdir(identity_path):
            continue

        for filename in sorted(os.listdir(identity_path)):
            if filename.lower().endswith(".jpg"):
                rows.append([
                    subset_name,
                    identity,
                    os.path.join(identity_path, filename)
                ])
    return rows

def main():
    rows = []
    rows.extend(collect_images(ENROLLMENT_ROOT, "enrollment"))
    rows.extend(collect_images(TESTING_ROOT, "testing"))

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subset", "identity", "image_path"])
        writer.writerows(rows)

    print(f"Saved dataset index to: {OUTPUT_CSV}")
    print(f"Total images: {len(rows)}")

if __name__ == "__main__":
    main()