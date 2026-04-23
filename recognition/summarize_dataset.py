import os

ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"

def summarize(root_dir, subset_name):
    print(f"\n{subset_name.upper()} SUMMARY")
    print("-" * 30)

    total_identities = 0
    total_images = 0

    if not os.path.exists(root_dir):
        print(f"{root_dir} not found")
        return

    for identity in sorted(os.listdir(root_dir)):
        identity_path = os.path.join(root_dir, identity)
        if not os.path.isdir(identity_path):
            continue

        images = [f for f in os.listdir(identity_path) if f.lower().endswith(".jpg")]
        print(f"{identity}: {len(images)} images")

        total_identities += 1
        total_images += len(images)

    print("-" * 30)
    print(f"Total identities: {total_identities}")
    print(f"Total images: {total_images}")

def main():
    summarize(ENROLLMENT_ROOT, "enrollment")
    summarize(TESTING_ROOT, "testing")

if __name__ == "__main__":
    main()