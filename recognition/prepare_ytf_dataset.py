import os
import shutil

SOURCE_ROOT = r"data/datasets/aligned_images_DB"
ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"

SELECTED_IDENTITIES = [
    "Gary_Bauer",
    "Paul_Pierce"
]

MAX_ENROLLMENT_IMAGES = 5
MAX_TESTING_IMAGES = 10

def copy_images(src_folder, dst_folder, prefix, max_count):
    os.makedirs(dst_folder, exist_ok=True)

    images = [f for f in os.listdir(src_folder) if f.lower().endswith(".jpg")]
    images.sort()

    count = 0
    for img in images:
        if count >= max_count:
            break

        src_path = os.path.join(src_folder, img)
        dst_name = f"{prefix}_{count + 1:03d}.jpg"
        dst_path = os.path.join(dst_folder, dst_name)

        shutil.copy(src_path, dst_path)
        count += 1

    return count

def main():
    os.makedirs(ENROLLMENT_ROOT, exist_ok=True)
    os.makedirs(TESTING_ROOT, exist_ok=True)

    for identity in SELECTED_IDENTITIES:
        identity_path = os.path.join(SOURCE_ROOT, identity)

        if not os.path.exists(identity_path):
            print(f"Skip: {identity} not found")
            continue

        video_folders = [
            d for d in os.listdir(identity_path)
            if os.path.isdir(os.path.join(identity_path, d))
        ]
        video_folders.sort()

        if len(video_folders) < 2:
            print(f"Skip: {identity} has fewer than 2 video folders")
            continue

        enrollment_video = os.path.join(identity_path, video_folders[0])
        testing_video = os.path.join(identity_path, video_folders[1])

        enrollment_dst = os.path.join(ENROLLMENT_ROOT, identity)
        testing_dst = os.path.join(TESTING_ROOT, identity)

        n1 = copy_images(
            enrollment_video,
            enrollment_dst,
            identity,
            MAX_ENROLLMENT_IMAGES
        )

        n2 = copy_images(
            testing_video,
            testing_dst,
            identity + "_test",
            MAX_TESTING_IMAGES
        )

        print(f"{identity}: enrollment={n1}, testing={n2}")

if __name__ == "__main__":
    main()