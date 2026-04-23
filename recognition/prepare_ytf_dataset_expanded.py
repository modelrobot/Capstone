import os
import shutil

SOURCE_ROOT = r"data/datasets/aligned_images_DB"
ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"

SELECTED_IDENTITIES = [
    "Bashar_Assad",
    "Gary_Bauer",
    "Natalie_Imbruglia",
    "Paul_Pierce"
]

MAX_ENROLLMENT_IMAGES = 10
MAX_TESTING_IMAGES = 20
MAX_ENROLLMENT_VIDEO_FOLDERS = 2
MAX_TESTING_VIDEO_FOLDERS = 2

def clear_folder(folder_path):
    if os.path.exists(folder_path):
        for name in os.listdir(folder_path):
            full_path = os.path.join(folder_path, name)
            if os.path.isdir(full_path):
                shutil.rmtree(full_path)
            else:
                os.remove(full_path)
    else:
        os.makedirs(folder_path, exist_ok=True)

def copy_images_from_multiple_folders(src_folders, dst_folder, prefix, max_count):
    os.makedirs(dst_folder, exist_ok=True)

    copied = 0
    for folder in src_folders:
        images = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(".jpg")]

        for img in images:
            if copied >= max_count:
                return copied

            src_path = os.path.join(folder, img)
            dst_name = f"{prefix}_{copied + 1:03d}.jpg"
            dst_path = os.path.join(dst_folder, dst_name)

            shutil.copy(src_path, dst_path)
            copied += 1

    return copied

def main():
    # 每次重新生成，避免旧文件残留
    clear_folder(ENROLLMENT_ROOT)
    clear_folder(TESTING_ROOT)

    for identity in SELECTED_IDENTITIES:
        identity_path = os.path.join(SOURCE_ROOT, identity)

        if not os.path.isdir(identity_path):
            print(f"Skip: {identity} not found")
            continue

        video_folders = sorted([
            d for d in os.listdir(identity_path)
            if os.path.isdir(os.path.join(identity_path, d))
        ])

        if len(video_folders) < 2:
            print(f"Skip: {identity} has fewer than 2 video folders")
            continue

        # enrollment 用前几个视频文件夹
        enrollment_video_names = video_folders[:MAX_ENROLLMENT_VIDEO_FOLDERS]

        # testing 用后几个视频文件夹
        testing_video_names = video_folders[MAX_ENROLLMENT_VIDEO_FOLDERS:
                                           MAX_ENROLLMENT_VIDEO_FOLDERS + MAX_TESTING_VIDEO_FOLDERS]

        # 如果后面不够，就退而求其次，用剩余所有
        if len(testing_video_names) == 0:
            testing_video_names = video_folders[1:]

        enrollment_video_paths = [os.path.join(identity_path, v) for v in enrollment_video_names]
        testing_video_paths = [os.path.join(identity_path, v) for v in testing_video_names]

        enrollment_dst = os.path.join(ENROLLMENT_ROOT, identity)
        testing_dst = os.path.join(TESTING_ROOT, identity)

        n_enroll = copy_images_from_multiple_folders(
            enrollment_video_paths,
            enrollment_dst,
            identity,
            MAX_ENROLLMENT_IMAGES
        )

        n_test = copy_images_from_multiple_folders(
            testing_video_paths,
            testing_dst,
            identity + "_test",
            MAX_TESTING_IMAGES
        )

        print(f"{identity}: enrollment={n_enroll}, testing={n_test}")
        print(f"  enrollment videos: {enrollment_video_names}")
        print(f"  testing videos: {testing_video_names}")

if __name__ == "__main__":
    main()