import os
import shutil
import cv2

SOURCE_ROOT = r"data/datasets/aligned_images_DB"
ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"

SELECTED_IDENTITIES = [
    "Bashar_Assad",
    "Gary_Bauer",
    "Natalie_Imbruglia",
    "Paul_Pierce"
]

# 你现在建议先用这个规模
ENROLLMENT_TOTAL = 10
TESTING_TOTAL = 15

ENROLLMENT_VIDEO_FOLDERS = 2
TESTING_VIDEO_FOLDERS = 2

# 间隔取样，避免连续帧太像
FRAME_STEP = 6

# enrollment 更严格一点，testing 可放宽
ENROLLMENT_BLUR_THRESHOLD = 90
TESTING_BLUR_THRESHOLD = 50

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

def is_blurry(image_path, threshold):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True
    score = cv2.Laplacian(img, cv2.CV_64F).var()
    return score < threshold

def select_spaced_images(folder_path, max_count, frame_step, blur_threshold):
    images = [f for f in sorted(os.listdir(folder_path)) if f.lower().endswith(".jpg")]

    selected = []
    for i in range(0, len(images), frame_step):
        img_name = images[i]
        img_path = os.path.join(folder_path, img_name)

        if is_blurry(img_path, blur_threshold):
            continue

        selected.append(img_path)

        if len(selected) >= max_count:
            break

    return selected

def copy_selected_images(image_paths, dst_folder, prefix):
    os.makedirs(dst_folder, exist_ok=True)

    for idx, src_path in enumerate(image_paths, start=1):
        dst_name = f"{prefix}_{idx:03d}.jpg"
        dst_path = os.path.join(dst_folder, dst_name)
        shutil.copy(src_path, dst_path)

def gather_images_from_video_folders(video_folder_paths, total_needed, frame_step, blur_threshold):
    if len(video_folder_paths) == 0:
        return []

    per_folder = max(1, total_needed // len(video_folder_paths))
    selected_all = []

    for folder in video_folder_paths:
        selected = select_spaced_images(folder, per_folder, frame_step, blur_threshold)
        selected_all.extend(selected)

    # 如果因为模糊过滤导致不够，再补采一次
    if len(selected_all) < total_needed:
        for folder in video_folder_paths:
            extra = select_spaced_images(folder, total_needed, max(2, frame_step // 2), blur_threshold)
            for img in extra:
                if img not in selected_all:
                    selected_all.append(img)
                if len(selected_all) >= total_needed:
                    break
            if len(selected_all) >= total_needed:
                break

    return selected_all[:total_needed]

def main():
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

        enrollment_video_names = video_folders[:ENROLLMENT_VIDEO_FOLDERS]
        testing_video_names = video_folders[ENROLLMENT_VIDEO_FOLDERS:
                                           ENROLLMENT_VIDEO_FOLDERS + TESTING_VIDEO_FOLDERS]

        if len(testing_video_names) == 0:
            testing_video_names = video_folders[1:]

        enrollment_video_paths = [os.path.join(identity_path, v) for v in enrollment_video_names]
        testing_video_paths = [os.path.join(identity_path, v) for v in testing_video_names]

        enrollment_selected = gather_images_from_video_folders(
            enrollment_video_paths,
            ENROLLMENT_TOTAL,
            FRAME_STEP,
            ENROLLMENT_BLUR_THRESHOLD
        )

        testing_selected = gather_images_from_video_folders(
            testing_video_paths,
            TESTING_TOTAL,
            FRAME_STEP,
            TESTING_BLUR_THRESHOLD
        )

        enrollment_dst = os.path.join(ENROLLMENT_ROOT, identity)
        testing_dst = os.path.join(TESTING_ROOT, identity)

        copy_selected_images(enrollment_selected, enrollment_dst, identity)
        copy_selected_images(testing_selected, testing_dst, identity + "_test")

        print(f"{identity}: enrollment={len(enrollment_selected)}, testing={len(testing_selected)}")
        print(f"  enrollment videos: {enrollment_video_names}")
        print(f"  testing videos: {testing_video_names}")

if __name__ == "__main__":
    main()