import os
import cv2
import csv
import math

DATA_ROOT = r"data/liveness"
RESULT_CSV = r"data/liveness_results.csv"
CASCADE_PATH = os.path.join("models", "haarcascades", "haarcascade_frontalface_default.xml")

FRAME_STEP = 3
MOTION_THRESHOLD = 40  # 你后面可以调整，比如 30 / 50

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")

def get_face_centers(video_path, face_cascade):
    cap = cv2.VideoCapture(video_path)
    centers = []
    frame_count = 0

    if not cap.isOpened():
        return centers

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_STEP != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) > 0:
            # 取面积最大的脸，更稳
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            cx = x + w / 2
            cy = y + h / 2
            centers.append((cx, cy))

    cap.release()
    return centers

def compute_motion_score(centers):
    if len(centers) < 3:
        return 0.0

    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]

    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)

    return (x_range + y_range) / 2.0

def classify_video(video_path, face_cascade):
    centers = get_face_centers(video_path, face_cascade)
    motion_score = compute_motion_score(centers)

    predicted = "live" if motion_score >= MOTION_THRESHOLD else "spoof"
    return predicted, motion_score, len(centers)

def collect_videos_recursively(folder_path):
    video_files = []
    if not os.path.exists(folder_path):
        return video_files

    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(VIDEO_EXTENSIONS):
                video_files.append(os.path.join(root, file))

    return sorted(video_files)

def main():
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print(f"Cannot load cascade file: {CASCADE_PATH}")
        return

    rows = []

    category_map = {
        "live": "live",
        "photo_attack": "spoof",
        "replay_attack": "spoof"
    }

    print("=== START LIVENESS EVALUATION ===")

    for folder_name, true_label in category_map.items():
        folder_path = os.path.join(DATA_ROOT, folder_name)

        if not os.path.exists(folder_path):
            print(f"Skip missing folder: {folder_path}")
            continue

        video_files = collect_videos_recursively(folder_path)
        print(f"\nFolder: {folder_name} -> found {len(video_files)} video files")

        for video_path in video_files:
            predicted, motion_score, detected_frames = classify_video(video_path, face_cascade)
            correct = int(predicted == true_label)

            rows.append([
                folder_name,
                true_label,
                predicted,
                motion_score,
                detected_frames,
                video_path,
                correct
            ])

            print(
                f"{os.path.basename(video_path)} | "
                f"true={true_label} | predicted={predicted} | "
                f"motion={motion_score:.2f} | detected_frames={detected_frames}"
            )

    with open(RESULT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "category",
            "true_label",
            "predicted_label",
            "motion_score",
            "detected_face_frames",
            "video_path",
            "correct"
        ])
        writer.writerows(rows)

    print(f"\nSaved results to: {RESULT_CSV}")
    print(f"Total evaluated videos: {len(rows)}")

if __name__ == "__main__":
    main()