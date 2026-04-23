import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from deepface import DeepFace


ENROLLMENT_DIR = Path("data/enrollment")
TESTING_DIR = Path("data/testing")
OUTPUT_CSV = Path("data/deepface_speed_results.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "opencv"
DISTANCE_METRIC = "cosine"
DISTANCE_THRESHOLD = 0.80
BLUR_THRESHOLD = 20


def collect_images(root_dir: Path):
    data = []
    for person_dir in sorted(root_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        label = person_dir.name
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTS:
                data.append((label, img_path))
    return data


def compute_blur_score(image_path: Path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def get_embedding(image_path: Path):
    reps = DeepFace.represent(
        img_path=str(image_path),
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=True,
    )
    if not reps:
        raise RuntimeError(f"No embedding returned for {image_path}")
    return np.array(reps[0]["embedding"], dtype=np.float32)


def cosine_distance(a: np.ndarray, b: np.ndarray):
    a_norm = a / (np.linalg.norm(a) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    similarity = np.dot(a_norm, b_norm)
    return 1.0 - similarity


def build_gallery(enrollment_data):
    gallery = {}
    for label, img_path in enrollment_data:
        emb = get_embedding(img_path)
        gallery.setdefault(label, []).append(emb)
    return gallery


def average_embedding(emb_list):
    arr = np.stack(emb_list, axis=0)
    return np.mean(arr, axis=0)


def main():
    enrollment_data = collect_images(ENROLLMENT_DIR)
    testing_data = collect_images(TESTING_DIR)

    if not enrollment_data:
        raise RuntimeError("No enrollment images found.")
    if not testing_data:
        raise RuntimeError("No testing images found.")

    print("Building enrollment gallery...")
    gallery_raw = build_gallery(enrollment_data)
    gallery = {label: average_embedding(embs) for label, embs in gallery_raw.items()}

    results = []
    total_start = time.perf_counter()

    for true_label, img_path in testing_data:
        blur_score = compute_blur_score(img_path)

        if blur_score < BLUR_THRESHOLD:
            results.append(
                {
                    "image_path": str(img_path),
                    "true_label": true_label,
                    "predicted_label": "SKIPPED_BLUR",
                    "correct": 0,
                    "distance": None,
                    "blur_score": blur_score,
                    "elapsed_seconds": 0.0,
                    "status": "skipped_blur",
                }
            )
            continue

        start = time.perf_counter()

        try:
            test_emb = get_embedding(img_path)

            best_label = None
            best_distance = float("inf")

            for label, ref_emb in gallery.items():
                dist = cosine_distance(test_emb, ref_emb)
                if dist < best_distance:
                    best_distance = dist
                    best_label = label

            if best_distance <= DISTANCE_THRESHOLD:
                predicted_label = best_label
                status = "recognized"
            else:
                predicted_label = "UNKNOWN"
                status = "unknown"

        except Exception as e:
            end = time.perf_counter()
            results.append(
                {
                    "image_path": str(img_path),
                    "true_label": true_label,
                    "predicted_label": "ERROR",
                    "correct": 0,
                    "distance": None,
                    "blur_score": blur_score,
                    "elapsed_seconds": end - start,
                    "status": f"error: {e}",
                }
            )
            continue

        end = time.perf_counter()

        results.append(
            {
                "image_path": str(img_path),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "correct": int(true_label == predicted_label),
                "distance": float(best_distance),
                "blur_score": blur_score,
                "elapsed_seconds": end - start,
                "status": status,
            }
        )

    total_end = time.perf_counter()

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)

    evaluated_df = df[df["status"].isin(["recognized", "unknown"])].copy()

    total_images = len(df)
    evaluated_images = len(evaluated_df)
    skipped_blur = int((df["status"] == "skipped_blur").sum())
    correct_predictions = int(evaluated_df["correct"].sum())
    unknown_predictions = int((evaluated_df["predicted_label"] == "UNKNOWN").sum())

    accuracy = correct_predictions / evaluated_images if evaluated_images else 0.0
    total_runtime = total_end - total_start
    avg_time = evaluated_df["elapsed_seconds"].mean() if evaluated_images else 0.0
    min_time = evaluated_df["elapsed_seconds"].min() if evaluated_images else 0.0
    max_time = evaluated_df["elapsed_seconds"].max() if evaluated_images else 0.0

    print("=== DEEPFACE SPEED BENCHMARK ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Detector backend: {DETECTOR_BACKEND}")
    print(f"Distance metric: {DISTANCE_METRIC}")
    print(f"Distance threshold: {DISTANCE_THRESHOLD}")
    print(f"Blur threshold: {BLUR_THRESHOLD}")
    print(f"Total test images: {total_images}")
    print(f"Evaluated images: {evaluated_images}")
    print(f"Skipped blurry images: {skipped_blur}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Unknown predictions: {unknown_predictions}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Total runtime: {total_runtime:.4f} s")
    print(f"Average time per evaluated image: {avg_time:.4f} s")
    print(f"Min time per evaluated image: {min_time:.4f} s")
    print(f"Max time per evaluated image: {max_time:.4f} s")
    print(f"Results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()