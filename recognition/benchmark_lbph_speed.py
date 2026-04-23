import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ENROLLMENT_DIR = Path("data/enrollment")
TESTING_DIR = Path("data/testing")
OUTPUT_CSV = Path("data/lbph_speed_results.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image_gray(image_path: Path):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return img


def collect_dataset(root_dir: Path):
    data = []
    for person_dir in sorted(root_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        label = person_dir.name
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTS:
                data.append((label, img_path))
    return data


def encode_labels(labels):
    unique_labels = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return label_to_id, id_to_label


def main():
    enrollment_data = collect_dataset(ENROLLMENT_DIR)
    testing_data = collect_dataset(TESTING_DIR)

    if not enrollment_data:
        raise RuntimeError("No enrollment images found.")
    if not testing_data:
        raise RuntimeError("No testing images found.")

    train_labels = [label for label, _ in enrollment_data]
    label_to_id, id_to_label = encode_labels(train_labels)

    x_train = []
    y_train = []

    for label, img_path in enrollment_data:
        img = load_image_gray(img_path)
        x_train.append(img)
        y_train.append(label_to_id[label])

    # LBPH recognizer requires opencv-contrib-python
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "cv2.face is not available. Please install opencv-contrib-python."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(x_train, np.array(y_train))

    results = []
    total_start = time.perf_counter()

    for true_label, img_path in testing_data:
        img = load_image_gray(img_path)

        start = time.perf_counter()
        pred_id, confidence = recognizer.predict(img)
        end = time.perf_counter()

        pred_label = id_to_label[pred_id]
        elapsed = end - start

        results.append(
            {
                "image_path": str(img_path),
                "true_label": true_label,
                "predicted_label": pred_label,
                "correct": int(true_label == pred_label),
                "confidence": float(confidence),
                "elapsed_seconds": elapsed,
            }
        )

    total_end = time.perf_counter()

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)

    total_images = len(df)
    correct_predictions = int(df["correct"].sum())
    accuracy = correct_predictions / total_images if total_images else 0.0
    total_runtime = total_end - total_start
    avg_time = df["elapsed_seconds"].mean()
    min_time = df["elapsed_seconds"].min()
    max_time = df["elapsed_seconds"].max()

    print("=== LBPH SPEED BENCHMARK ===")
    print(f"Test images: {total_images}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Total runtime: {total_runtime:.4f} s")
    print(f"Average time per image: {avg_time:.4f} s")
    print(f"Min time per image: {min_time:.4f} s")
    print(f"Max time per image: {max_time:.4f} s")
    print(f"Results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()