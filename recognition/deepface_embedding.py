import os
import csv
import cv2
import numpy as np
from deepface import DeepFace

ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"
RESULTS_CSV = r"data/deepface_results.csv"

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "opencv"
DISTANCE_METRIC = "cosine"
DISTANCE_THRESHOLD = 0.8
TOP_K = 1
BLUR_THRESHOLD = 20

def is_blurry(image_path, threshold=80):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True
    score = cv2.Laplacian(img, cv2.CV_64F).var()
    return score < threshold

def get_embedding(image_path):
    try:
        reps = DeepFace.represent(
            img_path=image_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        if isinstance(reps, list) and len(reps) > 0:
            emb = reps[0]["embedding"]
            return np.array(emb, dtype=np.float32)
        return None
    except Exception as e:
        print(f"Embedding failed for {image_path}: {e}")
        return None

def cosine_distance(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / denom)

def build_gallery():
    gallery = {}

    for identity in sorted(os.listdir(ENROLLMENT_ROOT)):
        identity_path = os.path.join(ENROLLMENT_ROOT, identity)
        if not os.path.isdir(identity_path):
            continue

        emb_list = []
        skipped_blurry = 0
        failed_embedding = 0

        for filename in sorted(os.listdir(identity_path)):
            if filename.lower().endswith(".jpg"):
                image_path = os.path.join(identity_path, filename)

                if is_blurry(image_path, BLUR_THRESHOLD):
                    skipped_blurry += 1
                    continue

                emb = get_embedding(image_path)
                if emb is not None:
                    emb_list.append(emb)
                else:
                    failed_embedding += 1

        print(
            f"{identity}: kept={len(emb_list)}, "
            f"skipped_blurry={skipped_blurry}, failed_embedding={failed_embedding}"
        )

        if len(emb_list) > 0:
            gallery[identity] = emb_list

    return gallery

def predict_identity(test_embedding, gallery, threshold=DISTANCE_THRESHOLD, top_k=TOP_K):
    best_identity = "unknown"
    best_distance = float("inf")

    for identity, emb_list in gallery.items():
        distances = [cosine_distance(test_embedding, ref_emb) for ref_emb in emb_list]
        distances.sort()

        k_nearest = distances[:min(top_k, len(distances))]
        avg_distance = sum(k_nearest) / len(k_nearest)

        if avg_distance < best_distance:
            best_distance = avg_distance
            best_identity = identity

    if best_distance > threshold:
        return "unknown", best_distance

    return best_identity, best_distance

def evaluate(gallery):
    results = []
    total = 0
    correct = 0
    unknown_count = 0
    skipped_blurry = 0

    for true_identity in sorted(os.listdir(TESTING_ROOT)):
        identity_path = os.path.join(TESTING_ROOT, true_identity)
        if not os.path.isdir(identity_path):
            continue

        for filename in sorted(os.listdir(identity_path)):
            if not filename.lower().endswith(".jpg"):
                continue

            image_path = os.path.join(identity_path, filename)

            if is_blurry(image_path, BLUR_THRESHOLD):
                skipped_blurry += 1
                continue

            test_emb = get_embedding(image_path)
            if test_emb is None:
                continue

            pred_identity, distance = predict_identity(test_emb, gallery)

            is_correct = int(pred_identity == true_identity)
            if pred_identity == "unknown":
                unknown_count += 1
            if is_correct:
                correct += 1
            total += 1

            results.append([
                true_identity,
                pred_identity,
                float(distance),
                image_path,
                is_correct
            ])

    accuracy = correct / total if total > 0 else 0
    return results, accuracy, total, correct, unknown_count, skipped_blurry

def save_results(results):
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "true_identity",
            "predicted_identity",
            "distance",
            "image_path",
            "correct"
        ])
        writer.writerows(results)

def main():
    print("Building DeepFace embedding gallery...")
    gallery = build_gallery()
    print(f"Built gallery for {len(gallery)} identities.")

    print("Evaluating testing images...")
    results, accuracy, total, correct, unknown_count, skipped_blurry = evaluate(gallery)
    save_results(results)

    print("\n=== IMPROVED DEEPFACE SUMMARY ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Detector backend: {DETECTOR_BACKEND}")
    print(f"Distance metric: {DISTANCE_METRIC}")
    print(f"Distance threshold: {DISTANCE_THRESHOLD}")
    print(f"Top-k averaging: {TOP_K}")
    print(f"Blur threshold: {BLUR_THRESHOLD}")
    print(f"Total evaluated test images: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Unknown predictions: {unknown_count}")
    print(f"Skipped blurry testing images: {skipped_blurry}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Results saved to: {RESULTS_CSV}")

if __name__ == "__main__":
    main()