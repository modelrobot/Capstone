import os
import csv
import cv2
import numpy as np

ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"
RESULTS_CSV = r"data/recognition_results.csv"

IMAGE_SIZE = (100, 100)  # 统一缩放尺寸

def load_image_as_vector(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    img = cv2.resize(img, IMAGE_SIZE)
    img = img.astype("float32") / 255.0
    return img.flatten()

def build_identity_templates():
    templates = {}

    for identity in sorted(os.listdir(ENROLLMENT_ROOT)):
        identity_path = os.path.join(ENROLLMENT_ROOT, identity)
        if not os.path.isdir(identity_path):
            continue

        vectors = []
        for filename in sorted(os.listdir(identity_path)):
            if filename.lower().endswith(".jpg"):
                image_path = os.path.join(identity_path, filename)
                vec = load_image_as_vector(image_path)
                if vec is not None:
                    vectors.append(vec)

        if len(vectors) > 0:
            templates[identity] = np.mean(vectors, axis=0)

    return templates

def predict_identity(test_vector, templates):
    best_identity = None
    best_distance = float("inf")

    for identity, template_vec in templates.items():
        dist = np.linalg.norm(test_vector - template_vec)
        if dist < best_distance:
            best_distance = dist
            best_identity = identity

    return best_identity, best_distance

def evaluate(templates):
    results = []
    total = 0
    correct = 0

    for true_identity in sorted(os.listdir(TESTING_ROOT)):
        identity_path = os.path.join(TESTING_ROOT, true_identity)
        if not os.path.isdir(identity_path):
            continue

        for filename in sorted(os.listdir(identity_path)):
            if not filename.lower().endswith(".jpg"):
                continue

            image_path = os.path.join(identity_path, filename)
            test_vector = load_image_as_vector(image_path)
            if test_vector is None:
                continue

            predicted_identity, distance = predict_identity(test_vector, templates)

            is_correct = (predicted_identity == true_identity)
            if is_correct:
                correct += 1
            total += 1

            results.append([
                true_identity,
                predicted_identity,
                float(distance),
                image_path,
                int(is_correct)
            ])

    accuracy = correct / total if total > 0 else 0
    return results, accuracy, total, correct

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
    print("Building identity templates from enrollment data...")
    templates = build_identity_templates()

    print(f"Built templates for {len(templates)} identities.")

    print("Evaluating testing data...")
    results, accuracy, total, correct = evaluate(templates)

    save_results(results)

    print("\n=== RECOGNITION SUMMARY ===")
    print(f"Total test images: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Results saved to: {RESULTS_CSV}")

if __name__ == "__main__":
    main()