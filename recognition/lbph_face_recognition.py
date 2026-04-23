import os
import csv
import cv2
import numpy as np

ENROLLMENT_ROOT = r"data/enrollment"
TESTING_ROOT = r"data/testing"
RESULTS_CSV = r"data/lbph_recognition_results.csv"

IMAGE_SIZE = (100, 100)

def load_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, IMAGE_SIZE)
    return img

def build_label_map():
    identities = sorted([
        d for d in os.listdir(ENROLLMENT_ROOT)
        if os.path.isdir(os.path.join(ENROLLMENT_ROOT, d))
    ])
    label_to_name = {i: name for i, name in enumerate(identities)}
    name_to_label = {name: i for i, name in label_to_name.items()}
    return label_to_name, name_to_label

def train_lbph_model():
    label_to_name, name_to_label = build_label_map()

    train_images = []
    train_labels = []

    for identity, label in name_to_label.items():
        identity_path = os.path.join(ENROLLMENT_ROOT, identity)
        for filename in sorted(os.listdir(identity_path)):
            if filename.lower().endswith(".jpg"):
                image_path = os.path.join(identity_path, filename)
                img = load_image(image_path)
                if img is not None:
                    train_images.append(img)
                    train_labels.append(label)

    train_labels = np.array(train_labels, dtype=np.int32)

    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(train_images, train_labels)

    return model, label_to_name

def evaluate(model, label_to_name):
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
            img = load_image(image_path)
            if img is None:
                continue

            predicted_label, confidence = model.predict(img)
            predicted_identity = label_to_name[predicted_label]

            is_correct = (predicted_identity == true_identity)
            if is_correct:
                correct += 1
            total += 1

            results.append([
                true_identity,
                predicted_identity,
                float(confidence),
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
            "confidence",
            "image_path",
            "correct"
        ])
        writer.writerows(results)

def main():
    print("Training LBPH model...")
    model, label_to_name = train_lbph_model()
    print(f"Trained on {len(label_to_name)} identities.")

    print("Evaluating testing data...")
    results, accuracy, total, correct = evaluate(model, label_to_name)
    save_results(results)

    print("\n=== LBPH RECOGNITION SUMMARY ===")
    print(f"Total test images: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Results saved to: {RESULTS_CSV}")

if __name__ == "__main__":
    main()