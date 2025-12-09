import os
import cv2
import numpy as np

DATASET_DIR = "dataset"
MODEL_PATH = "trained_model.yml"
LABELS_PATH = "labels.npy"

def train_model():
    face_images = []
    labels = []
    label_map = {}

    label_id = 0

    # Loop through each person folder
    for person_name in os.listdir(DATASET_DIR):
        person_path = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_path):
            continue

        print(f"[INFO] Processing: {person_name}")

        label_map[label_id] = person_name

        # Load each image in the person's folder
        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            face_images.append(img)
            labels.append(label_id)

        label_id += 1

    # Convert lists to numpy
    labels = np.array(labels)

    # Create LBPH face recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    print("[INFO] Training model...")
    recognizer.train(face_images, labels)

    recognizer.save(MODEL_PATH)
    np.save(LABELS_PATH, label_map)

    print("[INFO] Training complete.")
    print("[INFO] Model saved as:", MODEL_PATH)
    print("[INFO] Labels saved as:", LABELS_PATH)


if __name__ == "__main__":
    train_model()
