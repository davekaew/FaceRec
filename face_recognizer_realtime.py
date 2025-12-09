import cv2
import numpy as np

MODEL_PATH = "trained_model.yml"
LABELS_PATH = "labels.npy"
CASCADE = "haarcascade_frontalface_default.xml"

def recognize_faces():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    label_map = np.load(LABELS_PATH, allow_pickle=True).item()

    face_cascade = cv2.CascadeClassifier(CASCADE)

    cap = cv2.VideoCapture(0)

    print("[INFO] Starting real-time recognition...")
    print("[INFO] Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_region = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_region, (200, 200))

            label, confidence = recognizer.predict(face_resized)

            # Lower confidence = better match
            if confidence < 75:
                name = label_map.get(label, "Unknown")
            else:
                name = "Unknown"

            # Draw visuals
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            text = f"{name} ({confidence:.1f})"
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Real-Time Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize_faces()
