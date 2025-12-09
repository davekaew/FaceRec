import cv2
import os
import time
import tkinter as tk
from tkinter import simpledialog

# Create dataset directory if it does not exist
DATASET_DIR = "face_dataset"

if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)
    print("Dataset directory created:", DATASET_DIR)
else:
    print("Dataset directory already exists.")

# Create popup input window for entering a name
root = tk.Tk()
root.withdraw()  # Hide main Tk window

person_name = simpledialog.askstring("Input", "Enter the person's name:")
root.destroy()

print("Person name entered:", person_name)

# Folder for the new person
person_folder = os.path.join(DATASET_DIR, person_name)

if not os.path.exists(person_folder):
    os.makedirs(person_folder)
    print("Person folder created:", person_folder)
else:
    print("Person folder already exists:", person_folder)

# Load face detection model
haar_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(haar_cascade_path)

# Initialize camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access the camera.")
    exit()

start_time = time.time()
img_count = 0

print("Recording started...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    # Draw box and save faces
    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        img_count += 1
        img_name = f"{person_name}_{img_count}.jpg"
        save_path = os.path.join(person_folder, img_name)
        cv2.imwrite(save_path, face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Saved {img_count}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Recording face...", frame)

    # Break after 10 seconds
    if time.time() - start_time >= 20:
        print("10 seconds complete.")
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopped manually.")
        break

cap.release()
cv2.destroyAllWindows()


root = tk.Tk()
root.withdraw()
repeat = simpledialog.askstring("Continue?", "Record another person? (yes/no)")
root.destroy()

print("User selected:", repeat)


