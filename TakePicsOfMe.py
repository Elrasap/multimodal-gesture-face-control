import os
import cv2

SAVE_DIR = 'face_dataset'
os.makedirs(SAVE_DIR, exist_ok=True)

existing = [f for f in os.listdir(SAVE_DIR) if f.startswith('face_') and f.endswith('.jpg')]
if existing:
    counts = [int(f.split('_')[1].split('.')[0]) for f in existing]
    count = max(counts) + 1
else:
    count = 0

frontal_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Instructions: Hold 'c' to capture face images, press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    faces = []
    faces += list(frontal_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)))
    faces += list(profile_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)))

    flipped = cv2.flip(gray, 1)
    profiles_r = profile_cascade.detectMultiScale(flipped, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    for x, y, fw, fh in profiles_r:
        faces.append((w - x - fw, y, fw, fh))

    # draw and optionally capture
    for (x, y, fw, fh) in faces:
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)

    cv2.imshow('Capture Faces', frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        if faces:
            x, y, fw, fh = faces[0]
            face_img = frame[y:y+fh, x:x+fw]
            filename = os.path.join(SAVE_DIR, f"face_{count:03d}.jpg")
            cv2.imwrite(filename, face_img)
            print(f"Saved {filename}")
            count += 1
        else:
            print("No face detected. Try turning more front or profile.")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Captured {count} images in '{SAVE_DIR}'")