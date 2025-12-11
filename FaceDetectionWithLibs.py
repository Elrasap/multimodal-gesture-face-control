import os
import glob
from PIL import Image
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1

DATASET_DIR = 'face_dataset'
IMAGE_EXT = '*.jpg'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
THRESHOLD = 1.0
mtcnn = MTCNN(image_size=160, margin=0, keep_all=True, device=DEVICE)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)
print("Building facebank...")
embeddings = []
image_paths = glob.glob(os.path.join(DATASET_DIR, IMAGE_EXT))
for img_path in image_paths:
    img = Image.open(img_path)
    face_tensors = mtcnn(img)
    if face_tensors is None:
        print(f"Warning: no face detected in {img_path}")
        os.remove(img_path)
        continue
    if face_tensors.ndimension() == 3:
        face_tensors = face_tensors.unsqueeze(0)
    with torch.no_grad():
        emb = resnet(face_tensors.to(DEVICE))
    embeddings.append(emb)

if not embeddings:
    raise RuntimeError("No valid faces found in dataset!")
facebank = torch.cat(embeddings).cpu()
print(f"Loaded {len(facebank)} reference embeddings.")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Starting real-time face recognition. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    boxes, _ = mtcnn.detect(pil_img)
    if boxes is not None:
        faces = mtcnn(pil_img)
        if faces.ndimension() == 3:
            faces = faces.unsqueeze(0)
        for box, face in zip(boxes, faces):
            with torch.no_grad():
                emb = resnet(face.unsqueeze(0).to(DEVICE)).cpu()
            dists = torch.norm(facebank - emb, dim=1)
            min_dist = dists.min().item()
            if min_dist < THRESHOLD:
                color = (0, 255, 0)
                label = f"You ({min_dist:.2f})"
            else:
                color = (0, 0, 255)
                label = f"Unknown ({min_dist:.2f})"
            x1, y1, x2, y2 = [int(b) for b in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()