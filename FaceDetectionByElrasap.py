import os
import glob
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

DATASET_DIR = 'face_dataset'
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'autoencoder.pth'
THRESHOLD = 0.01

class FaceDataset(Dataset):
    def __init__(self, root):
        self.paths = glob.glob(os.path.join(root, '*.jpg'))
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((64, 64)),
            transforms.ToTensor()
        ])
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, 2, 1, output_padding=1), nn.Sigmoid()
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

def train():
    ds = FaceDataset(DATASET_DIR)
    loader = DataLoader(ds, BATCH_SIZE, shuffle=True)
    model = Autoencoder().to(DEVICE)
    opt = optim.Adam(model.parameters(), LR)
    criterion = nn.MSELoss()
    for epoch in range(EPOCHS):
        for batch in loader:
            batch = batch.to(DEVICE)
            recon = model(batch)
            loss = criterion(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f'Epoch {epoch+1}/{EPOCHS} Loss:{loss.item():.4f}')
    torch.save(model.state_dict(), MODEL_PATH)

def inference():
    model = Autoencoder().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    while True:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        for x, y, w, h in faces:
            roi = frame[y:y+h, x:x+w]
            img = cv2.resize(roi, (64, 64))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensor = transforms.ToTensor()(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                recon = model(tensor)
            error = nn.functional.mse_loss(recon, tensor).item()
            if error < THRESHOLD:
                color = (0, 255, 0)
                label = 'You'
            else:
                color = (0, 0, 255)
                label = 'Unknown'
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imshow('AE Face Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        train()
    inference()
