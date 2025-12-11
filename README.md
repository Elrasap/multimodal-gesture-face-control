# Multimodal Gesture & Face Control System

This project implements a real-time **hands-free human–computer interaction system** that uses **gesture recognition**, **face recognition**, and **machine learning** to control the desktop environment without a mouse or keyboard.

The system combines:

- **MediaPipe hand-landmark tracking**
- A custom **gesture-interpretation engine**
- **Face recognition** (MTCNN + InceptionResnetV1 or a custom Autoencoder)
- **Door state classification** using ORB, HOG, and SVM
- Real-time computer control (window management, volume control, desktop mode, etc.)

It is a complete multimodal AI interface designed for intuitive and secure interaction.

---

## 🚀 Features

### ✋ Gesture Recognition Engine
- Hand landmarks from MediaPipe
- Custom gesture interpreter built **from scratch**
- Finger up/down detection
- Palm roll angle estimation
- Activation/Deactivation gesture patterns
- Classic Mode (finger patterns trigger commands)
- Volume control based on thumb–index distance

### 😀 Face Recognition
Supports two modes:
1. **Pretrained MTCNN + InceptionResnetV1**
2. **Custom Autoencoder identity recognition** (PyTorch)

Adds:
- Identity verification
- “YOU” vs “UNKNOWN” tagging
- Automatic system mode switching (gesture mode unlocks only when your face is detected)

### 🚪 Door Detection & Classification
- Template-based ORB detection
- HOG + SVM open/closed classifier
- Dataset generation tools for capturing training images
- Smoothing and stable classification using sliding windows

### 🖥 Desktop Automation
- Window minimize / restore
- Show desktop
- Volume up/down gestures
- Mode switching
- Desktop state control via `wmctrl`, `pactl`, etc.


---

## 🛠 Technologies Used

- **Python**
- **OpenCV**
- **MediaPipe**
- **PyTorch**
- **facenet-pytorch**
- **scikit-learn**
- **NumPy**
- **wmctrl / pactl (Linux desktop automation)**

---

## 📸 Screenshots / Demos (Optional)

You can add:
- Gesture tracking images
- Palm angle visualization
- Face recognition overlay
- Open/closed door detections

---

## 🎮 How It Works

### 1️⃣ Hand Tracking
MediaPipe provides hand landmarks → your system uses:
- Relative positions
- Finger up/down rules
- Angle computation
- Custom gesture pattern matching
- Activation gestures to prevent false triggers

### 2️⃣ Face Recognition
The system checks whether **you** are in front of the camera.
Only then gesture input becomes active.
This adds a security and personalization layer.

### 3️⃣ Desktop Control
Depending on gesture patterns:
- Minimize windows
- Restore windows
- Show desktop
- Change volume
- Enter/Exit gesture mode

### 4️⃣ Door Classification (Bonus Module)
A separate ML model classifies door images as *open* or *closed*.
Useful for robotics, automation, or smart home interfaces.


