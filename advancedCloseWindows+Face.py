#!/usr/bin/env python3

import os
import glob
import shutil
import subprocess
import time
import math

import cv2
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
import mediapipe as mp

os.environ["QT_QPA_PLATFORM"] = "xcb"

if shutil.which("amixer"):
    AUDIO_CMD = "amixer"
    AUDIO_ARGS = lambda pct: ["sset", "Master", f"{pct}%"]
elif shutil.which("pactl"):
    AUDIO_CMD = "pactl"
    AUDIO_ARGS = lambda pct: ["set-sink-volume", "@DEFAULT_SINK@", f"{pct}%"]
else:
    AUDIO_CMD = None
    AUDIO_ARGS = None

import subprocess

def show_desktop():
    subprocess.run(["wmctrl", "-k", "on"], check=False)


def restore_desktop():
    subprocess.run(["wmctrl", "-k", "off"], check=False)

def spawn_notification(msg="Notification"):
    subprocess.Popen(["notify-send", msg])

CACHE_PATH = '/home/elrasap/programmieren/Handgestures/Elrasap/facebank.pt'
DATASET_DIR = '/home/elrasap/programmieren/Handgestures/Elrasap/face_dataset'
IMAGE_EXT   = '*.jpg'
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
THRESHOLD   = 1.0
SHOW_WINDOW = True

mtcnn  = MTCNN(image_size=160, margin=0, keep_all=True, device=DEVICE)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

if os.path.exists(CACHE_PATH):
    print("Loading cached facebank…")
    facebank = torch.load(CACHE_PATH, map_location='cpu')
    print(f"Loaded {len(facebank)} embeddings from cache.")
else:
    print("Building facebank…")
    embeddings = []
    for img_path in glob.glob(os.path.join(DATASET_DIR, IMAGE_EXT)):
        img = Image.open(img_path)
        face_tensors = mtcnn(img)
        if face_tensors is None:
            print(f"  ⚠️ no face in {img_path}, removing")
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
    torch.save(facebank, CACHE_PATH)
    print(f"Cached {len(facebank)} embeddings to {CACHE_PATH}.")


mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# landmark indices
INDEX_MCP = mp_hands.HandLandmark.INDEX_FINGER_MCP.value
PINKY_MCP = mp_hands.HandLandmark.PINKY_MCP.value

def compute_roll(i5, p17):
    dx = p17.x - i5.x
    dy = p17.y - i5.y
    return math.degrees(math.atan2(dy, dx))

# gesture patterns
ENTER_PATTERN    = ["↓","↓","↑","↑","↓"]
MINIMIZE_PATTERN = ["↓","↑","↑","↑","↑"]
RESTORE_L        = MINIMIZE_PATTERN
RESTORE_R        = ["↑","↓","↑","↑","↓"]
EXIT_PATTERN     = RESTORE_R

REQUIRED_PATTERNS = {
    tuple(["↓","↑","↑","↑","↑"]),
    tuple(["↓","↓","↑","↑","↑"]),
    tuple(["↓","↓","↓","↑","↑"]),
    tuple(["↓","↓","↓","↑","↓"]),
    tuple(["↓","↓","↓","↓","↓"]),
}

PC_EXIT_L = (-50, -10)
PC_EXIT_R = (-170, -130)

# gesture state
in_mode      = False
desktop_loop = False
pc_mode      = False
pc_start     = None
pc_seen      = set()

# audio smoothing
vol_state  = {"last": None}
vol_buffer = []

# switching logic
mode             = 'face'      # 'face' or 'hand'
face_miss_since  = None
hand_miss_since  = None
SWITCH_DELAY     = 3.0         # seconds
frame_count      = 0
SKIP_FRAMES      = 2

# ——— CAMERA INIT ————————————————————————————————————————————————————————
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Starting combined face & gesture loop. Press 'q' to quit.")
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame_count += 1
        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        now   = time.time()

        if mode == 'face':
            # — Face detection & recognition —
            boxes, _ = mtcnn.detect(Image.fromarray(rgb))
            if boxes is not None and len(boxes):
                face_miss_since = None
                faces = mtcnn(Image.fromarray(rgb))
                if faces.ndimension() == 3:
                    faces = faces.unsqueeze(0)
                for box, face in zip(boxes, faces):
                    with torch.no_grad():
                        emb = resnet(face.unsqueeze(0).to(DEVICE)).cpu()
                    dists    = torch.norm(facebank - emb, dim=1)
                    min_dist = dists.min().item()
                    if min_dist < THRESHOLD:
                        color = (0,255,0)
                        label = f"Elrasap ({min_dist:.2f})"
                    else:
                        color = (0,0,255)
                        label = f"Unknown ({min_dist:.2f})"
                    x1,y1,x2,y2 = [int(b) for b in box]
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, label, (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                if SHOW_WINDOW:
                    cv2.imshow('Combined', frame)

            else:
                if face_miss_since is None:
                    face_miss_since = now
                elif now - face_miss_since > SWITCH_DELAY:
                    mode = 'hand'
                    hand_miss_since = None
                    print("🔄 Switching to HAND mode")
                if SHOW_WINDOW:
                    cv2.imshow('Combined', frame)


        else:
            # — Hand / gesture mode —
            if frame_count % SKIP_FRAMES != 0:
                if SHOW_WINDOW:
                    cv2.imshow('Combined', frame)

            else:
                res = hands.process(rgb)
                if res.multi_hand_landmarks and res.multi_handedness:
                    hand_miss_since = None

                    statuses, rolls = {}, {}
                    for hh, lm_set in zip(res.multi_handedness, res.multi_hand_landmarks):
                        label = hh.classification[0].label
                        lm    = lm_set.landmark
                        # up/down per finger
                        statuses[label] = [
                            "↑" if lm[t].y < lm[p].y else "↓"
                            for t,p in zip(
                                [mp_hands.HandLandmark.THUMB_TIP,
                                 mp_hands.HandLandmark.INDEX_FINGER_TIP,
                                 mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                                 mp_hands.HandLandmark.RING_FINGER_TIP,
                                 mp_hands.HandLandmark.PINKY_TIP],
                                [mp_hands.HandLandmark.THUMB_IP,
                                 mp_hands.HandLandmark.INDEX_FINGER_PIP,
                                 mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
                                 mp_hands.HandLandmark.RING_FINGER_PIP,
                                 mp_hands.HandLandmark.PINKY_PIP]
                            )
                        ]
                        i5 = lm[INDEX_MCP]
                        p17= lm[PINKY_MCP]
                        rolls[label] = compute_roll(i5, p17)
                        mp_draw.draw_landmarks(frame, lm_set, mp_hands.HAND_CONNECTIONS)

                    # — PC-mode arming & entry —
                    if not pc_mode and "Left" in rolls and "Right" in rolls:
                        Lr, Rr = rolls["Left"], rolls["Right"]
                        if pc_start is None and -50 <= Lr <= -10 and -10 <= Rr <= 30:
                            pc_start = now
                            pc_seen.clear()
                            print(f">>> PC-mode ARMED (L={Lr:.1f}°, R={Rr:.1f}°)")
                        if pc_start and now - pc_start <= 10:
                            Ls, Rs = statuses.get("Left", []), statuses.get("Right", [])
                            for pat in REQUIRED_PATTERNS:
                                if tuple(Ls) == pat and tuple(Rs) == pat:
                                    pc_seen.add(pat)
                            if pc_seen == REQUIRED_PATTERNS:
                                pc_mode = True
                                pc_start = None
                                print(">>> Entered PC mode!")
                                spawn_notification("Entered PC mode")
                        elif pc_start and now - pc_start > 10:
                            print(">>> PC-mode window expired")
                            pc_start = None
                            pc_seen.clear()

                    # — PC-mode live volume & exit —
                    if pc_mode:
                        if res.multi_hand_landmarks and res.multi_handedness:
                            for hh, lm_set in zip(res.multi_handedness, res.multi_hand_landmarks):
                                if hh.classification[0].label == "Right":
                                    lm = lm_set.landmark
                                    h,w = frame.shape[:2]
                                    x1 = int(lm[mp_hands.HandLandmark.THUMB_TIP].x * w)
                                    y1 = int(lm[mp_hands.HandLandmark.THUMB_TIP].y * h)
                                    x2 = int(lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * w)
                                    y2 = int(lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * h)
                                    dist = math.hypot(x2-x1, y2-y1)

                                    MIN_DIST, MAX_DIST = 20, 70
                                    pct = int(np.clip((dist-MIN_DIST)/(MAX_DIST-MIN_DIST), 0, 1)*(100))

                                    vol_buffer.append(pct)
                                    if len(vol_buffer) > 5:
                                        vol_buffer.pop(0)
                                    smoothed_pct = int(sum(vol_buffer)/len(vol_buffer))

                                    last = vol_state["last"]
                                    if AUDIO_CMD and (last is None or abs(smoothed_pct-last) >= 2):
                                        try:
                                            subprocess.run(
                                                [AUDIO_CMD, *AUDIO_ARGS(smoothed_pct)],
                                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                                            )
                                        except FileNotFoundError:
                                            pass
                                        vol_state["last"] = smoothed_pct
                                    break

                        # exit PC mode by roll
                        Lr = rolls.get("Left", 0)
                        Rr = rolls.get("Right", 0)
                        if PC_EXIT_L[0] <= Lr <= PC_EXIT_L[1] and PC_EXIT_R[0] <= Rr <= PC_EXIT_R[1]:
                            pc_mode = False
                            print("<<< Exited PC mode")
                            spawn_notification("Exited PC mode")
                            continue

                    # — Classic mode & desktop loop —
                    if not pc_mode and "Left" in statuses and "Right" in statuses:
                        Ls, Rs = statuses["Left"], statuses["Right"]
                        if not in_mode and Ls == ENTER_PATTERN and Rs == ENTER_PATTERN:
                            in_mode = True
                            desktop_loop = False
                            print(">>> Entered classic mode")
                            spawn_notification("Entered classic mode")

                        elif in_mode and not desktop_loop and Ls == MINIMIZE_PATTERN and Rs == MINIMIZE_PATTERN:
                            desktop_loop = True
                            print(">>> Starting desktop loop")
                            spawn_notification("Desktop loop started")

                        elif desktop_loop and Ls == RESTORE_L and Rs == RESTORE_R:
                            desktop_loop = False
                            restore_desktop()
                            print(">>> Restored windows")
                            spawn_notification("Windows restored")

                        elif in_mode and Ls == EXIT_PATTERN and Rs == EXIT_PATTERN:
                            in_mode = False
                            desktop_loop = False
                            restore_desktop()
                            print("<<< Exited classic mode")
                            spawn_notification("Exited classic mode")

                    if desktop_loop:
                        show_desktop()

                    if SHOW_WINDOW:
                        cv2.imshow('Combined', frame)


                else:
                    # no hands => start miss timer
                    if hand_miss_since is None:
                        hand_miss_since = now
                    elif now - hand_miss_since > SWITCH_DELAY:
                        mode = 'face'
                        face_miss_since = None
                        print("🔄 Switching to FACE mode")
                    if SHOW_WINDOW:
                        cv2.imshow('Combined', frame)


        # Quit key
        if SHOW_WINDOW and (cv2.waitKey(1) & 0xFF == ord('q')):
            break


finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
