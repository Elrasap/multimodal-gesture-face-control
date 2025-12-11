#!/usr/bin/env python3
import cv2
import mediapipe as mp
import numpy as np
import math

# MediaPipe Hands setup
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
mp_draw = mp.solutions.drawing_utils

# Landmark indices for the palm plane test
WRIST        = mp_hands.HandLandmark.WRIST.value
INDEX_MCP    = mp_hands.HandLandmark.INDEX_FINGER_MCP.value
PINKY_MCP    = mp_hands.HandLandmark.PINKY_MCP.value

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # mirror and convert
        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res   = hands.process(rgb)

        if res.multi_hand_landmarks:
            for handedness, lm_set in zip(res.multi_handedness, res.multi_hand_landmarks):
                label = handedness.classification[0].label  # "Left" or "Right"
                lm    = lm_set.landmark

                # Extract 3D points
                w  = lm[WRIST]
                i5 = lm[INDEX_MCP]
                p17= lm[PINKY_MCP]

                # Build vectors in palm plane
                v1 = np.array([i5.x - w.x,  i5.y - w.y,  i5.z - w.z])
                v2 = np.array([p17.x - w.x, p17.y - w.y, p17.z - w.z])

                # Normal via cross product
                n = np.cross(v1, v2)

                # Determine palm vs back
                if n[2] > 0:
                    orientation = "Palm facing camera"
                else:
                    orientation = "Back of hand facing camera"

                # Compute in‐plane roll
                proj = np.array([p17.x - i5.x, p17.y - i5.y])
                roll = math.degrees(math.atan2(proj[1], proj[0]))

                print(f"{label} hand: {orientation}, roll = {roll:.1f}°")

                # Draw landmarks
                mp_draw.draw_landmarks(frame, lm_set, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Hand Orientation (both hands)", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord('q')):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
