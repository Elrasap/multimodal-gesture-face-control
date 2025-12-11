import os
import cv2
import numpy as np
from glob import glob

# ——— Configuration ———
SAVE_DIR   = '/home/elrasap/programmieren/Handgestures/door_dataset'
THRESHOLD  = 0.6   # match confidence threshold: 0–1
SCALE_STEP = 0.1   # optional pyramid scaling
# ————————————————————

# Ensure save dir exists
os.makedirs(SAVE_DIR, exist_ok=True)

# Discover existing captures so we can auto‐increment filenames
existing = sorted(glob(os.path.join(SAVE_DIR, 'det_*.jpg')))
def next_idx():
    if not existing:
        return 0
    nums = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in existing]
    return max(nums) + 1

# Load both door_*.jpg and user_*.jpg as templates
template_paths = sorted(
    glob(os.path.join(SAVE_DIR, 'door_*.jpg')) +
    glob(os.path.join(SAVE_DIR, 'user_*.jpg'))
)
templates = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in template_paths]
templates = [tpl for tpl in templates if tpl is not None]

if not templates:
    print(f"No templates found in '{SAVE_DIR}'. Capture some with your other script first.")
    exit(1)

print(f"Loaded {len(templates)} templates. Press 'c' to capture when door is detected, 'q' to quit.")

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit(1)

count = next_idx()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best_score = -1
    best_loc   = None
    best_size  = None

    # Template-match each at different scales
    for tpl in templates:
        th, tw = tpl.shape[:2]
        for scale in np.arange(1.0, 0.5, -SCALE_STEP):
            resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            if resized.shape[0] < th or resized.shape[1] < tw:
                continue
            res = cv2.matchTemplate(resized, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = max_val
                best_loc   = (int(max_loc[0]/scale), int(max_loc[1]/scale))
                best_size  = (int(tw/scale), int(th/scale))

    # Draw detection
    disp = frame.copy()
    if best_score >= THRESHOLD and best_loc is not None:
        x, y = best_loc
        w, h = best_size
        cv2.rectangle(disp, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(disp, f"{best_score:.2f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow('Door Detection (Template)', disp)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        # on 'c' press, if a detection exists, save it
        if best_score >= THRESHOLD and best_loc is not None:
            crop = frame[y:y+h, x:x+w]
            fname = os.path.join(SAVE_DIR, f"det_{count:03d}.jpg")
            cv2.imwrite(fname, crop)
            print(f"[CAPTURED] Saved {fname}")
            count += 1
        else:
            print("[INFO] No valid detection to capture.")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
