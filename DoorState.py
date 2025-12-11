import os
import cv2
import numpy as np
from glob import glob
import joblib
from collections import deque, Counter
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ————— Configuration —————
SAVE_DIR           = '/home/elrasap/programmieren/Handgestures/door_dataset'
MODEL_PATH         = os.path.join(SAVE_DIR, 'door_state_svm.pkl')

# ORB detection
ORB_FEATURES       = 500
MATCH_RATIO        = 0.75    # Lowe’s ratio test
MIN_MATCH_COUNT    = 15      # minimum good matches

# HOG classifier
IMAGE_SIZE         = (64, 128)
HOG_PARAMS         = {
    'winSize':     (64,128),
    'blockSize':   (16,16),
    'blockStride': (8,8),
    'cellSize':    (8,8),
    'nbins':       9
}
OPEN_RANGES        = [(28,135), (146,186), (192,224)]

# Smoothing
SMOOTHING_WINDOW   = 10
MARGIN_THRESHOLD   = 0.5
# ——————————————————————

def label_from_fname(fname):
    idx = int(os.path.basename(fname).split('_')[1].split('.')[0])
    for lo, hi in OPEN_RANGES:
        if lo <= idx <= hi:
            return 'open'
    return 'closed'

def make_hog():
    return cv2.HOGDescriptor(
        _winSize=HOG_PARAMS['winSize'],
        _blockSize=HOG_PARAMS['blockSize'],
        _blockStride=HOG_PARAMS['blockStride'],
        _cellSize=HOG_PARAMS['cellSize'],
        _nbins=HOG_PARAMS['nbins']
    )

def extract_hog(hog, img):
    gray = cv2.cvtColor(cv2.resize(img, IMAGE_SIZE), cv2.COLOR_BGR2GRAY)
    return hog.compute(gray).flatten()

def load_and_train_svm():
    os.makedirs(SAVE_DIR, exist_ok=True)
    paths = sorted(glob(os.path.join(SAVE_DIR, 'det_*.jpg')))
    imgs, labels = [], []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            imgs.append(img)
            labels.append(label_from_fname(p))

    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading SVM from {MODEL_PATH}")
        return joblib.load(MODEL_PATH)

    if len(imgs) < 5:
        raise RuntimeError(f"Need ≥5 samples to train, found {len(imgs)}")

    print("[INFO] Training SVM…")
    hog = make_hog()
    X = np.vstack([extract_hog(hog, im) for im in imgs])
    y = np.array(labels)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = LinearSVC(max_iter=5000)
    clf.fit(Xtr, ytr)

    yp = clf.predict(Xte)
    print(f"Acc: {accuracy_score(yte,yp):.2f}")
    print(classification_report(yte,yp))

    joblib.dump(clf, MODEL_PATH)
    print(f"[INFO] Saved SVM to {MODEL_PATH}")
    return clf

def load_orb_templates():
    paths = sorted(glob(os.path.join(SAVE_DIR, 'det_*.jpg')) +
                   glob(os.path.join(SAVE_DIR, 'user_*.jpg')))
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    tpl_data = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        kp, des = orb.detectAndCompute(img, None)
        if des is None: continue
        tpl_data.append((img.shape[::-1], kp, des))
    if not tpl_data:
        raise RuntimeError("No ORB templates found in dataset")
    return tpl_data

def detect_orb(frame, tpl_data):
    try:
        orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
        bf  = cv2.BFMatcher(cv2.NORM_HAMMING)
        gray= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp_f, des_f = orb.detectAndCompute(gray, None)
        if des_f is None:
            return None

        best = (None, 0)
        best_matches = None

        for i, (size, kp_t, des_t) in enumerate(tpl_data):
            matches = bf.knnMatch(des_t, des_f, k=2)
            good = [m for m,n in matches if m.distance < MATCH_RATIO * n.distance]
            if len(good) > best[1]:
                best = (i, len(good))
                best_matches = (kp_t, kp_f, good)

        if best[1] < MIN_MATCH_COUNT:
            return None

        kp_t, kp_f, good = best_matches
        pts_t = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        pts_f = np.float32([kp_f[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H, mask = cv2.findHomography(pts_t, pts_f, cv2.RANSAC, 5.0)
        if H is None:
            return None

        w, h = tpl_data[best[0]][0]
        corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        tr = cv2.perspectiveTransform(corners, H)
        xs, ys = tr[:,0,0], tr[:,0,1]
        return (int(xs.min()), int(ys.min()),
                int(xs.max()-xs.min()), int(ys.max()-ys.min()))
    except Exception as e:
        # any ORB error, just skip detection
        print(f"[WARN] detect_orb error: {e}")
        return None

def main():
    # 1) Train/load SVM
    try:
        svm = load_and_train_svm()
    except Exception as e:
        print(f"[ERROR] SVM setup failed: {e}")
        return
    hog = make_hog()

    # 2) Load ORB templates
    try:
        tpl_data = load_orb_templates()
    except Exception as e:
        print(f"[ERROR] ORB templates failed: {e}")
        return

    # 3) Webcam setup
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return

    # 4) Prepare capture index
    existing = sorted(glob(os.path.join(SAVE_DIR, 'det_*.jpg')))
    idxs = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in existing]
    next_idx = max(idxs, default=-1) + 1

    # 5) Smoothing buffer
    buffer = deque(maxlen=SMOOTHING_WINDOW)
    current_display = 'UNKNOWN'

    print("Press 'c' to capture current detection, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed, retrying...")
            continue

        disp = frame.copy()
        rect = detect_orb(frame, tpl_data)

        if rect:
            x,y,w_,h_ = rect
            cv2.rectangle(disp, (x,y), (x+w_,y+h_), (0,255,0), 2)

            # classification with margin + smoothing
            try:
                crop = frame[y:y+h_, x:x+w_]
                feat = extract_hog(hog, crop)
                margin = svm.decision_function([feat])[0]
                if abs(margin) > MARGIN_THRESHOLD:
                    raw = 'OPEN' if margin>0 else 'CLOSED'
                else:
                    raw = current_display
                buffer.append(raw)
                most, cnt = Counter(buffer).most_common(1)[0]
                if cnt > SMOOTHING_WINDOW//2:
                    current_display = most
                cv2.putText(disp, f"{current_display} ({margin:.2f})",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            except Exception as e:
                print(f"[WARN] classify error: {e}")
        else:
            # no door detected
            cv2.putText(disp, "NO DOOR", (20,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

        cv2.imshow('Door State (Stable)', disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            if rect:
                fn = os.path.join(SAVE_DIR, f"det_{next_idx:03d}.jpg")
                cv2.imwrite(fn, frame[y:y+h_, x:x+w_])
                print(f"[CAPTURED] {fn}")
                next_idx += 1
            else:
                print("[INFO] No door to capture.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
