"""
Sign Language Recognition — Phase 1 (static alphabet / handshapes)
===================================================================
Pipeline: MediaPipe HandLandmarker → normalização → RandomForest → overlay.

Requirements:
    pip install mediapipe opencv-python scikit-learn numpy joblib

Workflow típico:
    1. Corre o script.
    2. Carrega em [C] para entrar em modo COLLECT.
    3. Carrega numa tecla A-Z (ou 0-9) para definir a label atual.
    4. Faz o gesto e carrega [SPACE] várias vezes (~30-50 amostras por classe,
       variando ângulo e distância).
    5. Repete para todas as classes do teu alfabeto.
    6. Carrega [T] para treinar o modelo.
    7. Carrega [P] para entrar em modo PREDICT — vê a transcrição em tempo real.
    8. [W] guarda dataset+modelo em disco; [O] carrega-os de volta.

Controles:
    Q / ESC  - Quit
    C        - Toggle COLLECT mode
    P        - Toggle PREDICT mode
    A-Z, 0-9 - Selecionar label atual (em COLLECT)
    SPACE    - Capturar amostra (em COLLECT)
    X        - Limpar amostras da label atual
    T        - Treinar modelo
    W        - Guardar dataset + modelo
    O        - Carregar dataset + modelo
    F        - Toggle FPS
    L        - Toggle landmark IDs
    S        - Screenshot
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import time
import os
import threading
import urllib.request
import json
from collections import deque, Counter
from pathlib import Path

# scikit-learn para o classificador estático
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# ── Model paths ───────────────────────────────────────────────────────────────
MODEL_PATH    = "hand_landmarker.task"
MODEL_URL     = ("https://storage.googleapis.com/mediapipe-models/"
                 "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
DATASET_FILE  = "sign_dataset.json"
CLF_FILE      = "sign_clf.joblib"

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading model → {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# ── Hand topology ─────────────────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]
FINGER_TIPS = {4: "Thumb", 8: "Index", 12: "Middle", 16: "Ring", 20: "Pinky"}

# ── Feature extraction ───────────────────────────────────────────────────────
def extract_features(hand_lm, handedness_label: str) -> np.ndarray:
    """
    Converte 21 landmarks em vetor 64-dim invariante a translação e escala.

    - Translação: origem no wrist (ponto 0).
    - Escala: divide pela maior norma dos 21 pontos.
    - Espelhamento: se for mão esquerda, espelha em X para que esquerda e direita
      partilhem o mesmo espaço de features. (Remove se quiseres tratá-las como
      classes diferentes.)
    - Concatena 1 feature de handedness no fim (0=Right, 1=Left).
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm], dtype=np.float32)
    pts -= pts[0]                                  # wrist origin
    if handedness_label == "Left":
        pts[:, 0] *= -1                            # espelha em X
    norm = np.linalg.norm(pts, axis=1).max()
    if norm > 1e-6:
        pts /= norm
    feats = pts.flatten()                          # 63
    feats = np.append(feats, 0.0 if handedness_label == "Right" else 1.0)
    return feats.astype(np.float32)

# ── Dataset / model state ────────────────────────────────────────────────────
class SignStore:
    def __init__(self):
        self.samples: dict[str, list[list[float]]] = {}
        self.clf: RandomForestClassifier | None = None
        self.encoder: LabelEncoder | None = None

    def add(self, label: str, feats: np.ndarray):
        self.samples.setdefault(label, []).append(feats.tolist())

    def clear(self, label: str):
        self.samples.pop(label, None)

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.samples.items()}

    def train(self) -> str:
        if len(self.samples) < 2:
            return "Need at least 2 classes."
        X, y = [], []
        for label, items in self.samples.items():
            X.extend(items)
            y.extend([label] * len(items))
        X = np.asarray(X, dtype=np.float32)
        self.encoder = LabelEncoder().fit(y)
        y_enc = self.encoder.transform(y)
        self.clf = RandomForestClassifier(
            n_estimators=300, max_depth=None, n_jobs=-1, random_state=42,
        )
        self.clf.fit(X, y_enc)
        score = self.clf.score(X, y_enc)
        return f"Trained on {len(X)} samples / {len(self.samples)} classes. Train acc={score:.3f}"

    def predict(self, feats: np.ndarray) -> tuple[str, float] | None:
        if self.clf is None or self.encoder is None:
            return None
        proba = self.clf.predict_proba([feats])[0]
        idx = int(np.argmax(proba))
        return self.encoder.inverse_transform([idx])[0], float(proba[idx])

    def save(self):
        Path(DATASET_FILE).write_text(json.dumps(self.samples))
        if self.clf is not None and self.encoder is not None:
            joblib.dump({"clf": self.clf, "encoder": self.encoder}, CLF_FILE)

    def load(self) -> str:
        msg = []
        if Path(DATASET_FILE).exists():
            self.samples = json.loads(Path(DATASET_FILE).read_text())
            msg.append(f"dataset ({sum(len(v) for v in self.samples.values())} samples)")
        if Path(CLF_FILE).exists():
            data = joblib.load(CLF_FILE)
            self.clf, self.encoder = data["clf"], data["encoder"]
            msg.append("model")
        return "Loaded: " + ", ".join(msg) if msg else "Nothing to load."

# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_hand(frame, hand_lm, label, show_ids):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (180, 180, 180), 2, cv2.LINE_AA)
    for i, (cx, cy) in enumerate(pts):
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), cv2.FILLED)
        if show_ids:
            cv2.putText(frame, str(i), (cx + 4, cy - 4),
                        cv2.FONT_HERSHEY_PLAIN, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
    for tip_id in FINGER_TIPS:
        cx, cy = pts[tip_id]
        cv2.circle(frame, (cx, cy), 8, (0, 255, 180), cv2.FILLED)
    wx, wy = pts[0]
    cv2.putText(frame, label, (wx - 30, wy + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2, cv2.LINE_AA)

def draw_banner(frame, text, y_start=0, bg=(30, 30, 30), alpha=0.6):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_start), (w, y_start + 36), bg, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.putText(frame, text, (10, y_start + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)

def draw_transcription(frame, text):
    """Caixa grande no topo com a transcrição acumulada."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text[-60:], (15, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 180), 2, cv2.LINE_AA)

# ── Async result ──────────────────────────────────────────────────────────────
latest_result = None
result_lock   = threading.Lock()

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    with result_lock:
        latest_result = result

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ensure_model()
    store = SignStore()

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.6,
        result_callback=result_callback,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Estado da app
    mode          = "LIVE"          # LIVE | COLLECT | PREDICT
    current_label = "A"
    show_fps      = True
    show_ids      = False
    last_pred     = ""
    last_pred_ts  = 0.0
    transcription = ""
    pred_buffer   = deque(maxlen=8)   # suavização: voto maioritário
    CONF_THRESH   = 0.75
    HOLD_SECONDS  = 0.7               # tempo a manter o sinal para ser "commited"
    last_commit_ts = 0.0
    prev_time     = time.time()

    with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            ts = int(time.time() * 1000)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            landmarker.detect_async(mp_image, ts)

            with result_lock:
                result = latest_result

            num_hands = 0
            primary_feats = None
            primary_label = None

            if result and result.hand_landmarks:
                num_hands = len(result.hand_landmarks)
                # usa a primeira mão detetada como input do classificador
                hand_lm    = result.hand_landmarks[0]
                hd_label   = result.handedness[0][0].display_name
                primary_feats = extract_features(hand_lm, hd_label)
                primary_label = hd_label
                for hand_lm, handedness in zip(result.hand_landmarks, result.handedness):
                    draw_hand(frame, hand_lm, handedness[0].display_name, show_ids)

            # Predição em modo PREDICT
            if mode == "PREDICT" and primary_feats is not None:
                pred = store.predict(primary_feats)
                if pred is not None:
                    label, conf = pred
                    if conf >= CONF_THRESH:
                        pred_buffer.append(label)
                        # voto maioritário
                        most_common, count = Counter(pred_buffer).most_common(1)[0]
                        if count >= 5:
                            now = time.time()
                            if (most_common != last_pred or
                                now - last_commit_ts > HOLD_SECONDS):
                                # commit do caractere
                                if most_common == "_SPACE_":
                                    transcription += " "
                                elif most_common == "_DEL_":
                                    transcription = transcription[:-1]
                                else:
                                    transcription += most_common
                                last_pred = most_common
                                last_commit_ts = now
                        cv2.putText(frame, f"{label}  {conf*100:.0f}%",
                                    (15, 110), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9, (0, 255, 255), 2, cv2.LINE_AA)

            # FPS
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-9)
            prev_time = now

            # Banner de estado
            counts = store.counts()
            n_total = sum(counts.values())
            status = f"MODE:{mode}  LABEL:'{current_label}' ({counts.get(current_label,0)})  classes:{len(counts)} samples:{n_total}  hands:{num_hands}"
            if show_fps:
                status += f"  fps:{fps:.0f}"
            draw_banner(frame, status)

            if mode == "PREDICT":
                draw_transcription(frame, "▶ " + transcription)

            h, w = frame.shape[:2]
            cv2.putText(frame,
                        "Q:Quit C:Collect P:Predict SPACE:Sample T:Train W:Save O:Load X:ClearLabel",
                        (10, h - 8), cv2.FONT_HERSHEY_PLAIN, 0.9,
                        (130, 130, 130), 1, cv2.LINE_AA)

            cv2.imshow("Sign Language", frame)

            # Input
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                mode = "COLLECT" if mode != "COLLECT" else "LIVE"
            elif key == ord("p"):
                if store.clf is None:
                    print("Model not trained yet. Press T to train.")
                else:
                    mode = "PREDICT" if mode != "PREDICT" else "LIVE"
                    pred_buffer.clear()
            elif key == ord("t"):
                msg = store.train()
                print("[TRAIN]", msg)
            elif key == ord("w"):
                store.save()
                print("[SAVE] dataset + model")
            elif key == ord("o"):
                print("[LOAD]", store.load())
            elif key == ord("x"):
                store.clear(current_label)
                print(f"[CLEAR] '{current_label}'")
            elif key == ord("f"):
                show_fps = not show_fps
            elif key == ord("l"):
                show_ids = not show_ids
            elif key == ord(" "):
                if mode == "COLLECT" and primary_feats is not None:
                    store.add(current_label, primary_feats)
                    print(f"[ADD] '{current_label}' total={len(store.samples[current_label])}")
            elif key == ord("s"):
                os.makedirs("screenshots", exist_ok=True)
                fname = f"screenshots/sl_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"[SHOT] {fname}")
            else:
                # Letras A-Z e dígitos 0-9 → set label atual (só faz sentido em COLLECT)
                ch = chr(key).upper() if 32 <= key < 127 else ""
                if ch.isalnum() and len(ch) == 1:
                    current_label = ch

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()