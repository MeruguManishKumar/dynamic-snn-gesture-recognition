# realtime.py — Fixed and cleaned for your project
# Usage: python realtime.py
# Expects:
#  - model.py containing TemporalSNN (same signature used in train.py)
#  - ttfs_encoder.normalize_landmarks and landmarks_to_ttfs
#  - a saved checkpoint 'dynamic_snn_model_best.pth' or 'dynamic_snn_model_final.pth'
#  - OpenCV and MediaPipe installed for webcam hand detection
#  - gTTS and playsound for speech (optional — script will try to use them)
#
# Notes:
#  - Keep REPRESENTATION the same as used during training ('full' or 'summary').
#  - Adjust T, SEQ_MAX_FRAMES, CAMERA_INDEX if required.

import os
import sys
import time
import tempfile
import atexit
from collections import deque
import threading

import numpy as np
import torch
import torch.nn.functional as F
import cv2

# speech imports (optional)
try:
    from gtts import gTTS
    from playsound import playsound
    SPEECH_AVAILABLE = True
except Exception:
    SPEECH_AVAILABLE = False

# local imports
try:
    from model import TemporalSNN
except Exception as e:
    print("Error importing TemporalSNN from model.py:", e)
    raise

try:
    from ttfs_encoder import normalize_landmarks, landmarks_to_ttfs
except Exception as e:
    print("Error importing ttfs utilities (normalize_landmarks, landmarks_to_ttfs):", e)
    raise

# mediapipe for hand detection
USE_MEDIAPIPE = True
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
except Exception:
    USE_MEDIAPIPE = False
    print("Mediapipe not available. Please install 'mediapipe' for webcam landmark detection.")
    sys.exit(1)

# try to import dataset discovery to get canonical labels fallback
try:
    from dataset import DynamicGestureDataset
except Exception:
    DynamicGestureDataset = None

# ---- CONFIG ----
CHECKPOINT_CANDIDATES = ["dynamic_snn_model_best.pth", "dynamic_snn_model_final.pth"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAMERA_INDEX = 0
T = 16                # must match training TTFS T
C = 63
SEQ_MAX_FRAMES = 16   # number of frames kept in buffer
REPRESENTATION = "full"  # 'full' or 'summary' — MUST match model
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
MIN_FRAMES_TO_PREDICT = 5   # require at least this many frames for prediction
CONF_THRESHOLD = 0.20       # minimal confidence to update prediction
SPEAK_CONF_DELTA = 0.10     # speak if confidence rises by this much
SPEECH_COOLDOWN = 2.0       # seconds before repeating the same label
IDLE_RESET_FRAMES = 20      # clear prediction after this many no-hand frames
# -----------------

def load_checkpoint_and_labels(model_cls, device):
    ckpt_path = None
    for c in CHECKPOINT_CANDIDATES:
        if os.path.exists(c):
            ckpt_path = c
            break
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found. Expected one of: {CHECKPOINT_CANDIDATES}")

    ckpt = torch.load(ckpt_path, map_location=device)
    label_map = None
    if isinstance(ckpt, dict) and 'label_map' in ckpt:
        label_map = ckpt['label_map']

    if REPRESENTATION == 'full':
        input_dim = T * C
    else:
        input_dim = 2 * C

    num_classes = len(label_map) if label_map else None
    if num_classes is None:
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            sd = ckpt['model_state_dict']
            last_linear_shape = None
            for k, v in sd.items():
                if k.endswith("weight") and v.ndim == 2:
                    last_linear_shape = v.shape
            if last_linear_shape is not None:
                num_classes = int(last_linear_shape[0])
        if num_classes is None:
            raise RuntimeError("Cannot infer num_classes from checkpoint or label_map. Provide a checkpoint with 'label_map' or a model where final linear is inferable.")

    model = model_cls(input_dim=input_dim, hidden_dim=HIDDEN_DIM, num_classes=num_classes,
                      num_layers=NUM_LAYERS, dropout=DROPOUT).to(device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        # assume checkpoint is state_dict
        model.load_state_dict(ckpt)

    model.eval()
    return model, label_map, ckpt_path

def frame_landmarks_from_mediapipe(results):
    # returns flattened 126-array (2 hands * 21*3) or None
    if not results.multi_hand_landmarks:
        return None

    all_landmarks = np.zeros(126, dtype=np.float32)
    for i, hand_landmarks in enumerate(results.multi_hand_landmarks[:2]):
        coords = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        start_idx = i * 63
        end_idx = start_idx + 63
        all_landmarks[start_idx:end_idx] = coords
    return all_landmarks

def frame_to_ttfs_from_landmark_arr(landmark_arr, T_local=T):
    """
    Input: landmark_arr length 63 or 126. Use single-hand (last half if 126).
    Returns TTFS spikes shape (T_local, 63) or None.
    """
    try:
        if landmark_arr is None:
            return None
        arr = np.array(landmark_arr, dtype=np.float32)
        if arr.size == 126:
            # choose second hand (common for right-hand dominance) — change if needed
            arr = arr[63:]
        if arr.size != 63:
            return None
        norm = normalize_landmarks(arr)
        spikes = landmarks_to_ttfs(norm, T=T_local)
        if spikes is None:
            return None
        spikes = spikes.astype(np.float32)
        if spikes.shape != (T_local, 63):
            return None
        return spikes
    except Exception:
        return None

def seq_to_model_input(seq_spikes):
    """
    seq_spikes: np.array (F, T, C)
    returns tensor (1, F, feat_dim) on DEVICE
    """
    arr = torch.from_numpy(seq_spikes).unsqueeze(0)  # (1, F, T, C)
    if REPRESENTATION == 'full':
        B, F, Tt, Cc = arr.shape
        seq_inputs = arr.view(B, F, Tt * Cc)
    else:
        sum_feat = arr.sum(dim=2)
        max_feat = arr.max(dim=2).values
        seq_inputs = torch.cat([sum_feat, max_feat], dim=2)
    return seq_inputs.to(DEVICE)

def predict_from_sequence(model, seq_spikes):
    """
    Returns (pred_idx, confidence, probs_vector)
    """
    model.eval()
    with torch.no_grad():
        inp = seq_to_model_input(seq_spikes)
        lengths = torch.tensor([seq_spikes.shape[0]], dtype=torch.long).to(DEVICE)
        try:
            outputs = model(inp, lengths)
        except TypeError:
            outputs = model(inp)
        probs = F.softmax(outputs, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx])
        return pred_idx, conf, probs

def pretty_label_map(label_map):
    if label_map is None:
        return {}
    if isinstance(label_map, dict):
        inv = {int(v): k for k, v in label_map.items()}
        return inv
    return {}

# Speech helper
def init_speech_tempdir():
    temp_dir = os.path.join(tempfile.gettempdir(), 'gesture_tts')
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir

def cleanup_speech_tempdir(temp_dir):
    try:
        for f in os.listdir(temp_dir):
            try:
                os.remove(os.path.join(temp_dir, f))
            except:
                pass
        try:
            os.rmdir(temp_dir)
        except:
            pass
    except:
        pass

def speak_text(text, temp_dir):
    if not SPEECH_AVAILABLE:
        return
    try:
        filename = os.path.join(temp_dir, f"speech_{int(time.time()*1000)}.mp3")
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(filename)
        # play without blocking main thread - playsound blocks, so run here (caller should start thread)
        playsound(filename)
    except Exception:
        pass
    finally:
        try:
            if os.path.exists(filename):
                os.remove(filename)
        except:
            pass

def main():
    global REPRESENTATION, SEQ_MAX_FRAMES
    REPRESENTATION = REPRESENTATION  # unchanged unless changed above
    SEQ_MAX_FRAMES = SEQ_MAX_FRAMES

    # load model
    print("Loading model...")
    try:
        model, label_map_raw, ckpt_path = load_checkpoint_and_labels(TemporalSNN, DEVICE)
        print("Loaded checkpoint:", ckpt_path)
    except Exception as e:
        print("Failed to load checkpoint:", e)
        if DynamicGestureDataset is None:
            raise
        ds = DynamicGestureDataset()
        if len(ds.label_map) == 0:
            raise RuntimeError("No label_map in checkpoint and DynamicGestureDataset discovered no labels.")
        label_map_raw = ds.label_map
        num_classes = len(label_map_raw)
        input_dim = (T * C) if REPRESENTATION == 'full' else (2 * C)
        model = TemporalSNN(input_dim=input_dim, hidden_dim=HIDDEN_DIM,
                            num_classes=num_classes, num_layers=NUM_LAYERS, dropout=DROPOUT).to(DEVICE)
        model.eval()
        print("Using fallback model + labels from dataset discovery.")

    inv_label_map = pretty_label_map(label_map_raw)
    if not inv_label_map:
        if isinstance(label_map_raw, (list, tuple)):
            inv_label_map = {i: str(label_map_raw[i]) for i in range(len(label_map_raw))}
        else:
            try:
                labels_sorted = sorted(label_map_raw.items(), key=lambda kv: kv[1])
                inv_label_map = {int(v): k for k, v in labels_sorted}
            except Exception:
                inv_label_map = {i: f"class_{i}" for i in range(32)}

    # prepare camera & mediapipe
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Cannot open camera index", CAMERA_INDEX)
        return

    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    seq_buffer = deque(maxlen=SEQ_MAX_FRAMES)
    last_prediction = ("", 0.0)
    last_spoken = ("", 0.0, 0.0)  # (label, confidence, timestamp)
    no_hand_frames = 0
    fps_time = time.time()
    frame_counter = 0

    # speech temp dir + cleanup
    temp_dir = init_speech_tempdir()
    atexit.register(lambda: cleanup_speech_tempdir(temp_dir))

    print("Starting realtime inference. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame capture failed, exiting.")
                break
            frame_counter += 1

            h, w = frame.shape[:2]
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            lm_arr = frame_landmarks_from_mediapipe(results)
            if lm_arr is not None:
                no_hand_frames = 0
                spikes = frame_to_ttfs_from_landmark_arr(lm_arr, T_local=T)
                if spikes is not None:
                    seq_buffer.append(spikes)
            else:
                no_hand_frames += 1

            # Only predict when buffer has enough frames
            if len(seq_buffer) >= MIN_FRAMES_TO_PREDICT:
                seq_np = np.stack(list(seq_buffer), axis=0)
                try:
                    pred_idx, conf, probs = predict_from_sequence(model, seq_np)
                    label = inv_label_map.get(pred_idx, f"class_{pred_idx}")

                    if conf >= CONF_THRESHOLD:
                        # Update prediction
                        # only update last_prediction when confidence is reasonably high
                        if last_prediction[0] != label or conf > last_prediction[1] + 1e-6:
                            last_prediction = (label, conf)

                        # decide whether to speak
                        speak_flag = False
                        now = time.time()
                        if last_spoken[0] != label:
                            speak_flag = True
                        elif (conf - last_spoken[1]) > SPEAK_CONF_DELTA:
                            speak_flag = True
                        elif (now - last_spoken[2]) > SPEECH_COOLDOWN:
                            speak_flag = True

                        if speak_flag and SPEECH_AVAILABLE:
                            # start speaking in background thread
                            try:
                                threading.Thread(target=speak_text, args=(label, temp_dir), daemon=True).start()
                                last_spoken = (label, conf, now)
                            except Exception:
                                pass
                except Exception:
                    pass

            # Reset prediction if idle for too long
            if no_hand_frames >= IDLE_RESET_FRAMES:
                seq_buffer.clear()
                last_prediction = ("", 0.0)
                last_spoken = ("", 0.0, last_spoken[2])

            # draw UI
            if last_prediction[1] > 0.0:
                label, conf = last_prediction
                # semi-transparent background rectangle
                overlay = frame.copy()
                cv2.rectangle(overlay, (5, 5), (420, 70), (0, 0, 0), -1)
                alpha = 0.6
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

                text = f"{label} ({conf*100:.0f}%)"
                cv2.putText(frame, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # confidence bar
                bar_x, bar_y = 10, 48
                bar_w = 300
                bar_h = 12
                filled = int(bar_w * conf)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), (0, 255, 0), -1)

            cv2.putText(frame, f"Frames: {len(seq_buffer)}/{SEQ_MAX_FRAMES}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 10), 1)

            # draw landmarks
            if results and results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # simple FPS
            if (frame_counter % 10) == 0:
                now = time.time()
                fps = 10.0 / (now - fps_time) if (now - fps_time) > 1e-6 else 0.0
                fps_time = now
                cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 10, 10), 1)

            cv2.imshow("Realtime Gesture (q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                seq_buffer.clear()
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        # cleanup tempdir
        cleanup_speech_tempdir(temp_dir)

if __name__ == "__main__":
    main()
