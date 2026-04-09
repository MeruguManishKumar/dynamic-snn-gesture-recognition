"""
server.py
-----------
Lightweight Flask server that exposes gesture prediction over HTTP
without modifying the existing realtime.py pipeline. It reuses the
same model-loading and preprocessing utilities, so you can keep
running realtime.py from the CLI while also experimenting with a
web-based UI that POSTs frames to /predict.
"""

import atexit
import base64
import io
import time
from collections import deque

import cv2
import numpy as np
from flask import Flask, jsonify, request

from model import TemporalSNN
from realtime import (
    CONF_THRESHOLD,
    DEVICE,
    SEQ_MAX_FRAMES,
    frame_landmarks_from_mediapipe,
    frame_to_ttfs_from_landmark_arr,
    load_checkpoint_and_labels,
    mp_hands,
    predict_from_sequence,
    pretty_label_map,
)

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def _load_model_and_labels():
    model, label_map_raw, ckpt_path = load_checkpoint_and_labels(TemporalSNN, DEVICE)
    print(f"[server] Loaded checkpoint: {ckpt_path}")

    inv_label_map = pretty_label_map(label_map_raw)
    if not inv_label_map and label_map_raw:
        if isinstance(label_map_raw, (list, tuple)):
            inv_label_map = {i: str(label_map_raw[i]) for i in range(len(label_map_raw))}
        elif isinstance(label_map_raw, dict):
            try:
                inv_label_map = {int(v): k for k, v in label_map_raw.items()}
            except Exception:
                pass
    if not inv_label_map:
        inv_label_map = {i: f"class_{i}" for i in range(32)}
    return model, inv_label_map


model, INV_LABEL_MAP = _load_model_and_labels()
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

seq_buffer = deque(maxlen=SEQ_MAX_FRAMES)
last_result = {"label": "", "confidence": 0.0, "timestamp": 0.0}
SERVER_MIN_FRAMES = 3  # fewer frames needed for quicker web feedback


def decode_frame_b64(frame_b64: str):
    """Decode base64-encoded image (optionally with data URL prefix) to BGR numpy array."""
    if frame_b64.startswith("data:"):
        frame_b64 = frame_b64.split(",", 1)[-1]
    img_bytes = base64.b64decode(frame_b64)
    buffer = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return img


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "frames_in_buffer": len(seq_buffer)})


@app.route("/reset", methods=["POST"])
def reset():
    seq_buffer.clear()
    last_result.update({"label": "", "confidence": 0.0, "timestamp": 0.0})
    return jsonify({"status": "reset"})


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict_api():
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True) or {}
    frame_b64 = payload.get("frame")
    if not frame_b64:
        return jsonify({"error": "Missing 'frame' field (base64 image)."}), 400

    img_bgr = decode_frame_b64(frame_b64)
    if img_bgr is None:
        return jsonify({"error": "Unable to decode image."}), 400

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    lm_arr = frame_landmarks_from_mediapipe(results)
    if lm_arr is not None:
        spikes = frame_to_ttfs_from_landmark_arr(lm_arr)
        if spikes is not None:
            seq_buffer.append(spikes)

    response = {
        "frames_collected": len(seq_buffer),
        "label": last_result["label"],
        "confidence": last_result["confidence"],
        "status": "collecting" if len(seq_buffer) < SERVER_MIN_FRAMES else "predicting",
    }

    if len(seq_buffer) < SERVER_MIN_FRAMES:
        return jsonify(response)

    try:
        seq_np = np.stack(list(seq_buffer), axis=0)
        pred_idx, conf, _ = predict_from_sequence(model, seq_np)
        label = INV_LABEL_MAP.get(pred_idx, f"class_{pred_idx}")

        if conf >= CONF_THRESHOLD:
            last_result.update({"label": label, "confidence": conf, "timestamp": time.time()})
            response.update(
                {
                    "label": label,
                    "confidence": conf,
                    "status": "ok",
                }
            )
        else:
            response.update({"status": "low_confidence"})
    except Exception as exc:
        response.update({"status": "error", "error": str(exc)})
        return jsonify(response), 500

    return jsonify(response)


@atexit.register
def _cleanup():
    hands.close()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
