# dataset.py
"""
Robust dataset loader for static and dynamic hand-gesture data.

Improved auto-discovery:
- Cleans filenames & folder names by removing timestamps, 'sample' tokens, numeric-only tokens,
  and common separators, producing canonical gesture names like 'come here', 'want food', etc.
- Keeps previous robustness: TTFS conversion, augmentation toggle, shape handling.
"""
import os
import math
import random
import re
from typing import List, Tuple

import numpy as np
from ttfs_encoder import normalize_landmarks, landmarks_to_ttfs

# --------------- Utilities ---------------
def clean_gesture_token(token: str) -> str:
    """
    Clean a token extracted from filename or folder:
    - Replace underscores/dashes with spaces
    - Remove timestamp-like fragments (long digits), 'sample', file indices
    - Remove leading/trailing non-alpha chars
    - Collapse multiple spaces
    Returns lowercased cleaned string.
    """
    if not token:
        return ""
    s = token.replace('_', ' ').replace('-', ' ').replace('.', ' ').strip()
    # remove tokens that are pure digits or very long digit sequences (timestamps)
    parts = s.split()
    cleaned_parts = []
    for p in parts:
        # strip non-alphanumeric ends
        p2 = re.sub(r'^[^A-Za-z]+|[^A-Za-z]+$', '', p)
        if not p2:
            continue
        # if it's 'sample' or 'frame' or 'video', skip
        if re.fullmatch(r'(?i)sample|frame|video|clip', p2):
            continue
        # skip pure digits or tokens that are long sequences of digits (dates/times)
        if re.fullmatch(r'\d+', p2) and len(p2) >= 3:
            continue
        # skip tokens that look like HHMMSS or YYYYMMDD etc (all digits handled above)
        cleaned_parts.append(p2)
    cleaned = ' '.join(cleaned_parts).lower().strip()
    # collapse multiple spaces and remove stray punctuation
    cleaned = re.sub(r'\s+', ' ', cleaned)
    cleaned = re.sub(r'[^a-z0-9 ]+', '', cleaned)
    return cleaned

# --------------- Augmentor ---------------
class HandLandmarkAugmenter:
    @staticmethod
    def random_rotation(landmarks: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
        try:
            if random.random() > 0.5:
                angle = math.radians(random.uniform(-max_angle, max_angle))
                rot = np.array([[math.cos(angle), -math.sin(angle)],
                                [math.sin(angle), math.cos(angle)]], dtype=np.float32)
                lms = landmarks.reshape(-1, 3).copy()
                xy = lms[:, :2]
                center = xy.mean(axis=0)
                xy_centered = xy - center
                xy_rot = xy_centered @ rot.T
                lms[:, :2] = xy_rot + center
                return lms.reshape(-1)
        except Exception:
            pass
        return landmarks

    @staticmethod
    def random_scale(landmarks: np.ndarray, scale_range=(0.9, 1.1)) -> np.ndarray:
        try:
            if random.random() > 0.5:
                s = random.uniform(*scale_range)
                lms = landmarks.reshape(-1, 3).copy()
                center = lms[:, :2].mean(axis=0)
                lms[:, :2] = center + (lms[:, :2] - center) * s
                return lms.reshape(-1)
        except Exception:
            pass
        return landmarks

    @staticmethod
    def random_translate(landmarks: np.ndarray, max_translate: float = 0.05) -> np.ndarray:
        try:
            if random.random() > 0.5:
                tx = random.uniform(-max_translate, max_translate)
                ty = random.uniform(-max_translate, max_translate)
                lms = landmarks.reshape(-1, 3).copy()
                lms[:, 0] += tx
                lms[:, 1] += ty
                return lms.reshape(-1)
        except Exception:
            pass
        return landmarks

    @staticmethod
    def time_warp_sequence(seq: np.ndarray, warp_ratio: float = 0.1) -> np.ndarray:
        try:
            if len(seq) < 3 or random.random() > 0.5:
                return seq
            F = seq.shape[0]
            if random.random() < 0.3:
                idx = random.randrange(F)
                seq = np.insert(seq, idx, seq[idx], axis=0)
            if seq.shape[0] > 2 and random.random() < 0.2:
                idx = random.randrange(seq.shape[0])
                seq = np.delete(seq, idx, axis=0)
            return seq
        except Exception:
            return seq

# ---------------- Static Dataset ----------------
class StaticGestureDataset:
    def __init__(self, data_dir: str = "preprocessed_static", T: int = 16):
        self.data_dir = data_dir
        self.T = T
        self.samples: List[Tuple[str,int]] = []
        self.label_map = {}

        if not os.path.exists(self.data_dir):
            print(f"Warning: {self.data_dir} does not exist.")
            return

        npz_files = []
        for root, _, files in os.walk(self.data_dir):
            for f in files:
                if f.endswith(".npz"):
                    npz_files.append(os.path.join(root, f))
        if not npz_files:
            print(f"No .npz files found in {self.data_dir}")
            return

        labels = set()
        for p in npz_files:
            try:
                data = np.load(p, allow_pickle=True)
                if 'label' in data:
                    lab = data['label']
                    if hasattr(lab, 'item'):
                        lab = lab.item()
                    labels.add(lab)
            except Exception:
                continue

        self.label_map = {lab:i for i,lab in enumerate(sorted(labels))}
        for p in npz_files:
            try:
                data = np.load(p, allow_pickle=True)
                if 'label' in data:
                    lab = data['label']
                    if hasattr(lab, 'item'):
                        lab = lab.item()
                    if lab in self.label_map:
                        self.samples.append((p, self.label_map[lab]))
            except Exception:
                continue

        print(f"Loaded {len(self.samples)} static samples with {len(self.label_map)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        try:
            data = np.load(file_path, allow_pickle=True)
        except Exception:
            return np.zeros((self.T,63),dtype=np.float32), label

        if 'landmarks' in data:
            lm = np.array(data['landmarks'])
        elif 'landmark' in data:
            lm = np.array(data['landmark'])
        else:
            return np.zeros((self.T,63),dtype=np.float32), label

        try:
            if lm.ndim == 1 and lm.size == 63:
                lm = lm.reshape(21,3)
            elif lm.ndim == 2 and lm.shape == (21,3):
                pass
            elif lm.ndim == 2 and lm.shape[1] in (63,126):
                flat = lm.flatten()
                if flat.size == 63:
                    lm = flat.reshape(21,3)
                elif flat.size == 126:
                    lm = flat[-63:].reshape(21,3)
                else:
                    return np.zeros((self.T,63),dtype=np.float32), label
            else:
                return np.zeros((self.T,63),dtype=np.float32), label
        except Exception:
            return np.zeros((self.T,63),dtype=np.float32), label

        try:
            norm = normalize_landmarks(lm.flatten())
            spikes = landmarks_to_ttfs(norm, T=self.T)
            return spikes.astype(np.float32), label
        except Exception:
            return np.zeros((self.T,63),dtype=np.float32), label

# ---------------- Dynamic Dataset ----------------
class DynamicGestureDataset:
    def __init__(self, data_dir: str = "preprocessed_dynamic", T: int = 16, augment: bool = True):
        self.data_dir = data_dir
        self.T = T
        self.augment = augment
        self.train_mode = False
        self.samples: List[Tuple[str,int]] = []
        self.label_map = {}
        self.canonical_gestures = self._discover_gestures_from_dir()
        self._build_mapping()
        self._load_data()
        print(f"Loaded {len(self.samples)} samples with {len(self.label_map)} classes")

    def _discover_gestures_from_dir(self) -> List[str]:
        """
        Inspect recorded_dynamic/ and preprocessed_dynamic/ to build list of gesture names.
        Clean extracted tokens to remove timestamps, 'sample', and numeric tokens.
        """
        candidates = set()

        # from recorded_dynamic folder names
        rec_dir = "recorded_dynamic"
        if os.path.exists(rec_dir):
            for d in os.listdir(rec_dir):
                p = os.path.join(rec_dir, d)
                if os.path.isdir(p) and d.strip():
                    cleaned = clean_gesture_token(d)
                    if cleaned:
                        candidates.add(cleaned)

        # from preprocessed_dynamic file names
        pre_dir = self.data_dir
        if os.path.exists(pre_dir):
            for fname in os.listdir(pre_dir):
                if not fname.endswith(".npz"):
                    continue
                base = os.path.splitext(fname)[0]
                base_lower = base.lower()
                # try to extract meaningful prefix tokens:
                # examples handled:
                #   come_here_20251121_190351_sample_011  -> come here
                #   want_food_sample_000                 -> want food
                #   stop_20251121_191443                 -> stop
                # Strategy: split on underscores/dashes/spaces, keep initial contiguous alpha tokens
                tokens = re.split(r'[_\-\s]+', base_lower)
                # aggregate starting tokens that contain letters (ignore tokens that are long digits)
                keep = []
                for t in tokens:
                    tc = clean_gesture_token(t)
                    if not tc:
                        break
                    # stop if token is clearly a timestamp or numeric-only
                    if re.fullmatch(r'\d{3,}', t):
                        break
                    keep.append(tc)
                # join and clean
                cand = ' '.join(keep).strip()
                cand = clean_gesture_token(cand)
                if cand:
                    candidates.add(cand)

        # final cleanup: lower & sorted
        gestures = sorted([c for c in candidates if c.strip()])

        # fallback default if nothing discovered
        if not gestures:
            gestures = ['come here', 'perfect', 'stop', 'want food', 'want water']
        return gestures

    def _build_mapping(self):
        self.gesture_mapping = {}
        for g in self.canonical_gestures:
            g_clean = g.strip()
            if not g_clean:
                continue
            self.gesture_mapping[g_clean] = g_clean
            us = g_clean.replace(' ', '_')
            self.gesture_mapping[us] = g_clean
            self.gesture_mapping[g_clean.lower()] = g_clean
            self.gesture_mapping[us.lower()] = g_clean

        # label_map uses canonical gesture display names (sorted)
        unique_gestures = sorted(set(self.canonical_gestures))
        self.label_map = {g: i for i, g in enumerate(unique_gestures)}
        print(f"Using gesture classes: {list(self.label_map.keys())}")
        print(f"Recognized patterns: {list(self.gesture_mapping.keys())}")

    def _load_data(self):
        self.samples = []
        if not os.path.exists(self.data_dir):
            print(f"No dynamic data dir found: {self.data_dir}")
            return

        npz_files = []
        for root, _, files in os.walk(self.data_dir):
            for f in files:
                if f.endswith('.npz'):
                    npz_files.append(os.path.join(root, f))
        if not npz_files:
            print(f"No .npz files found in {self.data_dir}")
            return

        valid = 0
        skipped = 0
        for p in npz_files:
            try:
                data = np.load(p, allow_pickle=True)
            except Exception:
                skipped += 1
                continue

            if 'landmarks' in data:
                arr = np.array(data['landmarks'])
            elif 'landmark' in data:
                arr = np.array(data['landmark'])
            else:
                skipped += 1
                continue

            try:
                if arr.ndim == 1 and arr.size == 63:
                    arr = arr.reshape(1, 63)
                elif arr.ndim == 2 and arr.shape[1] in (63, 126):
                    pass
                else:
                    skipped += 1
                    continue
            except Exception:
                skipped += 1
                continue

            ok = False
            for frame in arr:
                f = np.array(frame)
                if f.size == 0:
                    continue
                if np.isnan(f).any() or np.isinf(f).any():
                    continue
                if not np.allclose(f, 0.0):
                    ok = True
                    break
            if not ok:
                skipped += 1
                continue

            base = os.path.splitext(os.path.basename(p))[0].lower()
            # attempt to match by cleaned tokens
            matched = None
            for pattern, canonical in self.gesture_mapping.items():
                if pattern in base:
                    matched = canonical
                    break
            if not matched:
                # fallback: try splitting and cleaning first token(s)
                parts = re.split(r'[_\-\s]+', base)
                first = clean_gesture_token(parts[0]) if parts else ""
                if first in self.gesture_mapping:
                    matched = self.gesture_mapping[first]
            if not matched:
                skipped += 1
                continue

            self.samples.append((p, self.label_map[matched]))
            valid += 1

        print(f"Found {valid} valid samples (skipped {skipped} files).")

    def __len__(self):
        return len(self.samples)

    def _safe_frame_to_spikes(self, frame: np.ndarray) -> np.ndarray:
        try:
            arr = np.array(frame).astype(np.float32)
            if arr.size == 126:
                arr = arr[-63:]
            if arr.size != 63:
                return None
            if np.isnan(arr).any() or np.isinf(arr).any() or np.allclose(arr, 0.0):
                return None
            f = arr.reshape(21,3).copy()
            mins = f.min(axis=0, keepdims=True)
            maxs = f.max(axis=0, keepdims=True)
            ranges = maxs - mins
            ranges[ranges < 1e-6] = 1.0
            f[:, :2] = (f[:, :2] - mins[:, :2]) / ranges[:, :2]
            norm = f.reshape(-1)
            spikes = landmarks_to_ttfs(norm, T=self.T)
            if spikes is None or spikes.shape != (self.T, 63):
                return None
            return spikes.astype(np.float32)
        except Exception:
            return None

    def __getitem__(self, idx):
        file_path, label_idx = self.samples[idx]
        try:
            data = np.load(file_path, allow_pickle=True)
        except Exception:
            return np.zeros((1, self.T, 63), dtype=np.float32), label_idx

        if 'landmarks' in data:
            arr = np.array(data['landmarks'])
        elif 'landmark' in data:
            arr = np.array(data['landmark'])
        else:
            return np.zeros((1, self.T, 63), dtype=np.float32), label_idx

        try:
            if arr.ndim == 1 and arr.size == 63:
                arr = arr.reshape(1,63)
            elif arr.ndim == 2 and arr.shape[1] in (63,126):
                pass
            else:
                return np.zeros((1, self.T, 63), dtype=np.float32), label_idx
        except Exception:
            return np.zeros((1, self.T, 63), dtype=np.float32), label_idx

        processed = []
        for frame in arr:
            spikes = self._safe_frame_to_spikes(frame)
            if spikes is not None:
                processed.append(spikes)
        if not processed:
            return np.zeros((1, self.T, 63), dtype=np.float32), label_idx

        stacked = np.stack(processed, axis=0)
        if getattr(self, "train_mode", False) and self.augment:
            stacked = HandLandmarkAugmenter.time_warp_sequence(stacked, warp_ratio=0.15)
            if random.random() < 0.2:
                noise = (np.random.rand(*stacked.shape) < 0.005).astype(np.float32)
                stacked = np.clip(stacked + noise, 0.0, 1.0)
        return stacked.astype(np.float32), label_idx

# ---------------- Hybrid Dataset ----------------
class HybridGestureDataset:
    def __init__(self, static_dir: str = "preprocessed_static", dynamic_dir: str = "preprocessed_dynamic", T: int = 16):
        self.static_dataset = StaticGestureDataset(static_dir, T)
        self.dynamic_dataset = DynamicGestureDataset(dynamic_dir, T)
        self.samples: List[Tuple[str,int]] = []
        for i in range(len(self.static_dataset)):
            self.samples.append(("static", i))
        for i in range(len(self.dynamic_dataset)):
            self.samples.append(("dynamic", i))
        self.label_map = {}
        for label, idx in self.static_dataset.label_map.items():
            self.label_map[f"static_{label}"] = idx
        static_offset = len(self.static_dataset.label_map)
        for label, idx in self.dynamic_dataset.label_map.items():
            self.label_map[f"dynamic_{label}"] = static_offset + idx
        print(f"Hybrid dataset: {len(self.samples)} total samples")
        print(f"  Static: {len(self.static_dataset)} samples")
        print(f"  Dynamic: {len(self.dynamic_dataset)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_type, sample_idx = self.samples[idx]
        if sample_type == "static":
            spikes, label_idx = self.static_dataset[sample_idx]
            spikes = np.expand_dims(spikes, axis=0)
        else:
            spikes, label_idx = self.dynamic_dataset[sample_idx]
            label_idx += len(self.static_dataset.label_map)
        return spikes, label_idx
