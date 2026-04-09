import numpy as np
import torch

def normalize_landmarks(lm):
    """Normalize landmark coordinates to [0, 1] range.
    
    Args:
        lm: Input landmarks, either flat array or reshapable to (-1, 3)
        
    Returns:
        np.ndarray: Normalized landmarks in range [0, 1]
    """
    try:
        lm = lm.reshape(-1, 3)  # Reshape to (N, 3)
        
        # Check if we have valid landmarks (not all zeros)
        if np.all(lm == 0):
            return np.zeros(lm.size)
            
        # Center landmarks around the wrist (first point)
        center = lm[0, :2].copy()
        lm = lm.copy()  # Avoid modifying input
        lm[:, :2] -= center
        
        # Scale to unit size
        max_dist = np.max(np.linalg.norm(lm[:, :2], axis=1)) + 1e-8
        if max_dist > 0:
            lm[:, :2] /= max_dist
            
        # Flatten and normalize to [0, 1]
        flat = lm.reshape(-1)
        flat_min, flat_max = flat.min(), flat.max()
        
        # If all values are the same, return zeros to avoid division by zero
        if flat_max - flat_min < 1e-6:
            return np.zeros_like(flat)
            
        return (flat - flat_min) / (flat_max - flat_min)
        
    except Exception as e:
        print(f"Error normalizing landmarks: {e}")
        return np.zeros(lm.size if hasattr(lm, 'size') else 0)

def landmarks_to_ttfs(landmark_vector, T=16):
    """Convert normalized landmark coordinates to spike trains using Time-to-First-Spike encoding.
    
    Args:
        landmark_vector: 1D array of normalized landmark coordinates (0-1)
        T: Number of time steps in the spike train
        
    Returns:
        np.ndarray: Spike train of shape (T, num_features)
    """
    # Check if all values are zero (no hand detected)
    if np.all(landmark_vector == 0):
        # Return all zeros if no hand is detected
        return np.zeros((T, len(landmark_vector)), dtype=np.float32)
        
    spikes = np.zeros((T, len(landmark_vector)), dtype=np.float32)
    for i, v in enumerate(landmark_vector):
        # Ensure v is a scalar by taking the mean if it's an array
        if isinstance(v, np.ndarray):
            v = np.mean(v)
        # Ensure v is within valid range [0, 1]
        v = np.clip(v, 0.0, 1.0)
        t = int(round((1.0 - v) * (T - 1)))
        spikes[t, i] = 1.0
    return spikes

def seq_to_ttfs(seq_landmarks, T=16):
    """Convert a sequence of landmark frames to spike trains.
    
    Args:
        seq_landmarks: Sequence of landmark frames, shape (F, num_features)
        T: Number of time steps in the spike train
        
    Returns:
        np.ndarray: Spike trains of shape (T, F, num_features)
    """
    spikes_seq = []
    for frame in seq_landmarks:
        # Skip empty frames
        if np.all(frame == 0):
            spikes_seq.append(np.zeros((T, len(frame)), dtype=np.float32))
            continue
            
        norm = normalize_landmarks(frame)
        # Skip if normalization returned all zeros (invalid frame)
        if np.all(norm == 0):
            spikes_seq.append(np.zeros((T, len(frame)), dtype=np.float32))
            continue
            
        spikes = landmarks_to_ttfs(norm, T)
        spikes_seq.append(spikes)
    
    # Return stacked spikes with shape (T, F, num_features)
    return np.stack(spikes_seq, axis=1) if spikes_seq else np.zeros((T, 0, seq_landmarks.shape[1]), dtype=np.float32)
