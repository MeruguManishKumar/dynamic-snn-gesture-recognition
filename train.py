# train.py — REPLACEMENT (copy & overwrite)
"""
Improved training script for dynamic gestures.

Key changes:
- Two per-frame representations:
    'full'   -> flatten TTFS per frame => features = T * 63 (keeps timing)
    'summary'-> previous sum+max summary => features = 2 * 63
- Stratified train/val split
- WeightedRandomSampler for balanced training
- Configurable hyperparams tuned for small dataset
"""
import os
import warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

from dataset import DynamicGestureDataset
from model import TemporalSNN

# ---------- CONFIG ----------
# 'full' keeps TTFS timing inside each frame (recommended),
# 'summary' uses sum+max aggregation (faster but loses intra-frame timing)
REPRESENTATION = 'full'  # choose 'full' or 'summary'

T = 16  # should match ttfs T used in dataset pipeline
C = 63  # features per frame (21*3)
# training hyperparams
EPOCHS = 50
BATCH_SIZE = 8     # smaller batch for CPU + small dataset
LR = 1e-4
WEIGHT_DECAY = 1e-5
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
PATIENCE = 20
# ---------------------------

def collate_fn(batch):
    """
    batch: list of (stacked_frames (F, T, C), label)
    returns padded: (B, F_max, T, C), labels (B,), lengths (B,)
    """
    sequences, labels = zip(*batch)
    max_F = max(seq.shape[0] for seq in sequences)
    batch_size = len(sequences)
    padded = torch.zeros((batch_size, max_F, T, C), dtype=torch.float32)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    for i, seq in enumerate(sequences):
        arr = seq if isinstance(seq, np.ndarray) else np.array(seq)
        F = arr.shape[0]
        padded[i, :F, :, :] = torch.from_numpy(arr)
        lengths[i] = F
    labels = torch.tensor(labels, dtype=torch.long)
    return padded, labels, lengths

def build_model_and_optimizer(num_classes, device):
    if REPRESENTATION == 'full':
        input_dim = T * C
    else:
        input_dim = 2 * C  # sum + max summary

    model = TemporalSNN(input_dim=input_dim, hidden_dim=HIDDEN_DIM,
                        num_classes=num_classes, num_layers=NUM_LAYERS,
                        dropout=DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    return model, optimizer, criterion, scheduler

def prepare_dataloaders(dataset):
    # stratified split
    labels_all = [lbl for _, lbl in dataset.samples]
    indices = np.arange(len(labels_all))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(sss.split(indices, labels_all))
    train_idx = train_idx.tolist()
    val_idx = val_idx.tolist()

    # weighted sampler based on train subset class distribution
    train_labels = [dataset.samples[i][1] for i in train_idx]
    counts = Counter(train_labels)
    num_classes = len(dataset.label_map)
    counts_arr = np.array([counts.get(i, 0) for i in range(num_classes)], dtype=np.float32)
    counts_arr[counts_arr == 0] = 1.0
    class_weights = (counts_arr.sum() / (len(counts_arr) * counts_arr))
    sample_weights = [float(class_weights[int(lbl)]) for lbl in train_labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    from torch.utils.data import Subset
    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, sampler=sampler,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    return train_loader, val_loader

def frame_to_features(padded_batch):
    """
    Convert padded TTFS (B, F, T, C) into per-frame feature vectors that LSTM accepts:
    If REPRESENTATION == 'full': flatten each frame along (T,C) => F x (T*C)
    Else: summary per-frame => concat(sum_over_T, max_over_T) => F x (2*C)
    Return: seq_inputs shaped (B, F, feat_dim) and lengths unchanged.
    """
    # padded_batch: (B, F, T, C)
    if REPRESENTATION == 'full':
        # (B, F, T, C) -> (B, F, T*C)
        B, F, Tt, Cc = padded_batch.shape
        seq_inputs = padded_batch.view(B, F, Tt * Cc)
        return seq_inputs
    else:
        # summary: sum and max over time
        sum_feat = padded_batch.sum(dim=2)         # (B, F, C)
        max_feat = padded_batch.max(dim=2).values # (B, F, C)
        seq_inputs = torch.cat([sum_feat, max_feat], dim=2)  # (B, F, 2C)
        return seq_inputs

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != 'cuda':
        warnings.warn("CUDA not available — training on CPU will be slow.")
    print("Loading dataset...")
    dataset = DynamicGestureDataset()
    if len(dataset) == 0:
        print("No dynamic data found. Exiting.")
        return

    # sanity checks
    inv_map = {v:k for k,v in dataset.label_map.items()}
    counts = Counter([lbl for _,lbl in dataset.samples])
    print("Using gesture classes:", list(dataset.label_map.keys()))
    print("Found", len(dataset.samples), "valid samples.")
    for idx in range(len(dataset.label_map)):
        print(f"  {idx}: {inv_map[idx]} -> {counts.get(idx,0)} samples")

    train_loader, val_loader = prepare_dataloaders(dataset)
    num_classes = len(dataset.label_map)
    model, optimizer, criterion, scheduler = build_model_and_optimizer(num_classes, device)
    print("Model params:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    best_val = 0.0
    patience_counter = 0

    for epoch in range(1, EPOCHS+1):
        # training mode augmentations on dataset
        if hasattr(dataset, 'train_mode'):
            dataset.train_mode = True

        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for padded, labels, lengths in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} - train"):
            padded = padded.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)

            seq_inputs = frame_to_features(padded)  # (B, F, feat)
            # note: model expects (batch, seq_len, input_dim)
            optimizer.zero_grad()
            outputs = model(seq_inputs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        avg_train_loss = train_loss / total if total else 0.0
        train_acc = 100.0 * correct / total if total else 0.0

        # validation
        if hasattr(dataset, 'train_mode'):
            dataset.train_mode = False

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for padded, labels, lengths in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} - val"):
                padded = padded.to(device)
                labels = labels.to(device)
                lengths = lengths.to(device)

                seq_inputs = frame_to_features(padded)
                outputs = model(seq_inputs, lengths)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)
                _, preds = outputs.max(1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())
                correct += preds.eq(labels).sum().item()
                total += labels.size(0)

        avg_val_loss = val_loss / total if total else 0.0
        val_acc = 100.0 * correct / total if total else 0.0

        print(f"\nEpoch {epoch}: Train Loss {avg_train_loss:.4f}, Train Acc {train_acc:.2f}% | Val Loss {avg_val_loss:.4f}, Val Acc {val_acc:.2f}%")

        # Confusion matrix
        try:
            cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
            print("Confusion matrix:\n", cm)
        except Exception:
            pass

        scheduler.step(val_acc)

        if val_acc > best_val + 1e-3:
            best_val = val_acc
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'label_map': dataset.label_map}, 'dynamic_snn_model_best.pth')
            print("New best model saved! (%.2f%%)" % val_acc)
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"No improvement: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    torch.save({'model_state_dict': model.state_dict(), 'label_map': dataset.label_map}, 'dynamic_snn_model_final.pth')
    print("Training complete. Best val acc:", best_val)

if __name__ == "__main__":
    train()
