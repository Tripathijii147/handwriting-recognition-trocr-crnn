"""
dataset.py — Dataset classes for both TrOCR and CRNN models.
Imported by train.py and evaluate.py. Do NOT run directly.
"""

import os
import csv
import random
import numpy as np
import cv2
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────────────────────
#  Augmentation pipeline (training only)
# ─────────────────────────────────────────────
def get_train_transforms(height=32):
    return A.Compose([
        A.ElasticTransform(alpha=30, sigma=5, p=0.3),
        A.Rotate(limit=3, p=0.4),
        A.Perspective(scale=(0.02, 0.05), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(p=0.3),
        A.Resize(height=height, width=128),   # placeholder; real resize in __getitem__
    ])


def get_val_transforms():
    return None   # No augmentation at validation time


# ─────────────────────────────────────────────
#  Shared CSV loader
# ─────────────────────────────────────────────
def load_csv(csv_path):
    samples = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)
    return samples


# ─────────────────────────────────────────────
#  CRNN Dataset
# ─────────────────────────────────────────────
class CRNNDataset(Dataset):
    """
    Returns (image_tensor [1, H, W], label_indices, label_length) tuples.
    Images are normalised grayscale, resized to fixed height with variable width
    up to max_width (padded).
    """
    def __init__(self, csv_path, images_root, vocab_path,
                 target_height=32, max_width=256,
                 augment=False):
        self.samples = load_csv(csv_path)
        self.images_root = Path(images_root)
        self.target_height = target_height
        self.max_width = max_width
        self.augment = augment
        self.transforms = get_train_transforms(target_height) if augment else None

        # Load vocabulary
        with open(vocab_path, encoding='utf-8') as f:
            self.vocab = [line.rstrip('\n') for line in f]
        self.char2idx = {ch: i for i, ch in enumerate(self.vocab)}
        self.blank_idx = 0   # CTC blank = PAD token

    def __len__(self):
        return len(self.samples)

    def encode(self, text):
        return [self.char2idx.get(ch, self.char2idx['<UNK>']) for ch in text]

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = self.images_root / sample['rel_path']

        # Load grayscale
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.ones((self.target_height, 64), dtype=np.uint8) * 255

        # Resize to fixed height, proportional width
        h, w = img.shape
        scale = self.target_height / h
        new_w = min(self.max_width, max(1, int(w * scale)))
        img = cv2.resize(img, (new_w, self.target_height))

        # Augment (training only)
        if self.augment and self.transforms:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            img_rgb = self.transforms(image=img_rgb)['image']
            img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if isinstance(img_rgb, np.ndarray) else img

        # Pad width to max_width
        pad_w = self.max_width - img.shape[1]
        if pad_w > 0:
            img = np.pad(img, ((0, 0), (0, pad_w)), mode='constant', constant_values=255)
        else:
            img = img[:, :self.max_width]

        # Normalise [0,1] and add channel dim
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).unsqueeze(0)   # [1, H, W]

        # Encode label
        label = self.encode(sample['transcription'])
        label_tensor = torch.tensor(label, dtype=torch.long)

        return img_tensor, label_tensor, torch.tensor(len(label), dtype=torch.long)


def crnn_collate_fn(batch):
    """Pad labels to same length for CTC loss."""
    imgs, labels, lengths = zip(*batch)
    imgs = torch.stack(imgs)
    max_len = max(l.size(0) for l in labels)
    padded = torch.zeros(len(labels), max_len, dtype=torch.long)
    for i, l in enumerate(labels):
        padded[i, :l.size(0)] = l
    lengths = torch.stack(lengths)
    return imgs, padded, lengths


# ─────────────────────────────────────────────
#  TrOCR Dataset
# ─────────────────────────────────────────────
class TrOCRDataset(Dataset):
    """
    Returns (pixel_values, labels) dicts compatible with
    HuggingFace VisionEncoderDecoderModel.
    """
    def __init__(self, csv_path, images_root, processor,
                 augment=False, max_target_length=64):
        self.samples = load_csv(csv_path)
        self.images_root = Path(images_root)
        self.processor = processor
        self.augment = augment
        self.max_target_length = max_target_length
        self.transforms = get_train_transforms(32) if augment else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = self.images_root / sample['rel_path']

        try:
            img = Image.open(img_path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (64, 32), color=255)

        # Augment via albumentations then convert back to PIL
        if self.augment and self.transforms:
            arr = np.array(img)
            try:
                arr = self.transforms(image=arr)['image']
            except Exception:
                pass
            if isinstance(arr, np.ndarray):
                img = Image.fromarray(arr)

        pixel_values = self.processor(images=img, return_tensors='pt').pixel_values.squeeze(0)

        labels = self.processor.tokenizer(
            sample['transcription'],
            padding='max_length',
            max_length=self.max_target_length,
            truncation=True,
            return_tensors='pt'
        ).input_ids.squeeze(0)

        # Replace padding token id with -100 so it's ignored in loss
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {'pixel_values': pixel_values, 'labels': labels}