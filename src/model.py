"""
model.py — CRNN (CNN + BiLSTM + CTC) baseline model.
TrOCR is loaded directly from HuggingFace in train.py.
Do NOT run directly — imported by train.py and evaluate.py.
"""

import torch
import torch.nn as nn


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.linear(out)


class CRNN(nn.Module):
    """
    CNN-BiLSTM-CTC architecture for handwriting recognition.
    Input:  [B, 1, 32, W]  (grayscale, height=32, variable width)
    Output: [T, B, num_classes]  (for CTC loss)
    """
    def __init__(self, num_classes, hidden_size=256):
        super().__init__()

        # ── CNN feature extractor ──────────────────────────────
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),                             # H/2, W/2

            # Block 2
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),                             # H/4, W/4

            # Block 3
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),

            # Block 4
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),                   # H/8, W/4

            # Block 5
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),

            # Block 6
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),                   # H/16, W/4

            # Block 7 — collapse height to 1
            nn.Conv2d(512, 512, (2, 1)),                    # H→1 when H=32→2
            nn.ReLU(True),
        )

        # ── Sequence modelling ────────────────────────────────
        self.rnn1 = BidirectionalLSTM(512, hidden_size, hidden_size)
        self.rnn2 = BidirectionalLSTM(hidden_size, hidden_size, num_classes)

    def forward(self, x):
        # x: [B, 1, 32, W]
        features = self.cnn(x)                  # [B, 512, 1, W']
        b, c, h, w = features.size()
        assert h == 1, f"CNN height should be 1 after pooling, got {h}"
        features = features.squeeze(2)          # [B, 512, W']
        features = features.permute(2, 0, 1)    # [W', B, 512]  — seq-first for RNN

        out = self.rnn1(features.permute(1, 0, 2))   # [B, T, hidden]
        out = self.rnn2(out)                          # [B, T, num_classes]
        out = out.permute(1, 0, 2)                    # [T, B, num_classes]
        return out


def build_crnn(num_classes, hidden_size=256):
    return CRNN(num_classes=num_classes, hidden_size=hidden_size)