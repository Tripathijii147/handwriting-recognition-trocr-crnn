"""
inference.py — Run inference on a single image or folder.

RUN AFTER: train.py

USAGE:
    # Single image
    python src/inference.py --model trocr --image path/to/image.png

    # Folder of images
    python src/inference.py --model trocr --image_dir path/to/folder/

    # Use CRNN instead
    python src/inference.py --model crnn --image path/to/image.png

CHANGES YOU MAY NEED:
    --model        trocr or crnn
    --image        path to a single image file
    --image_dir    path to a directory of images
"""

import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from model import build_crnn


def load_crnn(device):
    ckpt = torch.load('outputs/checkpoints/crnn_best.pt', map_location=device)
    vocab = ckpt['vocab']
    model = build_crnn(num_classes=len(vocab))
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    return model, vocab


def infer_crnn(model, vocab, img_path, device, target_height=32, max_width=256):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return '<cannot read image>'
    h, w = img.shape
    scale = target_height / h
    new_w = min(max_width, max(1, int(w * scale)))
    img = cv2.resize(img, (new_w, target_height))
    pad_w = max_width - img.shape[1]
    if pad_w > 0:
        img = np.pad(img, ((0, 0), (0, pad_w)), mode='constant', constant_values=255)
    img = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,H,W]

    with torch.no_grad():
        log_probs = model(tensor)  # [T, 1, C]

    # Greedy CTC decode
    indices = log_probs.argmax(dim=-1)[:, 0].tolist()
    decoded = []
    prev = None
    for s in indices:
        if s != prev and s != 0:
            decoded.append(vocab[s] if s < len(vocab) else '')
        prev = s
    return ''.join(decoded)


def load_trocr(device):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    ckpt_dir = 'outputs/checkpoints/trocr_best'
    processor = TrOCRProcessor.from_pretrained(ckpt_dir)
    model = VisionEncoderDecoderModel.from_pretrained(ckpt_dir).to(device)
    model.eval()
    return model, processor


def infer_trocr(model, processor, img_path, device):
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception:
        return '<cannot read image>'
    pixel_values = processor(images=img, return_tensors='pt').pixel_values.to(device)
    with torch.no_grad():
        generated = model.generate(pixel_values, num_beams=4, max_length=64)
    return processor.batch_decode(generated, skip_special_tokens=True)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['trocr', 'crnn'], default='trocr')
    parser.add_argument('--image', type=str, default=None, help='Single image path')
    parser.add_argument('--image_dir', type=str, default=None, help='Folder of images')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[inference] Device: {device}")

    if args.model == 'crnn':
        model, vocab = load_crnn(device)
        infer_fn = lambda p: infer_crnn(model, vocab, p, device)
    else:
        model, processor = load_trocr(device)
        infer_fn = lambda p: infer_trocr(model, processor, p, device)

    images = []
    if args.image:
        images = [Path(args.image)]
    elif args.image_dir:
        images = sorted(Path(args.image_dir).glob('*.png')) + \
                 sorted(Path(args.image_dir).glob('*.jpg')) + \
                 sorted(Path(args.image_dir).glob('*.jpeg'))
    else:
        print("Provide --image or --image_dir")
        return

    print(f"\n{'Image':<40} {'Prediction'}")
    print("-" * 60)
    for img_path in images:
        pred = infer_fn(img_path)
        print(f"{str(img_path)[-38:]:<40} {pred}")


if __name__ == '__main__':
    main()