"""
preprocess.py — Run FIRST before anything else.
Reads IAM dataset from data/iam/iam_words/ and creates processed splits.

HOW TO RUN:
    python src/preprocess.py --iam_root data/iam/iam_words --output_dir data/processed

WHAT IT DOES:
    - Parses IAM words.txt annotation file
    - Filters out segmentation-error samples (marked 'err')
    - Creates train/val/test splits using official IAM partition
    - Saves processed metadata as CSV files in data/processed/
"""

import os
import csv
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
from tqdm import tqdm


def parse_iam_words_txt(words_txt_path):
    """Parse the IAM words.txt annotation file."""
    samples = []
    with open(words_txt_path, 'r') as f:
        for line in f:
            if line.startswith('#') or line.strip() == '':
                continue
            parts = line.strip().split(' ')
            if len(parts) < 9:
                continue
            word_id = parts[0]          # e.g. a01-000u-00-00
            status = parts[1]           # ok or err
            gray_level = parts[2]
            x, y, w, h = parts[3], parts[4], parts[5], parts[6]
            tag = parts[7]
            transcription = ' '.join(parts[8:])

            if status == 'err':         # skip segmentation errors
                continue

            # Build relative image path from word_id
            # a01-000u-00-00  ->  a01/a01-000u/a01-000u-00-00.png
            parts_id = word_id.split('-')
            rel_path = os.path.join(parts_id[0],
                                    f"{parts_id[0]}-{parts_id[1]}",
                                    f"{word_id}.png")
            samples.append({
                'word_id': word_id,
                'rel_path': rel_path,
                'transcription': transcription,
                'gray_level': gray_level,
            })
    return samples


def get_official_splits(iam_root):
    """
    Load official IAM train/val/test split files if present.
    Falls back to a deterministic 80/10/10 split by form ID.
    
    Place split files at:
        data/iam/iam_words/split/trainset.txt
        data/iam/iam_words/split/validationset1.txt
        data/iam/iam_words/split/testset.txt
    """
    split_dir = Path(iam_root) / 'split'
    split_map = {}

    if split_dir.exists():
        for fname, tag in [('trainset.txt', 'train'),
                            ('validationset1.txt', 'val'),
                            ('testset.txt', 'test')]:
            fpath = split_dir / fname
            if fpath.exists():
                with open(fpath) as f:
                    for line in f:
                        form_id = line.strip()
                        if form_id:
                            split_map[form_id] = tag
        print(f"[preprocess] Loaded official IAM splits ({len(split_map)} forms).")
    else:
        print("[preprocess] No split/ dir found — using 80/10/10 fallback split.")
    return split_map


def assign_split_fallback(word_id, split_map):
    """Assign split using official map, or fallback by form hash."""
    # form = a01-000u
    parts = word_id.split('-')
    form_id = f"{parts[0]}-{parts[1]}"
    if form_id in split_map:
        return split_map[form_id]
    # deterministic hash fallback
    h = hash(form_id) % 10
    if h < 8:
        return 'train'
    elif h == 8:
        return 'val'
    else:
        return 'test'


def preprocess_image(img_path, target_height=32):
    """
    Load and normalise a word image:
    - Convert to grayscale
    - Resize to fixed height, proportional width
    - Return as numpy uint8 array
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    if h == 0 or w == 0:
        return None
    scale = target_height / h
    new_w = max(1, int(w * scale))
    img = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA)
    return img


def build_vocabulary(samples):
    """Build character vocabulary from all transcriptions."""
    chars = set()
    for s in samples:
        chars.update(s['transcription'])
    vocab = sorted(chars)
    vocab = ['<PAD>', '<SOS>', '<EOS>', '<UNK>'] + vocab
    return vocab


def save_csv(samples, out_path):
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['word_id', 'rel_path', 'transcription', 'split'])
        writer.writeheader()
        writer.writerows(samples)
    print(f"[preprocess] Saved {len(samples)} samples → {out_path}")


def main(args):
    iam_root = Path(args.iam_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Search for words.txt in several common locations
    candidates = [
        iam_root / 'words.txt',           # flat layout
        iam_root / 'ascii' / 'words.txt', # your layout: data/iam/ascii/words.txt
        iam_root.parent / 'words.txt',
        iam_root.parent / 'ascii' / 'words.txt',
    ]
    words_txt = None
    for c in candidates:
        if c.exists():
            words_txt = c
            break
    if words_txt is None:
        raise FileNotFoundError(
            f"Cannot find words.txt. Searched:\n" +
            "\n".join(f"  {c}" for c in candidates) +
            "\nMake sure words.txt (or ascii/words.txt) is inside your --iam_root folder."
        )

    print(f"[preprocess] Parsing {words_txt} ...")
    all_samples = parse_iam_words_txt(words_txt)
    print(f"[preprocess] Found {len(all_samples)} valid samples.")

    split_map = get_official_splits(iam_root)

    # Search for words image folder
    images_root_candidates = [
        iam_root / 'words',
        iam_root.parent / 'words',
    ]
    images_root = None
    for c in images_root_candidates:
        if c.exists():
            images_root = c
            break
    if images_root is None:
        raise FileNotFoundError(
            f"Cannot find words/ image folder. Searched:\n" +
            "\n".join(f"  {c}" for c in images_root_candidates)
        )
    print(f"[preprocess] Images root: {images_root}")
    splits = {'train': [], 'val': [], 'test': []}
    missing = 0

    for s in tqdm(all_samples, desc='Assigning splits'):
        img_path = images_root / s['rel_path']
        if not img_path.exists():
            missing += 1
            continue
        split = assign_split_fallback(s['word_id'], split_map)
        splits[split].append({
            'word_id': s['word_id'],
            'rel_path': str(s['rel_path']),
            'transcription': s['transcription'],
            'split': split,
        })

    print(f"[preprocess] Missing images skipped: {missing}")
    for sp, data in splits.items():
        print(f"  {sp}: {len(data)} samples")

    # Build and save vocabulary from training set only
    vocab = build_vocabulary(splits['train'])
    vocab_path = out_dir / 'vocab.txt'
    with open(vocab_path, 'w', encoding='utf-8') as f:
        for ch in vocab:
            f.write(ch + '\n')
    print(f"[preprocess] Vocabulary size: {len(vocab)} → {vocab_path}")

    # Save split CSVs
    all_data = []
    for sp, data in splits.items():
        save_csv(data, out_dir / f'{sp}.csv')
        all_data.extend(data)
    save_csv(all_data, out_dir / 'all.csv')

    print("\n[preprocess] ✅ Done. Now run: python src/train.py")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--iam_root', default='data/iam/iam_words',
                        help='Root folder of IAM words dataset (contains words.txt and words/)')
    parser.add_argument('--output_dir', default='data/processed',
                        help='Where to save processed CSVs and vocab')
    args = parser.parse_args()
    main(args)