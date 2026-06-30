"""
evaluate.py — Evaluate trained models on the official IAM test set.

RUN AFTER: train.py

USAGE:
    python src/evaluate.py --model trocr
    python src/evaluate.py --model crnn
    python src/evaluate.py --model both

OUTPUTS:
    outputs/results/eval_results.txt   — CER/WER table
    outputs/results/predictions.csv    — per-sample predictions
    outputs/results/failure_cases.txt  — worst predictions for error analysis
"""

import sys
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

import torch
import editdistance

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CRNNDataset, TrOCRDataset, crnn_collate_fn, load_csv
from model import build_crnn


def cer(pred, gt):
    if len(gt) == 0:
        return 0.0
    return editdistance.eval(pred, gt) / len(gt)


def wer(pred, gt):
    pw, gw = pred.split(), gt.split()
    if len(gw) == 0:
        return 0.0
    return editdistance.eval(pw, gw) / len(gw)


def ctc_decode(log_probs, vocab, blank_idx=0):
    indices = log_probs.argmax(dim=-1)
    results = []
    for b in range(indices.size(1)):
        seq = indices[:, b].tolist()
        decoded = []
        prev = None
        for s in seq:
            if s != prev and s != blank_idx:
                decoded.append(vocab[s] if s < len(vocab) else '')
            prev = s
        results.append(''.join(decoded))
    return results


def find_images_root(iam_root):
    for c in [Path(iam_root) / 'words', Path(iam_root).parent / 'words']:
        if c.exists():
            return c
    raise FileNotFoundError(f"Cannot find words/ under {iam_root}")


def evaluate_crnn(args, device):
    print("\n── CRNN Evaluation ──────────────────────────────────────")
    processed = Path(args.processed_dir)
    vocab_path = processed / 'vocab.txt'
    with open(vocab_path, encoding='utf-8') as f:
        vocab = [line.rstrip('\n') for line in f]

    ckpt = torch.load('outputs/checkpoints/crnn_best.pt', map_location=device)
    model = build_crnn(num_classes=len(vocab))
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()

    images_root = find_images_root(args.iam_root)
    test_ds = CRNNDataset(processed/'test.csv', images_root, vocab_path,
                           target_height=32, max_width=256, augment=False)
    test_dl = torch.utils.data.DataLoader(
        test_ds, batch_size=32, shuffle=False, num_workers=0,
        collate_fn=crnn_collate_fn)

    all_cer, all_wer, records = [], [], []
    with torch.no_grad():
        for imgs, labels, lengths in tqdm(test_dl, desc='CRNN test'):
            imgs = imgs.to(device)
            log_probs = model(imgs)
            preds = ctc_decode(log_probs, vocab)
            for i, pred in enumerate(preds):
                gt = ''.join([vocab[c] for c in labels[i, :lengths[i]].tolist()
                              if c < len(vocab) and vocab[c] not in ['<PAD>','<SOS>','<EOS>']])
                c = cer(pred, gt)
                w = wer(pred, gt)
                all_cer.append(c)
                all_wer.append(w)
                records.append({'model':'crnn', 'gt':gt, 'pred':pred, 'cer':c, 'wer':w})

    mean_cer = sum(all_cer) / len(all_cer)
    mean_wer = sum(all_wer) / len(all_wer)
    print(f"  CRNN  → CER: {mean_cer*100:.2f}%  WER: {mean_wer*100:.2f}%")
    return mean_cer, mean_wer, records


def evaluate_trocr(args, device):
    print("\n── TrOCR Evaluation ─────────────────────────────────────")
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from torch.utils.data import DataLoader

    ckpt_dir = 'outputs/checkpoints/trocr_best'
    processor = TrOCRProcessor.from_pretrained(ckpt_dir)
    model = VisionEncoderDecoderModel.from_pretrained(ckpt_dir).to(device)
    model.eval()

    # FIX: clear conflicting generation config baked in during training
    model.generation_config.max_length = None
    model.generation_config.max_new_tokens = 64

    images_root = find_images_root(args.iam_root)
    processed = Path(args.processed_dir)
    test_ds = TrOCRDataset(processed/'test.csv', images_root, processor, augment=False)
    test_dl = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    all_cer, all_wer, records = [], [], []
    with torch.no_grad():
        for batch in tqdm(test_dl, desc='TrOCR test'):
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels']

            # FIX: use max_new_tokens instead of max_length to avoid conflict
            generated = model.generate(
                pixel_values,
                num_beams=4,
                max_new_tokens=64,
                early_stopping=True,
            )
            preds_text = processor.batch_decode(generated, skip_special_tokens=True)

            gt_ids = labels.clone()
            gt_ids[gt_ids == -100] = processor.tokenizer.pad_token_id
            gt_text = processor.batch_decode(gt_ids, skip_special_tokens=True)

            for p, g in zip(preds_text, gt_text):
                c = cer(p, g)
                w = wer(p, g)
                all_cer.append(c)
                all_wer.append(w)
                records.append({'model':'trocr', 'gt':g, 'pred':p, 'cer':c, 'wer':w})

    mean_cer = sum(all_cer) / len(all_cer)
    mean_wer = sum(all_wer) / len(all_wer)
    print(f"  TrOCR → CER: {mean_cer*100:.2f}%  WER: {mean_wer*100:.2f}%")
    return mean_cer, mean_wer, records


def save_results(results_dict, all_records):
    out = Path('outputs/results')
    out.mkdir(parents=True, exist_ok=True)

    # Summary table
    with open(out / 'eval_results.txt', 'w') as f:
        f.write("=" * 55 + "\n")
        f.write("  Handwriting OCR — IAM Test Set Results\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"  {'Model':<20} {'CER':>8} {'WER':>8}\n")
        f.write("  " + "-" * 38 + "\n")
        f.write(f"  {'Tesseract (published)':<20} {'15-20%':>8} {'~30%':>8}\n")
        f.write(f"  {'CRNN (published)':<20} {'8-12%':>8} {'~20%':>8}\n")
        f.write(f"  {'TrOCR base (published)':<20} {'3-5%':>8} {'~8%':>8}\n")
        f.write("  " + "-" * 38 + "\n")
        for name, (c, w) in results_dict.items():
            f.write(f"  {name:<20} {c*100:>7.2f}% {w*100:>7.2f}%\n")
        f.write("\n")

    with open(out / 'eval_results.txt', 'r') as f:
        print(f.read())

    # Per-sample predictions CSV
    with open(out / 'predictions.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model','gt','pred','cer','wer'])
        writer.writeheader()
        writer.writerows(all_records)

    # Worst failures
    all_records.sort(key=lambda x: x['cer'], reverse=True)
    with open(out / 'failure_cases.txt', 'w', encoding='utf-8') as f:
        f.write("Top 50 failure cases (highest CER)\n\n")
        for r in all_records[:50]:
            f.write(f"Model : {r['model']}\n")
            f.write(f"GT    : {r['gt']}\n")
            f.write(f"Pred  : {r['pred']}\n")
            f.write(f"CER   : {r['cer']*100:.1f}%\n\n")

    print(f"[evaluate] Saved results to {out}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['trocr', 'crnn', 'both'], default='trocr')
    # FIX: corrected default iam_root — code appends /words automatically
    parser.add_argument('--iam_root', default='data/iam')
    parser.add_argument('--processed_dir', default='data/processed')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results_dict = {}
    all_records = []

    if args.model in ('trocr', 'both'):
        c, w, recs = evaluate_trocr(args, device)
        results_dict['TrOCR (ours)'] = (c, w)
        all_records.extend(recs)

    if args.model in ('crnn', 'both'):
        c, w, recs = evaluate_crnn(args, device)
        results_dict['CRNN (ours)'] = (c, w)
        all_records.extend(recs)

    save_results(results_dict, all_records)
    print("[evaluate] ✅ Done. Next step: python src/inference.py")


if __name__ == '__main__':
    main()