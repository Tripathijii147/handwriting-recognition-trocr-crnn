"""
demo_inference.py — Quick visual demo of TrOCR predictions on sample test images.
Used to generate the inference table for the README.

USAGE:
    python src/demo_inference.py
"""
import sys
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import pandas as pd


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = 'outputs/checkpoints/trocr_best'
    processor = TrOCRProcessor.from_pretrained(ckpt)
    model = VisionEncoderDecoderModel.from_pretrained(ckpt).to(device)
    model.eval()

    df = pd.read_csv('data/processed/test.csv')
    samples = df.sample(8, random_state=42)

    rows = []
    print("=" * 70)
    print(f"{'Image':<30} {'Ground Truth':<15} {'Prediction':<15} {'Match'}")
    print("=" * 70)

    for _, row in samples.iterrows():
        img_path = Path('data/iam/words') / row['rel_path']
        img = Image.open(img_path).convert('RGB')
        pv = processor(images=img, return_tensors='pt').pixel_values.to(device)
        with torch.no_grad():
            out = model.generate(pv, max_new_tokens=32, num_beams=4)
        pred = processor.batch_decode(out, skip_special_tokens=True)[0]
        gt = row['transcription']
        match = 'YES' if pred.strip() == gt.strip() else 'NO'
        print(f"{row['word_id']:<30} {gt:<15} {pred:<15} {match}")
        rows.append({
            'word_id': row['word_id'],
            'rel_path': row['rel_path'],
            'ground_truth': gt,
            'prediction': pred,
            'match': match
        })

    out_csv = Path('outputs/results/demo_predictions.csv')
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}")


if __name__ == '__main__':
    main()