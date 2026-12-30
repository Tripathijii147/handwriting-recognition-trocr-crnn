# Handwriting OCR — TrOCR vs CRNN on IAM Handwriting Database

A comparative study of transformer-based (TrOCR) and CNN-BiLSTM-CTC (CRNN) approaches
for offline handwritten word recognition on the IAM Handwriting Database.

Fine-tuned entirely on a **4GB laptop GPU (RTX 2050)** using decoder-only fine-tuning.

## Results

| Model | CER ↓ | WER ↓ |
|---|---|---|
| Tesseract OCR (published baseline) | 15–20% | ~30% |
| **TrOCR-small (ours)** | **10.81%** | **20.59%** |
| CRNN — published | 8–12% | ~20% |
| CRNN (ours, 60 epochs) | 29.90% | 52.92% |
| TrOCR-base — published | 3–5% | ~8% |

## Inference Demo — 8/8 correct on random test sample

| Word ID | Ground Truth | Prediction | Correct |
|---|---|---|---|
| b04-147-02-00 | mile | mile | ✓ |
| c03-016d-02-06 | room | room | ✓ |
| e04-019-07-05 | the | the | ✓ |
| d04-101-02-02 | life | life | ✓ |
| b04-140-01-02 | Hitler's | Hitler's | ✓ |
| b03-092-05-00 | but | but | ✓ |
| b04-026-00-00 | The | The | ✓ |

## Architecture

### TrOCR (Fine-tuned)
- Base: `microsoft/trocr-small-handwritten`
- Encoder frozen (ViT-small), decoder-only fine-tuning (39.6M params)
- AdamW lr=5e-5, cosine schedule, 15 epochs, batch=16, beam=4

### CRNN (From Scratch)
- CNN → BiLSTM → CTC decoder, 81-char vocab
- Adam lr=1e-3, ReduceLROnPlateau, 60 epochs, batch=16

## Usage

```bash
pip install -r requirements.txt
python src/train.py --model trocr
python src/evaluate.py --model both
python src/inference.py --image path/to/image.png
```

## Author
**Saket Tripathi** | ML Intern, IIT Roorkee
[LinkedIn](https://linkedin.com/in/saket-tripathi-178819286) | [GitHub](https://github.com/Tripathijii147)

## Web demo
`demo/app.py` reads a page of handwriting using the pretrained `microsoft/trocr-base-handwritten` model, with custom line segmentation. It is separate from the fine-tuned models and results above.

Run: `streamlit run demo/app.py`
