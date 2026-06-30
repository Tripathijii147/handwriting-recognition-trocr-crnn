"""
streamlit_app.py — Web demo for handwriting recognition.

RUN AFTER: train.py

USAGE:
    streamlit run app/streamlit_app.py

CHANGES YOU MAY NEED:
    DEFAULT_MODEL at top of file — switch between 'trocr' and 'crnn'

Opens at http://localhost:8501
"""

import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

st.set_page_config(page_title="Handwriting OCR", layout="wide", page_icon="✍️")
st.title("✍️ Handwriting OCR")
st.markdown("Upload a handwritten word image and see it recognised in real time.")

DEFAULT_MODEL = 'trocr'   # ← CHANGE to 'crnn' if needed

@st.cache_resource
def load_trocr():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    ckpt_dir = 'outputs/checkpoints/trocr_best'
    if not Path(ckpt_dir).exists():
        return None, None
    processor = TrOCRProcessor.from_pretrained(ckpt_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VisionEncoderDecoderModel.from_pretrained(ckpt_dir).to(device)
    model.eval()
    return model, processor

@st.cache_resource
def load_crnn():
    from model import build_crnn
    ckpt_path = Path('outputs/checkpoints/crnn_best.pt')
    if not ckpt_path.exists():
        return None, None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(ckpt_path, map_location=device)
    vocab = ckpt['vocab']
    model = build_crnn(num_classes=len(vocab))
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    return model, vocab

def infer_trocr(img_pil, model, processor):
    device = next(model.parameters()).device
    pixel_values = processor(images=img_pil.convert('RGB'),
                              return_tensors='pt').pixel_values.to(device)
    with torch.no_grad():
        generated = model.generate(pixel_values, num_beams=4, max_length=64)
    return processor.batch_decode(generated, skip_special_tokens=True)[0]

def infer_crnn(img_pil, model, vocab, target_height=32, max_width=256):
    device = next(model.parameters()).device
    img = np.array(img_pil.convert('L'))
    h, w = img.shape
    scale = target_height / h
    new_w = min(max_width, max(1, int(w * scale)))
    img = cv2.resize(img, (new_w, target_height))
    pad_w = max_width - img.shape[1]
    if pad_w > 0:
        img = np.pad(img, ((0, 0), (0, pad_w)), constant_values=255)
    img = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        log_probs = model(tensor)
    indices = log_probs.argmax(dim=-1)[:, 0].tolist()
    decoded = []
    prev = None
    for s in indices:
        if s != prev and s != 0:
            decoded.append(vocab[s] if s < len(vocab) else '')
        prev = s
    return ''.join(decoded)

with st.sidebar:
    st.header("Settings")
    model_choice = st.radio("Model", ['TrOCR (best accuracy)', 'CRNN (faster)'],
                            index=0 if DEFAULT_MODEL == 'trocr' else 1)
    st.markdown("---")
    st.markdown("**TrOCR** — Microsoft fine-tuned transformer. ~3–5% CER on IAM.")
    st.markdown("**CRNN** — CNN-BiLSTM-CTC baseline. ~8–12% CER on IAM.")

use_trocr = 'TrOCR' in model_choice
col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Upload Image")
    uploaded = st.file_uploader("Upload a handwritten word image",
                                 type=['png', 'jpg', 'jpeg', 'bmp'])
    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded image", use_column_width=True)

with col2:
    st.subheader("🔍 Recognition Result")
    if uploaded is not None:
        with st.spinner("Recognising..."):
            if use_trocr:
                model, processor = load_trocr()
                if model is None:
                    st.error("TrOCR checkpoint not found. Run train.py first.")
                else:
                    result = infer_trocr(img, model, processor)
            else:
                model, vocab = load_crnn()
                if model is None:
                    st.error("CRNN checkpoint not found. Run train.py first.")
                else:
                    result = infer_crnn(img, model, vocab)
        if model is not None:
            st.success("**Recognised text:**")
            st.markdown(f"## `{result}`")
            st.markdown("---")
            st.markdown("**Preprocessed (grayscale, 32px height):**")
            proc = np.array(img.convert('L'))
            h, w = proc.shape
            new_w = min(256, max(1, int(w * 32 / h)))
            proc = cv2.resize(proc, (new_w, 32))
            st.image(proc, width=300)
    else:
        st.info("Upload an image to start recognition.")

st.markdown("---")
st.subheader("📚 Batch Recognition")
batch_files = st.file_uploader("Upload multiple images",
                                type=['png', 'jpg', 'jpeg'],
                                accept_multiple_files=True)
if batch_files:
    if st.button("Recognise All"):
        results = []
        progress = st.progress(0)
        for i, f in enumerate(batch_files):
            img_b = Image.open(f)
            if use_trocr:
                model, processor = load_trocr()
                r = infer_trocr(img_b, model, processor) if model else 'N/A'
            else:
                model, vocab = load_crnn()
                r = infer_crnn(img_b, model, vocab) if model else 'N/A'
            results.append({'filename': f.name, 'prediction': r})
            progress.progress((i + 1) / len(batch_files))
        import pandas as pd
        df = pd.DataFrame(results)
        st.dataframe(df)
        csv_str = df.to_csv(index=False)
        st.download_button("Download CSV", csv_str, "predictions.csv", "text/csv")