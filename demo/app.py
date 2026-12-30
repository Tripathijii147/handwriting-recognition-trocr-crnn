import os

import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr import split_lines

# Set MODEL_ID to your own fine-tuned checkpoint on Hugging Face once uploaded.
MODEL_ID = os.getenv("MODEL_ID", "microsoft/trocr-base-handwritten")


@st.cache_resource(show_spinner="Loading model...")
def load():
    processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).eval()
    return processor, model


def read_line(img):
    processor, model = load()
    pixels = processor(images=img, return_tensors="pt").pixel_values
    with torch.no_grad():
        ids = model.generate(pixels, max_new_tokens=64)
    return processor.batch_decode(ids, skip_special_tokens=True)[0]


st.title("Handwritten Text Recognition")
st.caption(f"English handwriting | model: {MODEL_ID}")
file = st.file_uploader("Upload a photo of handwriting", type=["png", "jpg", "jpeg"])
if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image.thumbnail((1600, 1600))
    st.image(image)
    if st.button("Recognise", type="primary"):
        lines = split_lines(image)[:20]
        bar = st.progress(0.0)
        out = []
        for i, line in enumerate(lines, 1):
            out.append(read_line(line))
            bar.progress(i / len(lines))
        text = "\n".join(out)
        st.text_area("Recognised text", text, height=200)
        st.download_button("Download .txt", text, "recognised.txt")
