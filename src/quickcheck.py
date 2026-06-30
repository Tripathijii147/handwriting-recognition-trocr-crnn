# quick_check.py — drop in project root, run once
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch, sys

ckpt = 'outputs/checkpoints/trocr_best'
processor = TrOCRProcessor.from_pretrained(ckpt)
model = VisionEncoderDecoderModel.from_pretrained(ckpt).to('cuda')
model.eval()

# grab any word image from your IAM words folder
img = Image.open(sys.argv[1]).convert('RGB')
pv = processor(images=img, return_tensors='pt').pixel_values.to('cuda')

with torch.no_grad():
    out = model.generate(pv, max_new_tokens=64)
print(processor.decode(out[0], skip_special_tokens=True))