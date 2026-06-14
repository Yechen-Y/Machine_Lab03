from transformers import (BlipProcessor, BlipForConditionalGeneration,
                          MarianMTModel, MarianTokenizer)
from PIL import Image
import torch, os

# ── 1. 加载所有模型 ────────────────────────────────────────
print("加载模型中，请稍候...")
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base")
blip = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base")
blip.eval()

tokenizer  = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
translator = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
print("模型加载完成！\n")

def generate_caption(image):
    """生成英文描述"""
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        output = blip.generate(**inputs, max_new_tokens=50)
    return processor.decode(output[0], skip_special_tokens=True)

def translate(text):
    """英文翻译为中文"""
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    with torch.no_grad():
        output = translator.generate(**inputs)
    return tokenizer.decode(output[0], skip_special_tokens=True)

# ── 2. 批量处理 images/ 目录下的所有图片 ──────────────────
img_dir = "images"
results = []
exts = {".jpg", ".jpeg", ".png", ".bmp"}

img_files = [f for f in os.listdir(img_dir)
             if os.path.splitext(f)[1].lower() in exts]

print(f"共找到 {len(img_files)} 张图片，开始处理...\n")

for fname in img_files:
    img_path = os.path.join(img_dir, fname)
    image = Image.open(img_path).convert("RGB")

    caption_en = generate_caption(image)
    caption_zh = translate(caption_en)

    print(f"[{fname}]")
    print(f"英文：{caption_en}")
    print(f"中文：{caption_zh}\n")
    results.append((fname, caption_en, caption_zh))

# ── 3. 保存结果到文本文件 ──────────────────────────────────
with open("results.txt", "w", encoding="utf-8") as f:
    for fname, en, zh in results:
        f.write(f"文件：{fname}\n")
        f.write(f"英文：{en}\n")
        f.write(f"中文：{zh}\n")
        f.write("-" * 40 + "\n")

print(f"全部完成！结果已保存至 results.txt")