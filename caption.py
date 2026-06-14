from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

# 设置为 Mac 自带支持中文的字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # 或者 'PingFang HK', 'Heiti TC'
# 修复负号 '-' 显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False


# ── 1. 加载模型（首次运行自动下载，约 900MB；之后从缓存读取）──
print("正在加载BLIP模型，请稍候...")
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base")
model.eval()
print("模型加载完成！")

# ── 2. 读取图片 ────────────────────────────────────────────
img_path = "images/test1.jpg"   # 替换为你的图片路径
image = Image.open(img_path).convert("RGB")

# ── 3. 无条件生成：让模型自由描述图片内容 ─────────────────
inputs = processor(image, return_tensors="pt")
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=50)
caption_en = processor.decode(output[0], skip_special_tokens=True)
print(f"英文描述：{caption_en}")

# ── 4. 条件生成：给定提示词，让模型补全描述 ───────────────
prompt = "a photo of"
inputs_cond = processor(image, prompt, return_tensors="pt")
with torch.no_grad():
    output_cond = model.generate(**inputs_cond, max_new_tokens=50)
caption_cond = processor.decode(output_cond[0], skip_special_tokens=True)
print(f"条件描述：{caption_cond}")

# ── 5. 翻译为中文 ──────────────────────────────────────────
# 使用 Helsinki-NLP 的英译中模型（首次运行自动下载，约 300MB）
from transformers import MarianMTModel, MarianTokenizer

print("正在加载翻译模型...")
trans_model_name = "Helsinki-NLP/opus-mt-en-zh"
tokenizer = MarianTokenizer.from_pretrained(trans_model_name)
trans_model = MarianMTModel.from_pretrained(trans_model_name)

inputs_zh = tokenizer(caption_en, return_tensors="pt", padding=True)
translated = trans_model.generate(**inputs_zh)
caption_zh = tokenizer.decode(translated[0], skip_special_tokens=True)
print(f"中文翻译：{caption_zh}")

# ── 6. 可视化并保存结果 ────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
ax.imshow(image)
ax.axis("off")
ax.set_title(
    f"英文：{caption_en}\n中文：{caption_zh}",
    fontsize=11, pad=10
)
plt.tight_layout()
plt.savefig("caption_result.jpg", dpi=150, bbox_inches="tight")
plt.show()
print("结果已保存至 caption_result.jpg")