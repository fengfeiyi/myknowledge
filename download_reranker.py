"""
从 HuggingFace 镜像下载 Cross-Encoder Reranker — 硬编码文件名版
"""
import os
from huggingface_hub import hf_hub_download

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TARGET_DIR = os.path.expanduser("~/.cache/torch/sentence_transformers/cross-encoder-ms-marco-MiniLM-L-6-v2")
HF_ENDPOINT = "https://hf-mirror.com"

# 这个模型的已知文件列表
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "vocab.txt",
    "sentence_bert_config.json",
]

print(f"下载 {MODEL_ID} → {TARGET_DIR}")
os.makedirs(TARGET_DIR, exist_ok=True)

for fname in FILES:
    fpath = os.path.join(TARGET_DIR, fname)
    
    if os.path.exists(fpath):
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"  ✓ {fname} ({size_mb:.1f} MB)")
        continue
    
    downloaded = hf_hub_download(
        MODEL_ID,
        fname,
        endpoint=HF_ENDPOINT,
        local_dir=TARGET_DIR,
        local_dir_use_symlinks=False,
    )
    size_mb = os.path.getsize(downloaded) / (1024 * 1024)
    print(f"  ↓ {fname} ({size_mb:.1f} MB)")

total_mb = sum(
    os.path.getsize(os.path.join(TARGET_DIR, f))
    for f in os.listdir(TARGET_DIR)
) / (1024 ** 2)
print(f"\n✅ 完成! 总大小: {total_mb:.1f} MB")
