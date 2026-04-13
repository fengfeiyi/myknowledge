"""
从 ModelScope 下载 bge-m3 模型到本地
下载后 sentence_transformers 可直接从本地路径加载
"""
import os
from modelscope import snapshot_download

# ModelScope 上的模型 ID
MODEL_ID = "BAAI/bge-m3"

# 下载目标目录（与 sentence_transformers 缓存格式一致）
CACHE_DIR = os.path.expanduser("~/.cache/torch/sentence_transformers/BAAI_bge-m3")

print(f"从 ModelScope 下载 {MODEL_ID} ...")
print(f"目标目录: {CACHE_DIR}")
print()

# 下载（国内源，速度快）
local_dir = snapshot_download(
    MODEL_ID,
    cache_dir=os.path.expanduser("~/.cache/modelscope/hub"),
)

# 创建软链接或复制到 sentence_transformers 期望的路径
import shutil
if os.path.exists(CACHE_DIR):
    print(f"\n目标目录已存在: {CACHE_DIR}")
else:
    # 复制过去
    shutil.copytree(local_dir, CACHE_DIR)
    print(f"\n✅ 模型已复制到: {CACHE_DIR}")

# 列出文件
print("\n文件列表:")
for f in sorted(os.listdir(CACHE_DIR)):
    fpath = os.path.join(CACHE_DIR, f)
    size_mb = os.path.getsize(fpath) / (1024 * 1024)
    if f.endswith(('.safetensors', '.bin', '.json', '.txt')):
        print(f"  {f} ({size_mb:.1f} MB)")

total_size = sum(
    os.path.getsize(os.path.join(CACHE_DIR, f))
    for f in os.listdir(CACHE_DIR)
) / (1024 ** 3)
print(f"\n总计大小: {total_size:.2f} GB")
