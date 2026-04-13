"""
重建向量索引脚本 — bge-m3 正式版
模型已从 ModelScope 下载到本地 ~/.cache/torch/sentence_transformers/BAAI_bge-m3
"""
import sys
import json
import time
from pathlib import Path

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CHUNKS_DIR, VECTORSTORE_DIR, VECTORSTORE_CONFIG, EMBEDDING_CONFIG

# ★ bge-m3 本地路径（从 sentence_transformers 缓存加载）
BGE_M3_LOCAL = os.path.expanduser("~/.cache/torch/sentence_transformers/BAAI_bge-m3")

print("=" * 60)
print("重建向量索引（bge-m3 正式版）")
print(f"模型: {BGE_M3_LOCAL}")
print(f"chunks: {CHUNKS_DIR}")
print(f"vectorstore: {VECTORSTORE_DIR}")
print("=" * 60)

# ── 1. 加载 chunks ──────────────────────────────────────────────
t0 = time.time()
all_chunks = []
chunk_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))
print(f"\n发现 {len(chunk_files)} 个 chunk 文件")
for f in chunk_files:
    with open(f, encoding="utf-8") as fp:
        chunks = json.load(fp)
    all_chunks.extend(chunks)
print(f"总 chunks: {len(all_chunks)}")

# ── 2. 加载 bge-m3（本地，无需下载）── ──────────────────────────
import torch
print(f"\n从本地路径加载 bge-m3 ...")
from sentence_transformers import SentenceTransformer
model = SentenceTransformer(BGE_M3_LOCAL, device="cpu")
print(f"✓ 模型加载完成 ({time.time()-t0:.1f}s)")

# ── 3. ChromaDB 清空重建 ────────────────────────────────────────
import chromadb
from chromadb.config import Settings

client = chromadb.PersistentClient(
    path=str(VECTORSTORE_DIR),
    settings=Settings(anonymized_telemetry=False),
)

try:
    client.delete_collection(VECTORSTORE_CONFIG["collection_name"])
    print("已清空旧 collection")
except Exception:
    pass

collection = client.create_collection(
    name=VECTORSTORE_CONFIG["collection_name"],
    metadata={"hnsw:space": "cosine"},
)
print(f"✓ Collection 创建完成\n")

# ── 4. 批量入库 ────────────────────────────────────────────────
BATCH_SIZE = 50
total_added = 0
t_embed_start = time.time()

for i in range(0, len(all_chunks), BATCH_SIZE):
    batch = all_chunks[i : i + BATCH_SIZE]
    texts = [c["text"] for c in batch]
    ids   = [c["id"]   for c in batch]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).tolist()

    metadatas = [
        {
            "paper_title":    c.get("paper_title", ""),
            "paper_filename": c.get("paper_filename", ""),
            "section_name":   c.get("section_name", ""),
            "chunk_index":    c.get("chunk_index", 0),
        }
        for c in batch
    ]

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    total_added += len(batch)
    elapsed = time.time() - t_embed_start
    print(f"  [{total_added:>4}/{len(all_chunks)}]  {elapsed:.1f}s", flush=True)

total_time = time.time() - t0
print(f"\n{'='*60}")
print(f"✅ 索引重建完成！共 {collection.count()} 个文档")
print(f"   总耗时: {total_time:.1f}s")
