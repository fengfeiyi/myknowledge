"""
RAG 学术论文知识库 - 配置文件
"""
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 数据目录
ORI_DATA_DIR = PROJECT_ROOT / "ori_data"
DATA_DIR = PROJECT_ROOT / "data"
PARSED_DIR = DATA_DIR / "parsed"
CHUNKS_DIR = DATA_DIR / "chunks"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# 确保目录存在
for d in [DATA_DIR, PARSED_DIR, CHUNKS_DIR, VECTORSTORE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# PDF 解析配置
PDF_CONFIG = {
    "min_text_length": 50,  # 过滤过短的文本块
    "max_pages": None,      # None 表示处理所有页
}

# 文本分块配置
CHUNK_CONFIG = {
    "chunk_size": 384,       # 每块目标 token 数（降低以提升语义聚焦度）
    "chunk_overlap": 80,    # 相邻块重叠 token 数（增大避免语义截断丢失）
    "min_chunk_size": 80,   # 最小块长度（配合上下文前缀适当降低）
}

# Embedding 配置
EMBEDDING_CONFIG = {
    "model_name": "BAAI/bge-m3",  # 本地模型，学术文本效果好
    "device": "cpu",              # 可改为 "cuda" 如果有 GPU
    "normalize_embeddings": True,
}

# 向量库配置
VECTORSTORE_CONFIG = {
    "collection_name": "paper_chunks",
    "distance_function": "cosine",
}

# LLM 配置
LLM_CONFIG = {
    "model": "gpt-4o-mini",  # 可改为 gpt-4o 或其他模型
    "temperature": 0.3,
    "max_tokens": 2048,
}

# 检索配置
RETRIEVAL_CONFIG = {
    "top_k": 5,  # 检索返回的 chunk 数量
}
