"""
向量索引模块 - Embedding 生成 + ChromaDB 存储
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional

# 使用国内 HuggingFace 镜像加速模型下载
# 如需切换回官方源，注释掉下面两行即可
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "info")  # 显示下载进度

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class VectorIndexer:
    """向量索引器 - 管理 Embedding 和向量数据库"""
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        normalize_embeddings: bool = True,
        collection_name: str = "paper_chunks",
        vectorstore_dir: Optional[Path] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.collection_name = collection_name
        self.vectorstore_dir = vectorstore_dir
        
        # 加载 Embedding 模型
        print(f"正在加载 Embedding 模型: {model_name}...")
        self.model = SentenceTransformer(model_name, device=device)
        print("模型加载完成")
        
        # 初始化 ChromaDB
        if vectorstore_dir:
            self.client = chromadb.PersistentClient(
                path=str(vectorstore_dir),
                settings=Settings(anonymized_telemetry=False)
            )
        else:
            self.client = chromadb.Client(settings=Settings(anonymized_telemetry=False))
        
        # 获取或创建 collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Collection '{collection_name}' 就绪")
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        将文本列表转换为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            向量列表
        """
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()
    
    def add_chunks(
        self,
        chunks: List[Dict],
        batch_size: int = 100,
    ) -> int:
        """
        将 chunks 添加到向量数据库
        
        Args:
            chunks: chunk 字典列表
            batch_size: 批量插入大小
            
        Returns:
            成功添加的数量
        """
        total_added = 0
        
        # 分批处理
        for i in tqdm(range(0, len(chunks), batch_size), desc="索引 chunks"):
            batch = chunks[i:i + batch_size]
            
            # 准备数据
            ids = [chunk["id"] for chunk in batch]
            texts = [chunk["text"] for chunk in batch]
            
            # 生成 embeddings
            embeddings = self.embed_texts(texts)
            
            # 准备 metadata
            metadatas = []
            for chunk in batch:
                metadata = {
                    "paper_title": chunk.get("paper_title", ""),
                    "paper_filename": chunk.get("paper_filename", ""),
                    "section_name": chunk.get("section_name", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                }
                metadatas.append(metadata)
            
            # 添加到 collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            
            total_added += len(batch)
        
        return total_added
    
    def index_from_chunks_dir(
        self,
        chunks_dir: Path,
        clear_existing: bool = False,
    ) -> int:
        """
        从 chunks 目录批量构建索引
        
        Args:
            chunks_dir: chunks JSON 文件目录
            clear_existing: 是否清空现有索引
            
        Returns:
            索引的 chunk 数量
        """
        # 清空现有索引（如果需要）
        if clear_existing:
            print("清空现有索引...")
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        
        # 加载所有 chunks
        all_chunks = []
        chunk_files = list(chunks_dir.glob("*_chunks.json"))
        
        print(f"发现 {len(chunk_files)} 个 chunk 文件")
        
        for chunk_file in chunk_files:
            with open(chunk_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
                all_chunks.extend(chunks)
                print(f"  - {chunk_file.name}: {len(chunks)} chunks")
        
        print(f"\n总共 {len(all_chunks)} 个 chunks 待索引")
        
        # 添加到向量库
        count = self.add_chunks(all_chunks)
        
        print(f"\n✓ 成功索引 {count} 个 chunks")
        print(f"  Collection 统计: {self.collection.count()} 个文档")
        
        return count
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        向量检索（含查询增强）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_dict: 过滤条件（如 {"paper_filename": "xxx.pdf"}）
            
        Returns:
            检索结果列表
        """
        # ★ 查询增强：将中文 query 转为中英双语，提升跨语言检索质量
        augmented_query = self._augment_query(query)
        
        # 生成查询向量
        query_embedding = self.embed_texts([augmented_query])[0]
        
        # 执行检索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict,
            include=["documents", "metadatas", "distances"]
        )
        
        # 格式化结果
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "score": 1 - results["distances"][0][i],  # 转换为相似度分数
            })
        
        return formatted_results
    
    def _augment_query(self, query: str) -> str:
        """
        查询增强：将中文问题转为中英混合查询
        
        原理:
        - bge-m3 是多语言模型，对中英混合文本的 embedding 质量更高
        - 论文内容是英文的，在 query 中注入英文关键词可以显著提升召回
        - 使用关键词映射表将中文术语映射到英文
        
        Args:
            query: 原始中文查询
            
        Returns:
            增强后的查询文本
        """
        # 中文 -> 英文 关键词映射（目标检测领域）
        term_map = {
            # 模型名（完整映射，含论文核心关键词）
            "YOLOv4": "YOLOv4 Optimal Speed Accuracy Object Detection CSPDarknet Mosaic SPP PANet CIoU Bag of Freebies Bag of Specials",
            "YOLOv3": "YOLOv3 Incremental Improvement Darknet-53 skip connections",
            "YOLO": "You Only Look Once object detection real-time single-stage unified grid bounding box",
            "YOLOX": "YOLOX Exceeding YOLO Series anchor-free decoupled head strong baseline",
            "YOLO9000": "YOLO9000 Better Faster Stronger joint detection classification hierarchical WordTree",
            "DETR": "DETR Detection Transformer end-to-end object queries bipartite matching Hungarian loss set prediction NMS-free",
            "Deformable DETR": "Deformable DETR Deformable Transformers multi-scale attention sparse spatial locations",
            "FPN": "Feature Pyramid Networks for Object Detection multi-scale top-down pathway lateral connections semantic strong",
            "Focal Loss": "Focal Loss for Dense Object Detection class imbalance RetinaNet dense detector cross-entropy gamma alpha easy examples",
            "FCOS": "FCOS Fully Convolutional One-Stage Object Detection anchor-free center-ness FCN centerness regression",
            "SSD": "SSD Single Shot MultiBox Detector multi-scale feature maps default boxes aspect ratios convolutional predictors",
            "Mask R-CNN": "Mask R-CNN instance segmentation ROI Align mask prediction Faster R-CNN",
            "CenterNet": "CenterNet Objects as Points center point detection keypoint triplet corner heatmap",
            
            # 通用术语（扩展版）
            "目标检测": "object detection object localization recognition images",
            "端到端": "end-to-end pipeline streamlined remove components",
            "Transformer": "Transformer encoder-decoder self-attention cross-attention positional encoding",
            "特征金字塔": "feature pyramid network top-down lateral connections multi-scale semantic information",
            "类别不平衡": "class imbalance foreground background dense detector sampling",
            "anchor-free": "anchor-free anchor-less point-based per-pixel",
            "anchor-based": "anchor-based anchor box prior box default box",
            "卷积": "convolution CNN neural network backbone feature extraction",
            "骨干网络": "backbone network ResNet CSPDarknet VGG feature extractor",
            "非极大值抑制": "NMS non-maximum suppression post-processing duplicate removal",
            "损失函数": "loss function objective optimization training gradient descent",
            "改进": "improvement optimization better faster stronger novel state-of-the-art SOTA",
            "结构": "architecture structure design module component building block",
            "原理": "principle approach method how algorithm technique mechanism",
            "核心思想": "core idea key insight main contribution motivation intuition",
            "如何": "how to approach method algorithm what way mechanism",
            "相比": "compared versus vs improvement over advantage difference baseline",
            "有哪些": "what are improvements advantages differences contributions novelties",
        }
        
        # 在原始 query 后追加英文扩展
        augment_parts = [query]  # 保留原文
        
        for cn_term, en_expansion in term_map.items():
            if cn_term in query:
                augment_parts.append(en_expansion)
        
        return " ".join(augment_parts)
    
    def get_stats(self) -> Dict:
        """获取索引统计信息"""
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "embedding_model": self.model_name,
            "vectorstore_dir": str(self.vectorstore_dir) if self.vectorstore_dir else "in-memory",
        }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import CHUNKS_DIR, VECTORSTORE_DIR, EMBEDDING_CONFIG, VECTORSTORE_CONFIG
    
    # 创建索引器
    indexer = VectorIndexer(
        model_name=EMBEDDING_CONFIG["model_name"],
        device=EMBEDDING_CONFIG["device"],
        normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
        collection_name=VECTORSTORE_CONFIG["collection_name"],
        vectorstore_dir=VECTORSTORE_DIR,
    )
    
    # 构建索引
    count = indexer.index_from_chunks_dir(CHUNKS_DIR, clear_existing=True)
    
    # 打印统计
    print("\n索引统计:")
    for key, value in indexer.get_stats().items():
        print(f"  {key}: {value}")
    
    # 测试检索
    print("\n测试检索:")
    test_query = "YOLO object detection"
    results = indexer.search(test_query, top_k=3)
    print(f"查询: '{test_query}'")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] Score: {r['score']:.3f}")
        print(f"    Source: {r['metadata']['paper_filename']}")
        print(f"    Section: {r['metadata']['section_name']}")
        print(f"    Text: {r['text'][:150]}...")
