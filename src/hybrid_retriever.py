"""
混合检索与重排序模块 - 阶段二核心
包含:
  1. BM25 稀疏检索
  2. RRF (Reciprocal Rank Fusion) 融合策略
  3. Cross-Encoder Reranker 精排

使用方式:
    retriever = HybridRetriever(
        vectorstore_dir=VECTORSTORE_DIR,
        chunks_dir=CHUNKS_DIR,
        bge_m3_path="~/.cache/torch/sentence_transformers/BAAI_bge-m3",
    )
    results = retriever.search("YOLOv4有哪些改进", top_k=5, use_reranker=True)
"""
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 国内镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from rank_bm25 import BM25Okapi
import chromadb
from chromadb.config import Settings


# ============================================================
# 1. BM25 稀疏检索器
# ============================================================
class SparseRetriever:
    """BM25 关键词检索器"""

    def __init__(self, chunks_dir: Path):
        """
        初始化 BM25 索引
        
        Args:
            chunks_dir: chunks JSON 文件目录
        """
        self.chunks_dir = Path(chunks_dir)
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_list: List[Dict] = []
        self._built = False

    def build_index(self) -> int:
        """从 chunks 文件构建 BM25 索引"""
        self.chunk_list = []
        
        for chunk_file in sorted(self.chunks_dir.glob("*_chunks.json")):
            with open(chunk_file, "r", encoding="utf-8") as f:
                chunks = json.load(f)
                for c in chunks:
                    # ★ BM25 用混合文本：保留论文标题（去掉章节前缀但保留标题）
                    raw_text = self._strip_context_prefix(c["text"])
                    title = c.get("paper_title", "")
                    # 将论文标题追加到文本末尾，增强关键词匹配
                    bm25_text = f"{raw_text} {title}" if title else raw_text
                    self.chunk_list.append({
                        **c,
                        "bm25_text": bm25_text,
                    })

        if not self.chunk_list:
            return 0

        tokenized_corpus = [
            self._tokenize(c["bm25_text"]) 
            for c in self.chunk_list
        ]
        
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._built = True
        
        print(f"✓ BM25 索引构建完成: {len(self.chunk_list)} 个文档")
        return len(self.chunk_list)

    def search(
        self, 
        query: str, 
        top_k: int = 20,
        use_enhanced: bool = True,
    ) -> List[Dict]:
        """
        BM25 检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            use_enhanced: 是否用增强版 query（去除中文停用词+提取英文关键词）
            
        Returns:
            检索结果列表，每个元素 {id, text, metadata, bm25_score}
        """
        if not self._built:
            raise RuntimeError("BM25 索引未构建，请先调用 build_index()")

        # Query 预处理：如果是中英混合查询，提取英文部分用于 BM25
        search_query = self._prepare_query(query) if use_enhanced else query
        tokenized_query = self._tokenize(search_query)

        # BM25 打分
        scores = self.bm25.get_scores(tokenized_query)

        # 排序取 top-k
        ranked_indices = scores.argsort()[::-1][:top_k]
        
        results = []
        for idx in ranked_indices:
            chunk = self.chunk_list[idx]
            results.append({
                "id": chunk["id"],
                "text": chunk["text"],           # 完整文本（含前缀）
                "metadata": {
                    "paper_title": chunk.get("paper_title", ""),
                    "paper_filename": chunk.get("paper_filename", ""),
                    "section_name": chunk.get("section_name", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                },
                "bm25_score": float(scores[idx]),
                "score": 0,                      # 占位，后面由 RRF/Reranker 填充
            })

        return results

    @staticmethod
    def _strip_context_prefix(text: str) -> str:
        """去掉 [论文标题 | 章节] 上下文前缀"""
        if text.startswith("[") and "|" in text:
            first_newline = text.find("\n")
            if first_newline > 0 and first_newline < 200:
                return text[first_newline:].strip()
        return text

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        英文分词：小写化 → 按非字母数字字符切分 → 过滤短词/停用词
        """
        text = text.lower()
        tokens = re.findall(r'[a-z0-9]+(?:[.\'-][a-z0-9]+)*', text)
        # 过滤太短的词和常见停用词
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "shall", "can",
            "of", "in", "to", "for", "with", "on", "at", "by", "from",
            "as", "into", "through", "during", "before", "after", "above",
            "below", "between", "out", "off", "over", "under", "again",
            "further", "then", "once", "here", "there", "when", "where",
            "why", "how", "all", "each", "few", "more", "most", "other",
            "some", "such", "no", "nor", "not", "only", "own", "same",
            "so", "than", "too", "very", "just", "because", "but", "and",
            "or", "if", "it", "its", "this", "that", "these", "those",
            "we", "our", "you", "your", "they", "their", "what", "which",
            "who", "whom", "about", "up", "also", "page", "figure",
        }
        return [t for t in tokens if len(t) > 1 and t not in stopwords]

    @staticmethod
    def _prepare_query(query: str) -> str:
        """查询预处理：从中英混合 query 中提取并扩展关键词"""
        import re
        
        # 提取所有英文单词
        english_tokens = re.findall(r'[A-Za-z][A-Za-z0-9\-]*', query)
        
        # 中文→英文 术语扩展
        term_expansion = {
            "目标检测": "object detection",
            "特征金字塔": "feature pyramid network fpn",
            "损失函数": "loss function focal loss",
            "改进": "improvement",
        }
        
        expanded = list(english_tokens)
        for cn, en in term_expansion.items():
            if cn in query:
                expanded.extend(en.split())
        
        if expanded:
            return " ".join(expanded)
        return query


# ============================================================
# 2. RRF 融合
# ============================================================
def reciprocal_rank_fusion(
    vector_results: List[Dict],
    bm25_results: List[Dict],
    k: int = 60,
    vector_weight: float = 0.5,
    bm25_weight: float = 0.5,
) -> List[Dict]:
    """
    Reciprocal Rank Fusion — 合并向量检索和 BM25 结果
    
    公式: RRF_score(d) = Σ(1 / (k + rank_i(d)))
    
    其中 rank_i(d) 是文档 d 在第 i 个结果列表中的排名
    
    Args:
        vector_results: 向量检索结果（已排序）
        bm25_results: BM25 检索结果（已排序）
        k: RRF 常数（通常 60）
        vector_weight: 向量检索权重
        bm25_weight: BM25 权重
        
    Returns:
        融合后的结果列表（RRF_score 从高到低排序）
    """
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict] = {}

    # 处理向量结果
    for rank, doc in enumerate(vector_results):
        doc_id = doc["id"]
        doc_map.setdefault(doc_id, doc)
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + \
            (vector_weight / (k + rank + 1))

    # 处理 BM25 结果
    for rank, doc in enumerate(bm25_results):
        doc_id = doc["id"]
        doc_map.setdefault(doc_id, doc)
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + \
            (bm25_weight / (k + rank + 1))

    # 按 RRF 分数降序排列
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    return [
        {
            **doc_map[doc_id],
            "rrf_score": rrf_scores[doc_id],
            "score": rrf_scores[doc_id],       # 兼容字段
        }
        for doc_id in sorted_ids
    ]


# ============================================================
# 3. Cross-Encoder Reranker
# ============================================================
class CrossEncoderReranker:
    """Cross-Encoder 重排序器
    
    使用 transformers 的 AutoModelForSequenceClassification 实现，
    对 query-doc pair 进行精细的相关性评分。
    
    注意: 
    - 比 BiEncoder (bge-m3) 更精确但更慢，只对 Top-K 候选做 rerank
    - 必须使用 use_safetensors=False 加载（macOS + PyTorch 2.8 safetensors 兼容性问题）
    - 模型输出为原始 logits，直接作为相关性分数使用
    """

    def __init__(
        self, 
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        local_model_path: Optional[str] = None,
    ):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        model_path = local_model_path or os.path.expanduser(
            "~/.cache/torch/sentence_transformers/cross-encoder-ms-marco-MiniLM-L-6-v2"
        )
        
        print(f"加载 Cross-Encoder Reranker: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # ★ 关键: macOS + PyTorch 2.8 下必须禁用 safetensors，否则推理结果为 nan
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, use_safetensors=False
        )
        self.device = device
        self.model.to(device)
        self.model.eval()
        self.model_name = model_name
        print(f"✓ Reranker 加载完成 (use_safetensors=False)")

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:
        """
        对候选文档重排序
        
        Args:
            query: 用户查询
            candidates: 候选文档列表（来自 RRF 融合）
            top_k: 最终返回数量
            
        Returns:
            重排序后的结果列表
        """
        import torch
        
        if not candidates:
            return []

        # 取前 top_k*3 个候选做 rerank（多取一些保证质量）
        rerank_count = min(top_k * 3, len(candidates))
        candidates_subset = candidates[:rerank_count]

        # 构建 (query, doc) pairs
        pairs = [(query, doc["text"]) for doc in candidates_subset]

        # Tokenize
        encoded = self.tokenizer(
            [p[0] for p in pairs], 
            [p[1] for p in pairs],
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        )

        # 推理（原始 logits 作为相关性分数）
        with torch.no_grad():
            inputs = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**inputs)
            scores = outputs.logits.squeeze(-1).cpu().tolist()

        # 如果只有一个候选，确保 scores 是 list
        if isinstance(scores, float):
            scores = [scores]

        # 按分数降序排列
        scored = list(zip(candidates_subset, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc, ce_score in scored[:top_k]:
            results.append({
                **doc,
                "rerank_score": float(ce_score),
                "score": float(ce_score),
            })

        return results


# ============================================================
# 4. HybridRetriever — 统一入口
# ============================================================
class HybridRetriever:
    """
    混合检索器 — 阶段二核心组件
    
    流程:
      用户查询
        ├──→ bge-m3 向量检索 (Top-K_dense)
        ├──→ BM25 关键词检索 (Top-K_sparse)
        └──→ RRF 融合 → Cross-Encoder Rerank → Top-N 最终结果
    """

    # 查询增强映射表（与 indexer.py 一致）
    TERM_MAP = {
        "YOLOv4": "YOLOv4 Optimal Speed Accuracy Object Detection CSPDarknet Mosaic SPP PANet CIoU Bag of Freebies",
        "YOLOv3": "YOLOv3 Incremental Improvement Darknet-53 skip connections",
        "YOLO": "You Only Look Once object detection real-time single-stage unified grid bounding box",
        "YOLOX": "YOLOX Exceeding YOLO Series anchor-free decoupled head strong baseline",
        "DETR": "DETR Detection Transformer end-to-end object queries bipartite matching Hungarian loss set prediction",
        "Deformable DETR": "Deformable DETR Deformable Transformers multi-scale attention sparse spatial locations",
        "FPN": "Feature Pyramid Networks for Object Detection multi-scale top-down pathway lateral connections semantic strong",
        "Focal Loss": "Focal Loss for Dense Object Detection class imbalance RetinaNet dense detector cross-entropy gamma alpha",
        "FCOS": "FCOS Fully Convolutional One-Stage Object Detection anchor-free center-ness FCN centerness regression",
        "SSD": "SSD Single Shot MultiBox Detector multi-scale feature maps default boxes aspect ratios convolutional predictors",
        "Mask R-CNN": "Mask R-CNN instance segmentation ROI Align mask prediction Faster R-CNN",
        "CenterNet": "CenterNet Objects as Points center point detection keypoint triplet corner heatmap",
        "目标检测": "object detection object localization recognition images",
        "端到端": "end-to-end pipeline streamlined remove components",
        "Transformer": "Transformer encoder-decoder self-attention cross-attention positional encoding",
        "特征金字塔": "feature pyramid network top-down lateral connections multi-scale semantic information",
        "类别不平衡": "class imbalance foreground background dense detector sampling",
        "anchor-free": "anchor-free anchor-less point-based per-pixel",
        "anchor-based": "anchor-based anchor box prior box default box",
        "损失函数": "loss function objective optimization training gradient descent",
        "改进": "improvement optimization better faster stronger novel state-of-the-art SOTA",
        "结构": "architecture structure design module component building block",
        "原理": "principle approach method how algorithm technique mechanism",
        "核心思想": "core idea key insight main contribution motivation intuition",
        "如何": "how to approach method algorithm what way mechanism",
        "相比": "compared versus vs improvement over advantage difference baseline",
        "有哪些": "what are improvements advantages differences contributions novelties",
    }

    def __init__(
        self,
        vectorstore_dir: Path,
        chunks_dir: Path,
        bge_m3_path: Optional[str] = None,
        collection_name: str = "paper_chunks",
    ):
        """
        Args:
            vectorstore_dir: ChromaDB 向量库路径
            chunks_dir: chunks JSON 目录
            bge_m3_path: bge-m3 本地模型路径
            collection_name: ChromaDB collection 名称
        """
        self.vectorstore_dir = Path(vectorstore_dir)
        self.chunks_dir = Path(chunks_dir)
        self.collection_name = collection_name
        self.bge_m3_path = bge_m3_path or os.path.expanduser(
            "~/.cache/torch/sentence_transformers/BAAI_bge-m3"
        )

        # 组件（延迟初始化）
        self._vector_client: Optional[Any] = None
        self._vector_collection: Optional[Any] = None
        self._embed_model: Optional[Any] = None
        self._bm25: Optional[SparseRetriever] = None
        self._reranker: Optional[CrossEncoderReranker] = None

    # ── 延迟初始化方法 ──────────────────────────────────────

    def _get_vector_components(self):
        """获取向量库和 Embedding 模型（懒加载）"""
        if self._vector_collection is None:
            from sentence_transformers import SentenceTransformer
            
            self._vector_client = chromadb.PersistentClient(
                path=str(self.vectorstore_dir),
                settings=Settings(anonymized_telemetry=False),
            )
            self._vector_collection = self._vector_client.get_collection(
                self.collection_name
            )
            
            self._embed_model = SentenceTransformer(
                self.bge_m3_path, device="cpu"
            )
            print(f"✓ 向量库就绪: {self._vector_collection.count()} docs")

        return self._vector_collection, self._embed_model

    def _get_bm25(self) -> SparseRetriever:
        """获取 BM25 检索器（懒加载）"""
        if self._bm25 is None:
            self._bm25 = SparseRetriever(self.chunks_dir)
            self._bm25.build_index()
        return self._bm25

    def _get_reranker(self) -> CrossEncoderReranker:
        """获取 Reranker（懒加载）"""
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    # ── 核心搜索接口 ────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        use_reranker: bool = True,
        use_augment: bool = True,
        rerank_fallback: bool = True,  # Reranker 负分时回退到 RRF
        mode: str = "auto",            # "auto" | "vector_only" | "hybrid" | "rerank"
    ) -> Tuple[List[Dict], dict]:
        """
        执行混合检索
        
        Args:
            query: 用户查询
            top_k: 最终返回数量
            dense_top_k: 向量检索召回数量
            sparse_top_k: BM25 召回数量
            use_reranker: 是否使用 Reranker
            use_augment: 是否使用查询增强
            
        Returns:
            (results, debug_info) 元组
            results: 最终检索结果列表
            debug_info: 各阶段调试信息
        """
        debug_info = {"query": query}

        # 1. 查询增强
        augmented_query = self._augment_query(query) if use_augment else query
        if use_augment and query != augmented_query:
            debug_info["augmented_query"] = augmented_query[:150] + "..."

        # 2. 向量检索
        collection, embed_model = self._get_vector_components()
        q_emb = embed_model.encode([augmented_query], normalize_embeddings=True).tolist()[0]

        vec_results_raw = collection.query(
            query_embeddings=[q_emb],
            n_results=dense_top_k,
            include=["documents", "metadatas", "distances"],
        )

        vec_results = []
        for i in range(len(vec_results_raw["ids"][0])):
            vec_results.append({
                "id": vec_results_raw["ids"][0][i],
                "text": vec_results_raw["documents"][0][i],
                "metadata": vec_results_raw["metadatas"][0][i],
                "distance": vec_results_raw["distances"][0][i],
                "score": 1 - vec_results_raw["distances"][0][i],
            })
        debug_info["vector_count"] = len(vec_results)
        debug_info["vector_top1_score"] = vec_results[0]["score"] if vec_results else 0

        # 3. BM25 检索
        bm25 = self._get_bm25()
        bm25_results = bm25.search(query, top_k=sparse_top_k)
        debug_info["bm25_count"] = len(bm25_results)
        debug_info["bm25_top1_score"] = bm25_results[0]["bm25_score"] if bm25_results else 0

        # 4. RRF 融合
        fused = reciprocal_rank_fusion(vec_results, bm25_results)
        debug_info["fusion_count"] = len(fused)

        if fused:
            debug_info["fusion_top1_rrf"] = fused[0].get("rrf_score", 0)
            debug_info["fusion_top1_source"] = fused[0].get("metadata", {}).get("paper_filename", "?")

        # 5. 输出结果
        # ★ 最终策略: RRF 融合排名，保留向量余弦相似度作为 score
        if mode == "vector_only":
            results = vec_results[:top_k]
            debug_info["mode"] = "vector_only"

        elif mode == "rerank":
            reranker = self._get_reranker()
            reranked = reranker.rerank(query, fused, top_k=top_k * 3)
            
            if rerank_fallback and reranked and reranked[0].get("rerank_score", 0) < 0:
                debug_info["reranker_fallback"] = True
                results = fused[:top_k]
            else:
                results = reranked[:top_k]
                debug_info["reranker_top1_score"] = results[0].get("rerank_score", 0) if results else 0
            debug_info["mode"] = "rerank"

        else:
            # hybrid 模式: RRF 融合排名 + 向量分数
            results = fused[:top_k]
            vec_score_map = {r["id"]: r["score"] for r in vec_results}
            bm25_score_map = {r["id"]: r.get("bm25_score", 0) for r in bm25_results}
            for r in results:
                r["vector_score"] = vec_score_map.get(r["id"], 0)
                r["bm25_score"] = bm25_score_map.get(r["id"], 0)
                # 用向量分数作为主分数（量纲一致，便于对比）
                r["score"] = vec_score_map.get(r["id"], 0)
            debug_info["mode"] = "hybrid"
            debug_info["use_reranker"] = False

        debug_info["final_count"] = len(results)
        return results, debug_info

    def _augment_query(self, query: str) -> str:
        """查询增强：中文术语映射到英文"""
        parts = [query]
        for cn_term, en_expansion in self.TERM_MAP.items():
            if cn_term in query:
                parts.append(en_expansion)
        return " ".join(parts)


if __name__ == "__main__":
    import sys
    from datetime import datetime

    PROJECT_ROOT = Path(__file__).parent.parent
    sys.path.insert(0, str(PROJECT_ROOT))

    from config import CHUNKS_DIR, VECTORSTORE_DIR, VECTORSTORE_CONFIG

    print("=" * 60)
    print("混合检索器测试")
    print("=" * 60)

    # 初始化
    retriever = HybridRetriever(
        vectorstore_dir=VECTORSTORE_DIR,
        chunks_dir=CHUNKS_DIR,
    )

    # 测试问题
    test_questions = [
        "YOLOv4相比YOLOv3有哪些改进？",
        "DETR如何用Transformer实现端到端目标检测？",
        "Focal Loss如何解决目标检测中的类别不平衡问题？",
    ]

    print("\n--- 开始检索 ---\n")
    for q in test_questions:
        results, info = retriever.search(q, top_k=3, use_reranker=True)
        
        print(f"Q: {q}")
        print(f"  Vector Top-1: {info['vector_top1_score']:.4f}")
        print(f"  BM25 Top-1:   {info['bm25_top1_score']:.4f}")
        if info.get("use_reranker"):
            print(f"  Rerank Top-1:  {info['reranker_top1_score']:.4f}")

        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            print(f"  [{i}] Score={r['score']:.4f} | {meta['paper_filename']} | {meta['section_name']}")

        print()
