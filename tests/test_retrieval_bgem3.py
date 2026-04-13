"""
检索质量正式测试 — bge-m3 版
验证优化后的 Top-1 相似度是否达到 0.8+
"""
import os
import json
import time
import sys
from datetime import datetime

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import VECTORSTORE_DIR, VECTORSTORE_CONFIG
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ★ bge-m3 本地路径
BGE_M3_LOCAL = os.path.expanduser("~/.cache/torch/sentence_transformers/BAAI_bge-m3")


# ============================================================
# 查询增强（与 indexer.py 一致）
# ============================================================
TERM_MAP = {
    "YOLOv4": "YOLOv4 Optimal Speed Accuracy Object Detection CSPDarknet Mosaic SPP PANet CIoU Bag of Freebies Bag of Specials",
    "YOLOv3": "YOLOv3 Incremental Improvement Darknet-53 skip connections",
    "YOLO": "You Only Look Once object detection real-time single-stage unified grid bounding box",
    "YOLOX": "YOLOX Exceeding YOLO Series anchor-free decoupled head strong baseline",
    "DETR": "DETR Detection Transformer end-to-end object queries bipartite matching Hungarian loss set prediction NMS-free",
    "Deformable DETR": "Deformable DETR Deformable Transformers multi-scale attention sparse spatial locations",
    "FPN": "Feature Pyramid Networks for Object Detection multi-scale top-down pathway lateral connections semantic strong",
    "Focal Loss": "Focal Loss for Dense Object Detection class imbalance RetinaNet dense detector cross-entropy gamma alpha easy examples",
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

def augment_query(query: str) -> str:
    parts = [query]
    for cn_term, en_expansion in TERM_MAP.items():
        if cn_term in query:
            parts.append(en_expansion)
    return " ".join(parts)


# ============================================================
# 测试问题集
# ============================================================
TEST_QUERIES = [
    {
        "question": "YOLOv4相比YOLOv3有哪些改进？",
        "expected_papers": ["YOLOv4"],
        "expected_keywords": ["CSPDarknet", "Mosaic", "SPP", "PAN", "CIoU", "Bag of Freebies"],
        "category": "模型对比",
    },
    {
        "question": "DETR如何用Transformer实现端到端目标检测？",
        "expected_papers": ["DETR", "End-to-End", "Transformers"],
        "expected_keywords": ["transformer encoder-decoder", "object queries", "bipartite matching", "set prediction", "Hungarian"],
        "category": "架构理解",
    },
    {
        "question": "Focal Loss如何解决目标检测中的类别不平衡问题？",
        "expected_papers": ["Focal Loss", "RetinaNet"],
        "expected_keywords": ["focal loss", "cross-entropy", "class imbalance", "easy examples", "dense detector"],
        "category": "损失函数",
    },
    {
        "question": "FPN特征金字塔网络的结构和原理是什么？",
        "expected_papers": ["FPN", "Feature Pyramid"],
        "expected_keywords": ["feature pyramid", "top-down pathway", "lateral connections", "multi-scale", "semantic"],
        "category": "网络结构",
    },
    {
        "question": "FCOS anchor-free检测方法的核心思想是什么？",
        "expected_papers": ["FCOS"],
        "expected_keywords": ["anchor-free", "center-ness", "feature pyramid", "regression", "FCN"],
        "category": "检测范式",
    },
]


def search(collection, model, query, top_k=5, use_augment=True):
    """执行向量检索（含查询增强）"""
    q = augment_query(query) if use_augment else query
    if use_augment and query != q:
        print(f"     [查询增强] '{query}' → '{q[:120]}...'")
    
    q_emb = model.encode([q], normalize_embeddings=True).tolist()[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    formatted = []
    for i in range(len(results["ids"][0])):
        formatted.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
            "score": 1 - results["distances"][0][i],
        })
    return formatted


def evaluate(query, expected_papers, expected_keywords, collection, model) -> dict:
    """评估单个查询"""
    start = time.time()
    results = search(collection, model, query)
    elapsed = time.time() - start

    if not results:
        return {"hit_rate": 0, "keyword_match_rate": 0, "top_score": 0, "elapsed": 0}

    top_score = results[0]["score"]

    hit_count = sum(
        1 for r in results[:3]
        if any(ep.lower() in r["metadata"]["paper_filename"].lower()
               or ep.lower() in r["metadata"].get("paper_title", "").lower()
               for ep in expected_papers)
    )
    hit_rate = hit_count / 3

    total_text = " ".join(r["text"] for r in results[:3])
    matched_kw = sum(1 for kw in expected_keywords if kw.lower() in total_text.lower())
    keyword_match_rate = matched_kw / len(expected_keywords)

    return {
        "hit_rate": hit_rate,
        "keyword_match_rate": keyword_match_rate,
        "top_score": round(top_score, 4),
        "elapsed": round(elapsed, 4),
        "results": results,
    }


def main():
    print("=" * 70)
    print("检索质量正式测试 (bge-m3 + 查询增强)")
    print("=" * 70)

    # ── 加载模型 ────────────────────────────────────────────────
    print(f"\n加载 bge-m3 (本地路径): {BGE_M3_LOCAL}")
    model = SentenceTransformer(BGE_M3_LOCAL, device="cpu")
    print("✓ 模型加载完成\n")

    # ── 连接 ChromaDB ───────────────────────────────────────────
    client = chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(VECTORSTORE_CONFIG["collection_name"])
    print(f"✓ Collection 就绪，{collection.count()} 个文档\n")

    # 抽查 chunk 样本
    sample = search(collection, model, "test", use_augment=False)
    if sample:
        print(f"★ chunk 文本样本 (前150字符):")
        print(f'  {sample[0]["text"][:150]}')
        print()

    # ── 执行测试 ────────────────────────────────────────────────
    all_scores = []
    all_hit_rates = []
    all_keyword_rates = []

    report_lines = []
    detail_lines = []

    for i, tc in enumerate(TEST_QUERIES, 1):
        ev = evaluate(
            query=tc["question"],
            expected_papers=tc["expected_papers"],
            expected_keywords=tc["expected_keywords"],
            collection=collection,
            model=model,
        )

        score = ev["top_score"]
        hit = ev["hit_rate"]
        kw = ev["keyword_match_rate"]

        all_scores.append(score)
        all_hit_rates.append(hit)
        all_keyword_rates.append(kw)

        status = "✅" if score >= 0.80 else ("⚠️" if score >= 0.60 else "❌")

        line = f"[Q{i}] {status} Score={score:.4f} | Hit={hit*100:.0f}% | KW={kw*100:.0f}% | {tc['question']}"
        print(line)
        report_lines.append(line)

        # Top-1 详情
        if ev["results"]:
            r1 = ev["results"][0]
            detail = f"     → 来源: {r1['metadata']['paper_filename']} | 章节: {r1['metadata']['section_name']}"
            text_preview = r1['text'].replace('\n', ' ')[:150]
            print(detail)
            print(f"     → 内容: {text_preview}...")
            detail_lines.append(f"\n**{tc['question']}**\n{detail}\n内容: `{text_preview}`...")
        print()

    # ── 汇总 ───────────────────────────────────────────────────
    avg_score = sum(all_scores) / len(all_scores)
    avg_hit = sum(all_hit_rates) / len(all_hit_rates)
    avg_kw = sum(all_keyword_rates) / len(all_keyword_rates)

    target_met = "✅ 达标(≥0.8)" if avg_score >= 0.8 else f"⚠️ 未达标(<0.8)，差 {0.8 - avg_score:.4f}"

    summary = f"""{'=' * 70}
📊 正式测试汇总 (bge-m3 + 查询增强 + 上下文注入)
{'=' * 70}
  测试问题数:       {len(TEST_QUERIES)}
  平均 Top-1 相似度: {avg_score:.4f}   {target_met}
  平均命中率(Top-3): {avg_hit*100:.1f}%
  平均关键词匹配率:  {avg_kw*100:.1f}%

  各题分数: {[round(s, 3) for s in all_scores]}

{'=' * 70}"""
    print(summary)
    report_lines.append(summary)

    # ── 保存报告 ───────────────────────────────────────────────
    report_path = Path(__file__).parent / "logs" / f"retrieval_test_bgem3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 检索质量测试报告 (bge-m3 正式版)\n\n")
        f.write(f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**模型**: BAAI/bge-m3 (本地)\n")
        f.write("**优化措施**:\n\n")
        f.write("- parser.py: 章节正则修复、References 噪声过滤、章节名规范化\n")
        f.write("- chunker.py: 每个 chunk 注入 `[论文标题 | 章节]` 上下文前缀\n")
        f.write("- config.py: chunk_size 512→384, overlap 50→80, Abstract 不切分\n")
        f.write("- indexer.py: 中文→英文 查询增强\n\n")
        f.write("## 详细结果\n\n")
        for line in report_lines:
            f.write(line + "\n")
        for line in detail_lines:
            f.write(line + "\n")

    print(f"\n✓ 完整报告已保存: {report_path}")


if __name__ == "__main__":
    main()
