"""
检索质量对比测试 — 轻量模型验证版
使用 all-MiniLM-L6-v2 验证优化后的检索质量
"""
import os
import json
import time
import sys
from datetime import datetime

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from pathlib import Path
PROJECT_ROOT = Path(__file__).parent  # tests/
sys.path.insert(0, str(PROJECT_ROOT.parent))  # 项目根目录

from config import VECTORSTORE_DIR, VECTORSTORE_CONFIG, CHUNKS_DIR
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ★ 轻量模型
LIGHT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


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


def search(collection, model, query, top_k=5):
    """执行向量检索"""
    q_emb = model.encode([query], normalize_embeddings=True).tolist()[0]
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


def evaluate(query: str, expected_papers, expected_keywords, collection, model) -> dict:
    """评估单个查询"""
    start = time.time()
    results = search(collection, model, query)
    elapsed = time.time() - start

    if not results:
        return {"hit_rate": 0, "keyword_match_rate": 0, "top_score": 0, "elapsed": 0}

    top_score = results[0]["score"]

    # 命中率 (top-3)
    hit_count = sum(
        1 for r in results[:3]
        if any(ep.lower() in r["metadata"]["paper_filename"].lower()
               or ep.lower() in r["metadata"]["paper_title"].lower()
               for ep in expected_papers)
    )
    hit_rate = hit_count / 3

    # 关键词匹配率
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
    print("检索质量测试 (轻量模型验证版)")
    print(f"模型: {LIGHT_MODEL}")
    print("=" * 70)

    # ── 加载模型 ────────────────────────────────────────────────
    print(f"\n加载模型: {LIGHT_MODEL} ...")
    model = SentenceTransformer(LIGHT_MODEL, device="cpu")
    print("✓ 模型加载完成\n")

    # ── 连接 ChromaDB ───────────────────────────────────────────
    client = chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(VECTORSTORE_CONFIG["collection_name"])
    print(f"✓ Collection 就绪，{collection.count()} 个文档\n")

    # 抽查 chunk 样本
    sample = search(collection, model, "test", top_k=1)
    if sample:
        print(f"★ chunk 文本样本 (前150字符):")
        print(f'  {sample[0]["text"][:150]}')
        print()

    # ── 执行测试 ────────────────────────────────────────────────
    all_scores = []
    all_hit_rates = []
    all_keyword_rates = []

    report_lines = []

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
            print(f"     → 来源: {r1['metadata']['paper_filename']}")
            print(f"     → 章节: {r1['metadata']['section_name']}")
            text_preview = r1['text'].replace('\n', ' ')[:120]
            print(f"     → 内容: {text_preview}...")
        print()

    # ── 汇总 ───────────────────────────────────────────────────
    avg_score = sum(all_scores) / len(all_scores)
    avg_hit = sum(all_hit_rates) / len(all_hit_rates)
    avg_kw = sum(all_keyword_rates) / len(all_keyword_rates)

    summary = f"""{'=' * 70}
📊 汇总统计 (轻量模型 {LIGHT_MODEL})
{'=' * 70}
  测试问题数:      {len(TEST_QUERIES)}
  平均 Top-1 相似度: {avg_score:.4f}
  平均命中率:       {avg_hit*100:.1f}%
  平均关键词匹配率: {avg_kw*100:.1f}%

  各题分数: {[round(s, 3) for s in all_scores]}

⚠️ 注意：此结果使用轻量模型验证流程正确性。
   切换回 bge-m3 后分数会有所不同（通常更高）。
{'=' * 70}"""

    print(summary)
    report_lines.append(summary)

    # 保存报告
    report_path = Path(__file__).parent / "logs" / f"retrieval_test_light_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 检索质量测试报告 (轻量模型验证)\n\n")
        f.write(f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**模型**: {LIGHT_MODEL}\n")
        f.write("\n## 详细结果\n\n")
        for line in report_lines:
            f.write(line + "\n")

    print(f"\n✓ 完整报告已保存: {report_path}")


if __name__ == "__main__":
    main()
