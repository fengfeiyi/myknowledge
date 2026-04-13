"""
检索质量测试脚本（不依赖 LLM / API Key）
测试 5 个目标检测相关问题，评估向量检索的召回质量
"""
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# 设置 HF 镜像（模型已缓存则无影响）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import VECTORSTORE_DIR, EMBEDDING_CONFIG, VECTORSTORE_CONFIG
from src.indexer import VectorIndexer

# ──────────────────────────────────────────────
# 测试问题集
# ──────────────────────────────────────────────
TEST_QUESTIONS = [
    {
        "id": "Q1",
        "question": "YOLOv4 相比 YOLOv3 做了哪些改进？",
        "expected_papers": ["YOLOv4", "YOLOv3"],
        "category": "模型对比",
    },
    {
        "id": "Q2",
        "question": "DETR 是如何用 Transformer 做端到端目标检测的？",
        "expected_papers": ["DETR", "End-to-End"],
        "category": "架构理解",
    },
    {
        "id": "Q3",
        "question": "Focal Loss 的设计动机是什么，如何解决类别不平衡问题？",
        "expected_papers": ["Focal Loss", "RetinaNet"],
        "category": "损失函数",
    },
    {
        "id": "Q4",
        "question": "FPN 特征金字塔网络的结构是怎样的？",
        "expected_papers": ["Feature Pyramid"],
        "category": "网络结构",
    },
    {
        "id": "Q5",
        "question": "FCOS 和 anchor-based 方法有什么本质区别？",
        "expected_papers": ["FCOS"],
        "category": "检测范式",
    },
]


def hit_rate(sources: list, expected_keywords: list) -> float:
    """计算命中率：检索到的来源中有多少包含期望关键词"""
    if not expected_keywords:
        return 1.0
    hit = 0
    for kw in expected_keywords:
        for src in sources:
            paper = src.get("metadata", {}).get("paper_filename", "")
            if kw.lower() in paper.lower():
                hit += 1
                break
    return hit / len(expected_keywords)


def run_tests(top_k: int = 5) -> dict:
    print("=" * 65)
    print("RAG 检索质量测试（纯向量检索，不调用 LLM）")
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    # 初始化索引器
    print("\n正在加载 Embedding 模型和向量库...")
    indexer = VectorIndexer(
        model_name=EMBEDDING_CONFIG["model_name"],
        device=EMBEDDING_CONFIG["device"],
        normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
        collection_name=VECTORSTORE_CONFIG["collection_name"],
        vectorstore_dir=VECTORSTORE_DIR,
    )
    total_docs = indexer.collection.count()
    print(f"✓ 向量库就绪，共 {total_docs} 个文档片段\n")

    results = []
    total_hit = 0.0
    total_avg_score = 0.0
    total_latency = 0.0

    for tq in TEST_QUESTIONS:
        print(f"{'─'*65}")
        print(f"[{tq['id']}] {tq['question']}")
        print(f"类别: {tq['category']} | 期望命中: {tq['expected_papers']}")

        t0 = time.time()
        retrieved = indexer.search(tq["question"], top_k=top_k)
        latency = time.time() - t0

        hit = hit_rate(retrieved, tq["expected_papers"])
        scores = [r["score"] for r in retrieved]
        avg_score = sum(scores) / len(scores) if scores else 0
        top1_score = scores[0] if scores else 0

        total_hit += hit
        total_avg_score += avg_score
        total_latency += latency

        print(f"\n  检索耗时: {latency:.3f}s | Top-1 相似度: {top1_score:.4f} | 均值: {avg_score:.4f} | 命中率: {hit*100:.0f}%")
        print(f"\n  Top-{top_k} 检索结果:")
        for i, r in enumerate(retrieved, 1):
            paper = r["metadata"].get("paper_filename", "?")
            section = r["metadata"].get("section_name", "?")
            score = r["score"]
            snippet = r["text"][:120].replace("\n", " ").strip()
            print(f"    [{i}] score={score:.4f} | {paper}")
            print(f"         section: {section}")
            print(f"         snippet: {snippet}...")

        results.append({
            "id": tq["id"],
            "question": tq["question"],
            "category": tq["category"],
            "expected_papers": tq["expected_papers"],
            "hit_rate": hit,
            "top1_score": top1_score,
            "avg_score": avg_score,
            "latency_s": round(latency, 3),
            "retrieved": [
                {
                    "rank": i + 1,
                    "score": round(r["score"], 4),
                    "paper": r["metadata"].get("paper_filename", ""),
                    "section": r["metadata"].get("section_name", ""),
                    "snippet": r["text"][:200],
                }
                for i, r in enumerate(retrieved)
            ],
        })
        print()

    # ── 汇总 ──
    n = len(TEST_QUESTIONS)
    summary = {
        "test_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": n,
        "vectorstore_docs": total_docs,
        "embedding_model": EMBEDDING_CONFIG["model_name"],
        "top_k": top_k,
        "metrics": {
            "avg_hit_rate": round(total_hit / n, 4),
            "avg_similarity": round(total_avg_score / n, 4),
            "avg_latency_s": round(total_latency / n, 3),
            "total_latency_s": round(total_latency, 3),
        },
        "question_results": results,
    }

    print("=" * 65)
    print("测试汇总")
    print("=" * 65)
    print(f"  总问题数:    {n}")
    print(f"  平均命中率:  {summary['metrics']['avg_hit_rate']*100:.1f}%")
    print(f"  平均相似度:  {summary['metrics']['avg_similarity']:.4f}")
    print(f"  平均检索耗时: {summary['metrics']['avg_latency_s']:.3f}s")
    print()

    return summary


def save_results(summary: dict, log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存 JSON 原始结果
    json_path = log_dir / f"retrieval_test_{ts}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存 Markdown 报告
    md_path = log_dir / f"retrieval_test_{ts}.md"
    metrics = summary["metrics"]
    lines = [
        "# RAG 检索质量测试报告",
        "",
        f"**测试时间**: {summary['test_time']}  ",
        f"**Embedding 模型**: `{summary['embedding_model']}`  ",
        f"**向量库文档数**: {summary['vectorstore_docs']}  ",
        f"**Top-K**: {summary['top_k']}  ",
        "",
        "## 汇总指标",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
        f"| 平均命中率 | {metrics['avg_hit_rate']*100:.1f}% |",
        f"| 平均相似度（cosine） | {metrics['avg_similarity']:.4f} |",
        f"| 平均检索耗时 | {metrics['avg_latency_s']:.3f}s |",
        f"| 总检索耗时 | {metrics['total_latency_s']:.3f}s |",
        "",
        "## 逐题结果",
        "",
    ]

    for r in summary["question_results"]:
        hit_emoji = "✅" if r["hit_rate"] >= 1.0 else ("⚠️" if r["hit_rate"] > 0 else "❌")
        lines += [
            f"### {r['id']} {hit_emoji} — {r['question']}",
            "",
            f"- **类别**: {r['category']}",
            f"- **期望命中**: {r['expected_papers']}",
            f"- **命中率**: {r['hit_rate']*100:.0f}%",
            f"- **Top-1 相似度**: {r['top1_score']:.4f}",
            f"- **均值相似度**: {r['avg_score']:.4f}",
            f"- **检索耗时**: {r['latency_s']}s",
            "",
            "| Rank | Score | 论文 | 章节 |",
            "|------|-------|------|------|",
        ]
        for chunk in r["retrieved"]:
            paper_short = chunk["paper"].replace(".pdf", "")[:50]
            section_short = chunk["section"][:30]
            lines.append(
                f"| {chunk['rank']} | {chunk['score']:.4f} | {paper_short} | {section_short} |"
            )
        lines.append("")

    lines += [
        "## 评估说明",
        "",
        "- **命中率**：Top-K 结果中包含期望论文的比例",
        "- **相似度**：cosine 距离转换后的分数，越高越相关（范围 0~1）",
        "- **检索耗时**：仅包含向量检索时间，不含 LLM 调用",
        "",
        "> 注：此测试为纯检索质量评估，未启用 LLM 答案生成。",
    ]

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"✓ JSON 结果已保存: {json_path}")
    print(f"✓ Markdown 报告已保存: {md_path}")
    return md_path, json_path


if __name__ == "__main__":
    log_dir = Path(__file__).parent / "logs"
    summary = run_tests(top_k=5)
    md_path, json_path = save_results(summary, log_dir)
    print(f"\n完成！报告路径: {md_path}")
