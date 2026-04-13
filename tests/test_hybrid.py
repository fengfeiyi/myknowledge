"""
阶段二混合检索测试 — 分步验证
Step 1: BM25 索引 + 向量+BM25 融合（不使用 Reranker）
Step 2: 下载 Reranker 模型后跑完整版
"""
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CHUNKS_DIR, VECTORSTORE_DIR, VECTORSTORE_CONFIG
from src.hybrid_retriever import HybridRetriever, SparseRetriever


# ============================================================
# 测试问题集
# ============================================================
TEST_QUERIES = [
    {
        "question": "YOLOv4相比YOLOv3有哪些改进？",
        "expected_papers": ["YOLOv4"],
        "expected_keywords": ["CSPDarknet", "Mosaic", "SPP", "PAN", "CIoU", "Bag of Freebies"],
    },
    {
        "question": "DETR如何用Transformer实现端到端目标检测？",
        "expected_papers": ["DETR", "End-to-End", "Transformers"],
        "expected_keywords": ["transformer encoder-decoder", "object queries", "bipartite matching", "set prediction", "Hungarian"],
    },
    {
        "question": "Focal Loss如何解决目标检测中的类别不平衡问题？",
        "expected_papers": ["Focal Loss", "RetinaNet"],
        "expected_keywords": ["focal loss", "cross-entropy", "class imbalance", "easy examples", "dense detector"],
    },
    {
        "question": "FPN特征金字塔网络的结构和原理是什么？",
        "expected_papers": ["FPN", "Feature Pyramid"],
        "expected_keywords": ["feature pyramid", "top-down pathway", "lateral connections", "multi-scale", "semantic"],
    },
    {
        "question": "FCOS anchor-free检测方法的核心思想是什么？",
        "expected_papers": ["FCOS"],
        "expected_keywords": ["anchor-free", "center-ness", "feature pyramid", "regression", "FCN"],
    },
]


def evaluate(question, expected_papers, expected_keywords, retriever, use_reranker=False):
    """评估单个查询"""
    t0 = time.time()
    results, info = retriever.search(
        question, top_k=5, use_reranker=use_reranker
    )
    elapsed = time.time() - t0

    if not results:
        return {"top_score": 0, "hit_rate": 0, "kw_match": 0, "elapsed": elapsed, "info": info}

    top_score = round(results[0]["score"], 4)

    # 命中率
    hit_count = sum(
        1 for r in results[:3]
        if any(ep.lower() in r["metadata"]["paper_filename"].lower()
               or ep.lower() in r["metadata"].get("paper_title", "").lower()
               for ep in expected_papers)
    )
    hit_rate = hit_count / 3

    # 关键词匹配
    total_text = " ".join(r["text"] for r in results[:3])
    kw_match = sum(1 for kw in expected_keywords if kw.lower() in total_text.lower())
    kw_rate = kw_match / len(expected_keywords)

    return {
        "top_score": top_score,
        "hit_rate": hit_rate,
        "kw_match": kw_rate,
        "elapsed": round(elapsed, 3),
        "info": info,
        "results": results,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"  # hybrid | rerank | vector | all

    modes_to_test = {
        "vector": "vector_only",
        "hybrid": "hybrid_rrf", 
        "rerank": "rerank",
    }

    if mode == "all":
        test_modes = modes_to_test
    elif mode in modes_to_test:
        test_modes = {mode: modes_to_test[mode]}
    else:
        test_modes = {mode: mode}

    for short_name, search_mode in test_modes.items():
        print("=" * 70)
        print(f"混合检索测试 (模式: {short_name})")
        print("=" * 70)

        # 每次重新初始化（避免缓存干扰）
        retriever = HybridRetriever(
            vectorstore_dir=VECTORSTORE_DIR,
            chunks_dir=CHUNKS_DIR,
        )

        all_scores = []
        all_hits = []
        all_kws = []
        report_lines = []

        for i, tc in enumerate(TEST_QUERIES, 1):
            ev = evaluate(
                tc["question"], tc["expected_papers"], tc["expected_keywords"],
                retriever, use_reranker=(search_mode == "rerank"),
            )

            # ★ 传入 mode 参数
            from src.hybrid_retriever import HybridRetriever as HR
            t0 = time.time()
            results, info = retriever.search(
                tc["question"], top_k=5, mode=search_mode
            )
            elapsed = time.time() - t0

            score = results[0]["score"] if results else 0
            hit = sum(
                1 for r in results[:3]
                if any(ep.lower() in r["metadata"]["paper_filename"].lower()
                       or ep.lower() in r["metadata"].get("paper_title", "").lower()
                       for ep in tc["expected_papers"])
            ) / 3
            total_text = " ".join(r["text"] for r in results[:3])
            kw = sum(1 for kw2 in tc["expected_keywords"] if kw2.lower() in total_text.lower()) / len(tc["expected_keywords"])

            all_scores.append(round(score, 4))
            all_hits.append(hit)
            all_kws.append(kw)

            status = "✅" if score >= 0.80 else ("⚠️" if score >= 0.60 else "❌")
            extra = f"| V={info['vector_top1_score']:.3f} B25={info['bm25_top1_score']:.3f}"
            if info.get("use_reranker"):
                extra += f" RE={info.get('reranker_top1_score', 'N/A')}"

            line = f"[Q{i}] {status} Score={score:.4f} | Hit={hit*100:.0f}% | KW={kw*100:.0f}% {extra}"
            print(line)
            report_lines.append(line)

            if results:
                print(f"     → {results[0]['metadata']['paper_filename']} | {results[0]['metadata']['section_name']}")
            print()

        avg_score = sum(all_scores) / len(all_scores)
        avg_hit = sum(all_hits) / len(all_hits)
        avg_kw = sum(all_kws) / len(all_kws)

        target = "✅ 达标(≥0.8)" if avg_score >= 0.8 else f"⚠️ 未达标({avg_score:.4f})"

        summary = f"""{'=' * 70}
📊 汇总 ({short_name})
{'=' * 70}
  平均 Top-1 分数:   {avg_score:.4f}   {target}
  平均命中率(Top-3): {avg_hit*100:.1f}%
  平均关键词匹配率:  {avg_kw*100:.1f}%
  各题分数: {all_scores}
{'=' * 70}"""
        print(summary)
        report_lines.append(summary)

        # 保存
        from datetime import datetime
        out_dir = Path(__file__).parent / "logs"
        out_dir.mkdir(exist_ok=True)
        report_path = out_dir / f"test_{short_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(report_path, "w") as f:
            f.write(f"# 混合检索测试 ({short_name})\n\n")
            for line in report_lines:
                f.write(line + "\n")

        print(f"\n✓ 报告: {report_path}\n")
        print()


if __name__ == "__main__":
    main()
