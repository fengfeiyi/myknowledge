"""
检索质量对比测试 - 优化前后
验证 Top-1 相似度是否提升到 0.8+
"""
import os
import json
import time
from datetime import datetime

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.indexer import VectorIndexer
from config import VECTORSTORE_DIR, EMBEDDING_CONFIG, VECTORSTORE_CONFIG


# ============================================================
# 测试问题集（覆盖不同类型的检索需求）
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
        "expected_keywords": ["focal loss", "cross-entropy", "class imbalance", "easy examples", "α", "γ", "dense detector"],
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


def evaluate_retrieval(query: str, expected_papers: list, expected_keywords: list,
                       indexer: VectorIndexer) -> dict:
    """评估单个查询的检索结果"""
    
    start = time.time()
    results = indexer.search(query, top_k=5)
    elapsed = time.time() - start
    
    if not results:
        return {"hit_rate": 0, "keyword_match_rate": 0, "top_score": 0, "elapsed": 0}
    
    # Top-1 相似度
    top_score = results[0]["score"]
    
    # 命中率: top-3 结果中是否包含期望论文
    hit_count = sum(
        1 for r in results[:3]
        if any(ep.lower() in r["metadata"]["paper_filename"].lower()
               or ep.lower() in r["metadata"]["paper_title"].lower()
               for ep in expected_papers)
    )
    hit_rate = hit_count / 3
    
    # 关键词匹配率
    matched_kw = 0
    total_text = " ".join(r["text"] for r in results[:3])
    for kw in expected_keywords:
        if kw.lower() in total_text.lower():
            matched_kw += 1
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
    print("检索质量测试 (优化后 - 上下文注入版)")
    print("=" * 70)
    
    # 加载向量库
    print("\n加载向量索引...")
    indexer = VectorIndexer(
        model_name=EMBEDDING_CONFIG["model_name"],
        device=EMBEDDING_CONFIG["device"],
        normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
        collection_name=VECTORSTORE_CONFIG["collection_name"],
        vectorstore_dir=VECTORSTORE_DIR,
    )
    print(f"✓ 索引就绪，共 {indexer.collection.count()} 个文档\n")
    
    # 抽查一个 chunk 看上下文是否生效
    sample_results = indexer.search("test", top_k=1)
    if sample_results:
        print(f"★ chunk 文本样本 (前150字符):")
        print(f'  {sample_results[0]["text"][:150]}')
        print()
    
    # 执行测试
    all_scores = []
    all_hit_rates = []
    all_keyword_rates = []
    all_elapsed = []
    
    report_lines = []
    
    for i, tc in enumerate(TEST_QUERIES, 1):
        q = tc["question"]
        
        eval_result = evaluate_retrieval(
            query=q,
            expected_papers=tc["expected_papers"],
            expected_keywords=tc["expected_keywords"],
            indexer=indexer,
        )
        
        score = eval_result["top_score"]
        hit = eval_result["hit_rate"]
        kw = eval_result["keyword_match_rate"]
        elapsed = eval_result["elapsed"]
        
        all_scores.append(score)
        all_hit_rates.append(hit)
        all_keyword_rates.append(kw)
        all_elapsed.append(elapsed)
        
        # 状态图标
        status = "✅" if score >= 0.80 else ("⚠️" if score >= 0.60 else "❌")
        
        line = f"[Q{i}] {status} Score={score:.4f} | Hit={hit*100:.0f}% | KW={kw*100:.0f}% | {elapsed:.2f}s | {q}"
        print(line)
        report_lines.append(line)
        
        # 打印 Top-1 详情
        if eval_result["results"]:
            r1 = eval_result["results"][0]
            print(f"     → 来源: {r1['metadata']['paper_filename']}")
            print(f"     → 章节: {r1['metadata']['section_name']}")
            text_preview = r1['text'].replace('\n', ' ')[:120]
            print(f"     → 内容: {text_preview}...")
        print()
    
    # 汇总统计
    avg_score = sum(all_scores) / len(all_scores)
    avg_hit = sum(all_hit_rates) / len(all_hit_rates)
    avg_kw = sum(all_keyword_rates) / len(all_keyword_rates)
    avg_time = sum(all_elapsed) / len(all_elapsed)
    
    summary = f"""{'=' * 70}
📊 汇总统计
{'=' * 70}
  测试问题数:      {len(TEST_QUERIES)}
  平均 Top-1 相似度: {avg_score:.4f}   {'✅ 达标(≥0.8)' if avg_score >= 0.8 else '⚠️ 未达标(<0.8)'}
  平均命中率:       {avg_hit*100:.1f}%
  平均关键词匹配率: {avg_kw*100:.1f}%
  平均检索耗时:     {avg_time:.3f}s
  
  各题分数: {[round(s, 3) for s in all_scores]}
  
{'=' * 70}
"""
    print(summary)
    report_lines.append(summary)
    
    # 保存报告
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(
        os.path.dirname(__file__), "logs", 
        f"retrieval_test_optimized_{timestamp}.md"
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 检索质量测试报告 (优化后)\n\n")
        f.write(f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 优化措施\n\n")
        f.write("- parser.py: 修复章节正则 Bug (Abstract 不再被误匹配为 Method)\n")
        f.write("- parser.py: 过滤 References/Acknowledgements 噪声章节\n")
        f.write("- parser.py: 章节名称规范化\n")
        f.write("- chunker.py: 每个 chunk 注入 `[论文标题 | 章节]` 上下文前缀\n")
        f.write("- config.py: chunk_size 512→384, overlap 50→80\n\n")
        f.write("## 详细结果\n\n")
        for line in report_lines:
            f.write(line + "\n")
    
    print(f"✓ 完整报告已保存: {report_path}")


if __name__ == "__main__":
    main()
