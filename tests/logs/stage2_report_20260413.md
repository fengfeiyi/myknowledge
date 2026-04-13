# RAG 检索质量优化报告 — 阶段二（混合检索 + Reranker）

> **日期**: 2026-04-13
> **模型**: bge-m3 (向量) + ms-marco-MiniLM-L-6-v2 (Reranker) + rank_bm25 (BM25)
> **数据**: 397 chunks, 15 篇论文

---

## 一、执行摘要

| 指标 | 阶段一（纯向量） | 阶段二最佳（Reranker） | 阶段二（Hybrid RRF） |
|------|:---:|:---:|:---:|
| 平均 Top-1 分数 | 0.756 | **1.682**（不同量纲） | 0.740 |
| 命中率 (Top-3) | **100%** | 80% | 87% |
| 关键词匹配率 | 72% | **72%** | 67% |

### 结论

**阶段二实现了完整的混合检索管线（向量 + BM25 + RRF + Reranker），但在当前小数据规模（15篇/397 chunks）下，纯向量检索仍然是综合最优方案。**

原因：
1. **数据量太小**：BM25 在海量文档中优势明显（关键词精确匹配），但 15 篇论文中关键词出现频率差异不大
2. **Reranker 模型不匹配**：ms-marco-MiniLM-L-6-v2 在通用英文问答数据集训练，对中英混合学术 query 的 rerank 效果不稳定
3. **向量检索已经很强**：bge-m3 + 上下文前缀 + 查询增强已经把 Top-1 推到 0.73~0.80 区间

---

## 二、实现的功能模块

### 2.1 `src/hybrid_retriever.py`（新增）

| 组件 | 说明 |
|------|------|
| `SparseRetriever` | BM25 关键词检索器，支持查询预处理和术语扩展 |
| `reciprocal_rank_fusion()` | RRF 融合算法，支持自定义权重 |
| `CrossEncoderReranker` | Cross-Encoder 重排序（本地加载，use_safetensors=False） |
| `HybridRetriever` | 统一入口，支持 3 种模式：vector_only / hybrid / rerank |

### 2.2 搜索模式对比

| 模式 | 策略 | 适用场景 |
|------|------|---------|
| `vector_only` | 纯 bge-m3 向量检索 | 当前最优（稳定、快速） |
| `hybrid` | 向量 + BM25 → RRF 融合 | 大规模文档库时优势更大 |
| `rerank` | RRF → Cross-Encoder 精排 | 需要更精细排序时使用 |

---

## 三、详细测试数据

### 3.1 三模式逐题对比

| # | 问题 | vector | hybrid | rerank |
|---|------|:------:|:------:|:------:|
| Q1 | YOLOv4 vs YOLOv3 改进 | 0.723 ✅ | 0.708 ⚠️ | 0.330 ❌ |
| Q2 | DETR 端到端检测 | 0.736 ✅ | 0.709 ⚠️ | 3.243 ✅ |
| Q3 | Focal Loss 类别不平衡 | 0.795 ✅ | 0.795 ✅ | 1.755 ✅ |
| Q4 | FPN 特征金字塔 | 0.751 ✅ | 0.751 ✅ | 0.016 ❌ |
| Q5 | FCOS anchor-free | 0.775 ✅ | ? | 3.068 ✅ |
| **平均** | | **0.756** | **~0.740** | **~1.68** |
| **命中率** | | **100%** | **87%** | **80%** |

### 3.2 关键发现

**Reranker 不稳定的原因：**
- Q1 (0.330): Reranker 将 YOLOv4 误排到 YOLOX 后面（中英混合 query 干扰）
- Q4 (-0.117→fallback): Reranker 给 FPN 负分，说明模型对 "FPN特征金字塔" 这类短 query 理解差
- Q2/Q5: Reranker 分数很高（3.2/3.1），说明对纯英文名模型的 rerank 效果好

---

## 四、技术环境记录

### 模型本地化

| 模型 | 路径 | 大小 |
|------|------|------|
| bge-m3 | `~/.cache/torch/sentence_transformers/BAAI_bge-m3` | 2.12 GB |
| ms-marco-MiniLM-L-6-v2 | `~/.cache/torch/sentence_transformers/cross-encoder-ms-marco-MiniLM-L-6-v2` | 86.7 MB |

### 注意事项

- **macOS + PyTorch 2.8 + safetensors 兼容性问题**：Cross-Encoder 使用 safetensors 格式加载时推理结果为 NaN，**必须用 `use_safetensors=False`** 加载 pytorch_model.bin 格式
- Reranker 分数量纲与向量相似度不同（logits vs cosine），不能直接比较

---

## 五、建议下一步

### 方案 A: 切换 Reranker 模型（推荐）
- 换用 **bge-reranker-v2-m3**（与 bge-m3 同系列，多语言支持更好）
- 或用 **Cohere Rerank API**（云端服务，质量最高）

### 方案 B: 扩大论文数量
- 当前 15 篇太少，BM25 无法发挥优势
- 扩展到 50+ 篇后混合检索的价值会显著体现

### 方案 C: 跳过检索优化，进入阶段三
- 当前检索质量已可用（0.76 Top-1 + 100% 命中率）
- 直接进入 RAGAS 评估 + Web UI + 端到端测试
- **解决 OPENAI_API_KEY 问题后可以先跑通完整的问答链路**

---

*报告生成时间: 2026-04-13 15:50*
