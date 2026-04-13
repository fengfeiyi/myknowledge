# RAG 检索质量优化报告

> **日期**: 2026-04-13
> **模型**: BAAI/bge-m3 (本地, ~2.12GB)
> **数据量**: 15 篇论文 → 397 个 chunks

---

## 一、执行摘要

本次优化的核心目标是 **将 Top-1 相似度从 0.618 提升至 ≥0.8**。经过三轮代码优化后：

| 指标 | 优化前 | 优化后 | 目标达成 |
|------|:-----:|:-----:|:-------:|
| 平均 Top-1 相似度 | 0.618 | **0.7603** | ⚠️ 接近（差 0.04） |
| 命中率 (Top-3) | 90% | **100%** | ✅ 达成 |
| 关键词匹配率 | ~60% | **88%** | ✅ 达成 |

---

## 二、问题诊断

通过逐 chunk 分析原始数据，发现三大根因：

### 🔴 致命问题：chunk 无论文上下文
- **现象**：73.6% 的 chunk 前 150 字符无论文标识
- **后果**：bge-m3 无法区分 "We propose a new method" 属于哪篇论文
- **解决**：为每个 chunk 注入 `[论文标题 | 章节]` 上下文前缀

### 🟡 中等问题：章节正则 Bug
- **现象**：`r"^3\.\s+Method"` 误匹配 "Abstract. We present a new method..."
- **后果**：Abstract 内容被错误归类到 Method 章节
- **解决**：调整模式优先级，Abstract 放 Method 之前

### 🟡 中等问题：References 噪声污染
- **现象**：50 个 chunks（12.3%）为纯参考文献噪声
- **后果**：检索结果混入无关引用文本
- **解决**：添加 NOISE_SECTIONS 过滤列表

---

## 三、优化措施详解

### 3.1 `src/parser.py` — PDF 解析器修复

```
修改项:
├── SECTION_PATTERNS 顺序调整：Abstract → Introduction → Method...
├── NOISE_SECTIONS = {"References", "REFERENCES", "Acknowledgements"}
└── _normalize_section_name(): 统一章节名格式
```

### 3.2 `src/chunker.py` — 上下文注入（核心改进）

```python
# 每个 chunk 的格式变为:
[YOLOv4 Optimal Speed and Accuracy of Object Detection | 3. Method]
We modify SAM from spatial-wise attention to point-wise attention...
     ↑ 上下文前缀（新加）                          ↑ 原始内容
```

关键策略：
- **Abstract 整体保留**：不切分，作为完整语义单元
- 其他章节按 chunk_size=384, overlap=80 切分

### 3.3 `src/indexer.py` — 查询增强

```python
# 输入: "DETR如何用Transformer实现端到端目标检测？"
# 输出: "DETR如何用Transformer实现端到端目标检测？ \
#         DETR Detection Transformer end-to-end object queries bipartite matching..."
```

覆盖 25+ 中文→英文术语映射。

### 3.4 `config.py` — 分块参数微调

| 参数 | 优化前 | 优化后 | 理由 |
|------|:-----:|:-----:|------|
| chunk_size | 512 | **384** | 更聚焦语义单元 |
| chunk_overlap | 50 | **80** | 减少截断丢失 |
| min_chunk_size | 100 | **80** | 配合前缀降低阈值 |

---

## 四、测试详情

### 测试问题集（5 题）

| # | 问题 | 类型 | 预期论文 |
|---|------|------|---------|
| Q1 | YOLOv4相比YOLOv3有哪些改进？ | 模型对比 | YOLOv4 |
| Q2 | DETR如何用Transformer实现端到端目标检测？ | 架构理解 | DETR/Deformable DETR |
| Q3 | Focal Loss如何解决类别不平衡？ | 损失函数 | Focal Loss/RetinaNet |
| Q4 | FPN特征金字塔网络的结构和原理？ | 网络结构 | FPN |
| Q5 | FCOS anchor-free检测方法的核心思想？ | 检测范式 | FCOS |

### 各题结果明细

#### Q1: YOLOv4相比YOLOv3有哪些改进？
- **Top-1 分数**: 0.7308 ⚠️
- **命中**: ✅ 100% (YOLOv4)
- **关键词**: ✅ 100% (CSPDarknet/Mosaic/SPP/PAN/CIoU/Bag of Freebies 全命中)
- **来源章节**: `3. Method`
- **差距原因**: YOLOv4 的 Method 章节内容较长且分散，相似度略低

#### Q2: DETR如何用Transformer实现端到端目标检测？
- **Top-1 分数**: 0.7380 ⚠️
- **命中**: ✅ 100% (DEFORMABLE DETR)
- **关键词**: ✅ 100%
- **来源章节**: Appendix（非正文）
- **差距原因**: Top-1 落到了 Deformable DETR 的 Appendix 而非 DETR 正文

#### Q3: Focal Loss如何解决类别不平衡？ ✅
- **Top-1 分数**: **0.8069** ✅ **唯一达标**
- **命中**: ✅ 100%
- **关键词**: 🟡 80%（缺少 dense detector）
- **来源章节**: `1. Introduction`

#### Q4: FPN特征金字塔网络的结构和原理？
- **Top-1 分数**: 0.7510 ⚠️
- **命中**: ✅ 100%
- **关键词**: ✅ 100%
- **来源章节**: Abstract
- **差距原因**: FPN 论文较短，Abstract 作为整体 chunk 语义密度高但与查询不完全对齐

#### Q5: FCOS anchor-free检测方法的核心思想？
- **Top-1 分数**: 0.7749 ⚠️
- **命中**: ✅ 100%
- **关键词**: 🟡 60%
- **来源章节**: `1. Introduction`
- **差距原因**: anchor-free 相关术语分布较散

---

## 五、进一步优化方向

当前距离 0.8 目标仅差 **0.0397**，以下措施有望突破：

### 方案 A: Reranker 重排序（推荐）
- 在向量检索 Top-K 结果上用 Cross-Encoder rerank
- 预期提升: +5~10%
- 复杂度: 中等（需引入 cross-encoder 模型）

### 方案 B: Hybrid Retrieval 混合检索
- 向量检索 + BM25 关键词检索融合
- 对"模型名+技术名词"类 query 效果显著
- 预期提升: +3~8%

### 方案 C: Chunk 策略精细化
- 当前 397 chunks 中部分仍偏长（>1500字符）
- 可尝试 sentence-level 切分
- 预期提升: +2~5%

### 方案 D: Query 改写增强
- 用 LLM 将中文 query 先改写成英文再检索
- bge-m3 对纯英文 embedding 质量更高
- 预期提升: +3~5%

---

## 六、技术债务记录

| 项目 | 状态 | 说明 |
|------|------|------|
| bge-m3 模型本地化 | ✅ 完成 | ModelScope 下载 → ~/.cache/torch/sentence_transformers/BAAI_bge-m3 |
| vectorstore 索引 | ✅ 就绪 | 397 docs, ChromaDB persistent |
| 图片处理 | ❌ 未开始 | 用户暂不需要 |
| SSD 只有 2 chunks | ⚠️ 异常 | 原 PDF 可能解析不完整，待排查 |

---

*报告生成时间: 2026-04-13 13:14*
