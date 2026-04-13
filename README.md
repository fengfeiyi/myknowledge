# RAG 学术论文知识库 — 整体解决方案

> 数据集：`ori_data/` 目录下 15 篇目标检测领域经典论文（YOLO 系列、DETR、FPN、Mask R-CNN 等）

---

## 一、系统全景

```
┌─────────────────────────────────────────────────────────┐
│                     用户查询入口                         │
│               （CLI / Web UI / API）                     │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                   查询处理层                             │
│   Query Rewriter → HyDE 增强 → 意图识别                 │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                   检索层                                 │
│   向量检索（稠密） + 关键词检索（稀疏） → 混合排序      │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                   生成层                                 │
│   上下文组装 → Prompt 构建 → LLM 调用 → 答案输出       │
└─────────────────────────────────────────────────────────┘
         ↑
         │  离线构建
┌────────┴────────────────────────────────────────────────┐
│                   知识库构建流水线                       │
│   PDF解析 → 文本清洗 → 分块 → Embedding → 向量存储      │
└─────────────────────────────────────────────────────────┘
```

---

## 二、模块详细设计

### 模块 1：PDF 解析与文本清洗

**职责**：把 PDF 原始文件转化为干净、结构化的文本

| 子任务 | 说明 |
|--------|------|
| PDF 文本提取 | 优先用 `pdfplumber` 或 `pymupdf`，保留标题、段落结构 |
| 学术论文结构识别 | 识别 Abstract / Introduction / Method / Experiment / Conclusion 等 section |
| 噪声清洗 | 去除页眉页脚、页码、参考文献序号、公式乱码 |
| 表格/图注处理 | 图表 caption 单独保留，表格转为文字描述 |
| 元数据提取 | 论文标题、作者、年份、arXiv 编号 |

**输出**：每篇论文的结构化 JSON，包含 `title / sections / metadata`

---

### 模块 2：文本分块（Chunking）

**职责**：把长文本切成适合检索的片段

| 策略 | 说明 |
|------|------|
| 基础策略 | 按 section 边界优先切分，避免语义割裂 |
| 大小控制 | 每块 ~512 token，相邻块 10-20% 重叠（overlap） |
| 小块大块双索引 | 小块（128 token）用于精确匹配，大块（512 token）用于上下文完整性 |
| Chunk 元数据 | 每个 chunk 携带：来源论文、section 名、chunk 序号、page 号 |

> **注意**：学术论文公式密集，公式所在段落应降低权重或单独标注

---

### 模块 3：Embedding 与向量索引

**职责**：将文本转化为向量，支持语义检索

| 组件 | 选型 | 说明 |
|------|------|------|
| Embedding 模型 | `text-embedding-3-small` (OpenAI) 或 `bge-m3` (本地) | 学术文本推荐 bge-m3，中英双语效果好 |
| 向量数据库 | `ChromaDB`（轻量本地）或 `Qdrant`（生产级） | 本项目规模用 ChromaDB 足够 |
| 稀疏索引 | `BM25`（基于 rank_bm25） | 应对精确关键词查询，如模型名 "YOLOX" |
| 索引粒度 | 小块向量 + 大块原文双存储 | 检索用小块，生成用大块 |

---

### 模块 4：查询增强

**职责**：让用户的原始问题更适合检索

| 技术 | 说明 |
|------|------|
| Query Rewriting | 将口语化问题改写为学术化表达 |
| HyDE（假设文档扩展）| 让 LLM 先生成一个假设答案，用假设答案做向量检索，召回率更高 |
| 多查询扩展 | 将一个问题拆解为 3-5 个子查询，分别检索后合并 |
| 意图识别 | 区分「事实型」「比较型」「综述型」查询，走不同检索策略 |

---

### 模块 5：混合检索与重排序（Retrieval & Reranking）

**职责**：召回最相关的 chunks

```
用户问题
    ├── 向量检索 → Top-K 候选（语义相关）
    ├── BM25 检索 → Top-K 候选（关键词匹配）
    └── 合并去重 → Reranker 精排 → Top-N 最终结果
```

| 组件 | 选型 |
|------|------|
| 融合策略 | RRF（Reciprocal Rank Fusion） |
| Reranker | `bge-reranker` 或 `Cohere Rerank API` |
| 过滤 | 按论文来源过滤（用户指定只看某篇论文） |

---

### 模块 6：答案生成

**职责**：基于检索结果生成最终回答

| 子任务 | 说明 |
|--------|------|
| 上下文组装 | 将 Top-N chunks 按相关性排序拼接，控制总 token 数 |
| Prompt 设计 | 明确指示 LLM 只基于提供的上下文回答，减少幻觉 |
| 引用标注 | 答案中标注来源论文和章节（"根据 YOLOv4 论文 Section 3..."） |
| 流式输出 | 支持 streaming 响应，提升体验 |
| 置信度 | 检索分数低时，主动告知用户"文档中未找到明确答案" |

---

### 模块 7：评估

**职责**：量化系统质量，指导迭代

| 评估维度 | 方法 |
|----------|------|
| 检索质量 | Recall@K、MRR、NDCG |
| 生成质量 | RAGAS 框架（Faithfulness / Answer Relevancy / Context Precision） |
| 端到端 | 构建黄金问答集（QA pairs），人工/自动评分 |

---

## 三、技术栈推荐

| 层级 | 工具 |
|------|------|
| PDF 解析 | `pymupdf` + `pdfplumber` |
| 文本分块 | `langchain.text_splitter` 或自定义 |
| Embedding | `bge-m3`（本地免费）或 `text-embedding-3-small`（OpenAI） |
| 向量库 | `ChromaDB`（轻量）|
| 稀疏检索 | `rank_bm25` |
| LLM | GPT-4o / Qwen2.5 / DeepSeek |
| 框架 | LlamaIndex 或 LangChain |
| 评估 | RAGAS |
| UI | Gradio 或 Streamlit |

---

## 四、开发优先级（分阶段）

```
阶段一（MVP）
  └── PDF 解析 → 文本分块 → ChromaDB → 纯向量检索 → LLM 生成

阶段二（质量提升）
  └── BM25 混合检索 + Reranker + Query Rewriting + HyDE

阶段三（产品化）
  └── 评估体系（RAGAS）+ Web UI + 多轮对话记忆
```

---

## 五、目录结构规划

```
myknowledge/
├── ori_data/              # 原始 PDF 文件
├── data/
│   ├── parsed/            # 解析后的结构化 JSON
│   └── chunks/            # 分块后的文本片段
├── vectorstore/           # ChromaDB 本地向量库
├── src/
│   ├── parser.py          # 模块1：PDF 解析
│   ├── chunker.py         # 模块2：文本分块
│   ├── indexer.py         # 模块3：向量索引构建
│   └── generator.py       # 模块4+5+6：检索+生成（MVP 合并）
├── app.py                 # 主入口（CLI + Gradio UI）
├── config.py              # 配置文件
├── requirements.txt       # 依赖列表
├── .env.example           # 环境变量模板
└── README.md              # 本文档
```

## 六、快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY
```

### 3. 构建知识库索引

```bash
python app.py --build
```

这会执行完整流程：PDF 解析 → 文本分块 → 向量索引

### 4. 启动问答

**命令行模式：**
```bash
python app.py
```

**Web UI 模式：**
```bash
python app.py --gradio
```

## 七、模块说明

| 文件 | 功能 |
|------|------|
| `src/parser.py` | PDF 解析，提取文本、章节结构、元数据 |
| `src/chunker.py` | 文本分块，按章节边界切分，支持 overlap |
| `src/indexer.py` | Embedding 生成 + ChromaDB 向量索引 |
| `src/generator.py` | 向量检索 + LLM 答案生成 |
| `app.py` | 主入口，支持 `--build`/`--cli`/`--gradio` |
| `config.py` | 全局配置（路径、模型参数等） |
