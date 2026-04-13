"""
RAG 学术论文知识库 - 主入口
支持命令行交互和 Gradio Web UI
"""
import os
import sys
import argparse
from pathlib import Path

# 使用国内 HuggingFace 镜像加速模型下载（需在 import sentence_transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "info")

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    ORI_DATA_DIR,
    PARSED_DIR,
    CHUNKS_DIR,
    VECTORSTORE_DIR,
    EMBEDDING_CONFIG,
    VECTORSTORE_CONFIG,
    LLM_CONFIG,
    RETRIEVAL_CONFIG,
)


def build_index():
    """构建知识库索引（完整流程）"""
    print("=" * 60)
    print("开始构建 RAG 知识库索引")
    print("=" * 60)
    
    # 1. PDF 解析
    print("\n[1/3] PDF 解析...")
    from src.parser import PDFParser
    parser = PDFParser()
    parser.parse_all_pdfs(ORI_DATA_DIR, PARSED_DIR)
    
    # 2. 文本分块
    print("\n[2/3] 文本分块...")
    from src.chunker import TextChunker
    from config import CHUNK_CONFIG
    chunker = TextChunker(
        chunk_size=CHUNK_CONFIG["chunk_size"],
        chunk_overlap=CHUNK_CONFIG["chunk_overlap"],
        min_chunk_size=CHUNK_CONFIG["min_chunk_size"],
    )
    chunker.process_all_papers(PARSED_DIR, CHUNKS_DIR)
    
    # 3. 向量索引
    print("\n[3/3] 向量索引...")
    from src.indexer import VectorIndexer
    indexer = VectorIndexer(
        model_name=EMBEDDING_CONFIG["model_name"],
        device=EMBEDDING_CONFIG["device"],
        normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
        collection_name=VECTORSTORE_CONFIG["collection_name"],
        vectorstore_dir=VECTORSTORE_DIR,
    )
    indexer.index_from_chunks_dir(CHUNKS_DIR, clear_existing=True)
    
    print("\n" + "=" * 60)
    print("✓ 知识库构建完成！")
    print(f"  向量库位置: {VECTORSTORE_DIR}")
    print("=" * 60)


def interactive_cli():
    """命令行交互模式"""
    print("=" * 60)
    print("RAG 学术论文问答系统")
    print("=" * 60)
    
    # 检查 API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  警告: 未设置 OPENAI_API_KEY 环境变量")
        print("请先设置: export OPENAI_API_KEY='your-api-key'")
        return
    
    # 加载索引
    print("\n正在加载知识库...")
    from src.indexer import VectorIndexer
    from src.generator import AnswerGenerator, RAGPipeline
    
    try:
        indexer = VectorIndexer(
            model_name=EMBEDDING_CONFIG["model_name"],
            device=EMBEDDING_CONFIG["device"],
            normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
            collection_name=VECTORSTORE_CONFIG["collection_name"],
            vectorstore_dir=VECTORSTORE_DIR,
        )
        
        generator = AnswerGenerator(
            model=LLM_CONFIG["model"],
            temperature=LLM_CONFIG["temperature"],
            max_tokens=LLM_CONFIG["max_tokens"],
        )
        
        rag = RAGPipeline(
            indexer=indexer,
            generator=generator,
            top_k=RETRIEVAL_CONFIG["top_k"],
        )
        
        print(f"✓ 知识库加载完成，共 {indexer.collection.count()} 个文档片段")
        
    except Exception as e:
        print(f"\n✗ 加载失败: {e}")
        print("请先运行: python app.py --build")
        return
    
    # 交互循环
    print("\n输入问题开始问答（输入 'quit' 退出）:\n")
    
    while True:
        try:
            question = input("> ").strip()
            if question.lower() in ["quit", "exit", "q"]:
                break
            if not question:
                continue
            
            print("\n检索中...")
            result = rag.query(question)
            
            print(f"\n{'─' * 60}")
            print(f"问题: {question}")
            print(f"置信度: {result['confidence']}")
            print(f"{'─' * 60}\n")
            print(f"{result['answer']}\n")
            
            print("参考来源:")
            for i, source in enumerate(result['sources'], 1):
                print(f"  [{i}] {source['paper']} - {source['section']}")
            print()
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}\n")


def launch_gradio():
    """启动 Gradio Web UI"""
    try:
        import gradio as gr
    except ImportError:
        print("请先安装 Gradio: pip install gradio")
        return
    
    # 检查 API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  警告: 未设置 OPENAI_API_KEY 环境变量")
        return
    
    # 加载 RAG 组件
    print("正在加载知识库...")
    from src.indexer import VectorIndexer
    from src.generator import AnswerGenerator, RAGPipeline
    
    indexer = VectorIndexer(
        model_name=EMBEDDING_CONFIG["model_name"],
        device=EMBEDDING_CONFIG["device"],
        normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
        collection_name=VECTORSTORE_CONFIG["collection_name"],
        vectorstore_dir=VECTORSTORE_DIR,
    )
    
    generator = AnswerGenerator(
        model=LLM_CONFIG["model"],
        temperature=LLM_CONFIG["temperature"],
        max_tokens=LLM_CONFIG["max_tokens"],
    )
    
    rag = RAGPipeline(
        indexer=indexer,
        generator=generator,
        top_k=RETRIEVAL_CONFIG["top_k"],
    )
    
    print(f"✓ 知识库加载完成，共 {indexer.collection.count()} 个文档片段")
    
    def answer_question(question):
        if not question.strip():
            return "请输入问题"
        
        result = rag.query(question)
        
        # 格式化来源
        sources_text = "\n\n".join([
            f"[{i}] {s['paper']} - {s['section']} (相关度: {s['score']:.2f})"
            for i, s in enumerate(result['sources'], 1)
        ])
        
        return result['answer'], f"置信度: {result['confidence']}\n\n参考来源:\n{sources_text}"
    
    # 创建 Gradio 界面
    with gr.Blocks(title="RAG 学术论文问答") as demo:
        gr.Markdown("# 📚 RAG 学术论文问答系统")
        gr.Markdown("基于目标检测领域 15 篇经典论文的知识库问答")
        
        with gr.Row():
            with gr.Column(scale=3):
                question_input = gr.Textbox(
                    label="输入你的问题",
                    placeholder="例如：YOLOv4 相比 YOLOv3 有哪些改进？",
                    lines=2,
                )
                submit_btn = gr.Button("提交", variant="primary")
                
            with gr.Column(scale=2):
                gr.Markdown("### 示例问题")
                gr.Markdown("""
                - YOLO 系列的发展历程是怎样的？
                - DETR 相比传统目标检测方法有什么优势？
                - FPN 的特征金字塔结构是如何设计的？
                - Mask R-CNN 如何实现实例分割？
                """)
        
        with gr.Row():
            answer_output = gr.Textbox(label="回答", lines=10)
            sources_output = gr.Textbox(label="来源信息", lines=10)
        
        submit_btn.click(
            fn=answer_question,
            inputs=question_input,
            outputs=[answer_output, sources_output],
        )
        
        question_input.submit(
            fn=answer_question,
            inputs=question_input,
            outputs=[answer_output, sources_output],
        )
    
    demo.launch(share=False)


def main():
    parser = argparse.ArgumentParser(description="RAG 学术论文知识库")
    parser.add_argument(
        "--build",
        action="store_true",
        help="构建知识库索引（完整流程）",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="启动命令行交互模式",
    )
    parser.add_argument(
        "--gradio",
        action="store_true",
        help="启动 Gradio Web UI",
    )
    
    args = parser.parse_args()
    
    if args.build:
        build_index()
    elif args.gradio:
        launch_gradio()
    else:
        # 默认启动 CLI
        interactive_cli()


if __name__ == "__main__":
    main()
