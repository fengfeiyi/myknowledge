"""
答案生成模块 - 基于检索结果调用 LLM 生成回答
"""
import os
from typing import Dict, List, Optional
from openai import OpenAI


class AnswerGenerator:
    """答案生成器 - 基于检索上下文生成回答"""
    
    # 系统提示词
    SYSTEM_PROMPT = """你是一个专业的学术论文助手。你的任务是基于提供的论文片段，准确、简洁地回答用户的问题。

重要规则：
1. 只基于提供的上下文回答，不要引入外部知识
2. 如果上下文中没有足够信息，明确告知用户
3. 回答中标注信息来源（论文名称和章节）
4. 使用中文回答，保持学术性和专业性
5. 对于技术细节，尽量准确引用原文
"""
    
    # 回答模板
    ANSWER_TEMPLATE = """基于以下论文片段，请回答用户的问题：

{context}

---

用户问题：{question}

请提供准确、简洁的回答。如果信息来自多个来源，请分别标注。"""
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # 初始化 OpenAI 客户端
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("请提供 API key 或设置 OPENAI_API_KEY 环境变量")
        
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
        )
    
    def _format_context(self, retrieved_chunks: List[Dict]) -> str:
        """
        将检索结果格式化为上下文
        
        Args:
            retrieved_chunks: 检索到的 chunks
            
        Returns:
            格式化后的上下文字符串
        """
        context_parts = []
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            metadata = chunk.get("metadata", {})
            paper_title = metadata.get("paper_title", "Unknown")
            paper_filename = metadata.get("paper_filename", "Unknown")
            section_name = metadata.get("section_name", "Unknown")
            score = chunk.get("score", 0)
            
            context_parts.append(
                f"[{i}] 来源: {paper_filename}\n"
                f"    章节: {section_name}\n"
                f"    相关度: {score:.3f}\n"
                f"    内容:\n{chunk.get('text', '')}\n"
            )
        
        return "\n---\n\n".join(context_parts)
    
    def generate(
        self,
        question: str,
        retrieved_chunks: List[Dict],
        stream: bool = False,
    ) -> Dict:
        """
        生成回答
        
        Args:
            question: 用户问题
            retrieved_chunks: 检索到的相关 chunks
            stream: 是否流式输出
            
        Returns:
            包含回答和元数据的字典
        """
        if not retrieved_chunks:
            return {
                "answer": "抱歉，在论文库中没有找到与问题相关的信息。",
                "sources": [],
                "confidence": "low",
            }
        
        # 格式化上下文
        context = self._format_context(retrieved_chunks)
        
        # 构建消息
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self.ANSWER_TEMPLATE.format(
                context=context,
                question=question,
            )},
        ]
        
        # 调用 LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=stream,
            )
            
            if stream:
                # 流式输出时返回生成器
                return {"stream": response, "sources": retrieved_chunks}
            
            answer = response.choices[0].message.content
            
            # 提取来源信息
            sources = [
                {
                    "paper": chunk["metadata"].get("paper_filename", "Unknown"),
                    "section": chunk["metadata"].get("section_name", "Unknown"),
                    "score": chunk.get("score", 0),
                }
                for chunk in retrieved_chunks
            ]
            
            # 计算置信度
            avg_score = sum(s["score"] for s in sources) / len(sources)
            confidence = "high" if avg_score > 0.8 else "medium" if avg_score > 0.6 else "low"
            
            return {
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
                "model": self.model,
            }
            
        except Exception as e:
            return {
                "answer": f"生成回答时出错: {str(e)}",
                "sources": [],
                "confidence": "error",
                "error": str(e),
            }
    
    def generate_stream(self, question: str, retrieved_chunks: List[Dict]):
        """
        流式生成回答
        
        Args:
            question: 用户问题
            retrieved_chunks: 检索到的 chunks
            
        Yields:
            生成的文本片段
        """
        result = self.generate(question, retrieved_chunks, stream=True)
        
        if "stream" in result:
            for chunk in result["stream"]:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        else:
            yield result.get("answer", "")


class RAGPipeline:
    """RAG 完整流程 - 检索 + 生成"""
    
    def __init__(
        self,
        indexer,
        generator: AnswerGenerator,
        top_k: int = 5,
    ):
        self.indexer = indexer
        self.generator = generator
        self.top_k = top_k
    
    def query(
        self,
        question: str,
        filter_dict: Optional[Dict] = None,
        stream: bool = False,
    ) -> Dict:
        """
        执行完整 RAG 流程
        
        Args:
            question: 用户问题
            filter_dict: 检索过滤条件
            stream: 是否流式输出
            
        Returns:
            包含回答和检索结果的字典
        """
        # 1. 检索
        retrieved = self.indexer.search(
            query=question,
            top_k=self.top_k,
            filter_dict=filter_dict,
        )
        
        # 2. 生成
        if stream:
            return {
                "stream": self.generator.generate_stream(question, retrieved),
                "retrieved_chunks": retrieved,
            }
        
        result = self.generator.generate(question, retrieved)
        result["retrieved_chunks"] = retrieved
        
        return result


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from config import (
        VECTORSTORE_DIR,
        EMBEDDING_CONFIG,
        VECTORSTORE_CONFIG,
        LLM_CONFIG,
        RETRIEVAL_CONFIG,
    )
    from src.indexer import VectorIndexer
    
    # 检查 API key
    if not os.getenv("OPENAI_API_KEY"):
        print("错误: 请设置 OPENAI_API_KEY 环境变量")
        print("示例: export OPENAI_API_KEY='your-api-key'")
        sys.exit(1)
    
    # 初始化索引器
    print("加载索引...")
    indexer = VectorIndexer(
        model_name=EMBEDDING_CONFIG["model_name"],
        device=EMBEDDING_CONFIG["device"],
        normalize_embeddings=EMBEDDING_CONFIG["normalize_embeddings"],
        collection_name=VECTORSTORE_CONFIG["collection_name"],
        vectorstore_dir=VECTORSTORE_DIR,
    )
    
    # 初始化生成器
    generator = AnswerGenerator(
        model=LLM_CONFIG["model"],
        temperature=LLM_CONFIG["temperature"],
        max_tokens=LLM_CONFIG["max_tokens"],
    )
    
    # 创建 RAG 流程
    rag = RAGPipeline(
        indexer=indexer,
        generator=generator,
        top_k=RETRIEVAL_CONFIG["top_k"],
    )
    
    # 交互式测试
    print("\n=== RAG 问答测试 ===")
    print("输入问题（或 'quit' 退出）:\n")
    
    while True:
        question = input("> ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            break
        if not question:
            continue
        
        print("\n检索中...")
        result = rag.query(question)
        
        print(f"\n{'='*50}")
        print(f"问题: {question}")
        print(f"置信度: {result['confidence']}")
        print(f"来源: {len(result['sources'])} 个片段")
        print(f"{'='*50}\n")
        print(f"回答:\n{result['answer']}\n")
        
        print("参考来源:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  [{i}] {source['paper']} - {source['section']} (score: {source['score']:.3f})")
        print()
