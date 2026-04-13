"""
文本分块模块 - 将解析后的论文文本切分为适合检索的 chunks
"""
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class Chunk:
    """文本块数据结构"""
    id: str                    # 唯一标识
    text: str                  # 块内容
    paper_title: str           # 来源论文标题
    paper_filename: str        # 来源文件名
    section_name: str          # 所属章节
    chunk_index: int           # 在章节中的序号
    start_pos: int             # 在章节中的起始位置
    end_pos: int               # 在章节中的结束位置
    page_num: Optional[int]    # 页码（如果有）
    
    def to_dict(self) -> Dict:
        return asdict(self)


class TextChunker:
    """文本分块器 - 按章节边界切分，支持滑动窗口 + 上下文增强"""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def _build_context_prefix(
        self, 
        paper_title: str, 
        section_name: str,
        paper_filename: str,
    ) -> str:
        """
        构建上下文前缀
        
        将论文标题和章节信息注入到每个 chunk 的开头，
        使 Embedding 模型能感知当前 chunk 的归属和语义定位。
        
        格式: [论文标题 | 章节]
        """
        # 清理标题中的多余空格
        clean_title = " ".join(paper_title.split())
        return f"[{clean_title} | {section_name}]"
    
    def _enrich_chunk_text(
        self,
        raw_text: str,
        paper_title: str,
        section_name: str,
        paper_filename: str,
    ) -> str:
        """
        为 chunk 文本添加上下文前缀
        
        这是提升检索相似度的核心技巧:
        - 裸文本 "the backbone uses CSPNet..." -> 不知道是哪篇论文
        - 带上下文 "[YOLOv4: Optimal Speed and Accuracy... | 3. Method] the backbone uses CSPNet..." 
          -> bge-m3 能精确匹配到 YOLO 相关查询
        """
        prefix = self._build_context_prefix(paper_title, section_name, paper_filename)
        return f"{prefix}\n{raw_text}"
    
    def _estimate_tokens(self, text: str) -> int:
        """
        估算 token 数量（简单按字符数/4 估算）
        实际应用中可以用 tiktoken 更精确计算
        """
        return len(text) // 4
    
    def _split_text(self, text: str) -> List[str]:
        """
        将长文本按 chunk_size 切分，保留重叠
        
        策略：
        1. 优先按句子边界切分（.!? 结尾）
        2. 句子太长则按段落边界（\n\n）
        3. 都不行则强制按字符数切分
        """
        if self._estimate_tokens(text) <= self.chunk_size:
            return [text] if len(text) >= self.min_chunk_size else []
        
        chunks = []
        sentences = self._split_to_sentences(text)
        
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = self._estimate_tokens(sentence)
            
            # 如果当前句子本身超过 chunk_size，需要强制切分
            if sentence_length > self.chunk_size:
                # 先保存当前累积的内容
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    # 保留重叠部分
                    overlap_text = self._get_overlap_text(current_chunk)
                    current_chunk = [overlap_text] if overlap_text else []
                    current_length = self._estimate_tokens(overlap_text) if overlap_text else 0
                
                # 强制切分长句子
                for i in range(0, len(sentence), self.chunk_size * 4):
                    chunk = sentence[i:i + self.chunk_size * 4]
                    if len(chunk) >= self.min_chunk_size:
                        chunks.append(chunk)
                continue
            
            # 检查加入当前句子是否会超出限制
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # 保存当前 chunk
                chunks.append(" ".join(current_chunk))
                
                # 计算重叠部分
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                current_length = self._estimate_tokens(" ".join(current_chunk))
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # 保存最后一个 chunk
        if current_chunk:
            final_text = " ".join(current_chunk)
            if len(final_text) >= self.min_chunk_size:
                chunks.append(final_text)
        
        return chunks
    
    def _split_to_sentences(self, text: str) -> List[str]:
        """将文本分割为句子列表"""
        import re
        # 简单的句子分割规则
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _get_overlap_text(self, sentences: List[str]) -> str:
        """获取重叠部分的文本"""
        overlap_tokens = 0
        overlap_sentences = []
        
        # 从后往前取句子，直到达到 overlap 大小
        for sentence in reversed(sentences):
            sentence_tokens = self._estimate_tokens(sentence)
            if overlap_tokens + sentence_tokens > self.chunk_overlap:
                break
            overlap_sentences.insert(0, sentence)
            overlap_tokens += sentence_tokens
        
        return " ".join(overlap_sentences)
    
    def _generate_chunk_id(
        self,
        paper_filename: str,
        section_name: str,
        chunk_index: int
    ) -> str:
        """生成 chunk 的唯一 ID"""
        content = f"{paper_filename}:{section_name}:{chunk_index}"
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def chunk_paper(self, paper_data: Dict) -> List[Chunk]:
        """
        将单篇论文切分为 chunks
        
        Args:
            paper_data: parser 输出的论文数据结构
            
        Returns:
            Chunk 对象列表
        """
        chunks = []
        paper_title = paper_data.get("metadata", {}).get("title", "Unknown")
        paper_filename = paper_data.get("filename", "unknown.pdf")
        
        sections = paper_data.get("sections", [])
        
        # 如果没有识别到章节，把整个文本作为一个大章节处理
        if not sections:
            sections = [{
                "name": "Full Text",
                "content": paper_data.get("full_text", ""),
            }]
        
        for section in sections:
            section_name = section.get("name", "Unknown Section")
            section_content = section.get("content", "")
            
            if len(section_content) < self.min_chunk_size:
                continue
            
            # ★ Abstract 整体作为单个 chunk，不切分
            # 原因: Abstract 是论文最精炼的语义摘要，与用户查询匹配度最高
            if section_name.lower() == "abstract":
                chunk_texts = [section_content]
            else:
                # 其他章节正常切分
                chunk_texts = self._split_text(section_content)
            
            # 创建 Chunk 对象（带上下文增强）
            start_pos = 0
            for idx, chunk_text in enumerate(chunk_texts):
                chunk_id = self._generate_chunk_id(
                    paper_filename, section_name, idx
                )
                
                # ★ 核心改进: 为 chunk 文本添加上下文前缀
                enriched_text = self._enrich_chunk_text(
                    raw_text=chunk_text,
                    paper_title=paper_title,
                    section_name=section_name,
                    paper_filename=paper_filename,
                )
                
                chunk = Chunk(
                    id=chunk_id,
                    text=enriched_text,  # 使用增强后的文本
                    paper_title=paper_title,
                    paper_filename=paper_filename,
                    section_name=section_name,
                    chunk_index=idx,
                    start_pos=start_pos,
                    end_pos=start_pos + len(enriched_text),
                    page_num=None,
                )
                
                chunks.append(chunk)
                start_pos += len(enriched_text)
        
        return chunks
    
    def process_all_papers(
        self,
        parsed_dir: Path,
        output_dir: Path
    ) -> List[Path]:
        """
        批量处理所有解析后的论文
        
        Args:
            parsed_dir: 解析后的 JSON 文件目录
            output_dir: 输出 chunks 的目录
            
        Returns:
            生成的 chunk 文件路径列表
        """
        json_files = list(parsed_dir.glob("*.json"))
        output_paths = []
        
        print(f"发现 {len(json_files)} 个解析文件")
        
        for json_path in json_files:
            try:
                # 读取解析结果
                with open(json_path, 'r', encoding='utf-8') as f:
                    paper_data = json.load(f)
                
                # 切分
                chunks = self.chunk_paper(paper_data)
                
                # 保存
                output_path = output_dir / f"{json_path.stem}_chunks.json"
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(
                        [chunk.to_dict() for chunk in chunks],
                        f,
                        ensure_ascii=False,
                        indent=2
                    )
                
                output_paths.append(output_path)
                print(f"✓ {json_path.name}: {len(chunks)} chunks")
                
            except Exception as e:
                print(f"✗ 处理失败: {json_path.name}, 错误: {e}")
        
        print(f"\n成功处理 {len(output_paths)}/{len(json_files)} 个文件")
        total_chunks = sum(
            len(json.load(open(p, 'r', encoding='utf-8')))
            for p in output_paths
        )
        print(f"总共生成 {total_chunks} 个 chunks")
        
        return output_paths


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import PARSED_DIR, CHUNKS_DIR, CHUNK_CONFIG
    
    chunker = TextChunker(
        chunk_size=CHUNK_CONFIG["chunk_size"],
        chunk_overlap=CHUNK_CONFIG["chunk_overlap"],
        min_chunk_size=CHUNK_CONFIG["min_chunk_size"],
    )
    
    chunker.process_all_papers(PARSED_DIR, CHUNKS_DIR)
