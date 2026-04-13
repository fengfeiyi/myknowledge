"""
PDF 解析模块 - 将学术论文 PDF 转换为结构化文本
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional
import fitz  # pymupdf
from tqdm import tqdm


class PDFParser:
    """学术论文 PDF 解析器"""
    
    # 常见的论文章节标题（用于结构识别）
    # 注意：顺序重要！更长的/更具体的模式放前面，避免 "Method" 误匹配到 "Abstract ... method"
    SECTION_PATTERNS = [
        r"^Abstract",          # 必须在 Method 之前
        r"^1\.\s+Introduction",
        r"^1\.\s+INTRODUCTION",
        r"^2\.\s+Related\s+Work",
        r"^2\.\s+Related\s+work",
        r"^3\.\s+(?:Methodology|Method|Approach|Proposed\s+Method)",
        r"^3\.?\s*(?:Methodology|Method|Approach)",
        r"^4\.\s+(?:Experiments?|Experimental\s+Results?)",
        r"^5\.\s+(?:Conclusions?|Conclusion)",
        r"^References$",
        r"^REFERENCES$",
        r"^Acknowledgements?",
        r"^Appendix",
    ]
    
    # 需要过滤的噪声章节
    NOISE_SECTIONS = {"References", "REFERENCES", "Acknowledgements", "Acknowledgement"}
    
    def __init__(self, min_text_length: int = 50):
        self.min_text_length = min_text_length
        self.section_regex = re.compile(
            "|".join(self.SECTION_PATTERNS), 
            re.IGNORECASE
        )
    
    def parse_pdf(self, pdf_path: Path) -> Dict:
        """
        解析单个 PDF 文件
        
        Args:
            pdf_path: PDF 文件路径
            
        Returns:
            包含解析结果的字典
        """
        doc = fitz.open(pdf_path)
        
        # 提取元数据
        metadata = self._extract_metadata(doc, pdf_path)
        
        # 提取文本内容
        full_text = ""
        pages_text = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            if len(text.strip()) >= self.min_text_length:
                pages_text.append({
                    "page_num": page_num + 1,
                    "text": text
                })
                full_text += f"\n\n--- Page {page_num + 1} ---\n\n{text}"
        
        doc.close()
        
        # 识别论文结构
        sections = self._extract_sections(full_text)
        
        # 规范化章节名称
        for sec in sections:
            sec["name"] = self._normalize_section_name(sec["name"])
        
        return {
            "filename": pdf_path.name,
            "metadata": metadata,
            "full_text": full_text,
            "pages": pages_text,
            "sections": sections,
        }
    
    def _extract_metadata(self, doc: fitz.Document, pdf_path: Path) -> Dict:
        """提取 PDF 元数据"""
        meta = doc.metadata
        
        # 尝试从文件名提取标题
        title_from_filename = pdf_path.stem.replace("-", " ").replace("_", " ")
        
        return {
            "title": meta.get("title", "") or title_from_filename,
            "author": meta.get("author", ""),
            "subject": meta.get("subject", ""),
            "creator": meta.get("creator", ""),
            "page_count": len(doc),
            "file_path": str(pdf_path),
        }
    
    def _extract_sections(self, text: str) -> List[Dict]:
        """
        识别论文的章节结构
        
        使用简单的启发式规则：
        1. 查找常见的章节标题
        2. 按标题分割文本
        """
        sections = []
        
        # 按行分割，查找可能的章节标题
        lines = text.split('\n')
        current_section = {"name": "Header", "content": [], "start_line": 0}
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            # 检查是否是章节标题
            is_section_header = False
            for pattern in self.SECTION_PATTERNS:
                if re.match(pattern, line_stripped, re.IGNORECASE):
                    # 保存上一个章节
                    if current_section["content"]:
                        sections.append({
                            "name": current_section["name"],
                            "content": "\n".join(current_section["content"]).strip(),
                            "start_line": current_section["start_line"],
                            "end_line": i - 1,
                        })
                    
                    # 开始新章节
                    current_section = {
                        "name": line_stripped,
                        "content": [],
                        "start_line": i,
                    }
                    is_section_header = True
                    break
            
            if not is_section_header:
                current_section["content"].append(line)
        
        # 保存最后一个章节
        if current_section["content"]:
            sections.append({
                "name": current_section["name"],
                "content": "\n".join(current_section["content"]).strip(),
                "start_line": current_section["start_line"],
                "end_line": len(lines) - 1,
            })
        
        # 过滤空章节 + 噪声章节（References 等）
        sections = [s for s in sections 
                    if len(s["content"]) >= self.min_text_length 
                    and s["name"] not in self.NOISE_SECTIONS]
        
        return sections
    
    def _normalize_section_name(self, name: str) -> str:
        """
        规范化章节名称，消除变体
        
        例如:
          "Abstract. We present a method..." -> "Abstract"
          "1. INTRODUCTION" -> "1. Introduction"
        """
        name = name.strip()
        
        # Abstract 变体
        if name.startswith("Abstract") or name.startswith("ABSTRACT"):
            return "Abstract"
        
        # Introduction
        if re.match(r"^1\.\s*[Ii]ntroduction", name):
            return "1. Introduction"
        
        # Related Work
        if re.match(r"^2\.\s*[Rr]elated", name):
            return "2. Related Work"
        
        # Method / Methodology
        if re.match(r"^3\.\s*(?:[Mm]ethod|[Mm]ethodology|[Aa]pproach)", name):
            return "3. Method"
        
        # Experiments
        if re.match(r"^4\.\s*(?:[Ee]xperiment)", name):
            return "4. Experiments"
        
        # Conclusion
        if re.match(r"^5\.\s*(?:[Cc]onclusion)", name):
            return "5. Conclusion"
        
        return name
    
    def clean_text(self, text: str) -> str:
        """
        清洗文本：去除噪声
        """
        # 去除页眉页脚常见模式
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)  # 单独的行数字（页码）
        text = re.sub(r'\[\d+\]', '', text)  # 参考文献序号
        
        # 合并多个空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 去除每行开头的大量空格
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text.strip()
    
    def parse_all_pdfs(self, input_dir: Path, output_dir: Path) -> List[Path]:
        """
        批量解析目录下的所有 PDF
        
        Args:
            input_dir: 输入 PDF 目录
            output_dir: 输出 JSON 目录
            
        Returns:
            生成的 JSON 文件路径列表
        """
        pdf_files = list(input_dir.glob("*.pdf"))
        output_paths = []
        
        print(f"发现 {len(pdf_files)} 个 PDF 文件")
        
        for pdf_path in tqdm(pdf_files, desc="解析 PDF"):
            try:
                result = self.parse_pdf(pdf_path)
                
                # 清洗文本
                result["full_text"] = self.clean_text(result["full_text"])
                for section in result["sections"]:
                    section["content"] = self.clean_text(section["content"])
                
                # 保存为 JSON
                output_path = output_dir / f"{pdf_path.stem}.json"
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                
                output_paths.append(output_path)
                print(f"✓ {pdf_path.name} -> {output_path.name}")
                
            except Exception as e:
                print(f"✗ 解析失败: {pdf_path.name}, 错误: {e}")
        
        print(f"\n成功解析 {len(output_paths)}/{len(pdf_files)} 个文件")
        return output_paths


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import ORI_DATA_DIR, PARSED_DIR
    
    parser = PDFParser()
    parser.parse_all_pdfs(ORI_DATA_DIR, PARSED_DIR)
