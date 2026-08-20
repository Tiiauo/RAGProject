import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.logger import logger


class NodeDocumentSplit(NodeBase):
    """按 Markdown 标题构建逻辑章节树，再把章节正文切成检索片段。

    树结构不以嵌套 JSON 写入数据库，而是通过 section_id、parent_section_id
    和 heading_path 扁平保存。Milvus 擅长检索扁平记录，这几个字段已经足够
    在回答阶段恢复章节归属，也避免为暂未实现的目录编辑功能增加新存储层。
    """

    name = "node_document_split"

    def __init__(self):
        super().__init__()
        # 标准 ATX Markdown 标题，支持 H1-H6；要求 # 后为空白或行结束。
        self.title_pattern = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+|$)(.*)$")
        self.code_pattern = re.compile(r"^(`{3,}|~{3,})")
        # 书籍正文比旧设备手册的 300/0 更需要连续上下文。这里保留为类属性，
        # 有真实评测数据后再决定是否外置成环境配置。
        self.chunk_size = 600
        self.chunk_overlap = 80

    def process(self, state: ImportGraphState):
        md_content, file_title = self.get_md_content(state)
        document_id = state.get("document_id") or state.get("task_id")
        if not document_id:
            raise ValueError("未提供 document_id/task_id")

        normalized = md_content.replace("\r\n", "\n").replace("\r", "\n")
        sections = self.split_sections(file_title, normalized, document_id)
        chunks = self.split_long_sections(sections, state, document_id)
        if not chunks:
            raise ValueError("文档没有可入库的正文")
        return {"document_id": document_id, "chunks": chunks}

    def split_sections(self, file_title: str, md_content: str, document_id: str) -> list[dict]:
        """使用标题栈把 H1-H6 转换成带父节点和完整路径的扁平章节。

        遇到 level=N 的标题时，弹出栈中所有 level>=N 的节点；此时新的栈顶
        就是它最近的上级标题。正文只属于当前章节，不把子章节正文重复塞进
        父章节，避免同一段文字生成多份向量。
        """
        sections = []
        heading_stack = []
        section_index = 0
        in_code_block = False
        code_fence = None

        # 标题前的前言归入虚拟根章节；如果没有前言，它不会生成空切片。
        current = {
            "section_id": f"{document_id}:s0",
            "parent_section_id": "",
            "heading_level": 0,
            "heading_path": [],
            "title": "No title",
            "file_title": file_title,
        }
        current_lines = []

        for raw_line in md_content.split("\n"):
            stripped = raw_line.strip()
            fence_match = self.code_pattern.match(stripped)
            if fence_match:
                marker = fence_match.group(1)
                if not in_code_block:
                    in_code_block, code_fence = True, marker[0]
                elif marker.startswith(code_fence):
                    in_code_block, code_fence = False, None
                current_lines.append(raw_line.rstrip())
                continue

            heading_match = None if in_code_block else self.title_pattern.match(raw_line)
            if not heading_match:
                # 只移除行尾空格，保留列表、引用和缩进代码的左侧结构。
                current_lines.append(raw_line.rstrip())
                continue

            if any(line.strip() for line in current_lines):
                sections.append({**current, "content": "\n".join(current_lines).strip()})

            level = len(heading_match.group(1))
            title = heading_match.group(2).strip() or heading_match.group(1)
            while heading_stack and heading_stack[-1]["heading_level"] >= level:
                heading_stack.pop()

            parent = heading_stack[-1] if heading_stack else None
            section_index += 1
            current = {
                "section_id": f"{document_id}:s{section_index}",
                "parent_section_id": parent["section_id"] if parent else "",
                "heading_level": level,
                "heading_path": [item["title"] for item in heading_stack] + [title],
                "title": title,
                "file_title": file_title,
            }
            heading_stack.append(current)
            # 标题只追加一次，修复旧实现中第二个及后续标题重复的问题。
            current_lines = [raw_line.rstrip()]

        if any(line.strip() for line in current_lines):
            sections.append({**current, "content": "\n".join(current_lines).strip()})
        return sections

    def split_long_sections(self, sections: list[dict], state: ImportGraphState, document_id: str) -> list[dict]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
        )
        source_filename = Path(state.get("local_file_path") or state.get("md_path") or "").name
        image_assets = state.get("image_assets") or []
        chunks = []

        for section in sections:
            title = section["title"]
            real_content = self.get_real_content(title, section["content"])
            parts = [real_content] if len(real_content) <= self.chunk_size else splitter.split_text(real_content)

            for part_index, part in enumerate(parts):
                # 空章节仍保留标题本身，方便“某章是否存在”类问题被召回。
                body = part.strip() or title
                chunk_content = body if title == "No title" else f"{title}\n\n{body}"
                image_ids = [
                    image["image_id"]
                    for image in image_assets
                    if image.get("url") and image["url"] in chunk_content
                ]
                chunks.append({
                    "chunk_id": f"{section['section_id']}:c{part_index}",
                    "document_id": document_id,
                    "section_id": section["section_id"],
                    "parent_section_id": section["parent_section_id"],
                    "heading_level": section["heading_level"],
                    "heading_path": " / ".join(section["heading_path"]),
                    "title": title,
                    "content": chunk_content,
                    "content_len": len(chunk_content),
                    "file_title": section["file_title"],
                    "source_filename": source_filename or f"{section['file_title']}.md",
                    "part": part_index,
                    "image_ids": image_ids,
                })
        return chunks

    @staticmethod
    def get_md_content(state: ImportGraphState):
        file_title = state.get("file_title", "")
        if not file_title:
            raise ValueError("未提供文件标题")

        md_content = state.get("md_content", "")
        if isinstance(md_content, str) and md_content.strip():
            return md_content, file_title

        md_path = state.get("md_path", "")
        if not md_path:
            raise ValueError("未提供文档路径")
        md_path_obj = Path(md_path)
        if not md_path_obj.is_file():
            raise ValueError("文档路径不存在或不是文件")
        return md_path_obj.read_text(encoding="utf-8"), file_title

    @staticmethod
    def get_real_content(title: str, content: str) -> str:
        """从章节正文中移除开头的 Markdown 标题行，防止向量文本重复标题。"""
        lines = content.split("\n")
        if lines and lines[0].lstrip().startswith("#"):
            return "\n".join(lines[1:]).lstrip("\n")
        return content


def _demo():
    """最小可运行检查：层级、父节点、路径以及标题不重复。"""
    node = NodeDocumentSplit()
    result = node.process({
        "task_id": "demo",
        "file_title": "示例书",
        "md_content": "# 第一篇\n前言\n## 第一章\n正文\n### 第一节\n细节\n## 第二章\n结尾",
    })
    chunks = result["chunks"]
    first_section = next(item for item in chunks if item["title"] == "第一节")
    second_chapter = next(item for item in chunks if item["title"] == "第二章")
    assert first_section["heading_path"] == "第一篇 / 第一章 / 第一节"
    assert second_chapter["heading_path"] == "第一篇 / 第二章"
    assert second_chapter["content"].count("第二章") == 1


if __name__ == "__main__":
    _demo()
    logger.info("章节切分自检通过")
