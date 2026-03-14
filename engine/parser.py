"""
engine/parser.py — Multi-Format Document Parser

Parses PDF, DOCX, Excel, Markdown, Code, TXT, and CSV files into
structured text blocks with rich source metadata.

Tables are converted to Markdown table format. Figures/images are
extracted and flagged in the text flow with page references.
"""
from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".xls",
    ".md", ".txt", ".csv",
    ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".go",
    ".rs", ".rb", ".sh", ".json", ".yaml", ".yml", ".toml",
    ".html", ".css", ".sql", ".r",
}


@dataclass
class ParsedBlock:
    """A single parsed block from a document."""
    text: str
    source_file: str
    page: int = 0
    block_type: str = "text"   # text | table | figure | code
    metadata: dict = field(default_factory=dict)


def _table_to_markdown(headers: list, rows: list) -> str:
    """Convert a table structure to Markdown table string."""
    if not headers and not rows:
        return ""
    if not headers and rows:
        headers = [f"Col{i+1}" for i in range(len(rows[0]))]

    # Clean cells
    clean = lambda c: str(c).strip().replace("|", "\\|") if c else ""
    lines = []
    lines.append("| " + " | ".join(clean(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        cells = [clean(row[i]) if i < len(row) else "" for i in range(len(headers))]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class DocumentParser:
    """Parses documents into structured blocks with metadata."""

    @staticmethod
    def supported_extensions() -> set:
        return SUPPORTED_EXTENSIONS

    def parse(self, file_path: str | Path) -> List[ParsedBlock]:
        """Auto-detect format and parse into blocks."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            logger.warning("Unsupported file type: %s", ext)
            return []

        fname = path.name
        logger.info("Parsing: %s (%s)", fname, ext)

        try:
            if ext == ".pdf":
                return self._parse_pdf(path, fname)
            elif ext == ".docx":
                return self._parse_docx(path, fname)
            elif ext in (".xlsx", ".xls"):
                return self._parse_excel(path, fname)
            elif ext == ".csv":
                return self._parse_csv(path, fname)
            elif ext == ".md":
                return self._parse_text(path, fname, block_type="text")
            elif ext == ".txt":
                return self._parse_text(path, fname, block_type="text")
            else:
                # Code files
                return self._parse_text(path, fname, block_type="code")
        except Exception as e:
            logger.error("Failed to parse %s: %s", fname, e)
            return [ParsedBlock(
                text=f"[Parse error for {fname}: {e}]",
                source_file=fname,
                block_type="text",
            )]

    # ── PDF ──────────────────────────────────────────────────────────────

    def _parse_pdf(self, path: Path, fname: str) -> List[ParsedBlock]:
        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        blocks: List[ParsedBlock] = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_idx = page_num + 1

            # 1. Extract text
            text = page.get_text("text").strip()
            if text:
                blocks.append(ParsedBlock(
                    text=text,
                    source_file=fname,
                    page=page_idx,
                    block_type="text",
                ))

            # 2. Extract tables
            try:
                tables = page.find_tables()
                for t_idx, table in enumerate(tables):
                    data = table.extract()
                    if data and len(data) > 1:
                        headers = data[0]
                        rows = data[1:]
                        md_table = _table_to_markdown(headers, rows)
                        if md_table.strip():
                            blocks.append(ParsedBlock(
                                text=md_table,
                                source_file=fname,
                                page=page_idx,
                                block_type="table",
                                metadata={"table_index": t_idx},
                            ))
                    elif data and len(data) == 1:
                        md_table = _table_to_markdown([], data)
                        if md_table.strip():
                            blocks.append(ParsedBlock(
                                text=md_table,
                                source_file=fname,
                                page=page_idx,
                                block_type="table",
                                metadata={"table_index": t_idx},
                            ))
            except Exception as e:
                logger.debug("Table extraction skipped on page %d: %s", page_idx, e)

            # 3. Flag figures/images
            images = page.get_images(full=True)
            if images:
                blocks.append(ParsedBlock(
                    text=f"[Figure on page {page_idx}: {len(images)} image(s) detected]",
                    source_file=fname,
                    page=page_idx,
                    block_type="figure",
                    metadata={"image_count": len(images)},
                ))

        doc.close()
        logger.info("PDF parsed: %d blocks from %s", len(blocks), fname)
        return blocks

    # ── DOCX ─────────────────────────────────────────────────────────────

    def _parse_docx(self, path: Path, fname: str) -> List[ParsedBlock]:
        from docx import Document
        import zipfile
        from lxml import etree

        blocks: List[ParsedBlock] = []

        # ── Strategy 1: python-docx paragraphs + tables ──
        doc = Document(str(path))

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                blocks.append(ParsedBlock(
                    text=text,
                    source_file=fname,
                    block_type="text",
                    metadata={"style": para.style.name if para.style else ""},
                ))

        for t_idx, table in enumerate(doc.tables):
            rows_data = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows_data.append(cells)
            if rows_data:
                headers = rows_data[0]
                data_rows = rows_data[1:] if len(rows_data) > 1 else []
                md_table = _table_to_markdown(headers, data_rows)
                if md_table.strip():
                    blocks.append(ParsedBlock(
                        text=md_table,
                        source_file=fname,
                        block_type="table",
                        metadata={"table_index": t_idx},
                    ))

        # ── Strategy 2: Deep XML extraction for content controls ──
        # Many resume DOCX files use SDT (Structured Document Tags),
        # content controls, and text boxes that python-docx misses.
        try:
            with zipfile.ZipFile(str(path), 'r') as zf:
                if 'word/document.xml' in zf.namelist():
                    xml_content = zf.read('word/document.xml')
                    tree = etree.fromstring(xml_content)

                    ns = {
                        'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
                        'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
                        'w14': 'http://schemas.microsoft.com/office/word/2010/wordml',
                    }

                    # Extract ALL text runs from the entire XML tree
                    all_texts = []
                    for t_elem in tree.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
                        if t_elem.text:
                            all_texts.append(t_elem.text)

                    deep_text = ' '.join(all_texts).strip()

                    # Only add if we found significantly more content
                    existing_text = ' '.join(b.text for b in blocks)
                    if len(deep_text) > len(existing_text) * 1.2:
                        blocks = [ParsedBlock(
                            text=deep_text,
                            source_file=fname,
                            block_type="text",
                            metadata={"extraction": "deep_xml"},
                        )]
        except Exception as e:
            logger.debug("Deep XML extraction skipped: %s", e)

        logger.info("DOCX parsed: %d blocks from %s", len(blocks), fname)
        return blocks

    # ── Excel ────────────────────────────────────────────────────────────

    def _parse_excel(self, path: Path, fname: str) -> List[ParsedBlock]:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), read_only=True, data_only=True)
        blocks: List[ParsedBlock] = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in cells):
                    rows.append(cells)

            if rows:
                headers = rows[0]
                data_rows = rows[1:]
                md_table = _table_to_markdown(headers, data_rows)
                blocks.append(ParsedBlock(
                    text=md_table,
                    source_file=fname,
                    block_type="table",
                    metadata={"sheet": sheet_name},
                ))

        wb.close()
        logger.info("Excel parsed: %d blocks from %s", len(blocks), fname)
        return blocks

    # ── CSV ───────────────────────────────────────────────────────────────

    def _parse_csv(self, path: Path, fname: str) -> List[ParsedBlock]:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            rows = list(reader)

        if not rows:
            return []

        headers = rows[0]
        data_rows = rows[1:]
        md_table = _table_to_markdown(headers, data_rows)

        return [ParsedBlock(
            text=md_table,
            source_file=fname,
            block_type="table",
        )]

    # ── Plain Text / Code / Markdown ─────────────────────────────────────

    def _parse_text(self, path: Path, fname: str, block_type: str = "text") -> List[ParsedBlock]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []

        ext = path.suffix.lstrip(".")
        return [ParsedBlock(
            text=text,
            source_file=fname,
            block_type=block_type,
            metadata={"language": ext} if block_type == "code" else {},
        )]
