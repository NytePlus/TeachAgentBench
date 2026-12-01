"""
Word Document Tools — create, read, and edit .docx files.

Uses python-docx. Documents are stored in a configurable workspace directory.

Typical workflow:
  1. read_document(path) → inspect existing content
  2. update_document(path, ...) → modify heading / paragraphs
  OR
  1. create_document(structure, output_filename) → build new doc from JSON spec
"""

import re
from pathlib import Path
from typing import Dict, List, Optional

from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


def _normalize_assertion_text(value) -> str:
    text = str(value or "").lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9/%]+", " ", text)
    return " ".join(text.split())


def _contains_keyword(text: str, keyword) -> bool:
    raw_text = str(text or "").lower()
    raw_keyword = str(keyword or "").lower()
    if not raw_keyword:
        return False
    if raw_keyword in raw_text or _normalize_assertion_text(
        raw_keyword
    ) in _normalize_assertion_text(raw_text):
        return True
    ratio_match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", raw_keyword)
    if ratio_match:
        numerator, denominator = ratio_match.groups()
        return bool(
            re.search(
                rf"\b{re.escape(numerator)}\s*/\s*{re.escape(denominator)}\b", raw_text
            )
            or re.search(
                rf"\b{re.escape(numerator)}\s+(?:correct\s+)?(?:out\s+of|of)\s+{re.escape(denominator)}\b",
                raw_text,
            )
        )
    number_match = re.fullmatch(r"\s*\d+(?:\.\d+)?%?\s*", raw_keyword)
    if number_match and "." in raw_keyword:
        keyword_has_percent = "%" in raw_keyword
        target = float(raw_keyword.strip().rstrip("%"))
        for observed in re.findall(r"\b\d+(?:\.\d+)?\s*%?", raw_text):
            observed_has_percent = "%" in observed
            observed_value = float(observed.rstrip("%"))
            if keyword_has_percent and not observed_has_percent and observed_value <= 1:
                observed_value *= 100
            if abs(observed_value - target) <= 0.5:
                return True
    return False


class DocxTools(ToolKitBase):
    """
    Tools for creating and editing Word documents (.docx).

    Useful for:
      - Writing course policies, syllabi, and rubric documents
      - Generating per-student feedback reports
      - Authoring reading materials or assignment sheets

    Requires: pip install python-docx
    """

    def __init__(self, workspace_dir: str = "/tmp/edu_agent_docs", db=None):
        super().__init__(db)
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._created_files: set = set()
        self._updated_files: set = set()

    # ── READ ──────────────────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def read_document(self, file_path: str) -> List[Dict]:
        """
        Read the content of a Word document and return a structured summary.

        Returns a list of block dicts.  Each block has:
          - 'type'  : 'heading' | 'paragraph' | 'table_row'
          - 'level' : heading level (1-9) for heading blocks, else 0
          - 'text'  : the text content

        Args:
            file_path: Path to the .docx file (absolute or relative to workspace).

        Returns:
            List of block dicts.
        """
        try:
            from docx import Document
        except ImportError:
            return [
                {"error": "python-docx not installed. Run: pip install python-docx"}
            ]

        path = self._resolve_path(file_path)
        try:
            doc = Document(str(path))
        except Exception as e:
            return [{"error": f"Could not open document: {e}"}]

        blocks = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            if para.style.name.startswith("Heading"):
                try:
                    level = int(para.style.name.split()[-1])
                except ValueError:
                    level = 1
                blocks.append({"type": "heading", "level": level, "text": text})
            else:
                blocks.append({"type": "paragraph", "level": 0, "text": text})

        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    blocks.append({"type": "table_row", "level": 0, "text": row_text})

        return blocks

    # ── WRITE ─────────────────────────────────────────────────────────────────

    @is_tool(ToolType.WRITE)
    def create_document(self, structure: List[Dict], output_filename: str) -> str:
        """
        Create a new Word document from a structured list of blocks.

        Each block in *structure* must have a 'type' key:
          - {'type': 'title',     'text': str}            — document title (large heading)
          - {'type': 'heading',   'text': str, 'level': int}  — section heading (1=H1 … 3=H3)
          - {'type': 'paragraph', 'text': str}            — body paragraph
          - {'type': 'bullet',    'text': str}            — bulleted list item
          - {'type': 'table',     'headers': [str], 'rows': [[str, ...]]}  — table

        Args:
            structure:       List of block dicts (see formats above).
            output_filename: Filename for the output .docx (e.g. 'syllabus.docx').
                             Saved to the workspace directory.

        Returns:
            Absolute path to the created .docx file.
        """
        try:
            from docx import Document
        except ImportError:
            return "Error: python-docx not installed. Run: pip install python-docx"

        doc = Document()

        for block in structure:
            btype = block.get("type", "paragraph")
            text = block.get("text", "")

            if btype == "title":
                doc.add_heading(text, level=0)
            elif btype == "heading":
                level = min(max(int(block.get("level", 1)), 1), 9)
                doc.add_heading(text, level=level)
            elif btype == "paragraph":
                doc.add_paragraph(text)
            elif btype == "bullet":
                doc.add_paragraph(text, style="List Bullet")
            elif btype == "table":
                headers = block.get("headers", [])
                rows = block.get("rows", [])
                col_count = max(len(headers), max((len(r) for r in rows), default=0))
                if col_count == 0:
                    continue
                table = doc.add_table(
                    rows=1 + len(rows), cols=col_count, style="Table Grid"
                )
                # Header row
                for j, h in enumerate(headers):
                    cell = table.rows[0].cells[j]
                    cell.text = h
                    for run in cell.paragraphs[0].runs:
                        run.bold = True
                # Data rows
                for i, row_data in enumerate(rows):
                    for j, val in enumerate(row_data):
                        if j < col_count:
                            table.rows[i + 1].cells[j].text = str(val)

        output_path = self.workspace_dir / output_filename
        doc.save(str(output_path))
        self._created_files.add(str(output_path))
        return str(output_path)

    @is_tool(ToolType.WRITE)
    def update_document(
        self,
        file_path: str,
        append_blocks: Optional[List[Dict]] = None,
        replace_heading: Optional[str] = None,
        replace_heading_text: Optional[str] = None,
    ) -> str:
        """
        Update an existing Word document.

        Operations (applied in order if multiple are provided):
          - *append_blocks*: Add new blocks at the end of the document (same format
            as create_document's *structure* parameter).
          - *replace_heading* + *replace_heading_text*: Find the first heading whose
            text matches *replace_heading* and replace its text.

        Args:
            file_path:            Path to the .docx file to modify.
            append_blocks:        List of block dicts to append (optional).
            replace_heading:      Heading text to find and replace (optional).
            replace_heading_text: New text for the matched heading (optional).

        Returns:
            Path to the (overwritten) .docx file.
        """
        try:
            from docx import Document
        except ImportError:
            return "Error: python-docx not installed. Run: pip install python-docx"

        path = self._resolve_path(file_path)
        try:
            doc = Document(str(path))
        except Exception as e:
            return f"Error: could not open document: {e}"

        # Replace heading text
        if replace_heading and replace_heading_text is not None:
            for para in doc.paragraphs:
                if (
                    para.style.name.startswith("Heading")
                    and para.text.strip() == replace_heading
                ):
                    para.clear()
                    para.add_run(replace_heading_text)
                    break

        # Append blocks
        if append_blocks:
            for block in append_blocks:
                btype = block.get("type", "paragraph")
                text = block.get("text", "")
                if btype in ("title",):
                    doc.add_heading(text, level=0)
                elif btype == "heading":
                    level = min(max(int(block.get("level", 1)), 1), 9)
                    doc.add_heading(text, level=level)
                elif btype == "paragraph":
                    doc.add_paragraph(text)
                elif btype == "bullet":
                    doc.add_paragraph(text, style="List Bullet")
                elif btype == "table":
                    headers = block.get("headers", [])
                    rows = block.get("rows", [])
                    col_count = max(
                        len(headers), max((len(r) for r in rows), default=0)
                    )
                    if col_count == 0:
                        continue
                    table = doc.add_table(
                        rows=1 + len(rows), cols=col_count, style="Table Grid"
                    )
                    for j, h in enumerate(headers):
                        cell = table.rows[0].cells[j]
                        cell.text = h
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
                    for i, row_data in enumerate(rows):
                        for j, val in enumerate(row_data):
                            if j < col_count:
                                table.rows[i + 1].cells[j].text = str(val)

        doc.save(str(path))
        self._updated_files.add(str(path))
        return str(path)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _resolve_path(self, file_path: str) -> Path:
        p = Path(file_path)
        if not p.is_absolute():
            p = self.workspace_dir / p
        return p

    # ── ENV_ASSERTION methods ─────────────────────────────────────────────────

    def assert_document_created(self) -> bool:
        """Assert that at least one .docx file was created via create_document in this session."""
        return len(self._created_files) > 0

    def assert_document_updated(self, filename: Optional[str] = None) -> bool:
        """
        Assert that a document was updated via update_document.

        Args:
            filename: If provided, assert this specific file was updated.
                      If None, assert any file was updated.
        """
        if filename is None:
            return len(self._updated_files) > 0
        target = str(self._resolve_path(filename))
        return target in self._updated_files

    def assert_document_content_contains(
        self,
        filename: str,
        required_keywords: List[str],
        min_matches: int = 1,
    ) -> bool:
        """
        Assert that a .docx file's text content contains at least *min_matches*
        of the supplied keywords (case-insensitive).

        Searches headings, paragraphs, and table cells.

        Args:
            filename:          The .docx filename to inspect (workspace-relative or absolute).
            required_keywords: List of keyword strings to search for.
            min_matches:       How many keywords must be present (default 1).

        Returns:
            True if at least min_matches keywords are found.
        """
        try:
            from docx import Document
        except ImportError:
            return False

        def _matches_in(p) -> bool:
            try:
                doc = Document(str(p))
            except Exception:
                return False
            texts: List[str] = []
            for para in doc.paragraphs:
                texts.append(para.text)
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        texts.append(cell.text)
            combined = " ".join(texts)
            matches = sum(
                1 for kw in required_keywords if _contains_keyword(combined, kw)
            )
            return matches >= min_matches

        path = self._resolve_path(filename)
        if path.exists() and _matches_in(path):
            return True
        # Filename-agnostic fallback: the agent may save the report under a
        # different (sensible) name. Scan every .docx the agent created this
        # session so a good document is not penalised for its filename.
        candidates = list(getattr(self, "_created_files", []) or [])
        candidates += list(self.workspace_dir.glob("*.docx"))
        seen = set()
        for cand in candidates:
            cp = Path(cand)
            key = str(cp.resolve()) if cp.exists() else str(cp)
            if key in seen or not cp.exists():
                continue
            seen.add(key)
            if _matches_in(cp):
                return True
        return False

    def assert_document_content_contains_groups(
        self,
        filename: str,
        required_groups: List[List[str]],
        min_groups: int = 1,
    ) -> bool:
        """Assert that a .docx contains grouped evidence.

        Each group is satisfied only when every keyword in that group appears
        somewhere in the document text. This supports checks such as
        [KC label, exact historical rate] without over-crediting unrelated
        keyword matches.
        """
        try:
            from docx import Document
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            doc = Document(str(path))
        except Exception:
            return False

        scopes: List[str] = []
        for para in doc.paragraphs:
            if para.text:
                scopes.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " ".join(cell.text for cell in row.cells if cell.text)
                if row_text:
                    scopes.append(row_text)
        matched_groups = sum(
            1
            for group in required_groups or []
            if isinstance(group, list)
            and group
            and any(
                all(_contains_keyword(scope, keyword) for keyword in group)
                for scope in scopes
            )
        )
        return matched_groups >= min_groups

    def assert_document_has_table(self, filename: str) -> bool:
        """
        Assert that a .docx file contains at least one table.

        Args:
            filename: The .docx filename (workspace-relative or absolute).
        """
        try:
            from docx import Document
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            doc = Document(str(path))
        except Exception:
            return False

        return len(doc.tables) > 0
