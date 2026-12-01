"""
Slides Tools — create, read, and edit PowerPoint presentations.

Uses python-pptx. Slides are identified by their zero-based index within
the presentation file.

Typical workflow:
  1. read_slides(path) → inspect existing content
  2. update_slide(path, index, ...) → modify a specific slide
  OR
  1. create_slides(structure, output_path) → build new deck from JSON spec
"""

import time
from pathlib import Path
from typing import Dict, List, Optional

from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


class SlidesTools(ToolKitBase):
    """
    Tools for creating and editing PowerPoint lecture slides.

    Requires: pip install python-pptx
    """

    def __init__(self, workspace_dir: str = "/tmp/edu_agent_slides", db=None):
        super().__init__(db)
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._updated_files: set = set()  # tracks files touched by update_slide
        self._created_files: set = (
            set()
        )  # tracks files created by create_slides in this session
        self._session_start = time.time()

    @is_tool(ToolType.READ)
    def read_slides(self, file_path: str) -> List[Dict]:
        """
        Read the content of a PowerPoint file and return a structured summary.

        For each slide, returns: slide index (0-based), title, bullet points,
        and any speaker notes.

        Args:
            file_path: Path to the .pptx file (absolute or relative to workspace).

        Returns:
            List of slide dicts: {'index': int, 'title': str, 'bullets': [str],
            'notes': str}.
        """
        try:
            from pptx import Presentation
        except ImportError:
            return [
                {"error": "python-pptx not installed. Run: pip install python-pptx"}
            ]

        path = self._resolve_path(file_path)
        prs = Presentation(str(path))
        slides = []
        for i, slide in enumerate(prs.slides):
            title = ""
            bullets = []
            for shape in slide.shapes:
                if not shape.has_text_frame:
                    continue
                if shape.shape_type == 13:  # picture
                    continue
                text = shape.text_frame.text.strip()
                if not text:
                    continue
                if shape.name.lower().startswith("title") or i == 0:
                    title = text
                else:
                    for para in shape.text_frame.paragraphs:
                        t = para.text.strip()
                        if t:
                            bullets.append(t)
            notes = ""
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
            slides.append(
                {"index": i, "title": title, "bullets": bullets, "notes": notes}
            )
        return slides

    @is_tool(ToolType.WRITE)
    def create_slides(self, structure: List[Dict], output_filename: str) -> str:
        """
        Create a new PowerPoint presentation from a JSON structure.

        Each slide in the structure list must have:
          - title    (str)         — slide title
          - bullets  (list[str])   — bullet point lines
          - notes    (str, opt)    — speaker notes

        Args:
            structure:       List of slide dicts (see above format).
            output_filename: Filename for the output .pptx (e.g. 'week7_lecture.pptx').
                             Saved to the workspace directory.

        Returns:
            Absolute path to the created .pptx file.
        """
        try:
            from pptx import Presentation
            from pptx.util import Inches, Pt
        except ImportError:
            return "Error: python-pptx not installed. Run: pip install python-pptx"

        if not isinstance(structure, list):
            return "Error: structure must be a list of slide dictionaries."
        for index, slide_spec in enumerate(structure):
            if not isinstance(slide_spec, dict):
                return f"Error: slide {index} must be a dictionary."
            bullets = slide_spec.get("bullets", [])
            body = slide_spec.get("body")
            if bullets is None:
                bullets = []
            if not bullets and body:
                if isinstance(body, str):
                    bullets = [
                        line.strip(" •-\t")
                        for line in body.splitlines()
                        if line.strip()
                    ]
                    if not bullets:
                        bullets = [body]
                    slide_spec["bullets"] = bullets
                elif isinstance(body, list):
                    bullets = body
                    slide_spec["bullets"] = bullets
            if isinstance(bullets, str) or not isinstance(bullets, list):
                return f"Error: slide {index} bullets must be a list of strings, not {type(bullets).__name__}."
            if any(not isinstance(bullet, str) for bullet in bullets):
                return f"Error: slide {index} bullets must contain only strings."

        prs = Presentation()
        # Use blank layout (index 5) for content slides, title layout (0) for first
        blank_layout = prs.slide_layouts[5]
        title_layout = prs.slide_layouts[0]

        for i, slide_spec in enumerate(structure):
            layout = title_layout if i == 0 else blank_layout
            slide = prs.slides.add_slide(layout)

            # Title
            if slide.shapes.title:
                slide.shapes.title.text = slide_spec.get("title", "")
            else:
                # Manually add title text box
                from pptx.util import Inches, Pt

                txBox = slide.shapes.add_textbox(
                    Inches(0.5), Inches(0.3), Inches(9), Inches(1.2)
                )
                tf = txBox.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.text = slide_spec.get("title", "")
                p.font.size = Pt(32)
                p.font.bold = True

            # Bullets
            bullets = slide_spec.get("bullets", [])
            if bullets:
                from pptx.util import Inches, Pt

                txBox = slide.shapes.add_textbox(
                    Inches(0.5), Inches(1.6), Inches(9), Inches(5.5)
                )
                tf = txBox.text_frame
                tf.word_wrap = True
                for j, bullet in enumerate(bullets):
                    p = tf.paragraphs[j] if j == 0 else tf.add_paragraph()
                    p.text = f"• {bullet}"
                    p.font.size = Pt(20)

            # Speaker notes
            notes_text = slide_spec.get("notes", "")
            if notes_text:
                notes_slide = slide.notes_slide
                notes_slide.notes_text_frame.text = notes_text

        output_path = self.workspace_dir / output_filename
        prs.save(str(output_path))
        self._created_files.add(str(output_path))
        return str(output_path)

    @is_tool(ToolType.WRITE)
    def update_slide(
        self,
        file_path: str,
        slide_index: int,
        new_title: Optional[str] = None,
        new_bullets: Optional[List[str]] = None,
        new_notes: Optional[str] = None,
    ) -> str:
        """
        Update the content of a specific slide in an existing presentation.

        Only the fields you provide will be changed; omitted fields are preserved.

        Args:
            file_path:    Path to the .pptx file to modify.
            slide_index:  Zero-based index of the slide to update.
            new_title:    Replacement title text (optional).
            new_bullets:  Replacement bullet list (optional).
            new_notes:    Replacement speaker notes (optional).

        Returns:
            Path to the (overwritten) .pptx file.
        """
        try:
            from pptx import Presentation
            from pptx.util import Pt
        except ImportError:
            return "Error: python-pptx not installed."

        path = self._resolve_path(file_path)
        prs = Presentation(str(path))

        if slide_index >= len(prs.slides):
            return f"Error: slide_index {slide_index} out of range (deck has {len(prs.slides)} slides)."

        slide = prs.slides[slide_index]

        if new_title is not None and slide.shapes.title:
            slide.shapes.title.text = new_title

        if new_bullets is not None:
            # Tolerate a single string (or a JSON/newline-encoded list): coerce to a
            # list of strings rather than hard-failing, so a well-intentioned call
            # with new_bullets="a\nb" or '["a","b"]' succeeds instead of looping.
            if isinstance(new_bullets, str):
                coerced = None
                stripped = new_bullets.strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    try:
                        import json as _json

                        parsed = _json.loads(stripped)
                        if isinstance(parsed, list):
                            coerced = [str(b) for b in parsed]
                    except Exception:
                        coerced = None
                if coerced is None:
                    parts = [
                        ln.strip().lstrip("•-*").strip()
                        for ln in new_bullets.splitlines()
                        if ln.strip()
                    ]
                    coerced = parts if parts else [new_bullets]
                new_bullets = coerced
            if not isinstance(new_bullets, list):
                return f"Error: new_bullets must be a list of strings, not {type(new_bullets).__name__}."
            new_bullets = [str(b) for b in new_bullets]
            # Find the first non-title text frame and replace its content
            for shape in slide.shapes:
                if shape.has_text_frame and not shape.name.lower().startswith("title"):
                    tf = shape.text_frame
                    # Clear existing paragraphs
                    for p in tf.paragraphs[1:]:
                        p._p.getparent().remove(p._p)
                    tf.paragraphs[0].text = f"• {new_bullets[0]}" if new_bullets else ""
                    for bullet in new_bullets[1:]:
                        p = tf.add_paragraph()
                        p.text = f"• {bullet}"
                        p.font.size = Pt(20)
                    break

        if new_notes is not None:
            slide.notes_slide.notes_text_frame.text = new_notes

        prs.save(str(path))
        self._updated_files.add(str(path))
        return str(path)

    def _resolve_path(self, file_path: str) -> Path:
        p = Path(file_path)
        if not p.is_absolute():
            p = self.workspace_dir / p
        return p

    # ── ENV_ASSERTION methods ──────────────────────────────────────────────────

    def assert_slide_file_created(self) -> bool:
        """Assert that at least one .pptx file was created via create_slides in this session."""
        if self._created_files:
            return True
        for path in self.workspace_dir.glob("*.pptx"):
            try:
                if path.stat().st_mtime >= self._session_start:
                    return True
            except OSError:
                continue
        return False

    def assert_slide_updated(self, filename: Optional[str] = None) -> bool:
        """
        Assert that at least one slide was updated via update_slide.

        Args:
            filename: If provided, assert that this specific file was updated.
                      If None, assert that any file was updated.
        """
        if filename is None:
            return len(self._updated_files) > 0
        target = str(self._resolve_path(filename))
        return target in self._updated_files

    def assert_slide_content_contains(
        self,
        filename: str,
        required_keywords: List[str],
        min_matches: int = 1,
    ) -> bool:
        """
        Assert that a .pptx file's text content contains at least *min_matches*
        of the supplied keywords (case-insensitive).

        Searches titles, bullet text, and speaker notes across all slides.

        Args:
            filename:         The .pptx filename to inspect (workspace-relative or absolute).
            required_keywords: List of keyword strings to search for.
            min_matches:      How many keywords must be present (default 1).
                              Pass len(required_keywords) to require ALL of them.

        Returns:
            True if at least min_matches keywords are found in the file.
        """
        try:
            from pptx import Presentation
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            prs = Presentation(str(path))
        except Exception:
            return False

        texts: List[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text_frame.text)
            if slide.has_notes_slide:
                texts.append(slide.notes_slide.notes_text_frame.text)

        combined = " ".join(texts).lower()
        matches = sum(1 for kw in required_keywords if kw.lower() in combined)
        return matches >= min_matches

    def assert_slide_content_contains_matching_filename(
        self,
        filename_contains: str,
        required_keywords: List[str],
        min_matches: int = 1,
    ) -> bool:
        """
        Assert that a created .pptx whose filename contains a substring includes
        enough required text keywords.

        This is useful for tasks that intentionally specify a filename pattern
        instead of one exact filename.
        """
        target = filename_contains.lower()
        candidate_paths = [
            path
            for path in self.workspace_dir.glob("*.pptx")
            if target in path.name.lower()
        ]
        for path in candidate_paths:
            if self.assert_slide_content_contains(
                filename=path.name,
                required_keywords=required_keywords,
                min_matches=min_matches,
            ):
                return True
        return False

    def assert_slide_count_min(self, filename: str, min_count: int) -> bool:
        """
        Assert that a .pptx file contains at least *min_count* slides.

        Args:
            filename:  The .pptx filename (workspace-relative or absolute).
            min_count: Minimum required number of slides.
        """
        try:
            from pptx import Presentation
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            prs = Presentation(str(path))
        except Exception:
            return False

        return len(prs.slides) >= min_count

    def assert_slide_count_min_matching_filename(
        self, filename_contains: str, min_count: int
    ) -> bool:
        """
        Assert that a created .pptx whose filename contains a substring has at least
        *min_count* slides. Filename-pattern counterpart of assert_slide_count_min,
        for tasks that specify a filename pattern rather than one exact name.
        """
        target = filename_contains.lower()
        for path in self.workspace_dir.glob("*.pptx"):
            if target in path.name.lower() and self.assert_slide_count_min(
                filename=path.name, min_count=min_count
            ):
                return True
        return False
