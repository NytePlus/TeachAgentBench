"""
Google Slides Tools — read and edit Google Slides presentations.

Two modes controlled by the GOOGLE_SLIDES_MODE environment variable:

  "mock" (default):
      All operations work on the in-memory EduAgentDB.presentations dict.
      No network calls. Use for unit tests and benchmark runs.

  "real":
      Uses the Google Slides API v1 via google-api-python-client.
      Requires GOOGLE_SERVICE_ACCOUNT_JSON or GOOGLE_APPLICATION_CREDENTIALS.
      Presentations must already exist in Google Drive (presentation_id is
      the Google Slides document ID from the URL).

Typical workflow (mock):
  1. gs_get_presentation(presentation_id) → inspect current slide content
  2. web_search / search_papers            → find evidence-based updates
  3. gs_update_slide_content(...)          → apply content changes per slide
  4. gs_add_slide(...)                     → insert a new slide if needed
  5. gs_replace_text_in_presentation(...)  → bulk-replace terminology

ENV vars (real mode only):
  GOOGLE_SERVICE_ACCOUNT_JSON   JSON string of service account key (preferred)
  GOOGLE_APPLICATION_CREDENTIALS Path to service-account key file (fallback)
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

from tau2.domains.edu_agent.data_model import (
    EduAgentDB,
    GoogleSlide,
)
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


def _normalize_assertion_text(value) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\\+frac\s*\{\s*dy\s*\}\s*\{\s*dx\s*\}", " dy/dx derivative ", text)
    text = text.replace("\\frac{dy}{dx}", " dy/dx derivative ")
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
        ratio_patterns = [
            rf"\b{re.escape(numerator)}\s*/\s*{re.escape(denominator)}\b",
            rf"\b{re.escape(numerator)}\s+(?:correct\s+)?(?:out\s+of|of)\s+{re.escape(denominator)}\b",
        ]
        return any(re.search(pattern, raw_text) for pattern in ratio_patterns)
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


class GoogleSlidesTools(ToolKitBase):
    """
    Tools for reading and editing Google Slides presentations.

    In 'mock' mode all state is kept in EduAgentDB.presentations.
    In 'real' mode calls hit the live Google Slides API (requires credentials).
    """

    SLIDES_API_SCOPE = "https://www.googleapis.com/auth/presentations"
    SLIDES_API_VERSION = "v1"
    SLIDES_SERVICE_NAME = "slides"

    def __init__(self, db: Optional[EduAgentDB] = None, mode: Optional[str] = None):
        super().__init__(db)
        self.mode = mode or os.environ.get("GOOGLE_SLIDES_MODE", "mock")
        self._real_service = None  # lazy-initialised in real mode

    # ── Real-mode service initialisation ──────────────────────────────────────

    def _get_real_service(self):
        """Return (and lazily create) a Google Slides API service object."""
        if self._real_service is not None:
            return self._real_service
        try:
            from google.oauth2 import service_account
            from googleapiclient.discovery import build
        except ImportError:
            raise RuntimeError(
                "google-api-python-client and google-auth are required for real mode. "
                "Run: pip install google-api-python-client google-auth"
            )

        sa_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
        if sa_json:
            info = json.loads(sa_json)
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=[self.SLIDES_API_SCOPE]
            )
        else:
            creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            if not creds_path:
                raise RuntimeError(
                    "Set GOOGLE_SERVICE_ACCOUNT_JSON or GOOGLE_APPLICATION_CREDENTIALS "
                    "to use real Google Slides mode."
                )
            creds = service_account.Credentials.from_service_account_file(
                creds_path, scopes=[self.SLIDES_API_SCOPE]
            )

        self._real_service = build(
            self.SLIDES_SERVICE_NAME,
            self.SLIDES_API_VERSION,
            credentials=creds,
            cache_discovery=False,
        )
        return self._real_service

    # ── Timestamp helper ──────────────────────────────────────────────────────

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    # ═════════════════════════════════════════════════════════════════════════
    # READ TOOLS
    # ═════════════════════════════════════════════════════════════════════════

    @is_tool(ToolType.READ)
    def gs_get_presentation(self, presentation_id: str) -> List[Dict]:
        """
        Retrieve all slides from a Google Slides presentation.

        Returns a list of slide dicts, each containing:
          - slide_id      (str)  : internal slide identifier
          - slide_index   (int)  : zero-based position
          - title         (str)  : slide title
          - body          (str)  : main content text
          - speaker_notes (str)  : speaker notes

        Use this tool FIRST to inspect the current state of a presentation
        before making edits.

        Args:
            presentation_id: Identifier for the presentation.
                In mock mode: the key in EduAgentDB.presentations (e.g. 'prs_stat201_w7').
                In real mode: the Google Slides document ID from the URL
                              (e.g. '1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms').

        Returns:
            List of slide dicts ordered by slide_index.
        """
        if self.mode == "real":
            return self._real_get_presentation(presentation_id)
        return self._mock_get_presentation(presentation_id)

    def _mock_get_presentation(self, presentation_id: str) -> List[Dict]:
        if self.db is None:
            return [{"error": "No database available in mock mode."}]
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return [{"error": f"Presentation '{presentation_id}' not found."}]
        return [s.model_dump() for s in sorted(prs.slides, key=lambda s: s.slide_index)]

    def _real_get_presentation(self, presentation_id: str) -> List[Dict]:
        service = self._get_real_service()
        prs = service.presentations().get(presentationId=presentation_id).execute()
        slides_out = []
        for idx, slide in enumerate(prs.get("slides", [])):
            slide_id = slide.get("objectId", f"slide_{idx}")
            title, body, notes = "", "", ""
            for elem in slide.get("pageElements", []):
                shape = elem.get("shape", {})
                text_content = shape.get("text", {})
                raw = "".join(
                    r.get("textRun", {}).get("content", "")
                    for r in text_content.get("textElements", [])
                ).strip()
                ptype = shape.get("placeholder", {}).get("type", "")
                if ptype in ("TITLE", "CENTER_TITLE"):
                    title = raw
                elif ptype in ("BODY", "SUBTITLE", "OBJECT"):
                    body = raw
            # Speaker notes
            notes_page = slide.get("slideProperties", {}).get("notesPage", {})
            for elem in notes_page.get("pageElements", []):
                shape = elem.get("shape", {})
                ptype = shape.get("placeholder", {}).get("type", "")
                if ptype == "BODY":
                    notes = "".join(
                        r.get("textRun", {}).get("content", "")
                        for r in shape.get("text", {}).get("textElements", [])
                    ).strip()
            slides_out.append(
                {
                    "slide_id": slide_id,
                    "slide_index": idx,
                    "title": title,
                    "body": body,
                    "speaker_notes": notes,
                }
            )
        return slides_out

    # ═════════════════════════════════════════════════════════════════════════
    # WRITE TOOLS
    # ═════════════════════════════════════════════════════════════════════════

    @is_tool(ToolType.WRITE)
    def gs_update_slide_content(
        self,
        presentation_id: str,
        slide_id: str,
        new_title: Optional[str] = None,
        new_body: Optional[str] = None,
        new_speaker_notes: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> Dict:
        """
        Update the content of a specific slide in a Google Slides presentation.

        Only the fields you supply will be changed; omitted fields are preserved.

        Args:
            presentation_id: Presentation identifier (see gs_get_presentation).
            slide_id:        The slide's 'slide_id' from gs_get_presentation output.
                             In mock mode this is e.g. 'slide_01'.
                             In real mode this is the Google Slides objectId.
            new_title:       Replacement title text (optional).
            new_body:        Replacement body / content text (optional).
            new_speaker_notes: Replacement speaker notes text (optional).
            image_url:       URL of an image to embed in the slide (optional).
                             Use for diagrams, charts, formulas, or photos.

        Returns:
            Dict with 'status', 'presentation_id', 'slide_id', and which fields
            were updated.
        """
        if self.mode == "real":
            return self._real_update_slide_content(
                presentation_id, slide_id, new_title, new_body, new_speaker_notes
            )
        return self._mock_update_slide_content(
            presentation_id, slide_id, new_title, new_body, new_speaker_notes, image_url
        )

    def _mock_update_slide_content(
        self,
        presentation_id: str,
        slide_id: str,
        new_title: Optional[str],
        new_body: Optional[str],
        new_speaker_notes: Optional[str],
        image_url: Optional[str] = None,
    ) -> Dict:
        if self.db is None:
            return {"error": "No database available in mock mode."}
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return {"error": f"Presentation '{presentation_id}' not found."}
        slide = next((s for s in prs.slides if s.slide_id == slide_id), None)
        if slide is None:
            return {
                "error": f"Slide '{slide_id}' not found in presentation '{presentation_id}'."
            }
        updated_fields = []
        if new_title is not None:
            slide.title = new_title
            updated_fields.append("title")
        if new_body is not None:
            slide.body = new_body
            updated_fields.append("body")
        if new_speaker_notes is not None:
            slide.speaker_notes = new_speaker_notes
            updated_fields.append("speaker_notes")
        if image_url is not None:
            slide.image_url = image_url
            updated_fields.append("image_url")
        if not updated_fields:
            return {
                "error": "No slide fields were provided; update requires at least one of new_title, new_body, new_speaker_notes, or image_url.",
                "presentation_id": presentation_id,
                "slide_id": slide_id,
                "updated_fields": [],
            }
        prs.last_updated = self._now()
        if slide_id not in prs.updated_slide_ids:
            prs.updated_slide_ids.append(slide_id)
        return {
            "status": "updated",
            "presentation_id": presentation_id,
            "slide_id": slide_id,
            "updated_fields": updated_fields,
        }

    def _real_update_slide_content(
        self,
        presentation_id: str,
        slide_id: str,
        new_title: Optional[str],
        new_body: Optional[str],
        new_speaker_notes: Optional[str],
    ) -> Dict:
        """
        Uses Google Slides batchUpdate to replace text in the specified slide.
        Clears existing content of each placeholder then inserts the new text.
        """
        service = self._get_real_service()
        # First fetch the slide to find placeholder object IDs
        prs_data = service.presentations().get(presentationId=presentation_id).execute()
        target_slide = None
        for slide in prs_data.get("slides", []):
            if slide.get("objectId") == slide_id:
                target_slide = slide
                break
        if target_slide is None:
            return {
                "error": f"Slide '{slide_id}' not found in presentation '{presentation_id}'."
            }

        requests = []
        for elem in target_slide.get("pageElements", []):
            shape = elem.get("shape", {})
            ptype = shape.get("placeholder", {}).get("type", "")
            obj_id = elem.get("objectId")
            text_to_set = None
            if ptype in ("TITLE", "CENTER_TITLE") and new_title is not None:
                text_to_set = new_title
            elif ptype in ("BODY", "SUBTITLE", "OBJECT") and new_body is not None:
                text_to_set = new_body
            if text_to_set is not None and obj_id:
                # Delete existing text then insert new
                requests.append(
                    {
                        "deleteText": {
                            "objectId": obj_id,
                            "textRange": {"type": "ALL"},
                        }
                    }
                )
                requests.append(
                    {
                        "insertText": {
                            "objectId": obj_id,
                            "insertionIndex": 0,
                            "text": text_to_set,
                        }
                    }
                )

        # Handle speaker notes
        if new_speaker_notes is not None:
            notes_page = target_slide.get("slideProperties", {}).get("notesPage", {})
            for elem in notes_page.get("pageElements", []):
                shape = elem.get("shape", {})
                if shape.get("placeholder", {}).get("type") == "BODY":
                    obj_id = elem.get("objectId")
                    if obj_id:
                        requests.append(
                            {
                                "deleteText": {
                                    "objectId": obj_id,
                                    "textRange": {"type": "ALL"},
                                }
                            }
                        )
                        requests.append(
                            {
                                "insertText": {
                                    "objectId": obj_id,
                                    "insertionIndex": 0,
                                    "text": new_speaker_notes,
                                }
                            }
                        )

        updated_fields = []
        if requests:
            service.presentations().batchUpdate(
                presentationId=presentation_id,
                body={"requests": requests},
            ).execute()
            if new_title is not None:
                updated_fields.append("title")
            if new_body is not None:
                updated_fields.append("body")
            if new_speaker_notes is not None:
                updated_fields.append("speaker_notes")

        return {
            "status": "updated",
            "presentation_id": presentation_id,
            "slide_id": slide_id,
            "updated_fields": updated_fields,
        }

    @is_tool(ToolType.WRITE)
    def gs_add_slide(
        self,
        presentation_id: str,
        title: str,
        body: str,
        speaker_notes: str = "",
        position: Optional[int] = None,
    ) -> Dict:
        """
        Append (or insert) a new slide into a Google Slides presentation.

        Args:
            presentation_id: Presentation identifier.
            title:           Title text for the new slide.
            body:            Main content / body text for the new slide.
            speaker_notes:   Speaker notes for the new slide (optional).
            position:        Zero-based insertion index. If None (default),
                             the slide is appended at the end.

        Returns:
            Dict with 'status', 'presentation_id', 'new_slide_id', 'slide_index'.
        """
        if self.mode == "real":
            return self._real_add_slide(
                presentation_id, title, body, speaker_notes, position
            )
        return self._mock_add_slide(
            presentation_id, title, body, speaker_notes, position
        )

    def _mock_add_slide(
        self,
        presentation_id: str,
        title: str,
        body: str,
        speaker_notes: str,
        position: Optional[int],
    ) -> Dict:
        if self.db is None:
            return {"error": "No database available in mock mode."}
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return {"error": f"Presentation '{presentation_id}' not found."}
        # Generate slide_id
        existing_ids = {s.slide_id for s in prs.slides}
        idx = len(prs.slides)
        new_slide_id = f"slide_{idx:02d}"
        while new_slide_id in existing_ids:
            idx += 1
            new_slide_id = f"slide_{idx:02d}"

        insert_at = (
            len(prs.slides) if position is None else min(position, len(prs.slides))
        )
        new_slide = GoogleSlide(
            slide_id=new_slide_id,
            slide_index=insert_at,
            title=title,
            body=body,
            speaker_notes=speaker_notes,
        )
        # Insert slide and fix indices
        prs.slides.insert(insert_at, new_slide)
        for i, s in enumerate(prs.slides):
            s.slide_index = i

        prs.last_updated = self._now()
        prs.added_slide_ids.append(new_slide_id)
        return {
            "status": "added",
            "presentation_id": presentation_id,
            "new_slide_id": new_slide_id,
            "slide_index": insert_at,
        }

    def _real_add_slide(
        self,
        presentation_id: str,
        title: str,
        body: str,
        speaker_notes: str,
        position: Optional[int],
    ) -> Dict:
        service = self._get_real_service()
        # Step 1: create a blank slide with TITLE_AND_BODY layout
        create_req = {
            "createSlide": {
                "slideLayoutReference": {"predefinedLayout": "TITLE_AND_BODY"}
            }
        }
        if position is not None:
            create_req["createSlide"]["insertionIndex"] = position

        resp = (
            service.presentations()
            .batchUpdate(
                presentationId=presentation_id,
                body={"requests": [create_req]},
            )
            .execute()
        )

        new_slide_id = (
            resp.get("replies", [{}])[0]
            .get("createSlide", {})
            .get("objectId", "unknown")
        )

        # Step 2: populate title, body, and notes
        prs_data = service.presentations().get(presentationId=presentation_id).execute()
        target_slide = next(
            (
                s
                for s in prs_data.get("slides", [])
                if s.get("objectId") == new_slide_id
            ),
            None,
        )
        requests = []
        if target_slide:
            for elem in target_slide.get("pageElements", []):
                shape = elem.get("shape", {})
                ptype = shape.get("placeholder", {}).get("type", "")
                obj_id = elem.get("objectId")
                if ptype in ("TITLE", "CENTER_TITLE") and obj_id:
                    requests.append(
                        {
                            "insertText": {
                                "objectId": obj_id,
                                "insertionIndex": 0,
                                "text": title,
                            }
                        }
                    )
                elif ptype in ("BODY", "SUBTITLE", "OBJECT") and obj_id:
                    requests.append(
                        {
                            "insertText": {
                                "objectId": obj_id,
                                "insertionIndex": 0,
                                "text": body,
                            }
                        }
                    )
            notes_page = target_slide.get("slideProperties", {}).get("notesPage", {})
            if speaker_notes:
                for elem in notes_page.get("pageElements", []):
                    shape = elem.get("shape", {})
                    if shape.get("placeholder", {}).get("type") == "BODY":
                        obj_id = elem.get("objectId")
                        if obj_id:
                            requests.append(
                                {
                                    "insertText": {
                                        "objectId": obj_id,
                                        "insertionIndex": 0,
                                        "text": speaker_notes,
                                    }
                                }
                            )

        if requests:
            service.presentations().batchUpdate(
                presentationId=presentation_id,
                body={"requests": requests},
            ).execute()

        slide_index = position if position is not None else -1
        return {
            "status": "added",
            "presentation_id": presentation_id,
            "new_slide_id": new_slide_id,
            "slide_index": slide_index,
        }

    @is_tool(ToolType.WRITE)
    def gs_replace_text_in_presentation(
        self,
        presentation_id: str,
        replacements: List[Dict],
    ) -> Dict:
        """
        Bulk-replace text strings across an entire presentation.

        Useful for updating terminology (e.g. rename a concept), fixing typos,
        or swapping out placeholder text on multiple slides at once.

        Pass a list of replacement dicts, each with "find" (str), "replace" (str),
        and optional "match_case" (bool, default False). The function applies all
        replacements to every slide's title, body, and speaker_notes.

        Args:
            presentation_id: Presentation identifier.
            replacements:    List of replacement dicts, each with:
                               - "find"    (str): text to search for
                               - "replace" (str): replacement text
                               - "match_case" (bool, optional, default False)

        Returns:
            Dict with 'status', 'presentation_id', 'replacements_applied' count.
        """
        if self.mode == "real":
            return self._real_replace_text(presentation_id, replacements)
        return self._mock_replace_text(presentation_id, replacements)

    def _mock_replace_text(
        self, presentation_id: str, replacements: List[Dict]
    ) -> Dict:
        if self.db is None:
            return {"error": "No database available in mock mode."}
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return {"error": f"Presentation '{presentation_id}' not found."}
        count = 0
        for repl in replacements:
            find = repl.get("find", "")
            replace = repl.get("replace", "")
            match_case = repl.get("match_case", False)
            for slide in prs.slides:

                def do_replace(text: str) -> str:
                    if match_case:
                        return text.replace(find, replace)
                    import re

                    return re.sub(re.escape(find), replace, text, flags=re.IGNORECASE)

                new_title = do_replace(slide.title)
                new_body = do_replace(slide.body)
                new_notes = do_replace(slide.speaker_notes)
                if (
                    new_title != slide.title
                    or new_body != slide.body
                    or new_notes != slide.speaker_notes
                ):
                    slide.title = new_title
                    slide.body = new_body
                    slide.speaker_notes = new_notes
                    if slide.slide_id not in prs.updated_slide_ids:
                        prs.updated_slide_ids.append(slide.slide_id)
                    count += 1
        prs.last_updated = self._now()
        prs.text_replaced = True
        return {
            "status": "ok",
            "presentation_id": presentation_id,
            "replacements_applied": count,
        }

    def _real_replace_text(
        self, presentation_id: str, replacements: List[Dict]
    ) -> Dict:
        service = self._get_real_service()
        requests = []
        for repl in replacements:
            requests.append(
                {
                    "replaceAllText": {
                        "containsText": {
                            "text": repl.get("find", ""),
                            "matchCase": repl.get("match_case", False),
                        },
                        "replaceText": repl.get("replace", ""),
                    }
                }
            )
        if not requests:
            return {
                "status": "ok",
                "presentation_id": presentation_id,
                "replacements_applied": 0,
            }
        resp = (
            service.presentations()
            .batchUpdate(
                presentationId=presentation_id,
                body={"requests": requests},
            )
            .execute()
        )
        count = sum(
            r.get("replaceAllText", {}).get("occurrencesChanged", 0)
            for r in resp.get("replies", [])
        )
        return {
            "status": "ok",
            "presentation_id": presentation_id,
            "replacements_applied": count,
        }

    # ═════════════════════════════════════════════════════════════════════════
    # ENV_ASSERTION methods (called by evaluation framework, not by agents)
    # ═════════════════════════════════════════════════════════════════════════

    def assert_gs_slide_updated(self, presentation_id: str) -> bool:
        """Assert that at least one slide was updated in the given presentation."""
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        return len(prs.updated_slide_ids) > 0

    def assert_gs_slide_added(self, presentation_id: str) -> bool:
        """Assert that at least one slide was added to the given presentation."""
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        return len(prs.added_slide_ids) > 0

    def assert_gs_slides_updated_count(
        self,
        presentation_id: str,
        min_count: int,
        include_added: bool = False,
    ) -> bool:
        """Assert that at least min_count existing slides were updated.

        Added slides are not counted by default because S2 tasks that ask the
        agent to update existing instructional artifacts should not be satisfied
        by appending a new slide.  Tasks that intentionally allow additions can
        pass include_added=True or use assert_gs_presentation_modified.
        """
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        count = len(prs.updated_slide_ids)
        if include_added:
            count += len(prs.added_slide_ids)
        return count >= min_count

    def assert_gs_presentation_modified(self, presentation_id: str) -> bool:
        """Assert that at least one slide was added or updated in the given presentation."""
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        return len(prs.updated_slide_ids) > 0 or len(prs.added_slide_ids) > 0

    def assert_gs_text_replaced(self, presentation_id: str) -> bool:
        """Assert that gs_replace_text_in_presentation was called on the given presentation."""
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        return prs.text_replaced

    def assert_gs_slide_content_contains(
        self,
        presentation_id: str,
        required_keywords: list,
        min_match: int = 1,
    ) -> bool:
        """Assert that at least min_match keywords appear in the slide content.

        Searches the concatenated title + body text of all slides (case-insensitive).

        Args:
            presentation_id: ID of the presentation to inspect.
            required_keywords: List of keyword strings to search for.
            min_match: Minimum number of keywords that must be present (default 1).

        Returns:
            True if at least min_match of the required_keywords are found in any slide.
        """
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        all_text = " ".join(
            (s.title or "") + " " + (s.body or "") + " " + (s.speaker_notes or "")
            for s in prs.slides
        )
        matched = sum(1 for kw in required_keywords if _contains_keyword(all_text, kw))
        return matched >= min_match

    def assert_gs_slide_content_contains_groups(
        self,
        presentation_id: str,
        required_groups: list,
        min_groups: int = 1,
        updated_only: bool = False,
    ) -> bool:
        """Assert that slide content contains at least min_groups keyword groups.

        Each group is a list of keywords that must all appear in the same search
        scope.  This supports paired evidence checks such as
        [KC label, count, rate], which are more precise than matching unrelated
        numeric tokens anywhere in the deck.
        """
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        slides = prs.slides
        if updated_only:
            updated_ids = set(prs.updated_slide_ids)
            slides = [slide for slide in slides if slide.slide_id in updated_ids]
        if not slides:
            return False
        all_text = " ".join(
            (slide.title or "")
            + " "
            + (slide.body or "")
            + " "
            + (slide.speaker_notes or "")
            for slide in slides
        )
        matched = 0
        for group in required_groups or []:
            if not isinstance(group, list) or not group:
                continue
            if all(_contains_keyword(all_text, keyword) for keyword in group):
                matched += 1
        return matched >= min_groups

    def assert_gs_slide_has_image(
        self,
        presentation_id: str,
        min_count: int = 1,
    ) -> bool:
        """Assert that at least min_count slides have an image_url set.

        Args:
            presentation_id: ID of the presentation to inspect.
            min_count: Minimum number of slides that must have an image (default 1).

        Returns:
            True if at least min_count slides have a non-empty image_url.
        """
        if self.db is None:
            return False
        prs = self.db.presentations.get(presentation_id)
        if prs is None:
            return False
        count = sum(1 for s in prs.slides if getattr(s, "image_url", None))
        return count >= min_count
