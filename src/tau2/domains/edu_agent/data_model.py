"""
EduAgent Domain — Extended Data Model

Extends CanvasDB with entities needed for the full 6-phase teaching workflow:
  - SlideDeck                  : course lecture slides (read/write by SlidesTools)
  - GradingRecord              : detailed grading records with rubric breakdown
  - CurriculumPlan             : course design artefact (ILOs, activities, assessments)
  - ResearchNote               : saved search/paper results used during curriculum design
  - GoogleSlidesPresentation   : Google Slides presentations (mock in-memory, or real API)
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from tau2.domains.canvas_tutoring.data_model import CanvasDB

# ─────────────────────────── Slide Decks ─────────────────────────────────────


class SlideContent(BaseModel):
    index: int = Field(description="Zero-based slide index.")
    title: str = Field(description="Slide title.")
    bullets: List[str] = Field(default_factory=list, description="Bullet point lines.")
    notes: Optional[str] = Field(default=None, description="Speaker notes.")


class SlideDeck(BaseModel):
    deck_id: str = Field(description="Unique deck identifier, e.g. 'deck_bio201_w7'.")
    course_id: str = Field(description="Course this deck belongs to.")
    week: int = Field(description="Week number of the lecture.")
    title: str = Field(description="Deck title, e.g. 'Week 7: MAPK Signalling'.")
    file_path: Optional[str] = Field(
        default=None,
        description="Absolute path to .pptx file on disk. None if not yet generated.",
    )
    slides: List[SlideContent] = Field(
        default_factory=list,
        description="Structured slide content (used when file_path is None or for preview).",
    )
    last_updated: Optional[str] = Field(
        default=None, description="ISO timestamp of last edit."
    )
    kc_coverage: List[str] = Field(
        default_factory=list,
        description="KCs covered in this deck, aligned with course slide outline.",
    )


# ─────────────────────────── Grading Records ──────────────────────────────────


class RubricScore(BaseModel):
    criterion: str = Field(description="Rubric criterion name.")
    max_points: float = Field(description="Maximum points for this criterion.")
    awarded: float = Field(description="Points awarded.")
    comment: Optional[str] = Field(default=None, description="Grader comment.")


class GradingRecord(BaseModel):
    record_id: str = Field(description="Unique grading record identifier.")
    student_id: str = Field(description="Student identifier.")
    assignment_id: str = Field(description="Assignment identifier.")
    course_id: str = Field(description="Course identifier.")
    graded_at: str = Field(description="ISO timestamp of grading.")
    total_score: float = Field(description="Total score awarded.")
    max_score: float = Field(description="Maximum possible score.")
    rubric_scores: List[RubricScore] = Field(
        default_factory=list,
        description="Per-criterion breakdown.",
    )
    overall_feedback: str = Field(description="Personalised feedback text.")
    submitted_to_canvas: bool = Field(
        default=False,
        description="True if grade has been posted to Canvas.",
    )


# ─────────────────────────── Curriculum Plan ──────────────────────────────────


BloomLevel = Literal["Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"]


class IntendedLearningOutcome(BaseModel):
    ilo_id: str = Field(description="Unique ILO identifier, e.g. 'ilo_01'.")
    text: str = Field(description="ILO statement (action verb + content + condition).")
    bloom_level: BloomLevel = Field(description="Bloom's taxonomy level.")
    kc_tags: List[str] = Field(
        default_factory=list,
        description="Knowledge Components assessed by this ILO.",
    )


class CurriculumPlan(BaseModel):
    plan_id: str = Field(description="Unique plan identifier.")
    course_id: str = Field(description="Course this plan is for.")
    created_at: str = Field(description="ISO timestamp of plan creation.")
    ilos: List[IntendedLearningOutcome] = Field(
        description="Intended Learning Outcomes (Backwards Design starting point)."
    )
    teaching_activities: List[str] = Field(
        default_factory=list,
        description="List of planned teaching activities aligned to ILOs.",
    )
    assessment_strategies: List[str] = Field(
        default_factory=list,
        description="Assessment methods aligned to ILOs.",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Design rationale or revision notes.",
    )


# ─────────────────────────── Research Notes ───────────────────────────────────


class ResearchNote(BaseModel):
    note_id: str = Field(description="Unique note identifier.")
    query: str = Field(description="Search query that produced this note.")
    source_url: str = Field(description="URL of the source.")
    title: str = Field(description="Title of the source.")
    summary: str = Field(description="Agent-written summary of the key findings.")
    saved_at: str = Field(description="ISO timestamp.")
    relevance: Optional[str] = Field(
        default=None,
        description="How this source is relevant to the current curriculum task.",
    )


# ─────────────────────────── Google Slides ────────────────────────────────────


class GoogleSlide(BaseModel):
    slide_id: str = Field(
        description="Unique slide identifier within the presentation, e.g. 'slide_01'."
    )
    slide_index: int = Field(
        description="Zero-based position of the slide in the presentation."
    )
    title: str = Field(description="Slide title text.")
    body: str = Field(description="Main body / content text (multi-line).")
    speaker_notes: str = Field(
        default="", description="Speaker notes attached to the slide."
    )
    image_url: Optional[str] = Field(
        default=None,
        description="URL of an embedded image (diagram, chart, formula rendering).",
    )


class GoogleSlidesPresentation(BaseModel):
    presentation_id: str = Field(
        description="Unique presentation identifier, e.g. 'prs_stat201_w7'."
    )
    course_id: str = Field(description="Course this presentation belongs to.")
    title: str = Field(description="Presentation title.")
    slides: List[GoogleSlide] = Field(
        default_factory=list, description="Ordered list of slides."
    )
    last_updated: Optional[str] = Field(
        default=None, description="ISO timestamp of last modification."
    )
    updated_slide_ids: List[str] = Field(
        default_factory=list,
        description="IDs of slides that have been modified since initial load (used by ENV_ASSERTION).",
    )
    added_slide_ids: List[str] = Field(
        default_factory=list,
        description="IDs of slides that were added after initial load (used by ENV_ASSERTION).",
    )
    text_replaced: bool = Field(
        default=False,
        description="True if gs_replace_text_in_presentation was called on this presentation (used by ENV_ASSERTION).",
    )


# ─────────────────────────── EduAgent DB ──────────────────────────────────────


class EduAgentDB(CanvasDB):
    """
    Full teaching workflow database.

    Extends CanvasDB (which extends TutoringDB) with:
      - slide_decks       : authored/edited lecture slides
      - grading_records   : detailed grading with rubric breakdown
      - curriculum_plans  : ILO-based course design artefacts
      - research_notes    : saved search results for curriculum tasks
    """

    # key: deck_id
    slide_decks: Dict[str, SlideDeck] = Field(default_factory=dict)

    # key: record_id
    grading_records: Dict[str, GradingRecord] = Field(default_factory=dict)

    # key: plan_id
    curriculum_plans: Dict[str, CurriculumPlan] = Field(default_factory=dict)

    # key: note_id
    research_notes: Dict[str, ResearchNote] = Field(default_factory=dict)

    # key: presentation_id
    presentations: Dict[str, GoogleSlidesPresentation] = Field(default_factory=dict)
