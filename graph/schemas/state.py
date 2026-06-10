"""
graph/schemas/state.py
All Pydantic schemas and the LangGraph BlogState TypedDict.
"""
import operator
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field
from typing import TypedDict
from langchain_core.documents import Document


# ── Section / plan ────────────────────────────────────────────────────────────

class Task(BaseModel):
    id: int
    title: str
    goal: str
    bullets: list[str] = Field(min_length=3, max_length=5)
    target_words: int
    tags: list[str]
    requires_search: bool
    requires_citations: bool
    requires_code: bool


class Plan(BaseModel):
    blog_title: str
    blog_audience: str
    blog_tone: str
    blog_kind: Literal["explainer", "Tutorial", "news_roadmap", "comparison", "System Design"]
    constraints: list[str]
    blog_tasks: list[Task]


# ── Router ────────────────────────────────────────────────────────────────────

class RouterDecision(BaseModel):
    needs_search: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: list[str] = Field(default_factory=list)


# ── Evidence ──────────────────────────────────────────────────────────────────

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


# ── Images ────────────────────────────────────────────────────────────────────

class ImageSpec(BaseModel):
    """
    The LLM does NOT generate `placeholder` — it is assigned automatically
    as [[IMAGE_1]], [[IMAGE_2]], etc. after parsing in the decide_images node.
    `placeholder` has a default so Pydantic does not include it in the JSON
    schema sent to the LLM.
    """
    filename: str
    alt: str
    caption: str
    prompt: str
    size: Literal["360x360"] = "360x360"
    quality: Literal["standard", "high"] = "standard"
    # auto-filled after LLM response
    placeholder: str = ""


class GlobalImagePlan(BaseModel):
    """
    md_with_placeholders: full blog markdown with [[IMAGE_1]] … tokens inserted.
    images: one ImageSpec per placeholder, in order.
    """
    md_with_placeholders: str
    images: list[ImageSpec]


# ── Graph state ───────────────────────────────────────────────────────────────

class BlogState(TypedDict):
    title: str
    mode: str
    need_search: bool
    queries: list[str]
    evidence: list[EvidenceItem]
    plan_blog: Plan
    sections: Annotated[list[tuple[int, str]], operator.add]
    merged_str: str
    merged_str_with_placeholder: str
    image_specs: list[dict]
    top_papers: list[Document]
    research_paper_summaries: list[dict]
    final: str
