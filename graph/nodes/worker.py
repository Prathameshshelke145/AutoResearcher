"""
graph/nodes/worker.py
Worker node — writes one blog section in parallel via Send().
"""
from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage
from graph.schemas import BlogState, EvidenceItem
from .prompts import WORKER_SYSTEM


def fanout(state: BlogState) -> list[Send]:
    """Fan out one Send per blog task so workers run in parallel."""
    return [
        Send("worker", {
            "task":                     t,
            "topic":                    state["title"],
            "plan":                     state["plan_blog"],
            "mode":                     state.get("mode", "closed_book"),
            "evidence":                 [e.model_dump() for e in state.get("evidence", [])],
            "research_paper_summaries": state.get("research_paper_summaries", []),
        })
        for t in state["plan_blog"].blog_tasks
    ]


def build_worker_node(llm):
    """Return a worker node function bound to the given LLM."""

    def worker(payload: dict) -> dict:
        t = payload["task"]
        topic = payload["topic"]
        evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
        mode = payload.get("mode", "closed_book")
        paper_summaries = payload.get("research_paper_summaries", [])
        p = payload["plan"]

        bullets_text = "\n- " + "\n- ".join(t.bullets)

        evidence_text = ""
        if evidence:
            evidence_text = "\n".join(
                f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
                for e in evidence[:20]
            )

        papers_text = ""
        if paper_summaries:
            papers_text = "\n\n".join([
                f"Paper {i+1}: {p_['title']}\n"
                f"  One-liner   : {p_['one_liner']}\n"
                f"  Innovation  : {p_['core_innovation']}\n"
                f"  Method      : {p_['method_summary']}\n"
                f"  Relevance   : {p_['blog_relevance']}\n"
                f"  Key Findings:\n"
                + "\n".join(f"    - {f}" for f in p_["key_findings"])
                + f"\n  PDF URL     : {p_.get('pdf_url', '')}"
                for i, p_ in enumerate(paper_summaries)
            ])

        section_content = llm.invoke([
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(content=(
                f"Blog title   : {p.blog_title}\n"
                f"Audience     : {p.blog_audience}\n"
                f"Tone         : {p.blog_tone}\n"
                f"Blog kind    : {p.blog_kind}\n"
                f"Constraints  : {p.constraints}\n"
                f"Topic        : {topic}\n"
                f"Mode         : {mode}\n\n"
                f"Section title: {t.title}\n"
                f"Goal         : {t.goal}\n"
                f"Target words : {t.target_words}\n"
                f"Tags         : {t.tags}\n"
                f"requires_search   : {t.requires_search}\n"
                f"requires_citations: {t.requires_citations}\n"
                f"requires_code     : {t.requires_code}\n"
                f"Bullets:{bullets_text}\n\n"
                f"Web Evidence (cite these URLs when relevant):\n{evidence_text or 'None'}\n\n"
                f"Research Papers (cite pdf_url when using findings):\n{papers_text or 'None'}\n"
            ))
        ]).content.strip()

        return {"sections": [(t.id, section_content)]}

    return worker
