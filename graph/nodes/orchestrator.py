"""
graph/nodes/orchestrator.py
Orchestrator node — creates the structured blog outline (Plan).
"""
from langchain_core.messages import SystemMessage, HumanMessage
from graph.schemas import BlogState, Plan
from .prompts import ORCHESTRATOR_PROMPT


def build_orchestrator_node(llm):
    """Return an orchestrator node function bound to the given LLM."""

    def orchestrator(state: BlogState) -> dict:
        evidence = state.get("evidence", [])
        mode = state.get("mode", "closed_book")

        blog_plan: Plan = llm.with_structured_output(Plan).invoke([
            SystemMessage(content=ORCHESTRATOR_PROMPT),
            HumanMessage(content=(
                f"blog title: {state['title']}\n"
                f"evidence from research: {[e.model_dump() for e in evidence][:16]}\n"
                f"mode: {mode}"
            )),
        ])
        return {"plan_blog": blog_plan}

    return orchestrator
