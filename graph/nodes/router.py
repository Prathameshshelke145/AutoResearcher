"""
graph/nodes/router.py
Router node — decides research mode and Tavily queries.
"""
from langchain_core.messages import SystemMessage, HumanMessage
from graph.schemas import BlogState, RouterDecision
from .prompts import ROUTER_SYSTEM


def build_router_node(llm):
    """Return a router node function bound to the given LLM."""

    def router_node(state: BlogState) -> dict:
        topic = state["title"]
        decider = llm.with_structured_output(RouterDecision)
        decision: RouterDecision = decider.invoke(
            [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=topic)]
        )
        return {
            "need_search": decision.needs_search,
            "mode": decision.mode,
            "queries": decision.queries,
        }

    return router_node


def route_next(state: BlogState) -> str:
    """Conditional edge: web research OR straight to paper research."""
    return "research" if state["need_search"] else "research_paper"
