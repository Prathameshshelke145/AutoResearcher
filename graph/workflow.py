"""
graph/workflow.py
Assembles and compiles the full LangGraph blog-writer pipeline.
"""
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from graph.schemas import BlogState
from graph.nodes import (
    build_router_node, route_next,
    build_research_node,
    build_orchestrator_node,
    human_review,
    build_worker_node, fanout,
    build_merge_node, build_decide_images_node, build_generate_images_node,
)

# Import the research-paper sub-agent (lives in its own package)
from research_paper_agent.agent import paper_graph


def build_workflow():
    """Build and compile the full LangGraph workflow."""

    # ── LLMs ─────────────────────────────────────────────────────────────────
    _common = dict(temperature=0, max_tokens=4096, timeout=None, max_retries=2)
    llm_planner = ChatGroq(model="qwen/qwen3-32b",  reasoning_format="parsed", **_common)
    llm_writer   = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", **_common)

    # ── Tools ─────────────────────────────────────────────────────────────────
    search_tool = TavilySearchResults()

    # ── Node factory ─────────────────────────────────────────────────────────
    router_node       = build_router_node(llm_planner)
    research_node     = build_research_node(search_tool)
    orchestrator_node = build_orchestrator_node(llm_planner)
    worker_node       = build_worker_node(llm_writer)
    merge_node        = build_merge_node()
    decide_imgs_node  = build_decide_images_node(llm_writer)
    gen_imgs_node     = build_generate_images_node()

    # ── Reducer subgraph ──────────────────────────────────────────────────────
    reducer_graph = StateGraph(BlogState)
    reducer_graph.add_node("merge_content",            merge_node)
    reducer_graph.add_node("decide_images",            decide_imgs_node)
    reducer_graph.add_node("generate_and_place_images", gen_imgs_node)
    reducer_graph.add_edge(START,              "merge_content")
    reducer_graph.add_edge("merge_content",    "decide_images")
    reducer_graph.add_edge("decide_images",    "generate_and_place_images")
    reducer_graph.add_edge("generate_and_place_images", END)
    reducer_subgraph = reducer_graph.compile()

    # ── Main graph ────────────────────────────────────────────────────────────
    graph = StateGraph(BlogState)
    graph.add_node("router",        router_node)
    graph.add_node("research",      research_node)
    graph.add_node("research_paper", paper_graph)
    graph.add_node("orchestrator",  orchestrator_node)
    graph.add_node("human_review",  human_review)
    graph.add_node("worker",        worker_node)
    graph.add_node("reducer",       reducer_subgraph)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router", route_next,
        {"research": "research", "research_paper": "research_paper"},
    )
    graph.add_edge("research",       "research_paper")
    graph.add_edge("research_paper", "orchestrator")
    graph.add_edge("orchestrator",   "human_review")
    graph.add_conditional_edges("human_review", fanout, ["worker"])
    graph.add_edge("worker",         "reducer")
    graph.add_edge("reducer",        END)

    memory = InMemorySaver()
    return graph.compile(checkpointer=memory)
