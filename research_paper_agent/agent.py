"""
research_paper_agent/agent.py

Drop your compiled LangGraph paper-research graph here.

This module must expose `paper_graph` — a compiled LangGraph graph (or any
callable) that accepts BlogState and returns a partial BlogState dict with:
  - top_papers: list[Document]
  - research_paper_summaries: list[dict]

Replace the pass-through stub below with your real implementation once you
migrate it from the original `serach_paper_content/reasearch_paper_agent.py`.
"""
from graph.schemas import BlogState


import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langgraph.graph import StateGraph,START,END
from research_paper_agent.arxiv_tool import search_paper
from research_paper_agent.read_paper import extract_all_insights

def seraching_node(State:BlogState)->dict:
    top_docs=search_paper(State["title"])
    return{
        "top_papers":top_docs
    }

def paper_extrcation_node(State:BlogState)->dict:
    # defensively obtain the top papers produced by the previous node
    try:
        top_papers = State["top_papers"]
    except Exception:
        # fallback: if the previous node didn't populate `top_papers`, perform the search now
        top_papers = None

    if not top_papers:
        top_papers = search_paper(State["title"])

    paper_sumaries = extract_all_insights(top_docs=top_papers, blog_topic=State["title"])
    return {
        "research_paper_summaries": paper_sumaries
    }



graph=StateGraph(BlogState)
graph.add_node("seraching",seraching_node)
graph.add_node("extrcation",paper_extrcation_node)

graph.add_edge(START,"seraching")
graph.add_edge("seraching","extrcation")
graph.add_edge("extrcation",END)
paper_graph=graph.compile()




if __name__ == "__main__":
    result = paper_graph.invoke({
        "title": "global warming"
    })

    print(f"\nPapers found    : {len(result['top_papers'])}")
    print(f"Insights extracted: {len(result['research_paper_summaries'])}")

    for i, summary in enumerate(result["research_paper_summaries"], 1):
        print(f"\n[{i}] {summary['title']}")
        print(f"     {summary['one_liner']}")
