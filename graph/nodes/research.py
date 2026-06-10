"""
graph/nodes/research.py
Tavily web-research node.
"""
from langchain_community.tools.tavily_search import TavilySearchResults
from graph.schemas import BlogState, EvidenceItem

_MAX_EVIDENCE = 20
_MAX_SNIPPET = 200


def _tavily_search(tool: TavilySearchResults, query: str, max_results: int = 5) -> list[dict]:
    tool_response = tool.invoke({"query": query, "max_results": max_results})
    results = []
    for r in tool_response or []:
        results.append({
            "title": r.get("title"),
            "url": r.get("url"),
            "published_at": r.get("published_at") or r.get("published_date"),
            "snippet": r.get("snippet"),
            "source": r.get("source"),
        })
    return results


def build_research_node(search_tool: TavilySearchResults):
    """Return a research node function bound to the given Tavily tool."""

    def research_node(state: BlogState) -> dict:
        queries = state.get("queries") or []
        raw: list[dict] = []
        for q in queries:
            raw.extend(_tavily_search(search_tool, q, 5))

        if not raw:
            return {"evidence": []}

        seen_urls: set[str] = set()
        items: list[EvidenceItem] = []
        for r in raw:
            url = r.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                items.append(EvidenceItem(
                    title=r.get("title") or "",
                    url=url,
                    published_at=r.get("published_at"),
                    snippet=(r.get("snippet") or r.get("content", ""))[:_MAX_SNIPPET],
                    source=r.get("source"),
                ))
            if len(items) >= _MAX_EVIDENCE:
                break

        return {"evidence": items}

    return research_node
