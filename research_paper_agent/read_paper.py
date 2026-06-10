import io
import requests
import PyPDF2
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.tools import tool as make_tool
import os
import getpass

# ----------------------------
# GROQ LLM SETUP
# ✅ max_tokens=8192 — 4096 was too small to fit 5 structured outputs
# ----------------------------
if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")

extraction_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=8192,
    timeout=None,
    max_retries=2,
)

# ----------------------------
# SCHEMAS
# ----------------------------
class PaperInsight(BaseModel):
    title: str = Field(
        description="Full title of the paper exactly as written"
    )
    core_innovation: str = Field(
        description=(
            "The single most important novel contribution of this paper in 2–3 sentences. "
            "What did they invent, discover, or prove that did not exist before?"
        )
    )
    key_findings: list[str] = Field(
        description=(
            "3–5 bullet-ready findings or results that are surprising, significant, "
            "or quantitatively strong. Each as one concise sentence. "
            "Prefer numbers over adjectives: '17% improvement' beats 'significant improvement'."
        )
    )
    method_summary: str = Field(
        description=(
            "1–2 sentence plain-English description of HOW they achieved the innovation "
            "(architecture, algorithm, dataset, experiment design). Avoid jargon."
        )
    )
    blog_relevance: str = Field(
        description=(
            "1–2 sentences explaining WHY this paper matters for the blog topic. "
            "What does a general technical reader gain from knowing about this work?"
        )
    )
    one_liner: str = Field(
        description=(
            "One punchy sentence (20 words max) summarizing the paper — "
            "suitable as a callout or section intro in a blog post."
        )
    )


# ✅ Wrapper model — with_structured_output requires a Pydantic model with fields
# data: list[PaperInsight]  ← colon annotation = proper Pydantic field
# data = list[PaperInsight] ← bare assignment  = class variable, Pydantic ignores it
class PaperInsights(BaseModel):
    data: list[PaperInsight] = Field(
        description="List of insights extracted from all papers, one entry per paper"
    )


# ----------------------------
# EXTRACTION PROMPT
# ✅ Explicit count enforcement — forces LLM to return ALL papers not just first
# ----------------------------
EXTRACTION_PROMPT = """
You are a senior technical writer extracting insights from research papers for a blog post.

CRITICAL REQUIREMENT:
- You will receive MULTIPLE papers clearly separated by ### PAPER N OF TOTAL markers
- You MUST return EXACTLY one PaperInsight object for EVERY single paper
- Do NOT stop after the first paper
- Do NOT merge papers together
- If you receive 5 papers, return 5 PaperInsight objects — no exceptions
- Complete ALL papers before returning

For each paper focus on:
- What is genuinely NEW (not background, not related work)
- Results that are quantitatively impressive or surprising
- Methods that are elegant, clever, or practically useful
- Implications for practitioners or the field

Ignore:
- Standard boilerplate and motivation sections
- Limitations unless the limitation is itself insightful
- References to other work

Rules:
- Be specific. Prefer numbers over adjectives.
- One PaperInsight per paper, in the same order as input.
- Complete ALL papers before returning.
"""


# ----------------------------
# INTERNAL: RAW PDF TEXT EXTRACTOR
# Caps at max_pages — abstract + intro + results (pages 1-6) is all a blog needs
# ----------------------------
def _extract_pdf_text(url: str, max_pages: int = 6) -> str:
    try:
        print(f"      Downloading PDF...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        pdf_file      = io.BytesIO(response.content)
        pdf_reader    = PyPDF2.PdfReader(pdf_file)
        total_pages   = len(pdf_reader.pages)
        pages_to_read = min(max_pages, total_pages)

        print(f"      {total_pages} pages total — reading first {pages_to_read}")

        text = ""
        for i in range(pages_to_read):
            page_text = pdf_reader.pages[i].extract_text()
            if page_text:
                text += f"\n--- Page {i+1} ---\n{page_text}"

        return text.strip()

    except requests.exceptions.RequestException as e:
        raise ValueError(f"Failed to download PDF from {url}: {e}")
    except Exception as e:
        raise ValueError(f"Failed to parse PDF: {e}")


# ----------------------------
# SINGLE PAPER EXTRACTOR
# Plain function — NOT decorated with @tool to keep it directly callable
# Use paper_insight_extractor_tool below if you need it as an agent tool
# ----------------------------
def paper_insight_extractor(url: str, blog_topic: str) -> dict:
    """
    Downloads a single research paper PDF and extracts blog-relevant insights.

    Args:
        url        : Direct URL to the ArXiv PDF
        blog_topic : The blog topic (e.g. "global warming")

    Returns:
        dict with fields: title, core_innovation, key_findings,
                          method_summary, blog_relevance, one_liner
    """
    print(f"\n  [Extractor] {url}")
    print(f"  [Extractor] Topic: {blog_topic}")

    raw_text = _extract_pdf_text(url, max_pages=6)

    if not raw_text:
        raise ValueError(f"No text extracted from {url}")

    structured_llm = extraction_llm.with_structured_output(PaperInsights)

    response: PaperInsights = structured_llm.invoke([
        SystemMessage(content=EXTRACTION_PROMPT),
        HumanMessage(content=(
            f"Blog topic: {blog_topic}\n"
            f"Total papers to process: 1\n"
            f"You MUST return exactly 1 PaperInsight object.\n\n"
            f"### PAPER 1 OF 1: \n"
            f"{'#'*60}\n"
            f"{raw_text[:8000]}"
        ))
    ])

    insight = response.data[0]
    result  = insight.model_dump()

    print(f"  ✅ {result['title'][:60]}")
    print(f"     One-liner: {result['one_liner']}")
    return result


# Optional: wrap as agent tool only if you need it inside a LangChain agent
paper_insight_extractor_tool = make_tool(paper_insight_extractor)


# ----------------------------
# BATCH EXTRACTOR
# Sends all papers in ONE LLM call → PaperInsights.data: list[PaperInsight]
# ✅ max_chars_per_paper reduced to 4000 (was 6000) to leave room for output tokens
# ✅ max_tokens=8192 on LLM to fit all 5 structured outputs
# ✅ Explicit count in prompt forces LLM to return all papers
# ----------------------------
def extract_all_insights(
    top_docs:            list[Document],
    blog_topic:          str,
    max_pages_per_paper: int = 5,
    max_chars_per_paper: int = 4000,
) -> list[dict]:
    """
    Reads all paper PDFs, extracts blog-relevant insights in one LLM call.
    Returns a combined list — each dict has paper metadata + all insight fields.

    Args:
        top_docs             : list[Document] from search_paper()
        blog_topic           : topic string for relevance framing
        max_pages_per_paper  : PDF pages to read per paper (default 6)
        max_chars_per_paper  : char cap per paper fed to LLM (default 4000)
                               4k × 5 papers = 20k input → leaves ~8k for output

    Returns:
        list[dict] each containing:
            # LLM insight fields
            title, core_innovation, key_findings,
            method_summary, blog_relevance, one_liner
            # ArXiv metadata fields
            arxiv_id, pdf_url, authors, published, paper_index
    """
    print(f"\n{'='*60}")
    print(f"  Extracting insights : '{blog_topic}'")
    print(f"  Papers to process   : {len(top_docs)}")
    print(f"{'='*60}")

    # ── Step 1: Download PDFs and build combined prompt text ──────
    valid_entries = []    # metadata dicts for successfully read papers
    combined_text = ""    # full prompt text fed to LLM
    paper_index   = 1

    for doc in top_docs:
        entry = {
            "pdf_url":   doc.metadata.get("pdf",       ""),
            "title":     doc.metadata.get("title",     "Unknown"),
            "arxiv_id":  doc.metadata.get("arxiv_id",  ""),
            "authors":   doc.metadata.get("authors",   []),
            "published": doc.metadata.get("published", ""),
        }

        print(f"\n  [Paper {paper_index}/{len(top_docs)}] {entry['title'][:60]}")

        if not entry["pdf_url"]:
            print(f"    ⚠️  No PDF URL — skipping")
            continue

        try:
            raw_text = _extract_pdf_text(entry["pdf_url"], max_pages=max_pages_per_paper)
        except Exception as e:
            print(f"    ❌ Failed to read PDF: {e}")
            continue

        if not raw_text:
            print(f"    ⚠️  Empty text — skipping")
            continue

        capped_text = raw_text[:max_chars_per_paper]
        print(f"    ✅ {len(capped_text)} chars ready")

        # ✅ Clear ### headers with "N OF TOTAL" — LLM can't miss these boundaries
        combined_text += (
            f"\n\n{'#'*60}\n"
            f"### PAPER {paper_index} OF {len(top_docs)}: {entry['title']}\n"
            f"{'#'*60}\n"
            f"{capped_text}\n"
        )

        entry["paper_index"] = paper_index
        valid_entries.append(entry)
        paper_index += 1

    if not combined_text:
        print("\n  ❌ No paper text extracted.")
        return []

    # ── Step 2: Single structured LLM call for all papers ─────────
    total = len(valid_entries)
    print(f"\n  Sending {total} papers to LLM...")
    print(f"  Combined prompt size: {len(combined_text)} chars")

    structured_llm = extraction_llm.with_structured_output(PaperInsights)

    response: PaperInsights = structured_llm.invoke([
        SystemMessage(content=EXTRACTION_PROMPT),
        HumanMessage(content=(
            f"Blog topic: {blog_topic}\n"
            f"Total papers to process: {total}\n"
            f"You MUST return exactly {total} PaperInsight objects — one per paper.\n\n"
            f"Papers:\n"
            f"{combined_text}"
        ))
    ])

    # ── Step 3: Log how many came back ────────────────────────────
    returned = len(response.data)
    print(f"  LLM returned {returned}/{total} insights")

    if returned < total:
        print(f"  ⚠️  Only {returned} of {total} papers returned — partial results")
        print(f"      Try reducing max_chars_per_paper further if this persists")

    # ── Step 4: Merge metadata + insight into one flat dict ───────
    results = []
    for i, insight in enumerate(response.data):
        meta   = valid_entries[i] if i < len(valid_entries) else {}
        result = insight.model_dump()

        result["arxiv_id"]    = meta.get("arxiv_id",    "")
        result["pdf_url"]     = meta.get("pdf_url",     "")
        result["authors"]     = meta.get("authors",     [])
        result["published"]   = meta.get("published",   "")
        result["paper_index"] = meta.get("paper_index", i + 1)

        results.append(result)
        print(f"  ✅ [{i+1}/{total}] {result['title'][:55]}")
        print(f"         → {result['one_liner']}")

    print(f"\n✅ Done. {len(results)}/{len(top_docs)} papers extracted.")
    return results


# ----------------------------
# DISPLAY HELPER
# ----------------------------
def display_insights(all_insights: list[dict]):
    print(f"\n{'='*60}")
    print(f"  PAPER INSIGHTS  ({len(all_insights)} papers)")
    print(f"{'='*60}")

    for i, ins in enumerate(all_insights, 1):
        authors    = ins.get("authors", [])
        author_str = ", ".join(authors[:2]) + ("..." if len(authors) > 2 else "")

        print(f"\n[{i}]  {ins['title']}")
        print(f"      Authors   : {author_str}")
        print(f"      Published : {str(ins.get('published', ''))[:10]}")
        print(f"      ArXiv ID  : {ins.get('arxiv_id', 'N/A')}")
        print(f"\n      One-liner  : {ins['one_liner']}")
        print(f"\n      Innovation : {ins['core_innovation']}")
        print(f"\n      Method     : {ins['method_summary']}")
        print(f"\n      Relevance  : {ins['blog_relevance']}")
        print(f"\n      Findings   :")
        for finding in ins["key_findings"]:
            print(f"        • {finding}")
        print(f"\n      PDF        : {ins.get('pdf_url', 'N/A')}")
        print(f"  {'─'*55}")


# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    from arxiv_tool import search_paper

    TOPIC = "global warming"

    # ── Step 1: Search ArXiv → top 5 papers ───────────────────────
    print(f"\n{'='*60}")
    print(f"  STEP 1 — ArXiv Search")
    print(f"{'='*60}")
    top_docs = search_paper(TOPIC, top_k=3)

    if not top_docs:
        print("❌ No papers returned from search. Exiting.")
        exit(1)

    print(f"\n  Search returned {len(top_docs)} papers")

    # ── Step 2: Extract insights from all papers ───────────────────
    print(f"\n{'='*60}")
    print(f"  STEP 2 — Extract Insights")
    print(f"{'='*60}")
    all_insights = extract_all_insights(
        top_docs=top_docs,
        blog_topic=TOPIC,
        max_pages_per_paper=6,
        max_chars_per_paper=4000,
    )

    # ── Step 3: Display all results ────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  STEP 3 — Results")
    print(f"{'='*60}")
    display_insights(all_insights)

    # ── Show all available keys ────────────────────────────────────
    if all_insights:
        print(f"\n{'='*60}")
        print(f"  KEYS IN EACH PAPER DICT")
        print(f"{'='*60}")
        for key in all_insights[0].keys():
            print(f"  • {key}")