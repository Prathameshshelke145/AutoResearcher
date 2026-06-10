import requests
import xml.etree.ElementTree as ET
import os
import time
import random
from urllib.parse import quote
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever  # ✅ fixed import
from sentence_transformers import CrossEncoder
import getpass

# ----------------------------
# GROQ LLM SETUP
# ----------------------------
if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")

# Main LLM — for blog writing, summarization
llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0,
    max_tokens=4096,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
)

# Query LLM — llama-3.3-70b: no reasoning tokens, safe for with_structured_output
query_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=1024,
    timeout=None,
    max_retries=2,
)

# ----------------------------
# ARXIV CATEGORY MAP
# ----------------------------
TOPIC_CATEGORY_MAP = {
    "healthcare":       ["cs.AI", "cs.LG", "stat.ML", "q-bio", "eess.SP"],
    "medical":          ["cs.AI", "cs.LG", "stat.ML", "q-bio"],
    "nlp":              ["cs.CL", "cs.AI", "cs.LG"],
    "computer vision":  ["cs.CV", "cs.AI", "cs.LG"],
    "robotics":         ["cs.RO", "cs.AI", "cs.SY"],
    "finance":          ["q-fin", "cs.AI", "stat.ML"],
    "climate":          ["physics.ao-ph", "cs.LG", "stat.ML"],
    "drug":             ["q-bio.BM", "cs.AI", "stat.ML"],
    "genomics":         ["q-bio.GN", "cs.AI", "stat.ML"],
}

def detect_categories(topic: str) -> list[str]:
    """Auto-detect relevant ArXiv categories from topic keywords."""
    topic_lower = topic.lower()
    for keyword, categories in TOPIC_CATEGORY_MAP.items():
        if keyword in topic_lower:
            return categories
    return []


# ----------------------------
# STRUCTURED OUTPUT SCHEMA
# ----------------------------
class QueryPair(BaseModel):
    arxiv_query: str = Field(
        description=(
            "Short 2–6 word keyword query for ArXiv field search (ti:/abs:). "
            "Use exact terms likely found in paper titles and abstracts. No stopwords."
        )
    )
    expanded_query: str = Field(
        description=(
            "Expanded 2–3 sentence natural language version phrased like a paper abstract. "
            "Spell out all acronyms, include synonyms and related methods. "
            "This will be embedded by a dense retriever — maximize semantic coverage."
        )
    )

class QueryPairs(BaseModel):
    pairs: list[QueryPair] = Field(description="Exactly 5 query pairs")


# ----------------------------
# ENHANCED GENERATION PROMPT
# ----------------------------
GENERATION_PROMPT = """
You are an expert academic search engineer specializing in ArXiv retrieval.

Given a research topic, generate EXACTLY 5 query pairs. Each pair has two fields:

FIELD 1 — arxiv_query (short, 2–6 words):
  - Keyword phrase for ArXiv title/abstract field search
  - Use exact terms likely found in paper titles/abstracts
  - No stopwords, no filler words
  - Prefer noun phrases (e.g. "graph neural network drug discovery")

FIELD 2 — expanded_query (2–3 sentences, abstract-style):
  - Write as if describing what the target paper is about
  - Spell out all acronyms on first use (e.g. "large language models (LLMs)")
  - Include synonyms, related methods, architectures, and outcome terms
  - Use formal academic register
  - This is sent to a dense embedding model — maximize semantic surface area

The 5 pairs MUST cover these angles:
  Pair 1 — Direct        : closest wording to the topic as stated
  Pair 2 — Synonym       : replace key terms with academic synonyms / paraphrases
  Pair 3 — Methods       : specific techniques, architectures, or algorithms used
  Pair 4 — Applications  : real-world use cases and downstream tasks
  Pair 5 — Related       : adjacent concepts frequently co-cited with the topic

EXAMPLE — topic: "transformer models for protein folding"

Pair 1 (Direct):
  arxiv_query: "protein structure prediction transformer"
  expanded_query: "We propose a transformer-based deep learning architecture for predicting
  three-dimensional protein structures from amino acid sequences. The model leverages
  multi-head self-attention to capture long-range residue interactions, achieving
  state-of-the-art accuracy on standard folding benchmarks such as CASP."

Pair 2 (Synonym):
  arxiv_query: "sequence to structure neural network"
  expanded_query: "Neural network approaches to protein conformation prediction have
  demonstrated remarkable progress by mapping primary amino acid sequences directly to
  tertiary structural coordinates. These sequence-to-structure models generalize across
  protein families without relying on homology templates or multiple sequence alignments."

Pair 3 (Methods):
  arxiv_query: "attention mechanism residue contact prediction"
  expanded_query: "Attention-based architectures model pairwise residue co-evolution by
  computing soft alignment scores across the full sequence length. Self-supervised
  pre-training on large protein sequence databases enables the model to learn structural
  priors without requiring labeled structural data."

Pair 4 (Applications):
  arxiv_query: "drug target binding site prediction"
  expanded_query: "Accurate protein structure prediction has direct applications in
  structure-based drug discovery, enabling in silico identification of binding pockets
  and virtual screening of small-molecule libraries. Predicted structures are used to
  guide ligand docking and optimize lead compounds with improved affinity and selectivity."

Pair 5 (Related):
  arxiv_query: "AlphaFold protein language model"
  expanded_query: "Large-scale protein language models pre-trained on hundreds of millions
  of sequences have shown emergent structural understanding, with representations that
  correlate with evolutionary fitness and three-dimensional conformation. These models
  complement physics-based folding simulations and are increasingly used in enzyme
  engineering and de novo protein design."

Now generate 5 pairs for the given topic. Return only the structured output — no extra text.
"""


# ----------------------------
# QUERY GENERATOR
# Returns dict: { arxiv_query: expanded_query }
# ----------------------------
def queries_generator(topic: str) -> dict[str, str]:
    """
    Returns dict mapping short ArXiv keyword query → expanded natural language query.
    BM25 will use the short key; dense retriever will use the expanded value.
    """
    structured_llm = query_llm.with_structured_output(QueryPairs)
    response = structured_llm.invoke([
        SystemMessage(content=GENERATION_PROMPT),
        HumanMessage(content=f"Topic: {topic}")
    ])
    return {pair.arxiv_query: pair.expanded_query for pair in response.pairs}


# ----------------------------
# ARXIV QUERY BUILDER
# Builds field-targeted queries using only the SHORT keys
# ----------------------------
def build_arxiv_queries(query_dict: dict[str, str], categories: list[str]) -> list[str]:
    """
    For each short arxiv_query key, build 2 ArXiv field-targeted variants:
      - ti+abs phrase search (highest precision)
      - abs AND-joined keyword search (broader recall)
    """
    built = []
    for arxiv_q in query_dict.keys():
        terms = arxiv_q.strip().replace('"', '')

        # Strategy 1: Title + Abstract exact phrase
        built.append(f'ti:"{terms}" OR abs:"{terms}"')

        # Strategy 2: Abstract AND-joined keyword search
        words = terms.split()
        if len(words) > 1:
            abs_query = " AND ".join([f'abs:{w}' for w in words])
            built.append(abs_query)

    return built


# ----------------------------
# XML PARSER
# ----------------------------
def parse_xml_data(xml_data: str) -> list[dict]:
    entries = []
    ns = {
        "atom":   "http://www.w3.org/2005/Atom",
        "arxiv":  "http://arxiv.org/schemas/atom"
    }
    root = ET.fromstring(xml_data)

    for entry in root.findall("atom:entry", ns):
        title   = entry.findtext("atom:title",   namespaces=ns)
        summary = entry.findtext("atom:summary", namespaces=ns)
        if not title or not summary:
            continue

        arxiv_id = entry.findtext("atom:id", namespaces=ns)
        authors  = [
            author.findtext("atom:name", namespaces=ns)
            for author in entry.findall("atom:author", ns)
        ]
        categories = [
            cat.attrib.get("term")
            for cat in entry.findall("atom:category", ns)
        ]

        # ✅ consistent key: "pdf" everywhere
        pdf_link = None
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("type") == "application/pdf":
                pdf_link = link.attrib.get("href")
                break

        published = entry.findtext("atom:published", namespaces=ns)

        entries.append({
            "id":         arxiv_id,
            "title":      title.strip(),
            "summary":    summary.strip(),
            "authors":    authors,
            "categories": categories,
            "pdf":        pdf_link,     # ✅ "pdf" not "pdf_url"
            "published":  published,
        })

    return entries


# ----------------------------
# ARXIV API CALL
# ----------------------------
def search_arxiv_papers(
    query:      str,
    max_results: int = 25,
    sort_by:    str  = "relevance",
    retries:    int  = 3,
) -> list[dict]:
    encoded_query = quote(query)
    url = (
        f"https://export.arxiv.org/api/query"
        f"?search_query={encoded_query}"
        f"&max_results={max_results}"
        f"&sortBy={sort_by}"
        f"&sortOrder=descending"
    )
    print(f"\n  [ArXiv] {query[:80]}...")

    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=45)

            if resp.status_code == 429:
                wait = (2 ** attempt) * 10 + random.uniform(1, 3)
                print(f"    ⚠️  Rate limited. Waiting {wait:.1f}s (retry {attempt+1}/{retries})...")
                time.sleep(wait)
                continue

            if not resp.ok:
                print(f"    ❌ HTTP {resp.status_code}")
                return []

            entries = parse_xml_data(resp.text)
            print(f"    ✅ {len(entries)} papers")
            return entries

        except requests.exceptions.Timeout:
            wait = (2 ** attempt) * 5
            print(f"    ⏱️  Timeout. Waiting {wait}s (retry {attempt+1}/{retries})...")
            time.sleep(wait)
        except requests.exceptions.RequestException as e:
            print(f"    ❌ Request error: {e}")
            return []

    print(f"    ❌ All {retries} retries exhausted.")
    return []


# ----------------------------
# DEDUPLICATION
# ----------------------------
def deduplicate(papers: list[dict]) -> list[dict]:
    seen_ids    = set()
    seen_titles = set()
    unique      = []

    for p in papers:
        norm_title = " ".join(p["title"].lower().split())
        if p["id"] in seen_ids or norm_title in seen_titles:
            continue
        seen_ids.add(p["id"])
        seen_titles.add(norm_title)
        unique.append(p)

    return unique


# ----------------------------
# DOCUMENT CONVERSION
# ----------------------------
def paper_to_docs(papers: list[dict]) -> list[Document]:
    docs = []
    for paper in papers:
        docs.append(
            Document(
                page_content=(
                    f"Title: {paper['title']}\n"
                    f"Abstract:\n{paper['summary']}"
                ).strip(),
                metadata={
                    "title":     paper["title"],
                    "authors":   paper.get("authors", []),
                    "published": paper.get("published"),
                    "pdf":       paper.get("pdf"),       # ✅ matches parse key
                    "arxiv_id":  paper.get("id"),
                },
            )
        )
    return docs


# ----------------------------
# RETRIEVER BUILDERS
# ----------------------------
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def build_vectorstore(docs: list[Document]) -> FAISS:
    return FAISS.from_documents(docs, get_embeddings())

def get_vector_retriever(docs: list[Document], k: int = 50):
    return build_vectorstore(docs).as_retriever(search_kwargs={"k": k})

def get_bm25_retriever(docs: list[Document], k: int = 50) -> BM25Retriever:
    retriever   = BM25Retriever.from_documents(docs)
    retriever.k = k
    return retriever


# ----------------------------
# HYBRID SEARCH (per query pair)
# BM25 ← short arxiv_query  (keyword matching)
# Dense ← expanded_query    (semantic matching)
# Each retriever gets the query format it excels at
# ----------------------------
def hybrid_search(
    arxiv_query:    str,
    expanded_query: str,
    docs:           list[Document],
    k:              int = 50,
) -> list[Document]:
    """
    Split-query hybrid search:
      - BM25 uses the short keyword query  → exact term overlap
      - Dense uses the expanded NL query   → semantic similarity
    Results are union-merged before RRF.
    """
    bm25_results   = get_bm25_retriever(docs, k).invoke(arxiv_query)
    vector_results = get_vector_retriever(docs, k).invoke(expanded_query)

    # Merge: keep insertion order, deduplicate by page_content
    seen  = set()
    merged = []
    for doc in bm25_results + vector_results:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            merged.append(doc)

    return merged


# ----------------------------
# TRUE RRF IMPLEMENTATION
# RRF(d) = Σ  1 / (k + rank_i(d))   — k=60 is the standard constant
# ----------------------------
def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k:            int = 60,
) -> list[Document]:
    """
    Fuses multiple ranked retrieval lists using Reciprocal Rank Fusion.
    A document appearing at rank 1 in multiple lists scores highest.
    Returns documents sorted by descending RRF score.
    """
    scores:  dict[str, float]    = {}
    doc_map: dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc.page_content
            scores[doc_id]  = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            doc_map[doc_id] = doc

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    result = []
    for doc_id, score in sorted_items:
        doc = doc_map[doc_id]
        doc.metadata["rrf_score"] = round(score, 6)
        result.append(doc)

    return result


# ----------------------------
# CROSS-ENCODER RERANKER
# Scores each (query, document) pair jointly — much more accurate than
# bi-encoder cosine similarity for the final top-k selection
# ----------------------------
def rerank_with_cross_encoder(
    query:      str,
    docs:       list[Document],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k:      int = 3,
) -> list[Document]:
    """
    Cross-encoder reranking. Feeds candidate docs through a joint
    (query, passage) model for precise relevance scoring.
    """
    cross_encoder = CrossEncoder(model_name)
    pairs         = [(query, doc.page_content) for doc in docs]
    scores        = cross_encoder.predict(pairs)

    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)

    top_docs = []
    for score, doc in scored[:top_k]:
        doc.metadata["rerank_score"] = round(float(score), 4)
        top_docs.append(doc)

    return top_docs


# ----------------------------
# FULL PIPELINE
# ----------------------------
def search_paper(topic: str, top_k: int = 3) -> list[Document]:
    """
    Full hybrid search pipeline:

    1.  Generate 5 query pairs via LLM
          key   = short ArXiv keyword query  (→ BM25 + ArXiv API)
          value = expanded NL query          (→ dense retriever)

    2.  Build ArXiv field-targeted query variants from short keys
    3.  Fetch papers from ArXiv API
    4.  Deduplicate across all fetched results
    5.  Convert to LangChain Documents
    6.  Hybrid search per pair:
          BM25(short_key) ∪ Dense(expanded_value) → per-pair ranked list
    7.  RRF fusion across all 5 ranked lists
    8.  Cross-encoder reranking → final top_k papers
    """

    print(f"\n{'='*60}")
    print(f"  Searching ArXiv for: {topic}")
    print(f"{'='*60}")

    # ── Step 1: Generate query pairs ──────────────────────────────
    print("\n[1] Generating query pairs (short + expanded)...")
    query_dict = queries_generator(topic)   # { arxiv_query: expanded_query }

    print(f"\n  {'─'*50}")
    for arxiv_q, expanded_q in query_dict.items():
        print(f"  ArXiv  : {arxiv_q}")
        print(f"  Expand : {expanded_q[:100].strip()}...")
        print(f"  {'─'*50}")

    # ── Step 2: Detect categories + build API queries ─────────────
    categories   = detect_categories(topic)
    print(f"\n  Detected categories: {categories or 'None (broad search)'}")

    arxiv_queries = build_arxiv_queries(query_dict, categories)
    print(f"  Built {len(arxiv_queries)} ArXiv query variants")

    # ── Step 3: Fetch from ArXiv ──────────────────────────────────
    print("\n[2] Fetching from ArXiv...")
    all_papers: list[dict] = []

    for i, query in enumerate(arxiv_queries):
        papers = search_arxiv_papers(query, max_results=25, sort_by="relevance")
        all_papers.extend(papers)
        if i < len(arxiv_queries) - 1:
            time.sleep(3)   # respect ArXiv rate limit

    print(f"\n  Total raw papers fetched : {len(all_papers)}")

    # ── Step 4: Deduplicate ───────────────────────────────────────
    unique_papers = deduplicate(all_papers)
    print(f"  After deduplication      : {len(unique_papers)} unique papers")

    if not unique_papers:
        print("  ❌ No papers found.")
        return []

    # ── Step 5: Convert to Documents ─────────────────────────────
    docs = paper_to_docs(unique_papers)

    # ── Step 6: Hybrid search per query pair ─────────────────────
    print("\n[3] Running split-query hybrid search per pair...")
    ranked_lists: list[list[Document]] = []

    for arxiv_q, expanded_q in query_dict.items():
        ranked = hybrid_search(arxiv_q, expanded_q, docs, k=50)
        ranked_lists.append(ranked)
        print(f"  '{arxiv_q[:45]}' → {len(ranked)} docs")

    # ── Step 7: RRF fusion ────────────────────────────────────────
    print("\n[4] Applying Reciprocal Rank Fusion (k=60)...")
    fused_docs = reciprocal_rank_fusion(ranked_lists)
    print(f"  Fused pool size: {len(fused_docs)} unique docs")

    # ── Step 8: Cross-encoder reranking ──────────────────────────
    print(f"\n[5] Cross-encoder reranking → top {top_k}...")
    candidates = fused_docs[:min(30, len(fused_docs))]   # feed top-30 to CE
    top_docs   = rerank_with_cross_encoder(topic, candidates, top_k=top_k)

    print(f"\n✅ Done. Returning top {top_k} papers.\n")
    return top_docs


# ----------------------------
# DISPLAY HELPER
# ----------------------------
def display_results(docs: list[Document]):
    print(f"\n{'='*60}")
    print(f"  TOP {len(docs)} PAPERS")
    print(f"{'='*60}\n")

    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        authors = m.get("authors", [])
        author_str = ", ".join(authors[:3]) + ("..." if len(authors) > 3 else "")

        print(f"[{i}] {m.get('title', 'N/A')}")
        print(f"    Rerank Score : {m.get('rerank_score', 'N/A')}")
        print(f"    RRF Score    : {m.get('rrf_score',    'N/A')}")
        print(f"    Authors      : {author_str}")
        print(f"    Published    : {str(m.get('published', 'N/A'))[:10]}")
        print(f"    PDF          : {m.get('pdf', 'N/A')}")
        print(f"    Abstract     : {doc.page_content[doc.page_content.find('Abstract:')+9:].strip()[:200]}...")
        print()


# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    top_papers = search_paper("LLM optimization techniques", top_k=3)
    display_results(top_papers)