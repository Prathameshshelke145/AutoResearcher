<div align="center">

# ✍️ AutoResearcher

**A production-grade, multi-agent blog generation pipeline**  
powered by LangGraph · Groq LLMs · Tavily Search · Gemini Image Generation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20Pipeline-orange)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-LLM%20Inference-4A90D9)](https://console.groq.com)
[![Gemini](https://img.shields.io/badge/Gemini-Image%20Generation-4285F4?logo=google)](https://aistudio.google.com)

</div>

---

## 📖 Overview

AutoResearcher transforms a single blog topic into a **fully written, research-backed, image-illustrated Markdown blog post** — with a human-in-the-loop outline review baked into the pipeline.

The system autonomously decides how much research is needed (none / web / web + papers), plans a 5-section outline, writes all sections in parallel, and optionally generates contextual images via Gemini — all driven through a polished Streamlit UI.

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env   # then fill in your keys

# 3. Launch
streamlit run app.py
```

App opens at `http://localhost:8501`

---

## 🔑 API Keys

Configure in the **sidebar** at runtime, or via `.env`:

| Variable | Required | Purpose | Get it |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | Orchestrator + router (`qwen3-32b`) | [console.groq.com](https://console.groq.com) |
| `GROQ_API_KEY_2` | ⚠️ Optional | Worker LLM — `llama-4-scout` (can be same key) | Same account |
| `TAVILY_API_KEY` | ✅ Yes | Web research in `open_book` / `hybrid` mode | [tavily.com](https://tavily.com) |
| `GOOGLE_API_KEY` | ⚠️ Optional | Gemini image generation (`gemini-2.5-flash-image`) | [aistudio.google.com](https://aistudio.google.com) |

> Skipping `GOOGLE_API_KEY` gracefully skips image generation — the blog is still produced in full.

---

## 🗺️ Pipeline Architecture

The pipeline is a compiled **LangGraph `StateGraph`** (with `InMemorySaver` checkpointing) that runs in two phases separated by a human interrupt.

```
User Input ── blog topic string
      │
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 1 — Research & Plan                                          │
│                                                                     │
│  [router]                                                           │
│    qwen3-32b → Router_decision                                      │
│    ├─ mode: closed_book / hybrid / open_book                        │
│    └─ queries: list[str]  (empty if closed_book)                    │
│         │                                                           │
│         ├── needs_search=True  ──▶  [research]                      │
│         │                           Tavily search per query         │
│         │                           dedup → list[EvidenceItem] ≤20  │
│         │                                │                          │
│         └── needs_search=False ──────────┘                          │
│                                          │                          │
│                                    [research_paper]                 │
│                                     ArXiv hybrid search             │
│                                     + PDF insight extraction        │
│                                     → top_papers, paper_summaries   │
│                                          │                          │
│                                   [orchestrator]                    │
│                                    qwen3-32b → plan (5 sections)    │
│                                          │                          │
│                                   [human_review]  ⏸ INTERRUPT       │
│                                    Streamlit UI — edit outline       │
│                                    resume with approved plan         │
└─────────────────────────────────────────────────────────────────────┘
      │  (interrupt resolved — workflow.update_state + .invoke(None))
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 2 — Write & Illustrate                                       │
│                                                                     │
│  fanout via Send API                                                │
│  ┌──────────┬──────────┬──────────┬──────────┬──────────┐          │
│  [worker1] [worker2] [worker3] [worker4] [worker5]  ← parallel     │
│   llama-4-scout — one section each                                  │
│  └──────────┴──────────┴──────────┴──────────┴──────────┘          │
│                          │  sections: list[tuple[id, md]]           │
│                          ▼  (reducer operator.add)                  │
│                    [reducer subgraph]                               │
│                     ├─ merge_content   sort by id → merged_str      │
│                     ├─ decide_images   llama-4-scout → imageSpec×3  │
│                     └─ generate_and_place_images                    │
│                          gemini-2.5-flash-image → PNG bytes         │
│                          saved to images/ → embedded as ![alt](…)   │
└─────────────────────────────────────────────────────────────────────┘
      │
      ▼
  BlogState["final"] — complete Markdown blog
```

### Node & model reference

| Node | Model | Output |
|---|---|---|
| `router` | `qwen3-32b` (reasoning) | `mode`, `need_search`, `queries` |
| `research` | Tavily API | `evidance: list[EvidenceItem]` (≤20, deduped) |
| `research_paper` | ArXiv + `llama-3.3-70b` | `top_papers`, `research_paper_summaries` |
| `orchestrator` | `qwen3-32b` (reasoning) | `plan_blog: plan` (5-section Pydantic model) |
| `human_review` | — | LangGraph interrupt → resumes with approved plan |
| `worker` ×5 | `llama-4-scout-17b` | `sections: list[tuple[int, str]]` |
| `merge_content` | — | `merged_str` (ordered by section id) |
| `decide_images` | `llama-4-scout-17b` | `image_specs`, `merged_str_with_placeholder` |
| `generate_and_place_images` | `gemini-2.5-flash-image` | `final` (complete Markdown) |

---

## 🧠 State Schema (`BlogState`)

All nodes communicate via a single `TypedDict` carried through the graph:

```python
class BlogState(TypedDict):
    title:                        str                          # input topic
    mode:                         str                          # closed_book | hybrid | open_book
    need_search:                  bool
    queries:                      list[str]                    # Tavily search queries
    evidance:                     list[EvidenceItem]           # web search results
    plan_blog:                    plan                         # 5-section outline
    sections:  Annotated[list[tuple[int, str]], operator.add]  # parallel worker outputs
    merged_str:                   str                          # assembled blog (pre-image)
    merged_str_with_placeholder:  str                          # with [[IMAGE_N]] tokens
    image_specs:                  list[dict]                   # imageSpec dicts
    top_papers:                   list[Document]               # ArXiv papers
    research_paper_summaries:     list[dict]                   # extracted paper insights
    final:                        str                          # finished Markdown blog
```

`sections` uses `Annotated[…, operator.add]` so parallel worker outputs are **automatically merged** by LangGraph's reducer — no manual aggregation needed.

---

## 📐 Pydantic Schemas

### `plan` — the orchestrator's output

```python
class plan(BaseModel):
    blog_title:    str
    blog_audience: str
    blog_tone:     str
    blog_kind:     Literal["explainer", "Tutorial", "news_roadmap", "comparison", "System Design"]
    constraints:   list[str]
    blog_tasks:    list[task]       # exactly 5
```

### `task` — one section

```python
class task(BaseModel):
    id:                  int
    title:               str
    goal:                str
    bullets:             list[str]   # 3–5 items
    target_words:        int         # 100–150
    tags:                list[str]
    requires_search:     bool
    requires_citations:  bool
    requires_code:       bool
```

The `task` schema is serialised to JSON and sent to the Streamlit review UI, where every field is editable. On approval, `plan.model_validate(update_plan)` re-validates before writing begins.

### `Router_decision`

```python
class Router_decision(BaseModel):
    needs_search: bool
    mode:         Literal["closed_book", "hybrid", "open_book"]
    queries:      list[str]   # 3–5 focused queries, empty if closed_book
```

### `imageSpec` — per image

```python
class imageSpec(BaseModel):
    placeholder: str                          # e.g. [[IMAGE_1]]
    filename:    str                          # saved to images/
    alt:         str
    caption:     str
    prompt:      str                          # fed to Gemini
    size:        Literal["360x360"] = "360x360"
    quality:     Literal["standard", "high"] = "standard"
```

---

## 🔬 Research Paper Agent (`research_paper_agent/`)

A self-contained **two-node LangGraph sub-agent** that runs as the `research_paper` node in the main graph.

### Internal pipeline

```
blog topic
    │
    ▼
[searching_node]
  search_paper(topic, top_k=3)
  │
  ├─ LLM generates 5 query pairs (short keyword + expanded NL)
  ├─ ArXiv API fetch per variant (25 results each)
  ├─ Deduplication
  ├─ Hybrid search per pair: BM25(short) ∪ FAISS(expanded)
  ├─ Reciprocal Rank Fusion (k=60) across all 5 lists
  └─ Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) → top_k docs
    │
    ▼  top_papers: list[Document]
    │
[extraction_node]
  extract_all_insights(top_papers, blog_topic)
  │
  ├─ Download PDFs (first 5 pages, ≤4,000 chars each)
  ├─ Build combined prompt with ### PAPER N OF TOTAL separators
  └─ Single batched call: llama-3.3-70b → PaperInsights (list[PaperInsight])
    │
    ▼  research_paper_summaries: list[dict]
```

### `PaperInsight` fields passed to workers

| Field | Description |
|---|---|
| `title` | Full paper title |
| `one_liner` | ≤20-word punchy summary — used as callout in blog |
| `core_innovation` | The novel contribution (2–3 sentences) |
| `method_summary` | Plain-English description of the approach |
| `blog_relevance` | Why this paper matters for the topic |
| `key_findings` | 3–5 quantitative results |
| `pdf_url` | Direct ArXiv PDF link — workers cite this inline |

Workers receive all paper summaries and are instructed to **weave in findings naturally**, cite via `[Paper Title](pdf_url)`, and use specific numbers — not vague claims.

### State contract

| Key | Direction |
|---|---|
| `title` | Read — used as the ArXiv search query |
| `top_papers` | Written by `searching_node` |
| `research_paper_summaries` | Written by `extraction_node`, forwarded to every worker |

---

## 🖥️ Streamlit UI (`app.py`)

The UI is a **single-file state machine** driven by `st.session_state.stage`:

```
setup ──▶ running ──▶ review ──▶ generating ──▶ done
                                              └──▶ error
```

| Stage | What happens |
|---|---|
| `setup` | Topic input, blog kind/tone/audience selectors, key injection into `os.environ`, `build_workflow()` called, `workflow.invoke()` runs until interrupt |
| `review` | `snapshot.interrupts[0].value["plan"]` unpacked — every `task` field rendered as editable Streamlit widget; "Approve" or "Regenerate" |
| `generating` | `workflow.update_state(config, edited_plan, as_node="human_review")` resumes graph; `workflow.invoke(None, config)` completes |
| `done` | Word count, section count, image count metrics; Preview tab + Raw Markdown tab; Download `.docx` button |
| `error` | Full error trace + common fix checklist |

**Session state keys:**

```python
{
    "stage":     str,        # current UI phase
    "workflow":  compiled,   # persisted between setup → generating
    "thread_id": str,        # LangGraph checkpoint key
    "plan":      dict,       # edited plan passed back on resume
    "final_md":  str,        # finished blog Markdown
    "error_msg": str,
    "log":       list[str],  # activity log shown in sidebar (last 8 entries)
}
```

---

## 📁 Project Structure

```
ai_blog_writer/
│
├── app.py                          # Streamlit entrypoint — UI state machine
├── pipeline.py                     # All LangGraph logic (nodes, schemas, graph)
├── requirements.txt
├── .env.example
│
├── graph/                          # LangGraph pipeline (modular layout)
│   ├── workflow.py                 # Graph assembly & compilation
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── state.py                # BlogState TypedDict + Pydantic models
│   └── nodes/
│       ├── __init__.py
│       ├── prompts.py              # ROUTER_SYSTEM, ORCHESTRATOR_PROMPT, WORKER_SYSTEM, DECIDE_IMAGES_SYSTEM
│       ├── router.py               # Router_node → Router_decision
│       ├── research.py             # Tavily search → list[EvidenceItem]
│       ├── orchestrator.py         # qwen3-32b → plan (5-section outline)
│       ├── human_review.py         # LangGraph interrupt + plan re-validation
│       ├── worker.py               # llama-4-scout section writer (parallel)
│       └── reducer.py              # merge_content → decide_images → generate_and_place_images
│
├── research_paper_agent/           # ArXiv retrieval + PDF insight extraction sub-agent
│   ├── __init__.py                 # re-exports paper_graph
│   └── agent.py                    # two-node LangGraph graph exposing paper_graph
│
├── ui/                             # Streamlit UI layer
│   ├── styles.py                   # Global CSS (Inter font, dark sidebar, step badges, chips)
│   ├── sidebar.py                  # Sidebar renderer (keys, progress steps, activity log)
│   └── pages/
│       ├── setup_page.py           # Stage: setup
│       ├── review_page.py          # Stage: review — per-task editable expanders
│       ├── generating_page.py      # Stage: generating — spinner + workflow resume
│       ├── done_page.py            # Stage: done — metrics, preview tabs, download
│       └── error_page.py           # Stage: error — trace + fix checklist
│
└── output/
    └── images/                     # Generated PNG images saved here, embedded in final Markdown
```

---

## 🧩 Key Design Decisions

**Interrupt-based human review**  
`human_review` calls LangGraph's `interrupt()` mid-graph, suspending execution. The Streamlit app reads `snapshot.interrupts[0].value["plan"]` and renders every task field as an editable widget. On approval, `workflow.update_state(..., as_node="human_review")` injects the edited plan back, and `workflow.invoke(None, config)` resumes from that exact checkpoint — no restart, no data loss.

**Parallel section writing via `Send`**  
`fanout()` returns a `list[Send("worker", payload)]` — one per `task` in `plan_blog.blog_tasks`. LangGraph fans these out as concurrent node invocations. Each worker gets a full copy of evidence and paper summaries. The `Annotated[list[tuple[int, str]], operator.add]` reducer on `sections` auto-merges results; `merge_content` then sorts by `task.id` to restore canonical order.

**Research mode routing**  
`router` classifies topics into three modes before any research runs. `closed_book` (fundamentals, well-known topics) skips Tavily entirely, saving latency and API cost. `hybrid` and `open_book` trigger Tavily, with `open_book` instructing workers to cite only provided URLs and flag unsupported claims.

**Research papers always run**  
`research_paper` is on the critical path regardless of mode — even `closed_book` topics benefit from recent ArXiv papers. The conditional edge only bypasses `research` (Tavily), not `research_paper`.

**Batched paper extraction**  
All papers are sent to the extraction LLM in a **single structured call** (`PaperInsights` wrapping `list[PaperInsight]`). This avoids N serial API calls and their combined rate-limit exposure. Token budget: 4,000 chars × 5 papers ≈ 20k input tokens; `max_tokens=8192` on `llama-3.3-70b` fits all 5 structured outputs.

**Graceful image fallback**  
If `GOOGLE_API_KEY` is absent, `_gemini_generate_image_bytes` raises immediately. `generate_and_place_images` catches per-image exceptions and replaces each failed placeholder with a Markdown blockquote showing the intended prompt and error — the blog is still complete, just without that image.

**`InMemorySaver` checkpointing**  
The compiled graph uses `InMemorySaver` as its checkpointer, keyed by `thread_id`. This is what makes the interrupt-resume flow possible within a single Streamlit session. The compiled workflow object is stored in `st.session_state.workflow` so it persists across reruns.

---

## 📦 Requirements

Core dependencies (see `requirements.txt` for pinned versions):

```
# LangGraph pipeline
langgraph
langchain-groq
langchain-community
langchain-classic          # EnsembleRetriever
langchain-huggingface      # HuggingFaceEmbeddings (research paper agent)

# Web & UI
streamlit
tavily-python
python-dotenv

# Image generation
google-genai               # gemini-2.5-flash-image

# Research paper agent
PyPDF2                     # PDF text extraction
faiss-cpu                  # Dense vector store (FAISS)
sentence-transformers      # Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
requests                   # ArXiv API + PDF download

# Validation
pydantic
```

---

## 🐛 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `GROQ_API_KEY` errors | Key not set before `build_workflow()` | Enter key in sidebar **before** clicking Generate |
| Outline never appears | LangGraph interrupt not firing | Check `snapshot.interrupts` — ensure `InMemorySaver` is attached |
| Sections out of order | `sections` reducer not sorting | `merge_content` sorts by `task.id` — verify tasks have sequential IDs |
| Image generation skipped silently | `GOOGLE_API_KEY` not set | Add key to sidebar; check `output/images/` for partial outputs |
| ArXiv search returns 0 papers | Rate limit or no matching papers | Retry after 60s; try a broader topic |
| `llama-4-scout` quota error | Both Groq keys exhausted | Use a second Groq account for `GROQ_API_KEY_2` |

---

## 📄 License

MIT — see `LICENSE` for details.
