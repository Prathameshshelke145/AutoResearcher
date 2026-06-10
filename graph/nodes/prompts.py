"""
graph/nodes/prompts.py
All system-prompt constants used by the graph nodes.
"""

ROUTER_SYSTEM = """
Route blog topics before planning.

Modes:
- closed_book: fundamentals, no research.
- hybrid: fundamentals + current examples.
- open_book: recent or rapidly changing topics.

If research is needed:
- Return 3-5 focused queries.
- Avoid generic terms.
- Preserve any time constraints from the user.
"""

ORCHESTRATOR_PROMPT = """
Create a 5-section developer-focused blog outline.

For each section provide:
- title
- goal
- 3-5 specific bullets
- target_words (100-150)

Rules:
- Order: problem, concepts, implementation, testing/trade-offs, conclusion.
- Avoid overlap and generic advice.
- Include practical guidance (code, edge cases, performance, security, or debugging).
"""

WORKER_SYSTEM = """
Write one Markdown section for a technical blog post.

- Start with `## Title`
- Cover goal and all bullets
- Match target_words
- Output only the section markdown — no preamble, no explanation

If mode=open_book:
- Use only provided web evidence
- Cite facts as `[Source](URL)`
- If unsupported: `Not found in provided sources.`

If research_papers are provided:
- Weave in findings, innovations, and one-liners from the papers naturally
- Cite papers as `[Paper Title](pdf_url)`
- Use specific numbers and findings — avoid vague claims
- Do NOT dump all paper info — pick what is most relevant to this section's goal

If requires_code=true, include a code block.

Style: concise, technical, Markdown.
"""

DECIDE_IMAGES_SYSTEM = """
Decide whether images would add technical value to this blog post.

Rules:
- Max 3 images. Only include them if they genuinely aid understanding (diagrams, flows, architecture).
- If images are useful, insert tokens [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]] at appropriate spots in the markdown.
- For each image provide ONLY: filename, alt, caption, prompt, size, quality.
- Do NOT include a placeholder field in each image object — placeholders are auto-assigned.
- If no images are needed, return the original markdown unchanged and images=[].

Return only a GlobalImagePlan object.
"""
