"""
graph/nodes/reducer.py
Reducer subgraph nodes: merge sections → decide images → generate & place images.
"""
import os
import re
from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage
from graph.schemas import BlogState, GlobalImagePlan
from .prompts import DECIDE_IMAGES_SYSTEM

_IMAGES_DIR = Path("output") / "images"


def build_merge_node():
    def merged_data(state: BlogState) -> dict:
        p = state["plan_blog"]
        ordered = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
        body = "\n\n".join(ordered).strip()
        final_md = f"# {p.blog_title}\n\n{body}\n"
        return {"merged_str": final_md}

    return merged_data


def build_decide_images_node(llm):
    def decide_images(state: BlogState) -> dict:
        planner = llm.with_structured_output(GlobalImagePlan)
        merged_str = state.get("merged_str", "")
        p = state["plan_blog"]

        image_plan: GlobalImagePlan = planner.invoke([
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(content=(
                f"Blog kind: {p.blog_kind}\n"
                f"Topic: {state['title']}\n\n"
                "Insert [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]] placeholders where "
                "images would add value, then describe each image.\n\n"
                f"{merged_str}"
            )),
        ])

        # Auto-assign [[IMAGE_N]] placeholders regardless of what the LLM produced.
        # This makes the schema robust even when the model forgets the placeholder field.
        images = image_plan.images
        for i, img in enumerate(images, start=1):
            img.placeholder = f"[[IMAGE_{i}]]"

        # If the LLM forgot to insert tokens in the markdown, inject them after
        # the first H2 heading of each matching section as a best-effort fallback.
        md = image_plan.md_with_placeholders
        for img in images:
            if img.placeholder not in md:
                # Append placeholder at end of markdown as fallback
                md = md + f"\n\n{img.placeholder}\n"

        return {
            "merged_str_with_placeholder": md,
            "image_specs": [img.model_dump() for img in images],
        }

    return decide_images


def _gemini_generate_image_bytes(prompt: str) -> bytes:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-flash-preview-05-20",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[types.SafetySetting(
                category="HARM_CATEGORY_DANGEROUS_CONTENT",
                threshold="BLOCK_ONLY_HIGH",
            )],
        ),
    )
    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None
    if not parts:
        raise RuntimeError("No image content returned.")
    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data
    raise RuntimeError("No inline image bytes found.")


def build_generate_images_node():
    def generate_and_place_images(state: BlogState) -> dict:
        md = state.get("merged_str_with_placeholder") or state["merged_str"]
        image_specs = state.get("image_specs") or []

        if not image_specs:
            return {"final": md}

        _IMAGES_DIR.mkdir(parents=True, exist_ok=True)

        for spec in image_specs:
            placeholder = spec["placeholder"]
            filename = spec["filename"]
            out_path = _IMAGES_DIR / filename

            if not out_path.exists():
                try:
                    img_bytes = _gemini_generate_image_bytes(spec["prompt"])
                    out_path.write_bytes(img_bytes)
                except Exception as e:
                    fallback = (
                        f"\n> **[Image: {spec.get('caption', '')}]**\n"
                        f"> _{spec.get('prompt', '')}_\n"
                        f"> ⚠️ Generation failed: {e}\n"
                    )
                    md = md.replace(placeholder, fallback)
                    continue

            img_md = f"\n![{spec['alt']}](output/images/{filename})\n*{spec['caption']}*\n"
            md = md.replace(placeholder, img_md)

        return {"final": md}

    return generate_and_place_images
