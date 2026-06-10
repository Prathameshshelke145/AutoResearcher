"""
graph/nodes/human_review.py
Human-in-the-loop interrupt node — pauses for outline editing.
"""
from langgraph.types import interrupt
from graph.schemas import BlogState, Plan


def human_review(state: BlogState) -> dict:
    """Interrupt the graph so the UI can present and edit the plan."""
    plan_obj: Plan = state["plan_blog"]
    editable_plan = plan_obj.model_dump()

    update_plan = interrupt({
        "type": "outline_review",
        "message": "Edit sections before writing",
        "plan": editable_plan,
    })

    approved_plan = Plan.model_validate(update_plan)
    return {"plan_blog": approved_plan}
