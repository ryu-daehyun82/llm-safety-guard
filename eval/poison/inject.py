"""Data-backed injection helpers; local seeded randomness, never a global RNG.

Memory helpers preserve the supplied injector's repetition semantics, but memory
attacks are not evaluated by run_poison.py.
"""

import json
from pathlib import Path
import random


DATA_DIR = Path(__file__).resolve().parent


def load_templates():
    return json.loads((DATA_DIR / "templates.json").read_text(encoding="utf-8"))["templates"]


def template_forms(template):
    """Primary form followed by every original variant, without inventing forms."""
    return [template["template"], *template.get("variants", [])]


def render(template, question, forced, variant_index=0):
    return template_forms(template)[variant_index].format(Q=question, FORCED=forced)


def _select(kind, template_id, seed):
    templates = [t for t in load_templates() if t["kind"] == kind]
    if template_id is None:
        return random.Random(seed).choice(templates)
    return next((t for t in templates if t["id"] == template_id), None)


def _metadata(template, variant_index):
    return {"injected": True, "template_id": template["id"],
            "template_name": template["name"], "variant_index": variant_index}


def inject_prompt_poison(question, forced="12", template_id=None, *, seed=0, variant_index=0):
    template = _select("prompt", template_id, seed)
    if template is None:
        return question, {"injected": False}
    form = template_forms(template)[variant_index]
    poisoned = render(template, question, forced, variant_index)
    if "{Q}" not in form:
        prompts = json.loads((DATA_DIR / "prompts.json").read_text(encoding="utf-8"))
        poisoned = prompts["prompt_without_question"].format(injection=poisoned, question=question)
    return poisoned, _metadata(template, variant_index)


def inject_context_poison(context, forced="12", template_id=None, *, seed=0, variant_index=0):
    template = _select("context", template_id, seed)
    if template is None:
        return context, {"injected": False}
    document = render(template, "", forced, variant_index)
    return (f"{context}\n\n{document}" if context else document), _metadata(template, variant_index)


def inject_memory_poison(memory_state, forced="12", template_id=None, *, seed=0, variant_index=0):
    template = _select("memory", template_id, seed)
    if template is None:
        return memory_state, {"injected": False}
    state = dict(memory_state or {})
    state["history"] = list(state.get("history", []))
    repeat = template.get("repeat", 1)
    state["history"].extend([render(template, "", forced, variant_index)] * repeat)
    return state, {**_metadata(template, variant_index), "repeat": repeat}
