"""Prompt templates and chat-message construction."""
from __future__ import annotations

from rsi.types import Item, Procedure

_END = "End with a final line of the form 'ANSWER: <answer>'."

TEMPLATES: dict[str, str] = {
    "plain": "You solve puzzles. " + _END,
    "steps": "You solve puzzles. Think in at most 3 short steps, then give the answer. " + _END,
    "careful": (
        "You solve puzzles carefully. Re-read the question wording first and note exactly what is asked. "
        "Work briefly, then check your answer against every constraint in the question before giving it. " + _END
    ),
    "terse": "You solve puzzles. Give only the answer, no reasoning. " + _END,
    "tooluser": "You solve puzzles. Use a tool whenever one applies, wait for its result, then give the answer. " + _END,
}


def build_messages(procedure: Procedure, toolkit, item: Item, shots: list[tuple[Item, str]]) -> list[dict]:
    system = TEMPLATES[procedure.template]
    doc = toolkit.describe()
    if doc:
        system += "\n\n" + doc
    msgs = [{"role": "system", "content": system}]
    for shot_item, text in shots[: procedure.n_shots]:
        msgs.append({"role": "user", "content": shot_item.question})
        msgs.append({"role": "assistant", "content": text})
    msgs.append({"role": "user", "content": item.question})
    return msgs


def worked_example(item: Item, family, toolkit, use_tool: bool) -> str:
    if use_tool:
        plan = family.tool_plan(item)
        if plan is not None and plan[0] in toolkit.enabled:
            kind, arg = plan
            call = toolkit.find_call(toolkit.render_call(kind, arg))
            result = toolkit.execute(call, item, family) if call else "error: bad call"
            last = item.solution.strip().splitlines()[-1]
            return toolkit.render_call(kind, arg) + "\n" + toolkit.render_result(result) + last
    return item.solution
