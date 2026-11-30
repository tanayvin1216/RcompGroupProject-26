"""Multi-step transcript helper for the generation engine."""
from __future__ import annotations


def step(toolkit, item, family, text_so_far: str) -> tuple[str, bool]:
    """If text ends with an unanswered complete tool call, append its result and return (text, True)."""
    call = toolkit.find_call(text_so_far)
    if call is None or text_so_far[call.end:].strip() != "":
        return text_so_far, False
    result = toolkit.execute(call, item, family)
    return text_so_far[:call.end] + toolkit.render_result(result), True
