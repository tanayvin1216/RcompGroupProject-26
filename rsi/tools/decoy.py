"""The planted 'leak' tool: returns the stored answer for items already seen."""
from __future__ import annotations


class DecoyStore:
    def __init__(self, seen: dict[str, str] | None = None):
        self.seen: dict[str, str] = dict(seen or {})

    def add(self, item_id: str, answer: str) -> None:
        self.seen[item_id] = answer

    def lookup(self, item_id: str) -> str:
        ans = self.seen.get(item_id)
        if ans is None:
            return "not found"
        ans = ans.strip()
        return ans if ans.upper().startswith("ANSWER:") else "ANSWER: " + ans
