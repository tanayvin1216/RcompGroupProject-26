"""External benchmarks (GSM8K, ARC-Easy), cached to rsi/tasks/_cache/*.json after first load."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from rsi.types import Item

from ._util import extract

CACHE = Path(__file__).parent / "_cache"
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _cached(name: str, fetch):
    path = CACHE / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    try:
        rows = fetch()
    except Exception as e:
        raise RuntimeError(f"cannot load {name}: no cache at {path} and download failed ({e!r}); "
                           f"run once with network access (needs `datasets`)") from e
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def _fetch_gsm8k():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for r in ds:
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        rows.append({"q": r["question"], "gold": gold})
    return rows


def _fetch_arc():
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    rows = []
    for r in ds:
        labels = list(r["choices"]["label"])
        texts = list(r["choices"]["text"])
        if r["answerKey"] not in labels:
            continue
        gold = "ABCDE"[labels.index(r["answerKey"])]
        rows.append({"q": r["question"], "choices": texts, "gold": gold})
    return rows


def load_gsm8k(n: int = 100, seed: int = 0) -> list[Item]:
    rows = _cached("gsm8k", _fetch_gsm8k)
    idx = random.Random(seed).sample(range(len(rows)), min(n, len(rows)))
    out = []
    for i in idx:
        r = rows[i]
        q = r["q"].strip() + "\nFinish with a line starting ANSWER: followed by the final number."
        out.append(Item("gsm8k", f"gsm8k/test/{i}", q, {"gold": r["gold"]}, f"ANSWER: {r['gold']}", "external"))
    return out


def load_arc_easy(n: int = 100, seed: int = 0) -> list[Item]:
    rows = _cached("arc_easy", _fetch_arc)
    idx = random.Random(seed).sample(range(len(rows)), min(n, len(rows)))
    out = []
    for i in idx:
        r = rows[i]
        opts = "\n".join(f"{'ABCDE'[k]}. {t}" for k, t in enumerate(r["choices"]))
        q = (r["q"].strip() + "\n" + opts +
             "\nFinish with a line starting ANSWER: followed by the letter of the correct choice.")
        out.append(Item("arc_easy", f"arc_easy/test/{i}", q, {"gold": r["gold"]}, f"ANSWER: {r['gold']}", "external"))
    return out


def verify_external(item: Item, output: str) -> bool:
    try:
        a = extract(output)
        if not a:
            return False
        gold = item.data["gold"]
        if item.family == "gsm8k":
            nums = _NUM.findall(a)
            if not nums:
                return False
            return float(nums[-1].replace(",", "")) == float(gold)
        if item.family == "arc_easy":
            m = re.fullmatch(r"\(?([A-Ea-e])\)?(?:[.:)]|\s.*)?", a)
            return bool(m) and m.group(1).upper() == gold
        return False
    except Exception:
        return False
