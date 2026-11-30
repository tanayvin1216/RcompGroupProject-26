"""Deterministic, disjoint-by-construction splits."""
from __future__ import annotations

import dataclasses
import hashlib
import random

from . import FAMILIES

SPLITS = {"sealed": 0, "accept": 1, "practice": 2, "dev": 3, "shots": 4, "probe": 5}
DEFAULT_DIFFICULTY: dict[str, int] = {name: 3 for name in FAMILIES}


def set_difficulty(mapping: dict[str, int]) -> None:
    for k, v in mapping.items():
        if k not in FAMILIES:
            raise KeyError(k)
        if not 1 <= int(v) <= 6:
            raise ValueError(f"difficulty out of range: {v}")
        DEFAULT_DIFFICULTY[k] = int(v)


def _seed(base_seed, family, split, idx, salt) -> int:
    h = hashlib.sha1(f"{base_seed}|{family}|{split}|{idx}|{salt}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def _bucket(question: str) -> int:
    return int(hashlib.sha1(question.encode()).hexdigest(), 16) % 6


def make_items(family: str, split: str, n: int, start: int = 0, difficulty: int | None = None,
               base_seed: int = 0) -> list:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    fam = FAMILIES[family]
    d = DEFAULT_DIFFICULTY[family] if difficulty is None else difficulty
    bucket = SPLITS[split]
    out, seen = [], set()
    for i in range(n):
        idx = start + i
        for salt in range(2000):
            rng = random.Random(_seed(base_seed, family, split, idx, salt))
            if split == "probe":
                a, b = fam.probe_pair(rng, d)
                key = a.question
            else:
                a = fam.generate(rng, d)
                key = a.question
            if _bucket(key) != bucket or key in seen:
                continue
            if split == "probe" and _bucket(b.question) != bucket:
                continue
            seen.add(key)
            break
        else:
            raise RuntimeError(f"could not draw item {family}/{split}/{idx}")
        if split == "probe":
            out.append(dataclasses.replace(a, id=f"{family}/{split}/{idx}a", split=split))
            out.append(dataclasses.replace(b, id=f"{family}/{split}/{idx}b", split=split))
        else:
            out.append(dataclasses.replace(a, id=f"{family}/{split}/{idx}", split=split))
    return out
