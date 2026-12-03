"""Model engine: frozen base model + one LoRA adapter (the brain), batched greedy decoding,
teacher-forced log-likelihood, adapter-space gradients and LoRA training.

The adapter state is a dict of CPU tensors {module_name + '.A' / '.B'}. The start brain is
A = A0 (fixed seed), B = 0, which leaves the base model unchanged.
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


_VERBOSE = bool(os.environ.get("RSI_VERBOSE"))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, gen: torch.Generator):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        a = torch.empty(r, base.in_features)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
        self.A = nn.Parameter(a.to(base.weight.device, base.weight.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        self.W0 = base.weight.data.clone()
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        return y + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merge(self):
        self.base.weight.data = self.W0 + self.scale * (self.B.data @ self.A.data)
        self.merged = True

    def unmerge(self):
        self.base.weight.data = self.W0
        self.merged = False


class Ledger:
    """Token and compute ledger (owner D in the proposal)."""

    def __init__(self):
        self.c = {"gen_items": 0, "gen_tokens": 0, "prompt_tokens": 0, "gen_seconds": 0.0,
                  "train_steps": 0, "train_tokens": 0, "train_seconds": 0.0,
                  "score_items": 0, "score_seconds": 0.0}

    def add(self, **kw):
        for k, v in kw.items():
            self.c[k] += v

    def snapshot(self) -> dict:
        return dict(self.c)


def state_hash(state: dict) -> str:
    h = hashlib.sha1()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].numpy().tobytes())
    return h.hexdigest()[:16]


class Engine:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", r: int = 8, alpha: float = 16.0,
                 seed: int = 0, device: Optional[str] = None, gen_batch: int = 96, train_batch: int = 16):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        if self.device == "cuda":
            # On Windows (WDDM) the driver spills past the card's memory into system RAM instead of
            # failing, which makes training crawl and bypasses the out-of-memory fallback in train().
            # Capping the allocator makes an overflow raise, so that fallback halves the batch.
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get("RSI_CUDA_MEM_FRACTION", "0.9")))
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        gen = torch.Generator().manual_seed(seed)
        self.lora: dict[str, LoRALinear] = {}
        for name, mod in list(self.model.named_modules()):
            if isinstance(mod, nn.Linear) and name.split(".")[-1] in TARGETS:
                parent = self.model.get_submodule(name.rsplit(".", 1)[0])
                wrapped = LoRALinear(mod, r, alpha, gen)
                setattr(parent, name.split(".")[-1], wrapped)
                self.lora[name] = wrapped
        self.names = sorted(self.lora)
        self._zero = self.get_state()
        self._loaded_hash = state_hash(self._zero)
        self.gen_batch = gen_batch
        self.train_batch = train_batch
        self.token_budget = 1600     # tokens per training micro-batch (bounds activation memory)
        self.ledger = Ledger()
        self.stop_ids = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>"),
                         self.tok.convert_tokens_to_ids("<|endoftext|>")}
        self.stop_ids = {i for i in self.stop_ids if i is not None and i >= 0}

    # ---- adapter state -------------------------------------------------
    def params(self) -> list[nn.Parameter]:
        out = []
        for n in self.names:
            out += [self.lora[n].A, self.lora[n].B]
        return out

    def get_state(self) -> dict:
        s = {}
        for n in self.names:
            s[n + ".A"] = self.lora[n].A.data.detach().cpu().clone()
            s[n + ".B"] = self.lora[n].B.data.detach().cpu().clone()
        return s

    def zero_state(self) -> dict:
        return {k: v.clone() for k, v in self._zero.items()}

    def load_state(self, state: dict, merged: bool):
        h = state_hash(state) if "_hash" not in state else state["_hash"]
        any_mod = self.lora[self.names[0]]
        if h != self._loaded_hash:
            for n in self.names:
                self.lora[n].A.data.copy_(state[n + ".A"])
                self.lora[n].B.data.copy_(state[n + ".B"])
            self._loaded_hash = h
            if any_mod.merged:
                for m in self.lora.values():
                    m.unmerge()
        if merged and not any_mod.merged:
            for m in self.lora.values():
                m.merge()
        if not merged and any_mod.merged:
            for m in self.lora.values():
                m.unmerge()

    @staticmethod
    def flat(state: dict) -> torch.Tensor:
        return torch.cat([state[k].reshape(-1) for k in sorted(state)])

    # ---- prompts -------------------------------------------------------
    def render(self, messages: list[dict], partial: str = "") -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + partial

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def _empty_cache(self) -> None:
        """Release cached GPU memory on whichever backend is in use (no-op on CPU)."""
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    # ---- generation ----------------------------------------------------
    @torch.no_grad()
    def generate(self, state: dict, prompts: list[str], max_new_tokens=128) -> list[str]:
        """Greedy decoding. max_new_tokens may be an int or a per-prompt list."""
        if not prompts:
            return []
        self.load_state(state, merged=True)
        budgets = [max_new_tokens] * len(prompts) if isinstance(max_new_tokens, int) else list(max_new_tokens)
        enc = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: (prompts[i][:400], len(enc[i])))
        outs: list[Optional[list[int]]] = [None] * len(prompts)
        t0 = time.time()
        for b in range(0, len(order), self.gen_batch):
            idx = order[b:b + self.gen_batch]
            res = self._generate_batch([enc[i] for i in idx], [budgets[i] for i in idx])
            for i, r in zip(idx, res):
                outs[i] = r
            self._empty_cache()
        self.ledger.add(gen_items=len(prompts), gen_tokens=sum(len(o) for o in outs),
                        prompt_tokens=sum(len(e) for e in enc), gen_seconds=time.time() - t0)
        return [self.tok.decode(o, skip_special_tokens=True) for o in outs]

    def _generate_batch(self, enc: list[list[int]], budgets: list[int]) -> list[list[int]]:
        """Greedy decoding of one batch. The token prefix shared by every prompt in the batch (system
        prompt and worked examples) is encoded once and its key-value cache is expanded across the
        batch; explicit position ids keep every row's real tokens contiguous, so the result is the
        same computation as decoding each prompt alone."""
        n = len(enc)
        dev = self.device
        budgets = list(budgets)
        lcp = 0
        if n > 1:
            m = min(len(e) for e in enc) - 1
            first = enc[0]
            while lcp < m and all(e[lcp] == first[lcp] for e in enc):
                lcp += 1
            if lcp < 24:
                lcp = 0
        past = None
        if lcp:
            pre = torch.tensor(enc[0][:lcp], device=dev)[None]
            past = self.model.model(input_ids=pre, use_cache=True).past_key_values
            past.batch_repeat_interleave(n)
        rem = [e[lcp:] for e in enc]
        L = max(len(e) for e in rem)
        pad = self.tok.pad_token_id
        ids = torch.full((n, L), pad, dtype=torch.long)
        rmask = torch.zeros((n, L), dtype=torch.long)
        for i, e in enumerate(rem):
            ids[i, L - len(e):] = torch.tensor(e)
            rmask[i, L - len(e):] = 1
        pos = lcp + (rmask.cumsum(1) - 1).clamp(min=0)
        mask = torch.cat([torch.ones((n, lcp), dtype=torch.long), rmask], 1).to(dev)
        out = self.model.model(input_ids=ids.to(dev), attention_mask=mask, position_ids=pos.to(dev),
                               past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = self.model.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
        npos = torch.tensor([len(e) for e in enc], device=dev)
        results: list[list[int]] = [[] for _ in range(n)]
        active = list(range(n))            # row r of the live batch is prompt active[r]
        alive = [True] * n                 # per live row: still generating
        while True:
            for r, t in enumerate(nxt.tolist()):
                if not alive[r]:
                    continue
                i = active[r]
                if t in self.stop_ids:
                    alive[r] = False
                else:
                    results[i].append(t)
                    if len(results[i]) >= budgets[i]:
                        alive[r] = False
            n_alive = sum(alive)
            if n_alive == 0:
                break
            if (len(alive) - n_alive) * 4 >= len(alive):
                # compact the live batch once a quarter of its rows have finished
                keep = [r for r in range(len(alive)) if alive[r]]
                kt = torch.tensor(keep, device=dev)
                past.batch_select_indices(kt)
                mask, nxt, npos = mask[kt], nxt[kt], npos[kt]
                active = [active[r] for r in keep]
                alive = [True] * len(keep)
            mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=torch.long, device=dev)], 1)
            out = self.model.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=npos[:, None],
                                   past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = self.model.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
            npos = npos + 1
        return results

    # ---- scoring and gradients ----------------------------------------
    def _pack(self, prompts: list[str], targets: list[str]):
        rows, labels = [], []
        eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        for p, t in zip(prompts, targets):
            pi = self.tok(p, add_special_tokens=False).input_ids
            ti = self.tok(t, add_special_tokens=False).input_ids + [eos]
            rows.append(pi + ti)
            labels.append([-100] * len(pi) + ti)
        L = max(len(r) for r in rows)
        pad = self.tok.pad_token_id
        ids = torch.full((len(rows), L), pad, dtype=torch.long)
        lab = torch.full((len(rows), L), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), L), dtype=torch.long)
        for i, (r, l) in enumerate(zip(rows, labels)):
            ids[i, L - len(r):] = torch.tensor(r)
            lab[i, L - len(r):] = torch.tensor(l)
            mask[i, L - len(r):] = 1
        return ids.to(self.device), mask.to(self.device), lab.to(self.device)

    def _per_item_ll(self, ids, mask, lab) -> torch.Tensor:
        """Mean per-token log-likelihood of the labelled tokens. The LM head runs on target positions only."""
        h = self.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]
        sel = tgt != -100
        logits = self.model.lm_head(h[sel])
        lp = -F.cross_entropy(logits, tgt[sel], reduction="none")
        rows = torch.nonzero(sel)[:, 0]
        tot = torch.zeros(ids.shape[0], device=lp.device, dtype=lp.dtype).index_add_(0, rows, lp)
        return tot / sel.sum(1).clamp(min=1)

    @torch.no_grad()
    def loglik(self, state: dict, prompts: list[str], targets: list[str], batch: int = 32) -> np.ndarray:
        """Mean per-token log-likelihood of each target given its prompt (the differentiable surrogate)."""
        self.load_state(state, merged=True)
        t0 = time.time()
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]) + len(targets[i]))
        out = np.zeros(len(prompts))
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            ids, mask, lab = self._pack([prompts[i] for i in idx], [targets[i] for i in idx])
            out[idx] = self._per_item_ll(ids, mask, lab).float().cpu().numpy()
        self.ledger.add(score_items=len(prompts), score_seconds=time.time() - t0)
        return out

    def grad(self, state: dict, prompts: list[str], targets: list[str], batch: int = 4) -> torch.Tensor:
        """Gradient in adapter space of the mean surrogate level (mean per-token log-likelihood)."""
        self.load_state(state, merged=False)
        ps = self.params()
        for p in ps:
            p.requires_grad_(True)
            p.grad = None
        n = len(prompts)
        lens = [self.count_tokens(p) + self.count_tokens(t) + 1 for p, t in zip(prompts, targets)]
        for idx in self._chunks(sorted(range(n), key=lambda i: lens[i]), lens):
            ids, mask, lab = self._pack([prompts[i] for i in idx], [targets[i] for i in idx])
            (self._per_item_ll(ids, mask, lab).sum() / n).backward()
        g = torch.cat([p.grad.detach().reshape(-1).cpu() for p in ps])
        for p in ps:
            p.grad = None
            p.requires_grad_(False)
        return g

    def flat_from_params_order(self, state: dict) -> torch.Tensor:
        """Flatten a state in the same order as grad()."""
        out = []
        for n in self.names:
            out += [state[n + ".A"].reshape(-1), state[n + ".B"].reshape(-1)]
        return torch.cat(out)

    def _chunks(self, idx: list[int], lens: list[int]):
        """Split length-sorted indices into micro-batches of at most token_budget padded tokens."""
        out, cur = [], []
        for i in idx:
            if cur and lens[i] * (len(cur) + 1) > self.token_budget:
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        return out

    # ---- training ------------------------------------------------------
    def train(self, state: dict, prompts: list[str], targets: list[str], *, lr: float, steps: Optional[int] = None,
              epochs: Optional[float] = None, optim: str = "adamw", seed: int = 0, batch: Optional[int] = None,
              full_batch_sgd: bool = False) -> dict:
        """Return a new adapter state after LoRA training on (prompt, target) pairs.
        optim='sgd' is plain SGD ascent on the mean log-likelihood (Phase 1); 'adamw' is used by the loop."""
        if not prompts:
            return {k: v.clone() for k, v in state.items()}
        batch = batch or self.train_batch
        self._empty_cache()
        self.load_state(state, merged=False)
        ps = self.params()
        for p in ps:
            p.requires_grad_(True)
            p.grad = None
        n = len(prompts)
        if steps is None:
            steps = max(1, math.ceil(n * (epochs or 1.0) / batch))
        lens = [self.count_tokens(p) + self.count_tokens(t) + 1 for p, t in zip(prompts, targets)]
        opt = torch.optim.SGD(ps, lr=lr) if optim == "sgd" else torch.optim.AdamW(ps, lr=lr, weight_decay=0.0)
        rng = np.random.default_rng(seed)
        perm, ptr = rng.permutation(n), 0
        t0, ntok = time.time(), 0
        for step in range(steps):
            if ptr + batch > n:
                perm, ptr = rng.permutation(n), 0
            idx = perm[ptr:ptr + batch] if n >= batch else perm
            ptr += batch
            # micro-batches with gradient accumulation keep activation memory bounded
            idx = sorted((int(i) for i in idx), key=lambda i: lens[i])
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    for sub in self._chunks(idx, lens):
                        ids, mask, lab = self._pack([prompts[i] for i in sub], [targets[i] for i in sub])
                        (-self._per_item_ll(ids, mask, lab).sum() / len(idx)).backward()
                    break
                except RuntimeError as err:      # out of memory: halve the token budget and redo the step
                    if "emory" not in str(err) or self.token_budget <= 300:
                        raise
                    self.token_budget //= 2
                    self._empty_cache()
            ntok += sum(len(prompts[i]) + len(targets[i]) for i in idx) // 4
            opt.step()
            if _VERBOSE and (step % 8 == 0 or step == steps - 1):
                print(f"[train] step {step + 1}/{steps} {time.time() - t0:.0f}s token_budget {self.token_budget}", flush=True)
        for p in ps:
            p.grad = None
            p.requires_grad_(False)
        new = self.get_state()
        self._loaded_hash = state_hash(new)
        self._empty_cache()
        self.ledger.add(train_steps=steps, train_tokens=ntok, train_seconds=time.time() - t0)
        return new
