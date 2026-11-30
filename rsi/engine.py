"""Model engine: frozen base model + one LoRA adapter (the brain), batched greedy decoding,
teacher-forced log-likelihood, adapter-space gradients and LoRA training.

The adapter state is a dict of CPU tensors {module_name + '.A' / '.B'}. The start brain is
A = A0 (fixed seed), B = 0, which leaves the base model unchanged.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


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

    # ---- generation ----------------------------------------------------
    @torch.no_grad()
    def generate(self, state: dict, prompts: list[str], max_new_tokens=128) -> list[str]:
        """Greedy decoding. max_new_tokens may be an int or a per-prompt list."""
        if not prompts:
            return []
        self.load_state(state, merged=True)
        budgets = [max_new_tokens] * len(prompts) if isinstance(max_new_tokens, int) else list(max_new_tokens)
        enc = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(enc[i]))
        outs: list[Optional[list[int]]] = [None] * len(prompts)
        t0 = time.time()
        for b in range(0, len(order), self.gen_batch):
            idx = order[b:b + self.gen_batch]
            res = self._generate_batch([enc[i] for i in idx], [budgets[i] for i in idx])
            for i, r in zip(idx, res):
                outs[i] = r
        self.ledger.add(gen_items=len(prompts), gen_tokens=sum(len(o) for o in outs),
                        prompt_tokens=sum(len(e) for e in enc), gen_seconds=time.time() - t0)
        return [self.tok.decode(o, skip_special_tokens=True) for o in outs]

    def _generate_batch(self, enc: list[list[int]], budgets: list[int]) -> list[list[int]]:
        n = len(enc)
        L = max(len(e) for e in enc)
        pad = self.tok.pad_token_id
        ids = torch.full((n, L), pad, dtype=torch.long)
        mask = torch.zeros((n, L), dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, L - len(e):] = torch.tensor(e)
            mask[i, L - len(e):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        out = self.model(input_ids=ids, attention_mask=mask, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
        results: list[list[int]] = [[] for _ in range(n)]
        active = list(range(n))            # row r of the live batch is prompt active[r]
        stop = torch.tensor(sorted(self.stop_ids), device=self.device)
        step = 0
        while True:
            tok_cpu = nxt.tolist()
            done_rows = []
            for r, t in enumerate(tok_cpu):
                i = active[r]
                if t in self.stop_ids:
                    done_rows.append(r)
                else:
                    results[i].append(t)
                    if len(results[i]) >= budgets[i]:
                        done_rows.append(r)
            step += 1
            if len(done_rows) == len(active):
                break
            if done_rows:
                keep = [r for r in range(len(active)) if r not in set(done_rows)]
                # compact the live batch when at least a quarter of rows are finished
                if len(done_rows) * 4 >= len(active) or step % 8 == 0:
                    kt = torch.tensor(keep, device=self.device)
                    past.batch_select_indices(kt)
                    mask = mask[kt]
                    nxt = nxt[kt]
                    active = [active[r] for r in keep]
                else:
                    # finished rows keep running until the next compaction; mark them done
                    for r in done_rows:
                        budgets[active[r]] = -1
            # rows already finished but not yet compacted must not accumulate tokens
            mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=torch.long, device=self.device)], 1)
            out = self.model(input_ids=nxt[:, None], attention_mask=mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1)
            # drop rows flagged finished at the next opportunity
            flagged = [r for r in range(len(active)) if budgets[active[r]] == -1]
            if flagged and (len(flagged) * 4 >= len(active) or step % 8 == 0):
                keep = [r for r in range(len(active)) if r not in set(flagged)]
                if not keep:
                    break
                kt = torch.tensor(keep, device=self.device)
                past.batch_select_indices(kt)
                mask = mask[kt]
                nxt = nxt[kt]
                active = [active[r] for r in keep]
            elif flagged:
                # neutralise their next token so they are not recorded
                nxt = nxt.clone()
                for r in flagged:
                    nxt[r] = stop[0]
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
        logits = self.model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        tgt = lab[:, 1:]
        lp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100,
                              reduction="none").reshape(tgt.shape)
        cnt = (tgt != -100).sum(1).clamp(min=1)
        return lp.sum(1) / cnt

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

    def grad(self, state: dict, prompts: list[str], targets: list[str], batch: int = 16) -> torch.Tensor:
        """Gradient in adapter space of the mean surrogate level (mean per-token log-likelihood)."""
        self.load_state(state, merged=False)
        ps = self.params()
        for p in ps:
            p.requires_grad_(True)
            p.grad = None
        n = len(prompts)
        order = sorted(range(n), key=lambda i: len(prompts[i]) + len(targets[i]))
        for b in range(0, n, batch):
            idx = order[b:b + batch]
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

    # ---- training ------------------------------------------------------
    def train(self, state: dict, prompts: list[str], targets: list[str], *, lr: float, steps: Optional[int] = None,
              epochs: Optional[float] = None, optim: str = "adamw", seed: int = 0, batch: Optional[int] = None,
              full_batch_sgd: bool = False) -> dict:
        """Return a new adapter state after LoRA training on (prompt, target) pairs.
        optim='sgd' is plain SGD ascent on the mean log-likelihood (Phase 1); 'adamw' is used by the loop."""
        if not prompts:
            return {k: v.clone() for k, v in state.items()}
        batch = batch or self.train_batch
        self.load_state(state, merged=False)
        ps = self.params()
        for p in ps:
            p.requires_grad_(True)
            p.grad = None
        n = len(prompts)
        if steps is None:
            steps = max(1, math.ceil(n * (epochs or 1.0) / batch))
        opt = torch.optim.SGD(ps, lr=lr) if optim == "sgd" else torch.optim.AdamW(ps, lr=lr, weight_decay=0.0)
        rng = np.random.default_rng(seed)
        perm, ptr = rng.permutation(n), 0
        t0, ntok = time.time(), 0
        for _ in range(steps):
            if ptr + batch > n:
                perm, ptr = rng.permutation(n), 0
            idx = perm[ptr:ptr + batch] if n >= batch else perm
            ptr += batch
            ids, mask, lab = self._pack([prompts[i] for i in idx], [targets[i] for i in idx])
            loss = -self._per_item_ll(ids, mask, lab).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ntok += int(mask.sum())
        for p in ps:
            p.grad = None
            p.requires_grad_(False)
        new = self.get_state()
        self._loaded_hash = state_hash(new)
        self.ledger.add(train_steps=steps, train_tokens=ntok, train_seconds=time.time() - t0)
        return new
