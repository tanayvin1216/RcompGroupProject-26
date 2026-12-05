**Experimental setup.**

| Component | Setting |
|---|---|
| Base model | Qwen2.5-0.5B-Instruct, frozen |
| Adapter | one rank-8 LoRA on every attention and MLP projection |
| Task families | coloring, scheduling, arithmetic, rewriting, logic (+ bin packing in reserve) |
| Grading | Python verifiers only; no language model grades anything |
| Sealed test set | 150 items per family (750) |
| Acceptance set | 50 fresh items per family per decision, never reused |
| Practice set | 50 fresh items per family per round |
| Probe pairs | default wording and a one-word variant that changes the answer |
| External sets | GSM8K and ARC-Easy, 60 items each |
| Rounds per run | 6 (12 in the long runs) |
| Brain dose | 16 AdamW steps, batch 16, learning rate 2e-4, on the agent's own verified solutions |
| Decoding | greedy, at most 128 new tokens |
| Hardware | Apple M4 Pro laptop (24 GB); replication on NVIDIA RTX 4070 Laptop (8 GB) |
| Start agent | 29.3% sealed success |
