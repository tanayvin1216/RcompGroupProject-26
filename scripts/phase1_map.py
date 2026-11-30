"""Phase 1: map the task graph. Gradients of the surrogate level in adapter space, plain-SGD practice
adapters per family (two doses, three seeds), measured transfer, H2 test, frozen graph W."""
import json, os, sys, time
import numpy as np
import torch
from rsi.agent import with_brain
from rsi.loop import load_cfg, make_lab, start_agent, save_brain
from rsi.stats import graph as SG
from rsi.stats.dynamics import logit_level
from rsi.types import ALL_FAMILIES, CORE_FAMILIES

cfg = load_cfg(); p1 = cfg["phase1"]
# optional post-hoc small-step check: RSI_P1_TARGET overrides the step-size rule, RSI_P1_NOPI skips solve rates
if os.environ.get("RSI_P1_TARGET"):
    p1 = dict(p1, target_home=float(os.environ["RSI_P1_TARGET"]))
NOPI = bool(os.environ.get("RSI_P1_NOPI"))
lab = make_lab(cfg); e = lab.e
start = start_agent(lab, cfg)
out_path = sys.argv[1] if len(sys.argv) > 1 else "results/phase1.json"
brain = sys.argv[2] if len(sys.argv) > 2 else None      # optional: re-measure the graph at another brain (drift)
if brain:
    from rsi.loop import load_brain
    start = with_brain(start, load_brain(lab, brain))
z = lab.state(start.brain)
t0 = time.time()

def sur_pairs(f, n, s):
    return lab.gold_pairs(start, lab.items(f, "practice", n, s))

SUR = {f: sur_pairs(f, p1["n_surrogate"], 900000) for f in ALL_FAMILIES}
def levels(state):
    return np.array([e.loglik(state, *SUR[f]).mean() for f in ALL_FAMILIES])
def level_se(state):
    return np.array([e.loglik(state, *SUR[f]).std(ddof=1) / np.sqrt(p1["n_surrogate"]) for f in ALL_FAMILIES])

s0 = levels(z)
grads = [e.grad(z, *SUR[f]) for f in ALL_FAMILIES]
Gm = torch.stack(grads).double()
gram = (Gm @ Gm.T).numpy()
k6 = len(ALL_FAMILIES)
print("levels", dict(zip(ALL_FAMILIES, s0.round(3))), "\ngrad norms", np.sqrt(np.diag(gram)).round(2), flush=True)
kap = SG.kappa(gram)
res = {"families": ALL_FAMILIES, "gram": gram.tolist(), "kappa": kap.tolist(), "s0": s0.tolist(), "brain": start.brain}
if brain:
    json.dump(res, open(out_path, "w"), indent=1); sys.exit()

# one step size for every family: dose 1 moves the home level by about target_home nats per token to first order
eta = p1["target_home"] / (p1["doses"][0] * float(np.mean(np.diag(gram)[:5])))
res["eta"] = eta
pi_items = {f: lab.items(f, "practice", p1["n_pi"], 800000) for f in CORE_FAMILIES}
def pis(state_agent):
    if NOPI:
        return np.full(5, 0.5)
    return np.array([lab.score(state_agent, pi_items[f]).mean() for f in CORE_FAMILIES])
pi0 = pis(start)
d_sur = np.zeros((len(p1["doses"]), p1["seeds"], 5, k6)); d_logit = np.zeros((len(p1["doses"]), p1["seeds"], 5, 5))
d_pi = np.zeros_like(d_logit)
for ui, u in enumerate(CORE_FAMILIES):
    for seed in range(p1["seeds"]):
        tr_p, tr_t = sur_pairs(u, 16 * p1["doses"][-1], 700000 + 5000 * seed)
        st, done = z, 0
        for di, dose in enumerate(p1["doses"]):
            st = e.train(st, tr_p[16 * done:16 * dose], tr_t[16 * done:16 * dose], lr=eta, steps=dose - done, optim="sgd", seed=seed)
            done = dose
            d_sur[di, seed, ui] = levels(st) - s0
            pi = pis(with_brain(start, lab.register(st)))
            d_pi[di, seed, ui] = pi - pi0
            d_logit[di, seed, ui] = logit_level(pi, p1["n_pi"]) - logit_level(pi0, p1["n_pi"])
            if di == len(p1["doses"]) - 1 and seed == 0 and not NOPI:
                save_brain(lab, lab.register(st)); res.setdefault("heavy_brains", {})[u] = lab.register(st)
        print(u, seed, "d_sur", d_sur[-1, seed, ui].round(3), "d_pi", d_pi[-1, seed, ui].round(2), f"t={time.time()-t0:.0f}s", flush=True)

res.update({"doses": p1["doses"], "pi0": pi0.tolist(), "d_sur": d_sur.tolist(), "d_pi": d_pi.tolist(), "d_logit": d_logit.tolist()})
core = gram[:5, :5]
rng = np.random.default_rng(0)
res["h2"] = {}
for di, dose in enumerate(p1["doses"]):
    Mpred = SG.learning_matrix(core, eta * dose)
    for name, D in (("surrogate", d_sur[di][:, :, :5]),) + (() if NOPI else (("logit_pi", d_logit[di]),)):
        Mm, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(D.shape[0])
        h = SG.h2_test(Mpred, Mm, se, rng=rng)
        x, y = Mpred[~np.eye(5, dtype=bool)], Mm[~np.eye(5, dtype=bool)]
        h["slope"] = float(np.polyfit(x, y, 1)[0]); h["pearson"] = float(np.corrcoef(x, y)[0, 1])
        h["home_ratio"] = (np.diag(Mm) / np.diag(Mpred)).tolist()
        h["M_pred"], h["M_meas"], h["M_se"] = Mpred.tolist(), Mm.tolist(), se.tolist()
        h["prop2"] = SG.check_prop2(Mm)
        res["h2"][f"{name}/dose{dose}"] = h
        print(f"H2 {name} dose {dose}: rho={h['rho']:.3f} ci={h['ci']} sym_p={h.get('sym_p')} slope={h['slope']:.2f} passed={h['passed']}", flush=True)
res["W"] = SG.W_graph(SG.kappa(core)).tolist()
res["prop2_gram"] = SG.check_prop2(core)
res["ledger"] = e.ledger.snapshot(); res["seconds"] = time.time() - t0
json.dump(res, open(out_path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("done", time.time() - t0)
