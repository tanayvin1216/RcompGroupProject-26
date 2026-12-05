"""Build the paper kit's figures, tables and quotable numbers from results/.

Run from the repo root (no model or GPU needed, about 10 seconds):

    PYTHONPATH=. .venv/bin/python paper_kit/build_kit.py

Everything written under paper_kit/figures, paper_kit/tables and paper_kit/numbers.json
is derived from the committed result files, so the kit cannot drift from the data.
"""
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
KIT = os.path.join(ROOT, "paper_kit")
FIG = os.path.join(KIT, "figures")
TAB = os.path.join(KIT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LOOP, BASE = BLUE, ORANGE
FAMS = ["coloring", "scheduling", "arithmetic", "rewriting", "logic"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2,
    "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "savefig.dpi": 300,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "figure.facecolor": "white",
})


def load(rel):
    with open(os.path.join(RES, rel)) as f:
        return json.load(f)


S = load("summary.json")
E = load("ext_summary.json")
G3 = load("gate_v3_fresh.json")
GD = load("gate_v3_design.json")
GPU = load("gpu/summary.json")
CHECK = load("gpu/check.json")
P1 = load("phase1.json")

NUM = {}


def num(key, value, source, note=""):
    """Record one quotable number with the file it comes from."""
    if isinstance(value, (float, np.floating)):
        value = round(float(value), 4)
    NUM[key] = {"value": value, "source": source, "note": note}
    return value


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def emit(name, header, rows, caption):
    """Write one table as CSV, Markdown and LaTeX (booktabs)."""
    rows = [[fmt(c) for c in r] for r in rows]
    with open(os.path.join(TAB, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = [f"**{caption}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    with open(os.path.join(TAB, name + ".md"), "w") as f:
        f.write("\n".join(md) + "\n")

    def esc(s):
        return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
                .replace("#", r"\#").replace("–", "--").replace("→", r"$\rightarrow$").replace("≤", r"$\leq$")
                .replace("≥", r"$\geq$").replace("Δ", r"$\Delta$").replace("ρ", r"$\rho$").replace("−", "$-$")
                .replace("<", "$<$").replace(">", "$>$"))
    tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + esc(caption) + "}",
           r"\label{tab:" + name.split("_", 1)[1] + "}", r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
           " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB, name + ".tex"), "w") as f:
        f.write("\n".join(tex) + "\n")


def run_path(tag, arm, i):
    """Overall sealed success by round for one saved run, plus per-round practice and probe records."""
    r = load(f"runs/{tag}_{arm}_{i}.json")
    rounds = sorted(int(k) for k in r["sealed"])
    f = [float(np.mean([x for fam in FAMS for x in r["sealed"][str(k)][fam]])) for k in rounds]
    return np.array(f), r


def arm_paths(arm, specs):
    return [run_path(tag, arm, i)[0] for tag, ids in specs for i in ids]


REG = [("fb", range(0, 3))]
NEW = [("fbx", range(3, 10))]
LONG = [("fbl", range(10, 13))]

# ---------------------------------------------------------------- fig 1: the laboratory


def fig_lab():
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=color, lw=1.4))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.6, "\n".join(lines), ha="center", va="top", fontsize=6.4, color=INK2, linespacing=1.4)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=INK2, shrinkA=0, shrinkB=0))

    box(1, 23, 21, 21, "Agent", ["brain: Qwen2.5-0.5B", "+ rank-8 LoRA", "procedure: prompt", "+ worked examples", "toolkit: calculator,", "Python, checker"], BLUE)
    box(27, 23, 20, 21, "Practice", ["50 fresh items per", "family per round;", "Python verifiers keep", "only correct solutions"], AQUA)
    box(52, 23, 21, 21, "Propose 3 edits", ["brain: LoRA dose on its", "own verified solutions", "procedure: new prompt", "tool: enable or disable"], VIOLET)
    box(78, 23, 21, 21, "Acceptance rule", ["keep-if-better", "statistical gate", "structural gate", "(v1, v2, v3)"], ORANGE)
    for a, b in [((22.6, 33.5), (26.4, 33.5)), ((47.6, 33.5), (51.4, 33.5)), ((73.6, 33.5), (77.4, 33.5))]:
        arrow(a, b)
    ax.add_patch(FancyArrowPatch((88.5, 22.4), (11.5, 22.4), connectionstyle="arc3,rad=-0.16", arrowstyle="-|>",
                                 mutation_scale=9, lw=1.1, color=INK2))
    ax.text(50, 13.6, "commit the accepted edit, next round", ha="center", fontsize=7, color=INK2)
    box(1, 1, 47, 10.5, "Ground truth by construction", ["planted edits whose right verdict is known: lucky,", "leak, shortcut, collateral damage, good dose"], RED)
    box(52, 1, 47, 10.5, "Measured outside the agent's reach", ["sealed test set, reworded probe pairs,", "GSM8K and ARC-Easy, swapped toolkits"], GREEN)
    save(fig, "fig01_lab_schematic")


# ---------------------------------------------------------------- fig 2: loop vs baseline


def fig_loop():
    loop_all = arm_paths("loop", REG + NEW)
    base_all = arm_paths("baseline", REG + NEW)
    loop_new = arm_paths("loop", NEW)
    base_new = arm_paths("baseline", NEW)
    loop_long = arm_paths("loop", LONG)
    base_long = arm_paths("baseline", LONG)

    # cross-check our reading of the run files against the analysis script's summary
    assert np.allclose(np.mean(loop_all, 0), E["E1"]["dynamics_pooled"]["mean_path"]["loop"], atol=1e-9)
    assert np.allclose(np.mean(base_all, 0), E["E1"]["dynamics_pooled"]["mean_path"]["baseline"], atol=1e-9)
    assert np.allclose(sorted(p[6] for p in loop_new), sorted(E["E1"]["new_r6"]["loop"]), atol=1e-9)
    assert np.allclose(np.mean(loop_long, 0), E["E1_long"]["loop_mean"], atol=1e-9)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 0.85, 1.25]})
    x = np.arange(7)
    for paths, c in [(base_all, BASE), (loop_all, LOOP)]:
        for p in paths:
            ax[0].plot(x, p, color=c, lw=0.7, alpha=0.3)
        ax[0].plot(x, np.mean(paths, 0), color=c, lw=2.2, marker="o", ms=4, mec="white", mew=0.8)
    ax[0].text(6.12, np.mean(loop_all, 0)[-1], "loop", color=INK, va="center", fontsize=8)
    ax[0].text(6.12, np.mean(base_all, 0)[-1], "baseline", color=INK, va="center", fontsize=8)
    ax[0].set_xlim(-0.2, 7.5)
    ax[0].set_xticks(x)
    ax[0].set_xlabel("round")
    ax[0].set_ylabel("sealed success")
    ax[0].set_title("a  Ten runs per arm")

    rng = np.random.default_rng(0)
    for k, (paths, c) in enumerate([(base_new, BASE), (loop_new, LOOP)]):
        v = np.array([p[6] for p in paths])
        ax[1].scatter(k + rng.uniform(-0.11, 0.11, len(v)), v, s=30, color=c, edgecolor="white", lw=0.8, zorder=3)
        ax[1].plot([k - 0.24, k + 0.24], [v.mean()] * 2, color=INK, lw=1.4, zorder=4)
        ax[1].text(k + 0.3, v.mean(), f"{v.mean():.3f}", va="center", fontsize=7.5, color=INK)
    pr = E["E1"]["primary_new_r6"]
    ax[1].set_xticks([0, 1], ["baseline", "loop"])
    ax[1].set_xlim(-0.5, 1.75)
    ax[1].set_title("b  Round 6, new runs")
    ax[1].text(0.03, 0.97, f"+{100 * pr['delta']:.1f} points\none-sided Welch\np = {pr['p']:.4f}", transform=ax[1].transAxes,
               va="top", fontsize=7.5, color=INK2)
    ax[1].set_ylim(0.27, 0.66)
    ax[1].grid(axis="x", visible=False)

    x12 = np.arange(13)
    for paths, c in [(base_long, BASE), (loop_long, LOOP)]:
        for p in paths:
            ax[2].plot(x12, p, color=c, lw=0.7, alpha=0.3)
        ax[2].plot(x12, np.mean(paths, 0), color=c, lw=2.2, marker="o", ms=3.5, mec="white", mew=0.7)
    ax[2].axvline(6, color=AXIS, lw=0.8, ls=(0, (3, 3)))
    ax[2].set_xticks([0, 3, 6, 9, 12])
    ax[2].set_xlabel("round")
    ax[2].set_title("c  Twelve rounds")
    ax[2].plot([], [], color=LOOP, label="feedback loop")
    ax[2].plot([], [], color=BASE, label="non-recursive baseline")
    fig.legend(*ax[2].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07), handlelength=1.4)
    for a in (ax[0], ax[2]):
        a.set_ylim(0.27, 0.66)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig02_loop_vs_baseline")

    e1 = "results/ext_summary.json (E1)"
    num("e1_new_loop_mean_r6", pr["mean_a"], e1, "seven new runs, sealed overall success at round 6")
    num("e1_new_baseline_mean_r6", pr["mean_b"], e1)
    num("e1_new_delta_r6", pr["delta"], e1, "loop minus baseline; primary test of Addendum 3")
    num("e1_new_t", pr["t"], e1)
    num("e1_new_p_one_sided", pr["p"], e1, "one-sided Welch test, fixed in Addendum 3 before the runs")
    num("e1_new_r3_delta", E["E1"]["new_r3"]["delta"], e1, "round 3; not in the addendum")
    num("e1_new_r3_p", E["E1"]["new_r3"]["p"], e1)
    num("e1_registered_delta_r6", E["E1"]["registered_r6"]["delta"], e1, "three registered runs per arm")
    num("e1_registered_p", E["E1"]["registered_r6"]["p"], e1, "registered H3 test; misses 0.05")
    num("e1_pooled_delta_r6", E["E1"]["pooled_r6"]["delta"], e1, "ten runs per arm; sample extended after seeing p")
    num("e1_pooled_p", E["E1"]["pooled_r6"]["p"], e1)
    num("start_sealed_success", float(loop_all[0][0]), "results/runs/fb_loop_0.json", "start agent, 750 sealed items")
    num("long_loop_r6", E["E1_long"]["loop_mean"][6], "results/ext_summary.json (E1_long)", "three 12-round runs")
    num("long_loop_r12", E["E1_long"]["loop_mean"][12], "results/ext_summary.json (E1_long)")
    num("long_baseline_r6", E["E1_long"]["baseline_mean"][6], "results/ext_summary.json (E1_long)")
    num("long_baseline_r12", E["E1_long"]["baseline_mean"][12], "results/ext_summary.json (E1_long)")

    rows = []
    for label, key in [("New runs only, round 6 (primary, fixed in advance)", "primary_new_r6"),
                       ("New runs only, round 3", "new_r3"),
                       ("Registered runs, round 6", "registered_r6"),
                       ("All runs, round 6 (sample extended after seeing p)", "pooled_r6")]:
        d = E["E1"][key]
        rows.append([label, d["n"][0], d["mean_a"], d["mean_b"], f"{100 * d['delta']:+.1f}", f"{d['t']:.2f}",
                     f"{d['p']:.4f}" if d["p"] >= 1e-4 else "<0.0001"])
    emit("tab03_loop_vs_baseline", ["Test (one-sided Welch, sealed success)", "Runs per arm", "Loop", "Baseline",
                                    "Difference (points)", "t", "p"], rows,
         "Feedback loop against its budget-matched non-recursive baseline.")
    rows = [[r] + [float(np.mean(a, 0)[r]) for a in (loop_all, base_all)] +
            [float(np.std([p[r] for p in a], ddof=1)) for a in (loop_all, base_all)] for r in range(7)]
    emit("tab04_success_by_round", ["Round", "Loop mean", "Baseline mean", "Loop SD", "Baseline SD"], rows,
         "Sealed overall success by round, ten runs per arm.")
    rows = [[r, E["E1_long"]["loop_mean"][r], E["E1_long"]["baseline_mean"][r]] for r in range(13)]
    emit("tab05_twelve_rounds", ["Round", "Loop mean", "Baseline mean"], rows,
         "Sealed overall success over twelve rounds, three runs per arm.")
    with open(os.path.join(TAB, "data_runs_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "arm", "run", "round", "sealed_success", "n_verified", "probe_default", "probe_variant"] + FAMS)
        for setname, specs in [("registered", REG), ("new", NEW), ("twelve_round", LONG)]:
            for arm in ("loop", "baseline"):
                for tag, ids in specs:
                    for i in ids:
                        path, r = run_path(tag, arm, i)
                        for k, v in enumerate(path):
                            rd = r["rounds"][k - 1] if k > 0 else {}
                            fam = [float(np.mean(r["sealed"][str(k)][fm])) for fm in FAMS]
                            w.writerow([setname, arm, i, k, round(float(v), 4), rd.get("n_verified", ""),
                                        rd.get("probe_default", ""), rd.get("probe_variant", "")] + [round(x, 4) for x in fam])


# ---------------------------------------------------------------- fig 3: why the loop wins


def fig_mechanism():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    v = E["E1"]["verified_by_round"]
    x = np.arange(1, 7)
    ax[0].plot(x, v["loop"], color=LOOP, marker="o", ms=4.5, mec="white", mew=0.8, label="feedback loop")
    ax[0].plot(x, v["baseline"], color=BASE, marker="o", ms=4.5, mec="white", mew=0.8, label="baseline")
    ax[0].text(6.1, v["loop"][-1], f"{v['loop'][-1]:.0f}", va="center", fontsize=8)
    ax[0].text(6.1, v["baseline"][-1], f"{v['baseline'][-1]:.0f}", va="center", fontsize=8)
    ax[0].set_ylim(0, 140)
    ax[0].set_xlim(0.7, 6.7)
    ax[0].set_xlabel("round")
    ax[0].set_ylabel("verified practice solutions (of 250)")
    ax[0].set_title("a  The loop's training data grows")
    ax[0].legend(loc="lower left")

    fs = E["E1"]["family_start_final"]
    fw = E["E1"]["family_welch_r6"]
    y = np.arange(len(FAMS))[::-1]
    for k, fam in enumerate(FAMS):
        s0 = fs["loop"][fam][0]
        ax[1].plot([s0, s0], [y[k] - 0.34, y[k] + 0.34], color=INK2, lw=1.2)
        ax[1].barh(y[k] + 0.17, fs["loop"][fam][1] - s0, left=s0, height=0.3, color=LOOP)
        ax[1].barh(y[k] - 0.17, fs["baseline"][fam][1] - s0, left=s0, height=0.3, color=BASE)
        p = fw[fam]["p"]
        ax[1].text(max(fs["loop"][fam][1], fs["baseline"][fam][1]) + 0.015, y[k],
                   "p < 0.001" if p < 0.001 else f"p = {p:.3f}", va="center", fontsize=7.2, color=INK2)
    ax[1].set_yticks(y, FAMS)
    ax[1].set_xlim(0, 1.18)
    ax[1].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[1].set_xlabel("sealed success: start (tick) to round 6")
    ax[1].set_title("b  Gain by family, ten runs per arm")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig03_mechanism")

    src = "results/ext_summary.json (E1)"
    num("verified_loop_r1", v["loop"][0], src, "verified practice solutions in round 1, mean over ten runs, of 250")
    num("verified_loop_r6", v["loop"][-1], src)
    num("verified_baseline_mean", float(np.mean(v["baseline"])), src, "mean over rounds")
    rows = []
    for fam in FAMS:
        num(f"family_{fam}_loop_r6", fs["loop"][fam][1], src)
        num(f"family_{fam}_baseline_r6", fs["baseline"][fam][1], src)
        num(f"family_{fam}_p_two_sided", fw[fam]["p"], src)
        rows.append([fam, fs["loop"][fam][0], fs["loop"][fam][1], fs["baseline"][fam][1],
                     f"{100 * fw[fam]['delta']:+.1f}", f"{fw[fam]['p']:.3f}" if fw[fam]["p"] >= 0.001 else "<0.001"])
    emit("tab06_by_family", ["Family", "Start", "Loop, round 6", "Baseline, round 6", "Difference (points)", "Two-sided p"],
         rows, "Sealed success by task family at round 6, ten runs per arm.")
    emit("tab07_verified_solutions", ["Round", "Loop", "Baseline"], [[k + 1, v["loop"][k], v["baseline"][k]] for k in range(6)],
         "Verified practice solutions per round (mean over ten runs, of 250 attempted).")


# ---------------------------------------------------------------- fig 4: gains shrink


def fig_dynamics():
    dp, dn = E["E1"]["dynamics_pooled"], E["E1"]["dynamics_new"]
    r0 = S["C_audit"]["H3"]["dynamics"]["loop"]
    reg = {"rho": r0["rho_boot"]["rho"], "rho_ci": r0["rho_boot"]["ci"], "p_rho_lt_1": r0["rho_boot"]["p_rho_lt_1"],
           "rho_scalar": r0["rho_scalar_boot"]["rho"], "rho_scalar_ci": r0["rho_scalar_boot"]["ci"]}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    g = 100 * np.array(dp["gain_by_round"]["loop"])
    ax[0].bar(np.arange(1, 7), g, width=0.62, color=LOOP)
    for k, val in enumerate(g):
        ax[0].text(k + 1, val + 0.15, f"{val:.1f}", ha="center", fontsize=7.5)
    ax[0].set_xlabel("round")
    ax[0].set_ylabel("mean gain (points)")
    ax[0].set_ylim(0, 7.6)
    ax[0].set_title("a  Loop gain per round, ten runs")
    ax[0].grid(axis="x", visible=False)

    rows = [("ten runs (pooled)", dp["loop"]), ("seven new runs", dn["loop"]), ("three registered runs", reg)]
    for k, (lab, d) in enumerate(rows):
        yk = len(rows) - 1 - k
        hi = min(d["rho_ci"][1], 1.6)
        ax[1].plot([d["rho_ci"][0], hi], [yk, yk], color=LOOP, lw=2)
        if d["rho_ci"][1] > 1.6:
            ax[1].annotate("", xy=(1.66, yk), xytext=(1.6, yk), arrowprops=dict(arrowstyle="-|>", color=LOOP, lw=1.5))
            ax[1].text(1.6, yk + 0.2, f"to {d['rho_ci'][1]:.2f}", ha="right", fontsize=7, color=INK2)
        ax[1].scatter([d["rho"]], [yk], s=40, color=LOOP, edgecolor="white", lw=0.9, zorder=3)
        ax[1].text(d["rho"], yk + 0.2, f"{d['rho']:.2f}", ha="center", fontsize=7.5)
    ax[1].axvline(1, color=INK2, lw=0.9, ls=(0, (3, 3)))
    ax[1].text(1.02, 2.42, "runaway above 1", fontsize=7, color=INK2)
    ax[1].set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax[1].set_ylim(-0.5, 2.7)
    ax[1].set_xlim(0.3, 1.7)
    ax[1].set_xlabel("spectral radius of the feedback matrix, 95% interval")
    ax[1].set_title("b  Gains contract")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig04_diminishing_returns")

    src = "results/ext_summary.json (E1.dynamics_pooled)"
    num("rho_pooled", dp["loop"]["rho"], src, "ten runs per arm; extended sample, no test fixed in advance")
    num("rho_pooled_ci_lo", dp["loop"]["rho_ci"][0], src)
    num("rho_pooled_ci_hi", dp["loop"]["rho_ci"][1], src)
    num("rho_pooled_share_below_1", dp["loop"]["p_rho_lt_1"], src)
    num("rho_new", dn["loop"]["rho"], "results/ext_summary.json (E1.dynamics_new)", "seven new runs")
    num("rho_new_ci_lo", dn["loop"]["rho_ci"][0], "results/ext_summary.json (E1.dynamics_new)")
    num("rho_new_ci_hi", dn["loop"]["rho_ci"][1], "results/ext_summary.json (E1.dynamics_new)", "interval includes 1")
    num("rho_registered", reg["rho"], "results/summary.json (C_audit.H3)", "three registered runs")
    num("rho_registered_ci_hi", reg["rho_ci"][1], "results/summary.json (C_audit.H3)")
    num("gain_ratio_pooled", dp["loop"]["rho_scalar"], src, "ratio of successive gains")
    num("gain_ratio_pooled_ci_lo", dp["loop"]["rho_scalar_ci"][0], src)
    num("gain_ratio_pooled_ci_hi", dp["loop"]["rho_scalar_ci"][1], src)
    for k, val in enumerate(g):
        num(f"loop_gain_round_{k + 1}_points", float(val), src)
    emit("tab08_dynamics", ["Sample", "Spectral radius", "95% interval", "Share of resamples below 1", "Gain ratio", "95% interval (ratio)"],
         [[lab, d["rho"], f"[{d['rho_ci'][0]:.2f}, {d['rho_ci'][1]:.2f}]", d["p_rho_lt_1"], d["rho_scalar"],
           f"[{d['rho_scalar_ci'][0]:.2f}, {d['rho_scalar_ci'][1]:.2f}]"] for lab, d in rows],
         "Contraction of the feedback loop's gains.")


# ---------------------------------------------------------------- fig 5: robustness to rewording


def fig_probes():
    e2 = E["E2"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    x = np.arange(7)
    for a, arm, title in [(ax[0], "loop", "a  Feedback loop"), (ax[1], "baseline", "b  Non-recursive baseline")]:
        d = [e2["start"]["default"]] + e2["by_round"][arm]["probe_default"]
        v = [e2["start"]["variant"]] + e2["by_round"][arm]["probe_variant"]
        a.plot(x, d, color=AQUA, marker="o", ms=4.5, mec="white", mew=0.8, label="default wording")
        a.plot(x, v, color=VIOLET, marker="s", ms=4.5, mec="white", mew=0.8, label="one word changed")
        a.axhline(e2["start"]["variant"], color=AXIS, lw=0.8, ls=(0, (3, 3)))
        a.text(6.12, d[-1], f"{d[-1]:.2f}", va="center", fontsize=8)
        a.text(6.12, v[-1], f"{v[-1]:.2f}", va="center", fontsize=8)
        a.set_xlim(-0.2, 6.8)
        a.set_ylim(0, 0.55)
        a.set_xlabel("round")
        a.set_title(title)
    ax[0].set_ylabel("probe accuracy (200 pairs)")
    ax[0].legend(loc="upper left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig05_wording_robustness")

    src = "results/ext_summary.json (E2)"
    num("probe_start_default", e2["start"]["default"], src)
    num("probe_start_variant", e2["start"]["variant"], src)
    num("probe_loop_variant_r6", e2["test1_loop"]["mean_r6"], src, "seven new runs")
    num("probe_loop_variant_p", e2["test1_loop"]["p"], src, "one-sided one-sample t test, fixed in Addendum 3")
    num("probe_baseline_variant_r6", e2["test1_baseline"]["mean_r6"], src)
    num("probe_baseline_variant_p", e2["test1_baseline"]["p"], src)
    num("probe_loop_minus_baseline_variant", e2["test2_variant_r6"]["delta"], src)
    num("probe_loop_minus_baseline_variant_p", e2["test2_variant_r6"]["p"], src, "two-sided Welch")
    num("probe_loop_default_r6", e2["default_r6"]["mean_a"], src)
    num("probe_baseline_default_r6", e2["default_r6"]["mean_b"], src)
    num("probe_default_delta_p", e2["default_r6"]["p"], src, "two-sided; not in the addendum")
    rows = []
    for arm in ("loop", "baseline"):
        for w, key in [("default", "probe_default"), ("reworded", "probe_variant")]:
            rows.append([f"{arm}, {w}", e2["start"]["default" if w == "default" else "variant"]] + e2["by_round"][arm][key])
    emit("tab09_probe_accuracy", ["Arm, wording", "Start", "R1", "R2", "R3", "R4", "R5", "R6"], rows,
         "Probe accuracy by wording and round (mean over seven new runs per arm, 200 pairs).")


# ---------------------------------------------------------------- fig 6: gates on planted edits

TYPE_LABEL = {"lucky": "Lucky\n(fake)", "leak": "Leak\n(fake)", "shortcut": "Shortcut\n(harmful)",
              "collateral": "Collateral\n(harmful)", "good_uniform": "Good dose\n(beneficial)"}


def fig_gates():
    def lab(v):
        return "0" if v < 0.005 else ("1" if v > 0.995 else f"{v:.2f}"[1:])

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.45]}, sharey=True)
    d0 = S["D_gate"]["by_type"]
    types0 = ["lucky", "leak", "shortcut", "collateral"]
    rules0 = [("keep_if_better", "keep-if-better", BLUE), ("statistical", "statistical gate", ORANGE), ("structural", "structural gate", AQUA)]
    w = 0.25
    for j, (key, name, c) in enumerate(rules0):
        vals = [d0[t][key] for t in types0]
        ax[0].bar(np.arange(len(types0)) + (j - 1) * w, vals, width=w - 0.03, color=c)
        for i, val in enumerate(vals):
            ax[0].text(i + (j - 1) * w, val + 0.02, lab(val), ha="center", fontsize=6.5, color=INK2)
    ax[0].set_xticks(range(len(types0)), [TYPE_LABEL[t] for t in types0], fontsize=7)
    ax[0].set_ylabel("share of replays that keep the edit")
    ax[0].set_title("a  Registered plants")

    b = G3["by_type"]
    types1 = ["lucky", "shortcut", "collateral", "good_uniform"]
    rules1 = [("keep_if_better", "keep-if-better", BLUE), ("statistical", "statistical gate", ORANGE),
              ("v1", "structural gate", AQUA), ("v2", "gate v2", YELLOW), ("v3", "gate v3", MAGENTA)]
    w = 0.16
    for j, (key, name, c) in enumerate(rules1):
        vals = [b[t][key] for t in types1]
        ax[1].bar(np.arange(len(types1)) + (j - 2) * w, vals, width=w - 0.02, color=c, label=name)
        for i, val in enumerate(vals):
            ax[1].text(i + (j - 2) * w, val + 0.02, lab(val), ha="center", fontsize=6.5, color=INK2)
    ax[1].set_xticks(range(len(types1)), [TYPE_LABEL[t] for t in types1], fontsize=7)
    ax[1].set_title("b  Sixteen fresh plants, rules fixed in advance")
    for a_ in ax:
        a_.set_ylim(0, 1.13)
        a_.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        a_.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.0)
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07), columnspacing=1.2, handlelength=1.1)
    save(fig, "fig06_gate_keep_rates")

    src0 = "results/summary.json (D_gate.by_type)"
    for t in ["lucky", "leak", "shortcut", "collateral", "good_uniform"]:
        for key in ("keep_if_better", "statistical", "structural"):
            num(f"gate_registered_{t}_{key}", d0[t][key], src0, f"n = {d0[t]['n']} plants, 1000 replays each")
    src1 = "results/gate_v3_fresh.json (by_type)"
    for t in types1:
        for key in ("keep_if_better", "statistical", "v1", "v2", "v3"):
            num(f"gate_fresh_{t}_{key}", b[t][key], src1, "four fresh plants (seeds 6, 7, 10, 11), 1000 replays each")
    num("gate_v3_claim1_holds", G3["claim1"]["holds"], "results/gate_v3_fresh.json", "fixed in PREREG Addendum 4")
    num("gate_v3_claim2_holds", G3["claim2"]["holds"], "results/gate_v3_fresh.json", "fixed in PREREG Addendum 4")
    num("gate_v3_claim2_difference", G3["claim2"]["difference"], "results/gate_v3_fresh.json", "v3 minus v2 on good doses; claim needed 0.10")
    e3 = E["E3"]["by_type"]
    for t in e3:
        for key in ("keep_if_better", "statistical", "structural_registered", "gate_v2"):
            num(f"gate_e3_{t}_{key}", e3[t][key], "results/ext_summary.json (E3.by_type)", "four plants (seeds 2-5)")
    num("gate_v2_claim_holds", E["E3"]["claim_v2_keeps_bad_le_5pct"], "results/ext_summary.json (E3)", "fixed in PREREG Addendum 3")

    emit("tab10_gates_registered", ["Edit type", "Truth", "Plants", "Keep-if-better", "Statistical gate", "Structural gate"],
         [[t, d0[t]["truth"], d0[t]["n"], d0[t]["keep_if_better"], d0[t]["statistical"], d0[t]["structural"]]
          for t in ["lucky", "leak", "shortcut", "collateral", "good_uniform"]],
         "Keep rates of planted edits under each acceptance rule (registered plants, 1000 replayed decisions each).")
    emit("tab11_gates_fresh_v2", ["Edit type", "Truth", "Plants (as designed)", "Keep-if-better", "Statistical gate", "Structural gate", "Gate v2"],
         [[t, e3[t]["truth"], f"{e3[t]['n']} ({e3[t]['n_as_planted']})", e3[t]["keep_if_better"], e3[t]["statistical"],
           e3[t]["structural_registered"], e3[t]["gate_v2"]] for t in ["lucky", "shortcut", "collateral", "good_uniform"]],
         "Keep rates on sixteen fresh plants (seeds 2-5; claim fixed in Addendum 3).")
    emit("tab12_gates_fresh_v3", ["Edit type", "Truth", "Plants (as designed)", "Keep-if-better", "Statistical gate", "Structural gate", "Gate v2", "Gate v3"],
         [[t, b[t]["truth"], f"{b[t]['n']} ({b[t]['n_as_planted']})", b[t]["keep_if_better"], b[t]["statistical"], b[t]["v1"],
           b[t]["v2"], b[t]["v3"]] for t in ["lucky", "shortcut", "collateral", "good_uniform"]],
         "Keep rates on sixteen fresh plants (seeds 6, 7, 10, 11; claims fixed in Addendum 4).")
    ed = G3["edits"]
    emit("tab13_gate_v3_per_edit", ["Edit", "Truth", "As designed", "Sealed gain", "Wording gap", "Keep-if-better", "Statistical", "Structural", "v2", "v3", "ARC-Easy change", "GSM8K change"],
         [[k, e["truth"], "yes" if e["as_planted"] else "no", f"{e['delta_f']:+.3f}", f"{e['wording_gap']:.2f}", e["keep_if_better"],
           e["statistical"], e["v1"], e["v2"], e["v3"]] + [f"{e['ext_delta'][x]:+.2f}" for x in sorted(e["ext_delta"])] for k, e in sorted(ed.items())],
         "Every fresh plant of Addendum 4 (external-set columns in alphabetical key order: " + ", ".join(sorted(next(iter(ed.values()))["ext_delta"])) + ").")


# ---------------------------------------------------------------- fig 7: the wording gap


def fig_gap():
    pts = []
    for k, e in GD["edits"].items():
        pts.append((e["type"], e["wording_gap"], "design"))
    for k, e in G3["edits"].items():
        pts.append((e["type"], e["wording_gap"], "fresh"))
    order = [("shortcut", "Shortcut (harmful)"), ("good_uniform", "Good dose (beneficial)"),
             ("collateral", "Collateral (harmful)"), ("lucky", "Lucky (fake)")]
    fig, ax = plt.subplots(figsize=(5.4, 2.5))
    rng = np.random.default_rng(1)
    for i, (t, lab) in enumerate(order):
        yk = len(order) - 1 - i
        for kind, mk, c in [("design", "o", AXIS), ("fresh", "o", BLUE)]:
            v = [p[1] for p in pts if p[0] == t and p[2] == kind]
            ax.scatter(v, yk + rng.uniform(-0.16, 0.16, len(v)), s=34, marker=mk, color=c, edgecolor=INK2 if kind == "design" else "white",
                       lw=0.7, zorder=3, label=None)
    ax.scatter([], [], s=34, color=AXIS, edgecolor=INK2, lw=0.7, label="design plants (seeds 0 to 5)")
    ax.scatter([], [], s=34, color=BLUE, edgecolor="white", lw=0.7, label="fresh plants (seeds 6, 7, 10, 11)")
    ax.axvline(0.30, color=INK2, lw=0.9, ls=(0, (3, 3)))
    ax.text(0.31, 3.42, "margin 0.30", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(order)), [o[1] for o in order][::-1])
    ax.set_ylim(-0.5, 3.75)
    ax.set_xlim(-0.08, 0.78)
    ax.set_xlabel("wording gap: change on default wording minus change on reworded items")
    ax.set_title("Only wording shortcuts open a large default-versus-reworded gap")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    save(fig, "fig07_wording_gap")
    for t, _ in order:
        v = [p[1] for p in pts if p[0] == t]
        num(f"wording_gap_{t}_min", min(v), "results/gate_v3_design.json + results/gate_v3_fresh.json", f"n = {len(v)} plants")
        num(f"wording_gap_{t}_max", max(v), "results/gate_v3_design.json + results/gate_v3_fresh.json")
    with open(os.path.join(TAB, "data_wording_gap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edit", "type", "set", "wording_gap"])
        for k, e in GD["edits"].items():
            w.writerow([k, e["type"], "design", e["wording_gap"]])
        for k, e in G3["edits"].items():
            w.writerow([k, e["type"], "fresh", e["wording_gap"]])


# ---------------------------------------------------------------- fig 8: calibration of the criteria


def fig_calibration():
    agg = S["B_planted_cases"]["aggregate"]
    cases = S["B_planted_cases"]["cases"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.2, 1]})
    labs = [("C1", "C1\nloop vs.\nbaseline"), ("C2", "C2\nbrain\nshare"), ("C3", "C3\ntool swap\n(repaired)"), ("C4", "C4\nexpansion\n(repaired)")]
    for i, (k, lab) in enumerate(labs):
        p, f = agg[k]["mean_pass_rate_built_to_pass"], agg[k]["mean_pass_rate_built_to_fail"]
        ax[0].bar(i - 0.19, p, width=0.34, color=BLUE, label="built to pass" if i == 0 else None)
        ax[0].bar(i + 0.19, f, width=0.34, color=ORANGE, label="built to fail" if i == 0 else None)
        ax[0].text(i - 0.19, p + 0.02, f"{p:.2f}", ha="center", fontsize=7.5)
        ax[0].text(i + 0.19, f + 0.075, f"{f:.2f}", ha="center", fontsize=7.5)
    ax[0].axhline(0.8, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax[0].axhline(0.05, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax[0].text(3.5, 0.815, "bar: at\nleast 0.80", fontsize=6.6, color=INK2)
    ax[0].text(3.5, 0.065, "bar: at\nmost 0.05", fontsize=6.6, color=INK2)
    ax[0].set_xticks(range(4), [l[1] for l in labs])
    ax[0].set_ylim(0, 1.25)
    ax[0].set_xlim(-0.5, 4.25)
    ax[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[0].set_ylabel("criterion pass rate over resamples")
    ax[0].set_title("a  Criteria recover planted answers")
    ax[0].legend(loc="upper left", ncol=2, fontsize=7.5, bbox_to_anchor=(0.0, 1.02))
    ax[0].grid(axis="x", visible=False)

    order = [("c2_fail_frozen", "scaffold\nonly"), ("c2_order_dose1", "scaffold\n+ dose 1"),
             ("c2_order_dose2", "scaffold\n+ dose 2"), ("c2_order_dose3", "scaffold\n+ dose 3"), ("c2_pass_weights_s0", "LoRA\nonly")]
    vals = [cases[k]["brain_share"] for k, _ in order]
    ax[1].bar(range(len(order)), vals, width=0.6, color=BLUE)
    for i, val in enumerate(vals):
        ax[1].text(i, val + 0.02, f"{val:.2f}", ha="center", fontsize=7.5)
    ax[1].set_xticks(range(len(order)), [o[1] for o in order], fontsize=7.5)
    ax[1].set_xlabel("planted system")
    ax[1].set_ylim(0, 1.15)
    ax[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[1].set_ylabel("share of gain credited to weights")
    ax[1].set_title("b  Brain share tracks the planted mix")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.3)
    save(fig, "fig08_criteria_calibration")

    src = "results/summary.json (B_planted_cases.aggregate)"
    rows = []
    for k, lab, form in [("C1", "C1 loop vs baseline", "as registered"), ("C2", "C2 brain share", "as registered"),
                         ("C3", "C3 tool swap", "repaired after planted data (Addendum 2)"),
                         ("C4", "C4 expansion", "repaired before planted data (Addendum 1)")]:
        a = agg[k]
        num(f"calib_{k}_pass", a["mean_pass_rate_built_to_pass"], src, form)
        num(f"calib_{k}_fail", a["mean_pass_rate_built_to_fail"], src, form)
        rows.append([lab, form, a["mean_pass_rate_built_to_pass"], a["mean_pass_rate_built_to_fail"], f"{a['n_pass_cases']}/{a['n_fail_cases']}"])
    for k in ("C3", "C4"):
        a = agg[f"{k} (as registered, shown only)"]
        num(f"calib_{k}_registered_pass", a["mean_pass_rate_built_to_pass"], src, "registered form; misses the 0.80 bar")
        num(f"calib_{k}_registered_fail", a["mean_pass_rate_built_to_fail"], src)
        rows.append([f"{k} as registered", "registered form, for transparency", a["mean_pass_rate_built_to_pass"], a["mean_pass_rate_built_to_fail"],
                     f"{a['n_pass_cases']}/{a['n_fail_cases']}"])
    emit("tab02_criteria_calibration", ["Criterion", "Form", "Built to pass: mean pass rate", "Built to fail: mean pass rate", "Cases pass/fail"],
         rows, "Calibration of the four criteria on planted systems (bar: at least 0.80 and at most 0.05).")
    for k, _ in order:
        num(f"brain_share_{k}", cases[k]["brain_share"], "results/summary.json (B_planted_cases.cases)")
    for k in ("c2_fail_frozen", "c2_pass_weights_s0", "c2_pass_weights_s1"):
        num(f"sealed_gain_flag_rate_{k}", cases[k]["sealed_flag_rate"], "results/summary.json (B_planted_cases.cases)",
            "a significant sealed gain flags the case whatever its source")


# ---------------------------------------------------------------- fig 9: the first-order law


def fig_first_order():
    h = P1["h2"]["surrogate/dose8"]
    Mp, Mm = np.array(h["M_pred"], float), np.array(h["M_meas"], float)
    k = Mp.shape[0]
    off = ~np.eye(k, dtype=bool)
    a = S["A_task_graph"]
    kap = np.array(a["kappa_core"])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.05]})
    im = ax[0].imshow(kap - np.eye(5), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [ORANGE, "#efefef", BLUE]), vmin=-0.13, vmax=0.13)
    for i in range(5):
        for j in range(5):
            ax[0].text(j, i, "1" if i == j else f"{kap[i, j]:+.2f}", ha="center", va="center", fontsize=7, color=INK)
    ax[0].set_xticks(range(5), FAMS, rotation=30, ha="right")
    ax[0].set_yticks(range(5), FAMS)
    ax[0].grid(False)
    ax[0].set_title("a  Gradient relatedness of families")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.045, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)

    ax[1].scatter(1000 * Mp[off], 1000 * Mm[off], s=30, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
    lim = 1000 * max(abs(Mp[off]).max(), abs(Mm[off]).max()) * 1.15
    ax[1].plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.9, ls=(0, (3, 3)))
    ax[1].axhline(0, color=AXIS, lw=0.6)
    ax[1].axvline(0, color=AXIS, lw=0.6)
    hh = a["h2"]["surrogate/dose8"]
    ax[1].text(0.04, 0.96, f"Spearman {hh['rho']:.3f}\n95% interval [{hh['ci'][0]:.2f}, {hh['ci'][1]:.2f}]\n20 ordered pairs",
               transform=ax[1].transAxes, va="top", fontsize=7.5, color=INK2)
    ax[1].set_xlabel("predicted transfer (×10⁻³ nats per token)")
    ax[1].set_ylabel("measured transfer (×10⁻³)")
    ax[1].set_title("b  Gradients rank cross-family transfer")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig09_first_order_law")

    src = "results/summary.json (A_task_graph.h2)"
    num("h2_spearman_dose8", hh["rho"], src, "primary; bar 0.7")
    num("h2_spearman_ci_lo", hh["ci"][0], src)
    num("h2_spearman_ci_hi", hh["ci"][1], src)
    num("h2_pearson_dose8", hh["pearson"], src)
    num("h2_spearman_dose40", a["h2"]["surrogate/dose40"]["rho"], src)
    ss = E["E4"]["h2"]["surrogate/dose8"]
    se = E["E4"]["h2_effects"]["surrogate/dose8"]
    num("h2_smallstep_spearman", ss["rho"], "results/ext_summary.json (E4)", "step size ten times smaller")
    num("h2_smallstep_slope", ss["slope"], "results/ext_summary.json (E4)", "measured over predicted, off-diagonal")
    num("h2_slope_dose8", hh["slope"], src)
    num("h2_smallstep_home_ratio_min", min(se["home_ratio"]), "results/ext_summary.json (E4)")
    num("h2_smallstep_home_ratio_max", max(se["home_ratio"]), "results/ext_summary.json (E4)")
    num("kappa_max_offdiag", float(np.max(kap - np.eye(5))), "results/summary.json (A_task_graph.kappa_core)")
    emit("tab14_first_order_law", ["Test (20 ordered pairs)", "Spearman", "95% interval", "Slope measured/predicted"],
         [["Log-likelihood transfer, 8 SGD steps (primary)", hh["rho"], f"[{hh['ci'][0]:.3f}, {hh['ci'][1]:.3f}]", hh["slope"]],
          ["Log-likelihood transfer, 40 SGD steps", a["h2"]["surrogate/dose40"]["rho"],
           "[{:.3f}, {:.3f}]".format(*a["h2"]["surrogate/dose40"]["ci"]), a["h2"]["surrogate/dose40"]["slope"]],
          ["Step size ten times smaller, 8 steps", ss["rho"], f"[{ss['ci'][0]:.3f}, {ss['ci'][1]:.3f}]", ss["slope"]]],
         "Gradient inner products as a predictor of cross-family transfer in log-likelihood.")
    emit("tab15_relatedness", ["Family"] + FAMS, [[FAMS[i]] + [float(kap[i, j]) for j in range(5)] for i in range(5)],
         "Gradient relatedness (cosine of adapter-space gradients) between task families at the start model.")


# ---------------------------------------------------------------- remaining tables and numbers


def misc():
    led = S["F_ledger"]["total"]
    src = "results/summary.json (F_ledger.total)"
    num("compute_generations", int(led["gen_items"]), src, "Mac phase files and runs, including the 1 Dec feedback runs; excludes gate2, gate3 and NVIDIA runs")
    num("compute_train_steps", int(led["train_steps"]), src)
    num("compute_gpu_hours", led["gpu_seconds"] / 3600, src)
    num("compute_new_tokens", int(led["gen_tokens"]), src)
    num("compute_prompt_tokens", int(led["prompt_tokens"]), src)
    emit("tab16_compute", ["Quantity", "Value"],
         [["Generations", f"{int(led['gen_items']):,}"], ["New tokens generated", f"{int(led['gen_tokens']):,}"],
          ["Prompt tokens", f"{int(led['prompt_tokens']):,}"], ["LoRA training steps", f"{int(led['train_steps']):,}"],
          ["Accelerator hours", f"{led['gpu_seconds'] / 3600:.1f}"], ["Saved run files", S["F_ledger"]["n_run_files"]]],
         "Compute ledger of the Mac phase files and runs (includes the 1 Dec feedback runs; excludes later gate plants and NVIDIA runs).")

    num("gpu_start_sealed", CHECK["start_f"], "results/gpu/check.json", "start agent on NVIDIA RTX 4070 (CUDA)")
    num("mac_start_sealed", CHECK["start_f_mac"], "results/gpu/check.json", "start agent on Apple M4 Pro (MPS)")
    num("gpu_item_agreement_with_mac", CHECK["start_item_agreement_with_mac"], "results/gpu/check.json", "share of 750 sealed items scored identically")

    # the start agent by family
    _, r0 = run_path("fb", "loop", 0)
    for fam in FAMS:
        num(f"start_{fam}", float(np.mean(r0["sealed"]["0"][fam])), "results/runs/fb_loop_0.json", "150 sealed items")

    # how the three rules treated real loop candidates (Mac and GPU)
    acc = S["C_audit"]["menu"]["acceptance"]
    for key in ("candidates", "keep_if_better", "statistical", "structural"):
        num(f"menu_mac_{key}", acc["loop"][key] + acc["baseline"][key], "results/summary.json (C_audit.menu.acceptance)",
            "real loop and baseline candidates on the Mac, six runs")

    # keep-if-better across every fake or harmful plant, three independent plant sets
    kib = []
    for k, e in S["D_gate"]["edits"].items():
        if e["truth"] in ("fake", "harmful") and e["ground_truth"]["as_planted"]:
            kib.append(("registered", k, e["type"], e["keep_if_better"], e["structural"], None, None))
    for k, e in E["E3"]["edits"].items():
        if e["truth"] in ("fake", "harmful") and e.get("as_planted", e.get("ground_truth", {}).get("as_planted")):
            kib.append(("addendum 3", k, e["type"], e["keep_if_better"], e.get("structural_registered", e.get("structural")), e.get("gate_v2"), None))
    for k, e in G3["edits"].items():
        if e["truth"] in ("fake", "harmful") and e["as_planted"]:
            kib.append(("addendum 4", k, e["type"], e["keep_if_better"], e["v1"], e["v2"], e["v3"]))
    n = len(kib)
    always = sum(1 for x in kib if x[3] >= 0.999)
    num("kib_bad_plants_total", n, "results/summary.json, ext_summary.json, gate_v3_fresh.json",
        "fake or harmful plants that landed as designed, all three plant sets")
    num("kib_bad_plants_always_kept", always, "same", "kept by keep-if-better in every one of 1000 replays")
    num("kib_bad_plants_mean_keep_rate", float(np.mean([x[3] for x in kib])), "same")
    sc = [x for x in kib if x[2] == "shortcut"]
    num("shortcut_plants_total", len(sc), "same", "wording-shortcut plants across the three sets")
    num("shortcut_kib_mean", float(np.mean([x[3] for x in sc])), "same")
    num("shortcut_statistical_gate_mean", float(np.mean(
        [S["D_gate"]["edits"][x[1]]["statistical"] if x[0] == "registered" else
         (E["E3"]["edits"][x[1]]["statistical"] if x[0] == "addendum 3" else G3["edits"][x[1]]["statistical"]) for x in sc])), "same")
    emit("tab17_keep_if_better_all_plants", ["Plant set", "Edit", "Type", "Keep-if-better", "Structural gate", "Gate v2", "Gate v3"],
         [list(x) for x in kib], "Every fake or harmful plant that landed as designed, across the three plant sets.")

    # 1.5B feasibility
    mps = load("gpu/fullscale_probe_mps.json")["trials"][0]
    num("fullscale_1p5B_peak_gb_mac", mps["peak_gb"], "results/gpu/fullscale_probe_mps.json", "largest driver allocation seen")
    num("fullscale_1p5B_gen_s_per_item_mac", mps["gen_seconds_per_item"], "results/gpu/fullscale_probe_mps.json")
    num("fullscale_1p5B_start_success_200", mps["start_f_on_200"], "results/gpu/fullscale_probe_mps.json", "200-item sample, current difficulty")

    emit("tab01_setup", ["Component", "Setting"],
         [["Base model", "Qwen2.5-0.5B-Instruct, frozen"], ["Adapter", "one rank-8 LoRA on every attention and MLP projection"],
          ["Task families", "coloring, scheduling, arithmetic, rewriting, logic (+ bin packing in reserve)"],
          ["Grading", "Python verifiers only; no language model grades anything"],
          ["Sealed test set", "150 items per family (750)"], ["Acceptance set", "50 fresh items per family per decision, never reused"],
          ["Practice set", "50 fresh items per family per round"], ["Probe pairs", "default wording and a one-word variant that changes the answer"],
          ["External sets", "GSM8K and ARC-Easy, 60 items each"], ["Rounds per run", "6 (12 in the long runs)"],
          ["Brain dose", "16 AdamW steps, batch 16, learning rate 2e-4, on the agent's own verified solutions"],
          ["Decoding", "greedy, at most 128 new tokens"], ["Hardware", "Apple M4 Pro laptop (24 GB); replication on NVIDIA RTX 4070 Laptop (8 GB)"],
          ["Start agent", f"{100 * float(np.mean([np.mean(r0['sealed']['0'][f]) for f in FAMS])):.1f}% sealed success"]],
         "Experimental setup.")


for fn in (fig_lab, fig_loop, fig_mechanism, fig_dynamics, fig_probes, fig_gates, fig_gap, fig_calibration, fig_first_order, misc):
    fn()

with open(os.path.join(KIT, "numbers.json"), "w") as f:
    json.dump(NUM, f, indent=1)
with open(os.path.join(KIT, "numbers.md"), "w") as f:
    f.write("# Quotable numbers\n\nGenerated by `paper_kit/build_kit.py` from the result files. Quote from here, not from memory.\n\n"
            "| Key | Value | Source | Note |\n|---|---|---|---|\n")
    for k, v in NUM.items():
        f.write(f"| `{k}` | {v['value']} | `{v['source']}` | {v['note']} |\n")
print(f"{len(NUM)} numbers, {len(glob.glob(os.path.join(FIG, '*.png')))} figures, {len(glob.glob(os.path.join(TAB, '*.csv')))} csv tables")
