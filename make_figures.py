"""
Generate every figure used in the write-up into ./figures/ (all computed locally, free).

  ./qenv/bin/python make_figures.py            # everything
  ./qenv/bin/python make_figures.py circuit    # only figures whose name contains "circuit"
  GROVER_THEME=dark ./qenv/bin/python make_figures.py   # dark versions into ./figures_dark/
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from grover_core import (H, IN, OUT, ANC, RC, NOISE_PRESETS, add_noise, build_logical,
                         exact_distribution, ideal_success, preimages, sample_counts, to_native)

HERE = os.path.dirname(os.path.abspath(__file__))
THEME = os.environ.get("GROVER_THEME", "light")
FIG = os.path.join(HERE, "figures_dark" if THEME == "dark" else "figures")
os.makedirs(FIG, exist_ok=True)

TARGET = 0x6
SOLUTION = preimages()[TARGET][0]          # 0x8

# palette: one accent for "the answer", neutral for everything else.  The dark theme uses the
# same hues stepped for a black surface (not an automatic inversion).
if THEME == "dark":
    BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
    INK, MUTED, GRID, NEUTRAL = "#efefef", "#9c9c9c", "#2a2a2a", "#5f6670"
    SURFACE, SHADE, GATE_X = "#000000", "#141414", "#6b7480"
    TINT = {"blue": "#0c1d30", "aqua": "#062720", "orange": "#2c1408", "gray": "#161616"}
else:
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b9bec6"
    SURFACE, SHADE, GATE_X = "#ffffff", "#f4f4f4", "#5b6470"
    TINT = {"blue": "#eaf3fd", "aqua": "#e6f8f4", "orange": "#fef0e9", "gray": "#f4f4f4"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.labelcolor": INK,
})
HEX = [f"{x:X}" for x in range(16)]


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def bars(ax, dist, title=None, ymax=1.0, annotate=True):
    colors = [ORANGE if x == SOLUTION else NEUTRAL for x in range(16)]
    ax.bar(range(16), dist, color=colors, width=0.72)
    ax.axhline(1 / 16, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xticks(range(16)); ax.set_xticklabels(HEX)
    ax.set_ylim(0, ymax); ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    if annotate:
        p = dist[SOLUTION]
        ax.text(SOLUTION, min(p + 0.03 * ymax, ymax * 0.93), f"{p:.0%}", ha="center",
                fontsize=10, fontweight="bold", color=INK)


# --------------------------------------------------------------------------
def fig_hash_map():
    pre = preimages()
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.axis("off")
    yx = lambda v: 15 - v
    for x in range(16):
        y = H(x)
        hit = (y == TARGET)
        ax.plot([0.12, 0.88], [yx(x), yx(y)], color=ORANGE if hit else NEUTRAL,
                lw=2.4 if hit else 1.1, zorder=3 if hit else 1, solid_capstyle="round")
    for v in range(16):
        ax.scatter(0.12, yx(v), s=330, color=ORANGE if v == SOLUTION else BLUE, zorder=4,
                   edgecolor=SURFACE, linewidth=2)
        ax.text(0.12, yx(v), f"{v:X}", color="white", ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=5)
        ax.text(0.03, yx(v), f"{v:04b}", color=MUTED, ha="right", va="center", fontsize=8,
                family="DejaVu Sans Mono")
        n = len(pre.get(v, []))
        face = ORANGE if v == TARGET else (BLUE if n else SURFACE)
        ax.scatter(0.88, yx(v), s=330, color=face, zorder=4,
                   edgecolor=SURFACE if n else NEUTRAL, linewidth=2 if n else 1.4)
        ax.text(0.88, yx(v), f"{v:X}", color="white" if n else NEUTRAL, ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=5)
        note = {0: "never produced", 1: "1 input"}.get(n, f"{n} inputs collide")
        ax.text(0.95, yx(v), note, color=INK if v == TARGET else MUTED, ha="left",
                va="center", fontsize=8)
    ax.text(0.12, 16.1, "input  x", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.88, 16.1, "output  H(x)", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.5, -1.3, f"The search problem: we are told the output is {TARGET:X} and must "
            f"find the input (answer: {SOLUTION:X}).", ha="center", fontsize=9.5, color=INK)
    ax.set_xlim(-0.12, 1.3); ax.set_ylim(-1.8, 16.8)
    save(fig, "01_hash_map.png")


# --------------------------------------------------------------------------
def fig_overview():
    fig, ax = plt.subplots(figsize=(12.5, 4.3))
    ax.axis("off"); ax.set_xlim(0, 12.5); ax.set_ylim(-0.2, 4.4)
    rows = [("input x\n4 qubits", 3.3, BLUE), ("output h\n4 qubits", 2.1, AQUA),
            ("ancilla\n1 qubit", 0.9, MUTED)]
    for label, y, col in rows:
        ax.plot([1.35, 12.2], [y, y], color=col, lw=2.2, zorder=1)
        ax.text(1.2, y, label, ha="right", va="center", fontsize=9, color=INK)

    def box(x, w, ylo, yhi, title, sub, col, tint):
        ax.add_patch(FancyBboxPatch((x, ylo), w, yhi - ylo, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=tint, ec=col, lw=1.4, zorder=3))
        ax.text(x + w / 2, yhi - 0.2, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", zorder=4)
        ax.text(x + w / 2, (ylo + yhi - 0.3) / 2, sub, ha="center", va="center", fontsize=7.8,
                color=MUTED, zorder=4, linespacing=1.25)

    box(1.55, 1.15, 2.75, 3.85, "Superpose", "H on each:\nall 16 inputs\nat once", BLUE, TINT["blue"])
    box(1.55, 1.15, 0.45, 1.35, "Prepare", "X, H  →  |−⟩", MUTED, TINT["gray"])
    box(3.25, 1.75, 1.75, 3.85, "1  Compute H(x)", "copies the hash of\nevery input into h", AQUA, TINT["aqua"])
    box(5.2, 1.75, 0.45, 2.45, "2  Mark", f"if h = {TARGET:X}: flip the\nsign of that branch", ORANGE, TINT["orange"])
    box(7.15, 1.75, 1.75, 3.85, "3  Uncompute", "same gates again:\nh returns to 0000", AQUA, TINT["aqua"])
    box(9.1, 1.6, 2.75, 3.85, "4  Diffusion", "reflect about the\naverage: marked\ninput grows", BLUE, TINT["blue"])
    box(11.0, 1.05, 2.75, 3.85, "Measure", "read x:\n4 classical\nbits", INK, TINT["gray"])
    # repetition bracket
    ax.plot([3.15, 3.15, 10.8, 10.8], [0.32, 0.2, 0.2, 0.32], color=INK, lw=1.2)
    ax.text(6.97, 0.02, "one Grover iteration  —  repeated 3 times for 16 inputs with one answer "
            "(≈ π/4 · √16)", ha="center", va="top", fontsize=9)
    ax.text(3.15, 4.12, "ORACLE  (steps 1–3): recognises the answer without revealing it",
            fontsize=9, color=MUTED)
    ax.plot([3.15, 8.9], [4.0, 4.0], color=NEUTRAL, lw=1)
    save(fig, "02_algorithm_overview.png")


# --------------------------------------------------------------------------
def _stage_circuits(y):
    from qiskit import QuantumCircuit, QuantumRegister
    def new():
        return QuantumCircuit(QuantumRegister(4, "x"), QuantumRegister(4, "h"),
                              QuantumRegister(1, "anc"))

    def compute(qc, labels=True):
        for i in range(4):
            qc.cx(IN[i], OUT[i]); qc.cx(IN[(i + 1) % 4], OUT[i])
            qc.ccx(IN[(i + 2) % 4], IN[(i + 3) % 4], OUT[i])
            if labels and i < 3:
                qc.barrier()
        if labels:
            qc.barrier()
        for i in range(4):
            if (RC >> i) & 1:
                qc.x(OUT[i])

    def mark(qc):
        for i in range(4):
            if not (y >> i) & 1:
                qc.x(OUT[i])
        qc.mcx(OUT, ANC)
        for i in range(4):
            if not (y >> i) & 1:
                qc.x(OUT[i])

    def diffusion(qc):
        qc.h(IN); qc.x(IN)
        qc.h(IN[3]); qc.mcx(IN[:3], IN[3]); qc.h(IN[3])
        qc.x(IN); qc.h(IN)

    prep = new(); prep.h(IN); prep.x(ANC); prep.h(ANC)
    comp = new(); compute(comp)
    mk = new(); mark(mk)
    dif = new(); diffusion(dif)
    full = new(); full.h(IN); full.x(ANC); full.h(ANC)
    full.barrier(label="1 compute H(x)"); compute(full, labels=False)
    full.barrier(label="2 mark"); mark(full)
    full.barrier(label="3 uncompute"); compute(full, labels=False)
    full.barrier(label="4 diffusion"); diffusion(full)
    return {"prep": prep, "compute": comp, "mark": mk, "diffusion": dif, "full": full}


STYLE = {"backgroundcolor": SURFACE, "textcolor": INK, "subtextcolor": MUTED, "linecolor": INK,
         "creglinecolor": MUTED, "barrierfacecolor": "#3a3a3a" if THEME == "dark" else "#bdbdbd",
         "gatetextcolor": "#ffffff",
         "displaycolor": {"h": (BLUE, "#ffffff"), "x": (GATE_X, "#ffffff"),
                          "cx": (AQUA, "#ffffff"), "ccx": (AQUA, "#ffffff"),
                          "mcx": (ORANGE, "#ffffff")},
         "fontsize": 12, "subfontsize": 10}


def fig_circuit():
    stages = _stage_circuits(TARGET)
    titles = {
        "prep": "Stage 0 — preparation: put x into an equal mix of all 16 values; set the ancilla to |−⟩",
        "compute": "Stage 1 — compute H(x) into the h wires.  One group per output bit:  "
                   "hᵢ = xᵢ ⊕ xᵢ₊₁ ⊕ (xᵢ₊₂ · xᵢ₊₃),  then ⊕ 1010",
        "mark": f"Stage 2 — mark: the big gate fires only when h = 0110 (= {TARGET:X}); "
                "the X gates turn the two 0-bits into 1s for the test",
        "diffusion": "Stage 4 — diffusion on x: H, X, 3-controlled Z, X, H  =  “reflect about the average”",
        "full": "One complete Grover iteration, as designed (9 qubits)",
    }
    for key, qc in stages.items():
        f = qc.draw("mpl", fold=-1, style=STYLE, plot_barriers=True)
        f.axes[0].set_title(titles[key], loc="left", fontsize=11 if key != "full" else 15,
                            color=INK, pad=14 if key != "full" else 30)
        save(f, f"03_circuit_{key}.png")


# --------------------------------------------------------------------------
def fig_amplification():
    ks = [0, 1, 2, 3, 4, 5]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey=True)
    for ax, k in zip(axes.flat, ks):
        dist = exact_distribution(build_logical(TARGET, k))
        note = {0: "all inputs equally likely", 3: "the best moment to measure",
                4: "too many: it swings back", 5: "and keeps falling"}.get(k, "")
        bars(ax, dist, f"after {k} iteration{'s' * (k != 1)}" + (f" — {note}" if note else ""))
    for ax in axes[-1]:
        ax.set_xlabel("measured input x (hex)")
    for ax in axes[:, 0]:
        ax.set_ylabel("probability")
    fig.suptitle(f"How Grover concentrates probability on the answer x = {SOLUTION:X} "
                 "(exact, noise-free; dashed line = random guessing, 6.25%)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "04_amplification.png")


# --------------------------------------------------------------------------
def fig_ideal_vs_noisy():
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 7.6), sharey=True, sharex=True)
    for r, (name, (p1, p2, pr)) in enumerate(NOISE_PRESETS.items()):
        for c, k in enumerate((1, 2, 3)):
            native, st = to_native(TARGET, k)
            dist = exact_distribution(add_noise(native, p1, p2, pr) if p2 else native)
            bars(axes[r, c], dist, f"{k} iteration{'s' * (k != 1)} · "
                 f"{st['two_qubit_gates']} two-qubit gates" if r == 0 else None)
            if c == 0:
                sub = "no errors" if not p2 else f"2-qubit error {p2:.1%}\nreadout error {pr:.1%}"
                axes[r, c].set_ylabel(f"{name}\n{sub}\n\nprobability", color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("measured input x (hex)")
    fig.suptitle("Same circuit, three levels of hardware quality (local density-matrix simulation)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "05_ideal_vs_noisy.png")


# --------------------------------------------------------------------------
def fig_success_vs_noise():
    p2s = [0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for k, col in zip((1, 2, 3), (BLUE, ORANGE, AQUA)):
        native, st = to_native(TARGET, k)
        ys = [exact_distribution(add_noise(native, p / 10, p, p))[SOLUTION] for p in p2s]
        ax.plot(p2s, ys, color=col, lw=2, marker="o", ms=5)
        ax.text(p2s[0] * 0.92, ys[0], f"{k} iter. · {st['two_qubit_gates']} gates", ha="right",
                va="center", fontsize=9, color=INK)
    ax.axhline(1 / 16, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(0.00003, 1 / 16 + 0.015, "random guessing (6.25%)", ha="left", fontsize=8.5, color=MUTED)
    for p, lab in ((0.004, "trapped-ion\nclass"), (0.01, "superconducting\nclass")):
        ax.axvline(p, color=NEUTRAL, lw=1)
        ax.text(p * 1.06, 0.97, lab, ha="left", va="top", fontsize=8.5, color=MUTED)
    ax.set_xscale("log"); ax.set_xlim(0.000028, 0.034); ax.set_ylim(0, 1)
    ax.set_xticks([0.0001, 0.001, 0.01]); ax.set_xticklabels(["0.01%", "0.1%", "1%"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("error probability per two-qubit gate  (1-qubit error = one tenth, readout error = same)")
    ax.set_ylabel(f"probability of measuring the right answer ({SOLUTION:X})")
    ax.set_title("More iterations help only while the hardware is good enough to survive the extra gates",
                 loc="left", fontsize=12)
    save(fig, "06_success_vs_noise.png")


# --------------------------------------------------------------------------
def fig_shots():
    p1, p2, pr = NOISE_PRESETS["trapped-ion class"]
    noisy = add_noise(to_native(TARGET, 2)[0], p1, p2, pr)
    exact = exact_distribution(noisy)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for ax, shots in zip(axes, (100, 1000, 10000)):
        counts = sample_counts(noisy, shots)
        freq = [counts.get(x, 0) / shots for x in range(16)]
        err = [1.96 * math.sqrt(max(f * (1 - f), 1e-9) / shots) for f in freq]
        bars(ax, freq, f"{shots:,} shots", ymax=0.75, annotate=False)
        ax.errorbar(range(16), freq, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        ax.scatter(range(16), exact, marker="_", s=120, color=BLUE, zorder=5, linewidths=2)
        ax.text(SOLUTION, freq[SOLUTION] + err[SOLUTION] + 0.03,
                f"{freq[SOLUTION]:.1%} ± {err[SOLUTION]:.1%}", ha="center", fontsize=9.5,
                fontweight="bold")
        ax.set_xlabel("measured input x (hex)")
    axes[0].set_ylabel("share of shots")
    fig.suptitle("What a result looks like: a histogram of shots.  Bars = one simulated run "
                 "(with 95% error bars); blue ticks = the true probabilities",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "07_shots.png")


FIGURES = {"hash_map": fig_hash_map, "overview": fig_overview, "circuit": fig_circuit,
           "amplification": fig_amplification, "ideal_vs_noisy": fig_ideal_vs_noisy,
           "success_vs_noise": fig_success_vs_noise, "shots": fig_shots}

if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, fn in FIGURES.items():
        if want in name:
            fn()
