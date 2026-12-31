"""
How the cost of the Grover hash-inverter grows with the hash width n, and what that means
for real hardware.

  ./qenv/bin/python scaling.py            # tables + results/scaling.json

For each n it builds the circuit in Qiskit and rewrites it into CNOT + 1-qubit gates twice:
  * all-to-all   every qubit can talk to every other (trapped ions: IonQ, AQT)
  * square grid  qubits only talk to neighbours, so the compiler inserts SWAPs
                 (superconducting chips: Rigetti, IQM)

Success under noise is estimated with a "global depolarizing" formula, checked first against
the exact 4-bit density-matrix simulation:
    F = (1-p2)^G2 * (1-p1)^G1 * (1-pr)^k        chance that no error happened at all
    P = F * P_ideal + (1 - F) * M / N             otherwise the answer is a random guess
"""
import json
import math
import os
import time
import warnings

warnings.filterwarnings("ignore")

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

from grover_n import make_hash

HERE = os.path.dirname(os.path.abspath(__file__))
BASIS = ["cx", "rz", "sx", "x"]
PRESETS = {"trapped-ion class": (0.0002, 0.004, 0.004),      # (p1, p2, readout)
           "superconducting class": (0.001, 0.010, 0.020)}


def grover_qc(n, y, iters, ancilla=True, fixed=None):
    """Grover circuit for the n-bit hash.  `fixed` = {bit: 0/1} input bits set classically
    (not in superposition); gates that touch a fixed bit simplify or disappear."""
    fixed = fixed or {}
    qin = [b for b in range(n) if b not in fixed]
    k = len(qin)
    IN = {b: j for j, b in enumerate(qin)}
    OUT = list(range(k, k + n))
    ANC = k + n
    qc = QuantumCircuit(k + n + (1 if ancilla else 0))

    def xor_in(b, t):
        if b in IN:
            qc.cx(IN[b], t)
        elif fixed[b]:
            qc.x(t)

    def and_in(a, b, t):
        if a in IN and b in IN:
            qc.ccx(IN[a], IN[b], t)
        elif a in IN:
            if fixed[b]:
                qc.cx(IN[a], t)
        elif b in IN:
            if fixed[a]:
                qc.cx(IN[b], t)
        elif fixed[a] and fixed[b]:
            qc.x(t)

    def compute():
        for i in range(n):
            xor_in(i, OUT[i]); xor_in((i + 1) % n, OUT[i]); and_in((i + 2) % n, (i + 3) % n, OUT[i])
        for i in range(n):
            if i % 2 == 1:
                qc.x(OUT[i])

    def flips():
        for i in range(n):
            if not (y >> i) & 1:
                qc.x(OUT[i])

    inq = list(range(k))
    qc.h(inq)
    if ancilla:
        qc.x(ANC); qc.h(ANC)
    for _ in range(iters):
        compute(); flips()
        if ancilla:
            qc.mcx(OUT, ANC)
        else:
            qc.h(OUT[-1]); qc.mcx(OUT[:-1], OUT[-1]); qc.h(OUT[-1])
        flips(); compute()
        qc.h(inq); qc.x(inq)
        if k == 1:
            qc.z(inq[0])
        else:
            qc.h(inq[-1]); qc.mcx(inq[:-1], inq[-1]); qc.h(inq[-1])
        qc.x(inq); qc.h(inq)
    return qc


def grid_for(nq):
    rows = math.ceil(math.sqrt(nq))
    return CouplingMap.from_grid(rows, math.ceil(nq / rows))


def count(qc, grid=False, level=3):
    t = transpile(qc, basis_gates=BASIS, coupling_map=grid_for(qc.num_qubits) if grid else None,
                  optimization_level=level, seed_transpiler=7)
    ops = t.count_ops()
    return {"g2": ops.get("cx", 0), "g1": ops.get("sx", 0) + ops.get("x", 0),
            "depth2": t.depth(lambda i: i.operation.num_qubits == 2)}


def opt_iters(N, M=1):
    return max(1, round(math.pi / 4 * math.sqrt(N / M) - 0.5))


def ideal_p(k_iters, N, M=1):
    th = math.asin(math.sqrt(M / N))
    return math.sin((2 * k_iters + 1) * th) ** 2


def noisy_p(p_ideal, g2, g1, k_meas, N, preset, M=1):
    p1, p2, pr = PRESETS[preset]
    F = (1 - p2) ** g2 * (1 - p1) ** g1 * (1 - pr) ** k_meas
    return F * p_ideal + (1 - F) * M / N, F


def shots_for_5sigma(p, base):
    """Shots so the answer's bar sits 5 standard deviations above a random guess."""
    if p <= base:
        return math.inf
    return math.ceil(25 * base * (1 - base) / (p - base) ** 2)


def unique_target(n):
    H = make_hash(n)
    pre = {}
    for x in range(1 << n):
        pre.setdefault(H(x), []).append(x)
    y = next(h for h in sorted(pre) if len(pre[h]) == 1)
    return y, pre[y][0]


# ---------------------------------------------------------------------------------------
def validate_on_4bit():
    """Compare the formula with the exact density-matrix simulation of the 4-bit circuit."""
    from grover_core import NOISE_PRESETS, add_noise, exact_distribution, to_native
    rows = []
    for k_it in (1, 2, 3):
        native, st = to_native(0x6, k_it)
        for name in PRESETS:
            p1, p2, pr = NOISE_PRESETS[name]
            exact = exact_distribution(add_noise(native, p1, p2, pr))[0x8]
            est, _ = noisy_p(ideal_p(k_it, 16), st["two_qubit_gates"], st["one_qubit_gates"], 4, 16, name)
            rows.append({"iters": k_it, "preset": name, "exact": exact, "estimate": est})
    return rows


def full_search_table():
    rows = []
    for n in (2, 3, 4, 5, 6, 7, 8):
        y, _ = unique_target(n)
        N = 1 << n
        it = opt_iters(N)
        t0 = time.time()
        a2a = count(grover_qc(n, y, it))
        grid = count(grover_qc(n, y, it), grid=True)
        one = count(grover_qc(n, y, 1))
        rows.append({"n": n, "qubits": 2 * n + 1, "inputs": N, "iters": it,
                     "p_ideal": ideal_p(it, N), "per_iter_g2": one["g2"],
                     "g2_all_to_all": a2a["g2"], "g1_all_to_all": a2a["g1"],
                     "g2_grid": grid["g2"], "g1_grid": grid["g1"], "secs": round(time.time() - t0, 1)})
        print(f"  n={n} done ({rows[-1]['secs']}s)", flush=True)
    return rows


def hybrid_table(n=8):
    """Fix the top n-k input bits classically, Grover over the remaining k.  2^(n-k) circuits,
    exactly one of which contains the answer.  Gate counts averaged over 8 sample guesses."""
    y, sol = unique_target(n)
    rows = []
    for k in (2, 3, 4, 5, 6, 8):
        N = 1 << k
        it = opt_iters(N)
        n_circ = 1 << (n - k)
        guesses = sorted({sol >> k} | set(range(0, n_circ, max(1, n_circ // 8))))[:8]
        a2a, grid = [], []
        for g in guesses:
            fixed = {b: (g >> (b - k)) & 1 for b in range(k, n)}
            qc = grover_qc(n, y, it, fixed=fixed)
            a2a.append(count(qc))
            grid.append(count(qc, grid=True))
        avg = lambda xs, key: sum(x[key] for x in xs) / len(xs)
        row = {"k": k, "fixed_bits": n - k, "circuits": n_circ, "qubits": k + n + 1, "iters": it,
               "p_ideal": ideal_p(it, N), "baseline": 1 / N,
               "g2_all_to_all": avg(a2a, "g2"), "g1_all_to_all": avg(a2a, "g1"),
               "g2_grid": avg(grid, "g2"), "g1_grid": avg(grid, "g1")}
        for name, key in (("trapped-ion class", "all_to_all"), ("superconducting class", "grid")):
            p, F = noisy_p(row["p_ideal"], row[f"g2_{key}"], row[f"g1_{key}"], k, N, name)
            row[f"p_{name}"] = p
            row[f"F_{name}"] = F
            row[f"shots5s_{name}"] = shots_for_5sigma(p, 1 / N)
        rows.append(row)
        print(f"  k={k} done", flush=True)
    return rows


def partial_table(n=8):
    """Full n-bit search, but stop after fewer iterations than optimal."""
    y, _ = unique_target(n)
    N = 1 << n
    rows = []
    for it in (1, 2, 3, 6, opt_iters(N)):
        a2a, grid = count(grover_qc(n, y, it)), count(grover_qc(n, y, it), grid=True)
        row = {"iters": it, "p_ideal": ideal_p(it, N), "baseline": 1 / N,
               "g2_all_to_all": a2a["g2"], "g1_all_to_all": a2a["g1"],
               "g2_grid": grid["g2"], "g1_grid": grid["g1"]}
        for name, key in (("trapped-ion class", "all_to_all"), ("superconducting class", "grid")):
            p, F = noisy_p(row["p_ideal"], row[f"g2_{key}"], row[f"g1_{key}"], n, N, name)
            row[f"p_{name}"], row[f"F_{name}"] = p, F
            row[f"shots5s_{name}"] = shots_for_5sigma(p, 1 / N)
        rows.append(row)
    return rows


def make_scaling_figures(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from make_figures import BLUE, ORANGE, INK, MUTED, NEUTRAL, SHADE, SURFACE, save

    # --- 08: gate count vs hash width, against the error budget ---------------------------------
    full = data["full"]
    ns = [r["n"] for r in full]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    for p, lab in ((0.004, "0.4% error (trapped-ion class)"),
                   (0.010, "1% error (superconducting class)")):
        ax.axhline(1 / p, color=NEUTRAL, lw=1.2, ls=(0, (4, 3)))
        ax.text(8.85, 1 / p * 1.07, f"{1 / p:.0f} gates: ~1 run in 3 error-free at {lab}",
                fontsize=8.5, color=MUTED, va="bottom", ha="right")
    ax.plot(ns, [r["g2_grid"] for r in full], color=ORANGE, lw=2, marker="o", ms=6)
    ax.plot(ns, [r["g2_all_to_all"] for r in full], color=BLUE, lw=2, marker="o", ms=6)
    ax.text(8.15, full[-1]["g2_grid"], "neighbour-only chip\n(Rigetti, IQM)", va="center", fontsize=9)
    ax.text(8.15, full[-1]["g2_all_to_all"], "all-to-all\n(IonQ, AQT)", va="center", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(20, 14000); ax.set_xlim(1.8, 9.6)
    ax.set_xticks(ns); ax.set_xticklabels([f"{r['n']}-bit\n{r['qubits']} qubits\n{r['iters']} iter." for r in full],
                       fontsize=8.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("two-qubit gates for a full Grover search")
    ax.set_title("Gate count grows like n · √(2ⁿ); today's error rates tolerate a few hundred gates",
                 loc="left", fontsize=12)
    save(fig, "08_scaling.png")

    # --- 09: ways to attempt the 8-bit hash, measured by shots needed for a clear signal -----------
    par = {r["iters"]: r for r in data["partial"]}
    hyb = {r["k"]: r for r in data["hybrid"]}
    rows = [("Textbook: full search, 12 iterations", "1 circuit · 2,832 gates", par[12]),
            ("Full search, stop after 2 iterations", "1 circuit · 472 gates", par[2]),
            ("Full search, stop after 1 iteration", "1 circuit · 236 gates", par[1]),
            ("Fix 4 bits classically, search 4", "16 circuits · ~436 gates each", hyb[4]),
            ("Fix 5 bits classically, search 3", "32 circuits · ~238 gates each", hyb[3]),
            ("Fix 6 bits classically, search 2", "64 circuits · ~100 gates each", hyb[2])]
    CAP = 3e7
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axvspan(10000, CAP * 1.6, color=SHADE, zorder=0)
    ax.axvline(10000, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(10000 * 1.15, len(rows) - 0.35, "beyond 10,000 shots per circuit:\nnot practical",
            fontsize=8.5, color=MUTED, va="top")
    for i, (name, sub, r) in enumerate(rows[::-1]):
        for key, col, dy in (("trapped-ion class", BLUE, 0.13), ("superconducting class", ORANGE, -0.13)):
            v = r[f"shots5s_{key}"]
            v = CAP if (v is None or v == math.inf or v > CAP) else v
            hollow = v >= CAP
            ax.scatter(v, i + dy, s=70, zorder=3, color=SURFACE if hollow else col,
                       edgecolor=col, linewidth=2)
            ax.text(v * (0.82 if hollow else 1.25), i + dy, "out of reach" if hollow else f"{v:,.0f}",
                    va="center", ha="right" if hollow else "left", fontsize=8.5, color=INK)
        ax.text(-0.02, i, f"{name}\n{sub}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=9, color=INK, linespacing=1.3)
    ax.set_xscale("log"); ax.set_xlim(8, CAP * 1.6); ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("shots per circuit for a clear signal (answer 5σ above random guessing); fewer is better")
    ax.scatter([], [], color=BLUE, s=50, label="trapped-ion class (0.4% error, all-to-all)")
    ax.scatter([], [], color=ORANGE, s=50, label="superconducting class (1% error, neighbour-only)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    ax.set_title("Six ways to attempt the 8-bit hash on today's hardware\n\n", loc="left", fontsize=12)
    fig.subplots_adjust(left=0.33)
    save(fig, "09_8bit_strategies.png")


def _fmt_shots(v):
    return "never" if v == math.inf else ("> 10 million" if v > 1e7 else f"{v:,}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["figures"]:                       # redraw from saved numbers, no recompute
        make_scaling_figures(json.load(open(os.path.join(HERE, "results", "scaling.json"))))
        raise SystemExit
    print("validating the noise formula on 4 bits ...")
    val = validate_on_4bit()
    for r in val:
        print(f"  {r['iters']} iter  {r['preset']:<22} exact {r['exact']:6.1%}   formula {r['estimate']:6.1%}")
    print("full search, n = 2..8 ...")
    full = full_search_table()
    print(f"\n{'n':>2}{'qubits':>8}{'iters':>7}{'P ideal':>9}{'2q/iter':>9}"
          f"{'2q total (all-to-all)':>23}{'2q total (grid)':>17}")
    for r in full:
        print(f"{r['n']:>2}{r['qubits']:>8}{r['iters']:>7}{r['p_ideal']:>9.1%}{r['per_iter_g2']:>9}"
              f"{r['g2_all_to_all']:>23}{r['g2_grid']:>17}")
    print("8-bit, hybrid classical/quantum split ...")
    hyb = hybrid_table()
    print(f"\n{'k':>2}{'circuits':>10}{'qubits':>8}{'iters':>7}{'P ideal':>9}{'random':>8}"
          f"{'2q a2a':>8}{'2q grid':>9}{'P ion':>8}{'P sc':>8}{'5σ shots ion':>14}{'5σ shots sc':>13}")
    for r in hyb:
        print(f"{r['k']:>2}{r['circuits']:>10}{r['qubits']:>8}{r['iters']:>7}{r['p_ideal']:>9.1%}"
              f"{r['baseline']:>8.1%}{r['g2_all_to_all']:>8.0f}{r['g2_grid']:>9.0f}"
              f"{r['p_trapped-ion class']:>8.1%}{r['p_superconducting class']:>8.1%}"
              f"{_fmt_shots(r['shots5s_trapped-ion class']):>14}"
              f"{_fmt_shots(r['shots5s_superconducting class']):>14}")
    print("8-bit full search, stopped early ...")
    par = partial_table()
    print(f"\n{'iters':>5}{'P ideal':>9}{'random':>8}{'2q a2a':>8}{'2q grid':>9}{'P ion':>8}{'P sc':>8}"
          f"{'5σ shots ion':>15}{'5σ shots sc':>15}")
    for r in par:
        print(f"{r['iters']:>5}{r['p_ideal']:>9.2%}{r['baseline']:>8.2%}{r['g2_all_to_all']:>8}"
              f"{r['g2_grid']:>9}{r['p_trapped-ion class']:>8.2%}{r['p_superconducting class']:>8.2%}"
              f"{_fmt_shots(r['shots5s_trapped-ion class']):>15}"
              f"{_fmt_shots(r['shots5s_superconducting class']):>15}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "scaling.json"), "w") as fh:
        json.dump({"validation": val, "full": full, "hybrid": hyb, "partial": par}, fh, indent=2,
                  default=lambda v: None if v == math.inf else v)
    print("\nsaved results/scaling.json")
    make_scaling_figures(json.load(open(os.path.join(HERE, "results", "scaling.json"))))
