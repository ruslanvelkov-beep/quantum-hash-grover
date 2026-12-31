"""
Shared building blocks for the 4-bit Grover hash-inversion pipeline.

  hash       H(x)                      classical reference
  circuits   build_logical(...)        the circuit as designed (Toffolis, multi-controlled X)
             to_native(...)            the same circuit rewritten into 1- and 2-qubit gates,
                                       which is what a real device (and a fair noise model) sees
  noise      add_noise(...)            depolarizing gate errors + readout errors
  running    exact_distribution(...)   exact probabilities over the 16 inputs, ideal or noisy
             sample_counts(...)        finite-shot sampling, like a real run

Everything here runs locally with the open-source Braket simulators
(`braket_sv` = state vector, `braket_dm` = density matrix with noise).
"""
import math
import warnings
from collections import Counter, defaultdict

from braket.circuits import Circuit, noises
from braket.devices import LocalSimulator

warnings.filterwarnings("ignore", category=DeprecationWarning)   # Qiskit's Python 3.9 notice

N_BITS = 4
RC = 0b1010                      # round constant XORed into the output


# ----------------------------------------------------------------------------
# 1. The hash
# ----------------------------------------------------------------------------
def H(x: int) -> int:
    """h_i = x_i XOR x_{i+1} XOR (x_{i+2} AND x_{i+3}), indices mod 4, then XOR 1010."""
    b = [(x >> i) & 1 for i in range(N_BITS)]
    out = 0
    for i in range(N_BITS):
        out |= (b[i] ^ b[(i + 1) % 4] ^ (b[(i + 2) % 4] & b[(i + 3) % 4])) << i
    return out ^ RC


def preimages() -> dict:
    """y -> list of x with H(x) = y."""
    table = defaultdict(list)
    for x in range(16):
        table[H(x)].append(x)
    return dict(table)


def optimal_iterations(n_solutions: int, n_inputs: int = 16) -> int:
    return max(1, round(math.pi / 4 * math.sqrt(n_inputs / n_solutions) - 0.5))


def ideal_success(iters: int, n_solutions: int = 1, n_inputs: int = 16) -> float:
    """Textbook Grover success probability: sin^2((2k+1) * theta)."""
    theta = math.asin(math.sqrt(n_solutions / n_inputs))
    return math.sin((2 * iters + 1) * theta) ** 2


# ----------------------------------------------------------------------------
# 2. Circuits.  Qubits 0-3 = input x, 4-7 = output register h, 8 = ancilla.
# ----------------------------------------------------------------------------
IN = [0, 1, 2, 3]
OUT = [4, 5, 6, 7]
ANC = 8


def _compute_H(c: Circuit) -> None:
    """Write H(x) into OUT.  Applying it twice erases it again (it is its own inverse)."""
    for i in range(4):
        c.cnot(IN[i], OUT[i])
        c.cnot(IN[(i + 1) % 4], OUT[i])
        c.ccnot(IN[(i + 2) % 4], IN[(i + 3) % 4], OUT[i])
    for i in range(4):
        if (RC >> i) & 1:
            c.x(OUT[i])


def _flip_zeros(c: Circuit, y: int) -> None:
    for i in range(4):
        if not (y >> i) & 1:
            c.x(OUT[i])


def build_logical(y: int, iters: int, ancilla: bool = True, measure: bool = True) -> Circuit:
    """
    Grover search for x with H(x) = y.

    ancilla=True   original 9-qubit design: the "is it y?" test flips an ancilla held in |->
                   (phase kickback) through a 4-controlled X.
    ancilla=False  8-qubit variant: the same phase flip done directly with a
                   3-controlled Z on the output register.  One qubit and roughly
                   20 two-qubit gates cheaper per iteration, identical results.
    """
    c = Circuit()
    for q in IN:
        c.h(q)
    if ancilla:
        c.x(ANC).h(ANC)
    for _ in range(iters):
        _compute_H(c)                               # oracle, part 1: compute
        _flip_zeros(c, y)                           # oracle, part 2: mark
        if ancilla:
            c.x(ANC, control=OUT)
        else:
            c.h(OUT[3]).x(OUT[3], control=OUT[:3]).h(OUT[3])
        _flip_zeros(c, y)
        _compute_H(c)                               # oracle, part 3: uncompute
        for q in IN:                                # diffusion
            c.h(q)
        for q in IN:
            c.x(q)
        c.h(IN[3]).x(IN[3], control=IN[:3]).h(IN[3])
        for q in IN:
            c.x(q)
        for q in IN:
            c.h(q)
    if measure:
        c.measure(IN)                               # only the answer register is read out
    return c


def _to_qiskit(y: int, iters: int, ancilla: bool):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(9 if ancilla else 8)

    def comp():
        for i in range(4):
            qc.cx(IN[i], OUT[i])
            qc.cx(IN[(i + 1) % 4], OUT[i])
            qc.ccx(IN[(i + 2) % 4], IN[(i + 3) % 4], OUT[i])
        for i in range(4):
            if (RC >> i) & 1:
                qc.x(OUT[i])

    def flips():
        for i in range(4):
            if not (y >> i) & 1:
                qc.x(OUT[i])

    qc.h(IN)
    if ancilla:
        qc.x(ANC)
        qc.h(ANC)
    for _ in range(iters):
        comp()
        flips()
        if ancilla:
            qc.mcx(OUT, ANC)
        else:
            qc.h(OUT[3]); qc.mcx(OUT[:3], OUT[3]); qc.h(OUT[3])
        flips()
        comp()
        qc.h(IN); qc.x(IN)
        qc.h(IN[3]); qc.mcx(IN[:3], IN[3]); qc.h(IN[3])
        qc.x(IN); qc.h(IN)
    return qc


def to_native(y: int, iters: int, ancilla: bool = True, measure: bool = True):
    """
    Rewrite the circuit using only CNOT + single-qubit gates (rz, sx, x), assuming
    every qubit can talk to every other one (true for trapped ions; superconducting
    chips need extra SWAPs on top of this).

    Returns (braket_circuit, stats) where stats has the gate counts that decide
    how well the circuit survives on hardware.
    """
    c, stats = _native_from_qiskit(_to_qiskit(y, iters, ancilla))
    if measure:
        c.measure(IN)
    return c, stats


LOCAL_DM_MAX = 12        # local density-matrix simulator: 13 qubits is the hard cap and already slow


def _native_from_qiskit(logical):
    """Transpile a Qiskit circuit to CNOT + rz/sx/x (all-to-all) and rebuild it in Braket."""
    from qiskit import transpile
    qc = transpile(logical, basis_gates=["cx", "rz", "sx", "x"],
                   optimization_level=3, seed_transpiler=7)
    c = Circuit()
    for inst in qc.data:
        name = inst.operation.name
        q = [qc.find_bit(b).index for b in inst.qubits]
        if name == "cx":
            c.cnot(q[0], q[1])
        elif name == "rz":
            c.rz(q[0], float(inst.operation.params[0]))
        elif name == "sx":
            c.v(q[0])
        elif name == "x":
            c.x(q[0])
        else:
            raise ValueError(f"unexpected gate {name}")
    ops = qc.count_ops()
    stats = {
        "qubits": qc.num_qubits,
        "two_qubit_gates": ops.get("cx", 0),
        "one_qubit_gates": ops.get("sx", 0) + ops.get("x", 0),   # rz is a free frame change
        "depth": qc.depth(),
        "two_qubit_depth": qc.depth(lambda i: i.operation.num_qubits == 2),
    }
    return c, stats


def build_native_n(n: int, y: int, iters: int, ancilla: bool = True, fixed: dict = None):
    """
    n-bit version (any n >= 2) of the same hash and Grover circuit, rewritten into native gates,
    WITHOUT measurement.  `fixed` = {bit: 0/1} input bits set classically instead of searched
    ("split" search); gates that touch a fixed bit simplify or disappear.
    Qubit layout: the k = n - len(fixed) searched input bits come first, as qubits 0..k-1 in
    increasing bit order, then the n output bits, then the helper qubit.
    """
    from scaling import grover_qc
    c, stats = _native_from_qiskit(grover_qc(n, y, iters, ancilla=ancilla, fixed=fixed))
    stats.update(n=n, k=n - len(fixed or {}))
    return c, stats


# ----------------------------------------------------------------------------
# 3. Noise
# ----------------------------------------------------------------------------
NOISE_PRESETS = {
    # name: (1-qubit gate error, 2-qubit gate error, readout error)  -- round, illustrative
    # numbers in the range vendors publish; replace with live calibration data before a QPU run.
    "ideal":                (0.0,    0.0,   0.0),
    "trapped-ion class":    (0.0002, 0.004, 0.004),
    "superconducting class": (0.001, 0.010, 0.020),
}


def add_noise(native: Circuit, p1: float, p2: float, p_readout: float, readout_qubits=None) -> Circuit:
    """
    Simple, transparent error model on a native-gate circuit:
      * after every x / sx gate : 1-qubit depolarizing with probability p1
      * after every CNOT        : 2-qubit depolarizing with probability p2
      * before measurement      : each answer qubit is misread with probability p_readout
    (rz is a software phase update on real hardware, so it is treated as error-free.)
    Idle decoherence (T1/T2) and crosstalk are NOT modelled -- real devices do a bit worse.
    """
    c = Circuit()
    for ins in native.instructions:
        name = ins.operator.name
        if name == "Measure":
            continue
        c.add_instruction(ins)
        t = list(ins.target)
        if name == "CNot" and p2:
            c.add_instruction(_noise(noises.TwoQubitDepolarizing(p2), t))
        elif name in ("X", "V") and p1:
            c.add_instruction(_noise(noises.Depolarizing(p1), t))
    if p_readout:
        for q in (IN if readout_qubits is None else readout_qubits):
            c.add_instruction(_noise(noises.BitFlip(p_readout), [q]))
    return c


def _noise(op, targets):
    from braket.circuits import Instruction
    return Instruction(op, targets)


# ----------------------------------------------------------------------------
# 4. Running locally
# ----------------------------------------------------------------------------
def _strip_measure(c: Circuit) -> Circuit:
    out = Circuit()
    for ins in c.instructions:
        if ins.operator.name != "Measure":
            out.add_instruction(ins)
    return out


def _is_noisy(c: Circuit) -> bool:
    return any(isinstance(i.operator, noises.Noise) for i in c.instructions)


def exact_distribution(c: Circuit, k: int = 4) -> list:
    """Exact probability of reading each value 0..2^k-1 on answer qubits 0..k-1 (no sampling
    noise).  Works with or without noise."""
    c = _strip_measure(c)
    c.probability(target=list(range(k)))
    probs = LocalSimulator("braket_dm" if _is_noisy(c) else "braket_sv").run(c, shots=0).result().values[0]
    # Braket orders the bitstring with qubit 0 first; our x has qubit 0 as the LOWEST bit.
    dist = [0.0] * (1 << k)
    for idx, p in enumerate(probs):
        bits = format(idx, f"0{k}b")
        dist[sum(int(bits[i]) << i for i in range(k))] += float(p)
    return dist


def counts_to_x(measurement_counts: dict, k: int = 4, high: int = 0) -> Counter:
    """Turn Braket's {'0001...': 812, ...} (qubit 0 first) into {x: shots}.  Reads the first k
    characters (answer qubits 0..k-1, qubit 0 = lowest bit); `high` holds classically fixed
    upper bits of a split search, so x = high * 2^k + measured."""
    out = Counter()
    for bits, cnt in measurement_counts.items():
        out[(high << k) | sum(int(bits[i]) << i for i in range(k))] += cnt
    return out


def sample_counts(c: Circuit, shots: int, k: int = 4, high: int = 0) -> Counter:
    """Finite-shot run, the same shape of result a QPU returns."""
    dev = LocalSimulator("braket_dm" if _is_noisy(c) else "braket_sv")
    return counts_to_x(dev.run(c, shots=shots).result().measurement_counts, k=k, high=high)


if __name__ == "__main__":
    pre = preimages()
    y = 0x6
    sols = pre[y]
    print(f"target y={y:X}  preimages={[f'{s:X}' for s in sols]}  "
          f"optimal iterations={optimal_iterations(len(sols))}\n")
    print(f"{'variant':<18}{'iters':>6}{'qubits':>8}{'2q gates':>10}{'2q depth':>10}"
          f"{'P(ideal)':>10}" + "".join(f"{k[:16]:>18}" for k in list(NOISE_PRESETS)[1:]))
    for anc in (True, False):
        for k in (1, 2, 3):
            native, st = to_native(y, k, ancilla=anc)
            row = [exact_distribution(native)[sols[0]]]
            for name, (p1, p2, pr) in list(NOISE_PRESETS.items())[1:]:
                row.append(exact_distribution(add_noise(native, p1, p2, pr))[sols[0]])
            print(f"{'9q (ancilla)' if anc else '8q (no ancilla)':<18}{k:>6}{st['qubits']:>8}"
                  f"{st['two_qubit_gates']:>10}{st['two_qubit_depth']:>10}{row[0]:>10.1%}"
                  + "".join(f"{v:>18.1%}" for v in row[1:]))
