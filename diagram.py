"""
Visualize the quantum circuits.

  python diagram.py                 # ASCII (built-in Braket) for the n=4 oracle + save PNGs
  python diagram.py 4 1             # n=4, 1 Grover iteration -> ASCII + PNG
  python diagram.py 4 0 oracle      # just the oracle block (compute H + phase mark)

Two renderers:
  * ASCII  -> print(circuit), no extra deps.
  * PNG    -> convert Braket -> OpenQASM3 -> Qiskit -> matplotlib.
             (needs: pip install qiskit qiskit-qasm3-import matplotlib pylatexenc)
"""
import re, sys, os
from braket.circuits import Circuit
from braket.circuits.serialization import IRType
from grover_n import build

HERE = os.path.dirname(os.path.abspath(__file__))

def braket_to_qiskit(c):
    """Draw-only translation: Braket names -> OpenQASM stdgates, drop measurements."""
    from qiskit.qasm3 import loads
    src = c.to_ir(ir_type=IRType.OPENQASM).source
    src = src.replace("OPENQASM 3.0;", 'OPENQASM 3.0;\ninclude "stdgates.inc";')
    src = re.sub(r"\bccnot\b", "ccx", src)
    src = re.sub(r"\bcnot\b", "cx", src)
    src = "\n".join(l for l in src.splitlines()
                    if "= measure" not in l and not l.startswith("bit["))
    return loads(src)

def save_png(c, name):
    try:
        qc = braket_to_qiskit(c)
        path = os.path.join(HERE, name)
        qc.draw("mpl", fold=-1).savefig(path, dpi=130, bbox_inches="tight")
        print(f"  PNG saved -> {path}  ({qc.num_qubits} qubits, {len(qc.data)} gates)")
    except Exception as e:
        print(f"  PNG skipped ({type(e).__name__}: {e}). "
              f"Install: pip install qiskit qiskit-qasm3-import matplotlib pylatexenc")

def oracle_only(n=4):
    IN, OUT, ANC = list(range(n)), list(range(n, 2*n)), 2*n
    c = Circuit()
    for q in IN: c.h(q)
    c.x(ANC); c.h(ANC)
    for i in range(n):
        c.cnot(i, OUT[i]); c.cnot((i+1) % n, OUT[i]); c.ccnot((i+2) % n, (i+3) % n, OUT[i])
    for i in range(n):
        if i % 2 == 1: c.x(OUT[i])
    c.x(ANC, control=OUT)
    return c

if __name__ == "__main__":
    n     = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    mode  = sys.argv[3] if len(sys.argv) > 3 else ""

    if mode == "oracle" or iters == 0:
        c, label = oracle_only(n), f"oracle_n{n}"
    else:
        c, label = build(n, 1, iters), f"grover_n{n}_{iters}iter"

    print(f"=== ASCII diagram: {label} (depth={c.depth}) ===")
    print(c)
    save_png(c, f"{label}.png")
