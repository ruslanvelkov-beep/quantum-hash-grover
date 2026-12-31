"""
Draw one Grover iteration (n=4) with the three regions boxed and labeled.
Built directly in Qiskit (draw-only) so we can insert labeled barriers.

  python diagram_labeled.py            # target y=6, saves grover_n4_labeled.png
"""
import os
from qiskit import QuantumCircuit

HERE = os.path.dirname(os.path.abspath(__file__))
IN, OUT, ANC = [0, 1, 2, 3], [4, 5, 6, 7], 8

def compute_H(qc):
    for i in range(4):
        qc.cx(i, OUT[i]); qc.cx((i + 1) % 4, OUT[i]); qc.ccx((i + 2) % 4, (i + 3) % 4, OUT[i])
    qc.x(OUT[1]); qc.x(OUT[3])                      # round constant 0b1010

def build_labeled(y=6):
    qc = QuantumCircuit(9)
    # --- state prep ---
    for q in IN: qc.h(q)
    qc.x(ANC); qc.h(ANC)                            # ancilla -> |->

    qc.barrier(label="(1) ORACLE: compute H(x)")
    compute_H(qc)

    qc.barrier(label="(2) ORACLE: mark H(x)=y, then uncompute")
    for i in range(4):
        if not ((y >> i) & 1): qc.x(OUT[i])
    qc.mcx(OUT, ANC)                                # phase kickback onto |->
    for i in range(4):
        if not ((y >> i) & 1): qc.x(OUT[i])
    compute_H(qc)                                   # uncompute (self-inverse)

    qc.barrier(label="(3) DIFFUSION: amplify")
    for q in IN: qc.h(q)
    for q in IN: qc.x(q)
    qc.h(3); qc.mcx([0, 1, 2], 3); qc.h(3)          # multi-controlled Z
    for q in IN: qc.x(q)
    for q in IN: qc.h(q)
    return qc

if __name__ == "__main__":
    qc = build_labeled(y=6)
    path = os.path.join(HERE, "grover_n4_labeled.png")
    qc.draw("mpl", fold=-1).savefig(path, dpi=130, bbox_inches="tight")
    print(f"saved -> {path}  ({qc.num_qubits} qubits, {len(qc.data)} ops)")
