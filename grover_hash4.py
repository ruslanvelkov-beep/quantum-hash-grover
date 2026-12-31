import math
from collections import Counter
from braket.circuits import Circuit
from braket.devices import LocalSimulator

# ----------------------------------------------------------------------
# 1) THE HASH (classical reference).  4-bit -> 4-bit, nonlinear.
#    bit0 = LSB. Confusion via AND terms, diffusion via XOR, + round const.
# ----------------------------------------------------------------------
RC = 0b1010
def H(x):
    x0, x1, x2, x3 = x & 1, (x >> 1) & 1, (x >> 2) & 1, (x >> 3) & 1
    h0 = x0 ^ x1 ^ (x2 & x3)
    h1 = x1 ^ x2 ^ (x3 & x0)
    h2 = x2 ^ x3 ^ (x0 & x1)
    h3 = x3 ^ x0 ^ (x1 & x2)
    return (h0 | (h1 << 1) | (h2 << 2) | (h3 << 3)) ^ RC

# ----------------------------------------------------------------------
# 2) Quantum oracle pieces. Qubits: 0-3 input x, 4-7 output H(x), 8 = |-> ancilla
# ----------------------------------------------------------------------
IN  = [0, 1, 2, 3]
OUT = [4, 5, 6, 7]
ANC = 8

def add_compute_H(c):
    # writes H(x) into OUT (OUT starts |0000>). Self-inverse as a block:
    # controls are only IN, targets only OUT, so all gates commute & square to identity.
    c.cnot(0, 4); c.cnot(1, 4); c.ccnot(2, 3, 4)          # h0
    c.cnot(1, 5); c.cnot(2, 5); c.ccnot(3, 0, 5)          # h1
    c.cnot(2, 6); c.cnot(3, 6); c.ccnot(0, 1, 6)          # h2
    c.cnot(3, 7); c.cnot(0, 7); c.ccnot(1, 2, 7)          # h3
    c.x(5); c.x(7)                                        # XOR round const 0b1010
    return c

def add_mark(c, y):
    # phase-flip iff OUT == y, via phase kickback onto |-> ancilla
    for i, q in enumerate(OUT):
        if not ((y >> i) & 1):
            c.x(q)                 # so that "all-ones" test matches y
    c.x(ANC, control=OUT)          # multi-controlled X -> phase kickback
    for i, q in enumerate(OUT):
        if not ((y >> i) & 1):
            c.x(q)
    return c

def add_diffusion(c):
    for q in IN: c.h(q)
    for q in IN: c.x(q)
    c.h(3); c.x(3, control=[0, 1, 2]); c.h(3)   # MCZ on the 4 input qubits
    for q in IN: c.x(q)
    for q in IN: c.h(q)
    return c

def build(y, iters):
    c = Circuit()
    for q in IN: c.h(q)            # uniform superposition over inputs
    c.x(ANC); c.h(ANC)            # ancilla -> |->
    for _ in range(iters):
        add_compute_H(c)
        add_mark(c, y)
        add_compute_H(c)          # == uncompute (involution) -> resets OUT to |0000>
        add_diffusion(c)
    return c

# ----------------------------------------------------------------------
# 3) Characterize the hash, then invert a chosen target with Grover
# ----------------------------------------------------------------------
table = {x: H(x) for x in range(16)}
from collections import defaultdict
preimg = defaultdict(list)
for x, h in table.items(): preimg[h].append(x)

print("Hash table  x -> H(x):")
print("  " + "  ".join(f"{x:X}->{table[x]:X}" for x in range(16)))
print(f"Outputs with >=1 preimage: {sorted(preimg)}")
print(f"Distinct outputs hit: {len(preimg)}/16  (so it is NOT a bijection => hash-like)")

TARGET = 0x6            # the y we want to invert
sols = preimg.get(TARGET, [])
M = len(sols)
N = 16
iters = max(1, round(math.pi / 4 * math.sqrt(N / M) - 0.5)) if M else 3
print(f"\nTarget y = {TARGET:X}; true preimages = {[f'{s:X}' for s in sols]} (M={M})")
print(f"Grover iterations used: {iters}")

dev = LocalSimulator()
counts = dev.run(build(TARGET, iters), shots=4000).result().measurement_counts

# marginalize over INPUT qubits (first 4 chars = q0..q3 = x0..x3)
marg = Counter()
for bits, n in counts.items():
    x = sum(int(bits[i]) << i for i in range(4))   # q0 is LSB (x0)
    marg[x] += n

print("\nGrover measurement distribution over inputs x (top 6):")
for x, n in marg.most_common(6):
    tag = "  <-- correct preimage" if x in sols else ""
    print(f"  x={x:X}  {n/4000:6.1%}  H(x)={H(x):X}{tag}")

top = marg.most_common(1)[0][0]
print(f"\nRESULT: Grover's top candidate x={top:X}, H({top:X})={H(top):X}, target={TARGET:X} "
      f"-> {'MATCH' if H(top)==TARGET else 'MISMATCH'}")
