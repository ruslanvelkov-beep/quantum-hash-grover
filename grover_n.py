import math
from collections import Counter, defaultdict
from braket.circuits import Circuit
from braket.devices import LocalSimulator

def make_hash(n):
    RC = sum(1 << i for i in range(n) if i % 2 == 1)   # 0b..1010
    def H(x):
        b = [(x >> i) & 1 for i in range(n)]
        out = 0
        for i in range(n):
            hi = b[i] ^ b[(i+1) % n] ^ (b[(i+2) % n] & b[(i+3) % n])
            out |= hi << i
        return out ^ RC
    return H

def build(n, y, iters):
    IN, OUT, ANC = list(range(n)), list(range(n, 2*n)), 2*n
    RCbits = [i for i in range(n) if i % 2 == 1]
    def compute_H(c):
        for i in range(n):
            c.cnot(i, OUT[i]); c.cnot((i+1) % n, OUT[i])
            c.ccnot((i+2) % n, (i+3) % n, OUT[i])
        for i in RCbits: c.x(OUT[i])
    c = Circuit()
    for q in IN: c.h(q)
    c.x(ANC); c.h(ANC)
    for _ in range(iters):
        compute_H(c)
        for i in range(n):
            if not ((y >> i) & 1): c.x(OUT[i])
        c.x(ANC, control=OUT)
        for i in range(n):
            if not ((y >> i) & 1): c.x(OUT[i])
        compute_H(c)                      # uncompute
        for q in IN: c.h(q)
        for q in IN: c.x(q)
        c.h(n-1); c.x(n-1, control=IN[:-1]); c.h(n-1)
        for q in IN: c.x(q)
        for q in IN: c.h(q)
    return c

def gate_profile(c):
    prof = Counter(instr.operator.name for instr in c.instructions)
    return dict(prof), len(c.instructions), c.depth

if __name__ == "__main__":
  dev = LocalSimulator()
  for n in (4, 6, 8):
    H = make_hash(n)
    N = 1 << n
    preimg = defaultdict(list)
    for x in range(N): preimg[H(x)].append(x)
    # pick a target that has exactly one preimage if possible
    y = next((h for h in sorted(preimg) if len(preimg[h]) == 1), sorted(preimg)[0])
    M = len(preimg[y]); sols = preimg[y]
    iters = max(1, round(math.pi/4 * math.sqrt(N/M) - 0.5))
    prof, ninstr, depth = gate_profile(build(n, y, iters))
    print(f"\n===== n={n} bits  (N={N} inputs, {2*n+1} qubits) =====")
    print(f"  distinct outputs reachable: {len(preimg)}/{N}")
    print(f"  target y={y:0{ (n+3)//4 }X}  M(preimages)={M}  Grover iters={iters}")
    print(f"  circuit: {ninstr} gate-ops, depth={depth}")
    print(f"  gate profile (pre-decomposition): {prof}")
    # only run the search for 4 and 8 to show correctness + scaling
    if n in (4, 8):
        counts = dev.run(build(n, y, iters), shots=2000).result().measurement_counts
        marg = Counter()
        for bits, k in counts.items():
            marg[sum(int(bits[i]) << i for i in range(n))] += k
        top, topn = marg.most_common(1)[0]
        print(f"  Grover top candidate x={top:X} ({topn/2000:.1%}), H(x)={H(top):X}, "
              f"{'MATCH' if H(top)==y else 'MISMATCH'}  (true preimages={[f'{s:X}' for s in sols]})")
