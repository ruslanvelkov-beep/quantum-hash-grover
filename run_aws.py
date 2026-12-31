"""
Run the SAME Grover hash-inverter on any Braket backend by swapping one identifier.

  python run_aws.py local          # offline pure-Python sim (free)
  python run_aws.py sv1            # AWS on-demand state-vector sim  (needs AWS creds)
  python run_aws.py dm1            # AWS noisy density-matrix sim -> preview QPU noise
  python run_aws.py ionq           # real trapped-ion QPU  (COSTS MONEY, queues)
  python run_aws.py rigetti        # real superconducting QPU (COSTS MONEY, queues)

Cloud runs require:  pip install amazon-braket-sdk  +  `aws configure` with an IAM
identity allowed to use Braket, and a Braket-enabled S3 bucket in the device's region.
"""
import sys, math
from collections import Counter, defaultdict
from grover_n import make_hash, build          # reuse the verified circuit builder

# --- backends -------------------------------------------------------------
# ARNs/regions change over time; list live devices with:
#   from braket.aws import AwsDevice; AwsDevice.get_devices()
DEVICES = {
    "sv1":     "arn:aws:braket:::device/quantum-simulator/amazon/sv1",          # <=34 qubits
    "dm1":     "arn:aws:braket:::device/quantum-simulator/amazon/dm1",          # noisy, <=17 qubits
    "tn1":     "arn:aws:braket:::device/quantum-simulator/amazon/tn1",          # tensor-net, <=50
    "ionq":    "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-Enterprise-1",  # trapped ion
    "rigetti": "arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3",          # superconducting
    "iqm":     "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",              # superconducting
}

def get_device(name):
    if name == "local":
        from braket.devices import LocalSimulator
        return LocalSimulator(), False
    from braket.aws import AwsDevice
    return AwsDevice(DEVICES[name]), True

def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "local"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4     # keep n=4 for real QPUs!
    shots = int(sys.argv[3]) if len(sys.argv) > 3 else 1000

    H = make_hash(n); N = 1 << n
    preimg = defaultdict(list)
    for x in range(N): preimg[H(x)].append(x)
    y = next((h for h in sorted(preimg) if len(preimg[h]) == 1), sorted(preimg)[0])
    M = len(preimg[y]); iters = max(1, round(math.pi/4 * math.sqrt(N/M) - 0.5))
    circ = build(n, y, iters)

    dev, is_cloud = get_device(name)
    if is_cloud and name in ("ionq", "rigetti", "iqm"):
        print(f"WARNING: real QPU. Est. cost ~ $0.30/task + per-shot. IonQ ~$0.08/shot "
              f"=> {shots} shots ~= ${0.30 + shots*0.08:,.2f}. Rigetti ~$0.000425/shot "
              f"=> ~${0.30 + shots*0.000425:,.2f}. Circuit depth={circ.depth} (pre-decompose).")
        input("Press Enter to submit, Ctrl-C to abort... ")

    task = dev.run(circ, shots=shots)     # cloud tasks are async + may queue for hours
    counts = task.result().measurement_counts
    marg = Counter()
    for bits, k in counts.items():
        marg[sum(int(bits[i]) << i for i in range(n))] += k
    top, tn = marg.most_common(1)[0]
    print(f"[{name}] n={n} target y={y:X} iters={iters}: top x={top:X} ({tn/shots:.1%}), "
          f"H(x)={H(top):X}  {'MATCH' if H(top)==y else 'MISMATCH (noise?)'}")

if __name__ == "__main__":
    main()
