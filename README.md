# Quantum hash inversion with Grover's algorithm (Amazon Braket)

Reverses a small nonlinear hash `H: {0,1}^n -> {0,1}^n` — given `y`, find `x` with `H(x)=y` —
using Grover's search. Same code runs on a local simulator, an AWS cloud simulator, and real QPUs.

## Setup (no compilation needed)
```
python3 -m venv qenv
./qenv/bin/pip install -r requirements.txt
```

## Files
- `grover_hash4.py`  — self-contained 4-bit demo; prints the hash table and inverts one target.
- `grover_n.py`      — parametrized by bit-width n; `make_hash(n)` + `build(n, y, iters)`.
                       Run directly for a 4/6/8-bit report with gate counts & depth.
- `run_aws.py`       — runs the SAME circuit on any backend by name (see below).

## Local (free, offline)
```
./qenv/bin/python grover_n.py           # 4/6/8-bit report
./qenv/bin/python run_aws.py local 8    # invert an 8-bit target locally
```

## AWS (needs `aws configure` + Braket-enabled IAM + S3 bucket in the device region)
```
./qenv/bin/python run_aws.py sv1  4     # on-demand state-vector sim, <=34 qubits, ~$0.075/min
./qenv/bin/python run_aws.py dm1  4     # NOISY sim -> preview how a QPU will degrade the result
./qenv/bin/python run_aws.py ionq 4     # real trapped-ion QPU: ~$0.30/task + ~$0.08/shot, queues
```
List live devices/ARNs: `python -c "from braket.aws import AwsDevice; print(AwsDevice.get_devices())"`

## Reality check
- Local + SV1 give ~100% correct answers for n = 4, 6, 8.
- Circuit depth (pre-decomposition) is ~80 (n=4), ~212 (n=6), ~518 (n=8) and each Toffoli /
  multi-controlled gate expands into many native 2-qubit gates on hardware.
- On today's noisy QPUs, expect usable signal only around n=4 (and only on high-fidelity
  trapped-ion machines with error mitigation). n=6/8 will be dominated by noise. Use `dm1` first.

## Pipeline added 2026-12 (local -> noisy -> cloud -> QPU)
- `grover_core.py`   — hash, logical circuit (9-qubit and 8-qubit variants), rewrite into native
                       1-/2-qubit gates, noise model, exact + sampled local runs.
                       `./qenv/bin/python grover_core.py` prints the gate-count / success table.
- `make_figures.py`  — regenerates every figure in `figures/` (hash map, circuit stages,
                       amplification, ideal vs noisy, success vs noise, shot statistics).
- `run_cloud.py`     — `local | sv1 | dm1 | devices | submit <qpu> | status | fetch | plot`.
                       Saves each run to `results/*.json`; QPU submission asks for confirmation.
                       The AWS paths are untested (no AWS session at the time of writing).
Note: noisy simulation does not need AWS — `LocalSimulator("braket_dm")` is open source.
- `scaling.py`       — gate counts for 2..8-bit hashes (all-to-all and square-grid), noise estimates,
                       8-bit strategies (stop early / split classically), figures 08 and 09.
                       `./qenv/bin/python scaling.py figures` redraws from results/scaling.json.
- `make_html.py`     — `writeup.src.html` + figures -> `writeup.html` (dark, single file, images
                       embedded) or `--light` -> `writeup_light.html`. Dark figures come from
                       `GROVER_THEME=dark` make_figures.py / scaling.py figures -> `figures_dark/`.
- 8-bit and split searches: `run_cloud.py ... --bits 8 [--fix F --slices all|demo|HEX,...]`
                       (see `run_cloud.py --help`).
- `tests/test_cloud_offline.py` — offline test of every AWS path in run_cloud.py (sv1, dm1, devices,
                       submit, status, fetch, resolve, plot) against fake Braket devices that run the
                       submitted circuits on the local simulators. No AWS account, nothing billed;
                       uses a temp results folder. `./qenv/bin/python tests/test_cloud_offline.py`
