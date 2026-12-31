"""
One circuit, every rung of the ladder.  Results are saved as JSON in ./results/ so that
simulated and real runs can be compared later with `plot`.

  FREE, OFFLINE
    python run_cloud.py local  --iters 2                    ideal + two noise presets, local simulators

  AWS MANAGED SIMULATORS  (needs AWS credentials; cents per run, covered by the free tier)
    python run_cloud.py sv1    --iters 2                    ideal, state vector
    python run_cloud.py dm1    --iters 2 --noise "superconducting class"

  REAL QUANTUM HARDWARE  (costs money; asks before submitting; returns immediately)
    python run_cloud.py devices                             status, queue length, price for 10,000 shots
    python run_cloud.py submit rigetti --iters 1 --shots 10000
    python run_cloud.py status                              state / queue position of submitted tasks
    python run_cloud.py fetch                               download finished results into ./results/
    python run_cloud.py resolve                             clear a submission AWS never created
                                                            (only after checking the console)

  COMPARE
    python run_cloud.py plot [--match TEXT]                 one histogram per saved result

  8-BIT (or any width 2..8 with --bits)
    python run_cloud.py local --bits 8 --iters 1            full search stopped after 1 iteration
                                                            (17 qubits: ideal locally, noise as an estimate)
    python run_cloud.py dm1   --bits 8 --iters 1 --no-ancilla      16-qubit noisy run on AWS
    python run_cloud.py submit ionq --bits 8 --iters 1 --shots 1000

    python run_cloud.py local --bits 8 --fix 6              split: guess the top 6 bits classically
                                                            (64 circuits), Grover on the last 2
    python run_cloud.py submit rigetti --bits 8 --fix 6 --slices demo --shots 500
                                                            the slice with the answer + 3 control slices

Options: --bits 2..8 (default 4)   --iters N   --shots N   --target HEX   --no-ancilla
         --fix F (top input bits fixed classically)   --slices all | demo | HEX,HEX,...

NOTE: the AWS paths were written against the Braket docs but could not be exercised when this
file was created (no active AWS session).  `local` and `plot` are tested.
"""
import argparse
import contextlib
import datetime
import json
import os
import time
import uuid

from grover_core import (LOCAL_DM_MAX, NOISE_PRESETS, add_noise, build_native_n, counts_to_x,
                         exact_distribution, sample_counts, to_native)
from grover_n import make_hash
from scaling import noisy_p, opt_iters, unique_target

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("GROVER_RESULTS_DIR") or os.path.join(HERE, "results")   # tests use a temp dir
TASKS = os.path.join(RESULTS, "_submitted_tasks.json")
LOCK = os.path.join(RESULTS, ".journal.lock")

SIMULATORS = {
    "sv1": ("arn:aws:braket:::device/quantum-simulator/amazon/sv1", 34),   # ideal
    "dm1": ("arn:aws:braket:::device/quantum-simulator/amazon/dm1", 17),   # noisy
}
# name: (ARN, USD per shot, max shots per task or None if not documented).  Every task also
# costs USD 0.30.  Prices from the AWS price list, checked 2026-12-07 -- re-check
# https://aws.amazon.com/braket/pricing/ before spending.
QPUS = {
    "rigetti":  ("arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q", 0.000425, 50000),
    "ankaa":    ("arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3", 0.0009, 50000),
    "garnet":   ("arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet", 0.00145, 20000),
    "emerald":  ("arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald", 0.0016, 20000),
    "aqt":      ("arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1", 0.0235, 2000),
    "ionq":     ("arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1", 0.08, None),
}
PER_TASK = 0.30
IONQ_GATE_CAP = 2000          # on-demand gate limit per circuit (Braket quotas page)
JOURNAL_TAG = "grover_journal_id"   # tag on every QPU task, so an unconfirmed submission can be found
# Service errors that mean the request was rejected and no task exists (anything else -- timeouts,
# dropped connections, throttling after send -- leaves it UNKNOWN whether AWS created the task).
REJECTED = {"ValidationException", "AccessDeniedException", "ServiceQuotaExceededException",
            "ResourceNotFoundException", "DeviceOfflineException", "DeviceRetiredException"}


# ------------------------------------------------------------------------------------------
# files
# ------------------------------------------------------------------------------------------
def _write_atomic(path, obj):
    """Write JSON to a temp file in the same directory, then rename -- rename is atomic,
    so a crash mid-write never leaves a half-written file (important for the task journal)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save(label, counts, meta):
    """meta must contain n, k, high (the run's domain is high*2^k .. high*2^k + 2^k - 1)."""
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{label}.json")
    if os.path.exists(path):                              # never silently overwrite a saved run
        label = f"{label}_{time.strftime('%Y%m%d-%H%M%S')}"
        path = os.path.join(RESULTS, f"{label}.json")
    k, high = meta["k"], meta["high"]
    domain = range(high << k, (high + 1) << k)
    _write_atomic(path, {"label": label, "counts": {f"{x:X}": int(counts.get(x, 0)) for x in domain},
                         **meta})
    return path


# ------------------------------------------------------------------------------------------
# what to run
# ------------------------------------------------------------------------------------------
def _queue(dev):
    """queue_depth().quantum_tasks is {QueueType.NORMAL: '3', QueueType.PRIORITY: '0'}."""
    q = dev.queue_depth().quantum_tasks
    if isinstance(q, dict):
        return ", ".join(f"{getattr(k, 'value', k)}: {v}" for k, v in q.items()).lower()
    return str(q)


def _hex(v, n):
    return f"{v:0{max(1, (n + 3) // 4)}X}"


def _resolve(a, parser):
    """Fill in defaults that depend on --bits / --fix, and validate everything before any
    circuit is built or any money is at stake."""
    n = a.bits
    a.iters_given = a.iters is not None
    if a.fix is None:
        a.fix = 0
    if not 0 <= a.fix <= n - 2:
        parser.error(f"--fix must be 0..{n - 2} for this {n}-bit hash (at least 2 bits are searched)")
    k = n - a.fix
    if a.target is None:
        a.target = 0x6 if n == 4 else unique_target(n)[0]
    if not 0 <= a.target < (1 << n):
        parser.error(f"--target must be 0..{_hex((1 << n) - 1, n)} for this {n}-bit hash")
    H = make_hash(n)
    a.solutions = [x for x in range(1 << n) if H(x) == a.target]
    if not a.solutions:
        print(f"note: no input hashes to {_hex(a.target, n)}; every histogram will be flat")
    best = opt_iters(1 << k)
    if a.iters is None and not a.fix:
        # hardware-friendly defaults, never beyond the optimum for this target's solution count
        m = len(a.solutions) or 1
        a.iters = min(2, opt_iters(16, m)) if n == 4 else 1
    # with --fix and no --iters, each slice gets the optimum for the answers it holds (plan_jobs)
    if a.iters is not None and not 1 <= a.iters <= 2 * best + 1:
        parser.error(f"--iters must be 1..{2 * best + 1} here (optimal for one answer is {best})")
    if a.shots < 1:
        parser.error("--shots must be >= 1")
    # slices = values of the classically fixed top bits, one circuit each
    if not a.fix:
        if a.slices:
            parser.error("--slices only makes sense together with --fix")
        a.slice_list = [0]
        return
    n_slices = 1 << a.fix
    if a.slices is None:
        if a.cmd != "local":                       # never fan out to many paid tasks by default
            parser.error(f"--fix {a.fix} means {n_slices} circuits; choose them with "
                         "--slices all | demo | HEX,HEX,...")
        a.slices = "all"
    if a.slices == "all":
        a.slice_list = list(range(n_slices))
    elif a.slices == "demo":
        if not a.solutions:
            parser.error("--slices demo needs a target that has a preimage")
        ans = a.solutions[0] >> k
        a.slice_list = [ans] + [s for s in range(n_slices) if s != ans][:3]
    else:
        try:
            a.slice_list = [int(v, 16) for v in a.slices.split(",") if v.strip()]
        except ValueError:
            parser.error("--slices must be all, demo or comma-separated hex values")
        bad = [s for s in a.slice_list if not 0 <= s < n_slices]
        if bad or not a.slice_list or len(set(a.slice_list)) != len(a.slice_list):
            parser.error(f"--slices values must be distinct and in 0..{n_slices - 1:X}")


def plan_jobs(a):
    """One job per circuit: the circuit WITHOUT measurement, its stats and where its answer
    register sits in the full input space."""
    n, k = a.bits, a.bits - a.fix
    if n == 4 and not a.fix:                     # the original, reviewed 4-bit path
        c, st = to_native(a.target, a.iters, ancilla=a.ancilla, measure=False)
        st.update(n=4, k=4)
        return [{"circuit": c, "stats": st, "high": 0, "iters": a.iters}]
    jobs = []
    for s in a.slice_list:
        fixed = {b: (s >> (b - k)) & 1 for b in range(k, n)}
        m = sum(1 for x in a.solutions if x >> k == s)        # answers inside this slice
        it = a.iters or opt_iters(1 << k, max(m, 1))
        c, st = build_native_n(n, a.target, it, ancilla=a.ancilla, fixed=fixed)
        jobs.append({"circuit": c, "stats": st, "high": s, "iters": it})
    return jobs


def _iters_text(jobs):
    its = sorted({j["iters"] for j in jobs})
    return f"{its[0]} Grover iteration(s)" if len(its) == 1 else \
        f"{'/'.join(map(str, its))} Grover iterations (per slice, matched to its number of answers)"


def _grid_gates(a, job):
    """Two- and one-qubit gate counts after routing onto a square grid (SWAPs included),
    as an estimate for neighbour-only superconducting chips."""
    if "grid" not in job:
        from scaling import count, grover_qc
        n, k = a.bits, job["stats"]["k"]
        fixed = {b: (job["high"] >> (b - k)) & 1 for b in range(k, n)}
        g = count(grover_qc(n, a.target, job["iters"], ancilla=a.ancilla, fixed=fixed), grid=True)
        job["grid"] = (g["g2"], g["g1"])
    return job["grid"]


def _label(prefix, a, job):
    if a.bits == 4 and not a.fix:
        return f"{prefix}_k{job['iters']}"       # same names as before for the 4-bit runs
    sl = f"_fix{a.fix}_s{job['high']:X}" if a.fix else ""
    return f"{prefix}_n{a.bits}{sl}_k{job['iters']}"


def _meta(a, job, **extra):
    return {"n": a.bits, "k": job["stats"]["k"], "high": job["high"], "fix": a.fix,
            "iters": job["iters"], "shots": a.shots, "target": a.target, "ancilla": a.ancilla, **extra}


def _measure_all(circ, n_qubits):
    """Managed simulators (SV1 in particular) and most QPUs require every qubit to be
    measured. counts_to_x reads only the first k characters (the answer qubits 0..k-1),
    so measuring all qubits is harmless and keeps the answer register in the right place."""
    for q in range(n_qubits):
        circ.measure(q)
    return circ


def report(label, counts, n, target, k, high):
    shots = sum(counts.values())
    H = make_hash(n)
    domain = range(high << k, (high + 1) << k)
    sols = [x for x in domain if H(x) == target]
    where = f" in slice {high:X} ({_hex(domain[0], n)}..{_hex(domain[-1], n)})" if k < n else ""
    print(f"\n[{label}]  {shots} shots, target y={_hex(target, n)}{where}, "
          f"answer(s) here: {[_hex(s, n) for s in sols] or 'none'}")
    for x, c in counts.most_common(4):
        print(f"   x={_hex(x, n)}  {c / shots:6.1%}  H(x)={_hex(H(x), n)}"
              + ("   <-- correct" if x in sols else ""))
    if sols:
        hit = sum(counts.get(s, 0) for s in sols) / shots
        print(f"   P(correct) = {hit:.2%}   (random guessing would give {len(sols) / len(domain):.2%})")
    else:
        print("   this slice holds no answer: a flat histogram is the expected result")


def _stats_line(jobs):
    st = jobs[0]["stats"]
    g2 = [j["stats"]["two_qubit_gates"] for j in jobs]
    gates = f"{g2[0]}" if len(set(g2)) == 1 else f"{min(g2)}..{max(g2)} (avg {sum(g2) / len(g2):.0f})"
    return (f"{len(jobs)} circuit(s), {st['qubits']} qubits each, {gates} two-qubit gates "
            f"(all-to-all, before the device's own compilation)")


# ------------------------------------------------------------------------------------------
# commands
# ------------------------------------------------------------------------------------------
def cmd_local(a):
    jobs = plan_jobs(a)
    qubits = jobs[0]["stats"]["qubits"]
    print(f"{_stats_line(jobs)}, {_iters_text(jobs)}")
    if len(a.solutions) > 1:
        print(f"note: {len(a.solutions)} inputs hash to this target; "
              + ("--iters was set by hand" if a.iters_given
                 else "iterations follow each slice's own count" if a.fix
                 else "the default iteration count is tuned for that number"))
    simulate_noise = qubits <= LOCAL_DM_MAX and len(jobs) <= 4
    if not simulate_noise:
        why = (f"{qubits} qubits is beyond the local density-matrix limit ({LOCAL_DM_MAX})"
               if qubits > LOCAL_DM_MAX else f"{len(jobs)} circuits (noise is simulated for up to 4)")
        print(f"noise: {why}, so noisy results below are ESTIMATES from the error formula "
              "(scaling.py), not simulations; the superconducting estimate uses a neighbour-only "
              "grid gate count.  For a real noisy run use "
              + ("dm1." if qubits > LOCAL_DM_MAX else "--slices demo (or up to 4 slices) or dm1."))
    elif qubits > 9:
        print(f"noise: simulating a {qubits}-qubit density matrix locally takes about a minute per "
              f"circuit and preset ({len(jobs) * 2} runs); --no-ancilla saves one qubit and is ~4x faster")
    summary = []
    for job in jobs:
        st, k, high = job["stats"], job["stats"]["k"], job["high"]
        ideal_c = job["circuit"]
        domain = range(high << k, (high + 1) << k)
        sols = [x for x in domain if x in a.solutions]
        p_ideal = sum(exact_distribution(ideal_c, k=k)[x - domain[0]] for x in sols)
        row = {"slice": high, "iters": job["iters"], "p_ideal": p_ideal, "solutions": sols}
        for name, (p1, p2, pr) in NOISE_PRESETS.items():
            label = _label(f"local_{name.split()[0]}", a, job)
            if p2 and not simulate_noise:
                g2, g1 = st["two_qubit_gates"], st["one_qubit_gates"]
                if name.startswith("superconducting"):     # these chips only link neighbours
                    g2, g1 = _grid_gates(a, job)
                est, _ = noisy_p(p_ideal, g2, g1, k, 1 << k, name, M=len(sols))
                row[name] = est
                if len(jobs) <= 4 and not sols:
                    print(f"\n[{label}]  no answer in this slice: a flat histogram is expected")
                elif len(jobs) <= 4:
                    print(f"\n[{label}]  ESTIMATE: P(correct) about {est:.2%} "
                          f"(random guessing {len(sols) / (1 << k):.2%}, ideal {p_ideal:.2%})")
                continue
            circ = add_noise(ideal_c, p1, p2, pr, readout_qubits=range(k)) if p2 else ideal_c
            counts = sample_counts(circ, a.shots, k=k, high=high)
            row[name] = sum(counts.get(x, 0) for x in sols) / a.shots
            if len(jobs) <= 4:
                report(label, counts, a.bits, a.target, k, high)
                exact = (exact_distribution(circ, k=k)              # cheap for the 4-bit circuit;
                         if not p2 or qubits <= 9 else None)       # skipped for big noisy ones
                save(label, counts, _meta(a, job, backend=f"local simulator, {name}", exact=exact))
        summary.append(row)
    if len(jobs) > 4:
        print(f"\nblind split search: {len(jobs)} slices, ideal simulation "
              "(noisy columns are formula estimates)")
        print(f"{'slice':>6}{'answer here':>13}{'P ideal':>10}"
              + "".join(f"{n[:16]:>18}" for n in list(NOISE_PRESETS)[1:]))
        for r in summary:
            if r["solutions"] or len(summary) <= 16:
                print(f"{r['slice']:>6X}{','.join(_hex(s, a.bits) for s in r['solutions']) or '-':>13}"
                      f"{r['p_ideal']:>10.1%}" + "".join(f"{r[n]:>18.1%}" for n in list(NOISE_PRESETS)[1:]))
        hits = [r for r in summary if r["solutions"]]
        print(f"   ({len(summary) - len(hits)} slices without an answer not shown)" if len(summary) > 16 else "")
        os.makedirs(RESULTS, exist_ok=True)
        path = os.path.join(RESULTS, f"_local_split_n{a.bits}_fix{a.fix}_k{a.iters or 'auto'}.json")
        _write_atomic(path, {"n": a.bits, "fix": a.fix, "iters": a.iters or "per slice", "target": a.target,
                             "rows": summary})
        print("summary saved", path)


def cmd_managed(a):
    from braket.aws import AwsDevice
    from braket.tracking import Tracker
    arn, max_q = SIMULATORS[a.cmd]
    jobs = plan_jobs(a)
    qubits = jobs[0]["stats"]["qubits"]
    if qubits > max_q:
        raise SystemExit(f"{a.cmd.upper()} takes at most {max_q} qubits; this circuit has {qubits}"
                         + (" (try --no-ancilla)" if qubits == max_q + 1 and a.ancilla else ""))
    print(f"{_stats_line(jobs)}, {_iters_text(jobs)}")
    if len(jobs) > 4 or (a.cmd == "dm1" and qubits > LOCAL_DM_MAX):
        print(f"{len(jobs)} task(s) on {a.cmd.upper()}, billed USD 0.075 per minute each "
              f"(3-second minimum)." + (f" Run time of a {qubits}-qubit density matrix is not known "
                                         "in advance: start with one circuit." if a.cmd == "dm1" else ""))
        if input("Type 'yes' to run: ").strip().lower() != "yes":
            print("not submitted")
            return
    dev = AwsDevice(arn)
    with Tracker() as tracker:
        running = []
        for job in jobs:
            c = job["circuit"]
            if a.cmd == "dm1":
                p1, p2, pr = NOISE_PRESETS[a.noise]
                c = add_noise(c, p1, p2, pr, readout_qubits=range(job["stats"]["k"]))
            running.append((job, dev.run(_measure_all(c, qubits), shots=a.shots)))
        for job, task in running:
            k, high = job["stats"]["k"], job["high"]
            counts = counts_to_x(task.result().measurement_counts, k=k, high=high)
            label = _label(a.cmd, a, job)
            report(label, counts, a.bits, a.target, k, high)
            save(label, counts, _meta(a, job, task=task.id,
                                      backend=a.cmd + (f", {a.noise}" if a.cmd == "dm1" else "")))
    print(f"\nsimulator cost of this run: ${float(tracker.simulator_tasks_cost()):.4f}")


def cmd_devices(a):
    from braket.aws import AwsDevice
    print(f"{'name':<9}{'status':<10}{'qubits':<8}{'queued tasks':<24}{'10,000 shots':<14}device")
    for name, (arn, per_shot, _) in QPUS.items():
        try:
            d = AwsDevice(arn)
            q = _queue(d)
            nq = getattr(d.properties.paradigm, "qubitCount", "?")
            print(f"{name:<9}{d.status:<10}{str(nq):<8}{q:<24}"
                  f"${PER_TASK + 10000 * per_shot:<13,.2f}{d.name}")
        except Exception as e:                       # retired device, no access, etc.
            print(f"{name:<9}unavailable ({type(e).__name__})")


def _definitely_rejected(exc):
    code = getattr(exc, "response", {}).get("Error", {}).get("Code") if hasattr(exc, "response") else None
    return code in REJECTED


def _braket_client(region):
    import boto3
    return boto3.client("braket", region_name=region)


def _find_by_tag(record):
    """Look for a task this journal entry may have created: same device, created since the
    submission was reserved, carrying our journal-id tag.  Returns its ARN or None."""
    device_arn = QPUS[record["device"]][0]
    client = _braket_client(device_arn.split(":")[3])
    since = datetime.datetime.fromisoformat(record["reserved_utc"]) - datetime.timedelta(minutes=5)
    filters = [{"name": "deviceArn", "operator": "EQUAL", "values": [device_arn]},
               {"name": "createdAt", "operator": "GTE", "values": [since.strftime("%Y-%m-%dT%H:%M:%SZ")]}]
    token = None
    while True:
        page = client.search_quantum_tasks(filters=filters, **({"nextToken": token} if token else {}))
        for t in page.get("quantumTasks", []):
            tags = t.get("tags")
            if tags is None:
                tags = client.get_quantum_task(quantumTaskArn=t["quantumTaskArn"]).get("tags", {})
            if tags.get(JOURNAL_TAG) == record["journal_id"]:
                return t["quantumTaskArn"]
        token = page.get("nextToken")
        if not token:
            return None


@contextlib.contextmanager
def _journal_lock():
    """One submit/status/fetch/resolve at a time, so two processes never race on the journal
    (or both decide that it is safe to submit)."""
    os.makedirs(RESULTS, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"another submit/status/fetch/resolve is running (lock file {LOCK}).  If "
                         "none is (e.g. a previous run was killed), delete that file, then run "
                         "`python run_cloud.py status` before submitting.")
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        os.remove(LOCK)


def _unresolved(t):
    """A journal entry that may have created a paid task we have no ARN for: the submission
    ended in an unknown way, or the process died between reserving it and recording the ARN."""
    return not t.get("arn") and t.get("state") in ("unknown", "submitting")


def cmd_submit(a):
    with _journal_lock():
        _submit(a)


def _submit(a):
    from braket.aws import AwsDevice
    arn, per_shot, max_shots = QPUS[a.device]
    pending = [t for t in (json.load(open(TASKS)) if os.path.exists(TASKS) else []) if _unresolved(t)]
    if pending:
        raise SystemExit(f"{len(pending)} earlier submission(s) have no confirmed outcome; AWS may "
                         "have created them.  Run `python run_cloud.py status` to look for them "
                         "(and `resolve` once you have checked) before submitting anything new.")
    if max_shots and a.shots > max_shots:
        raise SystemExit(f"{a.device} accepts at most {max_shots:,} shots per task")
    jobs = plan_jobs(a)
    st = jobs[0]["stats"]
    dev = AwsDevice(arn)
    dev_qubits = getattr(dev.properties.paradigm, "qubitCount", None)
    if dev_qubits is not None and st["qubits"] > dev_qubits:
        raise SystemExit(f"{dev.name} has {dev_qubits} qubits; this circuit needs {st['qubits']}")
    if a.device == "ionq":
        worst = max(j["stats"]["two_qubit_gates"] + j["stats"]["one_qubit_gates"] for j in jobs)
        if worst > IONQ_GATE_CAP * 0.9:
            print(f"WARNING: about {worst} gates before IonQ's own compilation; IonQ's on-demand "
                  f"limit is {IONQ_GATE_CAP} gates per circuit, so the task may be rejected.")
    cost_each = PER_TASK + a.shots * per_shot
    print(f"Device  : {dev.name}  ({dev.status}), queue: {_queue(dev)}")
    print(f"Circuits: {_stats_line(jobs)}, {_iters_text(jobs)}")
    if a.fix:
        print(f"Slices  : {', '.join(f'{s:X}' for s in a.slice_list)}  (top {a.fix} bits fixed)")
    print(f"Cost    : {len(jobs)} task(s) x (${PER_TASK:.2f} + {a.shots} x ${per_shot}) = "
          f"${len(jobs) * cost_each:,.2f}  (ESTIMATE from rates hard-coded 2026-12-07 -- "
          "confirm on the AWS console/pricing page)")
    if input("Type 'yes' to submit: ").strip().lower() != "yes":
        print("not submitted")
        return
    # Reserve journal slots BEFORE paying, so a crash right after dev.run() cannot lose an ARN.
    os.makedirs(RESULTS, exist_ok=True)
    tasks = json.load(open(TASKS)) if os.path.exists(TASKS) else []
    records = []
    for job in jobs:
        records.append({"arn": None, "device": a.device, **_meta(a, job),
                        "submitted": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "reserved_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                        "journal_id": uuid.uuid4().hex, "state": "submitting"})
    tasks.extend(records)
    _write_atomic(TASKS, tasks)
    for i, (job, record) in enumerate(zip(jobs, records)):
        try:
            task = dev.run(_measure_all(job["circuit"], st["qubits"]), shots=a.shots,
                           tags={JOURNAL_TAG: record["journal_id"]})
        except Exception as exc:
            if _definitely_rejected(exc):
                record["state"] = "run_failed"       # AWS rejected it: no task, no charge
            else:
                record["state"] = "unknown"          # may exist and be billed: reconcile first
            for later in records[i + 1:]:
                later["state"] = "not_submitted"
            _write_atomic(TASKS, tasks)
            if record["state"] == "unknown":
                print(f"\nSubmission {i + 1}/{len(jobs)} failed in a way that does not tell whether "
                      "AWS created the task.  It is journalled as 'unknown'; run "
                      "`python run_cloud.py status` to look for it.  New submissions are blocked "
                      "until it is resolved.")
            raise
        record["arn"], record["state"] = task.id, "submitted"
        _write_atomic(TASKS, tasks)
        print(f"submitted {i + 1}/{len(jobs)}: {task.id}")
    print("check with: python run_cloud.py status")


def cmd_status(a, fetch=False):
    with _journal_lock():
        _status(a, fetch)


def _status(a, fetch=False):
    from braket.aws import AwsQuantumTask
    tasks = json.load(open(TASKS)) if os.path.exists(TASKS) else []
    if not tasks:
        print("no submitted tasks recorded")
    for t in tasks:
        n, k, high = t.get("n", 4), t.get("k", 4), t.get("high", 0)
        what = f"{t['device']:<9} n={n}" + (f" slice={high:X}" if k < n else "") + \
               f" k={t['iters']} shots={t['shots']:<6}"
        if _unresolved(t):
            if not t.get("journal_id"):                  # journalled before tags were added
                print(f"{what} {t['state']}: no tag to search for; check the Braket console, "
                      "then run `python run_cloud.py resolve`")
                continue
            try:
                found = _find_by_tag(t)
            except Exception as exc:                     # no credentials, network, ...
                print(f"{what} {t['state']} (could not search AWS: {type(exc).__name__})")
                continue
            if found:
                t["arn"], t["state"] = found, "submitted (recovered)"
                _write_atomic(TASKS, tasks)
                print(f"{what} recovered: AWS did create it -> {found}")
            else:
                age = (datetime.datetime.utcnow()
                       - datetime.datetime.fromisoformat(t["reserved_utc"])).total_seconds()
                region = QPUS[t["device"]][0].split(":")[3]
                if age > 600:
                    print(f"{what} {t['state']}: no task with its tag after {age / 60:.0f} minutes, so it "
                          f"was almost certainly never created.  Check the Braket console ({region}, "
                          f"Tasks, tag {JOURNAL_TAG}={t['journal_id']}); if it is not there, run "
                          "`python run_cloud.py resolve`.")
                else:
                    print(f"{what} {t['state']}: not found yet; new tasks can take a few minutes to "
                          "appear in search, so check again later")
                continue
        if not t.get("arn"):                             # never confirmed as submitted
            print(f"{what} {t.get('state', 'no-arn')}")
            continue
        if t.get("result_file") and not a.refetch:      # already downloaded: no AWS call needed
            print(f"{what} fetched -> {os.path.basename(t['result_file'])}")
            continue
        task = AwsQuantumTask(t["arn"])
        state = task.state()
        line = f"{what} {state}"
        if state in ("QUEUED", "CREATED"):
            line += f"  queue position: {task.queue_position().queue_position}"
        print(line)
        if fetch and state == "COMPLETED":
            counts = counts_to_x(task.result().measurement_counts, k=k, high=high)
            tag = t["arn"].rsplit("/", 1)[-1][:8]        # keep runs distinct, never overwrite
            sl = f"_s{high:X}" if k < n else ""
            label = f"qpu_{t['device']}" + ("" if n == 4 and k == 4 else f"_n{n}") + f"{sl}_k{t['iters']}_{tag}"
            report(label, counts, n, t["target"], k, high)
            meta = {**{f: v for f, v in t.items() if f != "result_file"},
                    "n": n, "k": k, "high": high, "backend": f"QPU {t['device']}"}
            path = save(label, counts, meta)
            print("   saved", path)
            t["result_file"] = path                      # remember it, so fetch is idempotent
            _write_atomic(TASKS, tasks)


def cmd_resolve(a):
    """Clear submissions that have no confirmed outcome, after the user has checked the console."""
    with _journal_lock():
        tasks = json.load(open(TASKS)) if os.path.exists(TASKS) else []
        pending = [t for t in tasks if _unresolved(t)]
        if not pending:
            print("nothing to resolve")
            return
        for t in pending:
            print(f"  {t['device']:<9} reserved {t.get('reserved_utc', t.get('submitted'))} UTC, "
                  f"tag {JOURNAL_TAG}={t.get('journal_id', '-')}, state {t['state']}")
        print("Mark these as never created?  Only do this after checking the Braket console: if one "
              "was created after all, resubmitting would pay for it twice.")
        if input("Type 'yes' to mark them not_created: ").strip().lower() != "yes":
            print("left as they are")
            return
        for t in pending:
            t["state"] = "not_created (resolved by user)"
        _write_atomic(TASKS, tasks)
        print(f"{len(pending)} entr{'y' if len(pending) == 1 else 'ies'} resolved")


def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [json.load(open(os.path.join(RESULTS, f))) for f in sorted(os.listdir(RESULTS))
            if f.endswith(".json") and not f.startswith("_") and (a.match or "") in f]
    if not runs:
        print("nothing in ./results matches")
        return
    if len(runs) > 12:
        print(f"{len(runs)} results; plotting the first 12 (narrow down with --match)")
        runs = runs[:12]
    cols = min(3, len(runs))
    rows = -(-len(runs) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, runs):
        n, k, high = r.get("n", 4), r.get("k", 4), r.get("high", 0)
        H = make_hash(n)
        domain = list(range(high << k, (high + 1) << k))
        shots = sum(r["counts"].values())
        freq = [r["counts"].get(f"{x:X}", 0) / shots for x in domain]
        sols = {x for x in domain if H(x) == r["target"]}
        ax.bar(range(len(domain)), freq, width=0.72 if len(domain) <= 32 else 1.0,
               color=["#f47230" if x in sols else "#b9bec6" for x in domain])
        ax.axhline(1 / len(domain), color="#666666", lw=1, ls=(0, (3, 3)))
        if len(domain) <= 16:
            ax.set_xticks(range(len(domain)))
            ax.set_xticklabels([_hex(x, n) for x in domain], fontsize=8 if n > 4 else 10)
        else:
            step = len(domain) // 8
            ax.set_xticks(range(0, len(domain), step))
            ax.set_xticklabels([_hex(domain[i], n) for i in range(0, len(domain), step)], fontsize=8)
        ax.set_ylim(0, max(1.15 * max(freq), 3 / len(domain), 0.05) if len(domain) > 16 else 1)
        ax.spines[["top", "right"]].set_visible(False)
        hit = sum(freq[domain.index(s)] for s in sols)
        where = f" · slice {high:X}" if k < n else ""
        ax.set_title(f"{r['backend']}\n{n}-bit{where} · {r['iters']} iter. · {shots:,} shots · "
                     + (f"P(correct) {hit:.2%}" if sols else "no answer here"), loc="left", fontsize=9)
    path = os.path.join(RESULTS, "comparison.png")
    fig.tight_layout(); fig.savefig(path, dpi=150)
    print("saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["local", "sv1", "dm1", "devices", "submit", "status", "fetch",
                                   "resolve", "plot"])
    p.add_argument("device", nargs="?", choices=list(QPUS), help="for submit")
    p.add_argument("--bits", type=int, default=4, choices=range(2, 9), metavar="2..8")
    p.add_argument("--fix", type=int, default=None, help="top input bits fixed classically (split search)")
    p.add_argument("--slices", default=None, help="with --fix: all | demo | HEX,HEX,...")
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--target", type=lambda s: int(s, 16), default=None, help="hash output to invert (hex)")
    p.add_argument("--noise", default="superconducting class", choices=list(NOISE_PRESETS)[1:])
    p.add_argument("--no-ancilla", dest="ancilla", action="store_false")
    p.add_argument("--match", default=None, help="plot: only results whose file name contains this")
    p.add_argument("--refetch", action="store_true", help="fetch: download already-fetched tasks again")
    a = p.parse_args()
    if a.cmd == "submit" and not a.device:
        p.error("submit needs a device: " + ", ".join(QPUS))
    if a.cmd in ("local", "sv1", "dm1", "submit"):
        _resolve(a, p)
    {"local": cmd_local, "sv1": cmd_managed, "dm1": cmd_managed, "devices": cmd_devices,
     "submit": cmd_submit, "status": cmd_status, "fetch": lambda a: cmd_status(a, fetch=True),
     "resolve": cmd_resolve, "plot": cmd_plot}[a.cmd](a)
