"""
Offline test of run_cloud.py's AWS paths: sv1, dm1, devices, submit, status, fetch, resolve, plot.
No AWS account is used and nothing is billed.

  ./qenv/bin/python tests/test_cloud_offline.py      # plain script, exit code 0 = pass
  (also collected by pytest, if you install it: test_offline_cloud)

How it works: braket.aws.AwsDevice / AwsQuantumTask, braket.tracking.Tracker and
boto3.client("braket") are replaced by fakes BEFORE run_cloud.py is loaded.  A fake device runs the
exact circuit it is given (all qubits measured, noise pragmas included) on the local open-source
simulators, so the runner's real circuit building, result decoding, journal, file handling and
plotting are exercised.  input() answers the typed confirmations.  Results go to a temporary
folder (GROVER_RESULTS_DIR), never to ./results/.

What it cannot prove: that real AWS behaves like the fakes.  Run one cheap SV1/DM1 task before
spending money on hardware.
"""
import builtins
import itertools
import json
import os
import runpy
import shutil
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

import boto3  # noqa: E402
import braket.aws  # noqa: E402
import braket.tracking  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402
from braket.devices import LocalSimulator  # noqa: E402

from grover_core import _is_noisy  # noqa: E402

TASKS = {}            # arn -> FakeTask
SUBMITTED = []        # (device name, qubits, shots) for every task the fakes accepted
FAILED = [0]          # submissions that raised before a task was created
_ids = itertools.count(1)
RESULTS = None        # set per run in main()


# ----------------------------------------------------------------------------------------------
# fakes
# ----------------------------------------------------------------------------------------------
class _Props:
    def __init__(self, nq):
        self.paradigm = type("P", (), {"qubitCount": nq})()


class FakeTask:
    def __init__(self, arn, circuit, shots, tags, device_arn):
        self.id = arn
        self._circuit, self._shots = circuit, shots
        self.tags, self.device_arn = tags or {}, device_arn

    def state(self):
        return "COMPLETED"

    def queue_position(self):
        return type("Q", (), {"queue_position": "0"})()

    def result(self):
        c = self._circuit
        measured = [i for i in c.instructions if i.operator.name == "Measure"]
        assert len(measured) == c.qubit_count, "cloud circuits must measure every qubit"
        dev = LocalSimulator("braket_dm" if _is_noisy(c) else "braket_sv")
        return dev.run(c, shots=self._shots).result()


class FakeDevice:
    QUBITS = {"Cepheus": 108, "Ankaa": 84, "Forte": 36, "Ibex": 12, "Garnet": 20, "Emerald": 54,
              "sv1": 34, "dm1": 17}
    FAIL_ON = None            # index of the run() call that should fail
    FAIL_MODE = "reject"      # reject | after_create | before_create | crash_after_create

    def __init__(self, arn):
        self.arn = arn
        self.name = arn.rsplit("/", 1)[-1]
        self.status = "ONLINE"
        self.properties = _Props(next((v for k, v in self.QUBITS.items() if k in arn), 50))

    def queue_depth(self):
        return type("D", (), {"quantum_tasks": {"Normal": "0"}})()

    def run(self, circuit, shots, tags=None):
        failing = FakeDevice.FAIL_ON is not None and len(SUBMITTED) + FAILED[0] == FakeDevice.FAIL_ON
        if failing and FakeDevice.FAIL_MODE == "reject":
            FAILED[0] += 1
            raise ClientError({"Error": {"Code": "ValidationException", "Message": "bad"}},
                              "CreateQuantumTask")
        if failing and FakeDevice.FAIL_MODE == "before_create":
            FAILED[0] += 1
            raise ConnectionError("simulated dropped connection before AWS saw the request")
        arn = f"arn:aws:braket:us-west-1:000:quantum-task/{next(_ids):08d}-fake"
        TASKS[arn] = FakeTask(arn, circuit, shots, tags, self.arn)
        SUBMITTED.append((self.name, circuit.qubit_count, shots))
        if failing and FakeDevice.FAIL_MODE == "after_create":
            raise TimeoutError("simulated timeout after AWS created the task")
        if failing and FakeDevice.FAIL_MODE == "crash_after_create":
            raise KeyboardInterrupt("simulated hard crash right after AWS created the task")
        return TASKS[arn]


class FakeBraketClient:
    def search_quantum_tasks(self, filters, nextToken=None):
        dev = next(f["values"][0] for f in filters if f["name"] == "deviceArn")
        return {"quantumTasks": [{"quantumTaskArn": a, "tags": t.tags}
                                 for a, t in TASKS.items() if t.device_arn == dev]}

    def get_quantum_task(self, quantumTaskArn):
        return {"tags": TASKS[quantumTaskArn].tags}


class FakeTracker:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def simulator_tasks_cost(self):
        return 0.0


braket.aws.AwsDevice = FakeDevice
braket.aws.AwsQuantumTask = lambda arn: TASKS[arn]
braket.tracking.Tracker = FakeTracker
boto3.client = lambda service, region_name=None: FakeBraketClient()


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def run(argv, answers=("yes",)):
    """Run run_cloud.py as a script, answering its prompts from `answers`."""
    it = iter(answers)
    real_input = builtins.input
    builtins.input = lambda prompt="": (print(prompt + "<auto>"), next(it))[1]
    sys.argv = ["run_cloud.py"] + argv
    try:
        runpy.run_path(os.path.join(PROJECT, "run_cloud.py"), run_name="__main__")
    except SystemExit as e:
        print(f"[exit: {e}]")
    except BaseException as e:                      # includes the simulated hard crash
        print(f"[raised: {type(e).__name__}: {e}]")
    finally:
        builtins.input = real_input


def journal():
    p = os.path.join(RESULTS, "_submitted_tasks.json")
    return json.load(open(p)) if os.path.exists(p) else []


def fail_next(mode):
    FakeDevice.FAIL_ON, FakeDevice.FAIL_MODE = len(SUBMITTED) + FAILED[0], mode


def banner(t):
    print(f"\n{'=' * 8} {t} {'=' * 8}", flush=True)


# ----------------------------------------------------------------------------------------------
# the scenarios
# ----------------------------------------------------------------------------------------------
def scenarios():
    banner("managed simulators")
    run(["sv1"])
    run(["dm1", "--iters", "1"])
    run(["sv1", "--bits", "8", "--iters", "1"])
    n0 = len(SUBMITTED)
    run(["dm1", "--bits", "8", "--iters", "1"], answers=("no",))   # 17 qubits: must ask first
    assert len(SUBMITTED) == n0, "declined DM1 run must not send anything"
    run(["dm1", "--bits", "8", "--fix", "6", "--slices", "demo", "--no-ancilla", "--shots", "300"])

    banner("devices and plain submits")
    run(["devices"])
    run(["submit", "rigetti", "--iters", "1", "--shots", "500"])
    run(["submit", "ionq", "--bits", "8", "--iters", "1", "--shots", "200"])

    banner("refusals: nothing may be sent")
    n0 = len(SUBMITTED)
    run(["submit", "aqt", "--bits", "8", "--iters", "1"])               # 17 qubits > 12
    run(["submit", "aqt", "--shots", "5000"])                           # > AQT's 2,000
    run(["submit", "rigetti", "--bits", "8", "--fix", "6"])             # split without --slices
    run(["submit", "rigetti", "--bits", "8", "--fix", "6", "--slices", "demo"], answers=("n",))
    assert len(SUBMITTED) == n0, "a refused or declined submit sent something"

    banner("AWS rejects the 3rd of 4 split tasks")
    fail_next("reject"); FakeDevice.FAIL_ON += 2
    run(["submit", "rigetti", "--bits", "8", "--fix", "6", "--slices", "demo", "--shots", "400"])
    FakeDevice.FAIL_ON = None
    states = [t["state"] for t in journal()[-4:]]
    assert states == ["submitted", "submitted", "run_failed", "not_submitted"], states

    banner("timeout after AWS created the task: unknown, blocks submit, recovered by tag")
    fail_next("after_create")
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    FakeDevice.FAIL_ON = None
    assert journal()[-1]["state"] == "unknown" and journal()[-1]["arn"] is None, journal()[-1]
    n0 = len(SUBMITTED)
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    assert len(SUBMITTED) == n0, "submit must be blocked while a submission is unknown"
    run(["status"])
    rec = journal()[-1]
    assert rec["state"] == "submitted (recovered)" and rec["arn"] in TASKS, rec

    banner("connection dropped before AWS saw it: unknown until the user resolves it")
    fail_next("before_create")
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    FakeDevice.FAIL_ON = None
    run(["status"])
    assert journal()[-1]["state"] == "unknown", journal()[-1]
    j = journal(); j[-1]["reserved_utc"] = "2026-01-01T00:00:00"      # make it look old
    json.dump(j, open(os.path.join(RESULTS, "_submitted_tasks.json"), "w"))
    run(["status"])
    assert journal()[-1]["state"] == "unknown", "must never be cleared automatically"
    run(["resolve"], answers=("no",))
    assert journal()[-1]["state"] == "unknown"
    run(["resolve"], answers=("yes",))
    assert journal()[-1]["state"] == "not_created (resolved by user)", journal()[-1]

    banner("hard crash right after AWS created the task: blocked, lock released, recovered")
    fail_next("crash_after_create")
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    FakeDevice.FAIL_ON = None
    rec = journal()[-1]
    assert rec["state"] == "submitting" and rec["arn"] is None, rec
    assert not os.path.exists(os.path.join(RESULTS, ".journal.lock")), "lock file leaked"
    n0 = len(SUBMITTED)
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    assert len(SUBMITTED) == n0, "submit must be blocked while a submission is unconfirmed"
    run(["status"])
    rec = journal()[-1]
    assert rec["state"] == "submitted (recovered)" and rec["arn"] in TASKS, rec

    banner("another process holds the journal lock: refused")
    lock = os.path.join(RESULTS, ".journal.lock")
    open(lock, "w").write("99999")
    n0 = len(SUBMITTED)
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    assert len(SUBMITTED) == n0
    os.remove(lock)

    banner("everything resolved: submitting works again")
    run(["submit", "rigetti", "--iters", "1", "--shots", "100"])
    assert journal()[-1]["state"] == "submitted", journal()[-1]

    banner("status, fetch, fetch again (must not re-download), plot")
    run(["status"])
    run(["fetch"])
    fetched = sum(1 for t in journal() if t.get("result_file"))
    assert fetched == 7, [t.get("state") for t in journal()]
    files = sorted(os.listdir(RESULTS))
    run(["fetch"])
    assert sorted(os.listdir(RESULTS)) == files, "second fetch created files"
    run(["plot", "--match", "qpu_"])
    assert os.path.exists(os.path.join(RESULTS, "comparison.png"))


def main():
    global RESULTS
    RESULTS = tempfile.mkdtemp(prefix="grover_offline_test_")
    os.environ["GROVER_RESULTS_DIR"] = RESULTS
    try:
        scenarios()
    finally:
        os.environ.pop("GROVER_RESULTS_DIR", None)
        shutil.rmtree(RESULTS, ignore_errors=True)
    print("\ntasks accepted by the fake devices:", SUBMITTED)
    print("ALL OFFLINE CLOUD CHECKS PASSED")


def test_offline_cloud():                  # pytest entry point
    main()


if __name__ == "__main__":
    main()
