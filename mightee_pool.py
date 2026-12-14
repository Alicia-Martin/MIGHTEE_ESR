"""Task pool for running the MIGHTEE ESR pipeline on as many single-core workers as a
cluster will give, e.g. a Slurm array of W workers (submit_mightee_pool_glamdring.sh).

    python mightee_pool.py make-tasks --pool DIR --comp 9 [pipeline options...]
    python mightee_pool.py work --pool DIR            # run by each worker
    python mightee_pool.py status --pool DIR

make-tasks writes DIR/tasks.jsonl: for every galaxy, the `fit` blocks (test_all +
Fisher on a block of unique functions), a `merge-fit`, the `match` blocks (a block of
all_equations rows) and a `merge-match` (merge + combine_DL), each a call of
run_esr_mightee.py --stage ..., with its dependencies.

Every worker repeatedly claims the first task whose dependencies have finished
(later stages first, so galaxies complete early), runs it as a child process, and
exits when nothing is left. A claim is a directory DIR/claims/<id> (mkdir is atomic,
also on NFS) that the worker keeps fresh with a heartbeat file; a claim whose
heartbeat is older than --stale minutes (worker killed or preempted) is taken over.
A task that fails is retried up to --max-attempts times in total. Workers can be
added at any time and resubmitting the same command resumes: finished tasks
(DIR/done/<id>) are skipped, and run_esr_mightee.py resumes an interrupted fit block
from its checkpoint.
"""
import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PRIORITY = {"merge-match": 0, "match": 1, "merge-fit": 2, "fit": 3}


def _count_lines(path):
    with open(path) as f:
        return sum(1 for _ in f)


def make_tasks(a):
    lib = a.fn_library_dir or os.environ.get("ESR_FUNCTION_LIBRARY_DIR")
    if not lib:
        raise SystemExit("set --fn-library-dir or ESR_FUNCTION_LIBRARY_DIR")
    n_uni = _count_lines(f"{lib}/compl_{a.comp}/unique_equations_{a.comp}.txt")
    n_all = _count_lines(f"{lib}/compl_{a.comp}/all_equations_{a.comp}.txt")
    kf = max(1, min(n_uni, math.ceil(n_uni / a.funcs_per_block)))
    km = max(1, min(n_all, math.ceil(n_all / a.rows_per_block)))
    with open(a.galaxy_file) as f:
        gals = [g.strip() for g in f if g.strip()]
    base = [sys.executable if a.python is None else a.python, os.path.join(HERE, "run_esr_mightee.py"),
            "--comp", str(a.comp), "--data-file", os.path.abspath(a.data_file),
            "--run-name", a.run_name, "--fn-library-dir", os.path.abspath(lib),
            "--use-physical-scale" if a.use_physical_scale else "--no-physical-scale"]
    if a.fit_ml:
        base.append("--fit-ml")
    os.makedirs(a.pool, exist_ok=True)
    tasks = []
    for g in gals:
        cmd = base + ["--galaxy", g]
        fit = [f"{g}/fit/{k}" for k in range(kf)]
        tasks += [dict(id=t, stage="fit", after=[], cmd=cmd + ["--stage", "fit", "--block", str(k),
                                                                "--nblocks", str(kf)])
                  for k, t in enumerate(fit)]
        tasks.append(dict(id=f"{g}/merge-fit", stage="merge-fit", after=fit,
                          cmd=cmd + ["--stage", "merge-fit", "--nblocks", str(kf)]))
        match = [f"{g}/match/{k}" for k in range(km)]
        tasks += [dict(id=t, stage="match", after=[f"{g}/merge-fit"],
                       cmd=cmd + ["--stage", "match", "--block", str(k), "--nblocks", str(km)])
                  for k, t in enumerate(match)]
        tasks.append(dict(id=f"{g}/merge-match", stage="merge-match", after=match,
                          cmd=cmd + ["--stage", "merge-match", "--nblocks", str(km)]))
    path = os.path.join(a.pool, "tasks.jsonl")
    if os.path.exists(path) and not a.force:
        with open(path) as f:
            old = [json.loads(l) for l in f]
        if old != tasks:
            raise SystemExit(f"{path} exists with different tasks; use a new --pool, or --force "
                             "(only if no workers are running)")
    with open(path + ".tmp", "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    os.replace(path + ".tmp", path)
    print(f"{path}: {len(gals)} galaxies x ({kf} fit blocks of ~{n_uni // kf} functions + "
          f"{km} match blocks of ~{n_all // km} rows + 2 merges) = {len(tasks)} tasks")


def _key(p):
    return p.replace("/", "__")


class Pool:
    def __init__(self, d, stale_min, max_attempts):
        self.d, self.stale, self.max_attempts = d, 60 * stale_min, max_attempts
        with open(os.path.join(d, "tasks.jsonl")) as f:
            self.tasks = [json.loads(l) for l in f]
        self.order = sorted(range(len(self.tasks)), key=lambda i: PRIORITY[self.tasks[i]["stage"]])
        for sub in ("claims", "done", "failed", "logs"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)

    def _p(self, sub, tid, *rest):
        return os.path.join(self.d, sub, _key(tid), *rest)

    def done(self, tid):
        return os.path.exists(self._p("done", tid))

    def failed(self, tid):
        return os.path.exists(self._p("failed", tid))

    def _now(self):
        # file-system time, so heartbeats written by other nodes compare correctly
        p = os.path.join(self.d, f".now_{socket.gethostname()}_{os.getpid()}")
        with open(p, "w"):
            pass
        t = os.path.getmtime(p)
        os.remove(p)
        return t

    def _claim_live(self, tid, now):
        hb = self._p("claims", tid, "heartbeat")
        try:
            return now - os.path.getmtime(hb) < self.stale
        except FileNotFoundError:  # claim being created, or a crashed claim: judge by the dir
            try:
                return now - os.path.getmtime(self._p("claims", tid)) < self.stale
            except FileNotFoundError:
                return False

    def try_claim(self, tid, now):
        c = self._p("claims", tid)
        try:
            os.mkdir(c)
        except FileExistsError:
            if self._claim_live(tid, now):
                return False
            # stale claim of a dead worker: take it over (rename is atomic; losers fail)
            old = c + f".stale.{socket.gethostname()}.{os.getpid()}"
            try:
                os.rename(c, old)
            except OSError:
                return False
            shutil.rmtree(old, ignore_errors=True)
            print(f"{time.strftime('%H:%M:%S')} {tid}: taking over a stale claim", flush=True)
            try:
                os.mkdir(c)
            except FileExistsError:
                return False
        with open(os.path.join(c, "heartbeat"), "w") as f:
            f.write(f"{socket.gethostname()} {os.getpid()} {os.environ.get('SLURM_JOB_ID', '')}\n")
        return True

    def attempts(self, tid):
        p = self._p("failed", tid) + ".attempts"
        try:
            with open(p) as f:
                return int(f.read() or 0)
        except FileNotFoundError:
            return 0

    def next_task(self):
        now = self._now()
        waiting = False
        for i in self.order:
            t = self.tasks[i]
            tid = t["id"]
            if self.done(tid) or self.failed(tid):
                continue
            if not all(self.done(d) for d in t["after"]):
                if not any(self.failed(d) for d in t["after"]):
                    waiting = True
                continue
            if self.try_claim(tid, now):
                return t, waiting
            waiting = True  # claimed by a live worker
        return None, waiting

    def run(self, t):
        tid = t["id"]
        c = self._p("claims", tid)
        stop = threading.Event()

        def beat():
            while not stop.wait(min(60.0, self.stale / 4)):
                try:
                    os.utime(os.path.join(c, "heartbeat"))
                except OSError:
                    pass

        th = threading.Thread(target=beat, daemon=True)
        th.start()
        log = self._p("logs", tid) + ".log"
        t0 = time.time()
        with open(log, "a") as f:
            f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {socket.gethostname()} "
                    f"job {os.environ.get('SLURM_JOB_ID', '')}: {' '.join(t['cmd'])}\n")
            f.flush()
            rc = subprocess.call(t["cmd"], stdout=f, stderr=subprocess.STDOUT, cwd=self.cwd)
        stop.set()
        th.join()
        dt = time.time() - t0
        if rc == 0:
            with open(self._p("done", tid), "w") as f:
                f.write(f"{dt:.1f}\n")
        else:
            n = self.attempts(tid) + 1
            with open(self._p("failed", tid) + ".attempts", "w") as f:
                f.write(str(n))
            if n >= self.max_attempts:
                with open(self._p("failed", tid), "w") as f:
                    f.write(f"rc {rc} after {n} attempts, see {log}\n")
        shutil.rmtree(c, ignore_errors=True)
        print(f"{time.strftime('%H:%M:%S')} {tid}: rc {rc} in {dt:.0f} s", flush=True)
        return rc


def work(a):
    pool = Pool(a.pool, a.stale, a.max_attempts)
    pool.cwd = a.cwd
    n, idle = 0, 0.0
    while True:
        t, waiting = pool.next_task()
        if t is not None:
            pool.run(t)
            n, idle = n + 1, 0.0
        elif waiting and idle < 60 * a.idle_exit:
            # Dependencies still running elsewhere. Wait a while (a finished merge-fit
            # releases many match blocks at once), but do not hold a core for ever:
            # the worker that finishes a dependency always picks up what it releases.
            time.sleep(a.poll)
            idle += a.poll
        else:
            break
    print(f"worker done after {n} tasks", flush=True)


def status(a):
    pool = Pool(a.pool, a.stale, a.max_attempts)
    now = pool._now()
    by = {}
    for t in pool.tasks:
        s = ("done" if pool.done(t["id"]) else "failed" if pool.failed(t["id"])
             else "running" if os.path.isdir(pool._p("claims", t["id"])) and pool._claim_live(t["id"], now)
             else "todo")
        by.setdefault(t["stage"], {}).setdefault(s, 0)
        by[t["stage"]][s] += 1
    for st in ("fit", "merge-fit", "match", "merge-match"):
        print(f"{st:12s}", " ".join(f"{k} {v}" for k, v in sorted(by.get(st, {}).items())))
    bad = [t["id"] for t in pool.tasks if pool.failed(t["id"])]
    if bad:
        print("failed:", ", ".join(bad[:20]), "..." if len(bad) > 20 else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["make-tasks", "work", "status"])
    p.add_argument("--pool", required=True, help="Pool directory (shared by all workers).")
    p.add_argument("--comp", type=int)
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--data-file", default="ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt")
    p.add_argument("--run-name", default="mightee")
    p.add_argument("--fn-library-dir", default=None)
    p.add_argument("--use-physical-scale", dest="use_physical_scale", action="store_true", default=True)
    p.add_argument("--no-physical-scale", dest="use_physical_scale", action="store_false")
    p.add_argument("--fit-ml", action="store_true")
    p.add_argument("--funcs-per-block", type=int, default=1000,
                   help="Unique functions per fit block (comp 9: 28465 -> 29 blocks per galaxy).")
    p.add_argument("--rows-per-block", type=int, default=20000,
                   help="all_equations rows per match block (comp 9: 772515 -> 39 blocks per galaxy).")
    p.add_argument("--python", default=None, help="Interpreter for the tasks (default: this one).")
    p.add_argument("--force", action="store_true")
    p.add_argument("--cwd", default=os.getcwd(), help="Directory the tasks run in (outputs go to CWD/fitting).")
    p.add_argument("--stale", type=float, default=float(os.environ.get("MIGHTEE_POOL_STALE_MIN", 15)),
                   help="Minutes without heartbeat before a claim is taken over (env MIGHTEE_POOL_STALE_MIN).")
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--poll", type=float, default=60.0, help="Seconds between checks while waiting on dependencies.")
    p.add_argument("--idle-exit", type=float, default=30.0,
                   help="Minutes a worker waits for dependencies to finish before exiting.")
    a = p.parse_args()
    {"make-tasks": make_tasks, "work": work, "status": status}[a.cmd](a)
