"""Task execution for packed single-GPU jobs and claim-queue workers.

  python -m asink.runner pack   --tasks queue/<g>/tasks.jsonl --pack queue/<g>/pack_000.txt
  python -m asink.runner worker --queue queue/<g> [--max_tasks N]
  python -m asink.runner status --tasks queue/<g>/tasks.jsonl
  python -m asink.runner recover --queue queue/<g>        # requeue 'running' tasks of dead jobs

A task is done iff its results row exists; anything else is rerun (resuming from latest.pt).
A task runs under an atomic claim (mkdir runs/locks/<group>/<name>), so the same run never executes
twice at once, whichever path started it (packed job or queue worker). The owner
refreshes a heartbeat (mtime of the owner file) every minute; a claim is taken over when its heartbeat
is older than 15 min (e.g. a preempted job, requeued under the same job id) or its owner is gone.
"""
import argparse
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

from .config import build_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tasks(path):
    with open(path) as f:
        return {t["id"]: t for t in map(json.loads, f) if t}


def row_path(task):
    cfg = build_config(os.path.join(REPO, task["config"]), task.get("overrides", []))
    return os.path.join(REPO, cfg["results_root"], cfg["group"], cfg["name"] + ".json"), cfg


HELD = 4   # run_task: another live job holds this task's claim
HEARTBEAT_S, STALE_S = 60, 15 * 60


def _owner_alive(owner):
    """owner = 'slurm:<jobid>' or 'pid:<host>:<pid>'. Unknown -> assume alive (never double-run)."""
    try:
        kind, rest = owner.split(":", 1)
        if kind == "slurm":
            out = subprocess.run(["squeue", "-h", "-j", rest, "-o", "%T"], capture_output=True, text=True, timeout=60)
            if out.returncode != 0 and "Invalid job id" in out.stderr:
                return False
            return out.returncode != 0 or bool(out.stdout.strip())   # squeue hiccup -> alive
        host, pid = rest.rsplit(":", 1)
        if host != socket.gethostname():
            return True
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return True


def _claim_task(lock):
    """Atomically claim a task. Returns True if claimed, False if a live owner holds it."""
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    me = (f"slurm:{os.environ['SLURM_JOB_ID']}" if os.environ.get("SLURM_JOB_ID")
          else f"pid:{socket.gethostname()}:{os.getpid()}")
    for _ in range(2):
        try:
            os.mkdir(lock)
            with open(os.path.join(lock, "owner"), "w") as f:
                f.write(me)
            return True
        except FileExistsError:
            try:
                owner = open(os.path.join(lock, "owner")).read().strip()
            except OSError:
                owner = ""
            if not owner:              # claim being written right now, or a crash between mkdir and write
                time.sleep(5)
                try:
                    owner = open(os.path.join(lock, "owner")).read().strip()
                except OSError:
                    owner = "unknown:"
            if owner == me:
                return True
            try:
                fresh = time.time() - os.path.getmtime(os.path.join(lock, "owner")) < STALE_S
            except OSError:
                fresh = False
            if fresh and _owner_alive(owner):
                return False
            stale = f"{lock}.stale.{os.getpid()}"
            try:
                os.rename(lock, stale)   # only one taker wins the rename
                shutil.rmtree(stale, ignore_errors=True)
                print(f"[runner] took over stale claim from {owner}", flush=True)
            except OSError:
                return False
    return False


def run_task(task, log_dir):
    rp, cfg = row_path(task)
    if os.path.exists(rp):
        print(f"[runner] done already: {task['id']}", flush=True)
        return 0
    lock = os.path.join(REPO, "runs", "locks", cfg["group"], cfg["name"])
    if not _claim_task(lock):
        print(f"[runner] held by another job: {task['id']}", flush=True)
        return HELD
    stop = threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT_S):
            try:
                os.utime(os.path.join(lock, "owner"))
            except OSError:
                pass
    threading.Thread(target=beat, daemon=True).start()
    try:
        return _run_claimed(task, log_dir, rp, cfg)
    finally:
        stop.set()
        shutil.rmtree(lock, ignore_errors=True)


def _run_claimed(task, log_dir, rp, cfg):
    if os.path.exists(rp):   # finished by another job between the check and the claim
        return 0
    os.makedirs(log_dir, exist_ok=True)
    log = os.path.join(log_dir, f"{cfg['name']}.log")
    cmd = [sys.executable, "-m", "asink.train", "--config", os.path.join(REPO, task["config"])] + task.get("overrides", [])
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n==== {time.strftime('%F %T')} job={os.environ.get('SLURM_JOB_ID')} {' '.join(cmd)}\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    ok = os.path.exists(rp)
    print(f"[runner] {task['id']} rc={rc} row={'yes' if ok else 'NO'} {time.time()-t0:.0f}s", flush=True)
    return rc if rc != 0 else (0 if ok else 3)


def cmd_pack(a):
    tasks = load_tasks(a.tasks)
    ids = [l.strip() for l in open(a.pack) if l.strip()]
    log_dir = os.path.join(os.path.dirname(a.tasks), "logs")
    deadline = time.time() + a.budget_min * 60 if a.budget_min else None
    failed = []
    started = False   # the first unfinished task always starts (it resumes across jobs), so a pack
    for tid in ids:   # can never loop on resubmission without making progress
        if started and deadline and time.time() + tasks[tid].get("est_min", 0) * 60 > deadline:
            if not os.path.exists(row_path(tasks[tid])[0]):
                print(f"[runner] budget left too small for {tid}; exiting for resubmission", flush=True)
                sys.exit(99)
            continue
        was_done = os.path.exists(row_path(tasks[tid])[0])
        rc = run_task(tasks[tid], log_dir)
        if rc == HELD:   # another job is running this pack: it owns the rest (pack order matters,
            print("[runner] pack is being run by another job; leaving it", flush=True)   # e.g. probe -> injection)
            sys.exit(0)
        started = started or not was_done
        if rc == 99:   # preempted / time limit: latest.pt saved, resubmit the same pack
            sys.exit(99)
        if rc != 0:
            failed.append(tid)
    print(f"[runner] pack finished; failed={failed}", flush=True)
    sys.exit(1 if failed else 0)


def _claim(qdir):
    for p in sorted(glob.glob(os.path.join(qdir, "ready", "*.json"))):
        tag = f"{os.environ.get('SLURM_JOB_ID', 'local')}.{os.getpid()}"
        dst = os.path.join(qdir, "running", os.path.basename(p)[:-5] + f".{tag}.json")
        try:
            os.rename(p, dst)
            return dst
        except OSError:
            continue
    return None


def cmd_worker(a):
    for d in ("ready", "running", "done", "failed"):
        os.makedirs(os.path.join(a.queue, d), exist_ok=True)
    n = 0
    while a.max_tasks == 0 or n < a.max_tasks:
        c = _claim(a.queue)
        if c is None:
            break
        task = json.load(open(c))
        rc = run_task(task, os.path.join(a.queue, "logs"))
        base = os.path.basename(c)
        if rc in (0, HELD):
            os.rename(c, os.path.join(a.queue, "done", base))
        elif rc == 99:
            os.rename(c, os.path.join(a.queue, "ready", task["id"] + ".json"))
            sys.exit(99)
        else:
            os.rename(c, os.path.join(a.queue, "failed", base[:-5] + f".rc{rc}.json"))
        n += 1


def cmd_recover(a):
    try:
        live = set(subprocess.check_output(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"]).decode().split())
    except Exception:
        live = set()
    for p in glob.glob(os.path.join(a.queue, "running", "*.json")):
        job = os.path.basename(p).split(".")[-3] if p.count(".") >= 3 else ""
        if job not in live:
            tid = json.load(open(p))["id"]
            os.rename(p, os.path.join(a.queue, "ready", tid + ".json"))
            print("requeued", tid)


def cmd_status(a):
    tasks = load_tasks(a.tasks)
    if a.pack:
        ids = [l.strip() for l in open(a.pack) if l.strip()]
        tasks = {i: tasks[i] for i in ids}
    done = sum(os.path.exists(row_path(t)[0]) for t in tasks.values())
    print(("all done " if done == len(tasks) else "") + f"{done}/{len(tasks)} tasks have result rows")


def cmd_enqueue(a):
    tasks = load_tasks(a.tasks)
    os.makedirs(os.path.join(a.queue, "ready"), exist_ok=True)
    n = 0
    for tid, t in tasks.items():
        if os.path.exists(row_path(t)[0]):
            continue
        json.dump(t, open(os.path.join(a.queue, "ready", tid + ".json"), "w"))
        n += 1
    print(f"enqueued {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack"); p.add_argument("--tasks", required=True); p.add_argument("--pack", required=True)
    p.add_argument("--budget_min", type=float, default=0)
    p = sp.add_parser("worker"); p.add_argument("--queue", required=True); p.add_argument("--max_tasks", type=int, default=0)
    p = sp.add_parser("recover"); p.add_argument("--queue", required=True)
    p = sp.add_parser("status"); p.add_argument("--tasks", required=True); p.add_argument("--pack", default=None)
    p = sp.add_parser("enqueue"); p.add_argument("--tasks", required=True); p.add_argument("--queue", required=True)
    a = ap.parse_args()
    {"pack": cmd_pack, "worker": cmd_worker, "recover": cmd_recover, "status": cmd_status, "enqueue": cmd_enqueue}[a.cmd](a)
