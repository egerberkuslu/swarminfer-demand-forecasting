"""Resumable pool of worker processes that share the one GPU (rev1/BUILD_SPEC.md, "Parallel runner").

    rc = run_jobs(jobs, fn, n_workers=6)

A job is a picklable dict with the key "out" (the output path that fn writes) and optionally "name". fn must be a top-level
function of an importable module (workers are started with the spawn method, which CUDA needs); it is called as fn(job) and
must write job["out"]. A job whose output exists is skipped. Each worker is a persistent process (models loaded by fn may be
cached in the worker between jobs) with torch.set_num_threads(threads). The manager hands one job at a time to each idle
worker, so it always knows which job a worker holds: a worker that dies is restarted and its job counts as one failed attempt.
A failed job is tried once more; one line per finished or failed job goes to out/PROGRESS_REV1.md. Returns 0, or 1 if any
job failed twice.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import traceback
from pathlib import Path

import rev1_lib as L

MAX_ATTEMPTS = 2


def _worker(wid, inbox, results, fn, threads):
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    try:
        import torch

        torch.set_num_threads(threads)
    except ImportError:
        pass
    while True:
        item = inbox.get()
        if item is None:
            return
        i, job = item
        t0 = time.time()
        try:
            fn(job)
            if not Path(job["out"]).exists():
                raise RuntimeError(f"fn returned without writing {job['out']}")
            results.put(("ok", wid, i, time.time() - t0, ""))
        except Exception:
            results.put(
                ("err", wid, i, time.time() - t0, traceback.format_exc(limit=5))
            )


def run_jobs(jobs, fn, n_workers=6, threads=2, log=None) -> int:
    """Run fn over the jobs whose output does not exist yet; see the module docstring."""
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    L.progress(
        f"parallel: {len(todo)} of {len(jobs)} jobs to run on {n_workers} workers",
        path=log,
    )
    if not todo:
        return 0
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    pending = list(range(len(todo)))[::-1]  # stack: pop() gives the first job
    attempts = [0] * len(todo)
    failed, n_done = [], 0
    workers, holding = {}, {}

    def start(wid):
        inbox = ctx.Queue()
        p = ctx.Process(
            target=_worker, args=(wid, inbox, results, fn, threads), daemon=False
        )  # not daemonic: a job may start its own child processes
        p.start()
        workers[wid], holding[wid] = (p, inbox), None

    def finish(i, ok, sec, err):
        nonlocal n_done
        name = todo[i].get("name", Path(todo[i]["out"]).name)
        if ok or Path(todo[i]["out"]).exists():
            n_done += 1
            L.progress(f"job ok {name} {sec:.1f} s ({n_done}/{len(todo)})", path=log)
            return
        attempts[i] += 1
        last = err.strip().splitlines()[-1] if err.strip() else "?"
        if attempts[i] < MAX_ATTEMPTS:
            pending.append(i)
            L.progress(
                f"job failed {name} attempt {attempts[i]}, retry: {last}", path=log
            )
        else:
            failed.append(i)
            n_done += 1
            L.progress(
                f"job FAILED {name} after {attempts[i]} attempts: {last}", path=log
            )

    try:
        for wid in range(min(n_workers, len(todo))):
            start(wid)
        while n_done < len(todo):
            for wid, (p, inbox) in workers.items():
                if holding[wid] is None and pending:
                    holding[wid] = pending.pop()
                    inbox.put((holding[wid], todo[holding[wid]]))
            try:
                kind, wid, i, sec, err = results.get(timeout=1.0)
                if (
                    holding[wid] == i
                ):  # else: a late message of a worker already counted as dead
                    holding[wid] = None
                    finish(i, kind == "ok", sec, err)
            except queue.Empty:
                pass
            for wid, (p, _) in list(workers.items()):
                if not p.is_alive():
                    i = holding[wid]
                    L.progress(
                        f"worker {wid} died (exit code {p.exitcode}), restarted",
                        path=log,
                    )
                    start(wid)
                    if i is not None:
                        finish(i, False, 0.0, f"worker died, exit code {p.exitcode}")
        for p, inbox in workers.values():
            inbox.put(None)
        for p, _ in workers.values():
            p.join(timeout=60)
    finally:
        for p, _ in workers.values():
            if p.is_alive():
                p.terminate()
    L.progress(f"parallel: done, {len(failed)} failed twice", path=log)
    return 1 if failed else 0
