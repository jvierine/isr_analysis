"""Schedule Rust BELLA fits over MPI. All ranks need the same input and output paths."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import heapq
import os
from pathlib import Path
import socket
import subprocess
import time

CADENCES = (1800, 540, 60)
WORK, DONE, STOP = 1, 2, 3
MPI = None


def tag(seconds):
    return f"{seconds // 3600:02}{seconds // 60 % 60:02}{seconds % 60:02}"


def index_records(root):
    records = defaultdict(list)
    days = set()
    for path in sorted(root.rglob("*.mat.bz2")):
        name = path.name[:-8]
        if len(name) != 8 or not name.isascii() or not name.isdecimal():
            continue
        day, seconds = divmod(int(name), 86400)
        days.add(day)
        for cadence in CADENCES:
            records[cadence, seconds // cadence * cadence].append(str(path))
    if len(days) != 1 or not records:
        raise ValueError("expected native BELLA records for exactly one UTC day")
    return records


def dependencies(key, records):
    cadence, seconds = key
    stage = CADENCES.index(cadence)
    if not stage:
        return []
    coarse = CADENCES[stage - 1]
    center = seconds + cadence // 2
    left = (center - coarse // 2) // coarse * coarse
    return [parent for t in (left, left + coarse) if (parent := (coarse, t)) in records]


def fit_window(paths, payload, original_affinity):
    (cadence, seconds), records, seeds, cores = payload
    output = paths.output / str(cadence) / tag(seconds)
    partial = output.with_suffix(".partial")
    env = os.environ.copy()
    for option in ("EISCAT_INITIAL_PROFILE", "EISCAT_INITIAL_PROFILE_RIGHT"):
        env.pop(option, None)
    for option, path in zip(("EISCAT_INITIAL_PROFILE", "EISCAT_INITIAL_PROFILE_RIGHT"), seeds):
        env[option] = str(path)
    env.update(RAYON_NUM_THREADS=str(len(cores)), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    try:
        os.sched_setaffinity(0, cores)
        with output.with_suffix(".log").open("w") as log:
            completed = subprocess.run(
                [str(paths.binary), "fit-gates", str(paths.layout), str(partial), str(paths.block),
                 tag(seconds), tag(seconds + cadence), *records],
                stdout=log, stderr=subprocess.STDOUT, env=env, check=False,
            )
        if completed.returncode == 0:
            partial.rename(output.with_suffix(".h5"))
            return "ok"
        partial.unlink(missing_ok=True)
        message = output.with_suffix(".log").read_text(errors="replace")
        if message.strip() == "Error: Need at least four transmitted records":
            return "insufficient_records"
        return f"failed: {output.with_suffix('.log')}"
    finally:
        os.sched_setaffinity(0, original_affinity)


def run_scheduler(comm, paths, placements, started):
    records = index_records(paths.records)
    parents = {key: dependencies(key, records) for key in records}
    pending = {key: len(parents[key]) for key in records}
    children = defaultdict(list)
    for key, seeds in parents.items():
        for seed in seeds:
            children[seed].append(key)
    paths.output.mkdir()
    for cadence in CADENCES:
        (paths.output / str(cadence)).mkdir()

    def mark(name, timestamp=None):
        (paths.output / name).write_text(f"{time.time() if timestamp is None else timestamp:.6f}\n")

    mark("start_epoch", started)
    ready_heap = []

    def enqueue(key):
        heapq.heappush(ready_heap, (-key[0], -len(records[key]), key[1]))

    for key, count in pending.items():
        if not count:
            enqueue(key)
    free = set(range(len(placements)))
    active = {}
    completed = {}
    remaining = {cadence: sum(key[0] == cadence for key in records) for cadence in CADENCES}
    stage_started = set()
    local = {}
    failures = []

    def finish(rank, result):
        key, occupied = active.pop(rank)
        free.update(occupied)
        completed[key] = result
        if result.startswith("failed"):
            failures.append((key, result))
        remaining[key[0]] -= 1
        if not remaining[key[0]]:
            mark(f"finish_{key[0]}")
        for child in children[key]:
            pending[child] -= 1
            if not pending[child]:
                enqueue(child)

    with ThreadPoolExecutor(max_workers=len(placements) if comm is None else 1) as executor:
        while ready_heap or active:
            while ready_heap and free:
                inverse_cadence, _, seconds = heapq.heappop(ready_heap)
                cadence = -inverse_cadence
                key = cadence, seconds
                rank = min(free)
                host, affinity = placements[rank]
                # Only borrow idle ranks from the same host. Reserve enough
                # slots for the other ready windows so that stage tails do
                # not crowd out short fits.
                helpers = sorted(r for r in free if r != rank and placements[r][0] == host)
                max_threads = 4 if cadence == 1800 else 2 if cadence == 540 else 1
                spare = min(len(helpers), max(0, len(free) - len(ready_heap) - 1), max_threads - 1)
                occupied = [rank, *helpers[:spare]]
                cores = [min(placements[r][1]) for r in occupied]
                free.difference_update(occupied)
                seeds = [paths.output / str(c) / (tag(t) + ".h5") for c, t in parents[key]
                         if completed[(c, t)] == "ok"]
                if cadence not in stage_started:
                    mark(f"start_{cadence}")
                    stage_started.add(cadence)
                payload = key, records[key], seeds, cores
                active[rank] = key, occupied
                if comm is None or rank == 0:
                    local[rank] = executor.submit(fit_window, paths, payload, affinity)
                else:
                    comm.send(payload, dest=rank, tag=WORK)
            for rank in list(local):
                if local[rank].done():
                    finish(rank, local.pop(rank).result())
            if comm is not None:
                status = MPI.Status()
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=DONE, status=status):
                    rank = status.Get_source()
                    finish(rank, comm.recv(source=rank, tag=DONE))
            if active and (not ready_heap or not free):
                time.sleep(0.001)
    mark("finish_epoch")
    if comm is not None:
        for rank in range(1, len(placements)):
            comm.send(None, dest=rank, tag=STOP)
    for cadence in CADENCES:
        outcomes = [result for key, result in completed.items() if key[0] == cadence]
        print(f"{cadence}s: {outcomes.count('ok')} fits, "
              f"{outcomes.count('insufficient_records')} insufficient windows", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} unexpected fit failures: {failures[:5]}")


def main():
    global MPI
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "layout", "records", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--shared-memory", action="store_true",
                        help="use the same queue on a single node without MPI workers")
    paths = parser.parse_args()
    started = time.time()
    affinity = os.sched_getaffinity(0)
    if paths.shared_memory:
        if int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) != 1:
            raise RuntimeError("launch --shared-memory without mpirun")
        placements = [(socket.gethostname(), {cpu}) for cpu in sorted(affinity)]
        run_scheduler(None, paths, placements, started)
        return
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    placements = comm.gather((socket.gethostname(), affinity))
    if rank == 0:
        # Each rank reserves one distinct physical-core binding. A one-rank
        # invocation can also be used for a local smoke test.
        if len({(host, min(cpus)) for host, cpus in placements}) != len(placements):
            raise RuntimeError("use MPI core binding so ranks get distinct CPUs")
        run_scheduler(comm, paths, placements, started)
        return
    status = MPI.Status()
    while True:
        payload = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == STOP:
            break
        comm.send(fit_window(paths, payload, affinity), dest=0, tag=DONE)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        if MPI is not None:
            MPI.COMM_WORLD.Abort(1)
        raise SystemExit(1)
