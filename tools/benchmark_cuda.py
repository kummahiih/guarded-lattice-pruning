"""Run paired GPU-12 trials in fresh processes on the designated Linux desktop."""

import argparse
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

from guarded_lattice_pruning._benchmark_memory import preflight
from guarded_lattice_pruning._benchmark_report import STAGES, summarize, time_gate


SHAPES = ((768, 192), (1536, 384), (4096, 1024), (11008, 2752), (12288, 4096))


def _read_number(path, label):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(label + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _worker(pipe, case, threads, repeats):
    with pipe:
        try:
            import torch

            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
            if not torch.version.cuda or not torch.cuda.is_available():
                raise RuntimeError("real CUDA required on cuda:0")
            from guarded_lattice_pruning._torch_benchmark import measure

            device = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(0), threads=torch.get_num_threads(),
                          interop=torch.get_num_interop_threads())
            available = _read_number("/proc/meminfo", "MemAvailable")
            if not available:
                raise RuntimeError("cannot determine available host memory")
            result = measure(*case, repeats, available * 1024)
            if result["status"] == "measured":
                result.update(rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                              written_bytes=_read_number("/proc/self/io", "write_bytes"))
            pipe.send((device, result))
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"[:300]
            pipe.send((None, dict(status="failed", reason=reason)))


def _isolated(case, args, deadline):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    worker = context.Process(target=_worker, args=(writer, case, args.threads, args.repeats))
    worker.start()
    writer.close()
    try:
        with reader:
            if not reader.poll(max(0, deadline - perf_counter())):
                return None, dict(status="failed", reason="worker exceeded wall budget")
            device, result = reader.recv()
        worker.join(timeout=max(0, deadline - perf_counter()))
        if worker.exitcode != 0:
            return None, dict(status="failed", reason=f"worker exit {worker.exitcode}")
        return device, result
    except EOFError:
        return None, dict(status="failed", reason="worker stopped without measurements")
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
        worker.close()


def _emit(row):
    # Round only the display, after computing paired statistics.
    def compact(value):
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [compact(x) for x in value]
        if isinstance(value, float):
            return float(f"{value:.7g}")
        return value

    print(json.dumps(compact(row), allow_nan=False, separators=(",", ":")), flush=True)


def _sweep(args):
    deadline = perf_counter() + args.seconds
    device = None
    rows = []
    seconds_4096 = None
    for width, outputs in SHAPES:
        begin = perf_counter()
        reason = time_gate(width, seconds_4096, deadline - begin)
        if width > args.max_width:
            reason = "above requested maximum width"
        if reason:
            rows.append(dict(shape=[width, outputs], status="declined", reason=reason))
            _emit(rows[-1])
            continue

        for workload, policy in product(("score", "one", "two"), ("fp64", "fp32")):
            case = (width, outputs, workload, policy)
            if perf_counter() >= deadline:
                current, row = None, dict(status="declined", reason="wall budget exhausted")
            else:
                current, row = _isolated(case, args, deadline)
            if current and device is None:
                device = current
                _emit(device)
            if current and current != device:
                row = dict(status="failed", reason="device or build changed between workers")
            rows.append(dict(case=case, **row))
            _emit(rows[-1])
            if row["status"] == "failed":
                return rows
            if row["status"] == "declined":
                # Admission prices the largest workload, so stop this width.
                break
        else:
            if width == 4096:
                seconds_4096 = perf_counter() - begin
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3, help="warm repetitions per device")
    parser.add_argument("--seconds", type=int, default=600, help="whole sweep wall budget")
    parser.add_argument("--max-width", type=int, choices=[d for d, _ in SHAPES], default=12288)
    parser.add_argument("--estimate", action="store_true", help="print memory estimates only")
    args = parser.parse_args()
    if not (1 <= args.threads <= 32 and 1 <= args.repeats <= 30 and 1 <= args.seconds <= 3600):
        parser.error("use 1-32 threads, 1-30 repeats and 1-3600 seconds")

    if args.estimate:
        for d, o in SHAPES:
            size = preflight(d, o, free_gpu=12 << 30, available_host=20 << 30)
            _emit(dict(shape=[d, o], status="estimate", **size._asdict()))
        return 0

    # These settings belong to this invocation and its spawned workers.
    os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      OPENBLAS_NUM_THREADS=str(args.threads), PYTHONDONTWRITEBYTECODE="1")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    _emit(dict(revision=revision, python=platform.python_version(), settings=vars(args),
               stages=STAGES))
    rows = _sweep(args)
    totals = summarize(rows)
    _emit(totals)
    exports = any(r["status"] == "measured" and r["case"][2] != "score" for r in rows)
    return int(bool(totals["failed"]) or not exports)


if __name__ == "__main__":
    raise SystemExit(main())
