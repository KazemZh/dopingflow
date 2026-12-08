"""ML-only benchmark worker with process memory high-water marks.

The original DFT worker is deliberately unchanged so existing DFT cache keys
remain valid. Memory is measured outside the timed evaluation calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from dopingflow.benchmark_worker import (
    atomic_json, digest, metadata, build, atoms_from, evaluate,
)


def peak_ram_mib():
    """OS process peak RSS; excludes other processes and child processes."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss) / (1024 ** 2 if sys.platform == "darwin" else 1024)
    except (ImportError, OSError, AttributeError):
        return None


def process_gpu_mib(pid):
    """Sample NVIDIA compute-process memory, summing entries for this PID."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values = []
    for line in result.stdout.splitlines():
        fields = line.split(",")
        if len(fields) != 2:
            continue
        try:
            if int(fields[0].strip()) == pid:
                values.append(float(fields[1].strip()))
        except ValueError:
            continue
    return sum(values) if values else None


class MemoryMonitor:
    """Track process RSS and sampled GPU VRAM from initialization to exit."""

    def __init__(self, device, interval=0.5):
        self.device = device
        self.interval = interval
        self.gpu_peak = None
        self.stop = threading.Event()
        self.thread = None

    def _sample(self):
        value = process_gpu_mib(os.getpid())
        if value is not None:
            self.gpu_peak = value if self.gpu_peak is None else max(self.gpu_peak, value)

    def _loop(self):
        while not self.stop.is_set():
            self._sample()
            self.stop.wait(self.interval)

    def start(self):
        if self.device == "cuda":
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def snapshot(self):
        reserved = None
        torch = sys.modules.get("torch")
        if self.device == "cuda" and torch is not None:
            try:
                if torch.cuda.is_initialized():
                    reserved = sum(torch.cuda.max_memory_reserved(i)
                                   for i in range(torch.cuda.device_count())) / 1024 ** 2
            except (RuntimeError, AttributeError, OSError):
                pass
        return dict(peak_ram_mib=peak_ram_mib(), peak_gpu_mib=self.gpu_peak,
                    peak_torch_reserved_mib=reserved)

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            self._sample()
        return self.snapshot()


def run(job, dataset, output, probe=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    monitor = MemoryMonitor(job["device"])
    monitor.start()
    try:
        start = time.perf_counter()
        calc = build(job)
        if job["device"] == "cuda" and job["backend"] in ("m3gnet", "grace"):
            import tensorflow as tf
            if not tf.config.list_logical_devices("GPU"):
                raise RuntimeError("CUDA requested but no TensorFlow GPU is visible")
        init_seconds = time.perf_counter() - start
        meta = metadata(job)
        # Old ML results lack memory metrics. Invalidate ML-only cache entries
        # while leaving original GPAW code/signature entirely untouched.
        meta["code"]["benchmark_memory_worker.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        signature = digest([{k: v for k, v in job.items() if k != "resume"}, meta])
        atomic_json(output / "metadata.json", dict(job=job, metadata=meta, signature=signature,
                                                  initialization_seconds=init_seconds))
        if probe:
            return
        results = {}
        for record in dataset:
            key = digest([signature, record["geometry"], record.get("scaling", False)])
            path = output / "cache" / (key + ".json")
            try:
                if job.get("resume", True) and path.exists():
                    result = json.loads(path.read_text())
                    if result.get("status") == "ok":
                        results[record["id"]] = result
                        continue
                atoms = atoms_from(record)
                for _ in range(job["warmup_runs"]):
                    evaluate(calc, atoms, job["stress"])
                times = []
                for _ in range(job["timing_repeats"]):
                    result = evaluate(calc, atoms, job["stress"])
                    times.append(result["seconds"])
                result.update(status="ok", seconds=statistics.median(times),
                              timing_samples=times, timing_kind="steady_state",
                              **monitor.snapshot())
                atomic_json(path, result)
            except Exception as exc:
                result = dict(status="error", error=f"{type(exc).__name__}: {exc}",
                              **monitor.snapshot())
            results[record["id"]] = result
            atomic_json(output / "results.json", results)
            print(record["id"], result["status"], result.get("error", ""), flush=True)
        atomic_json(output / "results.json", results)
    finally:
        atomic_json(output / "memory.json", monitor.finish())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("output")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text())
    run(request["job"], request["dataset"], args.output, args.probe)


if __name__ == "__main__":
    main()
