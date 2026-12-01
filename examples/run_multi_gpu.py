#!/usr/bin/env python3
"""Run finiteT-main.py with one JAX process per explicitly selected GPU.

Example: python examples/run_multi_gpu.py --devices 0,1 -- Lx=2 Ly=2 ...
The devices must already be assigned to the user; this does not reserve them.
"""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def worker():
    import jax
    import numpy as np
    import runpy

    jax.distributed.initialize(
        coordinator_address=os.environ["FINITET_COORDINATOR"],
        num_processes=int(os.environ["FINITET_PROCESS_COUNT"]),
        process_id=int(os.environ["FINITET_PROCESS_INDEX"]),
        local_device_ids=[0],
    )
    os.environ["FINITET_DISTRIBUTED_INITIALIZED"] = "1"
    jax.sharding.set_mesh(jax.sharding.Mesh(np.asarray(jax.devices()), ("S",)))
    main = Path(__file__).resolve().parents[1] / "finiteT-main.py"
    sys.path.insert(0, str(main.parent))
    sys.argv = [str(main), *sys.argv[2:]]
    runpy.run_path(str(main), run_name="__main__")
    jax.distributed.shutdown()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True,
                        help="comma-separated allocated GPU indices or UUIDs")
    parser.add_argument("arguments", nargs=argparse.REMAINDER,
                        help="finiteT-main.py overrides after --")
    args = parser.parse_args()
    devices = [device.strip() for device in args.devices.split(",")]
    if len(devices) < 2 or any(not device for device in devices) or len(set(devices)) != len(devices):
        parser.error("--devices must list at least two distinct GPUs")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask and not set(devices).issubset({item.strip() for item in mask.split(",")}):
        parser.error("--devices must be within the existing CUDA_VISIBLE_DEVICES assignment")
    arguments = args.arguments
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]

    # Select a local coordinator port before importing JAX in any worker.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        coordinator = f"127.0.0.1:{sock.getsockname()[1]}"
    base = os.environ.copy()
    base.update(NETKET_SHARDING="1", FINITET_DISABLE_SHARDING="0",
                FINITET_COORDINATOR=coordinator, FINITET_PROCESS_COUNT=str(len(devices)))
    base.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    no_proxy = ",".join(filter(None, [base.get("NO_PROXY", ""), "localhost", "127.0.0.1"]))
    base["NO_PROXY"] = base["no_proxy"] = no_proxy
    processes = []
    def stop_on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop_on_signal)
    try:
        for rank, device in enumerate(devices):
            env = base.copy()
            env.update(CUDA_VISIBLE_DEVICES=device, FINITET_PROCESS_INDEX=str(rank))
            processes.append(subprocess.Popen([sys.executable, __file__, "--worker", *arguments], env=env))
        while any(process.poll() is None for process in processes):
            failed = next((process.returncode for process in processes
                           if process.poll() is not None and process.returncode), None)
            if failed is not None:
                raise RuntimeError(f"a GPU worker exited with status {failed}")
            time.sleep(0.2)
        if any(process.returncode for process in processes):
            raise RuntimeError("a GPU worker failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 5
        for process in processes:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
        for process in processes:
            process.wait()


if __name__ == "__main__":
    main()
