"""Manage two dedicated local services for the lifetime of one Linux command."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def validate_local_target(args):
    """Check managed service arguments without inspecting the runtime or starting services."""
    if (args.model, args.policy_url, args.flux_url) != (
            "cineevolve-final", "http://127.0.0.1:18000", "http://127.0.0.1:18080"):
        raise ValueError("Omit --local to connect to custom services.")


def launch_specs(args):
    validate_local_target(args)
    devices = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")]
    if len(devices) < 2 or any(not d.isdecimal() for d in devices[:2]) or int(devices[0]) == int(devices[1]):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to two different GPU indices, e.g. 0,1.")
    env_root = Path(os.environ.get("CINEEVOLVE_ENV_ROOT", "~/.venvs/cineevolve")).expanduser().absolute()
    specs = []
    for i, (role, script, port, model, manifest, flags) in enumerate([
        ("policy", "serve_policy.sh", 18000, "cineevolve-final", "models/final.sha256.json",
         ["--max-num-seqs", "1", "--disable-prefix-cache"]),
        ("image", "serve_flux.sh", 18080, "FLUX.2-klein-9B", "configs/inference/flux_diffusers_22.sha256.json",
         ["--output-root", str(ROOT / "outputs"), "--eager-load"]),
    ]):
        python = env_root / role / "bin" / "python"
        if not os.access(python, os.X_OK):
            raise ValueError(f"Missing {python}. Check CINEEVOLVE_ENV_ROOT.")
        directory = ROOT / "models" / model
        # Full SHA-256 is checked at install. Detect missing or truncated files before loading CUDA.
        for entry in json.loads((ROOT / manifest).read_text(encoding="utf-8"))["files"]:
            f = directory / entry["path"]
            if not f.is_file() or f.stat().st_size != entry["size"]:
                raise ValueError(f"Missing or truncated {f}. Run tools/prepare_models.py first.")
        with socket.socket() as probe:
            try:
                # Ignore connections in TIME_WAIT after a previous run. Never share a listener.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
                probe.listen(1)
            except OSError:
                raise RuntimeError(f"Port {port} busy. Omit --local for existing services.") from None
        command = ["bash", str(ROOT / "scripts" / script), "--model", str(directory), *flags]
        env = dict(os.environ, PYTHON=str(python), CUDA_VISIBLE_DEVICES=devices[i],
                   PATH=str(python.parent) + os.pathsep + os.environ.get("PATH", ""),
                   PYTHONPATH=str(ROOT / "src"), PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1")
        specs.append((role, command, env))
    return specs


def signal_groups(children, signum):
    """Only send signals to the dedicated sessions created by this launcher."""
    alive = []
    for process in children:
        process.poll()  # Reap a finished leader without losing track of its workers.
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            continue
        alive.append(process)
    return alive


def stop_children(children):
    # A vLLM worker can outlive its leader. Wait for the whole group, not only Popen.
    pending = signal_groups(children, signal.SIGTERM)
    deadline = time.monotonic() + 20
    while pending and time.monotonic() < deadline:
        time.sleep(0.1)
        pending = signal_groups(pending, 0)
    if pending:
        signal_groups(pending, signal.SIGKILL)
    for process in children:
        process.wait()


@contextmanager
def services(args, check):
    if not args.local:
        check(args)
        yield
        return
    specs = launch_specs(args)
    logs = ROOT / "outputs"
    logs.mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix=".services-", dir=logs))
    print(f"Starting CineEvolve and FLUX. Service logs: {logs}", flush=True)
    children = []
    hangup = getattr(signal, "SIGHUP", None)
    launching = False
    interrupt_pending = False

    def interrupt(signum, frame):
        nonlocal interrupt_pending
        # Popen may have created a session that cleanup cannot reach until append returns.
        if launching:
            interrupt_pending = True
            return
        # Interrupt active HTTP requests before the client joins its worker threads.
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        signal_groups(children, signal.SIGTERM)
        raise KeyboardInterrupt

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    if hangup is not None and signal.getsignal(hangup) != signal.SIG_IGN:
        previous[hangup] = signal.getsignal(hangup)
    for sig in previous:
        signal.signal(sig, interrupt)
    try:
        for name, command, env in specs:
            with (logs / (name + ".log")).open("xb") as log:
                launching = True
                children.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                 stderr=subprocess.STDOUT, start_new_session=True))
                launching = False
                if interrupt_pending:
                    raise KeyboardInterrupt
        deadline = time.monotonic() + 900
        while True:
            for child, (name, _, _) in zip(children, specs):
                if child.poll() is not None:
                    raise RuntimeError(f"{name} exited. See {logs / (name + '.log')}")
            try:
                check(args)
                break
            except RuntimeError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Startup timed out. See {logs}. {exc}") from None
                time.sleep(2)
        yield
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_children(children)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
