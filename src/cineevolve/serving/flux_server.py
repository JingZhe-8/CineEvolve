"""Single-flight FLUX worker for trusted clients on a shared filesystem.

This is not an authenticated public API. Keep it on loopback, or protect it with
an authenticated gateway. Output paths must stay inside --output-root; reference
images must stay there or inside an explicitly allowed --reference-root.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cineevolve.protocol.parser import parse_tool_call
from cineevolve.runtime.models import ImageArtifact
from cineevolve.tools.flux9b import FluxKlein9BExecutor, FluxKleinConfig

MAX_BODY_BYTES = 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--allow-remote", action="store_true", help="Allow a non-loopback bind; requires your own network access controls.")
    parser.add_argument("--model", default=os.environ.get("CINEEVOLVE_FLUX_MODEL"), help="Local FLUX.2-klein-9B path, or CINEEVOLVE_FLUX_MODEL.")
    parser.add_argument("--device", default="cuda:0", help="Index within CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--eager-load", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path(os.environ.get("CINEEVOLVE_OUTPUT_ROOT", "outputs")), help="Only write beneath this directory. Use the same shared directory as the inference CLI.")
    parser.add_argument("--reference-root", type=Path, action="append", default=[], help="Additional read-only input-image roots; repeat as needed.")
    return parser


def validate_bind(host: str, allow_remote: bool) -> None:
    if host == "localhost":
        return
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not allow_remote:
        raise ValueError("non-loopback binding requires --allow-remote and external access controls")


def confined_path(raw: str, roots: list[Path]) -> Path:
    path = Path(raw).expanduser().resolve()
    if not any(path.is_relative_to(root) for root in roots):
        raise ValueError("path is outside the configured filesystem roots")
    return path


class QueuedThreadingHTTPServer(ThreadingHTTPServer):
    """HTTP requests queue; the GPU executor remains single-flight."""

    daemon_threads = True
    request_queue_size = 128


def make_server(args: argparse.Namespace, backend: Any) -> QueuedThreadingHTTPServer:
    output_root = args.output_root.expanduser().resolve()
    read_roots = [output_root, *(p.expanduser().resolve() for p in args.reference_root)]
    execution_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status: int, data: Any) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_json(200, {
                "status": "ok", "model": str(Path(args.model).resolve()),
                "device": args.device, "cpu_offload": args.cpu_offload,
                "dtype": args.dtype, "width": args.width, "height": args.height,
                "num_inference_steps": args.num_inference_steps,
                "guidance_scale": args.guidance_scale, "loaded": backend.loaded,
                "output_root": str(output_root), "single_flight": True,
            })

        def do_POST(self) -> None:
            if self.path != "/execute":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError("request body must be 1 byte to 1 MiB")
                payload = json.loads(self.rfile.read(length))
                action = parse_tool_call({"name": "execute_storyboard", "arguments": {"actions": [payload["action"]]}}).actions[0]
                output_path = confined_path(payload["output_path"], [output_root])
                resolved = ImageArtifact(**payload["resolved_image"]) if payload.get("resolved_image") else None
                if resolved is not None:
                    confined_path(resolved.path, read_roots)
                prompt = payload["effective_prompt"]
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("effective_prompt must be nonempty text")
                seed = int(payload["seed"])
            except Exception as exc:
                self.send_json(400, {"error": type(exc).__name__, "detail": str(exc)})
                return
            try:
                with execution_lock:
                    # Recheck under the lock; only trusted clients may alter this tree.
                    confined_path(str(output_path), [output_root])
                    if resolved is not None:
                        confined_path(resolved.path, read_roots)
                    result = backend.execute(action=action, resolved_image=resolved,
                        effective_prompt=prompt, output_path=output_path, seed=seed)
                self.send_json(200, result.to_dict())
            except Exception as exc:
                self.send_json(500, {"error": type(exc).__name__, "detail": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return QueuedThreadingHTTPServer((args.host, args.port), Handler)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or CINEEVOLVE_FLUX_MODEL is required")
    try:
        validate_bind(args.host, args.allow_remote)
    except ValueError as exc:
        parser.error(str(exc))
    backend = FluxKlein9BExecutor(FluxKleinConfig(model_path=args.model, device=args.device,
        dtype=args.dtype, width=args.width, height=args.height,
        num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale,
        cpu_offload=args.cpu_offload))
    if args.eager_load:
        backend.load()
    with make_server(args, backend) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
