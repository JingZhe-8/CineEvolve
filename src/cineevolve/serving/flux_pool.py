"""Trusted-local multi-worker FLUX dispatcher; no failed request is retried."""
from __future__ import annotations

import argparse
import json
import queue
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cineevolve.serving.flux_server import MAX_BODY_BYTES, validate_bind


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dispatch concurrent FLUX requests to one serialized worker per GPU."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--allow-remote", action="store_true", help="Require external network access controls if binding outside loopback.")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument(
        "--backend-url",
        action="append",
        required=True,
        help="Repeat once per FLUX worker.",
    )
    parser.add_argument("--request-timeout-seconds", type=int, default=1800)
    parser.add_argument("--acquire-timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    try:
        validate_bind(args.host, args.allow_remote)
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(args.backend_url)) != len(args.backend_url):
        raise SystemExit("--backend-url values must be unique")
    if not 1 <= len(args.backend_url) <= 16:
        raise SystemExit("one to sixteen backends are required")

    available: queue.Queue[str] = queue.Queue()
    for raw_url in args.backend_url:
        available.put(raw_url.rstrip("/"))

    class PoolHTTPServer(ThreadingHTTPServer):
        daemon_threads = True

    class Handler(BaseHTTPRequestHandler):
        def _send(
            self,
            status: int,
            body: bytes,
            *,
            backend: str | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if backend is not None:
                self.send_header("X-CineEvolve-Flux-Backend", backend)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_error(404)
                return
            workers = []
            all_ok = True
            for backend in args.backend_url:
                health_url = backend.rstrip("/") + "/health"
                try:
                    with urllib.request.urlopen(health_url, timeout=10) as response:
                        payload = json.load(response)
                    ok = payload.get("status") == "ok" and payload.get("loaded") is True
                    workers.append(
                        {
                            "backend": backend,
                            "ok": ok,
                            "health": payload,
                        }
                    )
                    all_ok = all_ok and ok
                except Exception as exc:
                    all_ok = False
                    workers.append(
                        {
                            "backend": backend,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            body = _json_bytes(
                {
                    "status": "ok" if all_ok else "degraded",
                    "worker_count": len(args.backend_url),
                    "available_workers": available.qsize(),
                    "workers": workers,
                }
            )
            self._send(200 if all_ok else 503, body)

        def do_POST(self) -> None:
            if self.path != "/execute":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError("request body must be 1 byte to 1 MiB")
            except ValueError as exc:
                self._send(400, _json_bytes({"error": "InvalidRequest", "detail": str(exc)}))
                return
            body = self.rfile.read(length)
            backend: str | None = None
            try:
                backend = available.get(timeout=args.acquire_timeout_seconds)
                request = urllib.request.Request(
                    backend + "/execute",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(
                        request,
                        timeout=args.request_timeout_seconds,
                    ) as response:
                        response_body = response.read()
                        status = response.status
                except urllib.error.HTTPError as exc:
                    response_body = exc.read()
                    status = exc.code
                self._send(status, response_body, backend=backend)
            except queue.Empty:
                self._send(
                    503,
                    _json_bytes(
                        {
                            "error": "FluxPoolTimeout",
                            "detail": "no FLUX worker became available before timeout",
                        }
                    ),
                )
            except Exception as exc:
                self._send(
                    502,
                    _json_bytes(
                        {
                            "error": type(exc).__name__,
                            "detail": str(exc),
                        }
                    ),
                    backend=backend,
                )
            finally:
                if backend is not None:
                    available.put(backend)

        def log_message(self, format: str, *args) -> None:
            return

    PoolHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
