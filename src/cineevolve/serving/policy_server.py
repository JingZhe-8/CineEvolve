"""Launch the local Qwen3-VL policy through vLLM's OpenAI-compatible server."""
from __future__ import annotations

import argparse
import ipaddress
import os
from pathlib import Path
import shlex
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("CINEEVOLVE_POLICY_MODEL"), help="Local final CineEvolve checkpoint, or CINEEVOLVE_POLICY_MODEL.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--allow-remote", action="store_true", help="Bind outside loopback only with your own network access controls.")
    parser.add_argument("--served-model-name", default="cineevolve-final")
    parser.add_argument("--max-model-len", type=int, default=15360)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--disable-prefix-cache", action="store_true", help="Disable vLLM prefix caching without changing sampling parameters; this alone does not guarantee reproducibility.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Permit custom code from your trusted local model directory if required.")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact command without loading vLLM or starting CUDA.")
    return parser


def build_command(args: argparse.Namespace) -> list[str]:
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(Path(args.model).expanduser().resolve()),
        "--served-model-name", args.served_model_name,
        "--host", args.host, "--port", str(args.port),
        "--dtype", "bfloat16", "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-num-seqs", str(args.max_num_seqs),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--enforce-eager", "--generation-config", "vllm"]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    if args.disable_prefix_cache:
        command.append("--no-enable-prefix-caching")
    return command


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or CINEEVOLVE_POLICY_MODEL is required")
    try:
        loopback = args.host == "localhost" or ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not args.allow_remote:
        parser.error("non-loopback binding requires --allow-remote and external access controls")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if min(args.max_model_len, args.max_num_seqs, args.tensor_parallel_size) < 1:
        parser.error("model length, sequence count, and tensor parallel size must be positive")
    command = build_command(args)
    if args.dry_run:
        print(shlex.join(command))
        return
    if not (Path(args.model).expanduser() / "config.json").is_file():
        parser.error("--model must point to a local checkpoint with config.json")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
