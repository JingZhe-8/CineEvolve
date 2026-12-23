"""Public cache control must not silently change the native sampling setup."""

from cineevolve.serving.policy_server import build_command, build_parser


def test_native_command_keeps_vllm_cache_default():
    args = build_parser().parse_args(["--model", "weights/cineevolve-final"])

    assert args.disable_prefix_cache is False
    command = build_command(args)
    assert "--no-enable-prefix-caching" not in command
    assert "--enable-prefix-caching" not in command


def test_cache_flag_only_appends_vllm_cache_disable():
    parser = build_parser()
    default = parser.parse_args(["--model", "weights/cineevolve-final"])
    controlled = parser.parse_args([
        "--model", "weights/cineevolve-final", "--disable-prefix-cache",
    ])

    assert controlled.disable_prefix_cache is True
    assert build_command(controlled) == [
        *build_command(default), "--no-enable-prefix-caching",
    ]
