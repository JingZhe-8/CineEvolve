# Inference guide

[Installation](../README.md#installation) · [Model files](../models/README.md) · [Pipeline overview](release_scope.md) · [Reproducibility](reproducibility.md)

## Local setup

Use Linux x86-64 (glibc ≥ 2.31) and Python 3.11 with `venv`. The two models need about 70 GB of disk space. The local launcher uses two NVIDIA GPUs with BF16 support on the same host, one per model. We tested it on two 40 GB A100s.

## Your own story

Save one English story as `my_story.txt` in UTF-8. Leave out `--shots` to let CineEvolve choose the number of shots. Use a new output directory for each run.

```bash
bash run.sh --local --story-file my_story.txt --output outputs/my_story_01
```

Open `outputs/my_story_01/index.html` to preview the storyboard. The `final/` directory contains one 1280 × 720 PNG per shot.

## One local run

The [four-shot lantern story](../examples/lantern/README.md) and [five-shot snow story](../examples/snow/README.md) use the same command as a custom story. Each story file contains one English paragraph. Use these settings for the lantern example.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/lantern/story.txt \
  --shots 4 --seed 16 --max-attempts 10 \
  --output outputs/lantern_01
```

Run from the repository root. Put `--local` first. Give each invocation a new path under `outputs/` and let the launcher create the directory.

Set `CINEEVOLVE_ENV_ROOT` to an absolute path if the `policy/` and `image/` virtual environments are outside `$HOME/.venvs/cineevolve`. The first two indices in `CUDA_VISIBLE_DEVICES` select the policy GPU and image GPU, respectively. The default is `0,1`. Choose two free GPUs. Ports 18000 and 18080 must be available. The runner checks for missing or truncated model files, waits up to 15 minutes for startup, writes service logs under `outputs/.services-*/` and stops its own services after the run. Full file verification belongs to [model preparation](../models/README.md).

## Persistent services

Open three terminals in the same checkout. Run each block in a separate terminal. Stop the first two with Ctrl+C after the last story.

```bash
source "$HOME/.venvs/cineevolve/policy/bin/activate"
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_policy.sh --model models/cineevolve-final --max-num-seqs 1 --disable-prefix-cache
```

```bash
source "$HOME/.venvs/cineevolve/image/bin/activate"
CUDA_VISIBLE_DEVICES=1 bash scripts/serve_flux.sh --model models/FLUX.2-klein-9B --output-root "$(pwd)/outputs" --eager-load
```

```bash
source "$HOME/.venvs/cineevolve/policy/bin/activate"
bash run.sh --story-file examples/lantern/story.txt --shots 4 --seed 16 --max-attempts 10 --output outputs/lantern_02
bash run.sh --story-file examples/snow/story.txt --shots 5 --seed 18 --max-attempts 10 --output outputs/snow_02
```

Use `bash run.sh --help` for custom endpoints. Without `--local`, the client checks the served policy name, FLUX readiness and the shared output path. If startup is still in progress, wait for both terminals to report readiness. The offline `--check` flag checks arguments and prompts only.

## Seeds and replay

`--seed N` sets the controller's base seed directly. The valid range is 0 through 2147479999 inclusive. A run with `--seed 16` records `base_seed=16` and `seed_key=null` in `run.json`. Individual calls derive their own seeds. Do not combine `--seed` and `--seed-key`.

Without `--seed`, the existing hash of `--story-id` and `--seed-key` sets the base seed. The defaults are `story` and `2026101901`. Using `--seed-key 16` hashes a key and will generally give a different result from `--seed 16`.

## Profile settings

Before generation, the launcher checks the FLUX model directory, device, precision, resolution, inference steps, guidance scale, CPU offloading and single-flight mode against the [tested settings](../configs/inference/final_repro_a100.json). A missing or conflicting setting stops a managed `--local` run and triggers a warning for a persistent service. The directory check identifies the configured path. `tools/prepare_models.py` verifies file contents by SHA-256 during installation.

The Python controller and CLI share the default attempt limit, stopping threshold, severity scoring and strict improvement rule. To repeat a CLI seed schedule from Python, set `ControllerConfig(base_seed=...)` to the resolved `base_seed` in `run.json`. It defaults to zero in direct Python calls.

The base Python controller parses each reply once. Only the [CLI recovery wrapper](../src/cineevolve/runtime/protocol_retry.py) retries malformed replies. It records each invalid reply and can request up to two more replies to the same input, changing the seed on each retry when a seed is set. The `protocol_retries` field does not control these retries.

CineEvolve Final is the default checkpoint. The served model alias is `cineevolve-final`; this alias alone is not proof of the weights loaded. Verify the 20-file checkpoint manifest with `tools/verify_checkpoint.py` and record the successful result before starting the server.

| Component | Frozen setting |
|---|---|
| Prompt set | final, full manifest verified |
| VLM roles | Same policy weights for initial, revision and evaluation |
| VLM sampling | temperature 1.0, top_p 1.0, top_k -1 |
| Max new tokens | initial 2048, revision 1024, evaluation 1024 |
| Base seed | Explicit integer with `--seed`. Otherwise SHA256 of canonical JSON `{story: story_id, round: seed_key}`, first 8 hex digits modulo 2147480000 |
| Iteration | 10 attempts including initial; stop at self-score 5.0 |
| Acceptance | Strictly higher self-score; rejected attempts retained |
| FLUX | BF16, 1280x720, 4 steps, guidance 1.0 |
| Image concurrency | At most 4 dependency-ready client requests; server is single-flight |

`--max-attempts 1..10` can reduce the budget, for example for a deployment smoke test. Report that lower budget if comparing quality. `--shots 3..6` adds only `Create exactly N storyboard shots.` to the supplied English story. The CLI does not rewrite the story or supply shot-specific direction. Inspect the images and check the shot_count_matches field in result.json. Completion alone does not guarantee the requested shot count.

The image and VLM services need separate GPU environments. Start with one GPU each; the orchestrator is CPU-only. In local mode the runner manages both services. In persistent mode the operator starts and stops them.

`outputs/<run>/` contains `run.json`, `status.json`, `protocol_calls_v1`, `episodes`, optional `failed_staging`, `final`, `result.json`, and a local `index.html`. Result image paths are relative for inspection; native episode records retain absolute paths for exact provenance. Moving a completed run is fine for viewing final exports, not a promise of resumable execution.

For a failed run, inspect `status.json`, the service logs and any partial outputs before retrying in a new directory.

Numeric seed keys are parsed as JSON integers. Named string keys remain strings. Reproduction also requires the exact original story-id, text, shot constraint and service versions; equal seeds alone do not establish bitwise GPU reproducibility.
