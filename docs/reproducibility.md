# Reproducing a storyboard

Use the [installation guide](../README.md#installation), the [pinned weights](../models/README.md) and a new output directory. Each example runs through the general story interface. Its gallery and verification file are only read when you inspect or check the result.

| Example | Requested / returned shots | Base seed | Attempts including the initial plan | Selected version |
| --- | ---: | ---: | ---: | --- |
| [The Rabbit Lantern](../examples/lantern/README.md) | 4 / 4 | 16 | 4 | `v1` |
| [Paw Prints in the Snow](../examples/snow/README.md) | 5 / 5 | 18 | 2 | `v1` |

We verified both stories using the commands in the README on two NVIDIA A100 40 GB GPUs. Each story matched its reference across the eight categories below, including the file bytes and decoded pixels of the exported PNGs.

We tried different stories and seeds to choose these examples. The results illustrate how to repeat a particular run. They do not estimate the success rate on other stories.

## Verify a run

Choose a story and follow its [run command](../README.md#inference). From the repository root, verify the corresponding output directory. These checks run offline.

```bash
python tools/example_reference.py verify outputs/lantern_01 \
  --reference examples/lantern/expected.json \
  --output outputs/lantern_01_verification.json
```

```bash
python tools/example_reference.py verify outputs/snow_01 \
  --reference examples/snow/expected.json \
  --output outputs/snow_01_verification.json
```

Check `passed` in the JSON report. Each category below has its own digest in `category_results`.

| Categories | What the verifier compares |
| --- | --- |
| `config` | Story, shot constraint, seeds, settings, declared model identity, source and prompt hashes |
| `protocols` | Recorded model responses and seeds |
| `attempts`, `versions`, `episode` | Review decisions, rejected attempts, accepted revisions and stopping state |
| `result` | Final selection and ordered exports |
| `images`, `final_images` | All generated images and final PNGs, including file bytes, image dimensions and RGB pixels |

A complete match also requires valid run records and equal counts. If `final_pixels_exact` is true but `passed` is false, check the other categories and the integrity flags. For example, the same final storyboard can follow different rejected revisions. A matching report alone cannot prove that a run was freshly executed.

## Compare independent runs

For example, after generating `outputs/lantern_01`, repeat the same story in a new directory with freshly started services.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/lantern/story.txt \
  --shots 4 --seed 16 --max-attempts 10 \
  --output outputs/lantern_02

python tools/compare_runs.py outputs/lantern_01 outputs/lantern_02 \
  --output outputs/lantern_pair.json
```

This checks two runs against one another. To repeat the snow example, keep `--shots 5 --seed 18` and use the snow story and output paths. Every run directory and report filename must be new. The comparator ignores machine-specific output roots, service addresses and timing fields. It reports the first difference it detects.

## Execution settings

- Use the [tested A100 settings](../configs/inference/final_repro_a100.json) and keep the model files, source, prompts, dependency versions, hardware and driver the same. A seed alone does not guarantee identical output across systems.
- `--seed` supplies the base seed directly. The controller derives seeds for individual model calls, retries and image operations. `--seed-key` uses a different [derivation rule](inference.md#seeds-and-replay).
- The local launcher uses one policy sequence at a time with prefix caching disabled. We observed differences between newly started and reused services when caching was enabled. Use [the same settings for persistent services](inference.md#persistent-services).
- Verify the weights during [model installation](../models/README.md). The comparison tools can check recorded manifest identities, but cannot establish which weights a remote service actually loaded.

## Verify your own story

For an independently reviewed run of your own story, use `python tools/example_reference.py freeze RUN --output expected.json` to create a new reference. Retain the original run files and use a fresh filename.
