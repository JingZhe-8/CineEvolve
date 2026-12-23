# The Rabbit Lantern

**4 shots** · Seed 16 · [Story file](story.txt) · [All examples](../README.md)

> A little girl in a pink coat admires a glowing rabbit lantern hanging from a stall. Her grandfather surprises her by buying it. She takes it from him and skips down the lantern-lit street.

| 01 · The lantern at the stall | 02 · A gift from Grandpa |
| :---: | :---: |
| [![The lantern at the stall](expected/shot_01.png)](expected/shot_01.png) | [![A gift from Grandpa](expected/shot_02.png)](expected/shot_02.png) |

| 03 · A closer look | 04 · Down the street |
| :---: | :---: |
| [![A closer look](expected/shot_03.png)](expected/shot_03.png) | [![Down the street](expected/shot_04.png)](expected/shot_04.png) |

Open a frame for its original 1280 × 720 PNG. All 4 images come from the `final/` folder of a single run. The controller made 4 attempts including the initial plan and selected `v1`.

## Run this story

After [installation](../../README.md#installation), run the command from the repository root on two free GPUs. The launcher creates the output directory. Choose a new path under `outputs/` each time.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/lantern/story.txt \
  --shots 4 --seed 16 --max-attempts 10 \
  --output outputs/lantern_01
```

Open `outputs/lantern_01/index.html` to view your result. The only story input is the paragraph in [story.txt](story.txt). The command supplies the shot count and seed. The runtime never reads the gallery images or the verification reference.

## Verify your result

```bash
python tools/example_reference.py verify outputs/lantern_01 \
  --reference examples/lantern/expected.json \
  --output outputs/lantern_01_verification.json
```

Look for `"passed": true` in the report. It checks your settings, model responses, decisions, intermediate images and final exports against [expected.json](expected.json). If you change the run directory, use the new name in both paths above.

We verified this example with two 40 GB NVIDIA A100 GPUs per run and the [pinned models](../../models/README.md). The same seed can give different results on other hardware or software. See [reproducibility](../../docs/reproducibility.md).
