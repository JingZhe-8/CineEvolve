# Paw Prints in the Snow

**5 shots** · Seed 18 · [Story file](story.txt) · [All examples](../README.md)

> A trail of tiny paw prints winds through the fresh snow in a park. A boy in a red scarf follows it to a wooden bench and crouches to look underneath. A ginger kitten peeks out, and he gently scoops it up for the walk home.

| 01 · A trail in fresh snow | 02 · Following the prints |
| :---: | :---: |
| [![A trail in fresh snow](expected/shot_01.png)](expected/shot_01.png) | [![Following the prints](expected/shot_02.png)](expected/shot_02.png) |

| 03 · Under the bench | 04 · A kitten peeks out | 05 · Safe in his arms |
| :---: | :---: | :---: |
| [![Under the bench](expected/shot_03.png)](expected/shot_03.png) | [![A kitten peeks out](expected/shot_04.png)](expected/shot_04.png) | [![Safe in his arms](expected/shot_05.png)](expected/shot_05.png) |

Open a frame for its original 1280 × 720 PNG. All 5 images come from the `final/` folder of a single run. The controller made 2 attempts including the initial plan and selected `v1`.

## Run this story

After [installation](../../README.md#installation), run the command from the repository root on two free GPUs. The launcher creates the output directory. Choose a new path under `outputs/` each time.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/snow/story.txt \
  --shots 5 --seed 18 --max-attempts 10 \
  --output outputs/snow_01
```

Open `outputs/snow_01/index.html` to view your result. The only story input is the paragraph in [story.txt](story.txt). The command supplies the shot count and seed. The runtime never reads the gallery images or the verification reference.

## Verify your result

```bash
python tools/example_reference.py verify outputs/snow_01 \
  --reference examples/snow/expected.json \
  --output outputs/snow_01_verification.json
```

Look for `"passed": true` in the report. It checks your settings, model responses, decisions, intermediate images and final exports against [expected.json](expected.json). If you change the run directory, use the new name in both paths above.

We verified this example with two 40 GB NVIDIA A100 GPUs per run and the [pinned models](../../models/README.md). The same seed can give different results on other hardware or software. See [reproducibility](../../docs/reproducibility.md).
