# Model files

The code, CineEvolve Final and FLUX are distributed separately. Both the Director and the Critic run on CineEvolve Final. It contains the entire vision-language checkpoint, including tokenizer, processor and eight FP32 Safetensors shards. The service runs in BF16. No base checkpoint or adapter merge is required.

| Model | Required files | Purpose |
| --- | --- | --- |
| [CineEvolve Final](final.sha256.json) | 20 · 35,084,540,853 bytes | Plan and assess storyboards |
| [FLUX.2-klein-9B](../configs/inference/flux_diffusers_22.sha256.json) | 22 · 34,722,772,650 bytes | Generate and edit images |

Run all commands at the checkout root in the policy environment. Use `python tools/prepare_models.py --dry-run` to see selected sources and destination directories without a download. The dry run checks the manifests only.

## Hugging Face

The [default registry](registry.json) downloads [CineEvolve Final](https://huggingface.co/neolith/CineEvolve) and [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B). Accept the terms for FLUX on its model page, then sign in using the same account.

```bash
hf auth login
python tools/prepare_models.py
```

To fetch **only CineEvolve Final**, run `python tools/prepare_models.py --model final`. The full storyboard pipeline also needs FLUX. You can install it separately with `--model flux`.

The installer uses a [fixed CineEvolve Final snapshot](https://huggingface.co/neolith/CineEvolve/tree/f18b0bd1438224c8c140baa047a339279ceeef19) and only the Diffusers files in the [fixed FLUX snapshot](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/1498bcb8aaebb230bae82c34b02ecc4087beebac).

## Local files

For two unpacked snapshots, supply paths to the directories containing `config.json` and `model_index.json` respectively. This mode works without network access.

```bash
python tools/prepare_models.py --final-source ../CineEvolve-Final --flux-source ../FLUX.2-klein-9B
```

## Integrity

The tool selects files by manifest, checks sizes and SHA-256 digests and installs each verified tree in `models/`. Model cards, license files and Hub caches stay outside the runtime trees. Safetensors files may be hard links to the cache or the input snapshot. Treat both as read-only. Cross-filesystem preparation can require additional space.

Re-run `python tools/prepare_models.py` to verify both installed directories. Existing destinations are never overwritten. Unexpected files in these directories cause verification to fail. If you copied a whole repository into a runtime directory, move that copy to a separate location and pass its path as a source. A standalone check is also available.

```bash
python tools/verify_checkpoint.py --model models/cineevolve-final --manifest models/final.sha256.json
python tools/verify_checkpoint.py --model models/FLUX.2-klein-9B --manifest configs/inference/flux_diffusers_22.sha256.json
```

See [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [LICENSE-APACHE-2.0](../LICENSE-APACHE-2.0). FLUX is provided separately under its publisher's terms.
