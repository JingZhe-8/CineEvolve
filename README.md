<div align="center">

# CineEvolve: An Agentic Self-Evolution Framework for Cinematic Multi-Shot Video Generation

</div>

<div align="center">

Jingzhe Zhang, Peixuan Zhang, Genying Li, Bing Ma, Shuchen Weng, Si Li, Boxin Shi

<a href="https://arxiv.org/abs/2610.29590"><img src="https://img.shields.io/badge/arXiv-2610.29590-A42C25.svg" alt="arXiv 2610.29590"></a>
<a href="https://huggingface.co/neolith/CineEvolve"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E.svg" alt="Hugging Face · CineEvolve Final"></a>
&nbsp; <a href="README.zh-CN.md">中文</a>

</div>

<img src="./assets/teaser.png" width="100%" alt="Figure 1. The Director and Critic identify and revise a clothing mismatch across shots.">

## Abstract

**CineEvolve** unifies a **Director** and a **Critic** in a single vision-language model for cinematic multi-shot video generation.

<details>
<summary>Read the full abstract</summary>

Cinematic multi-shot video generation requires both narrative planning and iterative refinement. Existing methods either lack narrative reasoning or rely on feed-forward workflows without policy updates. In this paper, we propose CineEvolve, an agentic self-evolution framework for cinematic multi-shot video generation that unifies a Director and a Critic within a single vision-language policy.

Emulating real-world filmmaking that couples iterative direction with critical feedback, we train CineEvolve via alternating reinforcement learning, where the Director surfaces flaws to sharpen the Critic, and the updated Critic guides the Director’s targeted revisions. To stabilize co-evolution, we introduce Evolutionary GRPO (E-GRPO), leveraging historical anchoring and revision safeguarding to mitigate advantage inflation.

Additionally, we contribute CineTraj, a 40K cinematic trajectory dataset spanning creation, critique, and revision. Extensive experiments demonstrate that CineEvolve outperforms existing approaches.

</details>

## 💡 News

- Release [Project Page](https://github.com/JingZhe-8/CineEvolve) and [Paper](https://arxiv.org/abs/2610.29590)!
- Release [inference source code](#inference).

## 📑 Todo List

- [x] Release CineEvolve inference code
- [x] Release the CineEvolve inference checkpoint
- [ ] Release the full CineEvolve pipeline (multi-shot video generation)
- [ ] Release the CineTraj dataset
- [ ] Release supervised fine-tuning code
- [ ] Release E-GRPO training code

## 📥 Download

You can find the CineEvolve checkpoint in our [Hugging Face repository](https://huggingface.co/neolith/CineEvolve).

For image generation and editing, accept the [FLUX.2-klein-9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and sign in with the same account during setup.

<a id="installation" name="installation"></a>

## 🛠️ Installation

### Requirements

- **Python** `3.11`
- **PyTorch** `2.9.0` (CineEvolve) and `2.8.0` (FLUX)

### Setup

```bash
# Clone the repository
git clone https://github.com/JingZhe-8/CineEvolve.git
cd CineEvolve

# Install dependencies
bash scripts/install.sh
source "$HOME/.venvs/cineevolve/policy/bin/activate"

# Download the model weights
hf auth login
python tools/prepare_models.py
```

<a id="inference" name="inference"></a>

## 🚀 Inference

### Run

Save your English story as `my_story.txt` in the repository root.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file my_story.txt \
  --output outputs/my_story_01
```

### Cases

[The Rabbit Lantern](examples/lantern/README.md) (4 shots)

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/lantern/story.txt --shots 4 --seed 16 \
  --output outputs/lantern_01
```

[Paw Prints in the Snow](examples/snow/README.md) (5 shots)

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/snow/story.txt --shots 5 --seed 18 \
  --output outputs/snow_01
```

### Text Input Format

```text
A little girl in a pink coat admires a glowing rabbit lantern hanging from a stall. Her grandfather surprises her by buying it. She takes it from him and skips down the lantern-lit street.
```

### Output

- `<output>/final/shot_*.png`
- `<output>/index.html`

## Citation

```bibtex
@misc{zhang2026cineevolve,
  title         = {{CineEvolve}: An Agentic Self-Evolution Framework for Cinematic Multi-Shot Video Generation},
  author        = {Zhang, Jingzhe and Zhang, Peixuan and Li, Genying and Ma, Bing and Weng, Shuchen and Li, Si and Shi, Boxin},
  year          = {2026},
  eprint        = {2610.29590},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.29590}
}
```

## License

Copyright (c) 2026 The CineEvolve Authors. The [CineEvolve Non-Commercial License](LICENSE) covers the project's original contributions. See [NOTICE](NOTICE) for third-party terms and [Apache 2.0](LICENSE-APACHE-2.0) for the original Qwen materials.
