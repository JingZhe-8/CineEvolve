<div align="center">

# CineEvolve: An Agentic Self-Evolution Framework for Cinematic Multi-Shot Video Generation

</div>

<div align="center">

Jingzhe Zhang, Peixuan Zhang, Genying Li, Bing Ma, Shuchen Weng, Si Li, Boxin Shi

<a href="https://arxiv.org/abs/2610.29590"><img src="https://img.shields.io/badge/arXiv-2610.29590-A42C25.svg" alt="arXiv 2610.29590"></a>
<a href="https://huggingface.co/neolith/CineEvolve"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E.svg" alt="Hugging Face · CineEvolve Final"></a>
&nbsp; <a href="README.md">English</a>

</div>

<img src="./assets/teaser.png" width="100%" alt="论文图 1。导演和评论家发现并修正跨镜头的服装变化。">

## 摘要

**CineEvolve** 让同一个视觉语言模型兼任**导演**和**评论家**，用于电影级多镜头视频生成。

<details>
<summary>展开阅读中文摘要</summary>

电影级多镜头视频生成既需要叙事规划，也需要反复打磨。现有方法要么缺乏叙事推理能力，要么依赖不更新策略的前馈流程。为此，我们提出 CineEvolve，一个面向电影级多镜头视频生成的智能体自演化框架，将导演和评论家两个角色统一在同一个视觉语言策略中。

在真实的电影制作中，导演会根据评审反馈反复调整创作方案。受此启发，我们采用交替强化学习来训练 CineEvolve。导演在创作中暴露的问题帮助评论家提升评审能力，更新后的评论家再指导导演进行有针对性的修订。为了让两个角色更稳定地协同演化，我们提出 Evolutionary GRPO（E-GRPO），通过历史锚定和修订保护机制缓解优势估计虚高的问题。

我们还构建了 CineTraj 数据集，其中包含 4 万条影视创作轨迹，涵盖创作、评审和修订三个环节。大量实验表明，CineEvolve 优于现有方法。

</details>

## 💡 最新动态

- 发布[项目主页](https://github.com/JingZhe-8/CineEvolve)和[论文](https://arxiv.org/abs/2610.29590)！
- 发布[推理源代码](#inference)。

## 📑 待办清单

- [x] 发布 CineEvolve 推理代码
- [x] 发布 CineEvolve 推理权重
- [ ] 发布完整的 CineEvolve 多镜头视频生成流程
- [ ] 发布 CineTraj 数据集
- [ ] 发布监督微调代码
- [ ] 发布 E-GRPO 训练代码

## 📥 下载

CineEvolve 推理权重可从我们的 [Hugging Face 仓库](https://huggingface.co/neolith/CineEvolve)下载。

图像生成和编辑使用 [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)。请在模型页接受条款，安装时用同一账号登录。

<a id="installation" name="installation"></a>

## 🛠️ 安装

### 环境要求

- **Python** `3.11`
- **PyTorch** `2.9.0`（CineEvolve）和 `2.8.0`（FLUX）

### 安装步骤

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

## 🚀 推理

### 运行

在仓库根目录下，将英文故事保存为 `my_story.txt`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file my_story.txt \
  --output outputs/my_story_01
```

### 示例

[一盏兔子灯](examples/lantern/README.md)（4 镜）

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/lantern/story.txt --shots 4 --seed 16 \
  --output outputs/lantern_01
```

[雪地里的脚印](examples/snow/README.md)（5 镜）

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run.sh --local \
  --story-file examples/snow/story.txt --shots 5 --seed 18 \
  --output outputs/snow_01
```

### 文本输入格式

```text
A little girl in a pink coat admires a glowing rabbit lantern hanging from a stall. Her grandfather surprises her by buying it. She takes it from him and skips down the lantern-lit street.
```

### 输出

- `<output>/final/shot_*.png`
- `<output>/index.html`

## 引用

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

## 许可

Copyright (c) 2026 The CineEvolve Authors. 项目自有部分采用 [CineEvolve 非商业许可证](LICENSE)。第三方材料见 [NOTICE](NOTICE)，原始 Qwen 材料适用 [Apache 2.0](LICENSE-APACHE-2.0)。
