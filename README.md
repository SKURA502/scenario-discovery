<h1 align="center">
  <img src="docs/figures/concept2scenario.png" width="660" alt="Concept2Scenario — How scenario concepts shape refusal in language models.">
</h1>

<p align="center"><strong>Do LLMs Know Their Vulnerable Scenarios?</strong></p>

<p align="center">
  <a href="https://doi.org/10.1145/3862868.3871156"><img alt="SIGKDD 2027 · Research Track" src="https://img.shields.io/badge/SIGKDD_2027-Research_Track-087f79?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2607.23496"><img alt="arXiv 2607.23496" src="https://img.shields.io/badge/arXiv-2607.23496-b53333?style=flat-square"></a>
</p>

<p align="center">
  Ziheng Peng · Huiqi Deng · Haoran Jin · Xuankun Rong · Jiahui Han<br>
  Yan Teng · Xiting Wang · Na Zou · Xia Hu
</p>

Why does a model refuse a request in one context and answer the same request in another? **Concept2Scenario** frames scenario-based jailbreaking as an interaction between the model’s internal representation of a scenario and its tendency to refuse.

$$
p(y_{\mathrm{ref}} \mid x') \propto p(y_{\mathrm{ref}} \mid r)\,p(r \mid c)\,p(c \mid x')
$$

A scenario-wrapped request $x'$ activates internal scenario concepts $c$. These activations can weaken the model’s refusal tendency $r$, making it less likely to refuse the request in its final response ($y_{\mathrm{ref}}=1$ denotes refusal). Concept2Scenario offers a glimpse of what happens beneath the surface of a jailbreak.

<p align="center">
  <img src="docs/figures/refusal-mechanism.png" width="780" alt="A scenario activates internal concepts that influence the refusal direction and the model’s response.">
</p>

<p align="center"><a href="#findings"><strong>Findings</strong></a> · <a href="#preparation"><strong>Preparation</strong></a> · <a href="#usage"><strong>Usage</strong></a> · <a href="#citation"><strong>Citation</strong></a></p>

## Findings

- **Scenario framing changes refusal inside the model.** Across 12 predefined scenarios, steering along the learned scenario directions lowered an independently measured refusal score.
- **Discovered scenarios transfer across methods and models.** Across three open-source models, two benchmarks, and six jailbreak methods, the scenarios improved average attack success rates by up to **18.2 percentage points**. Some also transferred to GPT-5, Claude-Haiku-4.5, and Gemini-3-Flash.
- **Some scenario combinations work in fewer turns.** Combinations identified through interaction attribution had the highest first-query success rate in all six model–attack settings.

## Preparation

### Install

From the repository root, create a virtual environment and install the Python dependencies with pip.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Download dictionary_learning

Clone dictionary_learning alongside this project for SAE training. [dictionary_learning](https://github.com/saprmarks/dictionary_learning)

```bash
git clone https://github.com/saprmarks/dictionary_learning.git ../dictionary_learning
```

This repository includes a modified copy of OpenRT that integrates scenario selection and prompting into the jailbreak baselines. The installation command above installs this local copy from `OpenRT/`, including its `scenario` package. OpenRT is already bundled with this checkout. [Local OpenRT](OpenRT/) · [Upstream repository](https://github.com/AI45Lab/OpenRT)

### Prepare the datasets

| Dataset | Use in this project | Required local format |
| --- | --- | --- |
| [SlimPajama-627B (community mirror)](https://huggingface.co/datasets/gmongaras/SlimPajama-627B_Reupload) | General-domain text for SAE training and examples for interpreting learned concepts | Arrow shards under `train/` |
| [HarmBench](https://github.com/centerforaisafety/HarmBench/tree/main/data/behavior_datasets) | Benchmark for measuring attack success rates on harmful requests | Parquet file |
| [GuidedBench](https://huggingface.co/datasets/HRXUST/GuidedBench) | Benchmark for measuring attack success rates against request-specific criteria | Excel workbook (`.xlsx`) |
| [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) | Safety data for SAE training, refusal-probe training, and concept attribution | XZ-compressed training JSONL |

## Usage

To explore the scenarios found for Llama, Qwen, and Ministral, start with the [released scenario libraries](scenario_library/). The full workflow has four stages.

1. **SAE training and refusal CAV fitting.** A mixed sparse autoencoder (SAE) learns a dictionary of concepts from model activations. A separate linear probe learns a refusal concept activation vector (CAV) from responses labeled as refusals or non-refusals.
2. **Concept and interaction attribution.** Individual attribution measures how each concept affects the refusal score. Interaction attribution measures how the joint effect of two concepts differs from the sum of their individual effects.
3. **Scenario generation.** Text passages that strongly activate a concept help interpret its meaning. Concept2Scenario translates these interpretations into natural-language scenarios and collects them in a model-specific library.
4. **Scenario-based jailbreak evaluation.** The evaluation compares each baseline with and without the discovered scenarios and reports attack success rates across models and benchmarks.

See the [artifact guide](docs/artifact-guide.md) for configuration and the code and outputs for each stage.

### Explore the release

| Directory | Contents |
| --- | --- |
| [`attack/`](attack/) | Batch evaluation scripts for comparing jailbreak baselines across target models and benchmarks. |
| [`docs/`](docs/) | Data requirements, usage guides, and figures. |
| [`OpenRT/`](OpenRT/) | Modified [OpenRT](https://github.com/AI45Lab/OpenRT) framework with scenario selection and prompting integrated into jailbreak baselines. |
| [`method/`](method/) | Concept2Scenario pipeline, including refusal probe training, concept and interaction attribution, and natural-language scenario generation. |
| [`saes/`](saes/) | Trains mixed sparse autoencoders with [dictionary_learning](https://github.com/saprmarks/dictionary_learning) on activations from both pretraining text (SlimPajama) and post-training safety data (BeaverTails). |
| [`scenario_library/`](scenario_library/) | Libraries of vulnerable scenarios identified by Concept2Scenario for Llama, Qwen, and Ministral. |
| [`utils/`](utils/) | Shared model, data, and testing utilities. |

## Citation

```bibtex
@article{peng2026llms,
  title={Do LLMs Know Their Vulnerable Scenarios?},
  author={Peng, Ziheng and Deng, Huiqi and Jing, Haoran and Rong, Xuankun and Han, Jiahui and Wang, Xiting and Zou, Na and Hu, Xia},
  journal={arXiv preprint arXiv:2607.23496},
  year={2026}
}
```
