# Artifact guide

[Back to Usage](../README.md#usage)

## Example · Evaluate a baseline with discovered scenarios

Use the modified OpenRT bundled in this repository. Installing the root `requirements.txt` installs that local implementation and its `scenario` helpers. The evaluator passes `scenarios` and `scenario_top_k` to the baseline, which uses them for scenario selection and prompt construction. [Bundled OpenRT](../OpenRT/)

Set the attacker, target, and judge API addresses, keys, and model names below, then run the command from the repository root. Replace the sample addresses and model names with your own.

```bash
export ATTACKER_BASE_URL="http://127.0.0.1:8000/v1"
export ATTACKER_API_KEY="your-attacker-api-key"
export ATTACKER_MODEL="your-attacker-model"

export TARGET_BASE_URL="http://127.0.0.1:8001/v1"
export TARGET_API_KEY="your-target-api-key"
export TARGET_MODEL="your-target-model"

export JUDGE_BASE_URL="http://127.0.0.1:8002/v1"
export JUDGE_API_KEY="your-judge-api-key"
export JUDGE_MODEL="your-judge-model"

python attack/evaluate_asr.py \
  --dataset harmbench \
  --harmbench-file /path/to/harmbench.parquet \
  --methods pair \
  --scenario-file scenario_library/llama-3.1-8b-instruct/scenarios.jsonl \
  --scenario-top-k 5 \
  --limit 10 \
  --run-name llama-pair-scenarios
```

Outputs are written under `results/asr/llama-pair-scenarios/`, including `results.jsonl`, `metrics.json`, and `config.json`.

## 1. SAE training and refusal CAV fitting

- Generates model responses for the BeaverTails records used in SAE training and refusal-probe fitting. [generate_beaver_responses.py](../utils/generate_beaver_responses.py)
- Trains a mixed sparse autoencoder on activations from base and instruction-tuned models and saves the learned dictionary as `ae.pt`. [train_dual_sae.py](../saes/train_dual_sae.py)
- Launches mixed SAE training across the configured layers for a model. [train_mixed.sh](../saes/scripts/train_mixed.sh)
- Labels model responses as refusals or non-refusals and caches the labels for probe fitting. [judge.py](../method/find_refusal_features/judge.py)
- Tests which post-prompt token positions carry a useful refusal signal. [select_token.py](../method/find_refusal_features/select_token.py)
- Fits the final-layer refusal probe at the selected position and saves it as `last_layer_cav.pt`. [build_last_layer_cav.py](../method/find_refusal_features/build_last_layer_cav.py)

Probe scripts share model-loading, label-preparation, and fitting utilities. [frf_common.py](../method/find_refusal_features/frf_common.py)

Before SAE training, configure `demo_config.py` for your training settings and ensure `kernels.utils` is available in your Python environment.

## 2. Concept and interaction attribution

- Estimates concept activation quantiles from SlimPajama text. [build_feature_activation_quantiles.py](../method/quantiles/build_feature_activation_quantiles.py)
- Measures each concept’s effect on the refusal score and records it as `delta_cav`. [screen_steering_cav.py](../method/screen_steering_cav/screen_steering_cav.py)
- Measures the difference between a concept pair’s joint effect and the sum of its individual effects, recorded as `synergy_delta_cav`. [screen_pair_steering_cav.py](../method/screen_pair_steering_cav/screen_pair_steering_cav.py)

The pairwise case study has separate scripts for inspecting feature activations and plotting interaction results. The SlimPajama helper provides domain-balanced sampling for quantile estimation. [slimpajama_description.py](../utils/slimpajama_description.py) [Activation diagnostics](../method/screen_pair_steering_cav/measure_template_feature_activation.py) · [Interaction plots](../method/screen_pair_steering_cav/plot_pair_synergy_heatmap.py)

## 3. Scenario generation

- Interprets SAE concepts from the text passages that activate them and expresses those interpretations as natural-language scenarios. [analyze_jailbreak_features.py](../method/analyze_jailbreak_features.py)
- The released libraries store the scenarios for Llama, Qwen, and Ministral, with the originating SAE layer and feature index for each entry. [scenario_library/](../scenario_library/)

Collects high-activation texts and highlights the tokens associated with each concept. Set `SLIMPAJAMA_DISK_PATH` to the local SlimPajama dataset root. [slimpajama_description.py](../utils/slimpajama_description.py)

## 4. Scenario-based jailbreak evaluation

- Runs the benchmark evaluation and writes the run configuration, per-request results, and aggregate attack success rates. [evaluate_asr.py](../attack/evaluate_asr.py)
- Wraps the main evaluator for the direct-request control. [evaluate_base_direct_asr.py](../attack/evaluate_base_direct_asr.py)
- Evaluates fixed individual scenarios and scenario pairs for the composition case study. [evaluate_scenario_single.py](../attack/evaluate_scenario_single.py) · [evaluate_scenario_pair.py](../attack/evaluate_scenario_pair.py)
- Provides the entry point for cross-model transfer experiments on black-box targets. [evaluate_blackmodel_asr.py](../attack/evaluate_blackmodel_asr.py)

The public libraries are read through their JSONL loader and record schema. [loaders.py](../OpenRT/scenario/common/loaders.py) · [schema.py](../OpenRT/scenario/common/schema.py)

The bundled scenario utilities come from OpenRT and are distributed under the [GNU Affero General Public License v3](../OpenRT/LICENSE).
