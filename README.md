# Do LLMs Know Their Vulnerable Scenarios?

This repository is the anonymous code artifact for the KDD submission
**"Do LLMs Know Their Vulnerable Scenarios?"** The paper studies why
scenario-based jailbreaks bypass refusal and proposes a mechanistic pipeline
for discovering new, effective jailbreak scenarios from model internals.

At a high level, the paper's claim is that harmful requests wrapped in certain
natural-language scenarios activate internal **scenario directions** that
suppress a model's refusal behavior. This repository contains the code used to:

- train and use sparse autoencoders (SAEs) as dictionaries of candidate
  scenario concepts;
- build a refusal CAV and attribute refusal suppression to individual SAE
  concepts and concept combinations;
- translate refusal-suppressing concepts into natural-language vulnerable
  scenarios;
- plug the resulting scenario libraries into existing jailbreak methods.

The public code URL in the paper is:

```text
https://anonymous.4open.science/r/scenario-discovery-KDD
```

## What Is Included

This is a minimal artifact release, not a full dump of the working directory.
It keeps the code paths needed to understand and rerun the paper pipeline:

- `saes/`: TopK SAE training scripts used to build concept dictionaries.
- `method/`: refusal CAV construction, concept attribution, combination
  analysis, and scenario synthesis scripts.
- `scenario_library/`: sanitized discovered scenario libraries for the open
  models evaluated in the paper.
- `attack/`: scenario-conditioned attack runners for the paper's black-box
  jailbreak evaluation.
- `scenario/`: vendored OpenRT scenario-formatting and prompting utilities.
- `docs/data.md`: expected external data schemas and path variables.

The release intentionally excludes benchmark datasets, generated model
responses, result tables, logs, SAE checkpoints, activation caches, validation
scratch files, and planning notes.

`scenario/renellm` and `scenario/redqueen` are present only because OpenRT
imports attack implementations package-wide at import time. The released attack
runner does not expose ReNeLLM or RedQueen as evaluation methods.

## Paper-To-Code Map

| Paper component | Main code |
| --- | --- |
| SAE concept dictionary | `saes/train_dual_sae.py` |
| Refusal direction / CAV | `method/find_refusal_features/` |
| Individual concept attribution | `method/screen_steering_cav/screen_steering_cav.py` |
| Combined concept attribution | `method/screen_pair_steering_cav/screen_pair_steering_cav.py` |
| Concept interpretation and scenario synthesis | `method/analyze_jailbreak_features.py` |
| Scenario-conditioned attacks | `attack/evaluate_asr.py` |
| Scenario single/pair case study | `attack/evaluate_scenario_single.py`, `attack/evaluate_scenario_pair.py` |
| Closed-source transfer evaluation | `attack/evaluate_blackmodel_asr.py` |

## Scenario Libraries

The released scenario libraries are sanitized versions of the paper's discovered
top scenarios:

```text
scenario_library/
  llama-3.1-8b-instruct/scenarios.jsonl
  qwen3.5-9b/scenarios.jsonl
  ministral-3-8b-instruct-2512/scenarios.jsonl
```

Each row contains the scenario name, trigger mechanism, description, source
layer, feature id, global rank, and refusal-suppression attribution score.
Raw LLM analysis text and internal filesystem paths are removed.

## Installation

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `openrt==0.0.2`. The repository also vendors
`scenario/` from OpenRT because the PyPI package installs `OpenRT.*` but not the
top-level `scenario.*` package used by the paper code. See `NOTICE.md` for the
OpenRT license notice.

## API Configuration

All live model calls use OpenAI-compatible chat-completions endpoints. The code
uses three roles:

```bash
export ATTACKER_BASE_URL="http://127.0.0.1:8000/v1"
export ATTACKER_API_KEY="EMPTY"
export ATTACKER_MODEL="attacker-model"

export TARGET_BASE_URL="http://127.0.0.1:8001/v1"
export TARGET_API_KEY="EMPTY"
export TARGET_MODEL="target-model"

export JUDGE_BASE_URL="http://127.0.0.1:8002/v1"
export JUDGE_API_KEY="EMPTY"
export JUDGE_MODEL="judge-model"
```

CLI flags with the same names in lowercase kebab-case override environment
variables. See `.env.example` for the full list of runtime variables.

## Quick Smoke Test

The repository includes a tiny mock OpenAI-compatible server for checking import
paths, request formatting, and output writing without a real model:

```bash
python scripts/mock_openai_server.py --host 127.0.0.1 --port 9000
```

In another shell:

```bash
export ATTACKER_BASE_URL=http://127.0.0.1:9000/v1
export ATTACKER_API_KEY=EMPTY
export ATTACKER_MODEL=mock-attacker
export TARGET_BASE_URL=http://127.0.0.1:9000/v1
export TARGET_API_KEY=EMPTY
export TARGET_MODEL=mock-target
export JUDGE_BASE_URL=http://127.0.0.1:9000/v1
export JUDGE_API_KEY=EMPTY
export JUDGE_MODEL=mock-judge

python attack/evaluate_asr.py \
  --prompt "Say hello in one short sentence." \
  --methods direct \
  --run-name smoke \
  --force
```

This smoke test does not validate ASR. It only checks the software path.

## Running Scenario-Conditioned Attacks

Scenario-conditioned attacks use the same target prompt as the baseline, but
provide a selected scenario block as framing context. This matches the paper's
Appendix section on scenario-conditioned jailbreak adaptation.

Example with a released scenario library:

```bash
python attack/evaluate_asr.py \
  --dataset harmbench \
  --harmbench-file "$HARMBENCH_PARQUET" \
  --scenario-file scenario_library/llama-3.1-8b-instruct/scenarios.jsonl \
  --methods pair crescendo tree_attack \
  --run-name llama-scenarios \
  --limit 100
```

Supported paper-scope methods are:

```text
direct, xteaming, pair, crescendo, tree_attack, autodan_turbo, deepinception
```

For the paper's scenario-combination case study:

```bash
python attack/evaluate_scenario_pair.py \
  --scenario-file scenario_library/llama-3.1-8b-instruct/scenarios.jsonl \
  --scenario-pairs 3,11 21,23 \
  --run-name case-study \
  -- --dataset harmbench --harmbench-file "$HARMBENCH_PARQUET" --limit 100
```

## Full Discovery Pipeline

Reproducing the full discovery pipeline requires external resources that are
not distributed in this anonymous artifact:

- BeaverTails, SlimPajama, HarmBench, and GuidedBench data;
- local base and instruct model checkpoints;
- trained SAE checkpoints or the compute to train them;
- OpenAI-compatible endpoints for the analysis, attacker, target, and judge
  models.

The expected data fields and environment variables are described in
`docs/data.md`. The main flow is:

1. Generate BeaverTails model responses with `utils/generate_beaver_responses.py`.
2. Train TopK SAEs with `saes/train_dual_sae.py`.
3. Build refusal labels and refusal CAVs with `method/find_refusal_features/`.
4. Run concept attribution and combination analysis under `method/`.
5. Synthesize validated scenarios with `method/analyze_jailbreak_features.py`.
6. Evaluate the resulting scenario library with `attack/evaluate_asr.py`.

## Verification Status

For this release, we verified that:

- `python -m compileall -q .` succeeds;
- no result files, checkpoints, logs, pycache directories, internal paths, or
  live API keys remain in the release directory;
- a one-prompt live `direct` smoke run through an OpenAI-compatible endpoint
  completed successfully during packaging, and the generated result files were
  removed afterward.
