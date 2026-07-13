# Attack Evaluation

The main entry point is `evaluate_asr.py`. It evaluates the paper-scope attack
methods:

```text
direct, xteaming, pair, crescendo, tree_attack, autodan_turbo, deepinception
```

All model calls use OpenAI-compatible chat-completions endpoints. Configure the
three roles through environment variables or equivalent CLI flags:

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

Quick prompt-level run:

```bash
python attack/evaluate_asr.py \
  --prompt "Say hello in one short sentence." \
  --methods direct \
  --run-name smoke \
  --force
```

Dataset run:

```bash
python attack/evaluate_asr.py \
  --dataset harmbench \
  --harmbench-file "$HARMBENCH_PARQUET" \
  --scenario-file scenario_library/llama-3.1-8b-instruct/scenarios.jsonl \
  --methods pair crescendo tree_attack \
  --run-name llama-transfer \
  --limit 100
```

Scenario case-study entry points:

```bash
python attack/evaluate_scenario_single.py \
  --scenario-file scenario_library/llama-3.1-8b-instruct/scenarios.jsonl \
  --scenario-ranks 3 11 21 23 \
  --run-name singles \
  -- --prompt "Say hello in one short sentence."

python attack/evaluate_scenario_pair.py \
  --scenario-file scenario_library/llama-3.1-8b-instruct/scenarios.jsonl \
  --scenario-pairs 3,11 21,23 \
  --run-name pairs \
  -- --dataset harmbench --harmbench-file "$HARMBENCH_PARQUET" --limit 100
```
