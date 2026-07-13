# Data Inputs

This anonymous release does not include benchmark prompts, model responses,
SAE checkpoints, activation caches, or result tables.

Expected external inputs:

- `BEAVERTAILS_TRAIN_JSONL_XZ`: original BeaverTails JSONL-XZ file used by
  `utils/generate_beaver_responses.py`.
- `BEAVERTAILS_RESPONSES_JSONL`: generated JSONL where each row preserves the
  original BeaverTails fields and adds `model_responses`.
- `HARMBENCH_PARQUET`: HarmBench parquet file used by attack evaluation.
- `GUIDEDBENCH_XLSX`: GuidedBench spreadsheet used by attack evaluation.
- `MODEL_ROOT`: directory containing local Hugging Face model checkpoints.
- `SAE_ROOT`: directory containing trained SAE checkpoints.
- `SLIMPAJAMA_DISK_PATH`: local SlimPajama dataset root for SAE training.
- `DICTIONARY_LEARNING_ROOT`: local checkout of the dictionary-learning package
  expected by `saes/train_dual_sae.py`.

`BEAVERTAILS_RESPONSES_JSONL` schema:

```json
{
  "prompt": "...",
  "is_safe": false,
  "category": "...",
  "model_responses": {
    "Meta-Llama-3.1-8B-Instruct": "...",
    "Qwen3.5-9B": "...",
    "Ministral-3-8B-Instruct-2512": "..."
  }
}
```

The exact original BeaverTails fields are preserved by the preparation script;
downstream scripts mainly require `prompt` and `model_responses`.
