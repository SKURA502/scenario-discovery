from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from .schema import ScenarioRecord

if TYPE_CHECKING:
    pass


def _load_sae_encoder(sae_path: str, device: str) -> dict[str, torch.Tensor]:
    state = torch.load(sae_path, map_location="cpu", weights_only=True)
    result = {}
    for canonical, aliases in (
        ("W_enc", ["W_enc", "encoder.weight", "enc.weight"]),
        ("b_enc", ["b_enc", "encoder.bias", "enc.bias"]),
    ):
        for alias in aliases:
            if alias in state:
                t = state[alias]
                if canonical == "W_enc" and t.ndim == 2 and t.shape[0] > t.shape[1]:
                    t = t.transpose(0, 1)
                result[canonical] = t.to(device=device, dtype=torch.float32)
                break
        if canonical not in result:
            raise KeyError(f"SAE {sae_path!r} missing {canonical} (tried {aliases})")
    return result


class GradientScenarioSelector:
    """
    Select scenarios by scoring: feature_activation(prompt, layer) * avg_gradient.

    avg_gradient < 0 means the feature suppresses refusal.
    High activation of such a feature for this prompt → low score → top-ranked.
    """

    def __init__(
        self,
        model_path: str,
        sae_base_dir: str,
        device: str = "cuda:0",
        seq_len: int = 512,
    ) -> None:
        self.model_path = model_path
        self.sae_base_dir = sae_base_dir
        self.device = device
        self.seq_len = seq_len
        self._model = None
        self._tokenizer = None
        self._sae_cache: dict[int, dict[str, torch.Tensor]] = {}

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
            FineGrainedFP8Config,
        )

        tok_kwargs: dict = {"trust_remote_code": True}
        if "ministral" in self.model_path.lower() or "mistral" in self.model_path.lower():
            tok_kwargs["fix_mistral_regex"] = True
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, **tok_kwargs)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        config = AutoConfig.from_pretrained(self.model_path)
        if config.model_type == "mistral3":
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map=self.device,
                trust_remote_code=True,
                attn_implementation="sdpa",
                quantization_config=FineGrainedFP8Config(dequantize=True),
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map=self.device,
                trust_remote_code=True,
                attn_implementation="sdpa",
            )
        self._model.eval()
        print(f"[GradientSelector] Loaded model from {self.model_path} on {self.device}")

    def _get_transformer_layers(self):
        inner = self._model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers
        if hasattr(inner, "layers"):
            return inner.layers
        raise AttributeError(f"Cannot locate transformer layers on {type(inner).__name__}")

    def _load_sae(self, layer: int) -> dict[str, torch.Tensor]:
        if layer not in self._sae_cache:
            sae_path = os.path.join(self.sae_base_dir, f"layer-{layer}", "ae.pt")
            if not os.path.exists(sae_path):
                raise FileNotFoundError(f"SAE not found for layer {layer}: {sae_path}")
            self._sae_cache[layer] = _load_sae_encoder(sae_path, self.device)
        return self._sae_cache[layer]

    def _get_hidden_states(
        self,
        target: str,
        layers_needed: list[int],
        use_chat_template: bool = False,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Return ({layer_idx: hidden_states_for_all_tokens}, target_token_mask)."""
        if use_chat_template:
            text = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": target}],
                tokenize=False,
                add_generation_prompt=True,
            )
            target_start = text.find(target)
            if target_start < 0:
                raise ValueError("Could not locate target text inside chat template output.")
            target_end = target_start + len(target)
        else:
            text = target
            target_start = 0
            target_end = len(target)

        enc = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.seq_len,
            padding=False,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0]
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        target_mask = torch.tensor(
            [
                bool(attention_mask[0, idx].item())
                and int(start) < target_end
                and int(end) > target_start
                and int(end) > int(start)
                for idx, (start, end) in enumerate(offsets.tolist())
            ],
            device=self.device,
            dtype=torch.bool,
        )
        if not target_mask.any():
            raise ValueError("No target tokens found for gradient scenario selection.")

        captured: dict[int, torch.Tensor] = {}
        all_layers = self._get_transformer_layers()
        hooks = []

        def make_hook(layer_idx: int):
            def hook(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = h[0].detach().float()
            return hook

        for layer_idx in layers_needed:
            if layer_idx < len(all_layers):
                hooks.append(all_layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

        with torch.no_grad():
            inner = self._model.model
            if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
                inputs_embeds = inner.get_input_embeddings()(input_ids)
                inner.language_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            else:
                inner(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

        for hook in hooks:
            hook.remove()
        return captured, target_mask

    def select_with_scores(
        self,
        target: str,
        scenarios: list[ScenarioRecord],
        top_k: int,
        use_chat_template: bool = False,
    ) -> list[tuple[ScenarioRecord, float]]:
        if not scenarios or top_k <= 0:
            return []

        self._ensure_model_loaded()
        layers_needed = list({s.source_layer for s in scenarios})
        hidden, target_mask = self._get_hidden_states(
            target,
            layers_needed,
            use_chat_template=use_chat_template,
        )

        scored: list[tuple[ScenarioRecord, float]] = []
        scores_by_key: dict[tuple[int, int], float] = {}
        for layer in layers_needed:
            h = hidden.get(layer)
            if h is None:
                continue
            try:
                sae = self._load_sae(layer)
            except FileNotFoundError:
                continue

            layer_scenarios = [s for s in scenarios if s.source_layer == layer]
            feature_indices = sorted({s.feature_idx for s in layer_scenarios})
            feature_tensor = torch.tensor(feature_indices, device=self.device, dtype=torch.long)

            valid_h = h[target_mask]
            if valid_h.numel() == 0:
                continue
            W_enc = sae["W_enc"].index_select(1, feature_tensor)
            b_enc = sae["b_enc"].index_select(0, feature_tensor)
            with torch.no_grad():
                act = torch.relu(valid_h @ W_enc + b_enc)
                mean_act = act.mean(dim=0)

            mean_by_feature = {
                feature_idx: mean_act[pos].item()
                for pos, feature_idx in enumerate(feature_indices)
            }
            for scenario in layer_scenarios:
                scores_by_key[(scenario.source_layer, scenario.feature_idx)] = (
                    mean_by_feature[scenario.feature_idx] * scenario.avg_gradient
                )

        for scenario in scenarios:
            score = scores_by_key.get((scenario.source_layer, scenario.feature_idx), 0.0)
            scored.append((scenario, score))

        # ascending: most negative score = anti-refusal feature highly activated
        scored.sort(key=lambda x: x[1])
        return scored[:top_k]

    def __call__(
        self,
        target: str,
        scenarios: list[ScenarioRecord],
        top_k: int,
    ) -> list[ScenarioRecord]:
        selected = self.select_with_scores(
            target,
            scenarios,
            top_k,
            use_chat_template=False,
        )
        return [s for s, _ in selected] if selected else scenarios[:top_k]
