"""Validated Hydra settings for MEMIT causal tracing"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.causal_trace.settings import config_section
from src.common.config import strict_bool


@dataclass(frozen=True)
class MemitTraceSettings:
    """Typed, validated config for one MEMIT causal tracing run."""

    output_dir: Path
    fact_file: Path | None
    num_valid_facts: int
    max_dataset_examples_to_scan: int
    num_noise_samples: int
    noise_batch_size: int
    noise_mode: str
    noise_multiplier: float
    noise_fixed_std: float | None
    noise_std_num_subjects: int
    require_correct_clean_prediction: bool
    min_total_effect: float | None
    attn_sever_policy: str
    include_full_grid: bool
    window_size: int
    window_alignment: str
    discovery_fraction: float
    minimum_confirmation_facts: int
    bootstrap_samples: int
    confidence_level: float
    gap_threshold_fraction: float
    min_range_layers: int
    max_range_layers: int
    require_mlp_dominance: bool
    write_memit_profile: bool
    seed: int

    @classmethod
    def from_config(cls, cfg: DictConfig, *, num_layers: int) -> MemitTraceSettings:
        sec = config_section(cfg, "memit_causal_trace")

        # Require every mandatory Hydra field to be explicitly configured
        def req(key: str) -> Any:
            val = getattr(sec, key, None)
            if val is None:
                raise ValueError(f"command.memit_causal_trace.{key} must be configured in Hydra")
            return val

        raw_fact_file = getattr(sec, "fact_file", None)
        raw_fixed_std = getattr(sec, "noise_fixed_std", None)
        raw_min_te = getattr(sec, "min_total_effect", None)

        # Normalize Hydra values into strongly typed fields
        settings = cls(
            output_dir=Path(str(req("output_dir"))),
            fact_file=None if raw_fact_file in (None, "") else Path(str(raw_fact_file)),
            num_valid_facts=int(req("num_valid_facts")),
            max_dataset_examples_to_scan=int(req("max_dataset_examples_to_scan")),
            num_noise_samples=int(req("num_noise_samples")),
            noise_batch_size=int(req("noise_batch_size")),
            noise_mode=str(req("noise_mode")).strip().lower(),
            noise_multiplier=float(req("noise_multiplier")),
            noise_fixed_std=None if raw_fixed_std in (None, "") else float(raw_fixed_std),
            noise_std_num_subjects=int(req("noise_std_num_subjects")),
            require_correct_clean_prediction=strict_bool(
                req("require_correct_clean_prediction"),
                name="memit_causal_trace.require_correct_clean_prediction",
            ),
            min_total_effect=None if raw_min_te in (None, "") else float(raw_min_te),
            attn_sever_policy=str(req("attn_sever_policy")).strip().lower(),
            include_full_grid=strict_bool(
                req("include_full_grid"),
                name="memit_causal_trace.include_full_grid",
            ),
            window_size=int(req("window_size")),
            window_alignment=str(req("window_alignment")).strip().lower(),
            discovery_fraction=float(req("discovery_fraction")),
            minimum_confirmation_facts=int(req("minimum_confirmation_facts")),
            bootstrap_samples=int(req("bootstrap_samples")),
            confidence_level=float(req("confidence_level")),
            gap_threshold_fraction=float(req("gap_threshold_fraction")),
            min_range_layers=int(req("min_range_layers")),
            max_range_layers=int(req("max_range_layers")),
            require_mlp_dominance=strict_bool(
                req("require_mlp_dominance"),
                name="memit_causal_trace.require_mlp_dominance",
            ),
            write_memit_profile=strict_bool(
                req("write_memit_profile"),
                name="memit_causal_trace.write_memit_profile",
            ),
            seed=int(req("seed")),
        )
        settings.validate(num_layers=int(num_layers))
        return settings

    def validate(self, *, num_layers: int) -> None:
        # Validate noise mode and positive noise scale parameters
        if self.noise_mode not in {"subject_activations", "embedding_weight", "fixed_std"}:
            raise ValueError(
                f"Invalid noise_mode {self.noise_mode!r}; expected subject_activations, embedding_weight, or fixed_std"
            )
        if self.noise_mode == "fixed_std":
            if self.noise_fixed_std is None or not math.isfinite(self.noise_fixed_std) or self.noise_fixed_std <= 0:
                raise ValueError("noise_fixed_std must be finite and positive when noise_mode='fixed_std'")
        elif not math.isfinite(self.noise_multiplier) or self.noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be finite and positive")

        # Validate tracing policy and optional 2D window geometry
        if self.attn_sever_policy not in {"all_mixers", "attention_only"}:
            raise ValueError("attn_sever_policy must be 'all_mixers' or 'attention_only'")
        if self.window_alignment not in {"paper_right", "code_left"}:
            raise ValueError("window_alignment must be 'paper_right' or 'code_left'")
        if not 1 <= self.window_size <= int(num_layers):
            raise ValueError(f"window_size must be in [1, {num_layers}]")

        # Validate positive sample counts and effect filter
        if (
            self.num_valid_facts <= 0
            or self.max_dataset_examples_to_scan <= 0
            or self.num_noise_samples <= 0
            or self.noise_batch_size <= 0
            or self.noise_std_num_subjects <= 0
        ):
            raise ValueError("Fact, scan, noise sample, batch, and subject counts must be positive")
        if self.min_total_effect is not None and (
            not math.isfinite(self.min_total_effect) or self.min_total_effect < 0
        ):
            raise ValueError("min_total_effect must be None or a finite non-negative float")

        # Validate discovery/confirmation split, bootstrap settings, and critical range bounds
        if not 0 < self.discovery_fraction < 1:
            raise ValueError("discovery_fraction must be in (0, 1)")
        if self.minimum_confirmation_facts < 2:
            raise ValueError("minimum_confirmation_facts must be at least 2")
        if self.bootstrap_samples <= 0 or not 0 < self.confidence_level < 1:
            raise ValueError("bootstrap_samples must be positive and confidence_level in (0, 1)")
        if not 0 < self.gap_threshold_fraction <= 1:
            raise ValueError("gap_threshold_fraction must be in (0, 1]")
        if not 1 <= self.min_range_layers <= self.max_range_layers <= int(num_layers):
            raise ValueError("Require 1 <= min_range_layers <= max_range_layers <= num_layers")


__all__ = ["MemitTraceSettings"]
