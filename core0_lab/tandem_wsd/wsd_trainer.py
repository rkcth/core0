# SPDX-License-Identifier: Apache-2.0
"""Carbon-Hardened v3.1 Zero-Loss SIGTERM Atomic WSD + ZeRO-1 + Daily Course-Correction Engine.

Read-only consumer of ``core0_lab/pack_forge`` and ``core0_lab/fusion_primitives``.
Implements every training, optimizer, memory, and checkpoint invariant from:
  - 12_CARBON_TANDEM_UNKNOWN_SIDECAR_REVIEW.md (P0-1, P0-3, P0-4, P0-5, P0-7, P0-8, P1-2, P1-3)
  - 10_SIDECAR_ROADMAP_PLAN.md (v3.1 Section 5)

Key invariants:
  - WSD Schedule (P0-8, P1-3): Warmup -> Constant Plateau LR (beta2=0.95 pinned),
    250-step linear mixture ramp for >2x mid-run course-corrections, decoupled L2
    grad-norm clips for (embed+lm_head) / trunk / each sidecar, constant-budget
    1-sqrt BF16 decay + tail-only Q4 QAT probe with hard guard (eta <= 0.15 eta_max).
  - Dedicated Per-Sidecar AdamW (P0-3): eta_sidecar = 1.5 * eta_trunk, 500-active-step
    linear LR warmup, stepped ONLY when active, zero weight decay & zero m_t/v_t drift
    on 0-token experts (grad=None on idle sockets/experts).
  - Stratified 50/50 Micro-Batching (P0-4): exact 50/50 standalone/sidecar micro-batches
    inside EVERY trunk optimizer step, 20% Universal Core sidecar attachment with
    control-token KL invariance anchor (65,472..65,535), and 15% turn-scoped Tier-2
    e_pack -> e_null override (P1-2).
  - ZeRO-1 Optimizer Sharding (P0-1): ZeroRedundancyOptimizer toggle across DDP ranks
    + hard num_alloc_retries == 0 & peak_reserved <= 30.2 GiB gfx1201 guard.
  - Zero-Loss SIGTERM / SIGINT / --deadline-epoch Atomic Checkpointing: saves full
    state (trunk, sidecars, optimizers, Tier-1/2 Engrams + non-persistent fused buffers
    + Bloom, ephemeral counters, CAST router, mixture ramp, dataloader cursor, all RNGs)
    via .pt.tmp + fsync + os.replace -> bit-exact step-for-step resume parity!
"""

from __future__ import annotations

import math
import os
import random
import signal
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.optim import ZeroRedundancyOptimizer

from core0_lab.fusion_primitives.bus_tokens import (
    CONTROL_BLOCK_START,
    TOK_BOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_RESERVED_END,
    TOK_SYSTEM,
)
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    chunked_factorized_ce_loss,
)

from .bus_v31 import (
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    StaggeredEphemeralScheduler,
    StaticMultiPackBusDispatcher,
    assert_domain_not_quarantined,
    build_bos_and_system_header_mask,
    forward_trunk_with_cast_bus,
    sample_turn_coherent_jitter,
)


# ---------------------------------------------------------------------------
# 1. WSD Schedule, Constant-Budget 1-sqrt + Tail Q4 QAT Guard & Cloud Beta Rule
# ---------------------------------------------------------------------------


def assert_qat_lr_safe(cur_lr: float, max_lr: float, max_fraction: float = 0.15) -> None:
    """Carbon P0-8 hard guard: NEVER engage 4-bit QAT STE while eta > 0.15 * eta_max."""
    if max_lr <= 0.0:
        raise ValueError(f"max_lr must be > 0, got {max_lr}")
    limit = float(max_fraction) * float(max_lr)
    if float(cur_lr) > limit + 1e-12:
        raise ValueError(
            f"Carbon P0-8 violation: attempted to engage 4-bit QAT STE at cur_lr={cur_lr:.6g} "
            f"> {max_fraction:.2f} * max_lr ({limit:.6g})!"
        )


def rescale_adam_betas_for_batch_scale(
    beta1: float, beta2: float, batch_scale_k: float
) -> Tuple[float, float]:
    """Carbon P1-3 continuous-time SDE rule when scaling global batch size by k on 8x B200.

    Transforms (beta1, beta2) -> (beta1**k, beta2**k) so per-token EMA timescales
    remain invariant across live plateau checkpoint migrations.
    """
    if not (0.0 < beta1 < 1.0 and 0.0 < beta2 < 1.0):
        raise ValueError(f"betas must be in (0, 1), got ({beta1}, {beta2})")
    if batch_scale_k <= 0.0:
        raise ValueError(f"batch_scale_k must be > 0, got {batch_scale_k}")
    return (float(beta1) ** float(batch_scale_k), float(beta2) ** float(batch_scale_k))


@dataclass
class WSDScheduleConfig:
    """Carbon v3.1 WSD schedule configuration (P0-8, P1-3)."""

    trunk_lr: float = 6e-4
    sidecar_lr_mult: float = 1.5  # P0-3: eta_sidecar = 1.5 * eta_trunk
    engram_lr: float = 1.5e-2
    warmup_steps: int = 200
    beta1: float = 0.9
    beta2: float = 0.95  # P1-3: pinned 0.95 for trunk & sidecars (~90-step v_t recovery)
    eps: float = 1e-8
    weight_decay: float = 0.1
    # Constant-budget probe decay (P0-8: 75% BF16 1-sqrt + 25% tail Q4 QAT)
    decay_bf16_end_mult: float = 0.05  # eta_max -> 0.05 * eta_max via 1-sqrt
    decay_qat_end_mult: float = 0.005  # 0.05 -> 0.005 * eta_max linear under Q4 QAT
    qat_group_size: int = 64  # P0-8 / E.3: g <= 64
    qat_max_lr_fraction: float = 0.15  # P0-8 hard guard: eta <= 0.15 * eta_max

    def __post_init__(self) -> None:
        if self.trunk_lr <= 0.0:
            raise ValueError("trunk_lr must be > 0")
        if self.warmup_steps < 1:
            raise ValueError("warmup_steps must be >= 1")
        if self.qat_group_size > 64 or self.qat_group_size <= 0:
            raise ValueError(f"Carbon P0-8 requires 1 <= qat_group_size <= 64, got {self.qat_group_size}")
        if not (0.0 < self.qat_max_lr_fraction <= 0.15 + 1e-12):
            raise ValueError(
                f"Carbon P0-8 requires qat_max_lr_fraction in (0, 0.15], got {self.qat_max_lr_fraction}"
            )
        if not (0.0 <= self.decay_qat_end_mult <= self.decay_bf16_end_mult <= self.qat_max_lr_fraction):
            raise ValueError(
                f"Invalid QAT decay multipliers: must satisfy 0 <= decay_qat_end_mult "
                f"({self.decay_qat_end_mult}) <= decay_bf16_end_mult ({self.decay_bf16_end_mult}) "
                f"<= qat_max_lr_fraction ({self.qat_max_lr_fraction})!"
            )


class WSDScheduler:
    """Warmup -> Constant Plateau -> Constant-Budget (1-sqrt BF16 + Tail Q4 QAT) scheduler."""

    def __init__(self, config: WSDScheduleConfig) -> None:
        self.config = config
        self.decay_start_step: Optional[int] = None
        self.decay_bf16_steps: int = 0
        self.decay_qat_steps: int = 0

    def enter_decay_probe(
        self,
        start_step: int,
        bf16_steps: int,
        qat_steps: int = 0,
    ) -> None:
        """Branch a constant-budget 1-sqrt BF16 + tail Q4 QAT probe from a plateau step."""
        if bf16_steps <= 0:
            raise ValueError(f"bf16_steps must be > 0, got {bf16_steps}")
        if qat_steps < 0:
            raise ValueError(f"qat_steps must be >= 0, got {qat_steps}")
        self.decay_start_step = int(start_step)
        self.decay_bf16_steps = int(bf16_steps)
        self.decay_qat_steps = int(qat_steps)

    def lr_for_step(self, step: int) -> Tuple[float, str, bool]:
        """Compute ``(trunk_lr, phase_name, qat_active)`` for 1-indexed ``step``."""
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        cfg = self.config
        eta_max = cfg.trunk_lr

        if self.decay_start_step is not None and step >= self.decay_start_step:
            s_rel = step - self.decay_start_step + 1  # 1-indexed inside decay
            if s_rel <= self.decay_bf16_steps:
                # Stage 1: 1 - sqrt decay from eta_max -> decay_bf16_end_mult * eta_max
                frac = float(s_rel) / float(self.decay_bf16_steps)
                drop = 1.0 - cfg.decay_bf16_end_mult
                lr = eta_max * (1.0 - drop * math.sqrt(frac))
                return lr, "decay_bf16", False
            if self.decay_qat_steps > 0:
                q_rel = min(s_rel - self.decay_bf16_steps, self.decay_qat_steps)
                q_frac = float(q_rel) / float(self.decay_qat_steps)
                start_lr = eta_max * cfg.decay_bf16_end_mult
                end_lr = eta_max * cfg.decay_qat_end_mult
                lr = start_lr + (end_lr - start_lr) * q_frac
                assert_qat_lr_safe(lr, eta_max, max_fraction=cfg.qat_max_lr_fraction)
                return lr, "decay_qat", True
            return eta_max * cfg.decay_bf16_end_mult, "decay_bf16", False

        if step <= cfg.warmup_steps:
            lr = eta_max * (float(step) / float(cfg.warmup_steps))
            return lr, "warmup", False

        return eta_max, "plateau", False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay_start_step": self.decay_start_step,
            "decay_bf16_steps": self.decay_bf16_steps,
            "decay_qat_steps": self.decay_qat_steps,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay_start_step = state["decay_start_step"]
        self.decay_bf16_steps = int(state["decay_bf16_steps"])
        self.decay_qat_steps = int(state["decay_qat_steps"])


# ---------------------------------------------------------------------------
# 2. 250-Step Linear Mixture Ramp for Daily Mid-Run Course-Correction (P1-3)
# ---------------------------------------------------------------------------


class MixtureRampScheduler:
    """Linear mixture & control-tag density ramp (default 250 steps, Carbon P1-3).

    Smooths overnight curriculum changes so AdamW v_t on rare control-token rows
    never spikes by 20x on checkpoint resume.
    """

    def __init__(
        self,
        initial_weights: Dict[str, float],
        *,
        initial_tag_densities: Optional[Dict[str, float]] = None,
    ) -> None:
        self._validate_and_normalize(initial_weights)
        self._start_weights = self._normalize(initial_weights)
        self._target_weights = dict(self._start_weights)
        self._start_tags = dict(initial_tag_densities or {})
        self._target_tags = dict(self._start_tags)
        self._ramp_start_step: int = 0
        self._ramp_steps: int = 0

    @staticmethod
    def _validate_and_normalize(weights: Dict[str, float]) -> None:
        if not weights:
            raise ValueError("Mixture weights must be non-empty")
        for k, v in weights.items():
            assert_domain_not_quarantined(k, context="mixture weights")
            if v < 0.0:
                raise ValueError(f"Negative mixture weight for {k!r}: {v}")
        if sum(weights.values()) <= 0.0:
            raise ValueError("Sum of mixture weights must be > 0")

    @staticmethod
    def _normalize(weights: Dict[str, float]) -> Dict[str, float]:
        tot = float(sum(weights.values()))
        return {k: float(v) / tot for k, v in weights.items()}

    def schedule_course_correction(
        self,
        new_weights: Dict[str, float],
        *,
        current_step: int,
        ramp_steps: int = 250,
        new_tag_densities: Optional[Dict[str, float]] = None,
        enforce_min_ramp_on_large_jump: bool = True,
    ) -> bool:
        """Schedule a smooth linear mixture/tag ramp starting at ``current_step``.

        Returns True if any weight or tag density changed by >2x (triggering the
        Carbon P1-3 >=250-step ramp guard when ``enforce_min_ramp_on_large_jump=True``).
        """
        self._validate_and_normalize(new_weights)
        cur_w = self.weights_at_step(current_step)
        tgt_w = self._normalize(new_weights)
        cur_t = self.tag_densities_at_step(current_step)
        tgt_t = dict(cur_t if new_tag_densities is None else new_tag_densities)

        large_jump = False
        all_keys = set(cur_w.keys()) | set(tgt_w.keys())
        for k in all_keys:
            a = cur_w.get(k, 0.0)
            b = tgt_w.get(k, 0.0)
            if (a == 0.0 and b > 0.0) or (b == 0.0 and a > 0.0):
                large_jump = True
            elif a > 0.0 and b > 0.0 and (b / a > 2.0 or a / b > 2.0):
                large_jump = True
        for k in set(cur_t.keys()) | set(tgt_t.keys()):
            a = cur_t.get(k, 0.0)
            b = tgt_t.get(k, 0.0)
            if (a == 0.0 and b > 0.0) or (b == 0.0 and a > 0.0):
                large_jump = True
            elif a > 0.0 and b > 0.0 and (b / a > 2.0 or a / b > 2.0):
                large_jump = True

        eff_ramp = int(ramp_steps)
        if large_jump and enforce_min_ramp_on_large_jump and eff_ramp < 250:
            eff_ramp = 250

        self._start_weights = {k: cur_w.get(k, 0.0) for k in all_keys}
        self._target_weights = {k: tgt_w.get(k, 0.0) for k in all_keys}
        all_tag_keys = set(cur_t.keys()) | set(tgt_t.keys())
        self._start_tags = {k: cur_t.get(k, 0.0) for k in all_tag_keys}
        self._target_tags = {k: tgt_t.get(k, 0.0) for k in all_tag_keys}
        self._ramp_start_step = int(current_step)
        self._ramp_steps = max(0, eff_ramp)
        return large_jump

    def _alpha(self, step: int) -> float:
        if self._ramp_steps <= 0:
            return 1.0
        elapsed = int(step) - self._ramp_start_step
        if elapsed <= 0:
            return 0.0
        if elapsed >= self._ramp_steps:
            return 1.0
        return float(elapsed) / float(self._ramp_steps)

    def weights_at_step(self, step: int) -> Dict[str, float]:
        a = self._alpha(step)
        out = {
            k: (1.0 - a) * self._start_weights.get(k, 0.0) + a * self._target_weights.get(k, 0.0)
            for k in self._target_weights
        }
        return self._normalize(out)

    def tag_densities_at_step(self, step: int) -> Dict[str, float]:
        a = self._alpha(step)
        return {
            k: (1.0 - a) * self._start_tags.get(k, 0.0) + a * self._target_tags.get(k, 0.0)
            for k in self._target_tags
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "start_weights": dict(self._start_weights),
            "target_weights": dict(self._target_weights),
            "start_tags": dict(self._start_tags),
            "target_tags": dict(self._target_tags),
            "ramp_start_step": self._ramp_start_step,
            "ramp_steps": self._ramp_steps,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._start_weights = {str(k): float(v) for k, v in state["start_weights"].items()}
        self._target_weights = {str(k): float(v) for k, v in state["target_weights"].items()}
        self._start_tags = {str(k): float(v) for k, v in state["start_tags"].items()}
        self._target_tags = {str(k): float(v) for k, v in state["target_tags"].items()}
        self._ramp_start_step = int(state["ramp_start_step"])
        self._ramp_steps = int(state["ramp_steps"])


# ---------------------------------------------------------------------------
# 3. Stratified 50/50 Micro-Batch Planner, Control-Token KL & e_null Override
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StratifiedMicroBatchPlan:
    """Single micro-batch specification inside a stratified 50/50 trunk step."""

    micro_idx: int
    pillar: str
    mode: str  # "standalone" | "sidecar_active" | "cast_live"
    sidecar_name: Optional[str] = None
    is_universal_core: bool = False
    apply_ctrl_kl_anchor: bool = False
    e_null_override_prob: float = 0.0


class StratifiedMicroBatchPlanner:
    """Carbon P0-4 intra-step 50/50 standalone/sidecar micro-batch stratifier.

    Guarantees that EVERY SINGLE trunk optimizer step accumulates an exact 50/50
    split of standalone and sidecar-active micro-batches, and attaches a random
    active/ephemeral sidecar on 20% of Universal Core turns with a control-token
    KL invariance anchor.
    """

    def __init__(
        self,
        *,
        grad_accum_steps: int = 8,
        starter_pillar_to_sidecar: Optional[Dict[str, str]] = None,
        ephemeral_sidecar_names: Sequence[str] = (),
        universal_sidecar_attach_prob: float = 0.20,
        e_null_override_prob: float = 0.15,
        live_cast_ratio: float = 0.25,
    ) -> None:
        if grad_accum_steps < 2 or (grad_accum_steps % 2) != 0:
            raise ValueError(
                f"Carbon P0-4 50/50 stratification requires even grad_accum_steps >= 2, got {grad_accum_steps}"
            )
        if not (0.0 <= float(live_cast_ratio) <= 1.0):
            raise ValueError(f"live_cast_ratio must be in [0, 1], got {live_cast_ratio}")
        self.grad_accum_steps = int(grad_accum_steps)
        self.starter_pillar_to_sidecar = (
            {
                "prose": "prose",
                "programming": "programming",
                "stem": "stem",
            }
            if starter_pillar_to_sidecar is None
            else dict(starter_pillar_to_sidecar)
        )
        for p in self.starter_pillar_to_sidecar:
            assert_domain_not_quarantined(p, context="starter_pillar_to_sidecar")
        self.ephemeral_sidecar_names = tuple(ephemeral_sidecar_names)
        self.universal_sidecar_attach_prob = float(universal_sidecar_attach_prob)
        self.e_null_override_prob = float(e_null_override_prob)
        self.live_cast_ratio = float(live_cast_ratio)

    def _sample_pillar(
        self,
        weights: Dict[str, float],
        allowed: Sequence[str],
        generator: Optional[torch.Generator],
    ) -> str:
        filtered = [(k, max(0.0, float(weights.get(k, 0.0)))) for k in allowed]
        total = sum(v for _, v in filtered)
        if total <= 0.0:
            idx = int(torch.randint(0, len(allowed), (1,), generator=generator).item())
            return allowed[idx]
        u = float(torch.rand((), generator=generator).item()) * total
        acc = 0.0
        for k, v in filtered:
            acc += v
            if u <= acc:
                return k
        return filtered[-1][0]

    def plan_step(
        self,
        mixture_weights: Dict[str, float],
        *,
        step: int,
        sidecars_enabled: bool = True,
        live_cast_enabled: bool = False,
        generator: Optional[torch.Generator] = None,
        forced_pillars: Optional[Sequence[str]] = None,
    ) -> List[StratifiedMicroBatchPlan]:
        """Build the micro-batch schedule for one trunk optimizer step.

        Preserves exact target marginal probabilities ``p(k) = mixture_weights[k]``
        under 50/50 stratification (Carbon P0-5 fix: zero Universal Core starvation!):
          - ``q_sc(k)`` is normalized over sidecar-eligible pillars with
            ``q_sc("universal_core") = min(1.0, 2 * p("universal_core") * universal_sidecar_attach_prob)``
          - ``q_st(k) = max(0.0, 2 * p(k) - q_sc(k))`` (renormalized), guaranteeing
            ``0.5 * q_st(k) + 0.5 * q_sc(k) == p(k)`` whenever feasible!
        When ``forced_pillars`` (length ``grad_accum_steps``) is provided, uses those
        exact pillars (zero-confounder cross-arm token parity for Gate E3-v3!).
        """
        all_pillars = list(mixture_weights.keys())
        tot_w = max(1e-12, float(sum(max(0.0, float(v)) for v in mixture_weights.values())))
        norm_p = {k: max(0.0, float(v)) / tot_w for k, v in mixture_weights.items()}

        if not sidecars_enabled:
            standalone_plans: List[StratifiedMicroBatchPlan] = []
            for i in range(self.grad_accum_steps):
                pillar = (
                    forced_pillars[i]
                    if forced_pillars is not None
                    else self._sample_pillar(norm_p, all_pillars, generator)
                )
                standalone_plans.append(
                    StratifiedMicroBatchPlan(
                        micro_idx=i,
                        pillar=pillar,
                        mode="standalone",
                        sidecar_name=None,
                        is_universal_core=(pillar == "universal_core"),
                    )
                )
            return standalone_plans

        half = self.grad_accum_steps // 2
        attachable_sidecars = list(self.starter_pillar_to_sidecar.values()) + list(
            self.ephemeral_sidecar_names
        )

        # Build sidecar-eligible Half-2 distribution q_sc and exact-marginal Half-1 complement q_st
        sidecar_domain_pillars = list(self.starter_pillar_to_sidecar.keys())
        if self.ephemeral_sidecar_names and "ephemeral" in norm_p:
            sidecar_domain_pillars.append("ephemeral")

        q_sc: Dict[str, float] = {}
        u_sc_mass = 0.0
        if "universal_core" in norm_p and self.universal_sidecar_attach_prob > 0.0 and attachable_sidecars:
            u_sc_mass = min(1.0, 2.0 * norm_p["universal_core"] * self.universal_sidecar_attach_prob)
            q_sc["universal_core"] = u_sc_mass

        rem_sc_mass = max(0.0, 1.0 - u_sc_mass)
        dom_sum = sum(norm_p.get(p, 0.0) for p in sidecar_domain_pillars)
        for p in sidecar_domain_pillars:
            q_sc[p] = (
                rem_sc_mass * (norm_p.get(p, 0.0) / dom_sum)
                if dom_sum > 0.0
                else (rem_sc_mass / float(max(1, len(sidecar_domain_pillars))))
            )

        q_st: Dict[str, float] = {}
        for k in all_pillars:
            q_st[k] = max(0.0, 2.0 * norm_p[k] - q_sc.get(k, 0.0))
        if sum(q_st.values()) <= 0.0:
            q_st = dict(norm_p)

        # Optional zero-confounder forced-pillar mode (assigns exact pillars to 50/50 slots)
        if forced_pillars is not None:
            if len(forced_pillars) != self.grad_accum_steps:
                raise ValueError(
                    f"forced_pillars length {len(forced_pillars)} != grad_accum_steps {self.grad_accum_steps}"
                )
            sidecar_eligible = set(q_sc.keys())
            sc_indices: List[int] = []
            st_indices: List[int] = []
            for idx, p in enumerate(forced_pillars):
                if p == "universal_core":
                    if (
                        len(sc_indices) < half
                        and self.universal_sidecar_attach_prob > 0.0
                        and attachable_sidecars
                        and float(torch.rand((), generator=generator).item()) < self.universal_sidecar_attach_prob
                    ):
                        sc_indices.append(idx)
                    else:
                        st_indices.append(idx)
                elif p in sidecar_eligible and len(sc_indices) < half:
                    sc_indices.append(idx)
                else:
                    st_indices.append(idx)
            # Rebalance to exact 50/50 if possible using eligible entries
            while len(sc_indices) < half:
                moved = False
                for pos in list(st_indices):
                    if forced_pillars[pos] in sidecar_eligible:
                        st_indices.remove(pos)
                        sc_indices.append(pos)
                        moved = True
                        break
                if not moved:
                    break
            st_pillars = [forced_pillars[i] for i in st_indices]
            sc_pillars_chosen = [forced_pillars[i] for i in sc_indices]
        else:
            sidecar_pillars_list = list(q_sc.keys())
            st_pillars = [self._sample_pillar(q_st, all_pillars, generator) for _ in range(half)]
            sc_pillars_chosen = [
                self._sample_pillar(q_sc, sidecar_pillars_list, generator) for _ in range(half)
            ]

        plans: List[StratifiedMicroBatchPlan] = []
        for i, pillar in enumerate(st_pillars):
            plans.append(
                StratifiedMicroBatchPlan(
                    micro_idx=i,
                    pillar=pillar,
                    mode="standalone",
                    sidecar_name=None,
                    is_universal_core=(pillar == "universal_core"),
                    apply_ctrl_kl_anchor=False,
                    e_null_override_prob=0.0,
                )
            )

        offset = len(st_pillars)
        for j, pillar in enumerate(sc_pillars_chosen):
            if pillar == "universal_core":
                s_idx = int(torch.randint(0, len(attachable_sidecars), (1,), generator=generator).item())
                s_name = attachable_sidecars[s_idx]
                plans.append(
                    StratifiedMicroBatchPlan(
                        micro_idx=offset + j,
                        pillar="universal_core",
                        mode="sidecar_active",
                        sidecar_name=s_name,
                        is_universal_core=True,
                        apply_ctrl_kl_anchor=True,
                        e_null_override_prob=self.e_null_override_prob,
                    )
                )
            elif pillar == "ephemeral" and self.ephemeral_sidecar_names:
                e_idx = (step + j) % len(self.ephemeral_sidecar_names)
                plans.append(
                    StratifiedMicroBatchPlan(
                        micro_idx=offset + j,
                        pillar="ephemeral",
                        mode="sidecar_active",
                        sidecar_name=self.ephemeral_sidecar_names[e_idx],
                        is_universal_core=False,
                        apply_ctrl_kl_anchor=False,
                        e_null_override_prob=self.e_null_override_prob,
                    )
                )
            elif live_cast_enabled and (
                self.live_cast_ratio >= 1.0
                or (
                    self.live_cast_ratio > 0.0
                    and float(torch.rand((), generator=generator).item()) < self.live_cast_ratio
                )
            ):
                plans.append(
                    StratifiedMicroBatchPlan(
                        micro_idx=offset + j,
                        pillar=pillar,
                        mode="cast_live",
                        sidecar_name=None,
                        is_universal_core=False,
                        apply_ctrl_kl_anchor=False,
                        e_null_override_prob=self.e_null_override_prob,
                    )
                )
            else:
                s_name = self.starter_pillar_to_sidecar[pillar]
                plans.append(
                    StratifiedMicroBatchPlan(
                        micro_idx=offset + j,
                        pillar=pillar,
                        mode="sidecar_active",
                        sidecar_name=s_name,
                        is_universal_core=False,
                        apply_ctrl_kl_anchor=False,
                        e_null_override_prob=self.e_null_override_prob,
                    )
                )
        return plans


def compute_control_token_kl_anchor(
    u_sidecar: torch.Tensor,
    u_standalone_detached: torch.Tensor,
    embed_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ctrl_token_start: int = CONTROL_BLOCK_START,
    ctrl_token_end: int = TOK_RESERVED_END,
    top_k: int = 64,
    kl_weight: float = 0.1,
    chunk_ctrl: int = 64,
) -> Tuple[torch.Tensor, int]:
    """Carbon P0-4 exact (K+1)-partition KL invariance anchor on control tokens (65,472..65,535).

    Fixes Carbon P0-4 audit findings:
      - Teacher logits compute against ``embed_weight.detach()`` (zero teacher grad leak).
      - Uses full-vocabulary ``log_softmax`` over the top-K classes PLUS the explicit
        ``(K+1)``-th tail mass ``p_tail = 1 - sum_{top-K} p`` so sidecars boosting
        non-top-K domain tokens (suppressing ``<tool_call>``) receive FULL penalty gradient!
      - Processes control tokens in small chunks (``<= 64`` tokens) to bound peak VRAM.
    """
    t_flat = targets.reshape(-1)
    ctrl_mask = (t_flat >= int(ctrl_token_start)) & (t_flat <= int(ctrl_token_end))
    n_ctrl = int(ctrl_mask.sum().item())
    if n_ctrl == 0:
        return u_sidecar.sum() * 0.0, 0

    u_sc_all = u_sidecar.reshape(-1, u_sidecar.shape[-1])[ctrl_mask]
    u_st_all = u_standalone_detached.detach().reshape(-1, u_standalone_detached.shape[-1])[ctrl_mask]
    w_f32 = embed_weight.float()
    w_det = w_f32.detach()
    k = min(int(top_k), w_f32.shape[0])

    kl_sum = torch.zeros((), dtype=torch.float32, device=u_sidecar.device)
    for start in range(0, n_ctrl, max(1, int(chunk_ctrl))):
        end = min(start + max(1, int(chunk_ctrl)), n_ctrl)
        u_sc = u_sc_all[start:end]
        u_st = u_st_all[start:end]
        with torch.no_grad():
            logits_st = F.linear(u_st.float(), w_det)
            log_p_st_full = F.log_softmax(logits_st, dim=-1)
            top_log_p_st, top_idx = torch.topk(log_p_st_full, k=k, dim=-1)
            p_st_top = top_log_p_st.exp()
            p_st_tail = (1.0 - p_st_top.sum(dim=-1, keepdim=True)).clamp(min=1e-12)

        logits_sc = F.linear(u_sc.float(), w_f32)
        log_p_sc_full = F.log_softmax(logits_sc, dim=-1)
        log_p_sc_top = torch.gather(log_p_sc_full, dim=-1, index=top_idx)
        p_sc_top = log_p_sc_top.exp()
        p_sc_tail = (1.0 - p_sc_top.sum(dim=-1, keepdim=True)).clamp(min=1e-12)

        kl_top = (p_st_top * (top_log_p_st - log_p_sc_top)).sum(dim=-1)
        if k < w_f32.shape[0]:
            kl_tail = (p_st_tail * (p_st_tail.log() - p_sc_tail.log())).squeeze(-1)
            kl_chunk = (kl_top + kl_tail).clamp(min=0.0)
        else:
            kl_chunk = kl_top.clamp(min=0.0)
        kl_sum = kl_sum + kl_chunk.sum()

    return (kl_sum / float(n_ctrl)) * float(kl_weight), n_ctrl


def sample_turn_scoped_e_null_mask(
    turn_ids: torch.Tensor,
    *,
    prob: float = 0.15,
    training: bool = True,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Carbon P1-2 turn-scoped Tier-2 ``e_pack -> e_null`` override bool mask ``[B, S]``.

    Samples once per ``(b, turn_id)`` so every token in a turn shares the same override
    decision (matching inference-time turn-scoped ``<kb_ref>`` override semantics).
    """
    if turn_ids.ndim != 2:
        raise ValueError(f"Expected 2D turn_ids [B, S], got {tuple(turn_ids.shape)}")
    bsz, seq_len = turn_ids.shape
    device = turn_ids.device
    if not training or prob <= 0.0 or seq_len == 0:
        return torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    if prob >= 1.0:
        return turn_ids >= 0

    t_clamped = turn_ids.to(torch.int64).clamp(min=0)
    max_turn = int(t_clamped.max().item()) + 1
    total_turns = bsz * max_turn
    gen_dev = generator.device if generator is not None else device
    turn_flags = (torch.rand((total_turns,), device=gen_dev, generator=generator) < float(prob)).to(
        device=device
    )
    batch_off = torch.arange(bsz, dtype=torch.int64, device=device).unsqueeze(1) * max_turn
    flat_gid = (batch_off + t_clamped).reshape(-1)
    mask = turn_flags[flat_gid].view(bsz, seq_len)
    return mask & (turn_ids >= 0)


# ---------------------------------------------------------------------------
# 4. Decoupled Grad Clipping, ZeRO-1 Builder, Sidecar Step & gfx1201 Guard
# ---------------------------------------------------------------------------


def build_wsd_optimizer(
    param_groups: List[Dict[str, Any]],
    *,
    lr: float,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    use_zero1: bool = False,
    process_group: Optional[object] = None,
) -> torch.optim.Optimizer:
    """Create AdamW or ZeRO-1 ZeroRedundancyOptimizer(AdamW) (Carbon P0-1)."""
    if use_zero1 and dist.is_available() and dist.is_initialized():
        if dist.get_world_size(process_group) > 1:
            return ZeroRedundancyOptimizer(
                param_groups,
                optimizer_class=torch.optim.AdamW,
                lr=lr,
                betas=betas,
                eps=eps,
                process_group=process_group,
            )
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def partition_trunk_parameters(
    trunk: Core0LoopedTrunk,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Split trainable trunk params into (embed+lm_head, trunk_blocks) for P1-3 decoupled clipping."""
    embed_head_ids = {
        id(p)
        for p in (
            list(trunk.embed_tokens.parameters())
            + list(trunk.w_in.parameters())
            + list(trunk.w_out.parameters())
        )
    }
    embed_head: List[nn.Parameter] = []
    trunk_blocks: List[nn.Parameter] = []
    for p in trunk.parameters():
        if not p.requires_grad:
            continue
        if id(p) in embed_head_ids:
            embed_head.append(p)
        else:
            trunk_blocks.append(p)
    return embed_head, trunk_blocks


def build_decay_param_groups(
    params: Sequence[nn.Parameter], weight_decay: float
) -> List[Dict[str, Any]]:
    decay = [p for p in params if p.requires_grad and p.ndim >= 2]
    nodecay = [p for p in params if p.requires_grad and p.ndim < 2]
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    return groups


def build_decay_param_groups_named(
    named_params: Sequence[Tuple[str, nn.Parameter]],
    weight_decay: float,
    *,
    no_decay_embed_and_norms: bool = True,
) -> List[Dict[str, Any]]:
    """Build AdamW param groups keeping ``embed_tokens``, RMSNorm/AdaRMSNorm, biases, and 1D at ``wd=0.0``."""
    decay: List[nn.Parameter] = []
    nodecay: List[nn.Parameter] = []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        lname = name.lower()
        if no_decay_embed_and_norms and (
            p.ndim < 2
            or "embed_tokens" in lname
            or "norm" in lname
            or "adarms" in lname
            or "bias" in lname
        ):
            nodecay.append(p)
        elif p.ndim >= 2 and "norm" not in lname and "adarms" not in lname and "bias" not in lname:
            decay.append(p)
        else:
            nodecay.append(p)
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    return groups


def decoupled_clip_grad_norms(
    trunk: Core0LoopedTrunk,
    sidecars: Dict[str, BusV31SidecarWrapper],
    *,
    max_norm_embed: float = 1.0,
    max_norm_trunk: float = 1.0,
    max_norm_sidecar: float = 1.0,
) -> Dict[str, float]:
    """Carbon P1-3 decoupled L2 grad-norm clipping for (embed+lm_head) / trunk / each sidecar."""
    norms: Dict[str, float] = {}
    embed_head, trunk_blocks = partition_trunk_parameters(trunk)
    if embed_head and any(p.grad is not None for p in embed_head):
        norms["embed_lm_head"] = float(
            torch.nn.utils.clip_grad_norm_(embed_head, max_norm_embed).item()
        )
    else:
        norms["embed_lm_head"] = 0.0

    if trunk_blocks and any(p.grad is not None for p in trunk_blocks):
        norms["trunk_blocks"] = float(
            torch.nn.utils.clip_grad_norm_(trunk_blocks, max_norm_trunk).item()
        )
    else:
        norms["trunk_blocks"] = 0.0

    for name, wrapper in sidecars.items():
        s_params = [p for p in wrapper.parameters() if p.requires_grad and p.grad is not None]
        if s_params:
            norms[f"sidecar:{name}"] = float(
                torch.nn.utils.clip_grad_norm_(s_params, max_norm_sidecar).item()
            )
        else:
            norms[f"sidecar:{name}"] = 0.0
    return norms


@torch.no_grad()
def step_sidecar_adamw_skip_idle_experts(
    wrapper: BusV31SidecarWrapper,
    optimizer: torch.optim.Optimizer,
    *,
    base_sidecar_lr: float,
    lb_gamma: float = 1e-3,
    sync_ddp: bool = False,
    process_group: Optional[object] = None,
) -> Dict[str, Any]:
    """Carbon P0-3 sidecar AdamW step: active-only stepping, 500-step warmup, 0-token expert freeze.

    Invariants enforced:
      1. If the sidecar processed 0 real tokens in this step, clear grads and skip
         ``optimizer.step()`` and ``active_steps`` increment completely.
      2. Scale sidecar LR by ``wrapper.current_lr_warmup_scale()`` (500-active-step ramp).
      3. For any socket with 0 tokens, set its parameter ``.grad = None``.
      4. For any individual MoE expert with 0 tokens inside an active socket, preserve its
         weights and AdamW ``exp_avg`` / ``exp_avg_sq`` slices bit-identically (zero spurious
         weight decay and zero ``m_t`` / ``v_t`` decay!).
    """
    processed = wrapper.step_processed_tokens
    if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
        proc_t = torch.tensor([processed], dtype=torch.int64, device=wrapper.active_steps.device)
        dist.all_reduce(proc_t, op=dist.ReduceOp.SUM, group=process_group)
        global_processed = int(proc_t.item())
    else:
        global_processed = processed

    if global_processed <= 0:
        for p in wrapper.parameters():
            p.grad = None
        wrapper.reset_step_token_tracking()
        return {"stepped": False, "processed_tokens": 0, "lr": 0.0, "idle_experts": 0}

    cur_lr = float(base_sidecar_lr) * wrapper.current_lr_warmup_scale()
    for pg in optimizer.param_groups:
        pg["lr"] = cur_lr

    # Snapshot idle expert slices on standard AdamW (or local partition under ZeRO-1).
    saved_slices: List[Tuple[nn.Parameter, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
    total_idle_experts = 0
    is_zero1 = isinstance(optimizer, ZeroRedundancyOptimizer)
    opt_state = optimizer.optim.state if is_zero1 else optimizer.state

    for sock_name in wrapper.abi.all_sockets:
        layer = wrapper.sidecar.sockets[sock_name]
        exp_counts = wrapper.get_step_expert_tokens(sock_name)
        if exp_counts is None:
            exp_counts = torch.zeros(layer.num_experts, dtype=torch.int64, device=layer.w_gate.device)
        else:
            exp_counts = exp_counts.to(device=layer.w_gate.device, dtype=torch.int64).clone()
        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
            dist.all_reduce(exp_counts, op=dist.ReduceOp.SUM, group=process_group)
        if int(exp_counts.sum().item()) == 0:
            # Entire socket was inactive (e.g. Coda-only or Core-only profile dropout!)
            for p in layer.parameters():
                p.grad = None
            total_idle_experts += layer.num_experts
            continue

        idle_mask = (exp_counts == 0).to(device=layer.w_gate.device)
        n_idle = int(idle_mask.sum().item())
        total_idle_experts += n_idle
        if n_idle == 0:
            continue

        for p in (layer.w_gate, layer.w_up, layer.w_down):
            if p.grad is not None:
                p.grad[idle_mask] = 0.0
            st = opt_state.get(p)
            m_save = (
                st["exp_avg"][idle_mask].clone()
                if (st is not None and "exp_avg" in st and st["exp_avg"].shape == p.shape)
                else None
            )
            v_save = (
                st["exp_avg_sq"][idle_mask].clone()
                if (st is not None and "exp_avg_sq" in st and st["exp_avg_sq"].shape == p.shape)
                else None
            )
            saved_slices.append((p, idle_mask, p.data[idle_mask].clone(), m_save, v_save))

    optimizer.step()

    # Restore exact weights and AdamW m_t/v_t on 0-token experts!
    for p, idle_mask, w_old, m_old, v_old in saved_slices:
        p.data[idle_mask] = w_old
        st = opt_state.get(p)
        if st is not None:
            if m_old is not None and "exp_avg" in st and st["exp_avg"].shape == p.shape:
                st["exp_avg"][idle_mask] = m_old
            if v_old is not None and "exp_avg_sq" in st and st["exp_avg_sq"].shape == p.shape:
                st["exp_avg_sq"][idle_mask] = v_old

    new_active_step = wrapper.increment_active_step()
    wrapper.update_load_balance_biases(
        gamma=lb_gamma, sync_ddp=sync_ddp, process_group=process_group
    )
    wrapper.reset_step_token_tracking()
    return {
        "stepped": True,
        "processed_tokens": global_processed,
        "active_steps": new_active_step,
        "lr": cur_lr,
        "idle_experts": total_idle_experts,
    }


def check_rocm_gfx1201_memory_guard(
    device: torch.device,
    *,
    max_reserved_gib: float = 30.2,
) -> Dict[str, float]:
    """Carbon P0-1 & AGENTS.md hard ROCm gfx1201 memory guard.

    Enforces ``num_alloc_retries == 0`` and ``peak_reserved <= 30.2 GiB`` on GPU.
    Safe no-op returning zeros on CPU.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "peak_allocated_gib": 0.0,
            "peak_reserved_gib": 0.0,
            "num_alloc_retries": 0,
        }
    peak_alloc = torch.cuda.max_memory_allocated(device) / float(1024**3)
    peak_res = torch.cuda.max_memory_reserved(device) / float(1024**3)
    retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
    if retries != 0:
        raise RuntimeError(
            f"ROCm gfx1201 allocator guard FAILED: num_alloc_retries={retries} != 0!"
        )
    if peak_res > float(max_reserved_gib):
        raise RuntimeError(
            f"Carbon P0-1 VRAM ceiling exceeded: peak_reserved={peak_res:.2f} GiB > "
            f"{max_reserved_gib:.2f} GiB!"
        )
    return {
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
    }


# ---------------------------------------------------------------------------
# 5. Atomic Full-State Checkpointing (Zero-Loss SIGTERM / 22:00-08:00 Resume)
# ---------------------------------------------------------------------------


def _snapshot_engram_state(engram: MultiHeadEngramTable) -> Dict[str, Any]:
    """Capture complete Engram state including non-persistent fused _ng_* buffers & Bloom."""
    return {
        "state_dict": {k: v.detach().cpu() for k, v in engram.state_dict().items()},
        "ng_weight_i8": engram._ng_weight_i8.detach().cpu(),
        "ng_row_scale": engram._ng_row_scale.detach().cpu(),
        "ng_ema_sq": engram._ng_ema_sq.detach().cpu(),
        "ng_row_steps": engram._ng_row_steps.detach().cpu(),
        "ng_global_step": engram._ng_global_step.detach().cpu(),
        "use_int4_ste": bool(engram.use_int4_ste),
    }


@torch.no_grad()
def _restore_engram_state(
    engram: MultiHeadEngramTable, state: Dict[str, Any], device: torch.device
) -> None:
    raw_sd = unpack_uint32_from_load(state["state_dict"])
    engram.load_state_dict({k: v.to(device) for k, v in raw_sd.items()})
    # Carbon P1-3 fix: refresh non-persistent canon_lut_i64 from restored persistent canon_lut!
    engram.canon_lut_i64.copy_(engram.canon_lut.to(device=device, dtype=torch.int64))
    engram._ng_weight_i8.copy_(state["ng_weight_i8"].to(device))
    engram._ng_row_scale.copy_(state["ng_row_scale"].to(device))
    engram._ng_ema_sq.copy_(state["ng_ema_sq"].to(device))
    engram._ng_row_steps.copy_(state["ng_row_steps"].to(device))
    engram._ng_global_step.copy_(state["ng_global_step"].to(device))
    engram._bind_ngram_views()
    engram.zero_sparse_grad()
    if bool(state.get("use_int4_ste", False)):
        engram.enable_int4_ste()
    else:
        engram.disable_int4_ste()


def _optimizer_state_dict_safe(
    opt: torch.optim.Optimizer, process_group: Optional[object] = None
) -> Dict[str, Any]:
    if isinstance(opt, ZeroRedundancyOptimizer):
        opt.consolidate_state_dict(to=0)
        if dist.is_initialized() and dist.get_rank(process_group) != 0:
            return {}
        return opt.state_dict()
    return opt.state_dict()


@torch.no_grad()
def _all_reduce_dense_grads(
    params: Sequence[nn.Parameter],
    process_group: Optional[object] = None,
) -> None:
    """Explicit coalesced DDP dense-gradient AVG all_reduce (Carbon P0-1 / Ergo #2).

    Ensures both standard DDP and ZeRO-1 (ZeroRedundancyOptimizer, which does NOT
    all_reduce gradients on its own!) step from exact globally-averaged gradients.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return
    world_size = dist.get_world_size(process_group)
    if world_size <= 1:
        return
    trainable = [p for p in params if p.requires_grad]
    if not trainable:
        return

    # Check globally if any rank produced any gradient for this parameter set
    has_any_local = int(any(p.grad is not None for p in trainable))
    flag = torch.tensor([has_any_local], dtype=torch.int64, device=trainable[0].device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=process_group)
    if int(flag.item()) == 0:
        return

    # Materialize zero grads on ranks where local microbatch didn't touch a param,
    # then average via coalesced FP32 flat buffer per dtype/device.
    flat_parts: List[torch.Tensor] = []
    for p in trainable:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        flat_parts.append(p.grad.detach().float().reshape(-1))
    flat = torch.cat(flat_parts, dim=0)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=process_group)
    flat.div_(float(world_size))

    offset = 0
    for p in trainable:
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].view_as(p.grad).to(p.grad.dtype))
        offset += n


@torch.no_grad()
def _broadcast_tensor_safe(
    t: torch.Tensor, src: int = 0, process_group: Optional[object] = None
) -> None:
    """Broadcast any tensor dtype safely across Gloo/NCCL/RCCL (handles uint32 & bool!)."""
    if t.dtype == torch.uint32:
        dist.broadcast(t.view(torch.int32), src=src, group=process_group)
    elif t.dtype == torch.bool:
        dist.broadcast(t.view(torch.uint8), src=src, group=process_group)
    else:
        dist.broadcast(t, src=src, group=process_group)


@torch.no_grad()
def _broadcast_module_state_ddp(
    module: nn.Module, process_group: Optional[object] = None
) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_world_size(process_group) <= 1:
        return
    for p in module.parameters():
        _broadcast_tensor_safe(p.data, src=0, process_group=process_group)
    for b in module.buffers():
        _broadcast_tensor_safe(b.data, src=0, process_group=process_group)


_UINT32_TENSOR_TAG = "__uint32_tensor__"


def pack_uint32_for_save(obj: Any) -> Any:
    """Recursively encode ``torch.uint32`` tensors as tagged ``torch.int32`` bit-views.

    PyTorch 2.5.x ``torch.save`` cannot serialize raw ``torch.uint32`` storages.
    Reinterpreting via ``.contiguous().view(torch.int32)`` is bit-exact across all
    32-bit unsigned values (including values >= 2^31), zero-copy for all non-uint32
    tensors, and never mutates the caller's payload in place.
    """
    if isinstance(obj, torch.Tensor):
        if obj.dtype == torch.uint32:
            return {
                _UINT32_TENSOR_TAG: True,
                "int32_data": obj.detach().contiguous().view(torch.int32),
            }
        return obj
    if isinstance(obj, OrderedDict):
        out_od: OrderedDict[Any, Any] = OrderedDict(
            (k, pack_uint32_for_save(v)) for k, v in obj.items()
        )
        if hasattr(obj, "_metadata"):
            out_od._metadata = getattr(obj, "_metadata")  # type: ignore[attr-defined]
        return out_od
    if isinstance(obj, dict):
        return {k: pack_uint32_for_save(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [pack_uint32_for_save(v) for v in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(pack_uint32_for_save(v) for v in obj))
        return tuple(pack_uint32_for_save(v) for v in obj)
    return obj


def unpack_uint32_from_load(obj: Any) -> Any:
    """Recursively restore tagged ``__uint32_tensor__`` int32 bit-views back to ``torch.uint32``.

    100% backward-compatible with legacy checkpoints that already contain raw
    ``torch.uint32`` tensors (passes raw tensors through untouched).
    """
    if isinstance(obj, dict):
        if obj.get(_UINT32_TENSOR_TAG) is True and "int32_data" in obj and isinstance(obj["int32_data"], torch.Tensor):
            return obj["int32_data"].contiguous().view(torch.uint32)
        if isinstance(obj, OrderedDict):
            out_od: OrderedDict[Any, Any] = OrderedDict(
                (k, unpack_uint32_from_load(v)) for k, v in obj.items()
            )
            if hasattr(obj, "_metadata"):
                out_od._metadata = getattr(obj, "_metadata")  # type: ignore[attr-defined]
            return out_od
        return {k: unpack_uint32_from_load(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unpack_uint32_from_load(v) for v in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(unpack_uint32_from_load(v) for v in obj))
        return tuple(unpack_uint32_from_load(v) for v in obj)
    return obj


def save_atomic_checkpoint(path: Path | str, payload: Dict[str, Any]) -> Path:
    """Write checkpoint atomically via unique ``.tmp.<pid>`` + ``fsync`` + ``os.replace`` + dir ``fsync``.

    Automatically packs any ``torch.uint32`` tensors via ``pack_uint32_for_save`` so
    checkpoints never emit raw ``torch.uint32`` storages (100% PyTorch 2.5.1 compatible).
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    safe_payload = pack_uint32_for_save(payload)
    with open(tmp, "wb") as f:
        torch.save(safe_payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    # Fsync parent directory entry so rename is durable across sudden crashes.
    dir_fd = os.open(str(dest.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return dest


def load_atomic_checkpoint(path: Path | str, map_location: str = "cpu") -> Dict[str, Any]:
    raw = torch.load(Path(path), map_location=map_location, weights_only=False)
    return unpack_uint32_from_load(raw)


# ---------------------------------------------------------------------------
# 6. Complete Carbon v3.1 TandemWSDTrainer
# ---------------------------------------------------------------------------


@dataclass
class TandemWSDConfig:
    """Configuration for Carbon v3.1 TandemWSDTrainer."""

    schedule: WSDScheduleConfig = field(default_factory=WSDScheduleConfig)
    grad_accum_steps: int = 8
    num_loops: int = 2
    chunk_ce_size: int = 1024
    # Decoupled grad clips (P1-3)
    max_norm_embed: float = 1.0
    max_norm_trunk: float = 1.0
    max_norm_sidecar: float = 1.0
    # Control-token KL invariance anchor & BOS/System token IDs (P0-4, P0-9)
    ctrl_token_start: int = CONTROL_BLOCK_START
    ctrl_token_end: int = TOK_RESERVED_END
    bos_token_id: int = TOK_BOS
    im_start_token_id: int = TOK_IM_START
    im_end_token_id: int = TOK_IM_END
    system_token_id: int = TOK_SYSTEM
    ctrl_kl_top_k: int = 64
    ctrl_kl_weight: float = 0.1
    # Tier-2 Engram turn-scoped e_null override (P1-2)
    e_null_override_prob: float = 0.15
    # Sidecar attachment / live CAST thresholds (global tokens)
    sidecar_attach_tokens: int = 0
    cast_warmup_tokens: int = 0
    live_cast_tokens: int = 0
    # Gate E3-v3 Fix 1: Bounded live_cast ratio (<= 25%) & 80th-percentile tau_p calibration
    live_cast_ratio: float = 0.25
    cast_tau_quantile: float = 0.80
    # Gate E3-v3 Fix 2: Active-microbatch sidecar grad normalization (1 / n_sc_micro)
    normalize_sidecar_grad_by_active_microbatches: bool = True
    # Aux-loss-free load balance gamma & Engram RMSProp beta2
    lb_gamma: float = 1e-3
    engram_beta2: float = 0.999
    engram_grad_clip: float = 1.0
    # ZeRO-1 & gfx1201 VRAM guard (P0-1)
    use_zero1: bool = False
    max_reserved_gib: float = 30.2
    # Universal Core sidecar attach fraction (P0-4)
    universal_sidecar_attach_prob: float = 0.20
    # Determinism seed
    seed: int = 2026


class TandemWSDTrainer:
    """End-to-end Carbon v3.1 Tandem WSD Training Engine with Zero-Loss SIGTERM Stop/Resume."""

    def __init__(
        self,
        *,
        trunk: Core0LoopedTrunk,
        tier1_engram: Optional[MultiHeadEngramTable],
        starter_sidecars: Dict[str, BusV31SidecarWrapper],
        starter_engrams: Dict[str, MultiHeadEngramTable],
        config: TandemWSDConfig,
        initial_mixture: Dict[str, float],
        device: torch.device,
        ephemeral_slots: Sequence[BusV31SidecarWrapper] = (),
        ephemeral_engrams: Sequence[MultiHeadEngramTable] = (),
        ephemeral_scheduler: Optional[StaggeredEphemeralScheduler] = None,
        cast_router: Optional[CausalTurnCastRouter] = None,
        dispatcher: Optional[StaticMultiPackBusDispatcher] = None,
        starter_pillar_to_sidecar: Optional[Dict[str, str]] = None,
        use_amp_bf16: bool = False,
        process_group: Optional[object] = None,
    ) -> None:
        self.trunk = trunk.to(device)
        self.tier1_engram = tier1_engram.to(device) if tier1_engram is not None else None
        self.starter_sidecars = {k: v.to(device) for k, v in starter_sidecars.items()}
        self.starter_engrams = {k: v.to(device) for k, v in starter_engrams.items()}
        self.ephemeral_slots = [s.to(device) for s in ephemeral_slots]
        self.ephemeral_engrams = [e.to(device) for e in ephemeral_engrams]
        self.ephemeral_scheduler = ephemeral_scheduler
        self.cast_router = cast_router.to(device) if cast_router is not None else None
        self.dispatcher = dispatcher
        self.config = config
        self.device = device
        self.use_amp_bf16 = bool(use_amp_bf16) and (device.type == "cuda")
        self.process_group = process_group
        self.sync_ddp = bool(
            dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1
        )
        self.rank = dist.get_rank(process_group) if self.sync_ddp else 0
        self.world_size = dist.get_world_size(process_group) if self.sync_ddp else 1

        # Unified registry of all sidecars & Tier-2 Engrams
        self.all_sidecars: Dict[str, BusV31SidecarWrapper] = dict(self.starter_sidecars)
        self.all_tier2_engrams: Dict[str, MultiHeadEngramTable] = dict(self.starter_engrams)
        for idx, slot in enumerate(self.ephemeral_slots):
            self.all_sidecars[slot.name] = slot
            if idx < len(self.ephemeral_engrams):
                self.all_tier2_engrams[slot.name] = self.ephemeral_engrams[idx]

        # Carbon P0-1 fix: synchronize all initial parameters & buffers from rank 0 under DDP!
        if self.sync_ddp:
            _broadcast_module_state_ddp(self.trunk, process_group)
            if self.tier1_engram is not None:
                _broadcast_module_state_ddp(self.tier1_engram, process_group)
                self.tier1_engram._bind_ngram_views()
            for sc in self.all_sidecars.values():
                _broadcast_module_state_ddp(sc, process_group)
                sc.set_active_steps(int(sc.active_steps.item()))
            for eng in self.all_tier2_engrams.values():
                _broadcast_module_state_ddp(eng, process_group)
                eng._bind_ngram_views()
            if self.cast_router is not None:
                self.cast_router.broadcast_ddp(process_group)

        # Schedulers & planners
        self.wsd_scheduler = WSDScheduler(config.schedule)
        self.mixture_scheduler = MixtureRampScheduler(initial_mixture)
        self.microbatch_planner = StratifiedMicroBatchPlanner(
            grad_accum_steps=config.grad_accum_steps,
            starter_pillar_to_sidecar=(
                {k: k for k in self.starter_sidecars}
                if starter_pillar_to_sidecar is None
                else starter_pillar_to_sidecar
            ),
            ephemeral_sidecar_names=[s.name for s in self.ephemeral_slots],
            universal_sidecar_attach_prob=config.universal_sidecar_attach_prob,
            e_null_override_prob=config.e_null_override_prob,
            live_cast_ratio=config.live_cast_ratio,
        )

        # Optimizers: trunk AdamW (or ZeRO-1) + dedicated per-sidecar AdamW (P0-1, P0-3, P1-3)
        betas = (config.schedule.beta1, config.schedule.beta2)
        trunk_groups = build_decay_param_groups(
            list(self.trunk.parameters()), config.schedule.weight_decay
        )
        self.trunk_optimizer: Optional[torch.optim.Optimizer] = (
            build_wsd_optimizer(
                trunk_groups,
                lr=config.schedule.trunk_lr,
                betas=betas,
                eps=config.schedule.eps,
                use_zero1=config.use_zero1,
                process_group=process_group,
            )
            if trunk_groups
            else None
        )
        self.sidecar_optimizers: Dict[str, torch.optim.Optimizer] = {}
        base_sc_lr = config.schedule.trunk_lr * config.schedule.sidecar_lr_mult
        for name, wrapper in self.all_sidecars.items():
            sc_groups = build_decay_param_groups(
                list(wrapper.parameters()), config.schedule.weight_decay
            )
            self.sidecar_optimizers[name] = build_wsd_optimizer(
                sc_groups,
                lr=base_sc_lr,
                betas=betas,
                eps=config.schedule.eps,
                use_zero1=config.use_zero1,
                process_group=process_group,
            )

        # Carbon P0-2 fix: split RNG into rank-identical plan_rng (micro-batch planner)
        # and rank-local perturb_rng (turn jitter, e_null, profile dropout)!
        self.plan_rng = torch.Generator(device="cpu")
        self.plan_rng.manual_seed(int(config.seed))
        self.perturb_rng = torch.Generator(device="cpu")
        self.perturb_rng.manual_seed(int(config.seed) + self.rank)
        self.rng = self.perturb_rng  # backward-compatible alias

        # Persistent progress & signal state; reconcile QAT flag from actual attached modules!
        self.global_step: int = 0
        self.total_tokens: int = 0
        self.dataloader_cursor: Dict[str, int] = {}
        # Gate E3-v3 Fix 1/2 telemetry: cumulative per-sidecar active tokens & CAST abstention
        self.cumulative_sidecar_tokens: Dict[str, int] = {name: 0 for name in self.all_sidecars}
        self.cast_live_non_bos_tokens: int = 0
        self.cast_live_abstain_tokens: int = 0
        self.cast_live_microbatches: int = 0
        self._window_cast_non_bos_tokens: int = 0
        self._window_cast_abstain_tokens: int = 0
        self.qat_active: bool = bool(
            (self.tier1_engram is not None and self.tier1_engram.use_int4_ste)
            or any(sc.sidecar.config.qat_enabled for sc in self.all_sidecars.values())
        )
        self.stop_requested: bool = False
        self.stop_reason: str = ""
        self._prev_sigterm: Any = None
        self._prev_sigint: Any = None

    def install_signal_handlers(self) -> None:
        """Install clean SIGTERM / SIGINT handlers triggering zero-loss atomic checkpoint."""
        def _handler(signum: int, _frame: Any) -> None:
            self.stop_requested = True
            self.stop_reason = signal.Signals(signum).name

        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)

    def restore_signal_handlers(self) -> None:
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._prev_sigterm = None
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
            self._prev_sigint = None

    def _set_qat_state(self, enabled: bool, cur_lr: float) -> None:
        if enabled and not self.qat_active:
            assert_qat_lr_safe(
                cur_lr,
                self.config.schedule.trunk_lr,
                max_fraction=self.config.schedule.qat_max_lr_fraction,
            )
            if self.tier1_engram is not None:
                self.tier1_engram.enable_int4_ste()
            for eng in self.all_tier2_engrams.values():
                eng.enable_int4_ste()
            for sc in self.all_sidecars.values():
                sc.enable_qat_ste(group_size=self.config.schedule.qat_group_size)
            self.qat_active = True
        elif not enabled and self.qat_active:
            if self.tier1_engram is not None:
                self.tier1_engram.disable_int4_ste()
            for eng in self.all_tier2_engrams.values():
                eng.disable_int4_ste()
            for sc in self.all_sidecars.values():
                sc.disable_qat_ste()
            self.qat_active = False

    def train_step(
        self,
        batch_provider: Callable[[str, Dict[str, int]], Dict[str, torch.Tensor]],
        *,
        freeze_trunk: bool = False,
        only_sidecar_name: Optional[str] = None,
        forced_pillars: Optional[Sequence[str]] = None,
        preserve_tier1_qat: bool = False,
    ) -> Dict[str, Any]:
        """Execute one complete Carbon v3.1 stratified 50/50 optimizer step.

        ``batch_provider(pillar, cursor_dict)`` must return a dict with:
          - ``token_ids``: ``[B, S]`` int64
          - ``targets``: ``[B, S]`` int64
          - optional ``turn_ids``: ``[B, S]`` int64 (defaults to all 0)
          - optional ``is_user_prompt``: ``[B, S]`` bool (defaults to first half of seq)
          - optional ``bos_or_sys_mask``: ``[B, S]`` bool (auto-detected from token_ids if omitted)
          - optional ``pack_label``: ``int`` (for CAST EMA updates)
        """
        next_step = self.global_step + 1
        cur_trunk_lr, phase, want_qat = self.wsd_scheduler.lr_for_step(next_step)
        if preserve_tier1_qat:
            saved_t1_qat = self.tier1_engram.use_int4_ste if self.tier1_engram is not None else False
            self._set_qat_state(want_qat, cur_trunk_lr)
            if self.tier1_engram is not None:
                if saved_t1_qat:
                    self.tier1_engram.enable_int4_ste()
                else:
                    self.tier1_engram.disable_int4_ste()
        else:
            self._set_qat_state(want_qat, cur_trunk_lr)

        if not freeze_trunk and self.trunk_optimizer is not None:
            for pg in self.trunk_optimizer.param_groups:
                pg["lr"] = cur_trunk_lr

        # Zero grads across trunk, all sidecars, and all Engrams
        if not freeze_trunk and self.trunk_optimizer is not None:
            self.trunk_optimizer.zero_grad(set_to_none=True)
        for opt in self.sidecar_optimizers.values():
            opt.zero_grad(set_to_none=True)
        for sc in self.all_sidecars.values():
            sc.reset_step_token_tracking()
        if self.tier1_engram is not None:
            self.tier1_engram.zero_sparse_grad()
        for eng in self.all_tier2_engrams.values():
            eng.zero_sparse_grad()

        mix_weights = self.mixture_scheduler.weights_at_step(next_step)

        if only_sidecar_name is not None:
            # Post-hoc frozen-trunk single-sidecar training (e.g. Gate E3-v3 Arm A or Stranger Pack)
            plans = [
                StratifiedMicroBatchPlan(
                    micro_idx=i,
                    pillar=only_sidecar_name,
                    mode="sidecar_active",
                    sidecar_name=only_sidecar_name,
                    is_universal_core=False,
                    apply_ctrl_kl_anchor=False,
                    e_null_override_prob=self.config.e_null_override_prob,
                )
                for i in range(self.config.grad_accum_steps)
            ]
        else:
            sidecars_on = (
                len(self.all_sidecars) > 0
                and self.total_tokens >= self.config.sidecar_attach_tokens
            )
            live_cast_on = (
                sidecars_on
                and self.cast_router is not None
                and self.dispatcher is not None
                and self.config.live_cast_tokens > 0
                and self.total_tokens >= self.config.live_cast_tokens
            )
            plans = self.microbatch_planner.plan_step(
                mix_weights,
                step=next_step,
                sidecars_enabled=sidecars_on,
                live_cast_enabled=live_cast_on,
                generator=self.plan_rng,
                forced_pillars=forced_pillars,
            )

        accum_denom = float(len(plans))
        ce_loss_total = 0.0
        kl_loss_total = 0.0
        step_tokens = 0
        standalone_count = 0
        sidecar_count = 0
        ctrl_kl_tokens = 0
        touched_tier2: set[str] = set()
        sidecar_active_microbatches: Dict[str, int] = {name: 0 for name in self.all_sidecars}
        step_cast_non_bos = 0
        step_cast_abstain = 0
        starter_names = list(self.starter_sidecars.keys())
        cast_warm_on = (
            self.cast_router is not None
            and self.total_tokens >= self.config.cast_warmup_tokens
        )

        for plan in plans:
            # Carbon P0-6 fix: resolve ephemeral slot's active mini-domain directly from scheduler!
            fetch_pillar = plan.pillar
            if plan.pillar == "ephemeral" and self.ephemeral_scheduler is not None:
                if plan.sidecar_name is not None:
                    slot_dom = self.ephemeral_scheduler.domain_for_slot_name(plan.sidecar_name)
                    if slot_dom is not None:
                        fetch_pillar = slot_dom
                else:
                    pool = self.ephemeral_scheduler.domain_pool
                    fetch_pillar = pool[(next_step + plan.micro_idx) % len(pool)]

            batch = batch_provider(fetch_pillar, self.dataloader_cursor)
            token_ids = batch["token_ids"].to(self.device)
            targets = batch["targets"].to(self.device)
            bsz, seq_len = token_ids.shape
            step_tokens += int(bsz * seq_len)

            turn_ids = batch.get("turn_ids")
            if turn_ids is None:
                turn_ids = torch.zeros((bsz, seq_len), dtype=torch.int64, device=self.device)
            else:
                turn_ids = turn_ids.to(self.device)

            is_user_prompt = batch.get("is_user_prompt")
            if is_user_prompt is None:
                is_user_prompt = torch.zeros((bsz, seq_len), dtype=torch.bool, device=self.device)
                is_user_prompt[:, : max(1, seq_len // 2)] = True
            else:
                is_user_prompt = is_user_prompt.to(self.device)

            bos_mask = batch.get("bos_or_sys_mask")
            if bos_mask is None:
                bos_mask = build_bos_and_system_header_mask(
                    token_ids,
                    bos_id=self.config.bos_token_id,
                    im_start_id=self.config.im_start_token_id,
                    im_end_id=self.config.im_end_token_id,
                    system_id=self.config.system_token_id,
                )
            else:
                bos_mask = bos_mask.to(self.device)

            e_t1 = (
                self.tier1_engram(token_ids, update_bloom=False, validate_bounds=False)
                if self.tier1_engram is not None
                else None
            )

            if plan.mode == "standalone":
                standalone_count += 1
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_bf16
                ):
                    u_out, h0 = self.trunk.forward_hidden(
                        token_ids,
                        num_loops=self.config.num_loops,
                        sidecar=None,
                        e_tier1=e_t1,
                    )
                    ce = chunked_factorized_ce_loss(
                        u_out,
                        self.trunk.embed_tokens.weight,
                        targets,
                        chunk_size=self.config.chunk_ce_size,
                    )
                if not bool(torch.isfinite(ce.detach()).all()):
                    raise FloatingPointError(f"Non-finite standalone CE loss at step {next_step}: {ce.item()}")
                (ce / accum_denom).backward()
                ce_loss_total += float(ce.detach().float().item()) / accum_denom

                if cast_warm_on and self.cast_router is not None:
                    if plan.is_universal_core:
                        raw_mean, raw_counts, _, _ = self.cast_router.pool_user_turns_raw(
                            h0, turn_ids, is_user_prompt, bos_or_sys_mask=bos_mask
                        )
                        self.cast_router.update_mu_dev_ema(
                            raw_mean,
                            valid_mask=(raw_counts > 0),
                            sync_ddp=self.sync_ddp,
                            process_group=self.process_group,
                        )
                    h_hat, counts, _, _ = self.cast_router.pool_user_turns_causal(
                        h0, turn_ids, is_user_prompt, bos_or_sys_mask=bos_mask
                    )
                    if plan.pillar in starter_names:
                        p_idx = starter_names.index(plan.pillar)
                        labels = torch.full((h_hat.shape[0],), p_idx, dtype=torch.int64, device=self.device)
                        self.cast_router.update_prototypes_ema(
                            h_hat,
                            labels,
                            valid_turn_mask=(counts > 0),
                            sync_ddp=self.sync_ddp,
                            process_group=self.process_group,
                        )
                    elif plan.is_universal_core:
                        self.cast_router.record_universal_anchors(
                            h_hat,
                            valid_turn_mask=(counts > 0),
                            auto_calibrate=True,
                            quantile=self.config.cast_tau_quantile,
                            sync_ddp=self.sync_ddp,
                            process_group=self.process_group,
                        )

            elif plan.mode == "cast_live" and self.dispatcher is not None and self.cast_router is not None:
                sidecar_count += 1
                self.cast_live_microbatches += 1
                # Ergo #10 fix: sample ONE turn-scoped e_null mask shared across ALL packs in this microbatch!
                shared_kb_mask = sample_turn_scoped_e_null_mask(
                    turn_ids,
                    prob=plan.e_null_override_prob,
                    training=True,
                    generator=self.perturb_rng,
                )
                cast_jitter = sample_turn_coherent_jitter(
                    turn_ids, training=self.trunk.training, generator=self.perturb_rng
                )
                starter_engram_list = [self.starter_engrams.get(s_name) for s_name in starter_names]
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_bf16
                ):
                    # Carbon P0-7 / Ergo #9 fix: forward_trunk_with_cast_bus looks up Tier-2 Engrams
                    # AFTER pack_weights using valid_mask=(w > 0) & (~bos_mask) so Bloom never pollutes!
                    u_out, h0, pack_weights = forward_trunk_with_cast_bus(
                        self.trunk,
                        token_ids,
                        num_loops=self.config.num_loops,
                        e_tier1=e_t1,
                        cast_router=self.cast_router,
                        dispatcher=self.dispatcher,
                        engram_t2_tables=starter_engram_list,
                        kb_ref_active=shared_kb_mask,
                        update_t2_bloom=True,
                        record_t2_bloom_for_ddp=self.sync_ddp,
                        turn_ids=turn_ids,
                        is_user_prompt=is_user_prompt,
                        bos_or_sys_mask=bos_mask,
                        turn_jitter=cast_jitter,
                    )
                    ce = chunked_factorized_ce_loss(
                        u_out,
                        self.trunk.embed_tokens.weight,
                        targets,
                        chunk_size=self.config.chunk_ce_size,
                    )
                if not bool(torch.isfinite(ce.detach()).all()):
                    raise FloatingPointError(f"Non-finite cast_live CE loss at step {next_step}: {ce.item()}")
                (ce / accum_denom).backward()
                ce_loss_total += float(ce.detach().float().item()) / accum_denom
                if pack_weights is not None:
                    non_bos_m = ~bos_mask
                    n_non_bos = int(non_bos_m.sum().item())
                    n_abstain = int(((pack_weights.sum(dim=-1) <= 0.0) & non_bos_m).sum().item())
                    step_cast_non_bos += n_non_bos
                    step_cast_abstain += n_abstain
                    for p_idx, s_name in enumerate(starter_names):
                        if bool((pack_weights[:, :, p_idx] > 0.0).any().item()):
                            sidecar_active_microbatches[s_name] = sidecar_active_microbatches.get(s_name, 0) + 1
                            if s_name in self.starter_engrams:
                                touched_tier2.add(s_name)

            else:
                # Standard single sidecar-active micro-batch (Starter, Ephemeral, or 20% Universal Core KL!)
                sidecar_count += 1
                assert plan.sidecar_name is not None
                sidecar_active_microbatches[plan.sidecar_name] = (
                    sidecar_active_microbatches.get(plan.sidecar_name, 0) + 1
                )
                wrapper = self.all_sidecars[plan.sidecar_name]
                eng_t2 = self.all_tier2_engrams.get(plan.sidecar_name)

                e_pack = None
                if eng_t2 is not None:
                    kb_mask = sample_turn_scoped_e_null_mask(
                        turn_ids,
                        prob=plan.e_null_override_prob,
                        training=True,
                        generator=self.perturb_rng,
                    )
                    e_pack = eng_t2(
                        token_ids,
                        valid_mask=(~bos_mask),
                        update_bloom=True,
                        record_bloom_for_ddp=self.sync_ddp,
                        kb_ref_active=kb_mask,
                        validate_bounds=False,
                    )
                    touched_tier2.add(plan.sidecar_name)

                wrapper.set_forward_context(
                    bos_or_sys_mask=bos_mask,
                    turn_ids=turn_ids,
                    generator=self.perturb_rng,
                )

                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_bf16
                ):
                    u_out, h0 = self.trunk.forward_hidden(
                        token_ids,
                        num_loops=self.config.num_loops,
                        sidecar=wrapper,
                        e_tier1=e_t1,
                        e_pack=e_pack,
                    )
                    ce = chunked_factorized_ce_loss(
                        u_out,
                        self.trunk.embed_tokens.weight,
                        targets,
                        chunk_size=self.config.chunk_ce_size,
                    )
                    loss = ce
                    # Carbon P2-2 fix: skip redundant 12-layer standalone forward when 0 control tokens!
                    has_ctrl_toks = plan.apply_ctrl_kl_anchor and bool(
                        (
                            (targets >= self.config.ctrl_token_start)
                            & (targets <= self.config.ctrl_token_end)
                        )
                        .any()
                        .item()
                    )
                    if has_ctrl_toks:
                        with torch.no_grad():
                            u_standalone, _ = self.trunk.forward_hidden(
                                token_ids,
                                num_loops=self.config.num_loops,
                                sidecar=None,
                                e_tier1=e_t1.detach() if e_t1 is not None else None,
                            )
                        kl_loss, n_ctrl = compute_control_token_kl_anchor(
                            u_out,
                            u_standalone,
                            self.trunk.embed_tokens.weight,
                            targets,
                            ctrl_token_start=self.config.ctrl_token_start,
                            ctrl_token_end=self.config.ctrl_token_end,
                            top_k=self.config.ctrl_kl_top_k,
                            kl_weight=self.config.ctrl_kl_weight,
                        )
                        ctrl_kl_tokens += n_ctrl
                        kl_loss_total += float(kl_loss.detach().float().item()) / accum_denom
                        loss = loss + kl_loss

                if not bool(torch.isfinite(loss.detach()).all()):
                    raise FloatingPointError(f"Non-finite sidecar loss at step {next_step}: {loss.item()}")
                (loss / accum_denom).backward()
                wrapper.clear_forward_context()
                ce_loss_total += float(ce.detach().float().item()) / accum_denom

                if cast_warm_on and self.cast_router is not None:
                    if plan.is_universal_core:
                        raw_mean, raw_counts, _, _ = self.cast_router.pool_user_turns_raw(
                            h0, turn_ids, is_user_prompt, bos_or_sys_mask=bos_mask
                        )
                        self.cast_router.update_mu_dev_ema(
                            raw_mean,
                            valid_mask=(raw_counts > 0),
                            sync_ddp=self.sync_ddp,
                            process_group=self.process_group,
                        )
                    h_hat, counts, _, _ = self.cast_router.pool_user_turns_causal(
                        h0, turn_ids, is_user_prompt, bos_or_sys_mask=bos_mask
                    )
                    if plan.pillar in starter_names:
                        p_idx = starter_names.index(plan.pillar)
                        labels = torch.full((h_hat.shape[0],), p_idx, dtype=torch.int64, device=self.device)
                        self.cast_router.update_prototypes_ema(
                            h_hat,
                            labels,
                            valid_turn_mask=(counts > 0),
                            sync_ddp=self.sync_ddp,
                            process_group=self.process_group,
                        )
                    elif plan.is_universal_core:
                        self.cast_router.record_universal_anchors(
                            h_hat,
                            valid_turn_mask=(counts > 0),
                            auto_calibrate=True,
                            quantile=self.config.cast_tau_quantile,
                            sync_ddp=self.sync_ddp,
                            process_group=self.process_group,
                        )

        # Carbon P0-1 / Ergo #2 fix: explicit dense gradient all_reduce across DDP ranks
        # BEFORE active-microbatch normalization, decoupled clipping & stepping!
        if self.sync_ddp:
            if not freeze_trunk:
                _all_reduce_dense_grads(list(self.trunk.parameters()), self.process_group)
            for wrapper in self.all_sidecars.values():
                _all_reduce_dense_grads(list(wrapper.parameters()), self.process_group)

        # Gate E3-v3 Fix 2: Normalize each sidecar's accumulated gradient strictly by
        # 1 / global_active_microbatches_for_that_sidecar (eliminating GA x dilution!).
        if self.config.normalize_sidecar_grad_by_active_microbatches and self.all_sidecars:
            sc_names = list(self.all_sidecars.keys())
            if self.sync_ddp:
                cnt_t = torch.tensor(
                    [int(sidecar_active_microbatches.get(n, 0)) for n in sc_names],
                    dtype=torch.int64,
                    device=self.device,
                )
                dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM, group=self.process_group)
                global_sc_micro = dict(zip(sc_names, cnt_t.tolist()))
            else:
                global_sc_micro = {n: int(sidecar_active_microbatches.get(n, 0)) for n in sc_names}
            global_accum_denom = float(self.world_size) * accum_denom
            with torch.no_grad():
                for name, wrapper in self.all_sidecars.items():
                    n_act = global_sc_micro.get(name, 0)
                    if n_act > 0:
                        scale = global_accum_denom / float(n_act)
                        if abs(scale - 1.0) > 1e-12:
                            for p in wrapper.parameters():
                                if p.requires_grad and p.grad is not None:
                                    p.grad.mul_(scale)

        # P1-3: Decoupled L2 gradient norm clipping + Ergo #20 immediate NaN/Inf abort!
        grad_norms = decoupled_clip_grad_norms(
            self.trunk,
            self.all_sidecars,
            max_norm_embed=self.config.max_norm_embed,
            max_norm_trunk=self.config.max_norm_trunk,
            max_norm_sidecar=self.config.max_norm_sidecar,
        )
        for gn_key, gn_val in grad_norms.items():
            if not math.isfinite(gn_val):
                raise FloatingPointError(
                    f"Non-finite gradient norm on {gn_key} at step {next_step}: {gn_val}"
                )

        # Step trunk optimizer
        if not freeze_trunk and self.trunk_optimizer is not None:
            self.trunk_optimizer.step()

        # Step Tier-1 Engram (Arm F1)
        engram_lr_scale = cur_trunk_lr / self.config.schedule.trunk_lr
        cur_engram_lr = self.config.schedule.engram_lr * engram_lr_scale
        if self.tier1_engram is not None and not freeze_trunk:
            self.tier1_engram.step_ema_rmsprop(
                lr=cur_engram_lr,
                beta2=self.config.engram_beta2,
                grad_clip_norm=self.config.engram_grad_clip,
                sync_ddp=self.sync_ddp,
                process_group=self.process_group,
            )

        # Carbon P0-2 fix: synchronize touched_tier2 set across DDP ranks so all ranks enter
        # sync_bloom_ddp() & step_ema_rmsprop(sync_ddp=True) in identical collective order!
        tier2_names = list(self.all_tier2_engrams.keys())
        if self.sync_ddp and tier2_names:
            t_vec = torch.tensor(
                [1 if n in touched_tier2 else 0 for n in tier2_names],
                dtype=torch.int64,
                device=self.device,
            )
            dist.all_reduce(t_vec, op=dist.ReduceOp.MAX, group=self.process_group)
            global_touched_tier2 = {
                n for n, flag in zip(tier2_names, t_vec.tolist()) if flag > 0
            }
        else:
            global_touched_tier2 = touched_tier2

        # Step each active sidecar's dedicated AdamW (P0-3: active-only, 500-step warmup, 0-token freeze)
        base_sc_lr = cur_trunk_lr * self.config.schedule.sidecar_lr_mult
        sidecar_step_info: Dict[str, Any] = {}
        step_sidecar_active_tokens: Dict[str, int] = {}
        for name, wrapper in self.all_sidecars.items():
            info_s = step_sidecar_adamw_skip_idle_experts(
                wrapper,
                self.sidecar_optimizers[name],
                base_sidecar_lr=base_sc_lr,
                lb_gamma=self.config.lb_gamma,
                sync_ddp=self.sync_ddp,
                process_group=self.process_group,
            )
            sidecar_step_info[name] = info_s
            proc_toks = int(info_s.get("processed_tokens", 0))
            step_sidecar_active_tokens[name] = proc_toks
            self.cumulative_sidecar_tokens[name] = self.cumulative_sidecar_tokens.get(name, 0) + proc_toks
            if name in global_touched_tier2 and name in self.all_tier2_engrams:
                eng_t2 = self.all_tier2_engrams[name]
                if self.sync_ddp:
                    eng_t2.sync_bloom_ddp(process_group=self.process_group)
                eng_t2.step_ema_rmsprop(
                    lr=cur_engram_lr,
                    beta2=self.config.engram_beta2,
                    grad_clip_norm=self.config.engram_grad_clip,
                    sync_ddp=self.sync_ddp,
                    process_group=self.process_group,
                )

        # Carbon P0-1 fix: all_reduce(SUM) step_tokens & CAST telemetry across DDP ranks!
        if self.sync_ddp:
            tok_t = torch.tensor(
                [step_tokens, step_cast_non_bos, step_cast_abstain],
                dtype=torch.int64,
                device=self.device,
            )
            dist.all_reduce(tok_t, op=dist.ReduceOp.SUM, group=self.process_group)
            global_step_tokens = int(tok_t[0].item())
            global_cast_non_bos = int(tok_t[1].item())
            global_cast_abstain = int(tok_t[2].item())
        else:
            global_step_tokens = step_tokens
            global_cast_non_bos = step_cast_non_bos
            global_cast_abstain = step_cast_abstain

        self.cast_live_non_bos_tokens += global_cast_non_bos
        self.cast_live_abstain_tokens += global_cast_abstain
        self._window_cast_non_bos_tokens += global_cast_non_bos
        self._window_cast_abstain_tokens += global_cast_abstain

        # Advance counters & staggered ephemeral lifecycles (P0-5 + Gate E3-v3 Fix 2!)
        self.global_step = next_step
        self.total_tokens += global_step_tokens
        ephemeral_resets: List[Tuple[int, str]] = []
        if self.ephemeral_scheduler is not None and only_sidecar_name is None:
            eph_opts = [self.sidecar_optimizers[s.name] for s in self.ephemeral_slots]
            eph_engs = [self.all_tier2_engrams.get(s.name) for s in self.ephemeral_slots]
            if self.ephemeral_scheduler.use_active_tokens:
                ephemeral_resets = self.ephemeral_scheduler.advance_active_slot_tokens(
                    step_sidecar_active_tokens,
                    slot_optimizers=eph_opts,
                    slot_engrams=eph_engs,
                    sync_ddp=self.sync_ddp,
                    process_group=self.process_group,
                )
            else:
                ephemeral_resets = self.ephemeral_scheduler.advance_global_tokens(
                    global_step_tokens,
                    slot_optimizers=eph_opts,
                    slot_engrams=eph_engs,
                    sync_ddp=self.sync_ddp,
                    process_group=self.process_group,
                )

        mem_stats = check_rocm_gfx1201_memory_guard(
            self.device, max_reserved_gib=self.config.max_reserved_gib
        )

        cum_cast_abstain_rate = (
            float(self.cast_live_abstain_tokens) / float(self.cast_live_non_bos_tokens)
            if self.cast_live_non_bos_tokens > 0
            else 0.0
        )

        return {
            "step": self.global_step,
            "total_tokens": self.total_tokens,
            "phase": phase,
            "trunk_lr": cur_trunk_lr,
            "qat_active": self.qat_active,
            "ce_loss": ce_loss_total,
            "kl_loss": kl_loss_total,
            "ctrl_kl_tokens": ctrl_kl_tokens,
            "standalone_microbatches": standalone_count,
            "sidecar_microbatches": sidecar_count,
            "grad_norms": grad_norms,
            "sidecar_step_info": sidecar_step_info,
            "cumulative_sidecar_tokens": dict(self.cumulative_sidecar_tokens),
            "cast_abstain_rate": cum_cast_abstain_rate,
            "ephemeral_resets": ephemeral_resets,
            "mem_stats": mem_stats,
        }

    def build_checkpoint_payload(self) -> Dict[str, Any]:
        """Serialize complete bit-exact training state (multi-rank ZeRO-1 & per-rank RNG safe!)."""
        local_rank_state = {
            "dataloader_cursor": dict(self.dataloader_cursor),
            "perturb_rng_state": self.perturb_rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(device=self.device)
                if (self.device.type == "cuda" and torch.cuda.is_available())
                else None
            ),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }
        if self.sync_ddp:
            per_rank_states: List[Optional[Dict[str, Any]]] = [None for _ in range(self.world_size)]
            dist.all_gather_object(per_rank_states, local_rank_state, group=self.process_group)
        else:
            per_rank_states = [local_rank_state]

        # All ranks MUST call _optimizer_state_dict_safe so ZeRO-1 consolidation succeeds!
        trunk_opt_sd = (
            _optimizer_state_dict_safe(self.trunk_optimizer, self.process_group)
            if self.trunk_optimizer is not None
            else None
        )
        sidecar_opt_sds = {
            name: _optimizer_state_dict_safe(opt, self.process_group)
            for name, opt in self.sidecar_optimizers.items()
        }

        payload: Dict[str, Any] = {
            "global_step": self.global_step,
            "total_tokens": self.total_tokens,
            "qat_active": self.qat_active,
            "world_size": self.world_size,
            "cumulative_sidecar_tokens": dict(self.cumulative_sidecar_tokens),
            "cast_live_non_bos_tokens": self.cast_live_non_bos_tokens,
            "cast_live_abstain_tokens": self.cast_live_abstain_tokens,
            "cast_live_microbatches": self.cast_live_microbatches,
            "dataloader_cursor": dict(self.dataloader_cursor),
            "per_rank_states": per_rank_states,
            "trunk_state_dict": {k: v.detach().cpu() for k, v in self.trunk.state_dict().items()},
            "trunk_optimizer_state_dict": trunk_opt_sd,
            "tier1_engram": (
                _snapshot_engram_state(self.tier1_engram) if self.tier1_engram is not None else None
            ),
            "sidecars": {
                name: {k: v.detach().cpu() for k, v in sc.state_dict().items()}
                for name, sc in self.all_sidecars.items()
            },
            "sidecar_optimizers": sidecar_opt_sds,
            "tier2_engrams": {
                name: _snapshot_engram_state(eng)
                for name, eng in self.all_tier2_engrams.items()
            },
            "ephemeral_scheduler": (
                self.ephemeral_scheduler.state_dict()
                if self.ephemeral_scheduler is not None
                else None
            ),
            "cast_router": (
                {k: v.detach().cpu() for k, v in self.cast_router.state_dict().items()}
                if self.cast_router is not None
                else None
            ),
            "wsd_scheduler": self.wsd_scheduler.state_dict(),
            "mixture_scheduler": self.mixture_scheduler.state_dict(),
            "plan_rng_state": self.plan_rng.get_state(),
            "rng_generator_state": self.perturb_rng.get_state(),
            "torch_rng_state": local_rank_state["torch_rng_state"],
            "cuda_rng_state": local_rank_state["cuda_rng_state"],
            "numpy_rng_state": local_rank_state["numpy_rng_state"],
            "python_rng_state": local_rank_state["python_rng_state"],
        }
        return payload

    def save_checkpoint(self, path: Path | str) -> Path:
        """Multi-rank safe atomic save: all ranks consolidate ZeRO-1, ONLY rank 0 writes, then barrier!"""
        payload = self.build_checkpoint_payload()
        dest = Path(path)
        if not self.sync_ddp or self.rank == 0:
            save_atomic_checkpoint(dest, payload)
        if self.sync_ddp:
            dist.barrier(group=self.process_group)
        return dest

    def load_checkpoint(self, path: Path | str) -> None:
        """Restore complete training state for bit-exact step-for-step resume parity."""
        ck = load_atomic_checkpoint(path, map_location="cpu")
        self.global_step = int(ck["global_step"])
        self.total_tokens = int(ck["total_tokens"])
        saved_sc_toks = ck.get("cumulative_sidecar_tokens")
        if isinstance(saved_sc_toks, dict):
            for name in self.all_sidecars:
                self.cumulative_sidecar_tokens[name] = int(saved_sc_toks.get(name, 0))
        self.cast_live_non_bos_tokens = int(ck.get("cast_live_non_bos_tokens", 0))
        self.cast_live_abstain_tokens = int(ck.get("cast_live_abstain_tokens", 0))
        self.cast_live_microbatches = int(ck.get("cast_live_microbatches", 0))
        self._window_cast_non_bos_tokens = 0
        self._window_cast_abstain_tokens = 0

        per_rank = ck.get("per_rank_states")
        if isinstance(per_rank, list) and len(per_rank) > self.rank and per_rank[self.rank] is not None:
            r_state = per_rank[self.rank]
        else:
            r_state = ck
        self.dataloader_cursor = {str(k): int(v) for k, v in r_state["dataloader_cursor"].items()}

        self.trunk.load_state_dict({k: v.to(self.device) for k, v in ck["trunk_state_dict"].items()})
        if self.trunk_optimizer is not None and ck.get("trunk_optimizer_state_dict"):
            self.trunk_optimizer.load_state_dict(ck["trunk_optimizer_state_dict"])

        if self.tier1_engram is not None and ck["tier1_engram"] is not None:
            _restore_engram_state(self.tier1_engram, ck["tier1_engram"], self.device)

        for name, sc in self.all_sidecars.items():
            if name in ck["sidecars"]:
                sc.load_state_dict({k: v.to(self.device) for k, v in ck["sidecars"][name].items()})
        for name, opt in self.sidecar_optimizers.items():
            if name in ck["sidecar_optimizers"] and ck["sidecar_optimizers"][name]:
                opt.load_state_dict(ck["sidecar_optimizers"][name])
        for name, eng in self.all_tier2_engrams.items():
            if name in ck["tier2_engrams"]:
                _restore_engram_state(eng, ck["tier2_engrams"][name], self.device)

        if self.ephemeral_scheduler is not None and ck["ephemeral_scheduler"] is not None:
            self.ephemeral_scheduler.load_state_dict(ck["ephemeral_scheduler"])
        if self.cast_router is not None and ck["cast_router"] is not None:
            self.cast_router.load_state_dict(
                {k: v.to(self.device) for k, v in ck["cast_router"].items()}
            )
        self.wsd_scheduler.load_state_dict(ck["wsd_scheduler"])
        self.mixture_scheduler.load_state_dict(ck["mixture_scheduler"])

        # Restore QAT flag without triggering LR guard (restores exact saved toggle)
        self.qat_active = False
        if bool(ck.get("qat_active", False)):
            if self.tier1_engram is not None:
                self.tier1_engram.enable_int4_ste()
            for eng in self.all_tier2_engrams.values():
                eng.enable_int4_ste()
            for sc in self.all_sidecars.values():
                sc.enable_qat_ste(group_size=self.config.schedule.qat_group_size)
            self.qat_active = True

        # Restore ALL RNG states last for bit-exact step continuation!
        if "plan_rng_state" in ck:
            self.plan_rng.set_state(ck["plan_rng_state"])
        p_rng_state = r_state.get("perturb_rng_state", ck.get("rng_generator_state"))
        if p_rng_state is not None:
            self.perturb_rng.set_state(p_rng_state)
        torch.set_rng_state(r_state["torch_rng_state"])
        if r_state.get("cuda_rng_state") is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_rng_state(r_state["cuda_rng_state"], device=self.device)
        np.random.set_state(r_state["numpy_rng_state"])
        random.setstate(r_state["python_rng_state"])

    def run_loop(
        self,
        batch_provider: Callable[[str, Dict[str, int]], Dict[str, torch.Tensor]],
        *,
        target_steps: int,
        ckpt_path: Optional[Path | str] = None,
        ckpt_every_steps: int = 0,
        deadline_epoch: Optional[float] = None,
        install_signals: bool = True,
        freeze_trunk: bool = False,
        only_sidecar_name: Optional[str] = None,
        forced_pillar_provider: Optional[Callable[[int], Sequence[str]]] = None,
        preserve_tier1_qat: bool = False,
        record_history: bool = True,
        log_every_steps: int = 0,
        log_prefix: str = "",
    ) -> Dict[str, Any]:
        """Run training steps until ``target_steps``, ``SIGTERM``/``SIGINT``, or ``deadline_epoch``."""
        self.stop_requested = False
        self.stop_reason = ""
        history: List[Dict[str, Any]] = []
        last_metrics: Optional[Dict[str, Any]] = None
        stopped_early = False
        t_loop_start = time.monotonic()
        start_tokens = self.total_tokens

        if install_signals:
            self.install_signal_handlers()
        try:
            while self.global_step < int(target_steps):
                fp = (
                    forced_pillar_provider(self.global_step + 1)
                    if forced_pillar_provider is not None
                    else None
                )
                metrics = self.train_step(
                    batch_provider,
                    freeze_trunk=freeze_trunk,
                    only_sidecar_name=only_sidecar_name,
                    forced_pillars=fp,
                    preserve_tier1_qat=preserve_tier1_qat,
                )
                last_metrics = metrics
                if record_history:
                    history.append(metrics)

                if log_every_steps > 0 and (
                    self.global_step % log_every_steps == 0
                    or self.global_step == int(target_steps)
                ):
                    elapsed = max(1e-6, time.monotonic() - t_loop_start)
                    toks_done = self.total_tokens - start_tokens
                    tps = toks_done / elapsed
                    mem = metrics["mem_stats"]
                    pfx = f"[{log_prefix}] " if log_prefix else ""
                    extra_parts: List[str] = []
                    if self.all_sidecars:
                        sc_str = ",".join(
                            f"{k}={self.cumulative_sidecar_tokens.get(k, 0)/1e6:.2f}M"
                            for k in self.all_sidecars
                        )
                        extra_parts.append(f"pack_tok=[{sc_str}]")
                    if self.cast_router is not None:
                        win_rate = (
                            float(self._window_cast_abstain_tokens) / float(self._window_cast_non_bos_tokens)
                            if self._window_cast_non_bos_tokens > 0
                            else 0.0
                        )
                        tau_str = ",".join(f"{float(v):.3f}" for v in self.cast_router.tau_p.detach().cpu().tolist())
                        extra_parts.append(
                            f"cast_abstain={win_rate:.3f}(cum={metrics['cast_abstain_rate']:.3f}) tau_p=[{tau_str}]"
                        )
                        self._window_cast_non_bos_tokens = 0
                        self._window_cast_abstain_tokens = 0
                    extra_s = (" " + " ".join(extra_parts)) if extra_parts else ""
                    print(
                        f"{pfx}step={self.global_step}/{int(target_steps)} "
                        f"tok={self.total_tokens/1e6:.2f}M phase={metrics['phase']} "
                        f"lr={metrics['trunk_lr']:.2e} ce={metrics['ce_loss']:.4f} "
                        f"kl={metrics['kl_loss']:.4f} tok/s={tps:,.0f} "
                        f"res={mem['peak_reserved_gib']:.2f}GiB retries={mem['num_alloc_retries']}{extra_s}",
                        flush=True,
                    )

                if ckpt_path is not None and ckpt_every_steps > 0 and (self.global_step % ckpt_every_steps == 0):
                    self.save_checkpoint(ckpt_path)

                if deadline_epoch is not None and time.time() >= float(deadline_epoch):
                    self.stop_requested = True
                    self.stop_reason = "deadline_epoch"

                # Carbon P0-3 fix: cross-rank stop vote so DDP ranks never desync on SIGTERM/08:00!
                if self.sync_ddp:
                    stop_t = torch.tensor(
                        [1 if self.stop_requested else 0], dtype=torch.int32, device=self.device
                    )
                    dist.all_reduce(stop_t, op=dist.ReduceOp.MAX, group=self.process_group)
                    if int(stop_t.item()) > 0 and not self.stop_requested:
                        self.stop_requested = True
                        self.stop_reason = "peer_rank_stop"

                if self.stop_requested:
                    stopped_early = True
                    if ckpt_path is not None:
                        self.save_checkpoint(ckpt_path)
                    break
        finally:
            if install_signals:
                self.restore_signal_handlers()

        return {
            "completed": not stopped_early,
            "stopped_early": stopped_early,
            "stop_reason": self.stop_reason,
            "final_step": self.global_step,
            "total_tokens": self.total_tokens,
            "last_metrics": last_metrics,
            "history": history,
        }
