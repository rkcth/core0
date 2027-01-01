# SPDX-License-Identifier: Apache-2.0
"""Core0 Bus ABI v1 (v3.1 Carbon-Hardened Socket Wrapper, Ephemeral Factory & Causal CAST).

Read-only consumer of ``core0_lab/pack_forge`` and ``core0_lab/fusion_primitives``.
Implements all Carbon v3.1 architectural & systems invariants from:
  - 12_CARBON_TANDEM_UNKNOWN_SIDECAR_REVIEW.md (P0-1, P0-2, P0-3, P0-5, P0-6, P0-7, P0-9, P1-1)
  - 10_SIDECAR_ROADMAP_PLAN.md (v3.1 Section 5)
  - GATE_E1A_V2_AND_COMPILED_500M_REPORT.md (LOCKED Arm F1 Tier-1 Engram)

Implemented invariants:
  - P0-2: Fresh Tier-2 E_pack = 0 (INT8) paired with w_up_engram ~ Orthogonal(sigma=1/sqrt(H))
          (exact 0.0 step-0 output, full step-1 non-zero Engram gradient; zero-init
          w_up_engram ONLY when prepopulated_engram=True).
  - P0-3: Bit-exact forward input-bus backward ramp h_bus = h_in.detach() + beta(s)*(h_in - h_in.detach())
          with beta(s) = min(1, s / warmup_steps) and 500-active-step linear LR warmup helper.
  - P0-5: Phase-staggered 2x 4E top-1 Ephemeral Sidecar factory + staggered lifecycle
          reset scheduler (with automatic weight/Engram/optimizer/beta reset).
  - P0-6: Hard quarantine enforcement blocking bio_med & hardware_rtl_verilog (0.00% tokens)
          from trunk & ephemeral pools.
  - P0-7: Causal User-Turn K=8 Spherical EMA CAST Router via scatter_add_ strictly over
          is_user_prompt tokens per turn_id on h0.detach(), null slack tau_slack, and
          DDP-deadlock-free static all-pack token-masked dispatch (0-weight 1-token dummy fallback).
  - P0-9: Bit-exact delta zeroing on <bos> (65472) and system-header framing tokens across
          all 4 MoE sidecar sockets (eliminating C3/C4/D0/D1 KV attention-sink drift).
  - P1-1: Zero-preserving BusRMSClamp (tau_core=0.50, tau_coda=0.65), turn-coherent
          [0.30, 1.15] continuous gate jitter, and 10% Core-only (1,1,1,0) / 10% Coda-only
          (0,0,0,1) structured profile dropout on Ephemeral turns.
  - Arm F1: Locked Post-Prelude Layer-2 + 5-Head Context Gate + 1x32d No-Bloom Tier-1 Engram.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.optim import ZeroRedundancyOptimizer

from core0_lab.fusion_primitives.bus_tokens import (
    TOK_BOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_SYSTEM,
)
from core0_lab.pack_forge.engram_multihead import (
    EngramConfig,
    MultiHeadEngramTable,
    _FusedNgramLookupFn,
    _MASK63,
    _splitmix64_mix,
    canonicalize_token_ids,
    damped_rms_norm,
    dequantize_int4_packed,
)
from core0_lab.pack_forge.rezero_moe_sidecar import (
    Core0BusABI,
    DualHookMoESidecar,
    ReZeroMoELayer,
    RoutingDecision,
    SidecarConfig,
    _qat_linear,
)
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig


# ---------------------------------------------------------------------------
# 1. Quarantine Constants (Carbon P0-6)
# ---------------------------------------------------------------------------

QUARANTINED_STRANGER_DOMAINS: frozenset[str] = frozenset(
    {
        "bio_med",
        "bio/med",
        "stem_med",
        "stem/med",
        "biomed",
        "medicine",
        "hardware_rtl_verilog",
        "hardware/rtl-verilog",
        "rtl_verilog",
        "rtl/verilog",
        "verilog",
        "systemverilog",
    }
)

DEFAULT_EPHEMERAL_DOMAINS: Tuple[str, ...] = (
    "legal_finance",
    "history",
    "game_rules",
    "sql_data",
)


def assert_domain_not_quarantined(domain_name: str, context: str = "training") -> None:
    """Reject any quarantined Stranger-Pack domain from trunk/ephemeral pools (P0-6)."""
    norm = domain_name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in QUARANTINED_STRANGER_DOMAINS or domain_name.strip().lower() in QUARANTINED_STRANGER_DOMAINS:
        raise ValueError(
            f"Carbon P0-6 quarantine violation: domain {domain_name!r} is strictly "
            f"held out (0.00% tokens) and forbidden in {context}!"
        )


# ---------------------------------------------------------------------------
# 2. Locked Arm F1 Tier-1 Engram & Fresh Tier-2 Engram Helpers
# ---------------------------------------------------------------------------


def create_arm_f1_trunk_config(
    base: str = "l0_proxy_213m",
    *,
    grad_ckpt: bool = True,
) -> TrunkConfig:
    """Build a TrunkConfig with LOCKED Arm F1 Tier-1 Engram settings.

    Arm F1 (Gate E1a-v2 winner):
      - Post-Prelude Layer-2 injection (tier1_engram_layer=2)
      - 5-head context collision/relevance gate (use_tier1_context_gate=True, 5 subheads)
      - Carbon P0-2 init (E_pack=0 + W_proj ~ Orthogonal(sigma=1/sqrt(H)))
    """
    if base == "core0_500m":
        cfg = TrunkConfig.core0_500m(grad_ckpt=grad_ckpt)
    elif base == "l0_proxy_213m":
        cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
    elif base == "tiny_test":
        cfg = TrunkConfig.tiny_test(grad_ckpt=grad_ckpt)
    else:
        raise ValueError(f"Unknown base TrunkConfig preset: {base!r}")

    cfg.tier1_engram_layer = 2
    cfg.use_tier1_context_gate = True
    cfg.tier1_engram_num_subheads = 5  # 5 orders x 1 head x 32d = 160d
    return cfg


def create_arm_f3_trunk_config(
    base: str = "l0_proxy_213m",
    *,
    grad_ckpt: bool = True,
) -> TrunkConfig:
    """Build a TrunkConfig with LOCKED Arm F3 Tier-1 Engram settings (Gate E1 50M winner).

    Arm F3 (Gate E1 50M-Token Scale Confirmation winner):
      - Post-Prelude Layer-2 injection (tier1_engram_layer=2)
      - 20-head context collision/relevance gate (use_tier1_context_gate=True, 20 subheads)
      - Paired with 4x8d MultiHeadEngramTable + Offline Cross-Doc df >= 3 Static Bloom
    """
    if base == "core0_500m":
        cfg = TrunkConfig.core0_500m(grad_ckpt=grad_ckpt)
    elif base == "l0_proxy_213m":
        cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
    elif base == "tiny_test":
        cfg = TrunkConfig.tiny_test(grad_ckpt=grad_ckpt)
    else:
        raise ValueError(f"Unknown base TrunkConfig preset: {base!r}")

    cfg.tier1_engram_layer = 2
    cfg.use_tier1_context_gate = True
    cfg.tier1_engram_num_subheads = 20  # 5 orders x 4 heads x 8d = 160d
    return cfg


class Tier1ArmF1EngramTable(MultiHeadEngramTable):
    """LOCKED Arm F1 Tier-1 Engram: 1x32d No-Bloom, E=0 init, damped RMS c=1.0.

    Subclasses ``MultiHeadEngramTable`` without modifying ``core0_lab/pack_forge``.
    Bypasses online Bloom filtering completely (zero Bloom compute/storage overhead)
    while retaining bit-exact INT8-master + SplitMix64 SR + FP32 EMA RMSProp and
    packed symmetric INT4 export parity.
    """

    def __init__(
        self,
        config: EngramConfig,
        canon_lut: Optional[torch.Tensor] = None,
    ) -> None:
        if config.tier != 1:
            raise ValueError(f"Tier1ArmF1EngramTable requires tier=1, got {config.tier}")
        if config.num_heads != 1 or config.head_dim != 32:
            raise ValueError(
                f"Locked Arm F1 requires num_heads=1, head_dim=32; got "
                f"num_heads={config.num_heads}, head_dim={config.head_dim}"
            )
        super().__init__(config=config, canon_lut=canon_lut)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_bloom: Optional[bool] = None,
        record_bloom_for_ddp: bool = False,
        kb_ref_active: bool | torch.Tensor = False,
        out_dtype: torch.dtype = torch.float32,
        return_raw: bool = False,
        validate_bounds: bool = True,
    ) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")

        canon_ids = canonicalize_token_ids(
            token_ids,
            self.canon_lut_i64,
            valid_mask=valid_mask,
            validate_bounds=validate_bounds,
        )
        u_vec = self.unigram(
            canon_ids,
            active_mask=valid_mask,
            use_int4_ste=self.use_int4_ste,
            out_dtype=out_dtype,
        )
        order_keys = self._extract_order_keys(canon_ids, valid_token_mask=valid_mask)
        keys_list = [order_keys[name][0] for name in self.ORDER_NAMES]
        admitted_list = [order_keys[name][1] for name in self.ORDER_NAMES]

        stacked_keys = torch.stack(keys_list, dim=0)  # [4, B, S]
        stacked_admitted = torch.stack(admitted_list, dim=0)  # [4, B, S]

        mixed = _splitmix64_mix(
            stacked_keys.unsqueeze(1) ^ self._ng_seeds_2d.unsqueeze(-1).unsqueeze(-1)
        )
        r_head = self.config.rows_per_head
        if (r_head & (r_head - 1)) == 0:
            buckets = mixed & (r_head - 1)
        else:
            buckets = (mixed & _MASK63) % r_head
        composite_ids = buckets + self._ng_offsets_2d.unsqueeze(-1).unsqueeze(-1)

        ng_vec = _FusedNgramLookupFn.apply(
            self._ng_grad_anchor,
            composite_ids,
            stacked_admitted,
            self,
            self.use_int4_ste,
            out_dtype,
        )
        e_raw = torch.cat((u_vec, ng_vec), dim=-1)
        if return_raw:
            return e_raw
        return damped_rms_norm(e_raw, c=self.config.damped_rms_c)

    @torch.no_grad()
    def verify_int4_export_parity(
        self,
        token_ids: torch.Tensor,
        atol: float = 1e-6,
    ) -> Tuple[bool, float]:
        """Verify bit-exact parity between INT4 QAT/STE forward and unpacked INT4 export (No-Bloom)."""
        prev_ste = self.use_int4_ste
        prev_modes = {m: m.training for m in self.modules()}
        try:
            self.eval()
            self.enable_int4_ste()
            ste_raw = self.forward(
                token_ids, update_bloom=False, kb_ref_active=False, return_raw=True
            )
            exported = self.export_int4_bundle()
            canon_ids = canonicalize_token_ids(token_ids, self.canon_lut_i64)
            parts = [dequantize_int4_packed(*exported["unigram"])[canon_ids]]
            order_keys = self._extract_order_keys(canon_ids)
            r_h = self.config.rows_per_head
            for ord_name in self.ORDER_NAMES:
                keys, valid_mask = order_keys[ord_name]
                h_deq = dequantize_int4_packed(*exported[f"{ord_name}.head0"])
                mixed = _splitmix64_mix(keys ^ self._head_seeds[ord_name][0])
                bkt = (mixed & (r_h - 1)) if (r_h & (r_h - 1)) == 0 else ((mixed & _MASK63) % r_h)
                parts.append(h_deq[bkt] * valid_mask.unsqueeze(-1).float())
            export_raw = torch.cat(parts, dim=-1)
            max_err = float((ste_raw.float() - export_raw.float()).abs().max().item())
            return (max_err <= atol), max_err
        finally:
            self.use_int4_ste = prev_ste
            for mod, mode in prev_modes.items():
                mod.train(mode)


def create_arm_f1_tier1_engram(
    *,
    vocab_size: int = 65_536,
    rows_per_head: int = 65_536,
    canon_lut: Optional[torch.Tensor] = None,
    damped_rms_c: float = 1.0,
) -> Tier1ArmF1EngramTable:
    """Instantiate LOCKED Arm F1 Tier-1 Engram (1x32d No-Bloom, exact E=0 init)."""
    cfg = EngramConfig(
        tier=1,
        vocab_size=vocab_size,
        num_heads=1,
        head_dim=32,
        rows_per_head=rows_per_head,
        bloom_counters=4,  # Unused in Arm F1 No-Bloom; minimal 1-byte allocation
        bloom_hashes=1,
        bloom_threshold=1,
        damped_rms_c=damped_rms_c,
        init_mode="zero",
        ngram_init_mode="zero",
        init_scale=0.02,
    )
    return Tier1ArmF1EngramTable(cfg, canon_lut=canon_lut)


def create_arm_f3_tier1_engram(
    *,
    vocab_size: int = 65_536,
    rows_per_head: int = 262_144,
    bloom_counters: int = 1 << 26,
    bloom_hashes: int = 3,
    bloom_threshold: int = 3,
    canon_lut: Optional[torch.Tensor] = None,
    damped_rms_c: float = 1.0,
    offline_bloom_packed: Optional[Dict[str, torch.Tensor]] = None,
) -> MultiHeadEngramTable:
    """Instantiate LOCKED Arm F3 Tier-1 Engram (4x8d + Offline Cross-Doc df>=3 Static Bloom)."""
    cfg = EngramConfig(
        tier=1,
        vocab_size=vocab_size,
        num_heads=4,
        head_dim=8,
        rows_per_head=rows_per_head,
        bloom_counters=bloom_counters,
        bloom_hashes=bloom_hashes,
        bloom_threshold=bloom_threshold,
        damped_rms_c=damped_rms_c,
        init_mode="zero",
        ngram_init_mode="zero",
        init_scale=0.02,
    )
    table = MultiHeadEngramTable(cfg, canon_lut=canon_lut)
    if offline_bloom_packed is not None:
        with torch.no_grad():
            for ord_name in table.ORDER_NAMES:
                if ord_name in offline_bloom_packed:
                    table.bloom_filters[ord_name].packed_counters.copy_(
                        offline_bloom_packed[ord_name].to(
                            device=table.bloom_filters[ord_name].packed_counters.device,
                            dtype=table.bloom_filters[ord_name].packed_counters.dtype,
                        )
                    )
    return table


def create_fresh_tier2_engram(
    *,
    vocab_size: int = 65_536,
    num_heads: int = 4,
    head_dim: int = 8,
    rows_per_head: int = 65_536,
    bloom_counters: int = 1 << 20,
    bloom_hashes: int = 3,
    bloom_threshold: int = 3,
    damped_rms_c: float = 1.0,
    kb_override_blend: float = 0.8,
    canon_lut: Optional[torch.Tensor] = None,
) -> MultiHeadEngramTable:
    """Instantiate a Carbon P0-2 fresh Tier-2 Pack Engram with exact zero E_pack = 0 (INT8)."""
    cfg = EngramConfig(
        tier=2,
        vocab_size=vocab_size,
        num_heads=num_heads,
        head_dim=head_dim,
        rows_per_head=rows_per_head,
        bloom_counters=bloom_counters,
        bloom_hashes=bloom_hashes,
        bloom_threshold=bloom_threshold,
        damped_rms_c=damped_rms_c,
        init_mode="zero",
        ngram_init_mode="zero",
        init_scale=0.02,
        kb_override_blend=kb_override_blend,
    )
    return MultiHeadEngramTable(cfg, canon_lut=canon_lut)


# ---------------------------------------------------------------------------
# 3. Core0 Bus ABI v1 v3.1 Mathematical Primitives (P0-3, P0-9, P1-1)
# ---------------------------------------------------------------------------


def input_bus_backward_ramp(h_in: torch.Tensor, beta: float) -> torch.Tensor:
    """Carbon P0-3 zero-shock input-bus backward ramp.

    Forward: bit-identical to ``h_in`` in all dtypes (including BF16/FP16).
    Sidecar backward: 100% exact gradients into sidecar parameters.
    Trunk backward: scales Jacobian back into trunk by ``beta in [0, 1]``.
    """
    beta_f = float(max(0.0, min(1.0, beta)))
    if beta_f >= 1.0:
        return h_in
    if beta_f <= 0.0:
        return h_in.detach()
    # Bit-exact forward identity: (h_in - h_in.detach()) == 0.0 identically.
    return h_in.detach() + beta_f * (h_in - h_in.detach())


def unit_rms_norm_no_affine(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit-RMS projection ``x / sqrt(mean(x^2) + eps)`` (Bus ABI v1).

    Mandated by Carbon Audit 15 (Claims 2 & 4) so sidecar routers and W_down/W_gate/W_up
    inputs remain completely invariant to trunk residual RMS growth across R = 1..16
    and future trunk depth upgrades.
    """
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (x_f32 * inv_rms).to(x.dtype)


def bus_rms_clamp(
    h_in: torch.Tensor,
    delta: torch.Tensor,
    tau: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Carbon P1-1 parameter-free, zero-preserving smooth relative RMS clamp.

    Computes:
      delta_abi = delta * (tau * ||h_in||_RMS) / sqrt(||delta||_RMS^2 + (tau * ||h_in||_RMS)^2)

    Properties:
      - Exact 0.0 output and exact slope 1.0 Jacobian at delta = 0 (preserves abstinence).
      - Strictly bounds ||delta_abi||_RMS < tau * ||h_in||_RMS for all finite deltas.
      - Default Carbon limits: tau_core = 0.50, tau_coda = 0.65.
    """
    if tau <= 0.0:
        raise ValueError(f"BusRMSClamp tau must be > 0, got {tau}")
    h_f32 = h_in.float()
    d_f32 = delta.float()
    h_rms = torch.sqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    d_rms_sq = d_f32.pow(2).mean(dim=-1, keepdim=True)
    cap = float(tau) * h_rms
    scale = cap * torch.rsqrt(d_rms_sq + cap.pow(2))
    return (d_f32 * scale).to(delta.dtype)


def energy_conserving_bus_mix(
    h_trunk: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    weights: Optional[Sequence[float | torch.Tensor]] = None,
    *,
    tau_max: float = 0.65,
    eps: float = 1e-6,
    zero_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single Global FP32 Energy-Conserving Bus Mixer with Trunk-RMS Restoration.

    Implements Carbon Audit 15 Claim 3 (P0-4 fix):
      1. Aggregates all active writer deltas in FP32:
           ``delta_raw = sum_p w_p * delta_p``
      2. Applies ONE single global ``BusRMSClamp(h_trunk, delta_raw, tau_max)``.
      3. Optional ``zero_mask`` hard-zeros ``<bos>`` / system-header deltas.
      4. Restores exact trunk RMS energy:
           ``h' = (||h_trunk||_RMS / ||h_trunk + delta_clamped||_RMS) * (h_trunk + delta_clamped)``

    Guarantees:
      - Exact identity ``h' == h_trunk`` when all deltas are zero.
      - ``||h'||_RMS == ||h_trunk||_RMS`` regardless of whether 1 or 4+ modules write
        simultaneously, eliminating compound ``0.773^4`` attention-sink attenuation!
    """
    if not deltas:
        return h_trunk
    if weights is not None and len(weights) != len(deltas):
        raise ValueError(f"weights length ({len(weights)}) != deltas length ({len(deltas)})")

    h_f32 = h_trunk.float()
    delta_raw = torch.zeros_like(h_f32)
    for idx, d in enumerate(deltas):
        d_f32 = d.to(device=h_f32.device, dtype=torch.float32)
        if weights is not None:
            w = weights[idx]
            if isinstance(w, torch.Tensor):
                w_f32 = w.to(device=h_f32.device, dtype=torch.float32)
                if w_f32.ndim == d_f32.ndim - 1:
                    w_f32 = w_f32.unsqueeze(-1)
                d_f32 = d_f32 * w_f32
            else:
                d_f32 = d_f32 * float(w)
        delta_raw = delta_raw + d_f32

    if zero_mask is not None:
        m = zero_mask.to(device=h_f32.device, dtype=torch.bool)
        if m.ndim == h_f32.ndim - 1:
            m = m.unsqueeze(-1)
        delta_raw = torch.where(m, torch.zeros_like(delta_raw), delta_raw)

    delta_clamped = bus_rms_clamp(h_f32, delta_raw, tau=float(tau_max), eps=eps)
    if zero_mask is not None:
        m = zero_mask.to(device=h_f32.device, dtype=torch.bool)
        if m.ndim == h_f32.ndim - 1:
            m = m.unsqueeze(-1)
        delta_clamped = torch.where(m, torch.zeros_like(delta_clamped), delta_clamped)

    h_sum = h_f32 + delta_clamped
    h_rms = torch.sqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    sum_rms = torch.sqrt(h_sum.pow(2).mean(dim=-1, keepdim=True) + eps)
    # Restore exact trunk RMS whenever delta is non-zero; preserve exact h_trunk at delta == 0.
    is_zero_delta = delta_clamped.pow(2).mean(dim=-1, keepdim=True) == 0.0
    h_restored = h_sum * (h_rms / sum_rms)
    h_out = torch.where(is_zero_delta, h_f32, h_restored)
    return h_out.to(h_trunk.dtype)


class GlobalEnergyConservingBusMixer(nn.Module):
    """Stateful helper wrapping ``energy_conserving_bus_mix`` with per-socket tau limits."""

    def __init__(
        self,
        *,
        tau_core: float = 0.50,
        tau_coda: float = 0.65,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if tau_core <= 0.0 or tau_coda <= 0.0:
            raise ValueError("tau_core and tau_coda must be > 0")
        self.tau_core = float(tau_core)
        self.tau_coda = float(tau_coda)
        self.eps = float(eps)

    def tau_for_socket(self, socket_name: str) -> float:
        if "coda" in socket_name:
            return self.tau_coda
        return self.tau_core

    def mix_deltas(
        self,
        socket_name: str,
        h_trunk: torch.Tensor,
        deltas: Sequence[torch.Tensor],
        weights: Optional[Sequence[float | torch.Tensor]] = None,
        *,
        zero_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return energy_conserving_bus_mix(
            h_trunk,
            deltas,
            weights=weights,
            tau_max=self.tau_for_socket(socket_name),
            eps=self.eps,
            zero_mask=zero_mask,
        )


def build_bos_and_system_header_mask(
    token_ids: torch.Tensor,
    *,
    bos_id: int = TOK_BOS,
    im_start_id: int = TOK_IM_START,
    im_end_id: int = TOK_IM_END,
    system_id: int = TOK_SYSTEM,
) -> torch.Tensor:
    """Build bool mask ``[B, S]`` marking ``<bos>`` and system-header framing spans (P0-9).

    Marks:
      1. Every position with ``token_ids == bos_id`` (default 65,472).
      2. Every system-header framing span ``<|im_start|> <|system|> ... <|im_end|>``
         (including boundary framing tokens) as well as any standalone ``<|system|>`` token.
    """
    if token_ids.ndim != 2:
        raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")
    bsz, seq_len = token_ids.shape
    mask = (token_ids == bos_id) | (token_ids == system_id)
    if seq_len == 0:
        return mask

    # Detect system-header spans on CPU/device cleanly without per-token Python overhead
    # when no system tokens are present.
    has_sys = bool((token_ids == system_id).any().item())
    if not has_sys:
        return mask

    t_cpu = token_ids.detach().to("cpu").tolist()
    m_cpu = mask.detach().to("cpu").tolist()
    for b in range(bsz):
        row = t_cpu[b]
        mrow = m_cpu[b]
        in_sys = False
        for s in range(seq_len):
            tok = row[s]
            next_tok = row[s + 1] if (s + 1 < seq_len) else -1
            if tok == bos_id:
                in_sys = False
                mrow[s] = True
            elif tok == im_start_id and next_tok == system_id:
                in_sys = True
                mrow[s] = True
            elif tok == im_start_id and next_tok != system_id:
                in_sys = False
            elif s == 0 and tok == system_id:
                in_sys = True
                mrow[s] = True
            elif in_sys:
                mrow[s] = True
                if tok == im_end_id:
                    in_sys = False
    return torch.tensor(m_cpu, dtype=torch.bool, device=token_ids.device)


def sample_turn_coherent_jitter(
    turn_ids: torch.Tensor,
    *,
    training: bool = True,
    p_high: float = 0.75,
    high_range: Tuple[float, float] = (0.85, 1.15),
    low_range: Tuple[float, float] = (0.30, 0.85),
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample Carbon P1-1 turn-coherent continuous gate jitter ``[B, S, 1]`` (FP32).

    Every token sharing ``(b, turn_id)`` receives the EXACT SAME scalar sampled once
    per turn from ``0.75 * U[0.85, 1.15] + 0.25 * U[0.30, 0.85]``. Never per-token!
    Returns all-ones when ``training=False``.
    """
    if turn_ids.ndim != 2:
        raise ValueError(f"Expected 2D turn_ids [B, S], got {tuple(turn_ids.shape)}")
    bsz, seq_len = turn_ids.shape
    device = turn_ids.device
    if not training or seq_len == 0:
        return torch.ones((bsz, seq_len, 1), dtype=torch.float32, device=device)

    t_clamped = turn_ids.to(torch.int64).clamp(min=0)
    max_turn = int(t_clamped.max().item()) + 1
    total_turns = bsz * max_turn

    # Sample on generator's device if provided, then move to target device.
    gen_dev = generator.device if generator is not None else device
    u_branch = torch.rand((total_turns,), device=gen_dev, generator=generator)
    u_val = torch.rand((total_turns,), device=gen_dev, generator=generator)

    hi = high_range[0] + (high_range[1] - high_range[0]) * u_val
    lo = low_range[0] + (low_range[1] - low_range[0]) * u_val
    turn_scales = torch.where(u_branch < p_high, hi, lo).to(device=device, dtype=torch.float32)

    batch_off = torch.arange(bsz, dtype=torch.int64, device=device).unsqueeze(1) * max_turn
    flat_gid = (batch_off + t_clamped).reshape(-1)
    token_scales = turn_scales[flat_gid].view(bsz, seq_len, 1)
    # Negative turn_ids (padding/framing) default to neutral 1.0.
    token_scales = torch.where(turn_ids.unsqueeze(-1) >= 0, token_scales, torch.ones_like(token_scales))
    return token_scales


def sample_ephemeral_profile_mask(
    *,
    training: bool = True,
    p_core_only: float = 0.10,
    p_coda_only: float = 0.10,
    generator: Optional[torch.Generator] = None,
) -> Tuple[int, int, int, int]:
    """Sample Carbon P1-1 structured ABI profile mask for Ephemeral turns.

    Distribution:
      - 80% Full 4-Socket (1, 1, 1, 1)
      - 10% Core-Only     (1, 1, 1, 0)
      - 10% Coda-Only     (0, 0, 0, 1)
    """
    if not training:
        return (1, 1, 1, 1)
    if p_core_only < 0.0 or p_coda_only < 0.0 or (p_core_only + p_coda_only) > 1.0:
        raise ValueError("Invalid profile dropout probabilities")
    gen_dev = generator.device if generator is not None else torch.device("cpu")
    u = float(torch.rand((), device=gen_dev, generator=generator).item())
    if u < p_core_only:
        return (1, 1, 1, 0)
    if u < (p_core_only + p_coda_only):
        return (0, 0, 0, 1)
    return (1, 1, 1, 1)


# ---------------------------------------------------------------------------
# 4. Static Pre-Allocated MoE Dispatch Workspace (Carbon P0-1 Allocator Hygiene)
# ---------------------------------------------------------------------------


class StaticMoEWorkspace:
    """Pre-allocated static index workspace for MoE dispatch (P0-1 gfx1201 hygiene).

    Eliminates per-step dynamic arange/expand allocations in single-sort MoE
    dispatch while strictly preserving autograd safety (never mutating saved
    activation tensors in place).
    """

    def __init__(self, max_tokens: int, top_k: int, device: torch.device) -> None:
        self.max_tokens = int(max_tokens)
        self.top_k = int(top_k)
        self.device = device
        self._flat_tok_template = (
            torch.arange(self.max_tokens, dtype=torch.int64, device=device)
            .unsqueeze(1)
            .expand(self.max_tokens, self.top_k)
            .reshape(-1)
            .contiguous()
        )

    def get_flat_tok(self, num_toks: int, top_k: int, device: torch.device) -> torch.Tensor:
        if top_k != self.top_k or device != self.device or num_toks > self.max_tokens:
            new_cap = max(num_toks, self.max_tokens)
            self.max_tokens = new_cap
            self.top_k = top_k
            self.device = device
            self._flat_tok_template = (
                torch.arange(new_cap, dtype=torch.int64, device=device)
                .unsqueeze(1)
                .expand(new_cap, top_k)
                .reshape(-1)
                .contiguous()
            )
        return self._flat_tok_template[: num_toks * top_k]


# ---------------------------------------------------------------------------
# 5. BusV31SidecarWrapper (Wrapping DualHookMoESidecar With ALL v3.1 Invariants)
# ---------------------------------------------------------------------------


@dataclass
class BusV31Config:
    """Configuration for Carbon v3.1 hardened Core0 Bus ABI v1 socket wrapper."""

    # P0-2: Fresh Tier-2 E_pack=0 -> Orthogonal w_up_engram; set True ONLY for prepopulated Engrams
    prepopulated_engram: bool = False
    # P0-3: Zero-shock attachment ramp & local sidecar LR warmup steps
    warmup_active_steps: int = 500
    # P1-1: Zero-preserving BusRMSClamp limits
    tau_core: float = 0.50
    tau_coda: float = 0.65
    enable_rms_clamp: bool = True
    # P1-1: Turn-coherent continuous jitter (disabled in eval)
    enable_turn_jitter: bool = True
    jitter_p_high: float = 0.75
    jitter_high_range: Tuple[float, float] = (0.85, 1.15)
    jitter_low_range: Tuple[float, float] = (0.30, 0.85)
    # P1-1: Ephemeral partial-bus ABI profile dropout
    is_ephemeral: bool = False
    ephemeral_p_core_only: float = 0.10
    ephemeral_p_coda_only: float = 0.10
    # P0-9: Hard-zero deltas on <bos> & system-header framing tokens
    enforce_bos_sys_zero_mask: bool = True
    # P0-1: Static pre-allocated MoE dispatch index workspace
    static_dispatch_max_tokens: int = 8_192
    # Phase-2 Bus ABI v1 (Carbon Audit 15 Claim 2 & Claim 4): parameter-free unit RMS tap reads
    use_unit_rms_tap_read: bool = False

    def __post_init__(self) -> None:
        if self.warmup_active_steps <= 0:
            raise ValueError("warmup_active_steps must be > 0")
        if self.tau_core <= 0.0 or self.tau_coda <= 0.0:
            raise ValueError("tau_core and tau_coda must be > 0")


class BusV31SidecarWrapper(nn.Module):
    """Carbon v3.1 socket wrapper around ``DualHookMoESidecar``.

    Drop-in compatible with ``Core0LoopedTrunk.forward_hidden(..., sidecar=wrapper)``
    via ``has_socket()`` and ``forward_socket()``, while enforcing P0-2, P0-3,
    P0-9, P1-1, and per-expert active-token tracking for P0-3 idle-expert masking.
    """

    def __init__(
        self,
        sidecar: DualHookMoESidecar,
        bus_config: Optional[BusV31Config] = None,
        *,
        name: str = "sidecar",
    ) -> None:
        super().__init__()
        self.sidecar = sidecar
        self.bus_config = bus_config if bus_config is not None else BusV31Config()
        self.name = str(name)
        self.abi = sidecar.abi

        # Persistent active step counter (for P0-3 beta(s) and 500-step LR warmup)
        # Cached as Python int too so current_beta() causes ZERO GPU-CPU .item() syncs!
        self.register_buffer("active_steps", torch.zeros((), dtype=torch.int64))
        self._active_steps_int: int = 0

        # Per-forward runtime context (cleared/set per micro-batch)
        self._ctx_bos_sys_mask: Optional[torch.Tensor] = None
        self._ctx_turn_jitter: Optional[torch.Tensor] = None
        self._ctx_socket_profile: Tuple[int, int, int, int] = (1, 1, 1, 1)
        self._ctx_track_expert_tokens: bool = True

        # Per-step expert token counts (for P0-3 zero-token expert grad=None / freeze)
        self._step_expert_tokens: Dict[str, torch.Tensor] = {}
        self._step_processed_tokens: int = 0
        self._workspace: Optional[StaticMoEWorkspace] = None

        self.reset_v31_parameters()

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self.active_steps.dtype != torch.int64:
            self._buffers["active_steps"] = self.active_steps.to(dtype=torch.int64)
        return res

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._active_steps_int = int(self.active_steps.item())

    @torch.no_grad()
    def set_active_steps(self, value: int) -> None:
        v = int(value)
        self.active_steps.fill_(v)
        self._active_steps_int = v

    @torch.no_grad()
    def reset_v31_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Apply Carbon P0-2 initialization across all 4 sockets and reset P0-3 counters."""
        for sock_name in self.abi.all_sockets:
            layer: ReZeroMoELayer = self.sidecar.sockets[sock_name]  # type: ignore[assignment]
            layer.reset_parameters()
            if generator is not None:
                # Re-draw random projections deterministically from generator (DDP-safe!)
                dev = layer.router.weight.device
                layer.router.weight.copy_(
                    torch.empty(layer.router.weight.shape, device="cpu").normal_(0.0, 0.02, generator=generator).to(dev)
                )
                layer.w_gate.copy_(
                    torch.empty(layer.w_gate.shape, device="cpu").normal_(0.0, 0.02, generator=generator).to(dev)
                )
                layer.w_up.copy_(
                    torch.empty(layer.w_up.shape, device="cpu").normal_(0.0, 0.02, generator=generator).to(dev)
                )
            if not self.bus_config.prepopulated_engram:
                # Carbon P0-2: Fresh Tier-2 E_pack=0 paired with Orthogonal(sigma=1/sqrt(H))
                if generator is not None:
                    tmp = torch.empty(layer.w_up_engram.shape, dtype=torch.float32, device="cpu")
                    nn.init.orthogonal_(tmp, gain=1.0, generator=generator)
                    layer.w_up_engram.copy_(tmp.to(device=layer.w_up_engram.device, dtype=layer.w_up_engram.dtype))
                else:
                    nn.init.orthogonal_(layer.w_up_engram, gain=1.0)
            else:
                layer.w_up_engram.zero_()
        self.set_active_steps(0)
        self.reset_step_token_tracking()

    def reset_step_token_tracking(self) -> None:
        """Reset per-optimizer-step token & per-expert usage counters."""
        self._step_processed_tokens = 0
        self._step_expert_tokens.clear()

    @property
    def step_processed_tokens(self) -> int:
        return self._step_processed_tokens

    def get_step_expert_tokens(self, socket_name: str) -> Optional[torch.Tensor]:
        return self._step_expert_tokens.get(socket_name)

    def current_beta(self) -> float:
        """Carbon P0-3 input-bus backward ramp beta(s) = min(1, s / warmup_active_steps)."""
        s = self._active_steps_int
        return min(1.0, float(s) / float(self.bus_config.warmup_active_steps))

    def current_lr_warmup_scale(self) -> float:
        """Carbon P0-3 500-active-step linear LR warmup factor for the upcoming step (1-indexed)."""
        s_next = self._active_steps_int + 1
        return min(1.0, float(s_next) / float(self.bus_config.warmup_active_steps))

    @torch.no_grad()
    def increment_active_step(self) -> int:
        """Increment persistent active step counter after a sidecar optimizer step."""
        self.active_steps.add_(1)
        self._active_steps_int += 1
        return self._active_steps_int

    def set_forward_context(
        self,
        *,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        turn_ids: Optional[torch.Tensor] = None,
        turn_jitter: Optional[torch.Tensor] = None,
        socket_profile: Optional[Tuple[int, int, int, int]] = None,
        generator: Optional[torch.Generator] = None,
        track_expert_tokens: bool = True,
    ) -> Tuple[int, int, int, int]:
        """Bind per-micro-batch P0-9 mask, P1-1 turn-coherent jitter, and ABI profile."""
        self._ctx_bos_sys_mask = bos_or_sys_mask
        self._ctx_track_expert_tokens = bool(track_expert_tokens)

        if turn_jitter is not None:
            self._ctx_turn_jitter = turn_jitter
        elif self.bus_config.enable_turn_jitter and self.training and turn_ids is not None:
            self._ctx_turn_jitter = sample_turn_coherent_jitter(
                turn_ids,
                training=True,
                p_high=self.bus_config.jitter_p_high,
                high_range=self.bus_config.jitter_high_range,
                low_range=self.bus_config.jitter_low_range,
                generator=generator,
            )
        else:
            self._ctx_turn_jitter = None

        if socket_profile is not None:
            if len(socket_profile) != 4 or any(v not in (0, 1) for v in socket_profile):
                raise ValueError(f"socket_profile must be a 4-tuple of 0/1, got {socket_profile}")
            self._ctx_socket_profile = tuple(int(v) for v in socket_profile)  # type: ignore[assignment]
        elif self.bus_config.is_ephemeral and self.training:
            self._ctx_socket_profile = sample_ephemeral_profile_mask(
                training=True,
                p_core_only=self.bus_config.ephemeral_p_core_only,
                p_coda_only=self.bus_config.ephemeral_p_coda_only,
                generator=generator,
            )
        else:
            self._ctx_socket_profile = (1, 1, 1, 1)
        return self._ctx_socket_profile

    def clear_forward_context(self) -> None:
        self._ctx_bos_sys_mask = None
        self._ctx_turn_jitter = None
        self._ctx_socket_profile = (1, 1, 1, 1)
        self._ctx_track_expert_tokens = True

    def has_socket(self, socket_name: str) -> bool:
        return self.sidecar.has_socket(socket_name)

    def _socket_index(self, socket_name: str) -> int:
        all_socks = self.abi.all_sockets
        if socket_name not in all_socks:
            raise KeyError(f"Unknown socket '{socket_name}'; valid: {all_socks}")
        return all_socks.index(socket_name)

    def _tau_for_socket(self, socket_name: str) -> float:
        if socket_name in self.abi.coda_hook_sockets:
            return self.bus_config.tau_coda
        return self.bus_config.tau_core

    def _forward_layer_static_dispatch(
        self,
        layer: ReZeroMoELayer,
        h_bus: torch.Tensor,
        e_pack: Optional[torch.Tensor],
        *,
        loop_idx: int,
        pinned_routing: Optional[RoutingDecision],
        update_load_counts: bool,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        """Exact single-sort ReZeroMoELayer forward using pre-allocated static index workspace."""
        bsz, seq_len, hidden = h_bus.shape
        x_norm = unit_rms_norm_no_affine(h_bus) if self.bus_config.use_unit_rms_tap_read else layer.norm(h_bus)

        # Always save/restore layer.last_expert_load around _compute_routing so
        # compute_socket_delta can record ONLY non-<bos>/system active tokens (Carbon P1-2)!
        saved_load = layer.last_expert_load.clone() if layer.training else None

        topk_idx, topk_weights, decision = layer._compute_routing(
            x_norm, loop_idx=loop_idx, pinned=pinned_routing
        )
        if saved_load is not None:
            layer.last_expert_load.copy_(saved_load)

        flat_x = x_norm.reshape(-1, hidden)
        num_toks = flat_x.shape[0]
        if self._workspace is None:
            self._workspace = StaticMoEWorkspace(
                max(num_toks, self.bus_config.static_dispatch_max_tokens),
                layer.top_k,
                h_bus.device,
            )
        flat_tok = self._workspace.get_flat_tok(num_toks, layer.top_k, h_bus.device)
        flat_exp = topk_idx.reshape(-1)
        flat_w = topk_weights.reshape(-1)

        order = torch.argsort(flat_exp)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        # Pre-gather once at fixed shape [num_toks * top_k, H] (Carbon P1-4).
        x_sorted = flat_x.index_select(0, sorted_tok)
        exp_counts_t = torch.bincount(sorted_exp, minlength=layer.num_experts)

        # Sync-free fixed-shape grouped GEMM fast path on CUDA/ROCm BF16 when available (P1-4).
        use_grouped = (
            h_bus.is_cuda
            and not layer.qat_enabled
            and x_sorted.dtype == torch.bfloat16
            and hasattr(torch, "_grouped_mm")
            and hasattr(F, "grouped_mm")
        )
        if use_grouped:
            offs = exp_counts_t.cumsum(0, dtype=torch.int32)
            gate_all = torch._grouped_mm(x_sorted, layer.w_gate.to(torch.bfloat16).transpose(1, 2), offs=offs)
            up_all = torch._grouped_mm(x_sorted, layer.w_up.to(torch.bfloat16).transpose(1, 2), offs=offs)
            mid_all = F.silu(gate_all) * up_all
            down_all = torch._grouped_mm(mid_all, layer.w_down.to(torch.bfloat16).transpose(1, 2), offs=offs)
            moe_out_f32 = torch.zeros((num_toks, hidden), dtype=torch.float32, device=h_bus.device)
            moe_out_f32.index_add_(0, sorted_tok, down_all.float() * sorted_w.unsqueeze(-1))
        else:
            exp_counts = exp_counts_t.tolist()
            moe_out_f32 = torch.zeros((num_toks, hidden), dtype=torch.float32, device=h_bus.device)
            offset = 0
            for exp_id, cnt in enumerate(exp_counts):
                if cnt == 0:
                    continue
                x_e = x_sorted[offset : offset + cnt]
                tok_slice = sorted_tok[offset : offset + cnt]
                w_slice = sorted_w[offset : offset + cnt].unsqueeze(-1)
                offset += cnt

                gate = _qat_linear(
                    x_e, layer.w_gate[exp_id], qat_enabled=layer.qat_enabled, group_size=layer.qat_group_size
                )
                up = _qat_linear(
                    x_e, layer.w_up[exp_id], qat_enabled=layer.qat_enabled, group_size=layer.qat_group_size
                )
                mid = F.silu(gate) * up
                down = _qat_linear(
                    mid, layer.w_down[exp_id], qat_enabled=layer.qat_enabled, group_size=layer.qat_group_size
                )
                moe_out_f32.index_add_(0, tok_slice, down.float() * w_slice)

        delta_f32 = moe_out_f32.view(bsz, seq_len, hidden)

        if e_pack is not None:
            e_in = e_pack
            if layer.engram_ctx_gate is not None:
                g = torch.sigmoid(layer.engram_ctx_gate(x_norm))
                sub_dim = layer.engram_dim // layer.config.engram_num_subheads
                e_in = (
                    e_in.view(bsz, seq_len, layer.config.engram_num_subheads, sub_dim) * g.unsqueeze(-1)
                ).view(bsz, seq_len, layer.engram_dim)
            eng_gs = layer.qat_group_size if (layer.engram_dim % layer.qat_group_size == 0) else 32
            engram_delta = _qat_linear(
                e_in, layer.w_up_engram, qat_enabled=layer.qat_enabled, group_size=eng_gs
            )
            delta_f32 = delta_f32 + engram_delta.float()

        delta = (delta_f32 * layer.alpha.float()).to(h_bus.dtype)
        return delta, decision

    def compute_socket_delta(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        turn_jitter: Optional[torch.Tensor] = None,
        socket_profile: Optional[Tuple[int, int, int, int]] = None,
        apply_rms_clamp: Optional[bool] = None,
        update_stats: bool = True,
        use_forward_context: bool = True,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        """Compute Carbon v3.1 hardened additive delta for a single socket."""
        sock_idx = self._socket_index(socket_name)
        layer: ReZeroMoELayer = self.sidecar.sockets[socket_name]  # type: ignore[assignment]

        # P0-3: Input-bus backward ramp (exact forward identity, beta-scaled trunk dgrad)
        beta = self.current_beta() if self.training else 1.0
        h_bus = input_bus_backward_ramp(h, beta)

        delta, decision = self._forward_layer_static_dispatch(
            layer,
            h_bus,
            e_pack=e_pack,
            loop_idx=loop_idx,
            pinned_routing=pinned_routing,
            update_load_counts=update_stats,
        )

        # P1-1: Structured profile masking (static graph: multiply by 0.0 when masked)
        if socket_profile is not None:
            prof = socket_profile
        elif use_forward_context:
            prof = self._ctx_socket_profile
        else:
            prof = (1, 1, 1, 1)
        sock_active = prof[sock_idx] == 1
        if not sock_active:
            delta = delta * 0.0

        # Resolve <bos>/system mask early so P0-3 idle-expert tracking & load-balance
        # counts strictly exclude masked <bos>/system tokens (Carbon P1-2)!
        mask = (
            bos_or_sys_mask
            if bos_or_sys_mask is not None
            else (self._ctx_bos_sys_mask if use_forward_context else None)
        )
        if self.bus_config.enforce_bos_sys_zero_mask and mask is not None:
            if mask.shape != h.shape[:2]:
                raise ValueError(f"bos_or_sys_mask shape {tuple(mask.shape)} != {tuple(h.shape[:2])}")
            mask_bool = mask.to(device=delta.device, dtype=torch.bool)
        else:
            mask_bool = None

        # Track real processed tokens & per-expert token counts (excluding <bos>/system tokens!)
        track_flag = self._ctx_track_expert_tokens if use_forward_context else True
        if update_stats and track_flag and sock_active:
            with torch.no_grad():
                first_active_sock = next((i for i, v in enumerate(prof) if v == 1), 0)
                if mask_bool is not None:
                    active_tok_mask = ~mask_bool
                    n_active_toks = int(active_tok_mask.sum().item())
                    active_exp_idx = decision.expert_indices[active_tok_mask].reshape(-1)
                else:
                    n_active_toks = int(h.shape[0] * h.shape[1])
                    active_exp_idx = decision.expert_indices.reshape(-1)
                # Count real processed tokens ONCE per micro-batch (loop 0, first active socket -> no 7x inflation!)
                if loop_idx == 0 and sock_idx == first_active_sock:
                    self._step_processed_tokens += n_active_toks
                counts = torch.bincount(active_exp_idx, minlength=layer.num_experts).to(torch.int64)
                prev = self._step_expert_tokens.get(socket_name)
                if prev is None or prev.device != counts.device:
                    self._step_expert_tokens[socket_name] = counts
                else:
                    prev.add_(counts)
                if layer.training and loop_idx == 0:
                    layer.last_expert_load.add_(counts)

        # P1-1: Turn-coherent continuous gate jitter
        jitter = (
            turn_jitter
            if turn_jitter is not None
            else (self._ctx_turn_jitter if use_forward_context else None)
        )
        if jitter is not None:
            delta = (delta.float() * jitter.to(device=delta.device, dtype=torch.float32)).to(delta.dtype)

        # P1-1 + Carbon P1-1 fix: Pass h_bus (not raw h!) into BusRMSClamp so beta(s)=0
        # delivers EXACT 0.0 trunk dgrad while keeping forward bit-identical!
        do_clamp = self.bus_config.enable_rms_clamp if apply_rms_clamp is None else apply_rms_clamp
        if do_clamp:
            delta = bus_rms_clamp(h_bus, delta, tau=self._tau_for_socket(socket_name))

        # P0-9: Hard-zero all 4 MoE sidecar deltas on <bos> & system-header framing tokens
        if mask_bool is not None:
            delta = torch.where(mask_bool.unsqueeze(-1), torch.zeros_like(delta), delta)

        return delta, decision

    def forward_socket(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        delta, decision = self.compute_socket_delta(
            socket_name,
            h,
            e_pack=e_pack,
            loop_idx=loop_idx,
            pinned_routing=pinned_routing,
        )
        return h + delta, decision

    def enable_qat_ste(self, group_size: int = 64) -> None:
        if group_size > 64:
            raise ValueError(f"Carbon P0-8/E.3 requires QAT group_size <= 64, got {group_size}")
        self.sidecar.enable_qat_ste(group_size=group_size)

    def disable_qat_ste(self) -> None:
        self.sidecar.disable_qat_ste()

    @torch.no_grad()
    def update_load_balance_biases(
        self,
        gamma: float = 1e-3,
        *,
        sync_ddp: bool = True,
        process_group: Optional[object] = None,
    ) -> None:
        self.sidecar.update_load_balance_biases(
            gamma=gamma, sync_ddp=sync_ddp, process_group=process_group
        )

    def parameter_summary(self) -> Dict[str, int]:
        return self.sidecar.parameter_summary()


# ---------------------------------------------------------------------------
# 6. Phase-Staggered 4E top-1 Ephemeral Sidecar Factory & Lifecycle Scheduler (P0-5)
# ---------------------------------------------------------------------------


@dataclass
class EphemeralSlotState:
    """Serializable lifecycle state for one phase-staggered 4E top-1 Ephemeral slot."""

    slot_name: str
    domain: str
    tokens_in_lifecycle: int = 0
    reset_count: int = 0


def create_staggered_ephemeral_sidecars(
    abi: Core0BusABI,
    *,
    d_ff: int = 512,
    use_engram_context_gate: bool = True,
    engram_num_subheads: int = 20,
    warmup_active_steps: int = 500,
    tau_core: float = 0.50,
    tau_coda: float = 0.65,
    prepopulated_engram: bool = False,
) -> Tuple[BusV31SidecarWrapper, BusV31SidecarWrapper]:
    """Create 2x phase-staggered 4E top-1 Ephemeral Sidecars (Carbon P0-5).

    On Core0-500M (H=2304, d_ff=512): 58.14M-58.65M params per slot (117.3M combined,
    49% less VRAM than 1x 16E top-2, 4x tokens/expert/step).
    On L0-Proxy (H=1024, d_ff=256): scales proportionally (~13.28M per slot).
    """
    sidecar_cfg = SidecarConfig(
        abi=abi,
        num_experts=4,
        top_k=1,
        d_ff=d_ff,
        fixed_alpha=1.0,
        wing_dropout=0.0,
        loop_pinned_routing=True,
        use_engram_context_gate=use_engram_context_gate,
        engram_num_subheads=engram_num_subheads,
    )
    bus_cfg = BusV31Config(
        prepopulated_engram=prepopulated_engram,
        warmup_active_steps=warmup_active_steps,
        tau_core=tau_core,
        tau_coda=tau_coda,
        enable_rms_clamp=True,
        enable_turn_jitter=True,
        is_ephemeral=True,
        ephemeral_p_core_only=0.10,
        ephemeral_p_coda_only=0.10,
        enforce_bos_sys_zero_mask=True,
    )
    eph_a = BusV31SidecarWrapper(DualHookMoESidecar(sidecar_cfg), bus_cfg, name="ephemeral_a")
    eph_b = BusV31SidecarWrapper(DualHookMoESidecar(sidecar_cfg), bus_cfg, name="ephemeral_b")
    return eph_a, eph_b


class StaggeredEphemeralScheduler:
    """Manages 2x phase-staggered 4E top-1 Ephemeral Sidecar lifecycles (Carbon P0-5 & P0-6).

    Each slot runs for ``lifecycle_tokens`` global tokens (default 2.5B), with Slot A
    pre-offset by ``lifecycle_tokens // 2`` (1.25B) so Slot A and Slot B reset 180 degrees
    out of phase (never synchronously!). On every reset:
      - Re-initializes sidecar weights (w_down=0, w_up_engram ~ Orthogonal(1/sqrt(H)))
      - Resets active_steps=0 so beta(s) and 500-step LR warmup restart cleanly
      - Resets optional attached Tier-2 Engram table + Bloom filters
      - Clears the slot's dedicated AdamW optimizer state
      - Advances to the next non-quarantined mini-domain
    """

    def __init__(
        self,
        ephemeral_slots: Sequence[BusV31SidecarWrapper],
        *,
        domain_pool: Sequence[str] = DEFAULT_EPHEMERAL_DOMAINS,
        lifecycle_tokens: int = 2_500_000_000,
        use_active_tokens: bool = True,
        min_active_steps_before_reset: Optional[int] = None,
    ) -> None:
        if len(ephemeral_slots) != 2:
            raise ValueError(f"Expected exactly 2 staggered ephemeral slots, got {len(ephemeral_slots)}")
        if lifecycle_tokens <= 1:
            raise ValueError(f"lifecycle_tokens must be > 1, got {lifecycle_tokens}")
        if not domain_pool:
            raise ValueError("domain_pool must be non-empty")
        for dom in domain_pool:
            assert_domain_not_quarantined(dom, context="ephemeral domain_pool")

        self.slots = list(ephemeral_slots)
        self.domain_pool = tuple(domain_pool)
        self.lifecycle_tokens = int(lifecycle_tokens)
        self.use_active_tokens = bool(use_active_tokens)
        self.min_active_steps_before_reset = (
            int(min_active_steps_before_reset)
            if min_active_steps_before_reset is not None
            else None
        )
        self._next_domain_idx = 2 % len(self.domain_pool)

        # Phase-stagger Slot 0 by half a lifecycle so resets alternate every lifecycle/2!
        self.slot_states: List[EphemeralSlotState] = [
            EphemeralSlotState(
                slot_name=self.slots[0].name,
                domain=self.domain_pool[0],
                tokens_in_lifecycle=self.lifecycle_tokens // 2,
                reset_count=0,
            ),
            EphemeralSlotState(
                slot_name=self.slots[1].name,
                domain=self.domain_pool[1 % len(self.domain_pool)],
                tokens_in_lifecycle=0,
                reset_count=0,
            ),
        ]

    @torch.no_grad()
    def _reset_slot(
        self,
        slot_idx: int,
        optimizer: Optional[torch.optim.Optimizer] = None,
        engram: Optional[MultiHeadEngramTable] = None,
        *,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        reset_seed: Optional[int] = None,
    ) -> str:
        wrapper = self.slots[slot_idx]
        st = self.slot_states[slot_idx]
        gen = torch.Generator(device="cpu")
        seed_val = (
            int(reset_seed)
            if reset_seed is not None
            else (2026000 + slot_idx * 10_000 + st.reset_count + 1)
        )
        gen.manual_seed(seed_val)
        wrapper.reset_v31_parameters(generator=gen)
        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
            for p in wrapper.parameters():
                dist.broadcast(p.data, src=0, group=process_group)
            for b in wrapper.buffers():
                if b.dtype == torch.bool:
                    dist.broadcast(b.data.view(torch.uint8), src=0, group=process_group)
                elif b.dtype == torch.uint32:
                    dist.broadcast(b.data.view(torch.int32), src=0, group=process_group)
                else:
                    dist.broadcast(b.data, src=0, group=process_group)

        if optimizer is not None:
            optimizer.state.clear()
            # Carbon P0-3 fix: ZeroRedundancyOptimizer stores actual AdamW m_t/v_t in optimizer.optim.state!
            if isinstance(optimizer, ZeroRedundancyOptimizer):
                optimizer.optim.state.clear()

        if engram is not None:
            engram.unigram.reset_parameters(init_mode="zero", init_scale=engram.config.init_scale)
            for sub in engram._ng_subtables:
                sub.reset_parameters(init_mode="zero", init_scale=engram.config.init_scale)
            engram._ng_weight_i8.zero_()
            engram._ng_row_scale.fill_(
                max(float(engram.config.init_scale) / 64.0, engram._ng_subtables[0].min_row_scale)
            )
            engram._ng_ema_sq.zero_()
            engram._ng_row_steps.zero_()
            engram._ng_global_step.zero_()
            engram.zero_sparse_grad()
            for bloom in engram.bloom_filters.values():
                bloom.packed_counters.zero_()
                bloom._pending_obs_keys.clear()
            if engram.e_null is not None:
                engram.e_null.zero_()

        new_domain = self.domain_pool[self._next_domain_idx % len(self.domain_pool)]
        self._next_domain_idx += 1
        st.domain = new_domain
        st.reset_count += 1
        return new_domain

    def advance_global_tokens(
        self,
        delta_tokens: int,
        *,
        slot_optimizers: Optional[Sequence[Optional[torch.optim.Optimizer]]] = None,
        slot_engrams: Optional[Sequence[Optional[MultiHeadEngramTable]]] = None,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
    ) -> List[Tuple[int, str]]:
        """Advance global token counters and trigger staggered resets (preserving remainders)."""
        if delta_tokens < 0:
            raise ValueError(f"delta_tokens must be >= 0, got {delta_tokens}")
        events: List[Tuple[int, str]] = []
        for idx, st in enumerate(self.slot_states):
            st.tokens_in_lifecycle += int(delta_tokens)
            while st.tokens_in_lifecycle >= self.lifecycle_tokens:
                st.tokens_in_lifecycle -= self.lifecycle_tokens
                opt = slot_optimizers[idx] if slot_optimizers is not None else None
                eng = slot_engrams[idx] if slot_engrams is not None else None
                new_dom = self._reset_slot(
                    idx,
                    optimizer=opt,
                    engram=eng,
                    sync_ddp=sync_ddp,
                    process_group=process_group,
                )
                events.append((idx, new_dom))
        return events

    def min_active_steps_for_slot(self, slot_idx: int) -> int:
        """Minimum active steps a slot must complete before reset (default: 3x warmup_active_steps)."""
        if self.min_active_steps_before_reset is not None:
            return self.min_active_steps_before_reset
        return 3 * int(self.slots[slot_idx].bus_config.warmup_active_steps)

    def advance_active_slot_tokens(
        self,
        slot_delta_tokens: Dict[str, int],
        *,
        slot_optimizers: Optional[Sequence[Optional[torch.optim.Optimizer]]] = None,
        slot_engrams: Optional[Sequence[Optional[MultiHeadEngramTable]]] = None,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
    ) -> List[Tuple[int, str]]:
        """Gate E3-v3 Fix 2: Drive resets strictly from per-slot active ephemeral tokens.

        Guarantees every ephemeral slot reaches ``>= min_active_steps_for_slot``
        (default ``3 * warmup_active_steps``) before resetting, preventing premature
        resets while ``beta(s) < 1.0``.
        """
        events: List[Tuple[int, str]] = []
        for idx, st in enumerate(self.slot_states):
            dt = int(slot_delta_tokens.get(st.slot_name, 0))
            if dt < 0:
                raise ValueError(f"Negative active token delta for {st.slot_name}: {dt}")
            st.tokens_in_lifecycle += dt
            min_steps = self.min_active_steps_for_slot(idx)
            cur_active_steps = int(self.slots[idx]._active_steps_int)
            if st.tokens_in_lifecycle >= self.lifecycle_tokens and cur_active_steps >= min_steps:
                st.tokens_in_lifecycle = 0
                opt = slot_optimizers[idx] if slot_optimizers is not None else None
                eng = slot_engrams[idx] if slot_engrams is not None else None
                new_dom = self._reset_slot(
                    idx,
                    optimizer=opt,
                    engram=eng,
                    sync_ddp=sync_ddp,
                    process_group=process_group,
                )
                events.append((idx, new_dom))
        return events

    def select_slot_for_step(self, global_step: int) -> int:
        """Alternating deterministic slot selection (balances active updates across both slots)."""
        return int(global_step) % 2

    def domain_for_slot_name(self, slot_name: str) -> Optional[str]:
        for st in self.slot_states:
            if st.slot_name == slot_name:
                return st.domain
        return None

    def state_dict(self) -> Dict[str, object]:
        return {
            "lifecycle_tokens": self.lifecycle_tokens,
            "use_active_tokens": self.use_active_tokens,
            "min_active_steps_before_reset": self.min_active_steps_before_reset,
            "domain_pool": list(self.domain_pool),
            "next_domain_idx": self._next_domain_idx,
            "slot_states": [
                {
                    "slot_name": st.slot_name,
                    "domain": st.domain,
                    "tokens_in_lifecycle": st.tokens_in_lifecycle,
                    "reset_count": st.reset_count,
                }
                for st in self.slot_states
            ],
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.lifecycle_tokens = int(state["lifecycle_tokens"])
        if "use_active_tokens" in state:
            self.use_active_tokens = bool(state["use_active_tokens"])
        if "min_active_steps_before_reset" in state:
            val = state["min_active_steps_before_reset"]
            self.min_active_steps_before_reset = int(val) if val is not None else None
        if "domain_pool" in state:
            loaded_pool = tuple(str(d) for d in state["domain_pool"])
            for dom in loaded_pool:
                assert_domain_not_quarantined(dom, context="checkpoint ephemeral domain_pool")
            self.domain_pool = loaded_pool
        self._next_domain_idx = int(state["next_domain_idx"])
        loaded_states = state["slot_states"]
        if len(loaded_states) != len(self.slot_states):
            raise ValueError("Mismatched ephemeral slot_states count in checkpoint")
        for st, src in zip(self.slot_states, loaded_states):
            st.slot_name = str(src["slot_name"])
            st.domain = str(src["domain"])
            st.tokens_in_lifecycle = int(src["tokens_in_lifecycle"])
            st.reset_count = int(src["reset_count"])


# ---------------------------------------------------------------------------
# 7. Causal User-Turn K=8 Spherical EMA CAST Router + Static DDP Dispatch (P0-7)
# ---------------------------------------------------------------------------


class CausalTurnCastRouter(nn.Module):
    """Carbon P0-7 Causal User-Turn K=8 Spherical EMA CAST Router (Gate E4a hardened).

    Key invariants:
      - Pools ``h0.detach()`` strictly over ``is_user_prompt == True`` tokens per
        ``turn_id`` via ``scatter_add_`` (100% causal: zero assistant-token leakage,
        bit-identical to C++ turn-prefill routing!).
      - Gate E4a anisotropy fix: maintains a calibrated/EMA Universal-Core mean vector
        ``mu_dev`` (``[H]``) + ``has_mu_dev`` bool buffer and subtracts ``mu_dev`` from
        pooled ``h0`` BEFORE L2-normalization whenever ``has_mu_dev`` is True (both
        during prototype updates and live routing!), collapsing Layer-0 anisotropy cones.
      - Gate E4a continuation-window fix: when a document continuation window/turn has
        zero ``is_user_prompt`` tokens (``counts == 0``), carries previous turn weights
        (if provided via ``prev_weights``) OR falls back cleanly to the causal turn
        prefix (``rel_pos < min(continuation_prefix_len, S)``, default 64) rather than
        dropping routing weights to zero.
      - Represents each pack by ``K = 8`` L2-normalized spherical EMA sub-prototypes
        (updated via ``update_prototypes_ema``, zero routing gradient into ``prelude_0``).
      - Applies calibrated negative-anchor thresholds ``tau_p`` and null/abstinence
        slack ``tau_slack > 0``: on pure Universal Core chat (a_{m,p} == 0), outputs
        exact ``w_{m,p} = 0`` (100% standalone Core 0).
    """

    def __init__(
        self,
        hidden_size: int,
        num_packs: int,
        *,
        num_sub_prototypes: int = 8,
        top_k: int = 2,
        ema_decay: float = 0.995,
        init_tau: float = 0.25,
        tau_slack: float = 0.10,
        eps: float = 1e-6,
        anchor_buffer_size: int = 512,
        mu_dev_ema_decay: float = 0.99,
        continuation_prefix_len: int = 64,
        continuation_prefix_fallback: bool = True,
    ) -> None:
        super().__init__()
        if num_packs < 1:
            raise ValueError("num_packs must be >= 1")
        if num_sub_prototypes < 1:
            raise ValueError("num_sub_prototypes must be >= 1")
        if top_k not in (1, 2):
            raise ValueError(f"top_k must be 1 or 2, got {top_k}")
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay}")
        if not (0.0 < mu_dev_ema_decay < 1.0):
            raise ValueError(f"mu_dev_ema_decay must be in (0, 1), got {mu_dev_ema_decay}")
        if tau_slack <= 0.0:
            raise ValueError(f"tau_slack must be > 0, got {tau_slack}")
        if continuation_prefix_len < 0:
            raise ValueError(f"continuation_prefix_len must be >= 0, got {continuation_prefix_len}")

        self.hidden_size = int(hidden_size)
        self.num_packs = int(num_packs)
        self.num_sub_prototypes = int(num_sub_prototypes)
        self.top_k = min(int(top_k), self.num_packs)
        self.ema_decay = float(ema_decay)
        self.mu_dev_ema_decay = float(mu_dev_ema_decay)
        self.tau_slack = float(tau_slack)
        self.eps = float(eps)
        self.anchor_buffer_size = max(16, int(anchor_buffer_size))
        self.continuation_prefix_len = int(continuation_prefix_len)
        self.continuation_prefix_fallback = bool(continuation_prefix_fallback)

        # Strictly FP32 non-grad buffers (never receives backprop from trunk or sidecar!)
        init_p = F.normalize(torch.randn(num_packs, num_sub_prototypes, hidden_size), dim=-1)
        self.register_buffer("prototypes", init_p.to(torch.float32))
        self.register_buffer("tau_p", torch.full((num_packs,), float(init_tau), dtype=torch.float32))
        self.register_buffer(
            "proto_seeded", torch.zeros((num_packs, num_sub_prototypes), dtype=torch.bool)
        )
        # Gate E4a anisotropy fix: Universal-Core Layer-0 mean vector (zeros -> legacy compatible!)
        self.register_buffer("mu_dev", torch.zeros((hidden_size,), dtype=torch.float32))
        self.register_buffer("has_mu_dev", torch.zeros((), dtype=torch.bool))
        # Checkpointed Universal Core negative-anchor ring buffer for auto-calibrating tau_p (P0-7)
        self.register_buffer(
            "universal_anchor_buf",
            torch.zeros((self.anchor_buffer_size, hidden_size), dtype=torch.float32),
        )
        self.register_buffer("universal_anchor_count", torch.zeros((), dtype=torch.int64))
        self.register_buffer("universal_anchor_cursor", torch.zeros((), dtype=torch.int64))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Backward-compatible loader allowing legacy checkpoints without ``mu_dev``/``has_mu_dev``."""
        mu_key = prefix + "mu_dev"
        has_key = prefix + "has_mu_dev"
        legacy_missing_mu = mu_key not in state_dict
        legacy_missing_has = has_key not in state_dict
        before_missing = len(missing_keys)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if legacy_missing_mu:
            self.mu_dev.zero_()
        if legacy_missing_has:
            self.has_mu_dev.fill_(False)
        if legacy_missing_mu or legacy_missing_has:
            drop = set()
            if legacy_missing_mu:
                drop.add(mu_key)
            if legacy_missing_has:
                drop.add(has_key)
            missing_keys[before_missing:] = [k for k in missing_keys[before_missing:] if k not in drop]

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self.prototypes.dtype != torch.float32:
            self._buffers["prototypes"] = self.prototypes.to(dtype=torch.float32)
        if self.tau_p.dtype != torch.float32:
            self._buffers["tau_p"] = self.tau_p.to(dtype=torch.float32)
        if self.proto_seeded.dtype != torch.bool:
            self._buffers["proto_seeded"] = self.proto_seeded.to(dtype=torch.bool)
        if self.mu_dev.dtype != torch.float32:
            self._buffers["mu_dev"] = self.mu_dev.to(dtype=torch.float32)
        if self.has_mu_dev.dtype != torch.bool:
            self._buffers["has_mu_dev"] = self.has_mu_dev.to(dtype=torch.bool)
        if self.universal_anchor_buf.dtype != torch.float32:
            self._buffers["universal_anchor_buf"] = self.universal_anchor_buf.to(dtype=torch.float32)
        if self.universal_anchor_count.dtype != torch.int64:
            self._buffers["universal_anchor_count"] = self.universal_anchor_count.to(dtype=torch.int64)
        if self.universal_anchor_cursor.dtype != torch.int64:
            self._buffers["universal_anchor_cursor"] = self.universal_anchor_cursor.to(dtype=torch.int64)
        return res

    @torch.no_grad()
    def broadcast_ddp(self, process_group: Optional[object] = None) -> None:
        """Broadcast all CAST router buffers from rank 0 so all DDP ranks stay identical."""
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size(process_group) <= 1:
            return
        for buf in self.buffers():
            if buf.dtype == torch.bool:
                dist.broadcast(buf.data.view(torch.uint8), src=0, group=process_group)
            elif buf.dtype == torch.uint32:
                dist.broadcast(buf.data.view(torch.int32), src=0, group=process_group)
            else:
                dist.broadcast(buf.data, src=0, group=process_group)

    @torch.no_grad()
    def center_and_normalize(
        self,
        raw_vecs: torch.Tensor,
        *,
        apply_centering: bool = True,
    ) -> torch.Tensor:
        """Subtract ``mu_dev`` (when ``has_mu_dev`` is True) and L2-normalize in FP32."""
        device = raw_vecs.device
        x_f = raw_vecs.detach().to(dtype=torch.float32)
        if apply_centering and bool(self.has_mu_dev.item()):
            mu = self.mu_dev.to(device=device, dtype=torch.float32)
            x_f = x_f - mu
        norm = x_f.norm(dim=-1, keepdim=True)
        return torch.where(norm > 1e-12, x_f / (norm + self.eps), torch.zeros_like(x_f))

    @torch.no_grad()
    def update_mu_dev_ema(
        self,
        raw_h: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        lat_slot_mask: Optional[torch.Tensor] = None,
        ema_decay: Optional[float] = None,
        replace: bool = False,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
    ) -> int:
        """Update running Universal-Core mean vector ``mu_dev`` from raw uncentered ``h0`` vectors.

        Excludes ``lat_slot_mask == True`` positions (Bus ABI v1 Claim 1) so continuous
        visual/audio latent carriers can NEVER hijack text CAST mean-centering!
        """
        device = self.mu_dev.device
        x_f = raw_h.detach().to(device=device, dtype=torch.float32)
        if x_f.ndim == 3:
            bsz, seq_len, hidden = x_f.shape
            x_flat = x_f.reshape(bsz * seq_len, hidden)
            m_flat = (
                valid_mask.to(device=device, dtype=torch.bool).reshape(bsz * seq_len)
                if valid_mask is not None
                else (x_flat.norm(dim=-1) > 1e-6)
            )
            if lat_slot_mask is not None:
                m_flat = m_flat & (~lat_slot_mask.to(device=device, dtype=torch.bool).reshape(bsz * seq_len))
        elif x_f.ndim == 2:
            x_flat = x_f
            m_flat = (
                valid_mask.to(device=device, dtype=torch.bool).reshape(-1)
                if valid_mask is not None
                else (x_flat.norm(dim=-1) > 1e-6)
            )
            if lat_slot_mask is not None:
                m_flat = m_flat & (~lat_slot_mask.to(device=device, dtype=torch.bool).reshape(-1))
        else:
            raise ValueError(f"Expected 2D [N, H] or 3D [B, S, H] raw_h, got {tuple(x_f.shape)}")

        valid_vecs = x_flat[m_flat & (x_flat.norm(dim=-1) > 1e-6)]
        local_count = int(valid_vecs.shape[0])
        local_sum = (
            valid_vecs.sum(dim=0)
            if local_count > 0
            else torch.zeros((self.hidden_size,), dtype=torch.float32, device=device)
        )

        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
            cnt_t = torch.tensor([local_count], dtype=torch.int64, device=device)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM, group=process_group)
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=process_group)
            total_count = int(cnt_t.item())
        else:
            total_count = local_count

        if total_count <= 0:
            return 0

        batch_mean = local_sum / float(total_count)
        if replace or not bool(self.has_mu_dev.item()):
            self.mu_dev.copy_(batch_mean)
            self.has_mu_dev.fill_(True)
        else:
            decay = self.mu_dev_ema_decay if ema_decay is None else float(ema_decay)
            self.mu_dev.mul_(decay).add_(batch_mean, alpha=(1.0 - decay))
        return total_count

    @torch.no_grad()
    def pool_user_turns_raw(
        self,
        h0: torch.Tensor,
        turn_ids: torch.Tensor,
        is_user_prompt: torch.Tensor,
        *,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        lat_slot_mask: Optional[torch.Tensor] = None,
        continuation_prefix_fallback: Optional[bool] = None,
        fallback_prefix_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Causal scatter_add_ pooling returning UNCENTERED raw turn means ``[M, H]``.

        For any valid turn with zero ``is_user_prompt`` tokens (document continuation
        window), falls back to pooling that turn's causal prefix
        (``rel_pos < min(prefix_len, S)``, excluding ``bos_or_sys_mask`` and
        ``lat_slot_mask``) when ``continuation_prefix_fallback`` is enabled.
        """
        if h0.ndim != 3:
            raise ValueError(f"Expected 3D h0 [B, S, H], got {tuple(h0.shape)}")
        bsz, seq_len, hidden = h0.shape
        if turn_ids.shape != (bsz, seq_len) or is_user_prompt.shape != (bsz, seq_len):
            raise ValueError("turn_ids and is_user_prompt must match h0[:2] shape [B, S]")

        device = h0.device
        h0_det = h0.detach().float()
        t_i64 = turn_ids.to(device=device, dtype=torch.int64)
        valid_turn = t_i64 >= 0
        t_safe = t_i64.clamp(min=0)
        max_turns = int(t_safe.max().item()) + 1 if seq_len > 0 else 1
        total_turns = bsz * max_turns

        batch_off = torch.arange(bsz, dtype=torch.int64, device=device).unsqueeze(1) * max_turns
        flat_gid = (batch_off + t_safe).reshape(-1)  # [B * S]

        non_lat_flat: Optional[torch.Tensor] = (
            ~lat_slot_mask.to(device=device, dtype=torch.bool).reshape(-1)
            if lat_slot_mask is not None
            else None
        )

        u_mask = (is_user_prompt.to(device=device, dtype=torch.bool) & valid_turn).reshape(-1)
        if non_lat_flat is not None:
            u_mask = u_mask & non_lat_flat
        counts = torch.zeros((total_turns,), dtype=torch.float32, device=device)
        counts.scatter_add_(0, flat_gid, u_mask.float())

        # Gate E4a continuation-window causal prefix fallback for turns with counts == 0
        use_fb = (
            self.continuation_prefix_fallback
            if continuation_prefix_fallback is None
            else bool(continuation_prefix_fallback)
        )
        eff_prefix = (
            int(fallback_prefix_len)
            if fallback_prefix_len is not None
            else (self.continuation_prefix_len if use_fb else 0)
        )
        if use_fb and eff_prefix > 0 and seq_len > 0:
            turn_needs_fb = counts == 0.0
            if bool(turn_needs_fb.any()):
                tok_needs_fb = turn_needs_fb[flat_gid] & valid_turn.reshape(-1)
                if non_lat_flat is not None:
                    tok_needs_fb = tok_needs_fb & non_lat_flat
                if bool(tok_needs_fb.any()):
                    pos_flat = (
                        torch.arange(seq_len, dtype=torch.int64, device=device)
                        .unsqueeze(0)
                        .expand(bsz, seq_len)
                        .reshape(-1)
                    )
                    valid_flat = valid_turn.reshape(-1)
                    if non_lat_flat is not None:
                        valid_flat = valid_flat & non_lat_flat
                    turn_start = torch.full((total_turns,), seq_len, dtype=torch.int64, device=device)
                    turn_start.scatter_reduce_(
                        0,
                        flat_gid[valid_flat],
                        pos_flat[valid_flat],
                        reduce="amin",
                        include_self=True,
                    )
                    rel_pos = pos_flat - turn_start[flat_gid]
                    fb_tok = tok_needs_fb & (rel_pos >= 0) & (rel_pos < eff_prefix)
                    if bos_or_sys_mask is not None:
                        non_bos_flat = ~bos_or_sys_mask.to(device=device, dtype=torch.bool).reshape(-1)
                        fb_tok = fb_tok & non_bos_flat
                    u_mask = u_mask | fb_tok
                    counts = torch.zeros((total_turns,), dtype=torch.float32, device=device)
                    counts.scatter_add_(0, flat_gid, u_mask.float())

        flat_h = h0_det.reshape(-1, hidden) * u_mask.float().unsqueeze(-1)
        sum_h = torch.zeros((total_turns, hidden), dtype=torch.float32, device=device)
        sum_h.scatter_add_(0, flat_gid.unsqueeze(-1).expand(-1, hidden), flat_h)
        mean_h = torch.where(
            (counts > 0.0).unsqueeze(-1),
            sum_h / counts.clamp(min=1.0).unsqueeze(-1),
            torch.zeros_like(sum_h),
        )
        return mean_h, counts, flat_gid, max_turns

    @torch.no_grad()
    def pool_user_turns_causal(
        self,
        h0: torch.Tensor,
        turn_ids: torch.Tensor,
        is_user_prompt: torch.Tensor,
        *,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        lat_slot_mask: Optional[torch.Tensor] = None,
        continuation_prefix_fallback: Optional[bool] = None,
        fallback_prefix_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Causal scatter_add_ pooling over ``is_user_prompt`` tokens per ``(b, turn_id)``.

        Applies Gate E4a mean-centering (``mean_h - mu_dev``) BEFORE L2-normalization
        whenever ``has_mu_dev`` is True, strictly excluding ``lat_slot_mask`` tokens!

        Returns:
            ``(h_hat [M, H], counts [M], flat_gid [B*S], max_turns_per_seq)``
            where ``M = B * max_turns_per_seq``.
        """
        mean_h, counts, flat_gid, max_turns = self.pool_user_turns_raw(
            h0,
            turn_ids,
            is_user_prompt,
            bos_or_sys_mask=bos_or_sys_mask,
            lat_slot_mask=lat_slot_mask,
            continuation_prefix_fallback=continuation_prefix_fallback,
            fallback_prefix_len=fallback_prefix_len,
        )
        centered = mean_h
        if bool(self.has_mu_dev.item()):
            mu = self.mu_dev.to(device=mean_h.device, dtype=torch.float32).unsqueeze(0)
            centered = mean_h - mu
        norm_h = centered.norm(dim=-1, keepdim=True)
        h_hat = torch.where(
            (counts > 0.0).unsqueeze(-1),
            centered / (norm_h + self.eps),
            torch.zeros_like(centered),
        )
        return h_hat, counts, flat_gid, max_turns

    @staticmethod
    @torch.no_grad()
    def extract_carry_weights(
        w_tok: torch.Tensor,
        turn_ids: torch.Tensor,
        *,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract the active document turn weight ``[B, P]`` at the end of a window for carry."""
        bsz, seq_len, num_packs = w_tok.shape
        device = w_tok.device
        out = torch.zeros((bsz, num_packs), dtype=torch.float32, device=device)
        if seq_len == 0:
            return out
        valid = turn_ids.to(device=device) >= 0
        if bos_or_sys_mask is not None:
            valid = valid & (~bos_or_sys_mask.to(device=device, dtype=torch.bool))
        pos = torch.arange(seq_len, dtype=torch.int64, device=device).unsqueeze(0).expand(bsz, seq_len)
        last_pos = torch.where(valid, pos, torch.full_like(pos, -1)).max(dim=1).values
        has_valid = last_pos >= 0
        safe_pos = last_pos.clamp(min=0)
        b_idx = torch.arange(bsz, dtype=torch.int64, device=device)
        gathered = w_tok[b_idx, safe_pos].float()
        return torch.where(has_valid.unsqueeze(-1), gathered, out)

    @torch.no_grad()
    def forward(
        self,
        h0: torch.Tensor,
        turn_ids: torch.Tensor,
        is_user_prompt: torch.Tensor,
        *,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        lat_slot_mask: Optional[torch.Tensor] = None,
        prev_weights: Optional[torch.Tensor] = None,
        continuation_prefix_fallback: Optional[bool] = None,
        fallback_prefix_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute causal per-token pack routing weights ``[B, S, P]`` and turn vectors ``[M, H]``.

        Continuation-window handling (Gate E4a):
          - If ``prev_weights`` (``[B, P]`` or ``[P]``) is supplied, any valid turn with
            zero ``is_user_prompt`` tokens carries ``prev_weights[b]`` directly (zero
            lookahead, exact multi-window document state carry!).
          - Otherwise, if ``continuation_prefix_fallback`` is True (default), turns with
            zero ``is_user_prompt`` tokens pool their causal prefix
            (``rel_pos < min(continuation_prefix_len, S)``, default 64).
        """
        bsz, seq_len, _ = h0.shape
        use_carry = prev_weights is not None
        h_hat, counts, flat_gid, max_turns = self.pool_user_turns_causal(
            h0,
            turn_ids,
            is_user_prompt,
            bos_or_sys_mask=bos_or_sys_mask,
            lat_slot_mask=lat_slot_mask,
            continuation_prefix_fallback=(False if use_carry else continuation_prefix_fallback),
            fallback_prefix_len=fallback_prefix_len,
        )

        c_hat = F.normalize(self.prototypes.float(), dim=-1, eps=self.eps)  # [P, K, H]
        # sims[m, p, k] = <h_hat[m], c_hat[p, k]>
        sims = torch.einsum("mh,pkh->mpk", h_hat, c_hat)
        s_mp = sims.max(dim=-1).values  # [M, P]
        # Zero out turns with 0 user prompt tokens (carried below if prev_weights is provided)
        s_mp = torch.where((counts > 0.0).unsqueeze(-1), s_mp, torch.zeros_like(s_mp))

        a_mp = F.relu(s_mp - self.tau_p.unsqueeze(0))  # [M, P]

        # Keep Top-k (1 or 2) positive activations per turn
        if self.top_k < self.num_packs:
            top_vals, top_idx = torch.topk(a_mp, k=self.top_k, dim=-1)
            a_top = torch.zeros_like(a_mp)
            a_top.scatter_(1, top_idx, top_vals)
        else:
            a_top = a_mp

        denom = a_top.sum(dim=-1, keepdim=True) + self.tau_slack
        w_turn = a_top / denom  # [M, P], sum <= 1.0, exact 0.0 when a_top == 0!

        if use_carry:
            pw = prev_weights.detach().to(device=h0.device, dtype=torch.float32)  # type: ignore[union-attr]
            if pw.ndim == 1:
                if pw.shape[0] != self.num_packs:
                    raise ValueError(f"prev_weights shape {tuple(pw.shape)} != ({self.num_packs},)")
                pw = pw.unsqueeze(0).expand(bsz, self.num_packs)
            elif pw.ndim == 2:
                if pw.shape != (bsz, self.num_packs):
                    raise ValueError(f"prev_weights shape {tuple(pw.shape)} != {(bsz, self.num_packs)}")
            else:
                raise ValueError(f"prev_weights must be 1D [P] or 2D [B, P], got {tuple(pw.shape)}")
            pw_turns = pw.unsqueeze(1).expand(bsz, max_turns, self.num_packs).reshape(
                bsz * max_turns, self.num_packs
            )
            w_turn = torch.where((counts > 0.0).unsqueeze(-1), w_turn, pw_turns)

        # Broadcast turn weights to all user + assistant tokens in each turn
        w_tok = w_turn[flat_gid].view(bsz, seq_len, self.num_packs)
        # Zero out invalid turn_ids (< 0) and <bos>/system tokens
        valid_tok = (turn_ids.to(device=h0.device) >= 0).unsqueeze(-1)
        w_tok = torch.where(valid_tok, w_tok, torch.zeros_like(w_tok))
        if bos_or_sys_mask is not None:
            m = bos_or_sys_mask.to(device=h0.device, dtype=torch.bool).unsqueeze(-1)
            w_tok = torch.where(m, torch.zeros_like(w_tok), w_tok)
        return w_tok, h_hat

    @torch.no_grad()
    def calibrate_from_negatives(
        self,
        neg_h: torch.Tensor,
        *,
        turn_ids: Optional[torch.Tensor] = None,
        is_user_prompt: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        quantile: float = 0.80,
        update_mu_dev: bool = True,
        replace_mu_dev: bool = True,
        record_anchors: bool = True,
        calibrate_tau: bool = True,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        """Calibrate ``mu_dev`` (and optionally anchor buffer + ``tau_p``) from raw Universal Core ``h0``.

        Accepts either raw pooled turn means ``[M, H]`` OR raw token activations ``[B, S, H]``
        (with optional ``turn_ids`` + ``is_user_prompt`` for causal turn pooling).
        """
        device = self.prototypes.device
        if neg_h.ndim == 3 and turn_ids is not None and is_user_prompt is not None:
            raw_vecs, counts, _, _ = self.pool_user_turns_raw(
                neg_h,
                turn_ids,
                is_user_prompt,
                bos_or_sys_mask=bos_or_sys_mask,
            )
            eff_mask = counts > 0.0
            if valid_mask is not None:
                eff_mask = eff_mask & valid_mask.to(device=raw_vecs.device, dtype=torch.bool).reshape(-1)
            raw_vecs = raw_vecs[eff_mask].to(device=device, dtype=torch.float32)
        elif neg_h.ndim == 3:
            flat = neg_h.detach().to(device=device, dtype=torch.float32).reshape(-1, self.hidden_size)
            if valid_mask is not None:
                flat = flat[valid_mask.to(device=device, dtype=torch.bool).reshape(-1)]
            raw_vecs = flat[flat.norm(dim=-1) > 1e-6]
        elif neg_h.ndim == 2:
            flat = neg_h.detach().to(device=device, dtype=torch.float32)
            if valid_mask is not None:
                flat = flat[valid_mask.to(device=device, dtype=torch.bool).reshape(-1)]
            raw_vecs = flat[flat.norm(dim=-1) > 1e-6]
        else:
            raise ValueError(f"Expected 2D [M, H] or 3D [B, S, H] neg_h, got {tuple(neg_h.shape)}")

        if update_mu_dev:
            self.update_mu_dev_ema(
                raw_vecs,
                replace=replace_mu_dev,
                sync_ddp=sync_ddp,
                process_group=process_group,
            )

        u_hat = self.center_and_normalize(raw_vecs, apply_centering=True)
        if record_anchors:
            if replace_mu_dev:
                self.universal_anchor_buf.zero_()
                self.universal_anchor_count.zero_()
                self.universal_anchor_cursor.zero_()
            self.record_universal_anchors(
                u_hat,
                auto_calibrate=calibrate_tau,
                min_anchors_for_calibration=1,
                quantile=quantile,
                sync_ddp=sync_ddp,
                process_group=process_group,
                center_before_norm=False,
            )
        elif calibrate_tau:
            self.calibrate_null_thresholds(u_hat, quantile=quantile, center_before_norm=False)
        return self.tau_p

    @torch.no_grad()
    def record_universal_anchors(
        self,
        h_hat: torch.Tensor,
        valid_turn_mask: Optional[torch.Tensor] = None,
        *,
        auto_calibrate: bool = True,
        min_anchors_for_calibration: int = 8,
        quantile: float = 0.80,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        center_before_norm: bool = False,
    ) -> int:
        """Record Universal Core negative-anchor turn vectors and optionally recalibrate tau_p."""
        device = self.prototypes.device
        raw_in = h_hat.detach().to(device=device, dtype=torch.float32)
        if center_before_norm:
            h_f = self.center_and_normalize(raw_in, apply_centering=True)
        else:
            h_f = F.normalize(raw_in, dim=-1, eps=self.eps)
        mask = h_f.norm(dim=-1) > 1e-4
        if valid_turn_mask is not None:
            mask = mask & valid_turn_mask.to(device=device, dtype=torch.bool)
        u_vecs = h_f[mask]

        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
            gathered: List[Optional[torch.Tensor]] = [None for _ in range(dist.get_world_size(process_group))]
            dist.all_gather_object(gathered, u_vecs.cpu(), group=process_group)
            non_empty = [g.to(device) for g in gathered if g is not None and g.numel() > 0]
            u_vecs = torch.cat(non_empty, dim=0) if non_empty else u_vecs[:0]

        n_new = int(u_vecs.shape[0])
        if n_new > 0:
            cap = self.anchor_buffer_size
            cur = int(self.universal_anchor_cursor.item())
            if n_new >= cap:
                self.universal_anchor_buf.copy_(u_vecs[-cap:])
                cur = 0
                cnt = cap
            else:
                end = cur + n_new
                if end <= cap:
                    self.universal_anchor_buf[cur:end].copy_(u_vecs)
                else:
                    first = cap - cur
                    self.universal_anchor_buf[cur:cap].copy_(u_vecs[:first])
                    self.universal_anchor_buf[0 : n_new - first].copy_(u_vecs[first:])
                cur = end % cap
                cnt = min(cap, int(self.universal_anchor_count.item()) + n_new)
            self.universal_anchor_cursor.fill_(cur)
            self.universal_anchor_count.fill_(cnt)

            if auto_calibrate and cnt >= min_anchors_for_calibration:
                self.calibrate_null_thresholds(
                    self.universal_anchor_buf[:cnt], quantile=quantile, center_before_norm=False
                )
        return n_new

    @torch.no_grad()
    def update_prototypes_ema(
        self,
        h_hat: torch.Tensor,
        pack_labels: torch.Tensor,
        valid_turn_mask: Optional[torch.Tensor] = None,
        *,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        center_before_norm: bool = False,
    ) -> int:
        """Online spherical EMA update (mu=0.995) of K=8 sub-prototypes (DDP-synchronized & vectorized).

        Note: vectors returned by ``pool_user_turns_causal`` are ALREADY centered by
        ``mu_dev`` and L2-normalized. Pass ``center_before_norm=True`` only when passing
        raw uncentered activations directly.
        """
        device = self.prototypes.device
        raw_in = h_hat.detach().to(device=device, dtype=torch.float32)
        if center_before_norm:
            h_f = self.center_and_normalize(raw_in, apply_centering=True)
        else:
            h_f = F.normalize(raw_in, dim=-1, eps=self.eps)
        labels = pack_labels.to(device=device, dtype=torch.int64)
        mask = (labels >= 0) & (labels < self.num_packs) & (h_f.norm(dim=-1) > 1e-4)
        if valid_turn_mask is not None:
            mask = mask & valid_turn_mask.to(device=device, dtype=torch.bool)

        h_valid = h_f[mask]
        l_valid = labels[mask]

        # Synchronize across DDP ranks so every rank seeds/updates K=8 sub-prototypes bit-identically!
        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
            gathered: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
                None for _ in range(dist.get_world_size(process_group))
            ]
            dist.all_gather_object(gathered, (h_valid.cpu(), l_valid.cpu()), group=process_group)
            h_parts = [g[0].to(device) for g in gathered if g is not None and g[0].numel() > 0]
            l_parts = [g[1].to(device) for g in gathered if g is not None and g[1].numel() > 0]
            if h_parts:
                h_valid = torch.cat(h_parts, dim=0)
                l_valid = torch.cat(l_parts, dim=0)
            else:
                return 0

        if h_valid.shape[0] == 0:
            return 0

        updated_turns = 0
        mu = self.ema_decay
        for p in range(self.num_packs):
            p_vecs = h_valid[l_valid == p]
            n_p = int(p_vecs.shape[0])
            if n_p == 0:
                continue
            updated_turns += n_p

            # Seed any uninitialized sub-prototypes cleanly first (at most K=8 times per pack).
            idx_start = 0
            if not bool(self.proto_seeded[p].all().item()):
                unseeded = (~self.proto_seeded[p]).nonzero(as_tuple=False).squeeze(-1)
                n_seed = min(int(unseeded.numel()), n_p)
                self.prototypes[p, unseeded[:n_seed]].copy_(p_vecs[:n_seed])
                self.proto_seeded[p, unseeded[:n_seed]] = True
                idx_start = n_seed

            rem = p_vecs[idx_start:]
            if rem.shape[0] == 0:
                continue

            # Vectorized batched nearest-prototype EMA update (zero per-vector host syncs!)
            c_p = F.normalize(self.prototypes[p], dim=-1, eps=self.eps)  # [K, H]
            assign = torch.argmax(rem @ c_p.transpose(0, 1), dim=-1)  # [N_rem]
            counts_k = torch.bincount(assign, minlength=self.num_sub_prototypes).to(torch.float32)
            sums_k = torch.zeros_like(c_p)
            sums_k.scatter_add_(0, assign.unsqueeze(-1).expand(-1, self.hidden_size), rem)
            active_k = counts_k > 0.0
            means_k = sums_k / counts_k.clamp(min=1.0).unsqueeze(-1)
            # Apply mu^n_k spherical EMA equivalent for batch of n_k turns assigned to slot k
            decay_k = (mu ** counts_k).unsqueeze(-1)
            blended = F.normalize(decay_k * c_p + (1.0 - decay_k) * means_k, dim=-1, eps=self.eps)
            self.prototypes[p].copy_(torch.where(active_k.unsqueeze(-1), blended, c_p))
        return updated_turns

    @torch.no_grad()
    def calibrate_null_thresholds(
        self,
        universal_h_hat: torch.Tensor,
        *,
        quantile: float = 0.80,
        center_before_norm: bool = False,
    ) -> torch.Tensor:
        """Calibrate per-pack negative-anchor threshold tau_p on Universal Core turns."""
        if universal_h_hat.numel() == 0:
            return self.tau_p
        device = self.prototypes.device
        raw_in = universal_h_hat.detach().to(device=device, dtype=torch.float32)
        if center_before_norm:
            u = self.center_and_normalize(raw_in, apply_centering=True)
        else:
            u = F.normalize(raw_in, dim=-1, eps=self.eps)
        valid = u.norm(dim=-1) > 1e-4
        u = u[valid]
        if u.shape[0] == 0:
            return self.tau_p
        c_hat = F.normalize(self.prototypes.float(), dim=-1, eps=self.eps)
        sims = torch.einsum("mh,pkh->mpk", u, c_hat).max(dim=-1).values  # [M_u, P]
        q_vals = torch.quantile(sims, q=float(quantile), dim=0)
        self.tau_p.copy_(q_vals.to(torch.float32))
        return self.tau_p

    def export_cast_prototype_f32(self) -> Dict[str, torch.Tensor]:
        """Export standalone FP32 prototype bundle for ``.omnipack`` ``cast_prototype.f32``."""
        return {
            "prototypes_f32": F.normalize(self.prototypes.detach().float(), dim=-1, eps=self.eps).cpu(),
            "tau_p_f32": self.tau_p.detach().float().cpu(),
            "tau_slack_f32": torch.tensor(self.tau_slack, dtype=torch.float32),
            "mu_dev_f32": self.mu_dev.detach().float().cpu(),
            "has_mu_dev": self.has_mu_dev.detach().cpu(),
        }


class StaticMultiPackBusDispatcher(nn.Module):
    """Carbon P0-7 DDP-deadlock-free static all-pack token-masked bus dispatcher.

    Loops deterministically over ALL packs in identical order on every DDP rank.
    Dispatches ONLY tokens with ``w_{n,p} > 0``; when a pack receives 0 tokens on a
    rank, runs a 0.0-multiplied 1-token dummy pass (with ``update_stats=False``) so
    RCCL/Gloo DDP ``all_reduce`` sees an identical gradient bucket order across ranks!
    """

    def __init__(
        self,
        pack_wrappers: Sequence[BusV31SidecarWrapper],
        *,
        tau_core: float = 0.50,
        tau_coda: float = 0.65,
        enable_rms_clamp: bool = True,
        enforce_bos_sys_zero_mask: bool = True,
        energy_conserving_mix: bool = False,
    ) -> None:
        super().__init__()
        if not pack_wrappers:
            raise ValueError("pack_wrappers must be non-empty")
        self.packs = nn.ModuleList(pack_wrappers)
        self.abi = pack_wrappers[0].abi
        self.tau_core = float(tau_core)
        self.tau_coda = float(tau_coda)
        self.enable_rms_clamp = bool(enable_rms_clamp)
        self.enforce_bos_sys_zero_mask = bool(enforce_bos_sys_zero_mask)
        self.energy_conserving_mix = bool(energy_conserving_mix)

    def has_socket(self, socket_name: str) -> bool:
        return socket_name in self.abi.all_sockets

    def _tau_for_socket(self, socket_name: str) -> float:
        return self.tau_coda if socket_name in self.abi.coda_hook_sockets else self.tau_core

    def dispatch_socket(
        self,
        socket_name: str,
        h: torch.Tensor,
        pack_weights: torch.Tensor,  # [B, S, P]
        *,
        e_packs: Optional[Sequence[Optional[torch.Tensor]]] = None,
        bos_or_sys_mask: Optional[torch.Tensor] = None,
        turn_jitter: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
        pinned_routes_per_pack: Optional[List[Optional[RoutingDecision]]] = None,
    ) -> Tuple[torch.Tensor, List[Optional[RoutingDecision]]]:
        """Static all-pack token-masked dispatch returning ``(h + clamped_delta, decisions)``."""
        bsz, seq_len, hidden = h.shape
        num_packs = len(self.packs)
        if pack_weights.shape != (bsz, seq_len, num_packs):
            raise ValueError(
                f"pack_weights shape {tuple(pack_weights.shape)} != {(bsz, seq_len, num_packs)}"
            )

        num_toks = bsz * seq_len
        h_flat = h.reshape(num_toks, hidden)
        w_3d = pack_weights.to(device=h.device, dtype=torch.float32)
        # Carbon P1-2: Zero out <bos>/system tokens BEFORE dispatch so they never hit packs or load stats!
        if self.enforce_bos_sys_zero_mask and bos_or_sys_mask is not None:
            m_3d = bos_or_sys_mask.to(device=h.device, dtype=torch.bool).unsqueeze(-1)
            w_3d = torch.where(m_3d, torch.zeros_like(w_3d), w_3d)
        w_flat = w_3d.reshape(num_toks, num_packs)
        jit_flat = (
            turn_jitter.reshape(num_toks, 1).to(device=h.device, dtype=torch.float32)
            if turn_jitter is not None
            else None
        )

        total_delta_f32 = torch.zeros((num_toks, hidden), dtype=torch.float32, device=h.device)
        decisions_out: List[Optional[RoutingDecision]] = [None] * num_packs
        active_betas: List[float] = []

        # Deterministic loop over ALL packs on EVERY rank (never skip a pack in Python!).
        for p_idx in range(num_packs):
            wrapper: BusV31SidecarWrapper = self.packs[p_idx]  # type: ignore[assignment]
            e_p = e_packs[p_idx] if (e_packs is not None and p_idx < len(e_packs)) else None
            pinned_p = (
                pinned_routes_per_pack[p_idx]
                if (pinned_routes_per_pack is not None and p_idx < len(pinned_routes_per_pack))
                else None
            )

            active_idx = (w_flat[:, p_idx] > 0.0).nonzero(as_tuple=False).squeeze(-1)
            if active_idx.numel() > 0:
                if wrapper.training:
                    active_betas.append(wrapper.current_beta())
                h_sub = h_flat[active_idx].unsqueeze(0)  # [1, N_p, H]
                e_sub = (
                    e_p.reshape(num_toks, -1)[active_idx].unsqueeze(0)
                    if e_p is not None
                    else None
                )
                jit_sub = jit_flat[active_idx].unsqueeze(0) if jit_flat is not None else None
                delta_sub, dec_p = wrapper.compute_socket_delta(
                    socket_name,
                    h_sub,
                    e_pack=e_sub,
                    loop_idx=loop_idx,
                    pinned_routing=pinned_p,
                    bos_or_sys_mask=None,
                    turn_jitter=jit_sub,
                    apply_rms_clamp=False,  # Clamp after convex multi-pack sum!
                    update_stats=True,
                    use_forward_context=False,
                )
                w_sub = w_flat[active_idx, p_idx].unsqueeze(-1)  # [N_p, 1]
                weighted_sub = delta_sub.squeeze(0).float() * w_sub
                total_delta_f32 = total_delta_f32.index_add(0, active_idx, weighted_sub)
                decisions_out[p_idx] = dec_p
            else:
                # 0-weight 1-token dummy pass so DDP all_reduce bucket order stays identical!
                h_dummy = h_flat[:1].unsqueeze(0)
                e_dummy = (
                    e_p.reshape(num_toks, -1)[:1].unsqueeze(0) if e_p is not None else None
                )
                delta_dummy, dec_dummy = wrapper.compute_socket_delta(
                    socket_name,
                    h_dummy,
                    e_pack=e_dummy,
                    loop_idx=loop_idx,
                    pinned_routing=pinned_p,
                    bos_or_sys_mask=None,
                    turn_jitter=None,
                    apply_rms_clamp=False,
                    update_stats=False,
                    use_forward_context=False,
                )
                total_delta_f32 = total_delta_f32 + delta_dummy.float().sum() * 0.0
                decisions_out[p_idx] = dec_dummy

            # Ergo #5 fix: anchor ALL parameters of this socket (including cnt==0 experts &
            # optional engram projections) with exact 0.0 differentiable contribution so plain
            # DDP (find_unused_parameters=False) NEVER deadlocks on rank-skewed expert routing!
            if torch.is_grad_enabled() and wrapper.training:
                sock_layer = wrapper.sidecar.sockets[socket_name]
                param_anchor = torch.zeros((), dtype=torch.float32, device=h.device)
                for p in sock_layer.parameters():
                    if p.requires_grad:
                        param_anchor = param_anchor + p.float().sum() * 0.0
                total_delta_f32 = total_delta_f32 + param_anchor

        delta_3d = total_delta_f32.view(bsz, seq_len, hidden).to(h.dtype)
        # Phase-2 Bus ABI v1 Single Global FP32 Energy-Conserving Bus Mixer (with trunk-RMS restoration)
        if self.energy_conserving_mix:
            zero_m = bos_or_sys_mask if self.enforce_bos_sys_zero_mask else None
            clamp_beta = min(active_betas) if active_betas else 1.0
            h_clamp = input_bus_backward_ramp(h, clamp_beta) if self.training else h
            h_mixed = energy_conserving_bus_mix(
                h_clamp,
                [delta_3d],
                tau_max=self._tau_for_socket(socket_name),
                zero_mask=zero_m,
            )
            return h_mixed, decisions_out
        # P1-1: Post-sum zero-preserving BusRMSClamp (respecting enable_rms_clamp & beta(s) ramp!)
        if self.enable_rms_clamp:
            clamp_beta = min(active_betas) if active_betas else 1.0
            h_clamp = input_bus_backward_ramp(h, clamp_beta) if self.training else h
            delta_3d = bus_rms_clamp(h_clamp, delta_3d, tau=self._tau_for_socket(socket_name))
        # P0-9: Hard-zero <bos> and system-header framing tokens across all 4 sockets
        if self.enforce_bos_sys_zero_mask and bos_or_sys_mask is not None:
            m = bos_or_sys_mask.to(device=delta_3d.device, dtype=torch.bool).unsqueeze(-1)
            delta_3d = torch.where(m, torch.zeros_like(delta_3d), delta_3d)
        return h + delta_3d, decisions_out


# ---------------------------------------------------------------------------
# 8. Trunk Forward Integration With Live Layer-0 Causal CAST Dispatch
# ---------------------------------------------------------------------------


def forward_trunk_with_cast_bus(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    *,
    num_loops: int = 2,
    e_tier1: Optional[torch.Tensor] = None,
    cast_router: Optional[CausalTurnCastRouter] = None,
    dispatcher: Optional[StaticMultiPackBusDispatcher] = None,
    e_packs: Optional[Sequence[Optional[torch.Tensor]]] = None,
    engram_t2_tables: Optional[Sequence[Optional[MultiHeadEngramTable]]] = None,
    kb_ref_active: bool | torch.Tensor = False,
    update_t2_bloom: bool = False,
    record_t2_bloom_for_ddp: bool = False,
    turn_ids: Optional[torch.Tensor] = None,
    is_user_prompt: Optional[torch.Tensor] = None,
    bos_or_sys_mask: Optional[torch.Tensor] = None,
    turn_jitter: Optional[torch.Tensor] = None,
    override_pack_weights: Optional[torch.Tensor] = None,
    prev_cast_weights: Optional[torch.Tensor] = None,
    grad_ckpt: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run ``Core0LoopedTrunk`` with live Layer-0 causal CAST multi-pack dispatch.

    Zero edits to ``core0_lab/pack_forge/trunk_backbone.py``. When
    ``engram_t2_tables`` is supplied (instead of precomputed ``e_packs``), Tier-2
    Engram lookups & Bloom admissions run AFTER ``pack_weights`` are resolved with
    ``valid_mask = (pack_weights[:, :, p] > 0) & (~bos_or_sys_mask)`` so packs NEVER
    pollute each other's Bloom filters (Carbon P0-7 / Ergo #9).
    """
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {num_loops}")

    use_ckpt = trunk.config.grad_ckpt if grad_ckpt is None else grad_ckpt
    _, seq_len = token_ids.shape
    x = trunk.w_in(trunk.embed_tokens(token_ids))
    cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)

    if e_tier1 is not None and trunk.config.tier1_engram_layer == 0:
        e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(trunk.tier1_engram_proj.weight.dtype)
        x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

    prelude_ckpt = use_ckpt and (
        x.requires_grad or any(p.requires_grad for p in trunk.prelude.parameters())
    )
    h0 = x
    for p_idx, block in enumerate(trunk.prelude):
        x, _ = trunk._run_block(block, x, cos, sin, shared_kv=None, use_ckpt=prelude_ckpt)
        if p_idx == 0:
            h0 = x

    # Post-Prelude Layer-2 Tier-1 Engram (LOCKED Arm F1)
    if e_tier1 is not None and trunk.config.tier1_engram_layer == 2:
        e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(trunk.tier1_engram_proj.weight.dtype)
        if trunk.tier1_engram_ctx_gate is not None and trunk.tier1_engram_norm is not None:
            bsz_t, seq_t, _ = x.shape
            n_sub = trunk.config.tier1_engram_num_subheads
            sub_dim = trunk.config.engram_dim // n_sub
            g = torch.sigmoid(trunk.tier1_engram_ctx_gate(trunk.tier1_engram_norm(x)))
            e_in = (
                e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
            ).view(bsz_t, seq_t, trunk.config.engram_dim)
        x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

    # Resolve live causal CAST pack weights right after Prelude Layer-0 h0!
    pack_weights: Optional[torch.Tensor] = None
    resolved_e_packs: Optional[Sequence[Optional[torch.Tensor]]] = e_packs
    if dispatcher is not None:
        if override_pack_weights is not None:
            pack_weights = override_pack_weights
        elif cast_router is not None:
            if turn_ids is None or is_user_prompt is None:
                raise ValueError("turn_ids and is_user_prompt are required for live CausalTurnCastRouter")
            pack_weights, _ = cast_router(
                h0,
                turn_ids,
                is_user_prompt,
                bos_or_sys_mask=bos_or_sys_mask,
                prev_weights=prev_cast_weights,
            )
        else:
            raise ValueError("Either cast_router or override_pack_weights must be provided with dispatcher")

        # Carbon P0-7 / Ergo #9 fix: evaluate Tier-2 Engrams strictly on tokens routed to each pack!
        if resolved_e_packs is None and engram_t2_tables is not None:
            non_bos = (
                ~bos_or_sys_mask.to(device=token_ids.device, dtype=torch.bool)
                if bos_or_sys_mask is not None
                else torch.ones_like(token_ids, dtype=torch.bool)
            )
            e_list: List[Optional[torch.Tensor]] = []
            for p_idx, eng_t2 in enumerate(engram_t2_tables):
                if eng_t2 is None:
                    e_list.append(None)
                else:
                    p_valid = (pack_weights[:, :, p_idx] > 0.0) & non_bos
                    e_list.append(
                        eng_t2(
                            token_ids,
                            valid_mask=p_valid,
                            update_bloom=update_t2_bloom,
                            record_bloom_for_ddp=record_t2_bloom_for_ddp,
                            kb_ref_active=kb_ref_active,
                            validate_bounds=False,
                        )
                    )
            resolved_e_packs = e_list

    e_0 = x
    inj_e0 = trunk.w_inj(e_0)

    core_socket_names = trunk.config.to_bus_abi().core_hook_sockets
    shared_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
        None for _ in range(trunk.config.n_core)
    ]
    pinned_routes: Dict[str, List[Optional[RoutingDecision]]] = {}

    state = e_0
    for r in range(num_loops):
        state = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=use_ckpt)
        for c_idx, block in enumerate(trunk.core):
            kv_in = shared_core_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
            state, kv_out = trunk._run_block(block, state, cos, sin, shared_kv=kv_in, use_ckpt=use_ckpt)
            if r == 0 and trunk.config.use_shared_kv:
                shared_core_kv[c_idx] = kv_out

            if dispatcher is not None and pack_weights is not None and c_idx < len(core_socket_names):
                sock = core_socket_names[c_idx]
                if dispatcher.has_socket(sock):
                    state, decisions = dispatcher.dispatch_socket(
                        sock,
                        state,
                        pack_weights,
                        e_packs=resolved_e_packs,
                        bos_or_sys_mask=bos_or_sys_mask,
                        turn_jitter=turn_jitter,
                        loop_idx=r,
                        pinned_routes_per_pack=pinned_routes.get(sock),
                    )
                    if r == 0:
                        pinned_routes[sock] = decisions

    for d_idx, block in enumerate(trunk.coda):
        state, _ = trunk._run_block(block, state, cos, sin, shared_kv=None, use_ckpt=use_ckpt)
        if dispatcher is not None and pack_weights is not None and d_idx == (trunk.config.n_coda - 1):
            if dispatcher.has_socket("coda_final"):
                state, _ = dispatcher.dispatch_socket(
                    "coda_final",
                    state,
                    pack_weights,
                    e_packs=resolved_e_packs,
                    bos_or_sys_mask=bos_or_sys_mask,
                    turn_jitter=turn_jitter,
                    loop_idx=0,
                    pinned_routes_per_pack=None,
                )

    u_out = trunk.w_out(trunk.final_norm(state))
    return u_out, h0, pack_weights
