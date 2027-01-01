# SPDX-License-Identifier: Apache-2.0
"""Production Core 0 Stage C3 (M3) Core0-500M 2x R9700 Nightly WSD Training Harness.

Dual-Audit Hardened Architecture & Locked Recipe:
  - Trunk: Core0-500M (2+4+2 Looped Trunk, H=2304, D_ff=6144, 16Q:4KVx128, V=65,536,
           Prelude-Pure R=2) + LOCKED Arm F3 Tier-1 Engram (Post-Prelude Layer-2 +
           20-Head Context Gate + 4x8d + Offline Cross-Doc df>=3 Static 1-bit Bloom).
  - Phase 1 (0 -> --phase2-start-tokens, default 5B): Dense Core0-500M + Arm F3 Tier-1
           Engram foundation (WSD warmup -> plateau, beta2=0.95, decoupled clips).
  - Phase 2 (>= --phase2-start-tokens): Zero-copy, zero-NCCL-broadcast live transition
           into locked Arm C-v2 v3.1 Tandem WSD ({prose, programming, stem} starter
           sidecars + 2x 180-deg staggered 4E top-1 ephemeral sidecars,
           live_cast_ratio=0.25, cast_tau_quantile=0.80, 1/n_sc_micro grad norm,
           active-token ephemeral lifecycle with >= 3x warmup_active_steps guard and
           lifecycle_tokens/2 > min_active_steps * tok_per_step, 20% Universal Core
           control-token KL anchor, 15% turn-scoped e_null with kb_override_blend=0.95,
           BusRMSClamp, <bos>/system-header zero-mask).
  - Multi-GPU DDP + ZeRO-1: torchrun --nproc_per_node=2 (nccl on ROCm GPU / gloo on CPU)
           with explicit coalesced dense grad all_reduce, ZeroRedundancyOptimizer(AdamW),
           and single-load authoritative trainer_state.pt resume (zero torn metadata,
           zero 2x host-RAM spike).
  - ROCm gfx1201 Safety: rejects expandable_segments:True across PYTORCH_ALLOC_CONF,
           PYTORCH_HIP_ALLOC_CONF, and PYTORCH_CUDA_ALLOC_CONF before GPU init; never
           calls empty_cache(); asserts num_alloc_retries == 0 and peak_reserved <= 30.2 GiB;
           supports --require-gpu and --expected-pci-bus-id hardware isolation checks;
           dumps diagnostic JSON on NaN/Inf abort without hanging peer DDP collectives;
           synchronizes periodic saves, SIGTERM, SIGINT, and --deadline-epoch via all_reduce.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import resource
import signal
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import (
    CONTROL_BLOCK_START,
    TOK_ASSISTANT,
    TOK_BOS,
    TOK_EOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_LAT_SLOT,
    TOK_PAD,
    TOK_SYSTEM,
    TOK_USER,
    VOCAB_SIZE,
)

# Active chat/sequence framing tokens in 65,472..65,535 that MUST NEVER be blindly reset!
PROTECTED_ACTIVE_CONTROL_IDS: frozenset[int] = frozenset(
    {
        TOK_BOS,        # 65,472
        TOK_EOS,        # 65,473
        TOK_PAD,        # 65,474
        TOK_IM_START,   # 65,475
        TOK_IM_END,     # 65,476
        TOK_SYSTEM,     # 65,477
        TOK_USER,       # 65,478
        TOK_ASSISTANT,  # 65,479
    }
)
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, chunked_factorized_ce_loss
from core0_lab.tandem_wsd.bus_v31 import (
    BusV31Config,
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    StaggeredEphemeralScheduler,
    StaticMultiPackBusDispatcher,
    create_arm_f3_trunk_config,
    create_fresh_tier2_engram,
    create_staggered_ephemeral_sidecars,
)
from core0_lab.tandem_wsd.wsd_trainer import (
    MixtureRampScheduler,
    TandemWSDConfig,
    TandemWSDTrainer,
    WSDScheduleConfig,
    WSDScheduler,
    _restore_engram_state,
    _snapshot_engram_state,
    build_decay_param_groups,
    build_decay_param_groups_named,
    check_rocm_gfx1201_memory_guard,
    load_atomic_checkpoint,
    partition_trunk_parameters,
    save_atomic_checkpoint,
)

from core0_lab.m3_train.arm_f3_bloom import (
    build_arm_f3_tier1_engram_from_bloom,
    load_canonical_lut,
)
from core0_lab.m3_train.shard_loader import (
    DEFAULT_PHASE1_MIXTURE,
    DEFAULT_PHASE2_MIXTURE,
    EPHEMERAL_DOMAINS,
    M3ShardStreamManager,
    PRIMARY_PILLARS,
    parse_mixture_override,
)

STARTER_DOMAINS: Tuple[str, ...] = ("prose", "programming", "stem")
DEFAULT_SHARD_DIR = Path("/srv/ai/core0_m3_shards")
DEFAULT_CKPT_DIR = Path("/srv/ai/core0_m3_checkpoints")
DEFAULT_CANON_LUT = (
    Path(__file__).resolve().parent.parent / "tokenizer_64k" / "code_safe_canonical_lut.bin"
)


# ---------------------------------------------------------------------------
# 1. Presets & ROCm gfx1201 Safety Checks
# ---------------------------------------------------------------------------


@dataclass
class M3Preset:
    name: str
    trunk_preset: str
    vocab_size: int
    grad_ckpt: bool
    micro_batch_size: int
    seq_len: int
    grad_accum_steps: int
    num_loops: int
    chunk_ce_size: int
    engram_rows_per_head: int
    tier2_rows_per_head: int
    tier2_bloom_counters: int
    starter_num_experts: int
    starter_top_k: int
    starter_d_ff: int
    ephemeral_d_ff: int
    trunk_lr: float
    engram_lr: float
    warmup_steps: int
    sidecar_warmup_active_steps: int
    ephemeral_warmup_active_steps: int
    ephemeral_lifecycle_tokens: int
    ephemeral_min_active_steps: int
    cast_warmup_offset_tokens: int
    live_cast_offset_tokens: int
    max_reserved_gib: float


def get_m3_preset(name: str) -> M3Preset:
    if name == "core0_500m":
        return M3Preset(
            name="core0_500m",
            trunk_preset="core0_500m",
            vocab_size=65_536,
            grad_ckpt=True,
            micro_batch_size=4,
            seq_len=2048,
            grad_accum_steps=8,
            num_loops=2,
            chunk_ce_size=512,
            engram_rows_per_head=524_288,  # 16x524K x 8d: ~50 MiB INT4 export / ~136 MiB live INT8+RMSProp
            tier2_rows_per_head=65_536,
            tier2_bloom_counters=1 << 24,  # 4 MB/order (16 MB total per pack)
            starter_num_experts=16,
            starter_top_k=2,
            starter_d_ff=512,
            ephemeral_d_ff=512,
            trunk_lr=6e-4,
            engram_lr=1.5e-2,
            warmup_steps=2000,
            sidecar_warmup_active_steps=500,
            ephemeral_warmup_active_steps=500,
            # Carbon P1-2: per-slot active tokens (2.5B global * 10% / 2 slots = 125M;
            # half-lifecycle 62.5M >> 1500 * 16,376 ~ 24.6M -> preserves true 180-deg stagger!)
            ephemeral_lifecycle_tokens=125_000_000,
            ephemeral_min_active_steps=1500,
            cast_warmup_offset_tokens=0,
            live_cast_offset_tokens=1_000_000_000,
            max_reserved_gib=30.2,
        )
    if name == "tiny_cpu_test":
        return M3Preset(
            name="tiny_cpu_test",
            trunk_preset="tiny_test",
            vocab_size=65_536,
            grad_ckpt=False,
            micro_batch_size=2,
            seq_len=64,
            grad_accum_steps=4,
            num_loops=2,
            chunk_ce_size=64,
            engram_rows_per_head=128,
            tier2_rows_per_head=64,
            tier2_bloom_counters=4096,
            starter_num_experts=4,
            starter_top_k=1,
            starter_d_ff=64,
            ephemeral_d_ff=64,
            trunk_lr=1e-3,
            engram_lr=1.5e-2,
            warmup_steps=4,
            sidecar_warmup_active_steps=2,
            ephemeral_warmup_active_steps=2,
            # Half-lifecycle 2048 > 6 * 256 = 1536 -> true 180-deg stagger even on 2 ranks!
            ephemeral_lifecycle_tokens=4096,
            ephemeral_min_active_steps=6,
            cast_warmup_offset_tokens=0,
            live_cast_offset_tokens=512,
            max_reserved_gib=30.2,
        )
    raise ValueError(f"Unknown M3 preset: {name!r} (expected 'core0_500m' or 'tiny_cpu_test')")


def check_rocm_allocator_env_safety(*, force_cpu: bool = False) -> None:
    """Reject unsafe ROCm gfx1201 allocator env vars BEFORE CUDA/HIP init (AGENTS.md)."""
    if force_cpu:
        return
    for env_key in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        val = os.environ.get(env_key, "")
        if "expandable_segments:true" in val.lower().replace(" ", ""):
            raise RuntimeError(
                f"ROCm gfx1201 safety violation: {env_key}={val!r} enables expandable_segments, "
                "which triggers KFD hipFree page-unmap faults on R9700! Remove expandable_segments:True."
            )


def assert_gpu_hardware_isolation(
    device: torch.device,
    *,
    require_gpu: bool = False,
    expected_pci_bus_id: int = -1,
) -> Optional[Dict[str, Any]]:
    """Verify GPU availability (when --require-gpu) and optional PCI bus ID isolation."""
    if require_gpu and (device.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError(
            "HARD GPU GUARD FAILED: --require-gpu was set but torch.cuda.is_available() is False! "
            "Check Docker --device=/dev/kfd, --device=/dev/dri/renderD*, and numeric --group-add GIDs."
        )
    if expected_pci_bus_id < 0:
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU required when --expected-pci-bus-id >= 0!")
    props = torch.cuda.get_device_properties(device)
    pci_domain = int(getattr(props, "pci_domain_id", -1))
    pci_bus = int(getattr(props, "pci_bus_id", -1))
    pci_dev = int(getattr(props, "pci_device_id", -1))
    pci_str = f"{pci_domain:04x}:{pci_bus:02x}:{pci_dev:02x}.0"
    if pci_domain != 0 or pci_bus != expected_pci_bus_id or pci_dev != 0:
        raise RuntimeError(
            f"HARD ISOLATION ABORT: expected PCI 0000:{expected_pci_bus_id:02x}:00.0, "
            f"but {device} is {pci_str} ({props.name})! Refusing to touch wrong GPU."
        )
    return {
        "device_name": props.name,
        "gcn_arch": str(getattr(props, "gcnArchName", "unknown")),
        "pci_bdf": pci_str,
        "total_memory_mb": int(props.total_memory // (1024 * 1024)),
    }


def _canonicalize_mixture_scheduler(sched: Any) -> None:
    """Sort MixtureRampScheduler internal weight dicts so key order is PYTHONHASHSEED-invariant across DDP ranks."""
    sched._start_weights = {k: sched._start_weights[k] for k in sorted(sched._start_weights.keys())}
    sched._target_weights = {k: sched._target_weights[k] for k in sorted(sched._target_weights.keys())}
    sched._start_tags = {k: sched._start_tags[k] for k in sorted(sched._start_tags.keys())}
    sched._target_tags = {k: sched._target_tags[k] for k in sorted(sched._target_tags.keys())}


# ---------------------------------------------------------------------------
# 2. Model & Phase-1 / Phase-2 Construction Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def reset_unused_abi_tokens_in_trunk_and_optimizer(
    trunk: Core0LoopedTrunk,
    optimizer: Optional[Any] = None,
    *,
    abi_start: int = CONTROL_BLOCK_START,
    norm_ratio_threshold: float = 0.50,
    seed: int = 2026,
    allowlist_ids: Optional[Sequence[int]] = None,
    token_counts: Optional[Dict[int, int]] = None,
    protected_ids: Optional[Sequence[int]] = None,
    force_allow_protected: bool = False,
) -> Dict[str, Any]:
    """Surgically re-initialize genuinely unused/collapsed Bus ABI rows (65,472..65,535) and zero their AdamW moments.

    Hardened against active-token corruption (Greppy Catch #2):
      - ``embed_tokens`` is TIED with ``lm_head``; resetting an active token destroys output logits!
      - NEVER blindly resets ``65,472`` (``<|bos|>``), ``65,473`` (``<|eos|>``), or any active
        control token in ``PROTECTED_ACTIVE_CONTROL_IDS`` (or any ID with ``token_counts[id] > 0``).
      - Strictly filters candidates to genuinely dead/collapsed slots via optional explicit
        ``allowlist_ids`` + ``token_counts == 0`` evidence + ``row_rms < threshold * active_rms``.
    """
    emb_w = trunk.embed_tokens.weight
    vocab_sz, d_emb = int(emb_w.shape[0]), int(emb_w.shape[1])
    if abi_start >= vocab_sz:
        return {
            "num_reset": 0,
            "reset_token_ids": [],
            "protected_skipped_ids": [],
            "tied_embed_lm_head": True,
            "skipped_reason": f"vocab_size={vocab_sz} <= abi_start={abi_start}",
        }

    base_w = emb_w[:abi_start].detach().float()
    abi_w = emb_w[abi_start:vocab_sz].detach().float()
    active_norms = base_w.norm(dim=-1)
    active_median_norm = float(active_norms.median().item())
    active_elem_rms = float(torch.sqrt(base_w.pow(2).mean()).item())
    abi_norms = abi_w.norm(dim=-1)
    abi_rms = torch.sqrt(abi_w.pow(2).mean(dim=-1))

    prot_set = set(PROTECTED_ACTIVE_CONTROL_IDS if protected_ids is None else protected_ids)
    if token_counts is not None:
        for tid_k, cnt_v in token_counts.items():
            if int(cnt_v) > 0:
                prot_set.add(int(tid_k))
    if force_allow_protected:
        prot_set.clear()

    if allowlist_ids is not None:
        candidates = sorted({int(i) for i in allowlist_ids if abi_start <= int(i) < vocab_sz})
    else:
        cutoff_rms = float(norm_ratio_threshold) * max(active_elem_rms, 1e-8)
        collapsed = (abi_rms < cutoff_rms).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
        candidates = [int(abi_start + idx) for idx in collapsed]

    protected_skipped = [tid for tid in candidates if tid in prot_set]
    reset_ids = [tid for tid in candidates if tid not in prot_set]

    pre_rms_by_id = {
        str(tid): round(float(abi_rms[tid - abi_start].item()), 6) for tid in reset_ids
    }
    pre_min_ratio = (
        float(abi_rms.min().item() / max(active_elem_rms, 1e-8)) if abi_rms.numel() > 0 else 1.0
    )

    if reset_ids:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 65_472)
        fresh = torch.empty((len(reset_ids), d_emb), dtype=torch.float32, device="cpu").normal_(
            0.0, max(active_elem_rms, 1e-4), generator=gen
        )
        idx_t = torch.tensor(reset_ids, dtype=torch.int64, device=emb_w.device)
        emb_w.data.index_copy_(0, idx_t, fresh.to(device=emb_w.device, dtype=emb_w.dtype))

        # Zero corresponding AdamW exp_avg / exp_avg_sq rows across AdamW / SubspaceSplitMuon / ZeRO-1
        opt_targets: List[Any] = []
        if optimizer is not None:
            if hasattr(optimizer, "_adamw") and optimizer._adamw is not None:
                opt_targets.append(optimizer._adamw)
            if hasattr(optimizer, "optim") and optimizer.optim is not None:
                opt_targets.append(optimizer.optim)
            opt_targets.append(optimizer)

        zeroed_opt_moments = False
        for opt_obj in opt_targets:
            st_map = getattr(opt_obj, "state", None)
            if not isinstance(st_map, dict):
                continue
            st = st_map.get(emb_w)
            if isinstance(st, dict):
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    buf = st.get(key)
                    if isinstance(buf, torch.Tensor) and buf.shape == emb_w.shape:
                        buf.index_fill_(0, idx_t.to(buf.device), 0.0)
                        zeroed_opt_moments = True
    else:
        zeroed_opt_moments = False

    post_abi_rms = torch.sqrt(emb_w[abi_start:vocab_sz].detach().float().pow(2).mean(dim=-1))
    post_rms_by_id = {
        str(tid): round(float(post_abi_rms[tid - abi_start].item()), 6) for tid in reset_ids
    }
    post_med_ratio = (
        float(post_abi_rms.median().item() / max(active_elem_rms, 1e-8))
        if post_abi_rms.numel() > 0
        else 1.0
    )
    return {
        "tied_embed_lm_head": True,
        "num_reset": len(reset_ids),
        "reset_token_ids": reset_ids,
        "protected_active_ids": sorted(prot_set),
        "protected_skipped_ids": protected_skipped,
        "active_median_norm": round(active_median_norm, 6),
        "active_elem_rms": round(active_elem_rms, 6),
        "pre_min_rms_ratio": round(pre_min_ratio, 6),
        "post_median_rms_ratio": round(post_med_ratio, 6),
        "pre_rms_by_id": pre_rms_by_id,
        "post_rms_by_id": post_rms_by_id,
        "zeroed_adamw_moments": zeroed_opt_moments,
    }


def _parse_stochastic_r_spec(
    values_str: Optional[str], probs_str: Optional[str]
) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[float, ...]]]:
    if not values_str:
        return None, None
    vals = tuple(int(x.strip()) for x in values_str.split(",") if x.strip())
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"Invalid --stochastic-r-values {values_str!r}; expected positive integers")
    if probs_str:
        raw_p = [float(x.strip()) for x in probs_str.split(",") if x.strip()]
        if len(raw_p) != len(vals) or any(p < 0.0 for p in raw_p) or sum(raw_p) <= 0.0:
            raise ValueError(
                f"Invalid --stochastic-r-probs {probs_str!r} for values {vals}"
            )
        tot = sum(raw_p)
        probs = tuple(p / tot for p in raw_p)
    else:
        probs = tuple(1.0 / len(vals) for _ in vals)
    return vals, probs


def _sample_stochastic_r_for_step(
    step_1: int,
    values: Tuple[int, ...],
    probs: Tuple[float, ...],
    *,
    seed: int,
) -> int:
    """Stateless SplitMix64 sampling of R per step (bit-identical across all DDP ranks!)."""
    mask64 = (1 << 64) - 1
    x = (((int(seed) ^ 0x517C_C1B7) * 0x9E3779B97F4A7C15) ^ (int(step_1) * 0xBF58476D1CE4E5B9)) & mask64
    x = (((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64)
    x = (((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64)
    x = (x ^ (x >> 31)) & mask64
    u = x / float(1 << 64)
    acc = 0.0
    for val, pr in zip(values, probs):
        acc += pr
        if u < acc:
            return int(val)
    return int(values[-1])


def build_core0_trunk_and_tier1(
    preset: M3Preset,
    *,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    canon_lut_path: Optional[Path] = None,
    arm_f3_bloom_path: Optional[Path] = None,
    arm_f3_bloom_union_paths: Optional[Sequence[Path]] = None,
    bloom_specs: Optional[Dict[str, Dict[str, int]]] = None,
    seed: int = 2026,
    trunk_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Core0LoopedTrunk, MultiHeadEngramTable, Dict[str, Any]]:
    """Construct Core0 trunk + locked Arm F3 Tier-1 Engram deterministically."""
    torch.manual_seed(int(seed))
    use_ckpt = bool(preset.grad_ckpt) if device.type == "cuda" else False
    tcfg = create_arm_f3_trunk_config(preset.trunk_preset, grad_ckpt=use_ckpt)
    tcfg.vocab_size = int(preset.vocab_size)
    if trunk_overrides:
        for k, v in trunk_overrides.items():
            if hasattr(tcfg, k):
                setattr(tcfg, k, v)
    trunk = Core0LoopedTrunk(tcfg).to(device)

    tier1, bloom_info = build_arm_f3_tier1_engram_from_bloom(
        vocab_size=preset.vocab_size,
        rows_per_head=preset.engram_rows_per_head,
        canon_lut=canon_lut,
        canon_lut_path=canon_lut_path,
        bloom_bin_path=arm_f3_bloom_path,
        bloom_union_paths=arm_f3_bloom_union_paths,
        bloom_specs=bloom_specs,
        fallback_bloom_counters=min(1 << 16, max(1024, preset.engram_rows_per_head * 8)),
        fallback_bloom_hashes=3,
    )
    tier1 = tier1.to(device)
    return trunk, tier1, bloom_info


def build_phase2_components(
    preset: M3Preset,
    trunk: Core0LoopedTrunk,
    *,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    ephemeral_domain_pool: Tuple[str, ...] = EPHEMERAL_DOMAINS,
    kb_override_blend: float = 0.95,
    seed: int = 2026,
) -> Tuple[
    Dict[str, BusV31SidecarWrapper],
    Dict[str, MultiHeadEngramTable],
    List[BusV31SidecarWrapper],
    List[MultiHeadEngramTable],
    StaggeredEphemeralScheduler,
    CausalTurnCastRouter,
    StaticMultiPackBusDispatcher,
]:
    """Construct locked Arm C-v2 v3.1 Phase-2 sidecars, Tier-2 Engrams, Ephemeral & CAST.

    Uses ``torch.random.fork_rng`` covering both CPU and active CUDA device so
    Phase-2 construction NEVER perturbs either CPU or GPU global RNG states!
    """
    fork_devices = [device.index if device.index is not None else 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices, enabled=True):
        torch.manual_seed(int(seed) + 77_001)
        abi = trunk.config.to_bus_abi()

        starter_sidecars: Dict[str, BusV31SidecarWrapper] = {}
        starter_engrams: Dict[str, MultiHeadEngramTable] = {}
        for s_name in STARTER_DOMAINS:
            sc_cfg = SidecarConfig(
                abi=abi,
                num_experts=preset.starter_num_experts,
                top_k=preset.starter_top_k,
                d_ff=preset.starter_d_ff,
                fixed_alpha=1.0,
                wing_dropout=0.0,
                loop_pinned_routing=True,
                use_engram_context_gate=True,
                engram_num_subheads=20,
            )
            bus_cfg = BusV31Config(
                prepopulated_engram=False,
                warmup_active_steps=preset.sidecar_warmup_active_steps,
                tau_core=0.50,
                tau_coda=0.65,
                enable_rms_clamp=True,
                enable_turn_jitter=True,
                is_ephemeral=False,
                enforce_bos_sys_zero_mask=True,
            )
            starter_sidecars[s_name] = BusV31SidecarWrapper(
                DualHookMoESidecar(sc_cfg), bus_cfg, name=s_name
            ).to(device)
            starter_engrams[s_name] = create_fresh_tier2_engram(
                vocab_size=preset.vocab_size,
                num_heads=4,
                head_dim=8,
                rows_per_head=preset.tier2_rows_per_head,
                bloom_counters=preset.tier2_bloom_counters,
                bloom_hashes=3,
                bloom_threshold=3,
                kb_override_blend=kb_override_blend,
                canon_lut=canon_lut,
            ).to(device)

        eph_a, eph_b = create_staggered_ephemeral_sidecars(
            abi,
            d_ff=preset.ephemeral_d_ff,
            use_engram_context_gate=True,
            engram_num_subheads=20,
            warmup_active_steps=preset.ephemeral_warmup_active_steps,
            tau_core=0.50,
            tau_coda=0.65,
            prepopulated_engram=False,
        )
        ephemeral_slots = [eph_a.to(device), eph_b.to(device)]
        ephemeral_engrams = [
            create_fresh_tier2_engram(
                vocab_size=preset.vocab_size,
                num_heads=4,
                head_dim=8,
                rows_per_head=preset.tier2_rows_per_head,
                bloom_counters=preset.tier2_bloom_counters,
                bloom_hashes=3,
                bloom_threshold=3,
                kb_override_blend=kb_override_blend,
                canon_lut=canon_lut,
            ).to(device)
            for _ in range(2)
        ]

        eph_pool = tuple(ephemeral_domain_pool) if ephemeral_domain_pool else EPHEMERAL_DOMAINS
        ephemeral_scheduler = StaggeredEphemeralScheduler(
            ephemeral_slots,
            domain_pool=eph_pool,
            lifecycle_tokens=preset.ephemeral_lifecycle_tokens,
            use_active_tokens=True,
            min_active_steps_before_reset=max(
                preset.ephemeral_min_active_steps,
                3 * preset.ephemeral_warmup_active_steps,
            ),
        )

        cast_router = CausalTurnCastRouter(
            hidden_size=trunk.config.hidden_size,
            num_packs=len(STARTER_DOMAINS),
            num_sub_prototypes=8,
            top_k=2,
            ema_decay=0.995,
            init_tau=0.25,
            tau_slack=0.10,
        ).to(device)

        dispatcher = StaticMultiPackBusDispatcher(
            [starter_sidecars[k] for k in STARTER_DOMAINS],
            tau_core=0.50,
            tau_coda=0.65,
            enable_rms_clamp=True,
            enforce_bos_sys_zero_mask=True,
        ).to(device)

        return (
            starter_sidecars,
            starter_engrams,
            ephemeral_slots,
            ephemeral_engrams,
            ephemeral_scheduler,
            cast_router,
            dispatcher,
        )


def _make_trainer_config(
    preset: M3Preset,
    *,
    phase2_start_tokens: int,
    use_zero1: bool,
    seed: int,
) -> TandemWSDConfig:
    sched = WSDScheduleConfig(
        trunk_lr=preset.trunk_lr,
        sidecar_lr_mult=1.5,
        engram_lr=preset.engram_lr,
        warmup_steps=preset.warmup_steps,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    )
    return TandemWSDConfig(
        schedule=sched,
        grad_accum_steps=preset.grad_accum_steps,
        num_loops=preset.num_loops,
        chunk_ce_size=preset.chunk_ce_size,
        max_norm_embed=1.0,
        max_norm_trunk=1.0,
        max_norm_sidecar=1.0,
        ctrl_kl_top_k=64,
        ctrl_kl_weight=0.1,
        e_null_override_prob=0.15,
        sidecar_attach_tokens=int(phase2_start_tokens),
        cast_warmup_tokens=int(phase2_start_tokens) + int(preset.cast_warmup_offset_tokens),
        live_cast_tokens=int(phase2_start_tokens) + int(preset.live_cast_offset_tokens),
        live_cast_ratio=0.25,
        cast_tau_quantile=0.80,
        normalize_sidecar_grad_by_active_microbatches=True,
        lb_gamma=1e-3,
        engram_beta2=0.999,
        engram_grad_clip=1.0,
        use_zero1=bool(use_zero1),
        max_reserved_gib=preset.max_reserved_gib,
        universal_sidecar_attach_prob=0.20,
        seed=int(seed),
    )


def build_trainer_for_phase(
    phase_mode: str,
    preset: M3Preset,
    *,
    trunk: Core0LoopedTrunk,
    tier1_engram: MultiHeadEngramTable,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    phase2_start_tokens: int,
    use_zero1: bool,
    use_amp_bf16: bool,
    seed: int,
    ephemeral_domain_pool: Tuple[str, ...] = EPHEMERAL_DOMAINS,
    initial_mixture: Optional[Dict[str, float]] = None,
    kb_override_blend: float = 0.95,
    process_group: Optional[object] = None,
) -> TandemWSDTrainer:
    """Build ``TandemWSDTrainer`` configured for Phase 1 (dense+Arm F3) or Phase 2 (Arm C-v2)."""
    tcfg = _make_trainer_config(
        preset,
        phase2_start_tokens=phase2_start_tokens,
        use_zero1=use_zero1,
        seed=seed,
    )
    if phase_mode == "phase1":
        mix = dict(sorted((initial_mixture or DEFAULT_PHASE1_MIXTURE).items()))
        tr = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=tier1_engram,
            starter_sidecars={},
            starter_engrams={},
            config=tcfg,
            initial_mixture=mix,
            device=device,
            use_amp_bf16=use_amp_bf16,
            process_group=process_group,
        )
        _canonicalize_mixture_scheduler(tr.mixture_scheduler)
        return tr
    if phase_mode == "phase2":
        (
            starter_sidecars,
            starter_engrams,
            ephemeral_slots,
            ephemeral_engrams,
            ephemeral_scheduler,
            cast_router,
            dispatcher,
        ) = build_phase2_components(
            preset,
            trunk,
            device=device,
            canon_lut=canon_lut,
            ephemeral_domain_pool=ephemeral_domain_pool,
            kb_override_blend=kb_override_blend,
            seed=seed,
        )
        mix = dict(sorted((initial_mixture or DEFAULT_PHASE2_MIXTURE).items()))
        tr = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=tier1_engram,
            starter_sidecars=starter_sidecars,
            starter_engrams=starter_engrams,
            config=tcfg,
            initial_mixture=mix,
            device=device,
            ephemeral_slots=ephemeral_slots,
            ephemeral_engrams=ephemeral_engrams,
            ephemeral_scheduler=ephemeral_scheduler,
            cast_router=cast_router,
            dispatcher=dispatcher,
            use_amp_bf16=use_amp_bf16,
            process_group=process_group,
        )
        _canonicalize_mixture_scheduler(tr.mixture_scheduler)
        return tr
    raise ValueError(f"Unknown phase_mode: {phase_mode!r}")


# ---------------------------------------------------------------------------
# 3. Atomic Checkpoint Directory (latest/) & Single-Load Authoritative Resume
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return path


def _assert_zero_tmp_files(directory: Path) -> None:
    leftovers = [p.name for p in directory.rglob("*") if ".tmp" in p.name]
    if leftovers:
        raise RuntimeError(f"Leftover .tmp files found in {directory}: {leftovers}")


def save_m3_latest_checkpoint(
    latest_dir: Path,
    trainer: TandemWSDTrainer,
    shard_mgr: M3ShardStreamManager,
    *,
    preset: M3Preset,
    phase_mode: str,
    phase2_start_tokens: int,
    bloom_info: Dict[str, Any],
    kb_override_blend: float,
    run_telemetry: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Cooperatively build & atomically write ``checkpoint_dir/latest/{trainer_state.pt,metadata.json}``."""
    payload = trainer.build_checkpoint_payload()

    local_shard_state = shard_mgr.state_dict()
    if trainer.sync_ddp:
        per_rank_shards: List[Optional[Dict[str, Any]]] = [None for _ in range(trainer.world_size)]
        dist.all_gather_object(per_rank_shards, local_shard_state, group=trainer.process_group)
    else:
        per_rank_shards = [local_shard_state]

    payload["m3_meta"] = {
        "schema_version": "1.0.0",
        "preset": asdict(preset),
        "phase_mode": phase_mode,
        "phase2_start_tokens": int(phase2_start_tokens),
        "kb_override_blend": float(kb_override_blend),
        "bloom_info": bloom_info,
        "trunk_config": asdict(trainer.trunk.config),
        "tier1_engram_config": asdict(trainer.tier1_engram.config) if trainer.tier1_engram is not None else None,
        "ephemeral_domain_pool": (
            list(trainer.ephemeral_scheduler.domain_pool)
            if trainer.ephemeral_scheduler is not None
            else list(shard_mgr.ephemeral_domains or EPHEMERAL_DOMAINS)
        ),
        "per_rank_shard_states": per_rank_shards,
        "run_telemetry": dict(run_telemetry),
    }

    meta_out: Optional[Dict[str, Any]] = None
    if not trainer.sync_ddp or trainer.rank == 0:
        latest_dir.mkdir(parents=True, exist_ok=True)
        state_path = latest_dir / "trainer_state.pt"
        save_atomic_checkpoint(state_path, payload)
        state_sha = _sha256_file(state_path)
        state_bytes = state_path.stat().st_size

        meta_out = {
            "schema_version": "1.0.0",
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step": int(trainer.global_step),
            "total_tokens": int(trainer.total_tokens),
            "phase_mode": phase_mode,
            "phase2_start_tokens": int(phase2_start_tokens),
            "kb_override_blend": float(kb_override_blend),
            "world_size": int(trainer.world_size),
            "preset": asdict(preset),
            "trunk_config": asdict(trainer.trunk.config),
            "tier1_engram_config": (
                asdict(trainer.tier1_engram.config) if trainer.tier1_engram is not None else None
            ),
            "bloom_info": bloom_info,
            "mixture_weights": trainer.mixture_scheduler.weights_at_step(max(1, trainer.global_step)),
            "has_sidecars": bool(len(trainer.all_sidecars) > 0),
            "sidecar_names": list(trainer.all_sidecars.keys()),
            "cumulative_sidecar_tokens": dict(trainer.cumulative_sidecar_tokens),
            "run_telemetry": dict(run_telemetry),
            "trainer_state_file": "trainer_state.pt",
            "trainer_state_bytes": int(state_bytes),
            "trainer_state_sha256": state_sha,
        }
        _atomic_write_json(latest_dir / "metadata.json", meta_out)
        _assert_zero_tmp_files(latest_dir)

    if trainer.sync_ddp:
        dist.barrier(group=trainer.process_group)
    return meta_out


def _load_checkpoint_dict_into_trainer(trainer: TandemWSDTrainer, ck: Dict[str, Any]) -> None:
    """Restore an already-loaded checkpoint dict into ``trainer`` (avoids 2x 16 GiB torch.load!)."""
    trainer.global_step = int(ck["global_step"])
    trainer.total_tokens = int(ck["total_tokens"])
    saved_sc_toks = ck.get("cumulative_sidecar_tokens")
    if isinstance(saved_sc_toks, dict):
        for name in trainer.all_sidecars:
            trainer.cumulative_sidecar_tokens[name] = int(saved_sc_toks.get(name, 0))
    trainer.cast_live_non_bos_tokens = int(ck.get("cast_live_non_bos_tokens", 0))
    trainer.cast_live_abstain_tokens = int(ck.get("cast_live_abstain_tokens", 0))
    trainer.cast_live_microbatches = int(ck.get("cast_live_microbatches", 0))
    trainer._window_cast_non_bos_tokens = 0
    trainer._window_cast_abstain_tokens = 0

    per_rank = ck.get("per_rank_states")
    if isinstance(per_rank, list) and len(per_rank) > trainer.rank and per_rank[trainer.rank] is not None:
        r_state = per_rank[trainer.rank]
    else:
        r_state = ck
    trainer.dataloader_cursor = {str(k): int(v) for k, v in r_state["dataloader_cursor"].items()}

    trunk_sd_to_load = ck["trunk_state_dict"]
    if _is_fused_trunk_state_dict(trunk_sd_to_load):
        from core0_lab.rdna4_speedup.phase0_lossless import FusedQKVGateUpAdapter

        trunk_sd_to_load = FusedQKVGateUpAdapter.unfuse_state_dict(
            trunk_sd_to_load, config=trainer.trunk.config
        )
    trainer.trunk.load_state_dict({k: v.to(trainer.device) for k, v in trunk_sd_to_load.items()})
    if trainer.trunk_optimizer is not None and ck.get("trunk_optimizer_state_dict"):
        trainer.trunk_optimizer.load_state_dict(ck["trunk_optimizer_state_dict"])

    if trainer.tier1_engram is not None and ck.get("tier1_engram") is not None:
        _restore_engram_state(trainer.tier1_engram, ck["tier1_engram"], trainer.device)

    for name, sc in trainer.all_sidecars.items():
        if name in ck.get("sidecars", {}):
            sc.load_state_dict({k: v.to(trainer.device) for k, v in ck["sidecars"][name].items()})
    for name, opt in trainer.sidecar_optimizers.items():
        if name in ck.get("sidecar_optimizers", {}) and ck["sidecar_optimizers"][name]:
            opt.load_state_dict(ck["sidecar_optimizers"][name])
    for name, eng in trainer.all_tier2_engrams.items():
        if name in ck.get("tier2_engrams", {}):
            _restore_engram_state(eng, ck["tier2_engrams"][name], trainer.device)

    if trainer.ephemeral_scheduler is not None and ck.get("ephemeral_scheduler") is not None:
        trainer.ephemeral_scheduler.load_state_dict(ck["ephemeral_scheduler"])
    if trainer.cast_router is not None and ck.get("cast_router") is not None:
        trainer.cast_router.load_state_dict(
            {k: v.to(trainer.device) for k, v in ck["cast_router"].items()}
        )
    trainer.wsd_scheduler.load_state_dict(ck["wsd_scheduler"])
    trainer.mixture_scheduler.load_state_dict(ck["mixture_scheduler"])
    _canonicalize_mixture_scheduler(trainer.mixture_scheduler)

    trainer.qat_active = False
    if bool(ck.get("qat_active", False)):
        if trainer.tier1_engram is not None:
            trainer.tier1_engram.enable_int4_ste()
        for eng in trainer.all_tier2_engrams.values():
            eng.enable_int4_ste()
        for sc in trainer.all_sidecars.values():
            sc.enable_qat_ste(group_size=trainer.config.schedule.qat_group_size)
        trainer.qat_active = True

    if "plan_rng_state" in ck:
        trainer.plan_rng.set_state(ck["plan_rng_state"])
    p_rng_state = r_state.get("perturb_rng_state", ck.get("rng_generator_state"))
    if p_rng_state is not None:
        trainer.perturb_rng.set_state(p_rng_state)
    torch.set_rng_state(r_state["torch_rng_state"])
    if r_state.get("cuda_rng_state") is not None and trainer.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(r_state["cuda_rng_state"], device=trainer.device)
    np.random.set_state(r_state["numpy_rng_state"])
    random.setstate(r_state["python_rng_state"])


def load_m3_checkpoint_into(
    ckpt_dir: Path,
    trainer: TandemWSDTrainer,
    shard_mgr: M3ShardStreamManager,
    *,
    preloaded_ck: Optional[Dict[str, Any]] = None,
    strict_phase_match: bool = True,
) -> Dict[str, Any]:
    """Load ``trainer_state.pt`` cleanly into ``trainer`` and ``shard_mgr`` (single load)."""
    if preloaded_ck is not None:
        ck = preloaded_ck
    else:
        state_path = ckpt_dir / "trainer_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {state_path}")
        ck = load_atomic_checkpoint(state_path, map_location="cpu")

    m3_meta = ck.get("m3_meta", {})
    if strict_phase_match:
        saved_phase = m3_meta.get("phase_mode", "phase1")
        cur_phase = "phase2" if len(trainer.all_sidecars) > 0 else "phase1"
        if saved_phase != cur_phase:
            raise RuntimeError(
                f"Phase mismatch loading checkpoint: saved={saved_phase!r}, trainer={cur_phase!r}"
            )
    _load_checkpoint_dict_into_trainer(trainer, ck)
    per_rank_shards = m3_meta.get("per_rank_shard_states")
    if isinstance(per_rank_shards, list):
        shard_mgr.load_from_per_rank_states(per_rank_shards)
    return m3_meta


def transition_phase1_to_phase2(
    old_trainer: TandemWSDTrainer,
    *,
    preset: M3Preset,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    phase2_start_tokens: int,
    use_zero1: bool,
    use_amp_bf16: bool,
    seed: int,
    ephemeral_domain_pool: Tuple[str, ...],
    kb_override_blend: float,
    phase2_mixture: Optional[Dict[str, float]] = None,
    ramp_steps: int = 250,
    process_group: Optional[object] = None,
) -> TandemWSDTrainer:
    """Zero-copy, zero-NCCL-broadcast live promotion from Phase 1 to Phase 2 Arm C-v2.

    Carbon A P0-1 fix:
      - Frees stale FP32 trunk `.grad` buffers (`1.87 GiB` on Core0-500M) BEFORE
        allocating Phase-2 sidecars/Engrams.
      - Transfers `old_trainer.trunk_optimizer` directly (same `trunk` parameter objects,
        same ZeRO-1 sharding & process group!) — ZERO `3.75 GiB` NCCL pickle broadcast,
        ZERO dual trunk optimizer allocation, ZERO `cuda:0` unpickle spike on Rank 1!
      - Preserves exact CPU + CUDA RNG states via `fork_rng` inside `build_phase2_components`.
    """
    # Free 1.87 GiB stale trunk grads immediately before Phase-2 allocation!
    old_trainer.trunk.zero_grad(set_to_none=True)
    # Re-enable gradient checkpointing on Core0-500M GPU when attaching 5 Phase-2 sidecars
    if device.type == "cuda" and preset.name == "core0_500m" and not old_trainer.trunk.config.grad_ckpt:
        old_trainer.trunk.config.grad_ckpt = True
        preset.grad_ckpt = True
    saved_trunk_opt = old_trainer.trunk_optimizer
    saved_plan_rng = old_trainer.plan_rng.get_state()
    saved_perturb_rng = old_trainer.perturb_rng.get_state()
    saved_wsd_sd = old_trainer.wsd_scheduler.state_dict()
    saved_mix_sd = old_trainer.mixture_scheduler.state_dict()
    saved_step = int(old_trainer.global_step)
    saved_tokens = int(old_trainer.total_tokens)
    saved_cursor = dict(old_trainer.dataloader_cursor)

    new_trainer = build_trainer_for_phase(
        "phase2",
        preset,
        trunk=old_trainer.trunk,
        tier1_engram=old_trainer.tier1_engram,
        device=device,
        canon_lut=canon_lut,
        phase2_start_tokens=phase2_start_tokens,
        use_zero1=use_zero1,
        use_amp_bf16=use_amp_bf16,
        seed=seed,
        ephemeral_domain_pool=ephemeral_domain_pool,
        initial_mixture=old_trainer.mixture_scheduler.weights_at_step(max(1, saved_step)),
        kb_override_blend=kb_override_blend,
        process_group=process_group,
    )

    # Directly hand over the exact Phase-1 trunk optimizer (bit-identical local ZeRO-1 shard!)
    if saved_trunk_opt is not None:
        new_trainer.trunk_optimizer = saved_trunk_opt

    new_trainer.global_step = saved_step
    new_trainer.total_tokens = saved_tokens
    new_trainer.dataloader_cursor = saved_cursor
    new_trainer.wsd_scheduler.load_state_dict(saved_wsd_sd)
    new_trainer.mixture_scheduler.load_state_dict(saved_mix_sd)
    _canonicalize_mixture_scheduler(new_trainer.mixture_scheduler)

    # Schedule smooth Phase-2 mixture ramp (honoring any user --mixture-override!)
    target_mix = dict(sorted((phase2_mixture or DEFAULT_PHASE2_MIXTURE).items()))
    new_trainer.mixture_scheduler.schedule_course_correction(
        target_mix,
        current_step=new_trainer.global_step,
        ramp_steps=max(1, int(ramp_steps)),
        enforce_min_ramp_on_large_jump=False,
    )
    _canonicalize_mixture_scheduler(new_trainer.mixture_scheduler)

    new_trainer.plan_rng.set_state(saved_plan_rng)
    new_trainer.perturb_rng.set_state(saved_perturb_rng)
    return new_trainer


# ---------------------------------------------------------------------------
# 3b. Opt-In Phase-0 Lossless Fast Path (--phase0-fast) for Phase 1 + S3-1B
# ---------------------------------------------------------------------------


def _is_fused_trunk_state_dict(sd: Dict[str, Any]) -> bool:
    return any(
        isinstance(k, str) and (k.endswith(".attn.w_qkv.weight") or k.endswith(".mlp.w_gate_up.weight"))
        for k in sd
    )


@torch.no_grad()
def _decoupled_clip_grad_norms_syncfree(
    embed_head_params: Sequence[nn.Parameter],
    trunk_block_params: Sequence[nn.Parameter],
    *,
    max_norm_embed: float = 1.0,
    max_norm_trunk: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Device-only decoupled L2 grad clipping with ZERO ``.item()`` GPU->CPU syncs."""

    def _clip_group(params: Sequence[nn.Parameter], max_norm: float) -> torch.Tensor:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            dev = params[0].device if params else torch.device("cpu")
            return torch.zeros((), dtype=torch.float32, device=dev)
        per_norms = torch._foreach_norm(grads, 2.0)
        total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in per_norms]), ord=2)
        clip_coef = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
        torch._foreach_mul_(grads, clip_coef)
        return total_norm

    return (
        _clip_group(embed_head_params, max_norm_embed),
        _clip_group(trunk_block_params, max_norm_trunk),
    )


def _stateless_phase1_domain_for_mb(
    mb_idx: int,
    *,
    grad_accum_steps: int,
    mixture_scheduler: MixtureRampScheduler,
    seed: int,
) -> str:
    """Thread-safe, deterministic SplitMix64 domain selection for async Phase-1 prefetch."""
    step_1 = (int(mb_idx) // max(1, int(grad_accum_steps))) + 1
    sub = int(mb_idx) % max(1, int(grad_accum_steps))
    weights = mixture_scheduler.weights_at_step(step_1)
    keys = sorted(k for k, v in weights.items() if float(v) > 0.0)
    if not keys:
        return "universal_core"
    probs = [float(weights[k]) for k in keys]
    total = sum(probs)
    mask64 = (1 << 64) - 1
    x = (
        ((int(seed) * 0x9E3779B97F4A7C15) & mask64)
        ^ ((step_1 * 0xBF58476D1CE4E5B9) & mask64)
        ^ ((sub * 0x94D049BB133111EB) & mask64)
    ) & mask64
    x = (((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64)
    x = (((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64)
    x = (x ^ (x >> 31)) & mask64
    u = (x / float(1 << 64)) * total
    acc = 0.0
    for k, pr in zip(keys, probs):
        acc += pr
        if u < acc:
            return k
    return keys[-1]


def _cpu_clone_nested(obj: Any) -> Any:
    """Recursively detach & move tensors to CPU for safe atomic checkpoint serialization."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_clone_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone_nested(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone_nested(v) for v in obj)
    return copy.deepcopy(obj)


def _normalize_fused_adamw_step_device(opt_sd: Dict[str, Any], device: torch.device) -> None:
    """Ensure AdamW(fused=True) 'step' tensors live on ``device`` as 0-d float32 scalars."""
    if device.type != "cuda":
        return
    state_map = opt_sd.get("state")
    if not isinstance(state_map, dict):
        return
    for st in state_map.values():
        if isinstance(st, dict) and "step" in st:
            sv = st["step"]
            st_t = (
                sv.detach().float().reshape(())
                if isinstance(sv, torch.Tensor)
                else torch.tensor(float(sv), dtype=torch.float32)
            )
            st["step"] = st_t.to(device=device)


class Phase0FastPhase1Session:
    """Verified Phase-0 Lossless + Phase-1A (Muon / Opt-In OCP FP8) Phase-1 trainer session.

    Wires:
      - ``FusedQKVGateUpAdapter`` (fused ``w_qkv`` + ``w_gate_up``, zero-copy Loop-1 Q-slice,
        canonical unfused checkpoint save + bidirectional fused/unfused resume!)
      - Optional ``convert_trunk_to_ocp_fp8`` (strictly opt-in ``--ocp-fp8``; ``OCPFP8Linear``
        on ``w_qkv``, ``w_o``, ``w_gate_up``, ``w_down`` with ``verify_ocp_fp8_exemptions``!)
      - ``PersistentFlatFP32GradDDP`` (replaces ZeRO-1 in Phase 1 with single persistent FP32
        flat grad buffer + async bucket overlap)
      - ``HeadParallelArmF3Engram`` (when ``world_size > 1``, 50/50 whole-subtable sharding of
        ``S3-1B`` 8.39M rows/head across ranks with dedicated ``dist.new_group()``, collective
        ``gather_to_full_engram()`` on save, and Kahan-FP32 ``use_kahan=True`` local step!)
      - ``AsyncPinnedShardPrefetcher`` + off-GPU ``vectorized_bos_sys_mask_np`` with exact
        consumption-ordered ``SIGTERM`` cursor resume
      - Sync-free micro-batch loop + ``torch.compile(mode=compile_mode)`` +
        either ``SubspaceSplitMuon`` (``--muon``) or ``AdamW(fused=True)``
    """

    def __init__(
        self,
        *,
        unfused_trunk: Core0LoopedTrunk,
        full_tier1_engram: MultiHeadEngramTable,
        shard_mgr: M3ShardStreamManager,
        preset: M3Preset,
        device: torch.device,
        rank: int,
        world_size: int,
        is_dist: bool,
        use_amp_bf16: bool,
        enable_compile: bool,
        compile_mode: str,
        async_buckets: bool,
        bucket_mb: float,
        prefetch_depth: int,
        seed: int,
        initial_mixture: Optional[Dict[str, float]] = None,
        process_group: Optional[object] = None,
        use_muon: bool = False,
        muon_lr: float = 0.002,
        muon_momentum: float = 0.95,
        muon_weight_decay: float = 0.1,
        adamw_weight_decay: float = 0.1,
        no_decay_embed_and_norms: bool = False,
        muon_ns_steps: int = 5,
        muon_ns_mode: str = "ns5",
        use_ocp_fp8: bool = False,
        eod_doc_masking: bool = False,
        mask_lat_slot_engram: bool = False,
        engram_dropout: float = 0.0,
        stochastic_r_values: Optional[Tuple[int, ...]] = None,
        stochastic_r_probs: Optional[Tuple[float, ...]] = None,
        cosine_cooldown_steps: int = 0,
        cosine_min_lr_ratio: float = 0.05,
    ) -> None:
        from core0_lab.rdna4_speedup.phase0_lossless import (
            AsyncPinnedShardPrefetcher,
            FusedQKVGateUpAdapter,
            HeadParallelArmF3Engram,
            PersistentFlatFP32GradDDP,
        )

        self.preset = preset
        self.device = device
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.sync_ddp = bool(is_dist and self.world_size > 1)
        self.process_group = process_group
        self.use_amp_bf16 = bool(use_amp_bf16) and (device.type == "cuda")
        self.enable_compile = bool(enable_compile) and (device.type == "cuda")
        self.compile_mode = str(compile_mode)
        self.stochastic_r_values = stochastic_r_values
        self.stochastic_r_probs = stochastic_r_probs
        # Variable R or truncated BPTT changes autograd hit counts per step -> use sync finish_backward
        variable_hits = bool(
            (stochastic_r_values is not None and len(stochastic_r_values) > 1)
            or unfused_trunk.config.truncated_bptt_k > 0
            or unfused_trunk.config.committed_final_kv
        )
        self.async_buckets = bool(async_buckets) and (not variable_hits)
        self.bucket_mb = float(bucket_mb)
        self.prefetch_depth = int(prefetch_depth)
        self.seed = int(seed)
        self.shard_mgr = shard_mgr
        self.use_muon = bool(use_muon)
        self.muon_lr = float(muon_lr)
        self.muon_momentum = float(muon_momentum)
        self.muon_weight_decay = float(muon_weight_decay)
        self.adamw_weight_decay = float(adamw_weight_decay)
        self.no_decay_embed_and_norms = bool(no_decay_embed_and_norms)
        self.muon_ns_steps = int(muon_ns_steps)
        self.muon_ns_mode = str(muon_ns_mode)
        self.use_ocp_fp8 = bool(use_ocp_fp8)
        self.eod_doc_masking = bool(eod_doc_masking or unfused_trunk.config.eod_doc_masking)
        self.mask_lat_slot_engram = bool(mask_lat_slot_engram)
        self.engram_dropout = float(engram_dropout)
        self.cosine_cooldown_steps = max(0, int(cosine_cooldown_steps))
        self.cosine_min_lr_ratio = float(cosine_min_lr_ratio)
        self._cooldown_start_step: Optional[int] = None
        self.optimizer_type: str = "subspace_split_muon" if self.use_muon else "adamw"
        self.ocp_fp8_audit: Optional[Dict[str, Any]] = None
        self.abi_reset_receipt: Optional[Dict[str, Any]] = None

        # Store canonical unfused TrunkConfig copy for checkpoint unfusing / migration
        self._base_trunk_cfg = copy.deepcopy(unfused_trunk.config)
        self._base_engram_cfg = copy.deepcopy(full_tier1_engram.config)
        self._base_engram_blooms = {
            k: copy.deepcopy(v).cpu() for k, v in full_tier1_engram.bloom_filters.items()
        }

        # 1. Fuse QKV + Gate/Up in-place, optionally convert to OCP FP8, and move trunk onto target device
        self.trunk = FusedQKVGateUpAdapter.fuse_trunk(unfused_trunk, inplace=True).to(device)
        if self.use_ocp_fp8:
            from core0_lab.rdna4_speedup.phase1_fp8_muon import (
                convert_trunk_to_ocp_fp8,
                verify_ocp_fp8_exemptions,
            )

            self.trunk = convert_trunk_to_ocp_fp8(
                self.trunk,
                inplace=True,
                dw_grad_dtype=torch.float8_e4m3fn,
                use_fast_accum=False,
            )
            self.ocp_fp8_audit = verify_ocp_fp8_exemptions(self.trunk)

        # 2. Shard Tier-1 Arm F3 / S3-1B Engram on CPU first, then move ONLY this rank's shard to GPU!
        full_eng_cpu = full_tier1_engram.to(torch.device("cpu"))
        self.engram = HeadParallelArmF3Engram.from_full_engram(
            full_eng_cpu,
            rank=self.rank,
            world_size=self.world_size,
            average_grad=True,
            create_dedicated_group=self.sync_ddp,
        ).to(device)
        del full_eng_cpu

        # 3. Persistent flat FP32 grad buffer DDP (replaces Phase-1 ZeRO-1!)
        self.ddp = PersistentFlatFP32GradDDP(
            self.trunk,
            bucket_mb=self.bucket_mb,
            async_buckets=self.async_buckets,
            process_group=self.process_group,
            reverse_order=True,
            broadcast_init=self.sync_ddp,
        )

        # 4. Trunk optimizer: SubspaceSplitMuon (--muon) or AdamW(fused=True on CUDA/ROCm)
        if self.use_muon:
            from core0_lab.rdna4_speedup.phase1_fp8_muon import SubspaceSplitMuon

            self.optimizer: Any = SubspaceSplitMuon.from_trunk(
                self.trunk,
                muon_lr=self.muon_lr,
                muon_momentum=self.muon_momentum,
                muon_nesterov=True,
                muon_weight_decay=self.muon_weight_decay,
                ns_steps=self.muon_ns_steps,
                ortho_method=self.muon_ns_mode,
                adamw_lr=preset.trunk_lr,
                adamw_betas=(0.9, 0.95),
                adamw_eps=1e-8,
                adamw_weight_decay=self.adamw_weight_decay,
                use_fused_adamw=(device.type == "cuda"),
                no_decay_embed_and_norms=self.no_decay_embed_and_norms,
            )
        else:
            if self.no_decay_embed_and_norms:
                trunk_groups = build_decay_param_groups_named(
                    list(self.trunk.named_parameters()),
                    weight_decay=self.adamw_weight_decay,
                    no_decay_embed_and_norms=True,
                )
            else:
                trunk_groups = build_decay_param_groups(
                    list(self.trunk.parameters()), weight_decay=self.adamw_weight_decay
                )
            opt_kwargs: Dict[str, Any] = {
                "lr": preset.trunk_lr,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
            }
            if device.type == "cuda":
                opt_kwargs["fused"] = True
            self.optimizer = torch.optim.AdamW(trunk_groups, **opt_kwargs)

        # 5. Schedulers & pre-partitioned grad-clip parameter groups
        self.wsd_scheduler = WSDScheduler(
            WSDScheduleConfig(
                trunk_lr=preset.trunk_lr,
                sidecar_lr_mult=1.5,
                engram_lr=preset.engram_lr,
                warmup_steps=preset.warmup_steps,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.1,
            )
        )
        mix = dict(sorted((initial_mixture or DEFAULT_PHASE1_MIXTURE).items()))
        self.mixture_scheduler = MixtureRampScheduler(mix)
        _canonicalize_mixture_scheduler(self.mixture_scheduler)

        self.embed_head_params, self.trunk_block_params = partition_trunk_parameters(self.trunk)

        # 6. Full torch.compile(trunk.forward_hidden) on CUDA/ROCm when enabled
        self.fwd_hidden_fn: Any = self.trunk.forward_hidden
        if self.enable_compile and hasattr(torch, "compile"):
            self.fwd_hidden_fn = torch.compile(
                self.trunk.forward_hidden,
                mode=self.compile_mode,
                dynamic=False,
            )

        # 7. Async pinned shard prefetcher with off-GPU vectorized_bos_sys_mask_np
        self.prefetcher = AsyncPinnedShardPrefetcher(
            self.shard_mgr,
            batch_size=preset.micro_batch_size,
            seq_len=preset.seq_len,
            domain_schedule=lambda mb_idx: _stateless_phase1_domain_for_mb(
                mb_idx,
                grad_accum_steps=preset.grad_accum_steps,
                mixture_scheduler=self.mixture_scheduler,
                seed=self.seed,
            ),
            prefetch_depth=self.prefetch_depth,
            pin_memory=(device.type == "cuda"),
            include_bos_sys_mask=True,
            force_pool_buffers=True,
            auto_start=False,
            device=device,
        )

        self.global_step: int = 0
        self.total_tokens: int = 0
        self.qat_active: bool = False
        self.dataloader_cursor: Dict[str, int] = {}
        self.last_ce_loss: float = 0.0
        self.total_buckets_launched_in_bwd: int = 0
        self._calibrated: bool = False
        self._closed: bool = False

    def calibrate_async_buckets(self) -> None:
        """Calibrate exact autograd hit counts (incl. tied embed_tokens & R=2 loops) once."""
        if not self.async_buckets or self._calibrated:
            return
        self.ddp.zero_grad()
        self.ddp.begin_calibration()
        cal_s = min(16, self.preset.seq_len)
        cal_ids = torch.zeros((1, cal_s), dtype=torch.int64, device=self.device)
        cal_tgt = torch.zeros((1, cal_s), dtype=torch.int64, device=self.device)
        cal_e = torch.zeros(
            (1, cal_s, self._base_engram_cfg.total_dim),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.amp.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_bf16
        ):
            cal_u, _ = self.trunk.forward_hidden(
                cal_ids, num_loops=self.preset.num_loops, e_tier1=cal_e
            )
            cal_ce = chunked_factorized_ce_loss(
                cal_u,
                self.trunk.embed_tokens.weight,
                cal_tgt,
                chunk_size=self.preset.chunk_ce_size,
            )
        cal_ce.backward()
        self.ddp.end_calibration()
        self.ddp.zero_grad()
        self._calibrated = True

    def start_prefetcher(self) -> None:
        self.prefetcher.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.prefetcher.close()
        finally:
            self.ddp.remove_hooks()

    def load_from_checkpoint_dict(self, ck: Dict[str, Any]) -> Dict[str, Any]:
        """Bidirectionally restore from EITHER canonical unfused OR fused checkpoint."""
        from core0_lab.rdna4_speedup.phase0_lossless import FusedQKVGateUpAdapter

        m3_meta = ck.get("m3_meta", {})
        self.global_step = int(ck.get("global_step", 0))
        self.total_tokens = int(ck.get("total_tokens", 0))

        per_rank = ck.get("per_rank_states")
        if isinstance(per_rank, list) and len(per_rank) > self.rank and per_rank[self.rank] is not None:
            r_state = per_rank[self.rank]
        else:
            r_state = ck
        if "dataloader_cursor" in r_state:
            self.dataloader_cursor = {str(k): int(v) for k, v in r_state["dataloader_cursor"].items()}

        raw_trunk_sd = ck["trunk_state_dict"]
        was_fused = _is_fused_trunk_state_dict(raw_trunk_sd)
        if was_fused:
            self.trunk.load_phase1_state_dict(
                {k: v.to(self.device) for k, v in raw_trunk_sd.items()},
                allow_phase2_missing=True,
            )
        else:
            fused_sd = FusedQKVGateUpAdapter.fuse_state_dict(raw_trunk_sd)
            self.trunk.load_phase1_state_dict(
                {k: v.to(self.device) for k, v in fused_sd.items()},
                allow_phase2_missing=True,
            )

        raw_opt_sd = ck.get("trunk_optimizer_state_dict")
        if raw_opt_sd:
            is_muon_sd = isinstance(raw_opt_sd, dict) and raw_opt_sd.get("schema") == "subspace_split_muon_v1"
            if self.use_muon:
                if not is_muon_sd:
                    raise ValueError(
                        "Cannot resume with --muon from a non-SubspaceSplitMuon checkpoint "
                        f"(found schema={raw_opt_sd.get('schema') if isinstance(raw_opt_sd, dict) else type(raw_opt_sd).__name__!r})."
                    )
                dst_sd = copy.deepcopy(raw_opt_sd)
                if isinstance(dst_sd.get("adamw"), dict):
                    _normalize_fused_adamw_step_device(dst_sd["adamw"], self.device)
                try:
                    self.optimizer.load_state_dict(dst_sd)
                except ValueError:
                    # Surgical Phase-1 -> Phase-2 upgrade (e.g. new zero-init AdaRMS/PreludeAnchor
                    # or --no-decay-embed-norms repartitioning): preserve Muon momentum buffers cleanly!
                    if isinstance(dst_sd.get("muon"), dict):
                        torch.optim.Optimizer.load_state_dict(self.optimizer, dst_sd["muon"])
                        for st in self.optimizer.state.values():
                            buf = st.get("momentum_buffer")
                            if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                                st["momentum_buffer"] = buf.to(dtype=torch.float32)
                # Always honor explicit CLI weight decay override on Phase-2 pivot!
                for pg in self.optimizer.param_groups:
                    pg["weight_decay"] = self.muon_weight_decay
                if self.optimizer._adamw is not None:
                    for g_idx, pg in enumerate(self.optimizer._adamw.param_groups):
                        if g_idx == 0 and pg.get("weight_decay", 0.0) > 0.0:
                            pg["weight_decay"] = self.adamw_weight_decay
                self.muon_lr = float(self.optimizer.base_muon_lr)
            else:
                if is_muon_sd:
                    raise ValueError(
                        "Checkpoint was saved with optimizer_type='subspace_split_muon'; "
                        "pass --muon to resume cleanly."
                    )
                if was_fused:
                    # Normalize step tensor devices cleanly for AdamW(fused=True) on CUDA
                    dst_sd = copy.deepcopy(raw_opt_sd)
                    _normalize_fused_adamw_step_device(dst_sd, self.device)
                    try:
                        self.optimizer.load_state_dict(dst_sd)
                    except ValueError:
                        pass
                else:
                    try:
                        tmp_unfused = Core0LoopedTrunk(copy.deepcopy(self._base_trunk_cfg))
                        tmp_unfused_opt = torch.optim.AdamW(
                            build_decay_param_groups(list(tmp_unfused.parameters()), weight_decay=0.1),
                            lr=self.preset.trunk_lr,
                            betas=(0.9, 0.95),
                            eps=1e-8,
                        )
                        migrated_opt_sd = FusedQKVGateUpAdapter.migrate_adamw_unfused_to_fused(
                            raw_opt_sd,
                            tmp_unfused,
                            tmp_unfused_opt,
                            self.trunk,
                            self.optimizer,
                        )
                        self.optimizer.load_state_dict(migrated_opt_sd)
                        del tmp_unfused, tmp_unfused_opt
                    except (ValueError, KeyError):
                        pass

        if ck.get("tier1_engram") is not None:
            tmp_full_eng = MultiHeadEngramTable(copy.deepcopy(self._base_engram_cfg))
            for b_name, b_mod in self._base_engram_blooms.items():
                tmp_full_eng.bloom_filters[b_name] = copy.deepcopy(b_mod)
            _restore_engram_state(tmp_full_eng, ck["tier1_engram"], torch.device("cpu"))
            self.engram.load_from_full_engram(tmp_full_eng)
            del tmp_full_eng

        if "wsd_scheduler" in ck and ck["wsd_scheduler"] is not None:
            self.wsd_scheduler.load_state_dict(ck["wsd_scheduler"])
        if "mixture_scheduler" in ck and ck["mixture_scheduler"] is not None:
            self.mixture_scheduler.load_state_dict(ck["mixture_scheduler"])
            _canonicalize_mixture_scheduler(self.mixture_scheduler)

        self.qat_active = bool(ck.get("qat_active", False))
        if self.qat_active:
            self.engram.use_int4_ste = True

        # Restore exact consumption-ordered shard/prefetcher cursor!
        pf_states = m3_meta.get("per_rank_prefetcher_states")
        if (
            isinstance(pf_states, list)
            and len(pf_states) == self.world_size
            and pf_states[self.rank] is not None
        ):
            self.prefetcher.load_state_dict(pf_states[self.rank])
        else:
            per_rank_shards = m3_meta.get("per_rank_shard_states")
            if isinstance(per_rank_shards, list):
                self.shard_mgr.load_from_per_rank_states(per_rank_shards)
            self.prefetcher.load_state_dict(
                self.shard_mgr.state_dict(),
                consumed_count=self.global_step * self.preset.grad_accum_steps,
            )

        if "torch_rng_state" in r_state and r_state["torch_rng_state"] is not None:
            torch.set_rng_state(r_state["torch_rng_state"])
        if (
            r_state.get("cuda_rng_state") is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            torch.cuda.set_rng_state(r_state["cuda_rng_state"], device=self.device)
        if "numpy_rng_state" in r_state and r_state["numpy_rng_state"] is not None:
            np.random.set_state(r_state["numpy_rng_state"])
        if "python_rng_state" in r_state and r_state["python_rng_state"] is not None:
            random.setstate(r_state["python_rng_state"])
        return m3_meta

    def train_step(self, *, sync_telemetry: bool = False) -> Dict[str, Any]:
        """Run one sync-free Phase-0 lossless Phase-1 optimization step."""
        self.calibrate_async_buckets()
        next_step = self.global_step + 1
        cur_lr, wsd_phase, qat_on = self.wsd_scheduler.lr_for_step(next_step)
        if qat_on and not self.qat_active:
            self.engram.use_int4_ste = True
            self.qat_active = True
        peak_trunk_lr = float(self.wsd_scheduler.config.trunk_lr)
        lr_mult = (float(cur_lr) / peak_trunk_lr) if peak_trunk_lr > 0.0 else 0.0
        # Optional cosine cooldown fork (e.g. 5B-PilotBase ~1,500-step cooled snapshot)
        if self.cosine_cooldown_steps > 0:
            if self._cooldown_start_step is None:
                self._cooldown_start_step = next_step
            rel = max(0, next_step - self._cooldown_start_step)
            prog = min(1.0, float(rel) / float(max(1, self.cosine_cooldown_steps)))
            cos_mult = self.cosine_min_lr_ratio + (1.0 - self.cosine_min_lr_ratio) * 0.5 * (
                1.0 + math.cos(math.pi * prog)
            )
            lr_mult = lr_mult * cos_mult
            wsd_phase = "cosine_cooldown"
        if self.use_muon:
            cur_muon_lr, cur_adamw_lr = self.optimizer.set_lr_scale(lr_mult)
        else:
            cur_muon_lr = 0.0
            cur_adamw_lr = float(peak_trunk_lr * lr_mult)
            for pg in self.optimizer.param_groups:
                pg["lr"] = cur_adamw_lr

        cur_num_loops = (
            _sample_stochastic_r_for_step(
                next_step,
                self.stochastic_r_values,
                self.stochastic_r_probs,  # type: ignore[arg-type]
                seed=self.seed,
            )
            if (self.stochastic_r_values is not None and self.stochastic_r_probs is not None)
            else int(self.preset.num_loops)
        )
        eod_id_arg = int(self._base_trunk_cfg.eod_token_id) if self.eod_doc_masking else None
        lat_id_arg = int(self._base_trunk_cfg.lat_slot_token_id) if self.mask_lat_slot_engram else None

        self.ddp.zero_grad()
        self.engram.zero_sparse_grad()

        ga = self.preset.grad_accum_steps
        inv_ga = 1.0 / float(ga)
        non_block = self.device.type == "cuda"
        ce_acc_dev = torch.zeros((), dtype=torch.float32, device=self.device)

        # Sync-free inner micro-batch loop: ZERO per-mb .item() or .isfinite() DtoH syncs!
        for mb_idx in range(ga):
            if mb_idx < ga - 1:
                self.ddp.set_sync_enabled(False)
            else:
                self.ddp.prepare_for_sync_backward()

            batch = self.prefetcher.next_batch(clone_if_pooled=False)
            token_ids = batch["token_ids"].to(self.device, non_blocking=non_block)
            targets = batch["targets"].to(self.device, non_blocking=non_block)
            # bos_sys_mask already computed off-GPU in prefetch thread via vectorized_bos_sys_mask_np!
            _ = batch["bos_sys_mask"]
            if non_block:
                self.prefetcher.record_slot_event()

            e_t1 = self.engram(
                token_ids,
                update_bloom=False,
                out_dtype=torch.float32,
                validate_bounds=False,
                eod_token_id=eod_id_arg,
                lat_slot_token_id=lat_id_arg,
            )
            with torch.amp.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_bf16
            ):
                if self.eod_doc_masking or self.engram_dropout > 0.0:
                    u_out, _ = self.fwd_hidden_fn(
                        token_ids,
                        num_loops=cur_num_loops,
                        e_tier1=e_t1,
                        eod_doc_masking=self.eod_doc_masking,
                        engram_dropout_p=self.engram_dropout,
                    )
                else:
                    u_out, _ = self.fwd_hidden_fn(
                        token_ids,
                        num_loops=cur_num_loops,
                        e_tier1=e_t1,
                    )
                ce = chunked_factorized_ce_loss(
                    u_out,
                    self.trunk.embed_tokens.weight,
                    targets,
                    chunk_size=self.preset.chunk_ce_size,
                )
            (ce * inv_ga).backward()
            ce_acc_dev.add_(ce.detach().float(), alpha=inv_ga)

        launched = self.ddp.finish_backward(average=True)
        self.total_buckets_launched_in_bwd += int(launched)

        n_emb_t, n_blk_t = _decoupled_clip_grad_norms_syncfree(
            self.embed_head_params,
            self.trunk_block_params,
            max_norm_embed=1.0,
            max_norm_trunk=1.0,
        )
        self.optimizer.step()
        self.engram.step_ema_rmsprop(
            lr=self.preset.engram_lr,
            beta2=0.999,
            grad_clip_norm=1.0,
            stochastic_rounding=True,
            use_kahan=True,
        )

        self.global_step = next_step
        self.total_tokens += self.world_size * ga * self.preset.micro_batch_size * self.preset.seq_len

        if sync_telemetry:
            ce_val = float(ce_acc_dev.item())
            if (
                not math.isfinite(ce_val)
                or not bool(torch.isfinite(n_emb_t).item())
                or not bool(torch.isfinite(n_blk_t).item())
            ):
                raise FloatingPointError(
                    f"Phase0-fast non-finite loss/grad at step {self.global_step}: ce={ce_val}"
                )
            self.last_ce_loss = ce_val

        mem_stats = check_rocm_gfx1201_memory_guard(
            self.device, max_reserved_gib=self.preset.max_reserved_gib
        )
        return {
            "step": self.global_step,
            "total_tokens": self.total_tokens,
            "phase": wsd_phase,
            "trunk_lr": float(cur_adamw_lr),
            "muon_lr": float(cur_muon_lr),
            "ce_loss": float(self.last_ce_loss),
            "kl_loss": 0.0,
            "mem_stats": mem_stats,
            "async_buckets_launched": int(launched),
        }

    def save_latest_checkpoint(
        self,
        latest_dir: Path,
        *,
        phase2_start_tokens: int,
        bloom_info: Dict[str, Any],
        kb_override_blend: float,
        run_telemetry: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Save canonical unfused Bus ABI v1 checkpoint (100% compatible with legacy M3 & morning_eval)."""
        from core0_lab.rdna4_speedup.phase0_lossless import FusedQKVGateUpAdapter

        # Collective gather of head-parallel Arm F3 / S3-1B Engram onto CPU across ALL ranks!
        gathered_eng = self.engram.gather_to_full_engram(target_device=torch.device("cpu"))

        local_shard_state = self.prefetcher.state_dict()
        local_pf_state = self.prefetcher.prefetcher_state_dict()
        local_rank_state = {
            "dataloader_cursor": dict(self.dataloader_cursor),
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
            per_rank_shards: List[Optional[Dict[str, Any]]] = [None for _ in range(self.world_size)]
            per_rank_pf: List[Optional[Dict[str, Any]]] = [None for _ in range(self.world_size)]
            per_rank_states: List[Optional[Dict[str, Any]]] = [None for _ in range(self.world_size)]
            dist.all_gather_object(per_rank_shards, local_shard_state, group=self.process_group)
            dist.all_gather_object(per_rank_pf, local_pf_state, group=self.process_group)
            dist.all_gather_object(per_rank_states, local_rank_state, group=self.process_group)
        else:
            per_rank_shards = [local_shard_state]
            per_rank_pf = [local_pf_state]
            per_rank_states = [local_rank_state]

        meta_out: Optional[Dict[str, Any]] = None
        if not self.sync_ddp or self.rank == 0:
            # Save trunk weights in canonical unfused Core0 Bus ABI v1 format (identical keys for BF16 & OCP FP8!)
            unfused_trunk_sd = FusedQKVGateUpAdapter.unfuse_state_dict(
                {k: v.detach().cpu() for k, v in self.trunk.state_dict().items()},
                config=self._base_trunk_cfg,
            )
            if self.use_muon:
                saved_opt_sd = _cpu_clone_nested(self.optimizer.state_dict())
            else:
                tmp_u = Core0LoopedTrunk(copy.deepcopy(self._base_trunk_cfg))
                tmp_u_opt = torch.optim.AdamW(
                    build_decay_param_groups(list(tmp_u.parameters()), weight_decay=0.1),
                    lr=self.preset.trunk_lr,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                )
                saved_opt_sd = FusedQKVGateUpAdapter.migrate_adamw_fused_to_unfused(
                    self.optimizer.state_dict(),
                    self.trunk,
                    self.optimizer,
                    tmp_u,
                    tmp_u_opt,
                )
                del tmp_u, tmp_u_opt

            muon_meta: Optional[Dict[str, Any]] = (
                {
                    "muon_lr": float(self.muon_lr),
                    "muon_momentum": float(self.muon_momentum),
                    "muon_ns_steps": int(self.muon_ns_steps),
                    "muon_ns_mode": str(self.muon_ns_mode),
                }
                if self.use_muon
                else None
            )

            payload: Dict[str, Any] = {
                "global_step": int(self.global_step),
                "total_tokens": int(self.total_tokens),
                "world_size": int(self.world_size),
                "qat_active": bool(self.qat_active),
                "dataloader_cursor": dict(self.dataloader_cursor),
                "per_rank_states": per_rank_states,
                "torch_rng_state": local_rank_state["torch_rng_state"],
                "cuda_rng_state": local_rank_state["cuda_rng_state"],
                "numpy_rng_state": local_rank_state["numpy_rng_state"],
                "python_rng_state": local_rank_state["python_rng_state"],
                "trunk_state_dict": unfused_trunk_sd,
                "trunk_optimizer_state_dict": saved_opt_sd,
                "tier1_engram": _snapshot_engram_state(gathered_eng),
                "sidecars": {},
                "sidecar_optimizers": {},
                "tier2_engrams": {},
                "ephemeral_scheduler": None,
                "cast_router": None,
                "wsd_scheduler": self.wsd_scheduler.state_dict(),
                "mixture_scheduler": self.mixture_scheduler.state_dict(),
                "m3_meta": {
                    "schema_version": "1.0.0",
                    "preset": asdict(self.preset),
                    "phase_mode": "phase1",
                    "phase0_fast": True,
                    "optimizer_type": self.optimizer_type,
                    "ocp_fp8": bool(self.use_ocp_fp8),
                    "muon_config": muon_meta,
                    "compile_mode": self.compile_mode,
                    "phase2_start_tokens": int(phase2_start_tokens),
                    "kb_override_blend": float(kb_override_blend),
                    "bloom_info": bloom_info,
                    "trunk_config": asdict(self._base_trunk_cfg),
                    "tier1_engram_config": asdict(self._base_engram_cfg),
                    "ephemeral_domain_pool": list(self.shard_mgr.ephemeral_domains or EPHEMERAL_DOMAINS),
                    "per_rank_shard_states": per_rank_shards,
                    "per_rank_prefetcher_states": per_rank_pf,
                    "run_telemetry": dict(run_telemetry),
                },
            }

            latest_dir.mkdir(parents=True, exist_ok=True)
            state_path = latest_dir / "trainer_state.pt"
            save_atomic_checkpoint(state_path, payload)
            state_sha = _sha256_file(state_path)
            state_bytes = state_path.stat().st_size

            meta_out = {
                "schema_version": "1.0.0",
                "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "step": int(self.global_step),
                "total_tokens": int(self.total_tokens),
                "phase_mode": "phase1",
                "phase0_fast": True,
                "optimizer_type": self.optimizer_type,
                "ocp_fp8": bool(self.use_ocp_fp8),
                "muon_config": muon_meta,
                "compile_mode": self.compile_mode,
                "phase2_start_tokens": int(phase2_start_tokens),
                "kb_override_blend": float(kb_override_blend),
                "world_size": int(self.world_size),
                "preset": asdict(self.preset),
                "trunk_config": asdict(self._base_trunk_cfg),
                "tier1_engram_config": asdict(self._base_engram_cfg),
                "bloom_info": bloom_info,
                "mixture_weights": self.mixture_scheduler.weights_at_step(max(1, self.global_step)),
                "has_sidecars": False,
                "sidecar_names": [],
                "cumulative_sidecar_tokens": {},
                "run_telemetry": dict(run_telemetry),
                "trainer_state_file": "trainer_state.pt",
                "trainer_state_bytes": int(state_bytes),
                "trainer_state_sha256": state_sha,
            }
            _atomic_write_json(latest_dir / "metadata.json", meta_out)
            _assert_zero_tmp_files(latest_dir)

        del gathered_eng
        if self.sync_ddp:
            dist.barrier(group=self.process_group)
        return meta_out

    def transition_to_phase2(
        self,
        *,
        canon_lut: Optional[torch.Tensor],
        phase2_start_tokens: int,
        use_zero1: bool,
        ephemeral_domain_pool: Tuple[str, ...],
        kb_override_blend: float,
        phase2_mixture: Optional[Dict[str, float]] = None,
        ramp_steps: int = 250,
    ) -> TandemWSDTrainer:
        """Promote Phase-0 fast Phase-1 session cleanly into ZeRO-1 Phase-2 TandemWSDTrainer."""
        from core0_lab.rdna4_speedup.phase0_lossless import FusedQKVGateUpAdapter

        # 1. Stop prefetcher and sync underlying shard_mgr to exact last-consumed cursor!
        consumed_stream_state = self.prefetcher.state_dict()
        self.prefetcher.close()
        self.shard_mgr.load_state_dict(consumed_stream_state)

        # 2. Capture fused AdamW state (if using AdamW) and release persistent flat grad buffer!
        unfused_opt_sd: Optional[Dict[str, Any]] = None
        if not self.use_muon:
            fused_opt_sd = self.optimizer.state_dict()
        else:
            fused_opt_sd = None
        self.ddp.remove_hooks()
        self.trunk.zero_grad(set_to_none=True)

        # 3. Collectively gather head-parallel Engram back to full MultiHeadEngramTable!
        full_engram = self.engram.gather_to_full_engram(target_device=self.device)

        # 4. Revert OCP FP8 (if active), unfuse trunk back to canonical Bus ABI v1, and migrate AdamW state!
        if fused_opt_sd is not None:
            tmp_u_ref = Core0LoopedTrunk(copy.deepcopy(self._base_trunk_cfg))
            tmp_u_opt = torch.optim.AdamW(
                build_decay_param_groups(list(tmp_u_ref.parameters()), weight_decay=0.1),
                lr=self.preset.trunk_lr,
                betas=(0.9, 0.95),
                eps=1e-8,
            )
            unfused_opt_sd = FusedQKVGateUpAdapter.migrate_adamw_fused_to_unfused(
                fused_opt_sd,
                self.trunk,
                self.optimizer,
                tmp_u_ref,
                tmp_u_opt,
            )
            del tmp_u_ref, tmp_u_opt, fused_opt_sd

        if self.use_ocp_fp8:
            from core0_lab.rdna4_speedup.phase1_fp8_muon import revert_trunk_from_ocp_fp8

            revert_trunk_from_ocp_fp8(self.trunk, inplace=True)

        unfused_trunk = FusedQKVGateUpAdapter.unfuse_trunk(self.trunk, inplace=True)
        if self.device.type == "cuda" and self.preset.name == "core0_500m" and not unfused_trunk.config.grad_ckpt:
            unfused_trunk.config.grad_ckpt = True
            self.preset.grad_ckpt = True

        saved_step = int(self.global_step)
        saved_tokens = int(self.total_tokens)
        saved_wsd_sd = self.wsd_scheduler.state_dict()
        saved_mix_sd = self.mixture_scheduler.state_dict()
        cur_mix = self.mixture_scheduler.weights_at_step(max(1, saved_step))

        self._closed = True
        del self.optimizer, self.ddp, self.engram
        gc.collect()

        new_trainer = build_trainer_for_phase(
            "phase2",
            self.preset,
            trunk=unfused_trunk,
            tier1_engram=full_engram,
            device=self.device,
            canon_lut=canon_lut,
            phase2_start_tokens=phase2_start_tokens,
            use_zero1=use_zero1,
            use_amp_bf16=self.use_amp_bf16,
            seed=self.seed,
            ephemeral_domain_pool=ephemeral_domain_pool,
            initial_mixture=cur_mix,
            kb_override_blend=kb_override_blend,
            process_group=self.process_group,
        )
        if new_trainer.trunk_optimizer is not None and unfused_opt_sd:
            new_trainer.trunk_optimizer.load_state_dict(unfused_opt_sd)

        new_trainer.global_step = saved_step
        new_trainer.total_tokens = saved_tokens
        new_trainer.wsd_scheduler.load_state_dict(saved_wsd_sd)
        new_trainer.mixture_scheduler.load_state_dict(saved_mix_sd)
        _canonicalize_mixture_scheduler(new_trainer.mixture_scheduler)

        target_mix = dict(sorted((phase2_mixture or DEFAULT_PHASE2_MIXTURE).items()))
        new_trainer.mixture_scheduler.schedule_course_correction(
            target_mix,
            current_step=new_trainer.global_step,
            ramp_steps=max(1, int(ramp_steps)),
            enforce_min_ramp_on_large_jump=False,
        )
        _canonicalize_mixture_scheduler(new_trainer.mixture_scheduler)
        return new_trainer


# ---------------------------------------------------------------------------
# 4. Distributed Setup & Main Training Loop
# ---------------------------------------------------------------------------


def _init_distributed(force_cpu: bool = False) -> Tuple[int, int, int, torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    use_cuda = (not force_cpu) and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    is_dist = False
    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        is_dist = True

    return rank, local_rank, world_size, device, is_dist


def _sync_flags_ddp(
    stop_flag: bool,
    save_flag: bool,
    device: torch.device,
    is_dist: bool,
) -> Tuple[bool, bool]:
    if not is_dist:
        return stop_flag, save_flag
    vec = torch.tensor(
        [1 if stop_flag else 0, 1 if save_flag else 0],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    return bool(int(vec[0].item()) > 0), bool(int(vec[1].item()) > 0)


def _dump_nan_diagnostic(
    ckpt_dir: Path,
    *,
    rank: int,
    step: int,
    total_tokens: int,
    phase_mode: str,
    error: Exception,
    mixture: Dict[str, float],
    cursor: Dict[str, int],
) -> Path:
    diag_path = ckpt_dir / f"nan_diagnostic_step_{step}_rank_{rank}.json"
    _atomic_write_json(
        diag_path,
        {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rank": rank,
            "step": step,
            "total_tokens": total_tokens,
            "phase_mode": phase_mode,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "mixture_weights": mixture,
            "dataloader_cursor": cursor,
        },
    )
    return diag_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Core 0 Stage C3 (M3) Core0-500M 2x R9700 Nightly WSD Training Harness."
    )
    p.add_argument("--preset", choices=("core0_500m", "tiny_cpu_test"), default="core0_500m")
    p.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p.add_argument("--canon-lut", type=Path, default=None)
    p.add_argument("--arm-f3-bloom", type=Path, default=None)
    p.add_argument(
        "--arm-f3-bloom-union",
        type=Path,
        action="append",
        default=None,
        help="Optional extra Bloom binary path(s) to bitwise-OR with --arm-f3-bloom (Bloom_v1 | Bloom_v2).",
    )
    p.add_argument("--engram-rows-per-head", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--phase2-start-tokens", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=10_000_000)
    p.add_argument("--max-tokens", type=int, default=0, help="Optional global token budget cap (0=unlimited)")
    p.add_argument("--kb-override-blend", type=float, default=None)
    p.add_argument("--mixture-override", type=str, default=None, help="e.g. prose=0.35,programming=0.25,stem=0.20,universal_core=0.20")
    p.add_argument("--mixture-ramp-steps", type=int, default=250)
    p.add_argument("--zero1", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--phase0-fast",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in verified Phase-0 lossless fast path for Phase 1 (fused QKV/GateUp, "
        "PersistentFlatFP32GradDDP, HeadParallelArmF3Engram S3-1B sharding, "
        "AsyncPinnedShardPrefetcher, Kahan-FP32 Engram, sync-free loop, chunk_ce=2048).",
    )
    p.add_argument(
        "--chunk-ce-size",
        type=int,
        default=None,
        help="Factorized CE chunk size (defaults to 2048 when --phase0-fast is set, else preset default).",
    )
    p.add_argument(
        "--compile-mode",
        type=str,
        default="max-autotune-no-cudagraphs",
        help="torch.compile mode for --phase0-fast (e.g. 'default' or 'max-autotune-no-cudagraphs').",
    )
    p.add_argument("--async-buckets", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bucket-mb", type=float, default=64.0)
    p.add_argument("--prefetch-depth", type=int, default=2)
    p.add_argument(
        "--muon",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable SubspaceSplitMuon hybrid optimizer in --phase0-fast Phase 1 "
        "(splits w_qkv -> Q/K/V and w_gate_up -> Gate/Up before batched Newton-Schulz; "
        "AdamW for embeds/head/norms/gates).",
    )
    p.add_argument(
        "--muon-lr",
        type=float,
        default=0.002,
        help="Peak Muon LR under Moonlight 0.2*sqrt(max(M,N)) scaling (default: 0.002 locked Gate G1 optimum).",
    )
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-weight-decay", type=float, default=0.1)
    p.add_argument("--adamw-weight-decay", type=float, default=0.1)
    p.add_argument(
        "--no-decay-embed-norms",
        action="store_true",
        default=False,
        help="Place embed_tokens, all RMSNorm/AdaRMSNorm, biases, and 1D params in wd=0.0 group (Carbon Audit 17).",
    )
    p.add_argument(
        "--reset-unused-abi-tokens",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Re-init collapsed/unused Bus ABI tokens (65,472..65,535, strictly protecting active BOS/EOS/chat IDs) to active embed RMS and zero AdamW moments.",
    )
    p.add_argument(
        "--reset-abi-allowlist",
        type=str,
        default=None,
        help="Optional comma-separated explicit allowlist of unused ABI token IDs in 65,472..65,535 to reset (active BOS/EOS/chat IDs remain protected).",
    )
    p.add_argument("--engram-dropout", type=float, default=0.0)
    p.add_argument(
        "--eod-doc-masking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable intra-sequence <eod> block-diagonal causal attention masking + <eod> Engram n-gram reset.",
    )
    p.add_argument(
        "--eod-attn-backend",
        choices=["auto", "flex", "dense"],
        default="auto",
        help="Attention mask backend when --eod-doc-masking is enabled (auto selects O(S) FlexAttention BlockMask on GPU for S>=128).",
    )
    p.add_argument(
        "--mask-lat-slot-engram",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Hard-zero S3-1B Tier-1 Engram lookups & n-grams touching <lat_slot> (65,509).",
    )
    p.add_argument("--loop-phase-adarms", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--loop-inject-anchor-mode",
        choices=("e0", "h_prelude", "off"),
        default="e0",
        help="Anchor representation fed into existing w_inj/_loop_inject per loop (e0=Phase-1 default, h_prelude=pure post-Prelude, off=ablation).",
    )
    p.add_argument("--post-loop-rms-clamp", type=float, default=0.0)
    p.add_argument("--committed-final-kv", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--truncated-bptt-k", type=int, default=0)
    p.add_argument("--lifecycle-taps", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--stochastic-r-values", type=str, default=None, help="e.g. '1,2,4,8,16'")
    p.add_argument("--stochastic-r-probs", type=str, default=None, help="e.g. '0.15,0.40,0.20,0.15,0.10'")
    p.add_argument("--cosine-cooldown-steps", type=int, default=0)
    p.add_argument("--cosine-min-lr-ratio", type=float, default=0.05)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument(
        "--muon-ns-mode",
        choices=("ns5", "polar_express"),
        default="ns5",
    )
    p.add_argument(
        "--ocp-fp8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strictly opt-in tensorwise OCP FP8 (OCPFP8Linear on w_qkv/w_o/w_gate_up/w_down). "
        "Requires --muon unless --allow-fp8-adamw is explicitly passed.",
    )
    p.add_argument(
        "--allow-fp8-adamw",
        action="store_true",
        default=False,
        help="Explicit override to permit --ocp-fp8 without --muon (NOT recommended: Gate G1 +0.0736 nat loss).",
    )
    p.add_argument("--force-cpu", action="store_true", default=False)
    p.add_argument("--require-gpu", action="store_true", default=False)
    p.add_argument("--expected-pci-bus-id", type=int, default=-1)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every-minutes", type=float, default=30.0)
    p.add_argument("--save-every-steps", type=int, default=0)
    p.add_argument("--deadline-epoch", type=float, default=None)
    p.add_argument("--max-reserved-gib", type=float, default=30.2)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def run_m3_training(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    # Carbon P1-4: check allocator env vars BEFORE any CUDA/HIP/NCCL initialization!
    check_rocm_allocator_env_safety(force_cpu=bool(args.force_cpu))

    # Phase 1A policy & safety validation BEFORE any GPU/DDP init
    use_muon_req = bool(getattr(args, "muon", False))
    use_ocp_fp8_req = bool(getattr(args, "ocp_fp8", False))
    allow_fp8_adamw = bool(getattr(args, "allow_fp8_adamw", False))
    if use_ocp_fp8_req and not use_muon_req and not allow_fp8_adamw:
        raise ValueError(
            "--ocp-fp8 without --muon is rejected by default (Gate G1 proved tensorwise OCP FP8 + AdamW "
            "regresses +0.0736 nats while FP8 + SubspaceSplitMuon denoises to +0.00087 nats). "
            "Pass --muon (recommended) or explicit --allow-fp8-adamw to override."
        )
    if (use_muon_req or use_ocp_fp8_req) and not bool(args.phase0_fast):
        raise ValueError("--muon and --ocp-fp8 require --phase0-fast in Phase 1.")
    if use_muon_req:
        if float(args.muon_lr) <= 0.0:
            raise ValueError(f"--muon-lr must be > 0, got {args.muon_lr}")
        if not (0.0 <= float(args.muon_momentum) < 1.0):
            raise ValueError(f"--muon-momentum must be in [0, 1), got {args.muon_momentum}")
        if int(args.muon_ns_steps) < 1:
            raise ValueError(f"--muon-ns-steps must be >= 1, got {args.muon_ns_steps}")
        if str(args.muon_ns_mode) == "polar_express" and int(args.muon_ns_steps) != 5:
            raise ValueError(f"--muon-ns-mode polar_express requires --muon-ns-steps 5, got {args.muon_ns_steps}")

    rank, local_rank, world_size, device, is_dist = _init_distributed(force_cpu=args.force_cpu)
    clean_exit = False
    prev_sigterm: Any = None
    prev_sigint: Any = None
    p0_session: Optional[Phase0FastPhase1Session] = None

    try:
        gpu_info = assert_gpu_hardware_isolation(
            device,
            require_gpu=bool(args.require_gpu),
            expected_pci_bus_id=int(args.expected_pci_bus_id),
        )
        if gpu_info is not None and rank == 0:
            print(f"[m3_train] Verified GPU hardware isolation: {gpu_info}", flush=True)

        preset = get_m3_preset(args.preset)
        latest_dir = Path(args.checkpoint_dir) / "latest"
        latest_state_path = latest_dir / "trainer_state.pt"
        latest_meta_path = latest_dir / "metadata.json"

        resuming = bool(args.resume) and latest_state_path.is_file()
        preloaded_ck: Optional[Dict[str, Any]] = None
        saved_m3_meta: Dict[str, Any] = {}

        # Carbon P1-1 & Ergo P1-3/P1-6: single authoritative load of trainer_state.pt on resume!
        if resuming:
            if latest_meta_path.is_file():
                try:
                    meta_json = json.loads(latest_meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta_json = {}
            else:
                meta_json = {}

            preloaded_ck = load_atomic_checkpoint(latest_state_path, map_location="cpu")
            saved_m3_meta = preloaded_ck.get("m3_meta", {})

            # Cross-check metadata SHA-256 when metadata matches trainer_state generation
            if (
                meta_json
                and meta_json.get("step") == preloaded_ck.get("global_step")
                and meta_json.get("trainer_state_sha256")
            ):
                actual_sha = _sha256_file(latest_state_path)
                if actual_sha.lower() != str(meta_json["trainer_state_sha256"]).lower():
                    raise RuntimeError(
                        f"Checkpoint corruption detected on {latest_state_path}: "
                        f"SHA-256 {actual_sha[:16]}... != metadata {str(meta_json['trainer_state_sha256'])[:16]}..."
                    )
            elif meta_json and meta_json.get("step") != preloaded_ck.get("global_step") and rank == 0:
                print(
                    f"[m3_train] WARNING: Torn metadata.json (step={meta_json.get('step')}) vs "
                    f"authoritative trainer_state.pt (step={preloaded_ck.get('global_step')}); "
                    "trusting trainer_state.pt m3_meta.",
                    flush=True,
                )

            # Restore saved preset & schedule recipe from authoritative m3_meta unless explicitly overridden
            saved_preset_dict = saved_m3_meta.get("preset")
            if isinstance(saved_preset_dict, dict):
                for k, v in saved_preset_dict.items():
                    if hasattr(preset, k):
                        setattr(preset, k, v)

        # Apply explicit CLI overrides cleanly
        if args.engram_rows_per_head is not None:
            preset.engram_rows_per_head = int(args.engram_rows_per_head)
        if args.vocab_size is not None:
            preset.vocab_size = int(args.vocab_size)
        if args.micro_batch_size is not None:
            preset.micro_batch_size = int(args.micro_batch_size)
        if args.seq_len is not None:
            preset.seq_len = int(args.seq_len)
        if args.grad_accum_steps is not None:
            preset.grad_accum_steps = int(args.grad_accum_steps)
        if args.grad_ckpt is not None:
            preset.grad_ckpt = bool(args.grad_ckpt)
        if args.chunk_ce_size is not None:
            preset.chunk_ce_size = int(args.chunk_ce_size)
        elif bool(args.phase0_fast):
            preset.chunk_ce_size = 2048
        preset.max_reserved_gib = float(args.max_reserved_gib)

        if args.phase2_start_tokens is not None:
            phase2_start_tokens = int(args.phase2_start_tokens)
        elif resuming and "phase2_start_tokens" in saved_m3_meta:
            phase2_start_tokens = int(saved_m3_meta["phase2_start_tokens"])
        else:
            phase2_start_tokens = 5_000_000_000

        if args.kb_override_blend is not None:
            kb_override_blend = float(args.kb_override_blend)
        elif resuming and "kb_override_blend" in saved_m3_meta:
            kb_override_blend = float(saved_m3_meta["kb_override_blend"])
        else:
            kb_override_blend = 0.95

        use_amp = bool(args.amp_bf16) and (device.type == "cuda")
        use_zero1 = bool(args.zero1) and (world_size > 1)
        phase0_fast_req = bool(args.phase0_fast)
        compile_enabled = (
            bool(args.compile)
            if args.compile is not None
            else (phase0_fast_req and device.type == "cuda")
        )

        # Discover Arm F3 Bloom binary automatically if present under shard_dir
        bloom_path = args.arm_f3_bloom
        if bloom_path is None:
            cand = Path(args.shard_dir) / "arm_f3_crossdoc_bloom.bin"
            if cand.is_file():
                bloom_path = cand
        bloom_union_paths = list(args.arm_f3_bloom_union) if getattr(args, "arm_f3_bloom_union", None) else None

        stoch_r_vals, stoch_r_probs = _parse_stochastic_r_spec(
            getattr(args, "stochastic_r_values", None),
            getattr(args, "stochastic_r_probs", None),
        )
        trunk_p2_overrides: Dict[str, Any] = {}
        if bool(getattr(args, "loop_phase_adarms", False)):
            trunk_p2_overrides["use_loop_phase_adarms"] = True
        anchor_mode_req = str(getattr(args, "loop_inject_anchor_mode", "e0"))
        if anchor_mode_req != "e0":
            trunk_p2_overrides["loop_inject_anchor_mode"] = anchor_mode_req
        if float(getattr(args, "post_loop_rms_clamp", 0.0)) > 0.0:
            trunk_p2_overrides["post_loop_rms_clamp"] = float(args.post_loop_rms_clamp)
        if bool(getattr(args, "committed_final_kv", False)):
            trunk_p2_overrides["committed_final_kv"] = True
        if int(getattr(args, "truncated_bptt_k", 0)) > 0:
            trunk_p2_overrides["truncated_bptt_k"] = int(args.truncated_bptt_k)
        if bool(getattr(args, "lifecycle_taps", False)):
            trunk_p2_overrides["use_lifecycle_taps"] = True
        if bool(getattr(args, "eod_doc_masking", False)):
            trunk_p2_overrides["eod_doc_masking"] = True
        eod_backend_req = str(getattr(args, "eod_attn_backend", "auto"))
        if eod_backend_req != "auto":
            trunk_p2_overrides["eod_attn_backend"] = eod_backend_req
        if float(getattr(args, "engram_dropout", 0.0)) > 0.0:
            trunk_p2_overrides["engram_dropout"] = float(args.engram_dropout)

        abi_allowlist_raw = getattr(args, "reset_abi_allowlist", None)
        abi_allowlist_ids: Optional[List[int]] = (
            [int(x.strip()) for x in str(abi_allowlist_raw).split(",") if x.strip()]
            if abi_allowlist_raw
            else None
        )

        # Carbon P1-3: Fail fast if --canon-lut was explicitly passed but missing!
        if args.canon_lut is not None:
            if not Path(args.canon_lut).is_file():
                raise FileNotFoundError(f"Explicitly requested --canon-lut not found: {args.canon_lut}")
            canon_lut_path: Optional[Path] = Path(args.canon_lut)
        elif DEFAULT_CANON_LUT.is_file():
            canon_lut_path = DEFAULT_CANON_LUT
        else:
            canon_lut_path = None
        canon_lut = load_canonical_lut(canon_lut_path, vocab_size=preset.vocab_size)

        shard_mgr = M3ShardStreamManager(
            args.shard_dir,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            vocab_size=preset.vocab_size,
            include_ephemeral=True,
        )
        eph_pool = tuple(shard_mgr.ephemeral_domains) if shard_mgr.ephemeral_domains else EPHEMERAL_DOMAINS

        trainer: Optional[TandemWSDTrainer] = None
        if resuming:
            assert preloaded_ck is not None
            saved_phase = str(saved_m3_meta.get("phase_mode", "phase1"))
            saved_bloom_specs = saved_m3_meta.get("bloom_info", {}).get("bloom_specs")
            phase_mode = saved_phase
            use_p0_now = phase0_fast_req and (phase_mode == "phase1")
            build_dev = torch.device("cpu") if use_p0_now else device
            trunk, tier1_engram, bloom_info = build_core0_trunk_and_tier1(
                preset,
                device=build_dev,
                canon_lut=canon_lut,
                canon_lut_path=canon_lut_path,
                arm_f3_bloom_path=(None if (saved_bloom_specs and not bloom_union_paths) else bloom_path),
                arm_f3_bloom_union_paths=bloom_union_paths,
                bloom_specs=(None if bloom_union_paths else saved_bloom_specs),
                seed=args.seed,
                trunk_overrides=trunk_p2_overrides,
            )
            if use_p0_now:
                # Re-apply grad_ckpt flag since build_core0_trunk_and_tier1 ran on CPU to save VRAM
                trunk.config.grad_ckpt = bool(preset.grad_ckpt) if device.type == "cuda" else False
                p0_session = Phase0FastPhase1Session(
                    unfused_trunk=trunk,
                    full_tier1_engram=tier1_engram,
                    shard_mgr=shard_mgr,
                    preset=preset,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    is_dist=is_dist,
                    use_amp_bf16=use_amp,
                    enable_compile=compile_enabled,
                    compile_mode=str(args.compile_mode),
                    async_buckets=bool(args.async_buckets),
                    bucket_mb=float(args.bucket_mb),
                    prefetch_depth=int(args.prefetch_depth),
                    seed=args.seed,
                    use_muon=use_muon_req,
                    muon_lr=float(args.muon_lr),
                    muon_momentum=float(args.muon_momentum),
                    muon_weight_decay=float(getattr(args, "muon_weight_decay", 0.1)),
                    adamw_weight_decay=float(getattr(args, "adamw_weight_decay", 0.1)),
                    no_decay_embed_and_norms=bool(getattr(args, "no_decay_embed_norms", False)),
                    muon_ns_steps=int(args.muon_ns_steps),
                    muon_ns_mode=str(args.muon_ns_mode),
                    use_ocp_fp8=use_ocp_fp8_req,
                    eod_doc_masking=bool(getattr(args, "eod_doc_masking", False)),
                    mask_lat_slot_engram=bool(getattr(args, "mask_lat_slot_engram", False)),
                    engram_dropout=float(getattr(args, "engram_dropout", 0.0)),
                    stochastic_r_values=stoch_r_vals,
                    stochastic_r_probs=stoch_r_probs,
                    cosine_cooldown_steps=int(getattr(args, "cosine_cooldown_steps", 0)),
                    cosine_min_lr_ratio=float(getattr(args, "cosine_min_lr_ratio", 0.05)),
                )
                del tier1_engram
                loaded_m3_meta = p0_session.load_from_checkpoint_dict(preloaded_ck)
                if not bloom_union_paths:
                    bloom_info = loaded_m3_meta.get("bloom_info", bloom_info)
                else:
                    # Overlay Bloom_v1 | Bloom_v2 union filters over the resumed checkpoint's single Bloom!
                    from core0_lab.m3_train.arm_f3_bloom import union_arm_f3_bloom_binaries

                    all_bp = [p for p in ([bloom_path] if bloom_path is not None else []) + list(bloom_union_paths)]
                    _, union_filters = union_arm_f3_bloom_binaries(all_bp)
                    for o_name in p0_session.engram.local_order_names:
                        p0_session.engram.bloom_filters[o_name] = copy.deepcopy(union_filters[o_name]).to(device)
                    if rank == 0:
                        print(
                            f"[m3_train] Overlaid Bloom union ({len(all_bp)} files) onto resumed S3-1B Engram.",
                            flush=True,
                        )
                if bool(getattr(args, "reset_unused_abi_tokens", False)):
                    p0_session.abi_reset_receipt = reset_unused_abi_tokens_in_trunk_and_optimizer(
                        p0_session.trunk,
                        p0_session.optimizer,
                        seed=args.seed,
                        allowlist_ids=abi_allowlist_ids,
                    )
                    if rank == 0:
                        print(
                            f"[m3_train] Surgical Bus ABI token reset: {p0_session.abi_reset_receipt}",
                            flush=True,
                        )
                del preloaded_ck
                if rank == 0:
                    print(
                        f"[m3_train] RESUMED (--phase0-fast) from {latest_dir}: step={p0_session.global_step}, "
                        f"tokens={p0_session.total_tokens:,}, phase={phase_mode}, "
                        f"opt={p0_session.optimizer_type}, ocp_fp8={p0_session.use_ocp_fp8}, "
                        f"chunk_ce={preset.chunk_ce_size}, compile={compile_enabled}({args.compile_mode}), "
                        f"world_size={world_size}",
                        flush=True,
                    )
            else:
                trainer = build_trainer_for_phase(
                    phase_mode,
                    preset,
                    trunk=trunk,
                    tier1_engram=tier1_engram,
                    device=device,
                    canon_lut=canon_lut,
                    phase2_start_tokens=phase2_start_tokens,
                    use_zero1=use_zero1,
                    use_amp_bf16=use_amp,
                    seed=args.seed,
                    ephemeral_domain_pool=eph_pool,
                    kb_override_blend=kb_override_blend,
                )
                loaded_m3_meta = load_m3_checkpoint_into(
                    latest_dir,
                    trainer,
                    shard_mgr,
                    preloaded_ck=preloaded_ck,
                    strict_phase_match=True,
                )
                if not bloom_union_paths:
                    bloom_info = loaded_m3_meta.get("bloom_info", bloom_info)
                elif trainer.tier1_engram is not None:
                    from core0_lab.m3_train.arm_f3_bloom import union_arm_f3_bloom_binaries

                    all_bp = [p for p in ([bloom_path] if bloom_path is not None else []) + list(bloom_union_paths)]
                    _, union_filters = union_arm_f3_bloom_binaries(all_bp)
                    for o_name, flt in union_filters.items():
                        trainer.tier1_engram.bloom_filters[o_name] = copy.deepcopy(flt).to(device)
                if bool(getattr(args, "reset_unused_abi_tokens", False)):
                    abi_rec = reset_unused_abi_tokens_in_trunk_and_optimizer(
                        trainer.trunk,
                        trainer.trunk_optimizer,
                        seed=args.seed,
                        allowlist_ids=abi_allowlist_ids,
                    )
                    if rank == 0:
                        print(f"[m3_train] Surgical Bus ABI token reset: {abi_rec}", flush=True)
                del preloaded_ck
                if rank == 0:
                    p0_note = " (Phase 2 uses ZeRO-1 sidecar path)" if phase0_fast_req else ""
                    print(
                        f"[m3_train] RESUMED from {latest_dir}: step={trainer.global_step}, "
                        f"tokens={trainer.total_tokens:,}, phase={phase_mode}{p0_note}, "
                        f"phase2_start={phase2_start_tokens:,}, world_size={world_size}",
                        flush=True,
                    )
        else:
            phase_mode = "phase2" if phase2_start_tokens <= 0 else "phase1"
            use_p0_now = phase0_fast_req and (phase_mode == "phase1")
            build_dev = torch.device("cpu") if use_p0_now else device
            trunk, tier1_engram, bloom_info = build_core0_trunk_and_tier1(
                preset,
                device=build_dev,
                canon_lut=canon_lut,
                canon_lut_path=canon_lut_path,
                arm_f3_bloom_path=bloom_path,
                arm_f3_bloom_union_paths=bloom_union_paths,
                seed=args.seed,
                trunk_overrides=trunk_p2_overrides,
            )
            if use_p0_now:
                trunk.config.grad_ckpt = bool(preset.grad_ckpt) if device.type == "cuda" else False
                p0_session = Phase0FastPhase1Session(
                    unfused_trunk=trunk,
                    full_tier1_engram=tier1_engram,
                    shard_mgr=shard_mgr,
                    preset=preset,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    is_dist=is_dist,
                    use_amp_bf16=use_amp,
                    enable_compile=compile_enabled,
                    compile_mode=str(args.compile_mode),
                    async_buckets=bool(args.async_buckets),
                    bucket_mb=float(args.bucket_mb),
                    prefetch_depth=int(args.prefetch_depth),
                    seed=args.seed,
                    use_muon=use_muon_req,
                    muon_lr=float(args.muon_lr),
                    muon_momentum=float(args.muon_momentum),
                    muon_weight_decay=float(getattr(args, "muon_weight_decay", 0.1)),
                    adamw_weight_decay=float(getattr(args, "adamw_weight_decay", 0.1)),
                    no_decay_embed_and_norms=bool(getattr(args, "no_decay_embed_norms", False)),
                    muon_ns_steps=int(args.muon_ns_steps),
                    muon_ns_mode=str(args.muon_ns_mode),
                    use_ocp_fp8=use_ocp_fp8_req,
                    eod_doc_masking=bool(getattr(args, "eod_doc_masking", False)),
                    mask_lat_slot_engram=bool(getattr(args, "mask_lat_slot_engram", False)),
                    engram_dropout=float(getattr(args, "engram_dropout", 0.0)),
                    stochastic_r_values=stoch_r_vals,
                    stochastic_r_probs=stoch_r_probs,
                    cosine_cooldown_steps=int(getattr(args, "cosine_cooldown_steps", 0)),
                    cosine_min_lr_ratio=float(getattr(args, "cosine_min_lr_ratio", 0.05)),
                )
                del tier1_engram
                if bool(getattr(args, "reset_unused_abi_tokens", False)):
                    p0_session.abi_reset_receipt = reset_unused_abi_tokens_in_trunk_and_optimizer(
                        p0_session.trunk,
                        p0_session.optimizer,
                        seed=args.seed,
                        allowlist_ids=abi_allowlist_ids,
                    )
                if rank == 0:
                    print(
                        f"[m3_train] STARTED fresh (--phase0-fast) preset={preset.name} phase={phase_mode} "
                        f"params={p0_session.trunk.parameter_count()/1e6:.2f}M tier1_rows={preset.engram_rows_per_head} "
                        f"opt={p0_session.optimizer_type}(muon_lr={p0_session.muon_lr if p0_session.use_muon else 0}) "
                        f"ocp_fp8={p0_session.use_ocp_fp8} "
                        f"chunk_ce={preset.chunk_ce_size} compile={compile_enabled}({args.compile_mode}) "
                        f"bloom={bloom_info.get('bloom_mode')} world_size={world_size} "
                        f"amp_bf16={use_amp} device={device}",
                        flush=True,
                    )
            else:
                trainer = build_trainer_for_phase(
                    phase_mode,
                    preset,
                    trunk=trunk,
                    tier1_engram=tier1_engram,
                    device=device,
                    canon_lut=canon_lut,
                    phase2_start_tokens=phase2_start_tokens,
                    use_zero1=use_zero1,
                    use_amp_bf16=use_amp,
                    seed=args.seed,
                    ephemeral_domain_pool=eph_pool,
                    kb_override_blend=kb_override_blend,
                )
                if rank == 0:
                    print(
                        f"[m3_train] STARTED fresh preset={preset.name} phase={phase_mode} "
                        f"params={trunk.parameter_count()/1e6:.2f}M tier1_rows={preset.engram_rows_per_head} "
                        f"bloom={bloom_info.get('bloom_mode')} world_size={world_size} zero1={use_zero1} "
                        f"amp_bf16={use_amp} device={device}",
                        flush=True,
                    )

        # Optional --compile on legacy trainer path (in-place Module.compile preserves exact state_dict keys!)
        if trainer is not None and compile_enabled and hasattr(torch, "compile"):
            if rank == 0:
                print("[m3_train] Enabling in-place torch.compile on trunk blocks...", flush=True)
            for blk_list in (trainer.trunk.prelude, trainer.trunk.core, trainer.trunk.coda):
                for blk in blk_list:
                    if hasattr(blk, "compile"):
                        blk.compile()
                    else:
                        blk.forward = torch.compile(blk.forward)  # type: ignore[method-assign]

        # Optional daily course-correction --mixture-override (250-step linear ramp!)
        override_mix: Optional[Dict[str, float]] = None
        if args.mixture_override:
            allowed_now = (
                PRIMARY_PILLARS if phase_mode == "phase1" else (*PRIMARY_PILLARS, "ephemeral")
            )
            override_mix = parse_mixture_override(args.mixture_override, allowed_domains=allowed_now)
            active_mix_sched = (
                p0_session.mixture_scheduler if p0_session is not None else trainer.mixture_scheduler  # type: ignore[union-attr]
            )
            active_step_now = (
                p0_session.global_step if p0_session is not None else trainer.global_step  # type: ignore[union-attr]
            )
            large_jump = active_mix_sched.schedule_course_correction(
                override_mix,
                current_step=active_step_now,
                ramp_steps=args.mixture_ramp_steps,
                enforce_min_ramp_on_large_jump=True,
            )
            _canonicalize_mixture_scheduler(active_mix_sched)
            if rank == 0:
                print(
                    f"[m3_train] Scheduled mixture override -> {override_mix} "
                    f"(ramp_steps={active_mix_sched._ramp_steps}, large_jump={large_jump})",
                    flush=True,
                )

        if p0_session is not None:
            p0_session.start_prefetcher()

        # Install clean SIGTERM / SIGINT signal handlers
        stop_state = {"requested": False, "reason": ""}

        def _sig_handler(signum: int, _frame: Any) -> None:
            stop_state["requested"] = True
            stop_state["reason"] = signal.Signals(signum).name

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        batch_provider = shard_mgr.make_batch_provider(
            batch_size=preset.micro_batch_size,
            seq_len=preset.seq_len,
        )

        def _cur_step() -> int:
            return p0_session.global_step if p0_session is not None else trainer.global_step  # type: ignore[union-attr]

        def _cur_tokens() -> int:
            return p0_session.total_tokens if p0_session is not None else trainer.total_tokens  # type: ignore[union-attr]

        def _cur_mix_sched() -> MixtureRampScheduler:
            return p0_session.mixture_scheduler if p0_session is not None else trainer.mixture_scheduler  # type: ignore[union-attr]

        def _cur_cursor() -> Dict[str, int]:
            return p0_session.dataloader_cursor if p0_session is not None else trainer.dataloader_cursor  # type: ignore[union-attr]

        t_start = time.monotonic()
        last_save_t = t_start
        start_tokens = _cur_tokens()
        last_ce = 0.0
        last_kl = 0.0
        peak_alloc_gib = 0.0
        peak_reserved_gib = 0.0
        max_alloc_retries = 0
        nan_count = 0
        steps_run = 0
        stopped_early = False
        phase_transitions = 0

        def _telemetry_snapshot() -> Dict[str, Any]:
            elapsed = max(1e-6, time.monotonic() - t_start)
            toks_delta = max(0, _cur_tokens() - start_tokens)
            tel: Dict[str, Any] = {
                "last_ce_loss": round(last_ce, 6),
                "last_kl_loss": round(last_kl, 6),
                "avg_tok_per_s": round(toks_delta / elapsed, 2),
                "peak_allocated_gib": round(peak_alloc_gib, 4),
                "peak_reserved_gib": round(peak_reserved_gib, 4),
                "num_alloc_retries": int(max_alloc_retries),
                "nan_count": int(nan_count),
                "steps_this_session": int(steps_run),
                "phase_transitions": int(phase_transitions),
                "phase0_fast": bool(p0_session is not None),
                "optimizer_type": (p0_session.optimizer_type if p0_session is not None else "adamw"),
                "ocp_fp8": bool(p0_session.use_ocp_fp8) if p0_session is not None else False,
                "stop_reason": stop_state["reason"] or "completed",
            }
            if p0_session is not None:
                tel["async_buckets_launched_in_bwd"] = int(p0_session.total_buckets_launched_in_bwd)
            return tel

        def _save_active_checkpoint() -> None:
            if p0_session is not None:
                p0_session.save_latest_checkpoint(
                    latest_dir,
                    phase2_start_tokens=phase2_start_tokens,
                    bloom_info=bloom_info,
                    kb_override_blend=kb_override_blend,
                    run_telemetry=_telemetry_snapshot(),
                )
            else:
                assert trainer is not None
                save_m3_latest_checkpoint(
                    latest_dir,
                    trainer,
                    shard_mgr,
                    preset=preset,
                    phase_mode=phase_mode,
                    phase2_start_tokens=phase2_start_tokens,
                    bloom_info=bloom_info,
                    kb_override_blend=kb_override_blend,
                    run_telemetry=_telemetry_snapshot(),
                )

        while _cur_step() < int(args.max_steps):
            if args.max_tokens > 0 and _cur_tokens() >= int(args.max_tokens):
                break

            # Seamless Phase 1 -> Phase 2 live transition!
            if (
                phase_mode == "phase1"
                and phase2_start_tokens > 0
                and _cur_tokens() >= phase2_start_tokens
            ):
                if rank == 0:
                    print(
                        f"[m3_train] === PHASE 1 -> PHASE 2 TRANSITION at step={_cur_step()}, "
                        f"tokens={_cur_tokens():,} (threshold={phase2_start_tokens:,}) ===",
                        flush=True,
                    )
                if override_mix is not None:
                    # Preserve user --mixture-override cleanly while folding in 10% ephemeral share
                    p2_mix = {k: v * 0.90 for k, v in override_mix.items()}
                    p2_mix["ephemeral"] = p2_mix.get("ephemeral", 0.0) + 0.10
                else:
                    p2_mix = dict(DEFAULT_PHASE2_MIXTURE)
                if p0_session is not None:
                    trainer = p0_session.transition_to_phase2(
                        canon_lut=canon_lut,
                        phase2_start_tokens=phase2_start_tokens,
                        use_zero1=use_zero1,
                        ephemeral_domain_pool=eph_pool,
                        kb_override_blend=kb_override_blend,
                        phase2_mixture=p2_mix,
                        ramp_steps=args.mixture_ramp_steps,
                    )
                    p0_session = None
                else:
                    assert trainer is not None
                    trainer = transition_phase1_to_phase2(
                        trainer,
                        preset=preset,
                        device=device,
                        canon_lut=canon_lut,
                        phase2_start_tokens=phase2_start_tokens,
                        use_zero1=use_zero1,
                        use_amp_bf16=use_amp,
                        seed=args.seed,
                        ephemeral_domain_pool=eph_pool,
                        kb_override_blend=kb_override_blend,
                        phase2_mixture=p2_mix,
                        ramp_steps=args.mixture_ramp_steps,
                    )
                phase_mode = "phase2"
                phase_transitions += 1

            next_step_num = _cur_step() + 1
            want_log = args.log_every > 0 and (
                next_step_num % args.log_every == 0 or next_step_num == int(args.max_steps)
            )
            want_step_save = args.save_every_steps > 0 and (next_step_num % args.save_every_steps == 0)

            t_step0 = time.monotonic()
            try:
                if p0_session is not None:
                    # Sync telemetry only on log/save/final/signal steps (keeps hot loop 100% sync-free!)
                    need_sync = bool(
                        want_log
                        or want_step_save
                        or stop_state["requested"]
                        or (args.deadline_epoch is not None and time.time() >= float(args.deadline_epoch))
                    )
                    metrics = p0_session.train_step(sync_telemetry=need_sync)
                else:
                    assert trainer is not None
                    metrics = trainer.train_step(batch_provider)
            except FloatingPointError as exc:
                nan_count += 1
                diag = _dump_nan_diagnostic(
                    Path(args.checkpoint_dir),
                    rank=rank,
                    step=_cur_step() + 1,
                    total_tokens=_cur_tokens(),
                    phase_mode=phase_mode,
                    error=exc,
                    mixture=_cur_mix_sched().weights_at_step(_cur_step() + 1),
                    cursor=dict(_cur_cursor()),
                )
                print(
                    f"[m3_train] FATAL NaN/Inf abort on rank {rank}! Diagnostic saved: {diag}",
                    file=sys.stderr,
                    flush=True,
                )
                raise

            step_ms = (time.monotonic() - t_step0) * 1000.0
            steps_run += 1
            last_ce = float(metrics["ce_loss"])
            last_kl = float(metrics["kl_loss"])
            mem = metrics["mem_stats"]
            peak_alloc_gib = max(peak_alloc_gib, float(mem["peak_allocated_gib"]))
            peak_reserved_gib = max(peak_reserved_gib, float(mem["peak_reserved_gib"]))
            max_alloc_retries = max(max_alloc_retries, int(mem["num_alloc_retries"]))

            check_rocm_gfx1201_memory_guard(device, max_reserved_gib=preset.max_reserved_gib)

            if rank == 0 and want_log:
                tel = _telemetry_snapshot()
                p0_tag = " [phase0-fast]" if p0_session is not None else ""
                muon_tag = (
                    f" muon_lr={metrics['muon_lr']:.2e}"
                    if (p0_session is not None and p0_session.use_muon)
                    else ""
                )
                print(
                    f"[m3_train]{p0_tag} step={_cur_step()} tok={_cur_tokens()/1e6:.3f}M "
                    f"mode={phase_mode} wsd={metrics['phase']} lr={metrics['trunk_lr']:.2e}{muon_tag} "
                    f"ce={last_ce:.4f} kl={last_kl:.4f} step_ms={step_ms:.1f} tok/s={tel['avg_tok_per_s']:,.0f} "
                    f"alloc={peak_alloc_gib:.2f}GiB res={peak_reserved_gib:.2f}GiB retries={max_alloc_retries}",
                    flush=True,
                )

            now_wall = time.time()
            now_mono = time.monotonic()
            local_stop = stop_state["requested"]
            if args.deadline_epoch is not None and now_wall >= float(args.deadline_epoch):
                local_stop = True
                if not stop_state["reason"]:
                    stop_state["reason"] = "deadline_epoch"

            local_save = False
            if args.save_every_steps > 0 and (_cur_step() % args.save_every_steps == 0):
                local_save = True
            if rank == 0 and args.save_every_minutes > 0 and (
                (now_mono - last_save_t) >= float(args.save_every_minutes) * 60.0
            ):
                local_save = True

            global_stop, global_save = _sync_flags_ddp(local_stop, local_save, device, is_dist)

            if global_stop:
                if not stop_state["reason"]:
                    stop_state["reason"] = "peer_rank_stop"
                stopped_early = True
                _save_active_checkpoint()
                last_save_t = time.monotonic()
                if rank == 0:
                    print(
                        f"[m3_train] Clean graceful exit ({stop_state['reason']}) at "
                        f"step={_cur_step()}, tokens={_cur_tokens():,}. "
                        f"Atomic checkpoint saved to {latest_dir}.",
                        flush=True,
                    )
                break

            if global_save:
                _save_active_checkpoint()
                last_save_t = time.monotonic()
                if rank == 0:
                    print(
                        f"[m3_train] Periodic atomic checkpoint saved to {latest_dir} "
                        f"(step={_cur_step()}, tokens={_cur_tokens():,}).",
                        flush=True,
                    )

        if not stopped_early:
            _save_active_checkpoint()
            if rank == 0:
                print(
                    f"[m3_train] Completed cleanly at step={_cur_step()}, "
                    f"tokens={_cur_tokens():,}. Saved to {latest_dir}.",
                    flush=True,
                )

        clean_exit = True
        return {
            "rank": rank,
            "world_size": world_size,
            "final_step": int(_cur_step()),
            "total_tokens": int(_cur_tokens()),
            "phase_mode": phase_mode,
            "phase0_fast": bool(phase0_fast_req),
            "stopped_early": stopped_early,
            "stop_reason": stop_state["reason"] or "completed",
            "telemetry": _telemetry_snapshot(),
        }
    finally:
        if p0_session is not None:
            p0_session.close()
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        # Carbon P2-1: only destroy process group on clean exit so single-rank NaN aborts
        # terminate immediately and let torchrun clean up peer workers without NCCL hangs!
        if clean_exit and is_dist and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_m3_training(args)


if __name__ == "__main__":
    main()
