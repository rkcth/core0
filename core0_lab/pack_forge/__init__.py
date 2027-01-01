# SPDX-License-Identifier: Apache-2.0
"""Core 0 Pack-Forge: Carbon-hardened Apache-2.0 PyTorch reference primitives.

Implements Stage C1 / P0 of the 3-Tier Modular Knowledge & Compute Architecture:
  - Tier-1 / Tier-2 Multi-Head Engram tables (4-head x 8d + 2-bit Bloom admission,
    code-safe 64K canonicalizer LUT, INT8 master + deterministic counter-based
    stochastic rounding -> symmetric INT4 QAT/STE export, damped RMS c=1.0,
    FP32 per-row EMA RMSProp beta2=0.999, atomic-free deterministic segment-reduced
    DDP sync, turn-scoped Tier-2 e_null override, Layer-0 CAST convex mixing).
  - Core0 Bus ABI v1 ReZero Dual-Hook MoE Sidecar (3 Core + 1 Late Coda,
    fixed alpha=1.0, zero-init W_down/W_up_engram, 0% wing-dropout, loop-pinned
    routing, DeepSeek-V3 sigmoid affinity + aux-loss-free DDP-synced router biases,
    Radiance-native 4-bit QAT STE cooldown).
  - Minimal 2+4+2 Looped Trunk skeleton (L0-Proxy and Core0-500M) with
    frozen-trunk dgrad + gradient checkpointing + true O(chunk*V) chunked CE.
"""

from .engram_multihead import (
    BloomAdmissionFilter,
    EngramConfig,
    Layer0CastPackRouter,
    MultiHeadEngramTable,
    build_code_safe_lut,
    canonicalize_token_ids,
    damped_rms_norm,
    ddp_sync_sparse_grads,
    dequantize_int4_packed,
    deterministic_segment_reduce,
    hash_ngram_keys,
    hash_to_buckets,
    mix_pack_deltas,
    quantize_int4_packed,
    sync_sparse_grads_multi_rank,
)
from .rezero_moe_sidecar import (
    Core0BusABI,
    DualHookMoESidecar,
    ReZeroMoELayer,
    RoutingDecision,
    SidecarConfig,
    quantize_symmetric_int4_ste,
)
from .trunk_backbone import (
    Core0LoopedTrunk,
    EOD_ATTN_BACKENDS,
    EOD_FLEX_MIN_SEQ_LEN,
    TrunkConfig,
    build_eod_attention_mask,
    build_eod_causal_attn_mask,
    build_eod_doc_ids,
    build_eod_flex_block_mask,
    chunked_factorized_ce_loss,
    is_flex_attention_available,
    resolve_eod_attn_backend,
)

__all__ = [
    "BloomAdmissionFilter",
    "Core0BusABI",
    "Core0LoopedTrunk",
    "DualHookMoESidecar",
    "EOD_ATTN_BACKENDS",
    "EOD_FLEX_MIN_SEQ_LEN",
    "EngramConfig",
    "Layer0CastPackRouter",
    "MultiHeadEngramTable",
    "ReZeroMoELayer",
    "RoutingDecision",
    "SidecarConfig",
    "TrunkConfig",
    "build_code_safe_lut",
    "build_eod_attention_mask",
    "build_eod_causal_attn_mask",
    "build_eod_doc_ids",
    "build_eod_flex_block_mask",
    "canonicalize_token_ids",
    "chunked_factorized_ce_loss",
    "damped_rms_norm",
    "ddp_sync_sparse_grads",
    "dequantize_int4_packed",
    "deterministic_segment_reduce",
    "hash_ngram_keys",
    "hash_to_buckets",
    "is_flex_attention_available",
    "mix_pack_deltas",
    "quantize_int4_packed",
    "quantize_symmetric_int4_ste",
    "resolve_eod_attn_backend",
    "sync_sparse_grads_multi_rank",
]
