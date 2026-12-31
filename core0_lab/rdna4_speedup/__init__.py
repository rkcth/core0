# SPDX-License-Identifier: Apache-2.0
"""RDNA 4 (gfx1201) Training Speedup — Phase A Microbenchmarks & Phase 0 Lossless Primitives.

All components in this package are 100% Apache-2.0, zero-regression lossless systems
building blocks and ground-truth R9700 (gfx1201) microbenchmarking tools designed for
Core0-500M and Arm F3 Tier-1 Engram training.
"""

from .phase0_lossless import (
    AsyncPinnedShardPrefetcher,
    FusedGroupedQueryAttention,
    FusedQKVGateUpAdapter,
    FusedSwiGLUMLP,
    HeadParallelArmF3Engram,
    PersistentFlatFP32GradDDP,
    kahan_fp32_segment_reduce,
    vectorized_bos_sys_mask_np,
    vectorized_bos_sys_mask_tensor,
)

__all__ = [
    "AsyncPinnedShardPrefetcher",
    "FusedGroupedQueryAttention",
    "FusedQKVGateUpAdapter",
    "FusedSwiGLUMLP",
    "HeadParallelArmF3Engram",
    "PersistentFlatFP32GradDDP",
    "kahan_fp32_segment_reduce",
    "vectorized_bos_sys_mask_np",
    "vectorized_bos_sys_mask_tensor",
]
