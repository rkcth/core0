# SPDX-License-Identifier: Apache-2.0
"""Phase 0 Lossless Systems Building Blocks for RDNA 4 (gfx1201) Core0-500M Training.

Implements the five 100% lossless Phase-0 primitives from RDNA4_TRAINING_SPEEDUP_PLAN.md
ready to drop cleanly into ``core0_lab/m3_train`` once Phase A profiling completes:

  1. ``vectorized_bos_sys_mask_np``:
     Pure vectorized NumPy replacement for ``bus_v31.build_bos_and_system_header_mask``
     (zero ``.any().item()`` GPU sync, zero Python ``B x S`` loop, 100% bit-exact).
  2. ``AsyncPinnedShardPrefetcher``:
     Double/triple-buffered background thread prefetcher wrapping
     ``M3ShardStreamManager`` with pre-allocated pinned host memory pool (when CUDA is
     available) and strict consumption-ordered ``state_dict()`` / ``load_state_dict()``
     cursor continuity (zero skipped tokens on ``SIGTERM`` stop).
  3. ``PersistentFlatFP32GradDDP``:
     Replaces Phase-1 ``ZeroRedundancyOptimizer`` with ONE persistent flat FP32
     gradient buffer (zero per-step ``1.74 GiB`` ``torch.cat`` allocation), direct
     zero-copy ``p.grad`` aliasing, single-call ``all_reduce``, and optional
     reverse-readiness async bucket overlap with explicit ``R=2`` loop-hit state
     machine, strict in-order collective launch frontier, and ``handle.wait()``.
  4. ``FusedQKVGateUpAdapter``:
     Fuses ``w_q/w_k/w_v -> w_qkv`` (with zero-copy Loop-1 ``w_qkv[:q_dim]`` Q-slice)
     and ``w_gate/w_up -> w_gate_up`` with exact bidirectional ``state_dict`` and
     ``AdamW`` optimizer-state migration converters (``0.0`` loss/logit diff).
  5. ``HeadParallelArmF3Engram``:
     StillDeadcode-inspired 50/50 head-parallel sharding of Arm F3 Tier-1 Engram
     across ``world_size=2`` (8 n-gram heads + 1/2 unigram dim per rank = 80d) using
     static-shape ``dist.all_to_all_single`` (2.62 MB one-way in BF16 at B=8, S=2048;
     zero dynamic-shape ``ddp_sync_sparse_grads``), bit-exact vs single-rank
     ``MultiHeadEngramTable``.
  6. ``kahan_fp32_segment_reduce``:
     Atomic-free deterministic Kahan-compensated FP32 segmented reduction (PyTorch
     CPU/GPU + optional Triton 3.8 GPU kernel) avoiding RDNA 4's 1/32 FP64 rate.
"""

from __future__ import annotations

import copy
import gc
import queue
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from core0_lab.fusion_primitives.bus_tokens import (
    TOK_BOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_SYSTEM,
)
from core0_lab.m3_train.shard_loader import M3ShardStreamManager
from core0_lab.pack_forge.engram_multihead import (
    BloomAdmissionFilter,
    EngramConfig,
    MultiHeadEngramTable,
    _Int8MasterSubtable,
    _MASK63,
    _splitmix64_mix,
    _stateless_uniform_01,
    _to_i64,
    _validate_fp16_scales,
    canonicalize_token_ids,
    damped_rms_norm,
    deterministic_segment_reduce,
    hash_ngram_keys,
)
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    GroupedQueryAttention,
    RMSNorm,
    SwiGLUMLP,
    TransformerBlock,
    TrunkConfig,
    _apply_rope,
    _committed_kv_gqa_attention,
    _gqa_attention_dispatch,
)

# Module-level optional Triton import (zero GPU init on CPU; keeps `tl` in module globals
# so Triton 3.1.0's AST resolver never raises `NameError: tl is not defined`!).
try:
    import triton
    import triton.language as tl
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# 1. Vectorized CPU NumPy BOS + System Header Mask (Zero GPU Sync, Zero Loop)
# ---------------------------------------------------------------------------


def vectorized_bos_sys_mask_np(
    input_ids: Union[np.ndarray, torch.Tensor],
    bos_id: int = TOK_BOS,
    sys_id: int = TOK_SYSTEM,
    end_id: int = TOK_IM_END,
    *,
    im_start_id: int = TOK_IM_START,
) -> np.ndarray:
    """Pure vectorized NumPy replacement for ``bus_v31.build_bos_and_system_header_mask``.

    Computes the exact boolean mask ``[B, S]`` marking:
      1. Every ``bos_id`` and standalone ``sys_id`` position.
      2. Every system-header framing span ``<|im_start|> <|system|> ... <|im_end|>``
         (including boundary framing tokens) and ``s == 0`` leading ``sys_id`` spans,
         resetting cleanly on ``bos_id``, non-system ``<|im_start|>``, or ``end_id``.

    Uses an O(B * S) parallel prefix scan via ``np.maximum.accumulate`` with zero
    Python loops over ``B`` or ``S`` and zero GPU->CPU syncs. Bit-exact against
    ``bus_v31.build_bos_and_system_header_mask`` across all boundary edge cases.
    """
    if isinstance(input_ids, torch.Tensor):
        arr = input_ids.detach().cpu().numpy()
    else:
        arr = np.asarray(input_ids)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, S], got shape {arr.shape}")

    bsz, seq_len = arr.shape
    is_bos = arr == bos_id
    is_sys = arr == sys_id
    mask_base = is_bos | is_sys
    if seq_len == 0 or not bool(np.any(is_sys)):
        return mask_base

    # Compute next_tok with -1 sentinel at s == seq_len - 1 (matching bus_v31 exactly).
    next_is_sys = np.zeros((bsz, seq_len), dtype=np.bool_)
    if seq_len > 1:
        next_is_sys[:, :-1] = is_sys[:, 1:]

    is_im_start = arr == im_start_id
    is_open_pair = (~is_bos) & is_im_start & next_is_sys
    is_other_im_start = (~is_bos) & is_im_start & (~next_is_sys)

    is_s0_sys = np.zeros((bsz, seq_len), dtype=np.bool_)
    is_s0_sys[:, 0] = (~is_bos[:, 0]) & (~is_im_start[:, 0]) & is_sys[:, 0]

    in_case5 = ~(is_bos | is_open_pair | is_other_im_start | is_s0_sys)
    is_end_reset = in_case5 & (arr == end_id)

    # Parallel 2-state prefix scan:
    #   is_set   -> in_sys_after[s] = True
    #   is_reset -> in_sys_after[s] = False
    #   neither  -> in_sys_after[s] = in_sys_before[s]
    is_set = is_open_pair | is_s0_sys
    is_reset = is_bos | is_other_im_start | is_end_reset

    pos = np.arange(seq_len, dtype=np.int32)[None, :]
    last_set = np.maximum.accumulate(np.where(is_set, pos, -1), axis=1)
    last_reset = np.maximum.accumulate(np.where(is_reset, pos, -1), axis=1)
    in_sys_after = last_set > last_reset

    in_sys_before = np.zeros((bsz, seq_len), dtype=np.bool_)
    if seq_len > 1:
        in_sys_before[:, 1:] = in_sys_after[:, :-1]

    return mask_base | is_open_pair | (in_case5 & in_sys_before)


def vectorized_bos_sys_mask_tensor(
    input_ids: Union[np.ndarray, torch.Tensor],
    bos_id: int = TOK_BOS,
    sys_id: int = TOK_SYSTEM,
    end_id: int = TOK_IM_END,
    *,
    im_start_id: int = TOK_IM_START,
) -> torch.Tensor:
    """Tensor wrapper around ``vectorized_bos_sys_mask_np`` returning CPU bool tensor."""
    return torch.from_numpy(
        np.ascontiguousarray(
            vectorized_bos_sys_mask_np(
                input_ids,
                bos_id=bos_id,
                sys_id=sys_id,
                end_id=end_id,
                im_start_id=im_start_id,
            )
        )
    )


# ---------------------------------------------------------------------------
# 2. Deterministic Kahan-FP32 Segmented Reduction (CPU/GPU + Triton 3.1+)
# ---------------------------------------------------------------------------

_TRITON_KAHAN_KERNEL = None

if triton is not None and tl is not None:

    @triton.jit
    def _kahan_seg_reduce_kernel(
        vals_ptr,
        starts_ptr,
        counts_ptr,
        out_ptr,
        dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
        stride_val_n: tl.int64,
        stride_out_n: tl.int64,
    ):
        seg_id = tl.program_id(0).to(tl.int64)
        start = tl.load(starts_ptr + seg_id).to(tl.int64)
        cnt = tl.load(counts_ptr + seg_id).to(tl.int64)

        for d_base in range(0, dim, BLOCK_D):
            d_offs = d_base + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            d_offs_i64 = d_offs.to(tl.int64)

            s = tl.zeros((BLOCK_D,), dtype=tl.float32)
            c = tl.zeros((BLOCK_D,), dtype=tl.float32)

            i = tl.zeros((), dtype=tl.int64)
            while i < cnt:
                row_idx = start + i
                v = tl.load(
                    vals_ptr + row_idx * stride_val_n + d_offs_i64,
                    mask=d_mask,
                    other=0.0,
                )
                y = v - c
                t = s + y
                c = (t - s) - y
                s = t
                i += 1

            tl.store(out_ptr + seg_id * stride_out_n + d_offs_i64, s, mask=d_mask)

    @triton.jit
    def _kahan_chunk_reduce_kernel(
        vals_ptr,
        chunk_starts_ptr,
        chunk_lens_ptr,
        partial_s_ptr,
        partial_c_ptr,
        dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
        stride_val_n: tl.int64,
        stride_out_n: tl.int64,
    ):
        cid = tl.program_id(0).to(tl.int64)
        start = tl.load(chunk_starts_ptr + cid).to(tl.int64)
        cnt = tl.load(chunk_lens_ptr + cid).to(tl.int64)

        for d_base in range(0, dim, BLOCK_D):
            d_offs = d_base + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            d_offs_i64 = d_offs.to(tl.int64)

            s = tl.zeros((BLOCK_D,), dtype=tl.float32)
            c = tl.zeros((BLOCK_D,), dtype=tl.float32)

            i = tl.zeros((), dtype=tl.int64)
            while i < cnt:
                row_idx = start + i
                v = tl.load(
                    vals_ptr + row_idx * stride_val_n + d_offs_i64,
                    mask=d_mask,
                    other=0.0,
                )
                y = v - c
                t = s + y
                c = (t - s) - y
                s = t
                i += 1

            tl.store(partial_s_ptr + cid * stride_out_n + d_offs_i64, s, mask=d_mask)
            tl.store(partial_c_ptr + cid * stride_out_n + d_offs_i64, c, mask=d_mask)

else:
    _kahan_seg_reduce_kernel = None
    _kahan_chunk_reduce_kernel = None


def _get_triton_kahan_kernel():
    """Return module-level Triton Kahan-FP32 segment reduce kernels (Triton 3.1+ safe)."""
    global _TRITON_KAHAN_KERNEL
    if _TRITON_KAHAN_KERNEL is not None:
        return _TRITON_KAHAN_KERNEL
    if triton is None or tl is None or _kahan_seg_reduce_kernel is None or _kahan_chunk_reduce_kernel is None:
        raise RuntimeError(
            "Triton is not available in this environment; cannot launch Triton Kahan-FP32 kernels."
        )
    _TRITON_KAHAN_KERNEL = (_kahan_seg_reduce_kernel, _kahan_chunk_reduce_kernel)
    return _TRITON_KAHAN_KERNEL


def _kahan_add_vec(
    s: torch.Tensor, c: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single vectorized Kahan compensated addition step in IEEE FP32."""
    y = v - c
    t = s + y
    c_new = (t - s) - y
    return t, c_new


def _pytorch_kahan_segment_reduce_sorted(
    sorted_vals: torch.Tensor,
    counts: torch.Tensor,
    block_len: int = 64,
) -> torch.Tensor:
    """Vectorized atomic-free Kahan-FP32 reduction over sorted contiguous segments.

    Handles both short segments (``<= block_len``) in a single vectorized loop across
    all segments and very long segments (e.g. 10,000-hit unigrams) via two-level
    Kahan block reduction so worst-case Python loop depth stays O(block_len + max_len/block_len)
    with full Kahan compensation throughout.
    """
    num_segs = int(counts.shape[0])
    dim = int(sorted_vals.shape[1])
    device = sorted_vals.device
    if num_segs == 0:
        return torch.empty((0, dim), dtype=torch.float32, device=device)

    starts = counts.cumsum(dim=0) - counts
    max_len = int(counts.max().item())
    if max_len == 1:
        return sorted_vals.float().contiguous()

    vals_f32 = sorted_vals.float()
    out = torch.zeros((num_segs, dim), dtype=torch.float32, device=device)

    # Fast path for all segments with length <= block_len: single parallel Kahan sweep.
    short_mask = counts <= block_len
    if bool(short_mask.any()):
        short_seg_ids = torch.nonzero(short_mask, as_tuple=False).squeeze(1)
        short_starts = starts[short_seg_ids]
        short_counts = counts[short_seg_ids]
        short_max = int(short_counts.max().item())
        s = torch.zeros((short_seg_ids.numel(), dim), dtype=torch.float32, device=device)
        c = torch.zeros_like(s)
        for k in range(short_max):
            active = short_counts > k
            idx = short_starts[active] + k
            s_a, c_a = _kahan_add_vec(s[active], c[active], vals_f32[idx])
            s[active] = s_a
            c[active] = c_a
        out[short_seg_ids] = s

    # Two-level Kahan reduction for long segments (> block_len, e.g. high-freq unigrams).
    long_mask = ~short_mask
    if bool(long_mask.any()):
        long_seg_ids = torch.nonzero(long_mask, as_tuple=False).squeeze(1)
        # Single host transfer of segment bounds (eliminates 3x per-segment .item() syncs).
        long_ids_cpu = long_seg_ids.cpu().tolist()
        long_starts_cpu = starts[long_seg_ids].cpu().tolist()
        long_counts_cpu = counts[long_seg_ids].cpu().tolist()
        for seg_i, st, ln in zip(long_ids_cpu, long_starts_cpu, long_counts_cpu):
            seg_vals = vals_f32[st : st + ln]  # [ln, dim]
            n_full = ln // block_len
            rem = ln - n_full * block_len

            s_outer = torch.zeros((dim,), dtype=torch.float32, device=device)
            c_outer = torch.zeros((dim,), dtype=torch.float32, device=device)

            if n_full > 0:
                # Level 1: vectorized Kahan across all n_full blocks in parallel!
                blocks = seg_vals[: n_full * block_len].view(n_full, block_len, dim)
                sb = torch.zeros((n_full, dim), dtype=torch.float32, device=device)
                cb = torch.zeros_like(sb)
                for k in range(block_len):
                    sb, cb = _kahan_add_vec(sb, cb, blocks[:, k, :])
                # Level 2: Kahan across block partials (and residuals -cb).
                for b_i in range(n_full):
                    s_outer, c_outer = _kahan_add_vec(s_outer, c_outer, sb[b_i])
                    s_outer, c_outer = _kahan_add_vec(s_outer, c_outer, -cb[b_i])

            if rem > 0:
                tail = seg_vals[n_full * block_len :]
                for k in range(rem):
                    s_outer, c_outer = _kahan_add_vec(s_outer, c_outer, tail[k])

            out[seg_i] = s_outer

    return out


def kahan_fp32_segment_reduce(
    row_ids: torch.Tensor,
    grads: torch.Tensor,
    *,
    use_triton: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Atomic-free deterministic Kahan-FP32 segmented sparse gradient reduction.

    Replaces FP64 ``deterministic_segment_reduce`` (which hits RDNA 4's 1/32 FP64
    rate) with sorted-key Kahan-compensated FP32 summation:
      - Zero ``atomicAdd`` race nondeterminism.
      - Near-FP64 accuracy on high-multiplicity unigram rows.
      - Uses Triton 3.8 kernel automatically on CUDA/ROCm when ``use_triton`` is
        True/None, and vectorized PyTorch Kahan-FP32 on CPU (zero GPU touch).
    """
    if row_ids.ndim != 1 or grads.ndim != 2 or row_ids.shape[0] != grads.shape[0]:
        raise ValueError(
            f"Expected row_ids [K] and grads [K, D], got {tuple(row_ids.shape)} and {tuple(grads.shape)}"
        )
    if row_ids.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=row_ids.device),
            torch.empty((0, grads.shape[1]), dtype=torch.float32, device=grads.device),
        )

    ids_i64 = row_ids.to(torch.int64)
    order = torch.argsort(ids_i64, stable=True)
    cur_ids = ids_i64[order]
    cur_vals = grads[order].to(torch.float32).contiguous()

    uniq_ids, counts = torch.unique_consecutive(cur_ids, return_counts=True)
    want_triton = (
        (cur_vals.is_cuda and triton is not None and tl is not None)
        if use_triton is None
        else (bool(use_triton) and cur_vals.is_cuda)
    )

    if want_triton:
        seg_kernel, chunk_kernel = _get_triton_kahan_kernel()
        num_segs = int(uniq_ids.numel())
        dim = int(cur_vals.shape[1])
        block_d = 1
        while block_d < dim and block_d < 256:
            block_d <<= 1
        starts_i64 = (counts.cumsum(dim=0) - counts).to(torch.int64).contiguous()
        counts_i64 = counts.to(torch.int64).contiguous()
        out = torch.empty((num_segs, dim), dtype=torch.float32, device=cur_vals.device)

        split_chunk = 256
        max_cnt = int(counts_i64.max().item())
        if max_cnt <= split_chunk:
            seg_kernel[(num_segs,)](
                cur_vals,
                starts_i64,
                counts_i64,
                out,
                dim=dim,
                BLOCK_D=block_d,
                stride_val_n=int(cur_vals.stride(0)),
                stride_out_n=int(out.stride(0)),
            )
            return uniq_ids, out

        # Two-stage split-K Triton Kahan reduction avoids 1-CU serial tail on Zipfian heavy-hitters.
        short_mask = counts_i64 <= split_chunk
        if bool(short_mask.any()):
            s_idx = torch.nonzero(short_mask, as_tuple=False).squeeze(1)
            s_starts = starts_i64[s_idx].contiguous()
            s_counts = counts_i64[s_idx].contiguous()
            s_out = torch.empty((int(s_idx.numel()), dim), dtype=torch.float32, device=cur_vals.device)
            seg_kernel[(int(s_idx.numel()),)](
                cur_vals,
                s_starts,
                s_counts,
                s_out,
                dim=dim,
                BLOCK_D=block_d,
                stride_val_n=int(cur_vals.stride(0)),
                stride_out_n=int(s_out.stride(0)),
            )
            out[s_idx] = s_out

        long_mask = ~short_mask
        if bool(long_mask.any()):
            l_idx = torch.nonzero(long_mask, as_tuple=False).squeeze(1)
            l_starts = starts_i64[l_idx]
            l_counts = counts_i64[l_idx]
            n_chunks_per_seg = (l_counts + split_chunk - 1) // split_chunk
            total_chunks = int(n_chunks_per_seg.sum().item())
            seg_rep = torch.repeat_interleave(
                torch.arange(int(l_idx.numel()), device=cur_vals.device, dtype=torch.int64),
                n_chunks_per_seg,
            )
            chunk_offsets_base = n_chunks_per_seg.cumsum(dim=0) - n_chunks_per_seg
            local_chunk_id = (
                torch.arange(total_chunks, device=cur_vals.device, dtype=torch.int64)
                - chunk_offsets_base[seg_rep]
            )
            c_starts = (l_starts[seg_rep] + local_chunk_id * split_chunk).contiguous()
            c_ends = torch.minimum(
                c_starts + split_chunk,
                l_starts[seg_rep] + l_counts[seg_rep],
            )
            c_lens = (c_ends - c_starts).contiguous()
            partial_s = torch.empty((total_chunks, dim), dtype=torch.float32, device=cur_vals.device)
            partial_c = torch.empty((total_chunks, dim), dtype=torch.float32, device=cur_vals.device)
            chunk_kernel[(total_chunks,)](
                cur_vals,
                c_starts,
                c_lens,
                partial_s,
                partial_c,
                dim=dim,
                BLOCK_D=block_d,
                stride_val_n=int(cur_vals.stride(0)),
                stride_out_n=int(partial_s.stride(0)),
            )
            # Stage 2: interleave (partial_s, -partial_c) per chunk so residual compensation is preserved!
            paired = torch.stack((partial_s, -partial_c), dim=1).reshape(total_chunks * 2, dim).contiguous()
            p_starts = (chunk_offsets_base * 2).contiguous()
            p_counts = (n_chunks_per_seg * 2).contiguous()
            l_out = torch.empty((int(l_idx.numel()), dim), dtype=torch.float32, device=cur_vals.device)
            seg_kernel[(int(l_idx.numel()),)](
                paired,
                p_starts,
                p_counts,
                l_out,
                dim=dim,
                BLOCK_D=block_d,
                stride_val_n=int(paired.stride(0)),
                stride_out_n=int(l_out.stride(0)),
            )
            out[l_idx] = l_out
        return uniq_ids, out

    out = _pytorch_kahan_segment_reduce_sorted(cur_vals, counts)
    return uniq_ids, out


# ---------------------------------------------------------------------------
# 3. AsyncPinnedShardPrefetcher (Strict Consumption-Ordered Cursor Continuity)
# ---------------------------------------------------------------------------


@dataclass
class _PrefetchedItem:
    domain: str
    batch: Dict[str, torch.Tensor]
    post_state: Dict[str, Any]
    pool_slot: int = -1


class AsyncPinnedShardPrefetcher:
    """Double/triple-buffered background thread prefetcher over ``M3ShardStreamManager``.

    Strict ``SIGTERM`` / checkpoint cursor continuity guarantee:
      - Although the background worker reads up to ``prefetch_depth`` batches ahead
        of the training loop, ``self._consumed_state`` ONLY advances when a batch is
        actually dequeued and returned by ``next_batch()``.
      - Therefore calling ``state_dict()`` after consuming ``K`` batches (even when
        ``K + prefetch_depth`` batches have been prefetched in the background!) returns
        the EXACT bit-identical ``M3ShardStreamManager.state_dict()`` at batch ``K`` —
        zero skipped tokens and zero repeated tokens on ``SIGTERM`` resume!
      - Pre-allocates a fixed ring of pinned host buffers ONCE when CUDA is available
        and ``pin_memory=True`` (never dynamically allocates/frees pinned KFD pages).
      - Computes ``bos_sys_mask`` off-GPU inside the prefetch thread via
        ``vectorized_bos_sys_mask_np``.
    """

    def __init__(
        self,
        stream_manager: M3ShardStreamManager,
        batch_size: int,
        seq_len: int,
        *,
        domain_schedule: Union[str, Sequence[str], Callable[[int], str]] = "universal_core",
        prefetch_depth: int = 2,
        pin_memory: bool = True,
        include_bos_sys_mask: bool = True,
        bos_id: int = TOK_BOS,
        sys_id: int = TOK_SYSTEM,
        end_id: int = TOK_IM_END,
        im_start_id: int = TOK_IM_START,
        force_pool_buffers: bool = False,
        auto_start: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        if prefetch_depth < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")
        if batch_size < 1 or seq_len < 2:
            raise ValueError(f"Invalid batch_size={batch_size}, seq_len={seq_len}")

        self.stream_manager = stream_manager
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.prefetch_depth = int(prefetch_depth)
        self.include_bos_sys_mask = bool(include_bos_sys_mask)
        self.bos_id = int(bos_id)
        self.sys_id = int(sys_id)
        self.end_id = int(end_id)
        self.im_start_id = int(im_start_id)

        self._domain_schedule = domain_schedule
        # Set local CUDA device before pin_memory() so LOCAL_RANK > 0 never opens a cuda:0 context.
        self._cuda_pin_active = bool(pin_memory and torch.cuda.is_available())
        if self._cuda_pin_active and device is not None and device.type == "cuda":
            torch.cuda.set_device(device)
        self._use_pool = bool(self._cuda_pin_active or force_pool_buffers)

        # Authoritative cursor state strictly matching the LAST CONSUMED batch.
        self._state_lock = threading.Lock()
        self._consumed_state: Dict[str, Any] = copy.deepcopy(stream_manager.state_dict())
        self._consumed_count: int = 0
        self._prefetch_step_idx: int = 0

        # Pre-allocated fixed-size host buffer pool (depth + 3 so DMA fence never starves worker).
        self._pool_slots: List[Dict[str, torch.Tensor]] = []
        self._slot_events: List[Optional[Any]] = []
        self._slot_event_recorded: List[bool] = []
        self._free_slot_queue: queue.Queue[int] = queue.Queue()
        self._last_leased_slot: int = -1
        if self._use_pool:
            num_slots = self.prefetch_depth + 3
            for idx in range(num_slots):
                slot_dict = self._alloc_host_slot(pin=self._cuda_pin_active)
                self._pool_slots.append(slot_dict)
                self._slot_events.append(
                    torch.cuda.Event(enable_timing=False) if self._cuda_pin_active else None
                )
                self._slot_event_recorded.append(False)
                self._free_slot_queue.put(idx)

        self._ready_queue: queue.Queue[Union[_PrefetchedItem, BaseException, None]] = queue.Queue(
            maxsize=self.prefetch_depth
        )
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._worker_error: Optional[BaseException] = None
        self._closed = False

        if auto_start:
            self.start()

    def _alloc_host_slot(self, *, pin: bool) -> Dict[str, torch.Tensor]:
        def _mk(dtype: torch.dtype) -> torch.Tensor:
            t = torch.empty((self.batch_size, self.seq_len), dtype=dtype)
            return t.pin_memory() if pin else t

        slot = {
            "token_ids": _mk(torch.int64),
            "targets": _mk(torch.int64),
            "turn_ids": _mk(torch.int64),
            "is_user_prompt": _mk(torch.bool),
        }
        if self.include_bos_sys_mask:
            slot["bos_sys_mask"] = _mk(torch.bool)
        return slot

    def _domain_for_step(self, step_idx: int) -> str:
        sched = self._domain_schedule
        if isinstance(sched, str):
            return sched
        if callable(sched):
            return str(sched(step_idx))
        if len(sched) == 0:
            raise ValueError("domain_schedule sequence must be non-empty")
        return str(sched[step_idx % len(sched)])

    def _attach_bos_sys_mask(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.include_bos_sys_mask:
            batch["bos_sys_mask"] = vectorized_bos_sys_mask_tensor(
                batch["token_ids"],
                bos_id=self.bos_id,
                sys_id=self.sys_id,
                end_id=self.end_id,
                im_start_id=self.im_start_id,
            )
        return batch

    def _fill_pool_slot(self, slot_idx: int, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        slot = self._pool_slots[slot_idx]
        for k in ("token_ids", "targets", "turn_ids", "is_user_prompt"):
            slot[k].copy_(raw_batch[k])
        if self.include_bos_sys_mask:
            mask_np = vectorized_bos_sys_mask_np(
                raw_batch["token_ids"],
                bos_id=self.bos_id,
                sys_id=self.sys_id,
                end_id=self.end_id,
                im_start_id=self.im_start_id,
            )
            slot["bos_sys_mask"].copy_(torch.from_numpy(np.ascontiguousarray(mask_np)))
        return slot

    def _worker_loop(self) -> None:
        slot_idx = -1
        try:
            while not self._stop_event.is_set():
                slot_idx = -1
                if self._use_pool:
                    while not self._stop_event.is_set():
                        try:
                            slot_idx = self._free_slot_queue.get(timeout=0.02)
                            break
                        except queue.Empty:
                            continue
                    if self._stop_event.is_set():
                        if slot_idx >= 0:
                            self._free_slot_queue.put(slot_idx)
                            slot_idx = -1
                        return
                    # P0-3 fix: wait for any in-flight non_blocking H2D DMA reading this pinned slot!
                    if self._cuda_pin_active and self._slot_event_recorded[slot_idx]:
                        ev = self._slot_events[slot_idx]
                        if ev is not None:
                            ev.synchronize()
                        self._slot_event_recorded[slot_idx] = False

                dom = self._domain_for_step(self._prefetch_step_idx)
                self._prefetch_step_idx += 1
                raw_batch = self.stream_manager.next_batch(
                    dom, batch_size=self.batch_size, seq_len=self.seq_len
                )
                post_state = copy.deepcopy(self.stream_manager.state_dict())

                if self._use_pool:
                    out_batch = self._fill_pool_slot(slot_idx, raw_batch)
                else:
                    out_batch = self._attach_bos_sys_mask(raw_batch)

                item = _PrefetchedItem(
                    domain=dom,
                    batch=out_batch,
                    post_state=post_state,
                    pool_slot=slot_idx,
                )
                while not self._stop_event.is_set():
                    try:
                        self._ready_queue.put(item, timeout=0.02)
                        slot_idx = -1  # ownership transferred to ready_queue
                        break
                    except queue.Full:
                        continue
                else:
                    if slot_idx >= 0:
                        self._free_slot_queue.put(slot_idx)
                        slot_idx = -1
                    return
        except BaseException as exc:  # pragma: no cover - propagated to consumer
            if slot_idx >= 0:
                self._free_slot_queue.put(slot_idx)
                slot_idx = -1
            with self._state_lock:
                self._worker_error = exc
            self._stop_event.set()
            try:
                self._ready_queue.put_nowait(exc)
            except queue.Full:
                pass

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("Cannot start a closed AsyncPinnedShardPrefetcher")
        with self._state_lock:
            if self._worker_error is not None:
                raise RuntimeError(
                    "Cannot restart AsyncPinnedShardPrefetcher after terminal worker error; "
                    "call load_state_dict() to recover explicitly."
                ) from self._worker_error
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="AsyncPinnedShardPrefetcher",
            daemon=True,
        )
        self._worker.start()

    def _stop_and_drain(self, *, timeout_sec: float = 10.0) -> None:
        self._stop_event.set()
        deadline = threading.Event()
        waited = 0.0
        # Drain ready_queue while waiting for worker so producer is never blocked on put().
        while self._worker is not None and self._worker.is_alive() and waited < timeout_sec:
            while True:
                try:
                    dropped = self._ready_queue.get_nowait()
                    if isinstance(dropped, _PrefetchedItem) and dropped.pool_slot >= 0:
                        self._free_slot_queue.put(dropped.pool_slot)
                except queue.Empty:
                    break
            self._worker.join(timeout=0.02)
            waited += 0.02
        _ = deadline
        self._worker = None
        while True:
            try:
                dropped = self._ready_queue.get_nowait()
                if isinstance(dropped, _PrefetchedItem) and dropped.pool_slot >= 0:
                    self._free_slot_queue.put(dropped.pool_slot)
            except queue.Empty:
                break

    def close(self) -> None:
        if self._closed:
            return
        self._stop_and_drain()
        self._release_previous_slot()
        self._closed = True

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

    def __enter__(self) -> "AsyncPinnedShardPrefetcher":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def record_slot_event(self, stream: Optional[Any] = None) -> None:
        """Record a CUDA/HIP stream event on the currently leased pinned host slot.

        Call this right after enqueueing ``batch[k].to(device, non_blocking=True)`` on
        a non-default copy stream so the background worker waits for DMA completion
        before overwriting the pinned host buffer. (Automatically recorded on the
        current stream inside ``next_batch()`` when ``pin_memory=True``.)
        """
        slot = self._last_leased_slot
        if slot >= 0 and self._cuda_pin_active:
            ev = self._slot_events[slot]
            if ev is not None:
                ev.record(torch.cuda.current_stream() if stream is None else stream)
                self._slot_event_recorded[slot] = True

    def _release_previous_slot(self, *, record_current_stream: bool = True) -> None:
        if self._last_leased_slot >= 0:
            slot = self._last_leased_slot
            if record_current_stream and self._cuda_pin_active and not self._slot_event_recorded[slot]:
                ev = self._slot_events[slot]
                if ev is not None:
                    ev.record(torch.cuda.current_stream())
                    self._slot_event_recorded[slot] = True
            self._free_slot_queue.put(slot)
            self._last_leased_slot = -1

    def next_batch(
        self,
        domain: Optional[str] = None,
        *,
        clone_if_pooled: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Consume the next batch and advance the authoritative cursor strictly by 1 batch.

        If ``domain`` is specified and differs from the speculatively prefetched item
        at the head of the queue, rolls the underlying ``M3ShardStreamManager`` back to
        the exact last-consumed state, fetches ``domain`` synchronously, updates the
        consumed cursor, and restarts background prefetching cleanly.
        """
        if self._closed:
            raise RuntimeError("AsyncPinnedShardPrefetcher is closed")
        with self._state_lock:
            err = self._worker_error
        if err is not None:
            self._stop_and_drain()
            raise RuntimeError("Prefetch worker failed") from err
        if self._worker is None:
            self.start()

        # Release the previously leased pool slot with a CUDA/HIP event DMA fence!
        self._release_previous_slot(record_current_stream=True)

        raw_item: Union[_PrefetchedItem, BaseException, None] = None
        while True:
            try:
                raw_item = self._ready_queue.get(timeout=0.05)
                break
            except queue.Empty:
                with self._state_lock:
                    err = self._worker_error
                if err is not None:
                    self._stop_and_drain()
                    raise RuntimeError("Prefetch worker failed") from err
                if self._worker is None or not self._worker.is_alive():
                    raise RuntimeError("Prefetch worker terminated unexpectedly")

        if isinstance(raw_item, BaseException):
            self._stop_and_drain()
            raise RuntimeError("Prefetch worker failed") from raw_item
        if raw_item is None:
            self._stop_and_drain()
            raise RuntimeError("Prefetch worker terminated unexpectedly")

        if domain is not None and raw_item.domain != domain:
            # Domain mismatch vs speculative schedule: rollback to exact consumed state!
            if raw_item.pool_slot >= 0:
                self._free_slot_queue.put(raw_item.pool_slot)
            self._stop_and_drain()
            with self._state_lock:
                self.stream_manager.load_state_dict(copy.deepcopy(self._consumed_state))
                sync_raw = self.stream_manager.next_batch(
                    domain, batch_size=self.batch_size, seq_len=self.seq_len
                )
                self._consumed_state = copy.deepcopy(self.stream_manager.state_dict())
                self._consumed_count += 1
                # Resync cyclic sequence schedule phase if domain appears in schedule (P1-2).
                next_idx = self._consumed_count
                sched = self._domain_schedule
                if isinstance(sched, (list, tuple)) and len(sched) > 0:
                    cur_phase = (self._consumed_count - 1) % len(sched)
                    if sched[cur_phase] != domain and domain in sched:
                        next_idx = (sched.index(domain) + 1) % len(sched)
                self._prefetch_step_idx = next_idx

            if self._use_pool:
                sync_slot = self._free_slot_queue.get()
                if self._cuda_pin_active and self._slot_event_recorded[sync_slot]:
                    ev = self._slot_events[sync_slot]
                    if ev is not None:
                        ev.synchronize()
                    self._slot_event_recorded[sync_slot] = False
                sync_batch = self._fill_pool_slot(sync_slot, sync_raw)
                if clone_if_pooled:
                    out = {k: v.clone() for k, v in sync_batch.items()}
                    self._free_slot_queue.put(sync_slot)
                    self.start()
                    return out
                self._last_leased_slot = sync_slot
                self.start()
                return sync_batch

            sync_batch = self._attach_bos_sys_mask(sync_raw)
            self.start()
            return sync_batch

        with self._state_lock:
            self._consumed_state = raw_item.post_state
            self._consumed_count += 1

        if raw_item.pool_slot >= 0:
            if clone_if_pooled:
                out = {k: v.clone() for k, v in raw_item.batch.items()}
                self._free_slot_queue.put(raw_item.pool_slot)
                return out
            self._last_leased_slot = raw_item.pool_slot
        return raw_item.batch

    def make_batch_provider(self):
        """Return a ``TandemWSDTrainer``-compatible ``batch_provider(pillar, cursor)``."""

        def _provider(pillar: str, cursor: Dict[str, int]) -> Dict[str, torch.Tensor]:
            cursor[pillar] = int(cursor.get(pillar, 0)) + 1
            return self.next_batch(domain=pillar)

        return _provider

    def state_dict(self) -> Dict[str, Any]:
        """Return EXACT ``M3ShardStreamManager.state_dict()`` at the last CONSUMED batch."""
        with self._state_lock:
            return copy.deepcopy(self._consumed_state)

    def prefetcher_state_dict(self) -> Dict[str, Any]:
        """Return full prefetcher cursor including ``consumed_count`` for schedule continuity."""
        with self._state_lock:
            return {
                "stream_state": copy.deepcopy(self._consumed_state),
                "consumed_count": int(self._consumed_count),
            }

    def load_state_dict(
        self,
        state: Dict[str, Any],
        *,
        consumed_count: Optional[int] = None,
    ) -> None:
        """Restore cursor state atomically, discarding any stale prefetched batches.

        Accepts either a raw ``M3ShardStreamManager.state_dict()`` OR the full wrapper
        dict returned by ``prefetcher_state_dict()``. Also clears any terminal worker
        error so explicit checkpoint recovery can restart cleanly.
        """
        was_running = self._worker is not None and self._worker.is_alive()
        self._stop_and_drain()
        self._release_previous_slot(record_current_stream=True)
        if "stream_state" in state and "consumed_count" in state and isinstance(state["stream_state"], dict):
            raw_stream_state = state["stream_state"]
            eff_consumed = int(state["consumed_count"]) if consumed_count is None else int(consumed_count)
        else:
            raw_stream_state = state
            eff_consumed = 0 if consumed_count is None else int(consumed_count)
        with self._state_lock:
            self._worker_error = None
            self.stream_manager.load_state_dict(copy.deepcopy(raw_stream_state))
            self._consumed_state = copy.deepcopy(self.stream_manager.state_dict())
            self._consumed_count = eff_consumed
            self._prefetch_step_idx = eff_consumed
        if was_running and not self._closed:
            self.start()


# ---------------------------------------------------------------------------
# 4. PersistentFlatFP32GradDDP (Zero-Copy Flat FP32 Grads + Async R=2 Buckets)
# ---------------------------------------------------------------------------


@dataclass
class _GradSlot:
    param: nn.Parameter
    name: str
    bucket_idx: int
    offset: int
    numel: int
    view_1d: torch.Tensor
    view_shaped: torch.Tensor
    direct_alias: bool


@dataclass
class _GradBucket:
    bucket_idx: int
    offset: int
    length: int
    buffer_view: torch.Tensor
    param_ids: List[int]


class PersistentFlatFP32GradDDP:
    """Lossless Phase-0 DDP manager backed by ONE persistent flat FP32 gradient buffer.

    Eliminates both Phase-1 ``ZeroRedundancyOptimizer`` broadcast overhead AND
    ``_all_reduce_dense_grads()``'s per-step ``1.74 GiB`` ``torch.cat`` allocation:
      - Allocates ONE contiguous FP32 flat buffer at init (``num_alloc_retries == 0``).
      - Aliases FP32 ``p.grad`` directly to zero-copy views inside ``flat_buffer``
        (PyTorch autograd's ``AccumulateGrad`` accumulates in-place directly into the
        persistent view across ``GA`` microbatches and ``R=2`` Core loops!).
      - Supports single-call ``all_reduce(flat_buffer)`` (``async_buckets=False``)
        OR overlapped reverse-readiness async bucket ``all_reduce`` (``async_buckets=True``)
        with:
          * Explicit ``expected_hits`` / ``cur_hits`` state machine (supports ``R=2``
            multi-hit loop tracking, ``GA > 1`` no-sync accumulation, and 0-hit unused
            parameters like ``tier1_engram_proj.weight`` when ``e_tier1=None``).
          * Strict in-order collective launch frontier (``0 -> 1 -> ... -> B-1``) so
            ranks can NEVER cross-order or deadlock async bucket collectives.
          * Mandatory ``handle.wait()`` and deterministic flush of any unlaunched
            buckets inside ``finish_backward()``.
    """

    def __init__(
        self,
        model_or_params: Union[nn.Module, Sequence[nn.Parameter]],
        *,
        bucket_mb: float = 64.0,
        async_buckets: bool = False,
        process_group: Optional[object] = None,
        align_elems: int = 16,
        reverse_order: bool = True,
        expected_hits: Optional[Dict[int, int]] = None,
        device: Optional[torch.device] = None,
        broadcast_init: bool = True,
    ) -> None:
        if bucket_mb <= 0.0:
            raise ValueError(f"bucket_mb must be > 0, got {bucket_mb}")
        if align_elems < 1:
            raise ValueError(f"align_elems must be >= 1, got {align_elems}")

        named_params: List[Tuple[str, nn.Parameter]] = []
        seen_ids: set[int] = set()
        if isinstance(model_or_params, nn.Module):
            for name, p in model_or_params.named_parameters():
                if p.requires_grad and id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    named_params.append((name, p))
        else:
            for idx, p in enumerate(model_or_params):
                if p.requires_grad and id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    named_params.append((f"param_{idx}", p))

        if not named_params:
            raise ValueError("PersistentFlatFP32GradDDP requires at least one trainable parameter")

        if reverse_order:
            named_params = list(reversed(named_params))

        self.process_group = process_group
        self.bucket_mb = float(bucket_mb)
        # Guard compiled autograd: Python post-accumulate hooks & mutable .grad aliases are
        # unsafe under compiled_autograd, so force synchronous flat all_reduce there.
        compiled_ag = bool(
            getattr(getattr(getattr(torch, "_dynamo", None), "config", None), "compiled_autograd", False)
        )
        self.async_buckets = bool(async_buckets) and (not compiled_ag)
        self.align_elems = int(align_elems)
        self.device = named_params[0][1].device if device is None else device

        for name, p in named_params:
            if p.device != self.device:
                raise ValueError(
                    f"Parameter {name!r} is on {p.device}, expected {self.device}"
                )

        if broadcast_init and self._get_world_size() > 1:
            with torch.no_grad():
                for _, p in named_params:
                    dist.broadcast(p.data, src=0, group=self.process_group)

        # Pack parameters into contiguous aligned offsets and bucket ranges.
        bucket_cap_elems = max(1, int((self.bucket_mb * 1024.0 * 1024.0) // 4.0))
        bucket_specs: List[Tuple[int, int, List[Tuple[str, nn.Parameter, int, int]]]] = []
        cur_offset = 0
        cur_b_start = 0
        cur_b_items: List[Tuple[str, nn.Parameter, int, int]] = []

        for name, p in named_params:
            n = int(p.numel())
            aligned_n = ((n + self.align_elems - 1) // self.align_elems) * self.align_elems
            if cur_b_items and (cur_offset - cur_b_start + aligned_n) > bucket_cap_elems:
                bucket_specs.append((cur_b_start, cur_offset - cur_b_start, cur_b_items))
                cur_b_start = cur_offset
                cur_b_items = []
            cur_b_items.append((name, p, cur_offset, n))
            cur_offset += aligned_n

        if cur_b_items:
            bucket_specs.append((cur_b_start, cur_offset - cur_b_start, cur_b_items))

        # ONE persistent flat FP32 buffer for the entire training run!
        self.flat_buffer = torch.zeros(cur_offset, dtype=torch.float32, device=self.device)
        self.slots: Dict[int, _GradSlot] = {}
        self.ordered_slots: List[_GradSlot] = []
        self.buckets: List[_GradBucket] = []

        for b_idx, (b_off, b_len, items) in enumerate(bucket_specs):
            b_pids: List[int] = []
            for name, p, p_off, p_numel in items:
                v1d = self.flat_buffer.narrow(0, p_off, p_numel)
                v_sh = v1d.view(p.shape)
                direct = (p.dtype == torch.float32) and p.is_contiguous()
                slot = _GradSlot(
                    param=p,
                    name=name,
                    bucket_idx=b_idx,
                    offset=p_off,
                    numel=p_numel,
                    view_1d=v1d,
                    view_shaped=v_sh,
                    direct_alias=direct,
                )
                self.slots[id(p)] = slot
                self.ordered_slots.append(slot)
                b_pids.append(id(p))
            self.buckets.append(
                _GradBucket(
                    bucket_idx=b_idx,
                    offset=b_off,
                    length=b_len,
                    buffer_view=self.flat_buffer.narrow(0, b_off, b_len),
                    param_ids=b_pids,
                )
            )

        # Explicit loop-hit & bucket readiness state machine.
        self.expected_hits: Dict[int, int] = {id(slot.param): 1 for slot in self.ordered_slots}
        if expected_hits is not None:
            for pid, h in expected_hits.items():
                if pid in self.slots:
                    self.expected_hits[pid] = int(h)

        self._cur_hits: Dict[int, int] = {id(s.param): 0 for s in self.ordered_slots}
        self._param_marked_ready: Dict[int, bool] = {id(s.param): False for s in self.ordered_slots}
        self._bucket_ready_count: List[int] = [0] * len(self.buckets)
        self._bucket_ready: List[bool] = [False] * len(self.buckets)
        self._bucket_launched: List[bool] = [False] * len(self.buckets)
        self._next_bucket_to_launch: int = 0
        self._handles: List[Tuple[int, Any]] = []

        self._buffer_zeroed: bool = True
        self.sync_enabled: bool = False
        self._calibrating: bool = False
        self._calib_hits: Dict[int, int] = {}
        self._calib_order: List[int] = []
        self._hook_handles: List[Any] = []

        self.attach_grad_views()
        self._register_hooks()

    def attach_grad_views(self) -> None:
        """Bind every FP32 parameter's ``.grad`` directly to its persistent flat-buffer view."""
        for slot in self.ordered_slots:
            if slot.direct_alias:
                if slot.param.grad is None or slot.param.grad.data_ptr() != slot.view_shaped.data_ptr():
                    slot.param.grad = slot.view_shaped

    def _register_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        for slot in self.ordered_slots:
            self._hook_handles.append(
                slot.param.register_post_accumulate_grad_hook(self._make_hook(slot))
            )

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def _get_world_size(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size(self.process_group)
        return 1

    def _reset_bucket_state(self) -> None:
        for pid in self._cur_hits:
            self._cur_hits[pid] = 0
            self._param_marked_ready[pid] = False
        for i in range(len(self.buckets)):
            self._bucket_ready_count[i] = 0
            self._bucket_ready[i] = False
            self._bucket_launched[i] = False
        self._next_bucket_to_launch = 0
        self._handles.clear()

    def zero_grad(self) -> None:
        """Zero persistent flat buffer in-place (zero allocation, keeps ``p.grad`` aliases)."""
        self.flat_buffer.zero_()
        for slot in self.ordered_slots:
            if slot.direct_alias:
                if slot.param.grad is None or slot.param.grad.data_ptr() != slot.view_shaped.data_ptr():
                    slot.param.grad = slot.view_shaped
            else:
                if slot.param.grad is not None:
                    slot.param.grad.zero_()
        self._reset_bucket_state()
        self._buffer_zeroed = True

    def set_sync_enabled(self, enabled: bool) -> None:
        """Toggle whether autograd hooks should trigger async bucket launches."""
        self.sync_enabled = bool(enabled)

    def prepare_for_sync_backward(self) -> None:
        """Reset hit counters and enable sync hooks for the FINAL microbatch backward.

        Call this immediately before the LAST microbatch's ``.backward()`` (NOT before
        microbatch 0 when ``GA > 1``, unless ``expected_hits`` was calibrated across GA).
        Parameters with ``expected_hits == 0`` are pre-marked ready so they cannot stall
        async bucket launches on active neighboring parameters.
        """
        self.attach_grad_views()
        self._reset_bucket_state()
        self.sync_enabled = True
        for slot in self.ordered_slots:
            pid = id(slot.param)
            if self.expected_hits.get(pid, 1) <= 0:
                self._param_marked_ready[pid] = True
                self._bucket_ready_count[slot.bucket_idx] += 1
                if self._bucket_ready_count[slot.bucket_idx] == len(
                    self.buckets[slot.bucket_idx].param_ids
                ):
                    self._bucket_ready[slot.bucket_idx] = True

    def begin_calibration(self) -> None:
        """Start recording exact autograd hit counts on a SINGLE microbatch ``.backward()``."""
        self._calibrating = True
        self._calib_hits = {id(s.param): 0 for s in self.ordered_slots}
        self._calib_order = []
        self.sync_enabled = False

    def end_calibration(self) -> Dict[str, int]:
        """Finalize calibration and populate ``expected_hits`` from observed backward firings."""
        self._calibrating = False
        summary: Dict[str, int] = {}
        for slot in self.ordered_slots:
            pid = id(slot.param)
            h = int(self._calib_hits.get(pid, 0))
            self.expected_hits[pid] = h
            summary[slot.name] = h
        return summary

    def _launch_bucket_async(self, b_idx: int) -> None:
        if self._bucket_launched[b_idx]:
            return
        self._bucket_launched[b_idx] = True
        ws = self._get_world_size()
        if ws <= 1:
            return
        b = self.buckets[b_idx]
        work = dist.all_reduce(
            b.buffer_view,
            op=dist.ReduceOp.SUM,
            group=self.process_group,
            async_op=True,
        )
        self._handles.append((b_idx, work))

    def _advance_launch_frontier(self) -> None:
        """Launch ready buckets strictly in canonical index order 0, 1, 2, ... (deadlock-free)."""
        while (
            self._next_bucket_to_launch < len(self.buckets)
            and self._bucket_ready[self._next_bucket_to_launch]
        ):
            self._launch_bucket_async(self._next_bucket_to_launch)
            self._next_bucket_to_launch += 1

    def _make_hook(self, slot: _GradSlot):
        pid = id(slot.param)
        b_idx = slot.bucket_idx

        def _hook(param: nn.Parameter) -> None:
            if not self._buffer_zeroed:
                raise RuntimeError(
                    "PersistentFlatFP32GradDDP.zero_grad() must be called before backward; "
                    "flat_buffer contains unzeroed gradients from the previous optimizer step "
                    "(do not use optimizer.zero_grad(set_to_none=True) in place of ddp.zero_grad())."
                )
            if self._bucket_launched[b_idx]:
                raise RuntimeError(
                    f"Parameter {slot.name!r} in bucket {b_idx} received a gradient hit AFTER "
                    "its async all_reduce bucket already launched! Check expected_hits calibration "
                    "and ensure prepare_for_sync_backward() is called only before the final microbatch."
                )

            # Accumulate non-FP32 params into persistent FP32 flat slot across microbatches.
            if not slot.direct_alias and param.grad is not None:
                slot.view_shaped.add_(param.grad.float())
                param.grad.zero_()
            elif slot.direct_alias and param.grad is not None:
                # Defensive guard: if an external caller replaced param.grad, preserve its value.
                if param.grad.data_ptr() != slot.view_shaped.data_ptr():
                    slot.view_shaped.add_(param.grad.float())
                    param.grad = slot.view_shaped

            if self._calibrating:
                self._calib_hits[pid] = self._calib_hits.get(pid, 0) + 1
                self._calib_order.append(pid)
                return

            if not self.sync_enabled or not self.async_buckets:
                return

            self._cur_hits[pid] += 1
            exp = self.expected_hits.get(pid, 1)
            if not self._param_marked_ready[pid] and self._cur_hits[pid] >= exp:
                self._param_marked_ready[pid] = True
                self._bucket_ready_count[b_idx] += 1
                if self._bucket_ready_count[b_idx] == len(self.buckets[b_idx].param_ids):
                    self._bucket_ready[b_idx] = True
                    self._advance_launch_frontier()

        return _hook

    @torch.no_grad()
    def finish_backward(self, *, average: bool = True) -> int:
        """Complete all-reduce across all ranks and wait on every outstanding handle.

        Returns the number of buckets launched asynchronously during backward (for telemetry).
        """
        # P0-6 fix: ONLY fold non-FP32 residual grads for buckets NOT YET launched!
        # Never write into an already-launched async bucket while RCCL all_reduce is in flight!
        for slot in self.ordered_slots:
            if (
                not slot.direct_alias
                and not self._bucket_launched[slot.bucket_idx]
                and slot.param.grad is not None
            ):
                slot.view_shaped.add_(slot.param.grad.float())
                slot.param.grad.zero_()

        ws = self._get_world_size()
        launched_during_bwd = sum(1 for x in self._bucket_launched if x)

        if ws > 1:
            if not self.async_buckets:
                # Single-call flat FP32 all_reduce (zero torch.cat allocation!).
                dist.all_reduce(
                    self.flat_buffer,
                    op=dist.ReduceOp.SUM,
                    group=self.process_group,
                )
            else:
                # Flush any remaining unlaunched buckets in strict canonical order 0..B-1.
                for b_idx in range(len(self.buckets)):
                    if not self._bucket_launched[b_idx]:
                        self._launch_bucket_async(b_idx)
                for _, work in self._handles:
                    if work is not None:
                        work.wait()
                self._handles.clear()

            if average:
                self.flat_buffer.mul_(1.0 / float(ws))

        # Mirror reduced FP32 grads back to non-FP32 params AFTER all collectives complete.
        for slot in self.ordered_slots:
            if not slot.direct_alias:
                if slot.param.grad is None:
                    slot.param.grad = slot.view_shaped.to(slot.param.dtype).clone()
                else:
                    slot.param.grad.copy_(slot.view_shaped.to(slot.param.grad.dtype))

        self.sync_enabled = False
        self._buffer_zeroed = False
        return launched_during_bwd

    def verify_grad_aliasing(self) -> bool:
        """Return True iff every FP32 parameter's ``.grad`` aliases ``self.flat_buffer``."""
        base_ptr = self.flat_buffer.data_ptr()
        end_ptr = base_ptr + self.flat_buffer.numel() * self.flat_buffer.element_size()
        for slot in self.ordered_slots:
            if slot.direct_alias:
                if slot.param.grad is None:
                    return False
                ptr = slot.param.grad.data_ptr()
                if ptr != slot.view_shaped.data_ptr() or not (base_ptr <= ptr < end_ptr):
                    return False
        return True


# ---------------------------------------------------------------------------
# 5. FusedQKVGateUpAdapter (Zero-Copy Loop-1 Q-Slice + Exact AdamW Migration)
# ---------------------------------------------------------------------------


class FusedGroupedQueryAttention(nn.Module):
    """Drop-in fused QKV attention with zero-copy Loop-1 ``w_qkv.weight[:q_dim]`` Q-slice."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.num_groups = self.num_heads // self.num_kv_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.w_qkv = nn.Linear(self.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.w_o = nn.Linear(self.q_dim, self.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        attn_mask: Optional[torch.Tensor] = None,
        committed_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        doc_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        if kv_cache is not None:
            qkv = self.w_qkv(x)
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k_curr = k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_curr = v_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))
            k_curr = _apply_rope(self.k_norm(k_curr), cos.to(k_curr.dtype), sin.to(k_curr.dtype))
            k_past, v_past = kv_cache
            k_all = torch.cat((k_past, k_curr), dim=2) if k_past.shape[2] > 0 else k_curr
            v_all = torch.cat((v_past, v_curr), dim=2) if v_past.shape[2] > 0 else v_curr
            attn = F.scaled_dot_product_attention(
                q,
                k_all.to(q.dtype),
                v_all.to(q.dtype),
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=(self.num_groups > 1),
            )
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_dim)
            return self.w_o(attn), (k_curr, v_curr)

        if committed_kv is not None:
            qkv = self.w_qkv(x)
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k_curr = k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_curr = v_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))
            k_curr = _apply_rope(self.k_norm(k_curr), cos.to(k_curr.dtype), sin.to(k_curr.dtype))
            attn = _committed_kv_gqa_attention(
                q,
                k_curr,
                v_curr,
                committed_kv[0],
                committed_kv[1],
                doc_ids=doc_ids,
            )
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_dim)
            return self.w_o(attn), (k_curr, v_curr)

        if shared_kv is not None:
            # Zero-copy contiguous row-major Q-slice: skips K & V GEMMs completely on Loop 1!
            q_weight = self.w_qkv.weight[: self.q_dim]
            q = F.linear(x, q_weight).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))
            k, v = shared_kv
        else:
            qkv = self.w_qkv(x)
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))
            k = _apply_rope(self.k_norm(k), cos.to(k.dtype), sin.to(k.dtype))

        kv_out = (k, v)
        attn = _gqa_attention_dispatch(
            q,
            k,
            v,
            attn_mask=attn_mask,
            enable_gqa=(self.num_groups > 1),
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_dim)
        return self.w_o(attn), kv_out


class FusedSwiGLUMLP(nn.Module):
    """Drop-in fused ``w_gate || w_up`` SwiGLU MLP."""

    def __init__(self, hidden_size: int, d_ff: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_ff = int(d_ff)
        self.w_gate_up = nn.Linear(self.hidden_size, 2 * self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w_gate_up(x)
        gate, up = gate_up.split(self.d_ff, dim=-1)
        return self.w_down(F.silu(gate) * up)


class FusedQKVGateUpAdapter:
    """Bidirectional fusion + state_dict + AdamW optimizer-state migration for Core0LoopedTrunk."""

    @staticmethod
    @torch.no_grad()
    def fuse_trunk(trunk: Core0LoopedTrunk, *, inplace: bool = True) -> Core0LoopedTrunk:
        """Replace ``GroupedQueryAttention`` & ``SwiGLUMLP`` with fused modules bit-identically."""
        target = trunk if inplace else copy.deepcopy(trunk)
        for module in target.modules():
            if not isinstance(module, TransformerBlock):
                continue
            if isinstance(module.attn, GroupedQueryAttention):
                old_a = module.attn
                if old_a.w_q.bias is not None or old_a.w_k.bias is not None or old_a.w_v.bias is not None:
                    raise ValueError("FusedGroupedQueryAttention requires bias=False on w_q/w_k/w_v")
                req_set = {
                    old_a.w_q.weight.requires_grad,
                    old_a.w_k.weight.requires_grad,
                    old_a.w_v.weight.requires_grad,
                }
                if len(req_set) != 1:
                    raise ValueError(
                        "Cannot fuse Q/K/V with mixed requires_grad flags "
                        f"({old_a.w_q.weight.requires_grad}, {old_a.w_k.weight.requires_grad}, {old_a.w_v.weight.requires_grad})"
                    )
                dev = old_a.w_q.weight.device
                dt = old_a.w_q.weight.dtype
                new_a = FusedGroupedQueryAttention(
                    hidden_size=old_a.w_q.in_features,
                    num_heads=old_a.num_heads,
                    num_kv_heads=old_a.num_kv_heads,
                    head_dim=old_a.head_dim,
                ).to(device=dev, dtype=dt)
                new_a.w_qkv.weight.copy_(
                    torch.cat([old_a.w_q.weight, old_a.w_k.weight, old_a.w_v.weight], dim=0)
                )
                new_a.w_qkv.weight.requires_grad_(old_a.w_q.weight.requires_grad)
                new_a.w_o = old_a.w_o
                new_a.q_norm = old_a.q_norm
                new_a.k_norm = old_a.k_norm
                module.attn = new_a  # type: ignore[assignment]

            if isinstance(module.mlp, SwiGLUMLP):
                old_m = module.mlp
                if old_m.w_gate.bias is not None or old_m.w_up.bias is not None:
                    raise ValueError("FusedSwiGLUMLP requires bias=False on w_gate/w_up")
                if old_m.w_gate.weight.requires_grad != old_m.w_up.weight.requires_grad:
                    raise ValueError(
                        "Cannot fuse w_gate/w_up with mixed requires_grad flags "
                        f"({old_m.w_gate.weight.requires_grad}, {old_m.w_up.weight.requires_grad})"
                    )
                dev = old_m.w_gate.weight.device
                dt = old_m.w_gate.weight.dtype
                new_m = FusedSwiGLUMLP(
                    hidden_size=old_m.w_gate.in_features,
                    d_ff=old_m.w_gate.out_features,
                ).to(device=dev, dtype=dt)
                new_m.w_gate_up.weight.copy_(
                    torch.cat([old_m.w_gate.weight, old_m.w_up.weight], dim=0)
                )
                new_m.w_gate_up.weight.requires_grad_(old_m.w_gate.weight.requires_grad)
                new_m.w_down = old_m.w_down
                module.mlp = new_m  # type: ignore[assignment]

        return target

    @staticmethod
    @torch.no_grad()
    def unfuse_trunk(trunk: Core0LoopedTrunk, *, inplace: bool = True) -> Core0LoopedTrunk:
        """Restore exact standard ``Core0 Bus ABI v1`` unfused attention & MLP modules."""
        target = trunk if inplace else copy.deepcopy(trunk)
        for module in target.modules():
            if not isinstance(module, TransformerBlock):
                continue
            if isinstance(module.attn, FusedGroupedQueryAttention):
                old_a = module.attn
                dev = old_a.w_qkv.weight.device
                dt = old_a.w_qkv.weight.dtype
                new_a = GroupedQueryAttention(
                    hidden_size=old_a.hidden_size,
                    num_heads=old_a.num_heads,
                    num_kv_heads=old_a.num_kv_heads,
                    head_dim=old_a.head_dim,
                ).to(device=dev, dtype=dt)
                wq, wk, wv = old_a.w_qkv.weight.split(
                    (old_a.q_dim, old_a.kv_dim, old_a.kv_dim), dim=0
                )
                new_a.w_q.weight.copy_(wq)
                new_a.w_k.weight.copy_(wk)
                new_a.w_v.weight.copy_(wv)
                req = old_a.w_qkv.weight.requires_grad
                new_a.w_q.weight.requires_grad_(req)
                new_a.w_k.weight.requires_grad_(req)
                new_a.w_v.weight.requires_grad_(req)
                new_a.w_o = old_a.w_o
                new_a.q_norm = old_a.q_norm
                new_a.k_norm = old_a.k_norm
                module.attn = new_a

            if isinstance(module.mlp, FusedSwiGLUMLP):
                old_m = module.mlp
                dev = old_m.w_gate_up.weight.device
                dt = old_m.w_gate_up.weight.dtype
                new_m = SwiGLUMLP(
                    hidden_size=old_m.hidden_size,
                    d_ff=old_m.d_ff,
                ).to(device=dev, dtype=dt)
                wg, wu = old_m.w_gate_up.weight.split(old_m.d_ff, dim=0)
                new_m.w_gate.weight.copy_(wg)
                new_m.w_up.weight.copy_(wu)
                req = old_m.w_gate_up.weight.requires_grad
                new_m.w_gate.weight.requires_grad_(req)
                new_m.w_up.weight.requires_grad_(req)
                new_m.w_down = old_m.w_down
                module.mlp = new_m

        return target

    @staticmethod
    def fuse_state_dict(unfused_sd: Dict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
        """Convert an unfused ``Core0LoopedTrunk.state_dict()`` into fused ``w_qkv`` / ``w_gate_up``."""
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        consumed: set[str] = set()

        for key in unfused_sd:
            if key in consumed:
                continue
            if key.endswith(".attn.w_q.weight"):
                prefix = key[: -len("w_q.weight")]
                k_key = prefix + "w_k.weight"
                v_key = prefix + "w_v.weight"
                if k_key not in unfused_sd or v_key not in unfused_sd:
                    raise KeyError(f"Incomplete QKV triple for prefix {prefix!r}")
                out[prefix + "w_qkv.weight"] = torch.cat(
                    [unfused_sd[key], unfused_sd[k_key], unfused_sd[v_key]], dim=0
                ).contiguous()
                consumed.update((key, k_key, v_key))
            elif key.endswith(".attn.w_k.weight") or key.endswith(".attn.w_v.weight"):
                continue
            elif key.endswith(".mlp.w_gate.weight"):
                prefix = key[: -len("w_gate.weight")]
                u_key = prefix + "w_up.weight"
                if u_key not in unfused_sd:
                    raise KeyError(f"Missing w_up.weight for prefix {prefix!r}")
                out[prefix + "w_gate_up.weight"] = torch.cat(
                    [unfused_sd[key], unfused_sd[u_key]], dim=0
                ).contiguous()
                consumed.update((key, u_key))
            elif key.endswith(".mlp.w_up.weight"):
                continue
            else:
                out[key] = unfused_sd[key]
                consumed.add(key)

        orphans = [k for k in unfused_sd if k not in consumed]
        if orphans:
            raise KeyError(f"Malformed/orphan fusion keys not consumed by fuse_state_dict: {orphans}")
        if hasattr(unfused_sd, "_metadata"):
            out._metadata = copy.deepcopy(getattr(unfused_sd, "_metadata"))  # type: ignore[attr-defined]
        return out

    @staticmethod
    def unfuse_state_dict(
        fused_sd: Dict[str, torch.Tensor],
        config: Optional[TrunkConfig] = None,
        *,
        q_dim: Optional[int] = None,
        kv_dim: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Convert a fused ``state_dict`` back to canonical unfused ``Core0 Bus ABI v1`` keys."""
        out: Dict[str, torch.Tensor] = {}
        cfg_q = (config.num_heads * config.head_dim) if config is not None else q_dim
        cfg_kv = (config.num_kv_heads * config.head_dim) if config is not None else kv_dim

        for key, tensor in fused_sd.items():
            if key.endswith(".attn.w_qkv.weight"):
                prefix = key[: -len("w_qkv.weight")]
                qd = cfg_q
                kvd = cfg_kv
                if qd is None:
                    wo_key = prefix + "w_o.weight"
                    if wo_key not in fused_sd:
                        raise ValueError(
                            f"Cannot infer q_dim for {key!r}: pass config/q_dim or include {wo_key!r}"
                        )
                    qd = int(fused_sd[wo_key].shape[1])
                if kvd is None:
                    rem = int(tensor.shape[0]) - int(qd)
                    if rem <= 0 or (rem % 2) != 0:
                        raise ValueError(
                            f"Invalid w_qkv rows {tensor.shape[0]} for q_dim={qd} at {key!r}"
                        )
                    kvd = rem // 2
                wq, wk, wv = tensor.split((int(qd), int(kvd), int(kvd)), dim=0)
                out[prefix + "w_q.weight"] = wq.contiguous()
                out[prefix + "w_k.weight"] = wk.contiguous()
                out[prefix + "w_v.weight"] = wv.contiguous()
            elif key.endswith(".mlp.w_gate_up.weight"):
                prefix = key[: -len("w_gate_up.weight")]
                rows = int(tensor.shape[0])
                if (rows % 2) != 0:
                    raise ValueError(f"Odd w_gate_up rows {rows} at {key!r}")
                d_ff = rows // 2
                wg, wu = tensor.split(d_ff, dim=0)
                out[prefix + "w_gate.weight"] = wg.contiguous()
                out[prefix + "w_up.weight"] = wu.contiguous()
            else:
                out[key] = tensor

        return out

    @staticmethod
    def _build_opt_idx_to_name(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[int, str]:
        """Map optimizer ``state_dict`` integer parameter IDs to canonical model param names."""
        ptr_to_name = {id(p): name for name, p in model.named_parameters()}
        opt_sd = optimizer.state_dict()
        idx_to_name: Dict[int, str] = {}
        for g_obj, g_sd in zip(optimizer.param_groups, opt_sd["param_groups"]):
            for p_obj, p_idx in zip(g_obj["params"], g_sd["params"]):
                pid = id(p_obj)
                if pid not in ptr_to_name:
                    raise KeyError("Optimizer contains a parameter not found in model")
                idx_to_name[int(p_idx)] = ptr_to_name[pid]
        return idx_to_name

    @staticmethod
    def _merge_adamw_entry(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Concatenate elementwise AdamW moment tensors along dim=0 with exact step check."""
        merged: Dict[str, Any] = {}
        ref_step = entries[0].get("step")
        if ref_step is not None:
            for e in entries[1:]:
                st = e.get("step")
                if st is None:
                    raise ValueError("Mismatched AdamW step presence during fusion")
                if isinstance(ref_step, torch.Tensor) and isinstance(st, torch.Tensor):
                    if not bool(torch.equal(ref_step, st)):
                        raise ValueError(f"Mismatched AdamW step tensors: {ref_step} vs {st}")
                elif ref_step != st:
                    raise ValueError(f"Mismatched AdamW step values: {ref_step} vs {st}")
            merged["step"] = ref_step.clone() if isinstance(ref_step, torch.Tensor) else ref_step

        for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if field in entries[0]:
                merged[field] = torch.cat([e[field] for e in entries], dim=0).contiguous()
        return merged

    @staticmethod
    def _split_adamw_entry(
        entry: Dict[str, Any], split_sizes: Tuple[int, ...]
    ) -> List[Dict[str, Any]]:
        """Split fused AdamW moment tensors along dim=0 back into unfused sub-entries."""
        outs: List[Dict[str, Any]] = [{} for _ in split_sizes]
        if "step" in entry:
            st = entry["step"]
            for o in outs:
                o["step"] = st.clone() if isinstance(st, torch.Tensor) else st
        for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if field in entry:
                parts = entry[field].split(split_sizes, dim=0)
                for o, part in zip(outs, parts):
                    o[field] = part.contiguous()
        return outs

    _DEST_IMPL_GROUP_KEYS = frozenset({"params", "fused", "foreach", "capturable", "differentiable"})

    @classmethod
    def _validate_opt_sd_structure(
        cls,
        opt_sd: Dict[str, Any],
        live_opt: torch.optim.Optimizer,
        *,
        label: str,
    ) -> None:
        live_pgs = live_opt.state_dict().get("param_groups", [])
        sd_pgs = opt_sd.get("param_groups", [])
        if len(sd_pgs) != len(live_pgs):
            raise ValueError(
                f"{label} param_groups count mismatch: checkpoint has {len(sd_pgs)}, "
                f"live optimizer has {len(live_pgs)}"
            )
        for g_i, (g_sd, g_live) in enumerate(zip(sd_pgs, live_pgs)):
            if list(g_sd.get("params", [])) != list(g_live.get("params", [])):
                raise ValueError(
                    f"{label} param_groups[{g_i}] param index list mismatch: "
                    f"len(ckpt)={len(g_sd.get('params', []))} vs len(live)={len(g_live.get('params', []))}"
                )

    @classmethod
    def _copy_training_hyperparams(
        cls,
        src_opt_sd: Dict[str, Any],
        dst_sd_template: Dict[str, Any],
    ) -> None:
        src_pgs = src_opt_sd.get("param_groups", [])
        dst_pgs = dst_sd_template.get("param_groups", [])
        if len(src_pgs) != len(dst_pgs):
            raise ValueError(
                f"Optimizer param_groups count mismatch during migration: "
                f"source has {len(src_pgs)}, destination has {len(dst_pgs)}"
            )
        for src_g, dst_g in zip(src_pgs, dst_pgs):
            for k, v in src_g.items():
                if k not in cls._DEST_IMPL_GROUP_KEYS:
                    dst_g[k] = copy.deepcopy(v)

    @staticmethod
    def _normalize_adamw_entry_for_dest(
        entry: Dict[str, Any],
        dst_param: nn.Parameter,
        dst_group: Dict[str, Any],
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        param_dev = dst_param.device
        wants_device_step = bool(dst_group.get("fused", False) or dst_group.get("capturable", False))
        for k, v in entry.items():
            if k == "step":
                if isinstance(v, torch.Tensor):
                    st = v.detach().to(dtype=torch.float32)
                    if st.ndim != 0:
                        st = st.reshape(())
                else:
                    st = torch.tensor(float(v), dtype=torch.float32)
                out["step"] = st.to(device=param_dev if wants_device_step else torch.device("cpu"))
            elif isinstance(v, torch.Tensor):
                out[k] = v.detach().to(device=param_dev).clone()
            else:
                out[k] = copy.deepcopy(v)
        return out

    @classmethod
    def migrate_adamw_unfused_to_fused(
        cls,
        unfused_opt_sd: Dict[str, Any],
        unfused_model: nn.Module,
        unfused_opt: torch.optim.Optimizer,
        fused_model: nn.Module,
        fused_opt: torch.optim.Optimizer,
    ) -> Dict[str, Any]:
        """Migrate an unfused ``AdamW.state_dict()`` (e.g. step=4,864) to a fused trunk optimizer.

        Preserves training hyperparameters while keeping destination execution flags
        (``fused``, ``foreach``, ``capturable``), validates 100% key coverage (zero silent
        state wipe), and normalizes ``step`` tensors for ``AdamW(fused=True)``.
        """
        cls._validate_opt_sd_structure(unfused_opt_sd, unfused_opt, label="unfused_opt_sd")
        src_idx_to_name = cls._build_opt_idx_to_name(unfused_model, unfused_opt)
        dst_idx_to_name = cls._build_opt_idx_to_name(fused_model, fused_opt)
        dst_params_by_name = dict(fused_model.named_parameters())

        src_name_to_state: Dict[str, Dict[str, Any]] = {
            src_idx_to_name[int(idx)]: st
            for idx, st in unfused_opt_sd.get("state", {}).items()
            if int(idx) in src_idx_to_name
        }

        dst_sd_template = copy.deepcopy(fused_opt.state_dict())
        cls._copy_training_hyperparams(unfused_opt_sd, dst_sd_template)

        dst_idx_to_group: Dict[int, Dict[str, Any]] = {}
        for g in dst_sd_template["param_groups"]:
            for p_idx in g["params"]:
                dst_idx_to_group[int(p_idx)] = g

        new_state: Dict[int, Dict[str, Any]] = {}
        consumed_src_names: set[str] = set()
        for dst_idx, name in dst_idx_to_name.items():
            dst_p = dst_params_by_name[name]
            dst_g = dst_idx_to_group[dst_idx]
            if name.endswith(".attn.w_qkv.weight"):
                prefix = name[: -len("w_qkv.weight")]
                q_n, k_n, v_n = prefix + "w_q.weight", prefix + "w_k.weight", prefix + "w_v.weight"
                present = [n for n in (q_n, k_n, v_n) if n in src_name_to_state]
                if len(present) == 3:
                    merged = cls._merge_adamw_entry(
                        [src_name_to_state[q_n], src_name_to_state[k_n], src_name_to_state[v_n]]
                    )
                    new_state[dst_idx] = cls._normalize_adamw_entry_for_dest(merged, dst_p, dst_g)
                    consumed_src_names.update((q_n, k_n, v_n))
                elif len(present) > 0:
                    raise KeyError(
                        f"Partial AdamW QKV state for {name!r}: found {present}, expected all 3"
                    )
            elif name.endswith(".mlp.w_gate_up.weight"):
                prefix = name[: -len("w_gate_up.weight")]
                g_n, u_n = prefix + "w_gate.weight", prefix + "w_up.weight"
                present = [n for n in (g_n, u_n) if n in src_name_to_state]
                if len(present) == 2:
                    merged = cls._merge_adamw_entry([src_name_to_state[g_n], src_name_to_state[u_n]])
                    new_state[dst_idx] = cls._normalize_adamw_entry_for_dest(merged, dst_p, dst_g)
                    consumed_src_names.update((g_n, u_n))
                elif len(present) > 0:
                    raise KeyError(
                        f"Partial AdamW gate/up state for {name!r}: found {present}, expected both"
                    )
            elif name in src_name_to_state:
                new_state[dst_idx] = cls._normalize_adamw_entry_for_dest(
                    src_name_to_state[name], dst_p, dst_g
                )
                consumed_src_names.add(name)

        unconsumed = sorted(set(src_name_to_state.keys()) - consumed_src_names)
        if unconsumed:
            raise KeyError(
                f"Unmigrated unfused AdamW state entries (possible name/prefix mismatch): {unconsumed[:8]}"
            )

        dst_sd_template["state"] = new_state
        return dst_sd_template

    @classmethod
    def migrate_adamw_fused_to_unfused(
        cls,
        fused_opt_sd: Dict[str, Any],
        fused_model: nn.Module,
        fused_opt: torch.optim.Optimizer,
        unfused_model: nn.Module,
        unfused_opt: torch.optim.Optimizer,
    ) -> Dict[str, Any]:
        """Exact inverse migration from a fused trunk ``AdamW.state_dict()`` back to unfused."""
        cls._validate_opt_sd_structure(fused_opt_sd, fused_opt, label="fused_opt_sd")
        src_idx_to_name = cls._build_opt_idx_to_name(fused_model, fused_opt)
        dst_idx_to_name = cls._build_opt_idx_to_name(unfused_model, unfused_opt)
        dst_params_by_name = dict(unfused_model.named_parameters())

        src_name_to_state: Dict[str, Dict[str, Any]] = {
            src_idx_to_name[int(idx)]: st
            for idx, st in fused_opt_sd.get("state", {}).items()
            if int(idx) in src_idx_to_name
        }

        expanded_by_name: Dict[str, Dict[str, Any]] = {}
        for name, st in src_name_to_state.items():
            if name.endswith(".attn.w_qkv.weight"):
                prefix = name[: -len("w_qkv.weight")]
                q_n, k_n, v_n = prefix + "w_q.weight", prefix + "w_k.weight", prefix + "w_v.weight"
                if q_n not in dst_params_by_name or k_n not in dst_params_by_name or v_n not in dst_params_by_name:
                    raise KeyError(f"Unfused model missing Q/K/V target params for {name!r}")
                qd = int(dst_params_by_name[q_n].shape[0])
                kd = int(dst_params_by_name[k_n].shape[0])
                vd = int(dst_params_by_name[v_n].shape[0])
                sq, sk, sv = cls._split_adamw_entry(st, (qd, kd, vd))
                expanded_by_name[q_n] = sq
                expanded_by_name[k_n] = sk
                expanded_by_name[v_n] = sv
            elif name.endswith(".mlp.w_gate_up.weight"):
                prefix = name[: -len("w_gate_up.weight")]
                g_n, u_n = prefix + "w_gate.weight", prefix + "w_up.weight"
                if g_n not in dst_params_by_name or u_n not in dst_params_by_name:
                    raise KeyError(f"Unfused model missing gate/up target params for {name!r}")
                gd = int(dst_params_by_name[g_n].shape[0])
                ud = int(dst_params_by_name[u_n].shape[0])
                sg, su = cls._split_adamw_entry(st, (gd, ud))
                expanded_by_name[g_n] = sg
                expanded_by_name[u_n] = su
            else:
                expanded_by_name[name] = {
                    k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }

        dst_sd_template = copy.deepcopy(unfused_opt.state_dict())
        cls._copy_training_hyperparams(fused_opt_sd, dst_sd_template)

        dst_idx_to_group: Dict[int, Dict[str, Any]] = {}
        for g in dst_sd_template["param_groups"]:
            for p_idx in g["params"]:
                dst_idx_to_group[int(p_idx)] = g

        migrated_names: set[str] = set()
        new_state: Dict[int, Dict[str, Any]] = {}
        for dst_idx, name in dst_idx_to_name.items():
            if name in expanded_by_name:
                new_state[dst_idx] = cls._normalize_adamw_entry_for_dest(
                    expanded_by_name[name],
                    dst_params_by_name[name],
                    dst_idx_to_group[dst_idx],
                )
                migrated_names.add(name)

        unconsumed = sorted(set(expanded_by_name.keys()) - migrated_names)
        if unconsumed:
            raise KeyError(
                f"Unmigrated fused AdamW state entries (possible name/prefix mismatch): {unconsumed[:8]}"
            )

        dst_sd_template["state"] = new_state
        return dst_sd_template


# ---------------------------------------------------------------------------
# 6. HeadParallelArmF3Engram (Whole-Subtable Static-Shape dist.all_to_all_single)
# ---------------------------------------------------------------------------


def _dynamo_disable(fn):
    dyn = getattr(torch, "_dynamo", None)
    if dyn is not None and hasattr(dyn, "disable"):
        return dyn.disable(fn)
    return fn


class _FusedLocalNgramLookupFn(torch.autograd.Function):
    """Single-kernel forward/backward lookup over a rank's locally owned n-gram heads."""

    @staticmethod
    def forward(
        ctx,
        grad_anchor: torch.Tensor,
        composite_ids: torch.Tensor,  # [num_local_heads, W*B, S]
        admitted_masks: torch.Tensor,  # [num_local_heads, W*B, S]
        parent: "HeadParallelArmF3Engram",
        use_int4_ste: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        num_local_heads, total_b, seq_len = composite_ids.shape
        head_dim = parent.config.head_dim
        total_rows = num_local_heads * parent.config.rows_per_head

        w_all = parent._ng_weight_i8.view(total_rows, head_dim)
        s_all = parent._ng_row_scale.view(total_rows)

        ids_1d = composite_ids.reshape(-1)
        w_fp = w_all[ids_1d].float() * s_all[ids_1d].float().unsqueeze(-1)

        if use_int4_ste:
            max_abs = w_fp.abs().amax(dim=-1)
            s4 = _validate_fp16_scales(max_abs, divisor=7.0).float().unsqueeze(-1)
            s4_safe = torch.where(s4 > 0.0, s4, torch.ones_like(s4))
            q4 = torch.clamp(torch.round(w_fp / s4_safe), -7.0, 7.0)
            w_fp = torch.where(s4 > 0.0, q4 * s4, torch.zeros_like(w_fp))

        flat_mask = admitted_masks.reshape(-1)
        w_fp = w_fp * flat_mask.unsqueeze(-1).to(w_fp.dtype)

        out = (
            w_fp.view(num_local_heads, total_b, seq_len, head_dim)
            .permute(1, 2, 0, 3)
            .reshape(total_b, seq_len, num_local_heads * head_dim)
            .to(out_dtype)
        )
        out = out + grad_anchor.to(out_dtype) * 0.0

        ctx.save_for_backward(ids_1d, flat_mask)
        ctx.shape_info = (num_local_heads, total_b, seq_len, head_dim)
        ctx.anchor_dtype = grad_anchor.dtype
        ctx.parent = parent
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ids_1d, flat_mask = ctx.saved_tensors
        num_local_heads, total_b, seq_len, head_dim = ctx.shape_info
        parent: HeadParallelArmF3Engram = ctx.parent

        flat_grad = (
            grad_output.reshape(total_b, seq_len, num_local_heads, head_dim)
            .permute(2, 0, 1, 3)
            .reshape(-1, head_dim)
            .float()
        )
        active_ids = ids_1d[flat_mask]
        active_grads = flat_grad[flat_mask]
        if active_ids.numel() > 0:
            parent._pending_ng_ids.append(active_ids.detach())
            parent._pending_ng_grads.append(active_grads.detach())

        # P0-1 fix: return zero gradient strictly matching grad_anchor's FP32 dtype!
        return (
            torch.zeros((), dtype=ctx.anchor_dtype, device=grad_output.device),
            None,
            None,
            None,
            None,
            None,
        )


class _HeadParallelAllToAllFn(torch.autograd.Function):
    """Differentiable static-shape ``dist.all_to_all_single`` for head-parallel Engram.

    Input ``local_parts`` has shape ``[world_size, B, S, shard_dim]`` where slice ``r``
    contains this rank's owned ``shard_dim`` (80d for Arm F3 on 2 GPUs) evaluated on
    peer rank ``r``'s microbatch ``X_r``.
    """

    @staticmethod
    def forward(
        ctx,
        local_parts: torch.Tensor,
        world_size: int,
        process_group: Optional[object],
        average_grad: bool,
    ) -> torch.Tensor:
        ctx.world_size = int(world_size)
        ctx.process_group = process_group
        ctx.average_grad = bool(average_grad)
        if world_size <= 1:
            return local_parts
        send_buf = local_parts.contiguous()
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=process_group)
        return recv_buf

    @staticmethod
    def backward(ctx, grad_recv: torch.Tensor):
        ws = ctx.world_size
        if ws <= 1:
            return grad_recv, None, None, None
        send_grad = grad_recv.contiguous()
        recv_grad = torch.empty_like(send_grad)
        dist.all_to_all_single(recv_grad, send_grad, group=ctx.process_group)
        if ctx.average_grad:
            recv_grad = recv_grad * (1.0 / float(ws))
        return recv_grad, None, None, None


class HeadParallelArmF3Engram(nn.Module):
    """Whole-subtable head-parallel Arm F3 Tier-1 Engram across DDP ranks (100% bit-exact!).

    P0-5 Fix (Zero Split Subtables — 100% Bit-Exact Training & Lossless Gather):
      Never splits the 32d unigram table along its row-reduction dimension! Instead,
      partitions the 17 whole subtables (1 x 32d unigram + 16 x 8d n-gram heads = 160d)
      into equal-width contiguous channel shards (``160 // W`` dims per rank):
        - ``world_size=2`` (``80d``/rank):
          * Rank 0 owns: full ``32d`` unigram + n-gram heads ``0..5`` (``48d``) = ``80d``.
          * Rank 1 owns: n-gram heads ``6..15`` (``80d``) = ``80d``.
        - ``world_size=4`` (``40d``/rank):
          * Rank 0 owns: full ``32d`` unigram + n-gram head ``0`` (``8d``) = ``40d``.
          * Ranks 1..3 own: 5 n-gram heads each (``40d``).
      Because every subtable remains completely unsplit, ``row_scale``, ``ema_sq``,
      ``grad_clip_norm``, ``use_int4_ste``, and stateless SplitMix64 stochastic rounding
      are **100% bit-identical** to single-rank ``MultiHeadEngramTable`` on BOTH unigram
      AND all 16 n-gram heads, while ``dist.all_to_all_single`` keeps the exact static
      ``[W, B, S, 80]`` shape (``2.62 MB`` one-way in BF16 at ``B=8, S=2048``) and
      reassembles canonical ``[B, S, 160]`` with a single zero-reorder reshape!

    P0-4 Fix (Deadlock-Free Dedicated Process Group):
      When ``world_size > 1`` and ``process_group is None``, creates a dedicated subgroup
      via ``dist.new_group()`` so Engram ``all_to_all_single`` inside backward can never
      collide with ``PersistentFlatFP32GradDDP`` async ``all_reduce`` on ``WORLD``.
    """

    ORDER_NAMES = MultiHeadEngramTable.ORDER_NAMES
    ORDER_SALTS = MultiHeadEngramTable.ORDER_SALTS

    def __init__(
        self,
        config: EngramConfig,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        process_group: Optional[object] = None,
        canon_lut: Optional[torch.Tensor] = None,
        average_grad: bool = True,
        create_dedicated_group: bool = True,
    ) -> None:
        super().__init__()
        if config.tier != 1:
            raise ValueError(f"HeadParallelArmF3Engram targets Tier-1 Arm F3, got tier={config.tier}")

        dist_init = bool(dist.is_available() and dist.is_initialized())
        if world_size is None:
            world_size = dist.get_world_size(process_group) if dist_init else 1
        if rank is None:
            rank = dist.get_rank(process_group) if dist_init else 0

        self.rank = int(rank)
        self.world_size = int(world_size)
        if process_group is None and self.world_size > 1 and dist_init and create_dedicated_group:
            # P0-4 fix: isolate Engram all_to_all_single from WORLD async DDP all_reduce!
            self.process_group = dist.new_group()
            self._owns_process_group = True
        else:
            self.process_group = process_group
            self._owns_process_group = False

        self.config = config
        self.total_dim = config.total_dim
        self.use_int4_ste = config.use_int4_ste
        self.average_grad = bool(average_grad)

        if self.world_size not in (1, 2, 4):
            raise ValueError(
                f"HeadParallelArmF3Engram requires world_size in (1, 2, 4), got {self.world_size}"
            )
        if (self.total_dim % self.world_size) != 0:
            raise ValueError(
                f"total_dim ({self.total_dim}) must be divisible by world_size ({self.world_size})"
            )

        self.local_shard_dim = self.total_dim // self.world_size
        if (
            self.local_shard_dim < config.order_dim
            or (self.local_shard_dim % config.head_dim) != 0
            or ((self.local_shard_dim - config.order_dim) % config.head_dim) != 0
        ):
            raise ValueError(
                f"Incompatible whole-subtable geometry: local_shard_dim={self.local_shard_dim}, "
                f"order_dim={config.order_dim}, head_dim={config.head_dim}"
            )

        # Compute exact whole-subtable head ranges for every rank 0..W-1!
        r0_ng_heads = (self.local_shard_dim - config.order_dim) // config.head_dim
        other_ng_heads = self.local_shard_dim // config.head_dim
        self._rank_head_ranges: List[Tuple[int, int]] = []
        cursor = 0
        for r in range(self.world_size):
            n_h = r0_ng_heads if r == 0 else other_ng_heads
            self._rank_head_ranges.append((cursor, cursor + n_h))
            cursor += n_h
        total_ng_heads = len(self.ORDER_NAMES) * config.num_heads
        if cursor != total_ng_heads:
            raise RuntimeError(f"Internal head partition mismatch: {cursor} != {total_ng_heads}")

        self.owns_unigram: bool = self.rank == 0
        self.local_unigram_dim: int = config.order_dim if self.owns_unigram else 0
        head_lo, head_hi = self._rank_head_ranges[self.rank]
        self.local_global_head_indices: Tuple[int, ...] = tuple(range(head_lo, head_hi))
        self.local_ngram_dim: int = len(self.local_global_head_indices) * config.head_dim
        assert self.local_unigram_dim + self.local_ngram_dim == self.local_shard_dim

        # Determine unique n-gram orders needed by this rank's owned heads (in ascending order).
        local_orders_set = sorted({h // config.num_heads for h in self.local_global_head_indices})
        self.local_order_indices: Tuple[int, ...] = tuple(local_orders_set)
        self.local_order_names: Tuple[str, ...] = tuple(
            self.ORDER_NAMES[o_i] for o_i in self.local_order_indices
        )
        order_to_local_pos = {o_i: pos for pos, o_i in enumerate(self.local_order_indices)}

        if canon_lut is None:
            canon_lut = torch.arange(config.vocab_size, dtype=torch.int64).to(torch.uint32)
        else:
            if canon_lut.dtype != torch.uint32 or canon_lut.shape != (config.vocab_size,):
                raise ValueError(
                    f"canon_lut must have dtype uint32 and shape ({config.vocab_size},), "
                    f"got {canon_lut.dtype} {tuple(canon_lut.shape)}"
                )
        self.register_buffer("canon_lut", canon_lut)
        self.register_buffer("canon_lut_i64", canon_lut.to(torch.int64), persistent=False)

        # Rank 0 owns the COMPLETE unsplit 32d unigram table!
        self.unigram: Optional[_Int8MasterSubtable] = (
            _Int8MasterSubtable(
                num_rows=config.vocab_size,
                dim=config.order_dim,
                subtable_id=0,
                init_mode=config.init_mode,
                init_scale=config.init_scale,
            )
            if self.owns_unigram
            else None
        )

        # Owned whole n-gram heads (6 heads on rank 0, 10 heads on rank 1 at W=2).
        self.bloom_filters = nn.ModuleDict()
        for o_idx in self.local_order_indices:
            name = self.ORDER_NAMES[o_idx]
            self.bloom_filters[name] = BloomAdmissionFilter(
                num_counters=config.bloom_counters,
                num_hashes=config.bloom_hashes,
                threshold=config.bloom_threshold,
                seed_base=0x41B0_0001 + o_idx * 0x1000_1003,
            )

        self._ng_subtables: List[_Int8MasterSubtable] = []
        self._ng_subtable_names: List[str] = []
        self._ng_global_subtable_ids: List[int] = []
        seeds_1d: List[int] = []
        head_to_order_pos: List[int] = []

        ng_init = config.init_mode if config.ngram_init_mode is None else config.ngram_init_mode
        for g_head in self.local_global_head_indices:
            o_idx = g_head // config.num_heads
            h_idx = g_head % config.num_heads
            name = self.ORDER_NAMES[o_idx]
            global_sub_id = 1 + g_head
            sub = _Int8MasterSubtable(
                num_rows=config.rows_per_head,
                dim=config.head_dim,
                subtable_id=global_sub_id,
                init_mode=ng_init,
                init_scale=config.init_scale,
            )
            self._ng_subtables.append(sub)
            self._ng_subtable_names.append(f"{name}.head{h_idx}")
            self._ng_global_subtable_ids.append(global_sub_id)
            seeds_1d.append(_to_i64(0x7000_0001 + o_idx * 0x0100_0033 + h_idx * 0x0010_0007))
            head_to_order_pos.append(order_to_local_pos[o_idx])

        num_local_slots = len(self._ng_subtables)
        self.register_buffer(
            "_ng_weight_i8",
            torch.stack([s.weight_i8 for s in self._ng_subtables], dim=0).contiguous(),
        )
        self.register_buffer(
            "_ng_row_scale",
            torch.stack([s.row_scale for s in self._ng_subtables], dim=0).contiguous(),
        )
        self.register_buffer(
            "_ng_ema_sq",
            torch.stack([s.ema_sq for s in self._ng_subtables], dim=0).contiguous(),
        )
        self.register_buffer(
            "_ng_row_steps",
            torch.stack([s.row_steps for s in self._ng_subtables], dim=0).contiguous(),
        )
        self.register_buffer("_ng_global_step", torch.zeros((), dtype=torch.int64))
        self.register_buffer("_ng_seeds_1d", torch.tensor(seeds_1d, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "_ng_head_to_order_pos",
            torch.tensor(head_to_order_pos, dtype=torch.int64),
            persistent=False,
        )
        offsets_1d = torch.arange(num_local_slots, dtype=torch.int64) * config.rows_per_head
        self.register_buffer("_ng_offsets_1d", offsets_1d, persistent=False)
        self.register_buffer(
            "_ng_global_sub_ids",
            torch.tensor(self._ng_global_subtable_ids, dtype=torch.int64),
            persistent=False,
        )
        self._ng_grad_anchor = nn.Parameter(torch.zeros(()))

        self._pending_ng_ids: List[torch.Tensor] = []
        self._pending_ng_grads: List[torch.Tensor] = []
        self._bind_ngram_views()

    def _bind_ngram_views(self) -> None:
        for slot, sub in enumerate(self._ng_subtables):
            sub._buffers["weight_i8"] = self._ng_weight_i8[slot]
            sub._buffers["row_scale"] = self._ng_row_scale[slot]
            sub._buffers["ema_sq"] = self._ng_ema_sq[slot]
            sub._buffers["row_steps"] = self._ng_row_steps[slot]
            # P1-3 fix: bind global_step directly to _ng_global_step (zero DtoH syncs!).
            sub._buffers["global_step"] = self._ng_global_step

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        dtype_pins = {
            "canon_lut": torch.uint32,
            "canon_lut_i64": torch.int64,
            "_ng_weight_i8": torch.int8,
            "_ng_row_scale": torch.float32,
            "_ng_ema_sq": torch.float32,
            "_ng_row_steps": torch.int32,
            "_ng_global_step": torch.int64,
            "_ng_seeds_1d": torch.int64,
            "_ng_head_to_order_pos": torch.int64,
            "_ng_offsets_1d": torch.int64,
            "_ng_global_sub_ids": torch.int64,
        }
        for name, dt in dtype_pins.items():
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype != dt:
                self._buffers[name] = buf.to(dtype=dt)
        self._bind_ngram_views()
        return res

    @torch.no_grad()
    def load_from_full_engram(self, full: MultiHeadEngramTable) -> None:
        """Shard an existing single-rank ``MultiHeadEngramTable`` onto this rank's whole subtables."""
        if full.config.vocab_size != self.config.vocab_size:
            raise ValueError("vocab_size mismatch")
        if full.config.rows_per_head != self.config.rows_per_head:
            raise ValueError("rows_per_head mismatch")
        if full.config.num_heads != self.config.num_heads or full.config.head_dim != self.config.head_dim:
            raise ValueError("head geometry mismatch")

        dev = self.canon_lut.device
        self.canon_lut.copy_(full.canon_lut.to(dev))
        self.canon_lut_i64.copy_(self.canon_lut.to(torch.int64))

        if self.unigram is not None:
            self.unigram.weight_i8.copy_(full.unigram.weight_i8.to(dev))
            self.unigram.row_scale.copy_(full.unigram.row_scale.to(dev))
            self.unigram.ema_sq.copy_(full.unigram.ema_sq.to(dev))
            self.unigram.row_steps.copy_(full.unigram.row_steps.to(dev))
            self.unigram.global_step.copy_(full.unigram.global_step.to(dev))

        slot_lo, slot_hi = self._rank_head_ranges[self.rank]
        self._ng_weight_i8.copy_(full._ng_weight_i8[slot_lo:slot_hi].to(dev))
        self._ng_row_scale.copy_(full._ng_row_scale[slot_lo:slot_hi].to(dev))
        self._ng_ema_sq.copy_(full._ng_ema_sq[slot_lo:slot_hi].to(dev))
        self._ng_row_steps.copy_(full._ng_row_steps[slot_lo:slot_hi].to(dev))
        self._ng_global_step.copy_(full._ng_global_step.to(dev))

        for name in self.local_order_names:
            src_bloom = full.bloom_filters[name]
            dst_bloom = self.bloom_filters[name]
            if type(src_bloom) is type(dst_bloom):
                dst_bloom.load_state_dict({k: v.to(dev) for k, v in src_bloom.state_dict().items()})
            else:
                # Supports Static1BitBloomAdmissionFilter drop-in seamlessly!
                self.bloom_filters[name] = copy.deepcopy(src_bloom).to(dev)

        self._bind_ngram_views()
        self.use_int4_ste = full.use_int4_ste
        self.zero_sparse_grad()

    @torch.no_grad()
    def gather_to_full_engram(
        self, *, target_device: Optional[torch.device] = None
    ) -> MultiHeadEngramTable:
        """Collectively reassemble a bit-identical single-rank ``MultiHeadEngramTable`` (P1-3).

        Every rank MUST call this method when ``world_size > 1``. Returns a complete
        ``MultiHeadEngramTable`` suitable for canonical M3 checkpoint saving or INT4 export.
        """
        dev = self.canon_lut.device
        out_dev = dev if target_device is None else target_device
        full = MultiHeadEngramTable(
            copy.deepcopy(self.config),
            canon_lut=self.canon_lut.detach().cpu().clone(),
        ).to(out_dev)
        full.use_int4_ste = bool(self.use_int4_ste)

        # 1. Unigram (owned in full by Rank 0 -> broadcast to all ranks).
        if self.world_size <= 1:
            assert self.unigram is not None
            full.unigram.weight_i8.copy_(self.unigram.weight_i8.to(out_dev))
            full.unigram.row_scale.copy_(self.unigram.row_scale.to(out_dev))
            full.unigram.ema_sq.copy_(self.unigram.ema_sq.to(out_dev))
            full.unigram.row_steps.copy_(self.unigram.row_steps.to(out_dev))
            full.unigram.global_step.copy_(self.unigram.global_step.to(out_dev))
            full._ng_weight_i8.copy_(self._ng_weight_i8.to(out_dev))
            full._ng_row_scale.copy_(self._ng_row_scale.to(out_dev))
            full._ng_ema_sq.copy_(self._ng_ema_sq.to(out_dev))
            full._ng_row_steps.copy_(self._ng_row_steps.to(out_dev))
            full._ng_global_step.copy_(self._ng_global_step.to(out_dev))
            for name in self.ORDER_NAMES:
                full.bloom_filters[name] = copy.deepcopy(self.bloom_filters[name]).to(out_dev)
            full._bind_ngram_views()
            full.zero_sparse_grad()
            return full

        u_w = (
            self.unigram.weight_i8.contiguous()
            if self.unigram is not None
            else torch.empty((self.config.vocab_size, self.config.order_dim), dtype=torch.int8, device=dev)
        )
        u_s = (
            self.unigram.row_scale.contiguous()
            if self.unigram is not None
            else torch.empty((self.config.vocab_size,), dtype=torch.float32, device=dev)
        )
        u_e = (
            self.unigram.ema_sq.contiguous()
            if self.unigram is not None
            else torch.empty((self.config.vocab_size,), dtype=torch.float32, device=dev)
        )
        u_st = (
            self.unigram.row_steps.contiguous()
            if self.unigram is not None
            else torch.empty((self.config.vocab_size,), dtype=torch.int32, device=dev)
        )
        u_gs = (
            self.unigram.global_step.contiguous()
            if self.unigram is not None
            else torch.empty((), dtype=torch.int64, device=dev)
        )
        dist.broadcast(u_w, src=0, group=self.process_group)
        dist.broadcast(u_s, src=0, group=self.process_group)
        dist.broadcast(u_e, src=0, group=self.process_group)
        dist.broadcast(u_st, src=0, group=self.process_group)
        dist.broadcast(u_gs, src=0, group=self.process_group)
        full.unigram.weight_i8.copy_(u_w.to(out_dev))
        full.unigram.row_scale.copy_(u_s.to(out_dev))
        full.unigram.ema_sq.copy_(u_e.to(out_dev))
        full.unigram.row_steps.copy_(u_st.to(out_dev))
        full.unigram.global_step.copy_(u_gs.to(out_dev))

        # 2. Gather n-gram shards from every rank via per-rank broadcast (handles non-uniform 6 vs 10 heads!).
        for r, (lo, hi) in enumerate(self._rank_head_ranges):
            n_h = hi - lo
            if r == self.rank:
                bw = self._ng_weight_i8.contiguous()
                bs = self._ng_row_scale.contiguous()
                be = self._ng_ema_sq.contiguous()
                bst = self._ng_row_steps.contiguous()
            else:
                bw = torch.empty((n_h, self.config.rows_per_head, self.config.head_dim), dtype=torch.int8, device=dev)
                bs = torch.empty((n_h, self.config.rows_per_head), dtype=torch.float32, device=dev)
                be = torch.empty((n_h, self.config.rows_per_head), dtype=torch.float32, device=dev)
                bst = torch.empty((n_h, self.config.rows_per_head), dtype=torch.int32, device=dev)
            dist.broadcast(bw, src=r, group=self.process_group)
            dist.broadcast(bs, src=r, group=self.process_group)
            dist.broadcast(be, src=r, group=self.process_group)
            dist.broadcast(bst, src=r, group=self.process_group)
            full._ng_weight_i8[lo:hi].copy_(bw.to(out_dev))
            full._ng_row_scale[lo:hi].copy_(bs.to(out_dev))
            full._ng_ema_sq[lo:hi].copy_(be.to(out_dev))
            full._ng_row_steps[lo:hi].copy_(bst.to(out_dev))
        full._ng_global_step.copy_(self._ng_global_step.to(out_dev))

        # 3. Gather authoritative Bloom filter for each of the 4 orders from its lowest owning rank.
        for o_idx, name in enumerate(self.ORDER_NAMES):
            first_head_of_order = o_idx * self.config.num_heads
            owner_r = next(
                r for r, (lo, hi) in enumerate(self._rank_head_ranges) if lo <= first_head_of_order < hi
            )
            obj_box = [copy.deepcopy(self.bloom_filters[name]).cpu() if self.rank == owner_r else None]
            dist.broadcast_object_list(obj_box, src=owner_r, group=self.process_group)
            full.bloom_filters[name] = obj_box[0].to(out_dev)  # type: ignore[union-attr]

        full._bind_ngram_views()
        full.zero_sparse_grad()
        return full

    @classmethod
    def from_full_engram(
        cls,
        full: MultiHeadEngramTable,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        process_group: Optional[object] = None,
        average_grad: bool = True,
        create_dedicated_group: bool = True,
    ) -> "HeadParallelArmF3Engram":
        inst = cls(
            full.config,
            rank=rank,
            world_size=world_size,
            process_group=process_group,
            canon_lut=full.canon_lut.detach().clone(),
            average_grad=average_grad,
            create_dedicated_group=create_dedicated_group,
        ).to(full.canon_lut.device)
        inst.load_from_full_engram(full)
        return inst

    def _gather_tokens_all_ranks(
        self,
        token_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        *,
        validate_bounds: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Static-shape 2-byte token_ids all_gather across ranks (32.77 KB @ B=8, S=2048).

        P0-8 Fix: validates raw ``token_ids`` bounds and masks inactive positions to 0
        BEFORE packing to ``uint16`` so out-of-range/negative IDs can never silently wrap!
        """
        if validate_bounds:
            raw_i64 = token_ids.to(torch.int64)
            if valid_mask is not None:
                active = raw_i64[valid_mask]
            else:
                active = raw_i64.reshape(-1)
            if active.numel() > 0:
                min_v = int(active.min().item())
                max_v = int(active.max().item())
                if min_v < 0 or max_v >= self.config.vocab_size:
                    raise ValueError(
                        f"token_ids out of range [0, {self.config.vocab_size}): min={min_v}, max={max_v}"
                    )

        if self.world_size <= 1:
            return token_ids, valid_mask

        dev = token_ids.device
        safe_tok = (
            torch.where(valid_mask, token_ids, torch.zeros_like(token_ids))
            if valid_mask is not None
            else token_ids
        )
        # Pack into uint8 byte-view of uint16 (exact 2 bytes/token AND 100% gloo+nccl safe!).
        if self.config.vocab_size <= 65_536:
            send_tok = safe_tok.to(torch.uint16).contiguous().view(torch.uint8)
            gathered_tok = [torch.empty_like(send_tok) for _ in range(self.world_size)]
            dist.all_gather(gathered_tok, send_tok, group=self.process_group)
            all_tokens = torch.cat(
                [t.view(torch.uint16).to(torch.int64) for t in gathered_tok], dim=0
            )
        else:
            send_tok = safe_tok.to(torch.int64).contiguous()
            gathered_tok = [torch.empty_like(send_tok) for _ in range(self.world_size)]
            dist.all_gather(gathered_tok, send_tok, group=self.process_group)
            all_tokens = torch.cat(gathered_tok, dim=0)

        all_valid: Optional[torch.Tensor] = None
        if valid_mask is not None:
            send_vm = valid_mask.to(device=dev, dtype=torch.uint8).contiguous()
            gathered_vm = [torch.empty_like(send_vm) for _ in range(self.world_size)]
            dist.all_gather(gathered_vm, send_vm, group=self.process_group)
            all_valid = torch.cat(gathered_vm, dim=0).to(torch.bool)

        return all_tokens, all_valid

    def _extract_local_order_keys(
        self,
        canon_ids: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor] = None,
        *,
        segment_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len = canon_ids.shape
        device = canon_ids.device
        v0 = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
            if valid_token_mask is None
            else valid_token_mask
        )

        def shifted(offset: int) -> Tuple[torch.Tensor, torch.Tensor]:
            out = torch.zeros_like(canon_ids)
            valid = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
            if seq_len > offset:
                out[:, offset:] = canon_ids[:, :-offset]
                v_pair = v0[:, :-offset] & v0[:, offset:]
                if segment_ids is not None:
                    v_pair = v_pair & (segment_ids[:, :-offset] == segment_ids[:, offset:])
                valid[:, offset:] = v_pair
            return out, valid

        t0 = canon_ids
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        needed = set(self.local_order_names)
        t1 = v1 = t2 = v2 = t3 = v3 = None
        if "bigram" in needed or "trigram" in needed:
            t1, v1 = shifted(1)
        if "skip_bigram_1" in needed or "trigram" in needed:
            t2, v2 = shifted(2)
        if "skip_bigram_2" in needed:
            t3, v3 = shifted(3)

        if "bigram" in needed:
            out["bigram"] = (hash_ngram_keys((t1, t0), self.ORDER_SALTS[0]), v1)  # type: ignore[arg-type]
        if "skip_bigram_1" in needed:
            out["skip_bigram_1"] = (hash_ngram_keys((t2, t0), self.ORDER_SALTS[1]), v2)  # type: ignore[arg-type]
        if "skip_bigram_2" in needed:
            out["skip_bigram_2"] = (hash_ngram_keys((t3, t0), self.ORDER_SALTS[2]), v3)  # type: ignore[arg-type]
        if "trigram" in needed:
            out["trigram"] = (hash_ngram_keys((t2, t1, t0), self.ORDER_SALTS[3]), v1 & v2)  # type: ignore[arg-type,operator]
        return out

    @_dynamo_disable
    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_bloom: Optional[bool] = None,
        out_dtype: torch.dtype = torch.float32,
        return_raw: bool = False,
        validate_bounds: bool = True,
        eod_token_id: Optional[int] = None,
        lat_slot_token_id: Optional[int] = None,
        lat_slot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Head-parallel forward with static-shape ``dist.all_to_all_single`` (2.62 MB @ B=8, S=2048)."""
        if token_ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")
        if update_bloom is None:
            update_bloom = self.training

        eff_lat_mask: Optional[torch.Tensor] = None
        if lat_slot_mask is not None:
            eff_lat_mask = lat_slot_mask.to(device=token_ids.device, dtype=torch.bool)
        if lat_slot_token_id is not None:
            tok_lat = token_ids == int(lat_slot_token_id)
            eff_lat_mask = tok_lat if eff_lat_mask is None else (eff_lat_mask | tok_lat)

        eff_valid = valid_mask
        if eff_lat_mask is not None:
            not_lat = ~eff_lat_mask
            eff_valid = not_lat if eff_valid is None else (eff_valid & not_lat)

        bsz, seq_len = token_ids.shape
        all_tokens, all_valid = self._gather_tokens_all_ranks(
            token_ids, eff_valid, validate_bounds=validate_bounds
        )
        all_lat_mask: Optional[torch.Tensor] = None
        if eff_lat_mask is not None:
            if self.world_size > 1:
                send_lm = eff_lat_mask.to(device=token_ids.device, dtype=torch.uint8).contiguous()
                gathered_lm = [torch.empty_like(send_lm) for _ in range(self.world_size)]
                dist.all_gather(gathered_lm, send_lm, group=self.process_group)
                all_lat_mask = torch.cat(gathered_lm, dim=0).to(torch.bool)
            else:
                all_lat_mask = eff_lat_mask

        segment_ids = MultiHeadEngramTable._build_ngram_segment_ids(
            all_tokens, eod_token_id=eod_token_id, lat_slot_mask=all_lat_mask
        )

        canon_ids = canonicalize_token_ids(
            all_tokens,
            self.canon_lut_i64,
            valid_mask=all_valid,
            validate_bounds=validate_bounds,
        )

        # 1. Local owned n-gram heads
        order_keys = self._extract_local_order_keys(
            canon_ids, valid_token_mask=all_valid, segment_ids=segment_ids
        )
        keys_list: List[torch.Tensor] = []
        admitted_list: List[torch.Tensor] = []
        for name in self.local_order_names:
            keys, valid_order_mask = order_keys[name]
            bloom = self.bloom_filters[name]
            if update_bloom:
                admitted_mask = bloom.observe(keys, valid_mask=valid_order_mask, record_for_ddp=False)
            else:
                admitted_mask = bloom.is_admitted(keys) & valid_order_mask
            keys_list.append(keys)
            admitted_list.append(admitted_mask)

        stacked_order_keys = torch.stack(keys_list, dim=0)  # [num_local_orders, W*B, S]
        stacked_order_admitted = torch.stack(admitted_list, dim=0)

        head_keys = stacked_order_keys[self._ng_head_to_order_pos]  # [num_local_heads, W*B, S]
        head_admitted = stacked_order_admitted[self._ng_head_to_order_pos]

        mixed = _splitmix64_mix(head_keys ^ self._ng_seeds_1d.unsqueeze(-1).unsqueeze(-1))
        r_head = self.config.rows_per_head
        if (r_head & (r_head - 1)) == 0:
            buckets = mixed & (r_head - 1)
        else:
            buckets = (mixed & _MASK63) % r_head
        composite_ids = buckets + self._ng_offsets_1d.unsqueeze(-1).unsqueeze(-1)

        ng_local = _FusedLocalNgramLookupFn.apply(
            self._ng_grad_anchor,
            composite_ids,
            head_admitted,
            self,
            self.use_int4_ste,
            out_dtype,
        )

        # 2. Rank 0 prepends the complete unsplit 32d unigram table!
        # P0-1 workaround: call _Int8MasterSubtable with out_dtype=torch.float32 and cast
        # to out_dtype immediately after so stock _SparseInt8TableLookupFn never returns BF16
        # grad for its FP32 _grad_anchor!
        if self.unigram is not None:
            u_local = self.unigram(
                canon_ids,
                active_mask=all_valid,
                use_int4_ste=self.use_int4_ste,
                out_dtype=torch.float32,
            ).to(out_dtype)
            local_cat = torch.cat((u_local, ng_local), dim=-1)
        else:
            local_cat = ng_local

        # Pack [W, B, S, local_shard_dim] and run ONE static-shape all_to_all_single!
        local_packed = local_cat.view(self.world_size, bsz, seq_len, self.local_shard_dim)
        gathered_shards = _HeadParallelAllToAllFn.apply(
            local_packed,
            self.world_size,
            self.process_group,
            self.average_grad,
        )  # [W, B, S, local_shard_dim]

        # Whole-subtable contiguous partition -> single zero-reorder reshape into canonical [B, S, 160]!
        e_raw = gathered_shards.permute(1, 2, 0, 3).reshape(bsz, seq_len, self.total_dim)

        if return_raw:
            return e_raw
        return damped_rms_norm(e_raw, c=self.config.damped_rms_c)

    def zero_sparse_grad(self) -> None:
        self._pending_ng_ids.clear()
        self._pending_ng_grads.clear()
        if self.unigram is not None:
            self.unigram.zero_sparse_grad()
        for sub in self._ng_subtables:
            sub.zero_sparse_grad()

    def get_local_coalesced_grads(
        self, *, use_kahan: bool = True
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """Return ``((u_ids, u_grads), (ng_ids, ng_grads))`` for owned subtables (zero DDP sync)."""
        dev = self._ng_weight_i8.device
        reduce_fn = kahan_fp32_segment_reduce if use_kahan else deterministic_segment_reduce

        if self.unigram is not None and self.unigram._pending_ids:
            u_cat_ids = torch.cat(self.unigram._pending_ids, dim=0)
            u_cat_grads = torch.cat(self.unigram._pending_grads, dim=0)
            u_res = reduce_fn(u_cat_ids, u_cat_grads)
        else:
            u_res = (
                torch.empty(0, dtype=torch.int64, device=dev),
                torch.empty((0, self.local_unigram_dim), dtype=torch.float32, device=dev),
            )

        if self._pending_ng_ids:
            ng_cat_ids = torch.cat(self._pending_ng_ids, dim=0)
            ng_cat_grads = torch.cat(self._pending_ng_grads, dim=0)
            ng_res = reduce_fn(ng_cat_ids, ng_cat_grads)
        else:
            ng_res = (
                torch.empty(0, dtype=torch.int64, device=dev),
                torch.empty((0, self.config.head_dim), dtype=torch.float32, device=dev),
            )
        return u_res, ng_res

    @torch.no_grad()
    def _step_unigram_local(
        self,
        *,
        lr: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        grad_clip_norm: Optional[float],
        stochastic_rounding: bool,
        use_kahan: bool,
    ) -> int:
        """100% local unigram EMA-RMSProp step honoring ``use_kahan`` (P1-4 fix)."""
        assert self.unigram is not None
        sub = self.unigram
        sub.global_step.add_(1)
        if not sub._pending_ids:
            return 0
        cat_ids = torch.cat(sub._pending_ids, dim=0)
        cat_grads = torch.cat(sub._pending_grads, dim=0)
        sub.zero_sparse_grad()

        reduce_fn = kahan_fp32_segment_reduce if use_kahan else deterministic_segment_reduce
        uniq_ids, grads = reduce_fn(cat_ids, cat_grads)
        if uniq_ids.numel() == 0:
            return 0

        g_sq_mean = grads.pow(2).mean(dim=-1)
        nz_mask = g_sq_mean > 0.0

        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            row_norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            clip_coef = torch.clamp(grad_clip_norm / row_norms, max=1.0)
            grads = grads * clip_coef
            g_sq_mean = grads.pow(2).mean(dim=-1)

        old_w_i8 = sub.weight_i8[uniq_ids]
        old_scale = sub.row_scale[uniq_ids].float()
        w_cur = old_w_i8.float() * old_scale.unsqueeze(-1)

        ema_prev = sub.ema_sq[uniq_ids].float()
        old_steps = sub.row_steps[uniq_ids]
        steps_i64 = old_steps.to(torch.int64) + 1
        ema_new = beta2 * ema_prev + (1.0 - beta2) * g_sq_mean
        bias_corr = 1.0 - torch.pow(float(beta2), steps_i64.float().clamp(max=100_000.0))
        rms = torch.sqrt((ema_new / bias_corr.clamp(min=1e-12)).clamp(min=0.0)) + eps

        if weight_decay > 0.0:
            w_cur = w_cur * (1.0 - lr * weight_decay)
        w_new = w_cur - lr * (grads / rms.unsqueeze(-1))

        max_abs = w_new.abs().amax(dim=-1)
        new_scale = torch.clamp(max_abs / 127.0, min=sub.min_row_scale)
        u = w_new / new_scale.unsqueeze(-1)

        if stochastic_rounding:
            u_floor = torch.floor(u)
            frac = u - u_floor
            rand_u = _stateless_uniform_01(sub.global_step, sub.subtable_id, uniq_ids, sub.dim)
            q_f = u_floor + (rand_u < frac).to(torch.float32)
        else:
            q_f = torch.round(u)

        q_i8 = torch.clamp(q_f, -127.0, 127.0).to(torch.int8)
        new_steps = steps_i64.clamp(max=2**31 - 1).to(torch.int32)

        sub.weight_i8[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q_i8, old_w_i8)
        sub.row_scale[uniq_ids] = torch.where(nz_mask, new_scale.to(torch.float32), old_scale)
        sub.ema_sq[uniq_ids] = torch.where(nz_mask, ema_new.to(torch.float32), ema_prev)
        sub.row_steps[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)
        return int(uniq_ids.numel())

    @torch.no_grad()
    def step_ema_rmsprop(
        self,
        lr: float = 1e-2,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_clip_norm: Optional[float] = 1.0,
        stochastic_rounding: bool = True,
        use_kahan: bool = True,
    ) -> Dict[str, int]:
        """100% local EMA RMSProp + counter-based SR step (ZERO ``ddp_sync_sparse_grads``!)."""
        updated: Dict[str, int] = {}

        # 1. Rank 0 steps the complete unsplit 32d unigram table locally!
        if self.unigram is not None:
            updated["unigram"] = self._step_unigram_local(
                lr=lr,
                beta2=beta2,
                eps=eps,
                weight_decay=weight_decay,
                grad_clip_norm=grad_clip_norm,
                stochastic_rounding=stochastic_rounding,
                use_kahan=use_kahan,
            )

        # 2. Owned n-gram heads step (100% local, zero DtoH global_step copies, honors use_kahan!).
        self._ng_global_step.add_(1)
        r_head = self.config.rows_per_head
        head_dim = self.config.head_dim
        num_local_slots = len(self._ng_subtables)
        dev = self._ng_weight_i8.device

        id_parts = list(self._pending_ng_ids)
        grad_parts = list(self._pending_ng_grads)
        self._pending_ng_ids.clear()
        self._pending_ng_grads.clear()

        reduce_fn = kahan_fp32_segment_reduce if use_kahan else deterministic_segment_reduce
        if id_parts:
            cat_ids = torch.cat(id_parts, dim=0)
            cat_grads = torch.cat(grad_parts, dim=0)
            uniq_ids, grads = reduce_fn(cat_ids, cat_grads)
        else:
            uniq_ids = torch.empty(0, dtype=torch.int64, device=dev)
            grads = torch.empty((0, head_dim), dtype=torch.float32, device=dev)

        if uniq_ids.numel() == 0:
            for name in self._ng_subtable_names:
                updated[name] = 0
            return updated

        g_sq_mean = grads.pow(2).mean(dim=-1)
        nz_mask = g_sq_mean > 0.0

        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            row_norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            clip_coef = torch.clamp(grad_clip_norm / row_norms, max=1.0)
            grads = grads * clip_coef
            g_sq_mean = grads.pow(2).mean(dim=-1)

        total_rows = num_local_slots * r_head
        w_flat = self._ng_weight_i8.view(total_rows, head_dim)
        s_flat = self._ng_row_scale.view(total_rows)
        e_flat = self._ng_ema_sq.view(total_rows)
        st_flat = self._ng_row_steps.view(total_rows)

        old_w_i8 = w_flat[uniq_ids]
        old_scale = s_flat[uniq_ids].float()
        w_cur = old_w_i8.float() * old_scale.unsqueeze(-1)

        ema_prev = e_flat[uniq_ids].float()
        old_steps = st_flat[uniq_ids]
        steps_i64 = old_steps.to(torch.int64) + 1
        ema_new = beta2 * ema_prev + (1.0 - beta2) * g_sq_mean
        bias_corr = 1.0 - torch.pow(float(beta2), steps_i64.float().clamp(max=100_000.0))
        rms = torch.sqrt((ema_new / bias_corr.clamp(min=1e-12)).clamp(min=0.0)) + eps

        if weight_decay > 0.0:
            w_cur = w_cur * (1.0 - lr * weight_decay)
        w_new = w_cur - lr * (grads / rms.unsqueeze(-1))

        max_abs = w_new.abs().amax(dim=-1)
        min_scale = self._ng_subtables[0].min_row_scale
        new_scale = torch.clamp(max_abs / 127.0, min=min_scale)
        u = w_new / new_scale.unsqueeze(-1)

        local_slot_ids = torch.div(uniq_ids, r_head, rounding_mode="floor")
        if stochastic_rounding:
            local_row_ids = uniq_ids - local_slot_ids * r_head
            global_sub_ids = self._ng_global_sub_ids[local_slot_ids]
            u_floor = torch.floor(u)
            frac = u - u_floor
            rand_u = _stateless_uniform_01(
                self._ng_global_step, global_sub_ids, local_row_ids, head_dim
            )
            q_f = u_floor + (rand_u < frac).to(torch.float32)
        else:
            q_f = torch.round(u)

        q_i8 = torch.clamp(q_f, -127.0, 127.0).to(torch.int8)
        new_steps = steps_i64.clamp(max=2**31 - 1).to(torch.int32)

        w_flat[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q_i8, old_w_i8)
        s_flat[uniq_ids] = torch.where(nz_mask, new_scale.to(torch.float32), old_scale)
        e_flat[uniq_ids] = torch.where(nz_mask, ema_new.to(torch.float32), ema_prev)
        st_flat[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)

        slot_counts = torch.bincount(local_slot_ids, minlength=num_local_slots).tolist()
        for name, cnt in zip(self._ng_subtable_names, slot_counts):
            updated[name] = int(cnt)
        return updated
