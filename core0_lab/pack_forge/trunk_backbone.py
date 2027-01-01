# SPDX-License-Identifier: Apache-2.0
"""Minimal 2+4+2 Looped Trunk Backbone Skeleton (L0-Proxy & Core0-500M).

Hardened against all dual-audit findings:
  - AMP-safe RMSNorm (computes weight scale in FP32, casts once to x.dtype ->
    zero dtype-promotion crashes in GQA under torch.amp.autocast(bfloat16)).
  - FP32-pinned RotaryEmbedding.inv_freq across .to(dtype=bfloat16).
  - Native GQA via F.scaled_dot_product_attention(..., enable_gqa=True)
    eliminating 4x KV repeat_interleave copies.
  - Complete gradient checkpointing covering Prelude (when trainable/grad-active),
    loop_gate injection, Core blocks, Coda blocks, AND chunked factorized CE!
  - True O(chunk_size * V) autograd memory in ``chunked_factorized_ce_loss``
    via per-chunk ``grad_checkpoint(..., use_reentrant=False)`` and device-side
    denominator (zero GPU-CPU sync stalls).
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from core0_lab.fusion_primitives.bus_tokens import TOK_EOS, TOK_LAT_SLOT
from .rezero_moe_sidecar import Core0BusABI, DualHookMoESidecar, RoutingDecision

# Canonical Phase-2 Bus ABI v1 once-per-token lifecycle tap names (Carbon Audit 15 Claim 4)
LIFECYCLE_TAP_NAMES: Tuple[str, ...] = (
    "tap0_post_prelude",
    "tap1_r0_mid_core",
    "tap2_final_core_exit",
    "tap3_late_coda",
)
LIFECYCLE_TO_LEGACY_SOCKET: Dict[str, str] = {
    "tap0_post_prelude": "core_l2",
    "tap1_r0_mid_core": "core_l3",
    "tap2_final_core_exit": "core_l4",
    "tap3_late_coda": "coda_final",
}


def build_eod_doc_ids(token_ids: torch.Tensor, eod_token_id: int = TOK_EOS) -> torch.Tensor:
    """Compute monotonically non-decreasing per-token document IDs ``[B, S]``.

    Document ID increments strictly AFTER each ``eod_token_id`` so tokens in
    document ``d + 1`` can NEVER attend to document ``d`` (or its trailing ``<eod>``).
    """
    if token_ids.ndim != 2:
        raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")
    bsz, seq_len = token_ids.shape
    if seq_len <= 1:
        return torch.zeros((bsz, seq_len), dtype=torch.int64, device=token_ids.device)
    is_eod = token_ids == int(eod_token_id)
    inc = torch.zeros((bsz, seq_len), dtype=torch.int64, device=token_ids.device)
    inc[:, 1:] = is_eod[:, :-1].to(torch.int64)
    return inc.cumsum(dim=1)


def build_eod_causal_attn_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build boolean causal block-diagonal attention mask ``[B, 1, S, S]``.

    True iff ``k <= q`` AND ``doc_ids[b, k] == doc_ids[b, q]``.
    Diagonal ``k == q`` is always True (guaranteed NaN-free softmax on every token).
    """
    if doc_ids.ndim != 2:
        raise ValueError(f"Expected 2D doc_ids [B, S], got {tuple(doc_ids.shape)}")
    _, seq_len = doc_ids.shape
    device = doc_ids.device
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, S, S]
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # [B, 1, S, S]


EOD_FLEX_MIN_SEQ_LEN: int = 128
EOD_ATTN_BACKENDS: Tuple[str, ...] = ("auto", "flex", "dense")

_FLEX_FALLBACK_WARNED: bool = False
_FLEX_RUNTIME_DISABLED: bool = False
_COMPILED_FLEX_ATTN: Optional[Any] = None


def _warn_flex_fallback_once(reason: str) -> None:
    global _FLEX_FALLBACK_WARNED
    if not _FLEX_FALLBACK_WARNED:
        _FLEX_FALLBACK_WARNED = True
        warnings.warn(
            f"EOD FlexAttention unavailable/incompatible ({reason}); "
            "falling back cleanly to dense boolean SDPA mask.",
            RuntimeWarning,
            stacklevel=3,
        )


def is_flex_attention_available() -> bool:
    """Return True iff PyTorch ``flex_attention`` + ``create_block_mask`` with ``enable_gqa`` exist."""
    try:
        from torch.nn.attention.flex_attention import (  # type: ignore[import-not-found]
            BlockMask,
            create_block_mask,
            flex_attention,
        )
    except Exception:
        return False
    if BlockMask is None or create_block_mask is None or flex_attention is None:
        return False
    try:
        sig = inspect.signature(flex_attention)
        return "enable_gqa" in sig.parameters and "block_mask" in sig.parameters
    except Exception:
        return False


def _is_power_of_two_head_dim(head_dim: Optional[int]) -> bool:
    if head_dim is None:
        return True
    hd = int(head_dim)
    return hd >= 16 and (hd & (hd - 1)) == 0


def resolve_eod_attn_backend(
    backend: str = "auto",
    *,
    device: torch.device,
    seq_len: int,
    head_dim: Optional[int] = None,
) -> str:
    """Resolve ``eod_attn_backend`` (``auto | flex | dense``) to ``'flex'`` or ``'dense'``.

    - ``dense``: always returns ``'dense'``.
    - ``auto``: selects ``'flex'`` on GPU (``device.type == 'cuda'``) when
      ``seq_len >= EOD_FLEX_MIN_SEQ_LEN``, ``flex_attention`` is available,
      ``head_dim`` is a supported power of 2 (>= 16), and no fatal runtime
      fallback has occurred; otherwise returns ``'dense'``.
    - ``flex``: selects ``'flex'`` when ``flex_attention`` is available; if
      unavailable, warns once and falls back cleanly to ``'dense'``.
    """
    mode = str(backend)
    if mode not in EOD_ATTN_BACKENDS:
        raise ValueError(
            f"eod_attn_backend must be one of {EOD_ATTN_BACKENDS}, got {backend!r}"
        )
    if mode == "dense":
        return "dense"
    if mode == "auto":
        if (
            device.type == "cuda"
            and int(seq_len) >= EOD_FLEX_MIN_SEQ_LEN
            and not _FLEX_RUNTIME_DISABLED
            and _is_power_of_two_head_dim(head_dim)
            and is_flex_attention_available()
        ):
            return "flex"
        return "dense"
    # Explicit mode == "flex"
    if not is_flex_attention_available():
        _warn_flex_fallback_once("torch.nn.attention.flex_attention is not available")
        return "dense"
    if not _is_power_of_two_head_dim(head_dim):
        _warn_flex_fallback_once(f"head_dim={head_dim} is not a power of 2 >= 16")
        return "dense"
    return "flex"


class _EodFlexMask:
    """Lightweight container holding an O(S) sparse FlexAttention ``BlockMask``.

    Avoids materializing a dense ``[B, 1, S, S]`` boolean tensor on the fast path;
    only materializes lazily via ``to_dense()`` if a runtime fallback is triggered.
    """

    __slots__ = ("block_mask", "doc_ids", "_dense_cache")

    def __init__(self, block_mask: Any, doc_ids: torch.Tensor) -> None:
        self.block_mask = block_mask
        self.doc_ids = doc_ids
        self._dense_cache: Optional[torch.Tensor] = None

    def to_dense(self) -> torch.Tensor:
        if self._dense_cache is None:
            self._dense_cache = build_eod_causal_attn_mask(self.doc_ids)
        return self._dense_cache


def build_eod_flex_block_mask(doc_ids: torch.Tensor) -> Any:
    """Build an O(S) sparse FlexAttention ``BlockMask`` for causal EOD document isolation.

    True iff ``doc_ids[b, q_idx] == doc_ids[b, kv_idx]`` AND ``q_idx >= kv_idx``.
    Never materializes a dense ``[B, H, S, S]`` attention mask.
    """
    if doc_ids.ndim != 2:
        raise ValueError(f"Expected 2D doc_ids [B, S], got {tuple(doc_ids.shape)}")
    from torch.nn.attention.flex_attention import create_block_mask

    bsz, seq_len = doc_ids.shape
    doc_ids_contig = doc_ids.contiguous()

    def _eod_causal_mask_mod(b, h, q_idx, kv_idx):
        return (doc_ids_contig[b, q_idx] == doc_ids_contig[b, kv_idx]) & (q_idx >= kv_idx)

    return create_block_mask(
        _eod_causal_mask_mod,
        B=bsz,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=doc_ids_contig.device,
        _compile=False,
    )


def build_eod_attention_mask(
    doc_ids: torch.Tensor,
    *,
    backend: str = "auto",
    head_dim: Optional[int] = None,
) -> Tuple[Any, str]:
    """Build either an O(S) FlexAttention ``_EodFlexMask`` or dense ``[B, 1, S, S]`` mask.

    Returns ``(attn_mask_obj, resolved_backend)`` where ``resolved_backend`` is
    ``'flex'`` or ``'dense'``. Any FlexAttention construction error falls back
    gracefully to dense boolean masking with a clear one-time warning.
    """
    resolved = resolve_eod_attn_backend(
        backend,
        device=doc_ids.device,
        seq_len=int(doc_ids.shape[1]),
        head_dim=head_dim,
    )
    if resolved == "flex":
        try:
            block_mask = build_eod_flex_block_mask(doc_ids)
            return _EodFlexMask(block_mask=block_mask, doc_ids=doc_ids), "flex"
        except Exception as exc:
            _warn_flex_fallback_once(f"create_block_mask failed: {type(exc).__name__}: {exc}")
    return build_eod_causal_attn_mask(doc_ids), "dense"


def _is_flex_block_mask_obj(attn_mask: Any) -> bool:
    if isinstance(attn_mask, _EodFlexMask):
        return True
    try:
        from torch.nn.attention.flex_attention import BlockMask

        return isinstance(attn_mask, BlockMask)
    except Exception:
        return False


def _get_flex_attention_callable(device: torch.device) -> Any:
    """Return compiled ``flex_attention`` on GPU eager calls, or direct ``flex_attention`` inside compile/CPU."""
    global _COMPILED_FLEX_ATTN
    from torch.nn.attention.flex_attention import flex_attention

    # Inside an outer torch.compile region or on CPU (e.g. unit tests), call directly.
    is_compiling = bool(getattr(torch.compiler, "is_compiling", lambda: False)())
    if is_compiling or device.type != "cuda":
        return flex_attention
    if _COMPILED_FLEX_ATTN is None:
        _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTN


def _gqa_attention_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: Optional[Any],
    enable_gqa: bool,
) -> torch.Tensor:
    """Dispatch GQA attention to causal SDPA, O(S) FlexAttention BlockMask, or dense masked SDPA."""
    k_cast = k.to(q.dtype)
    v_cast = v.to(q.dtype)
    if attn_mask is None:
        return F.scaled_dot_product_attention(
            q,
            k_cast,
            v_cast,
            is_causal=True,
            enable_gqa=enable_gqa,
        )
    if _is_flex_block_mask_obj(attn_mask):
        block_mask = attn_mask.block_mask if isinstance(attn_mask, _EodFlexMask) else attn_mask
        try:
            flex_fn = _get_flex_attention_callable(q.device)
            return flex_fn(
                q,
                k_cast,
                v_cast,
                block_mask=block_mask,
                enable_gqa=enable_gqa,
            )
        except Exception as exc:
            global _FLEX_RUNTIME_DISABLED
            if q.device.type == "cuda":
                _FLEX_RUNTIME_DISABLED = True
            _warn_flex_fallback_once(f"flex_attention execution failed: {type(exc).__name__}: {exc}")
            if isinstance(attn_mask, _EodFlexMask):
                dense_mask = attn_mask.to_dense()
                return F.scaled_dot_product_attention(
                    q,
                    k_cast,
                    v_cast,
                    attn_mask=dense_mask,
                    is_causal=False,
                    enable_gqa=enable_gqa,
                )
            raise
    return F.scaled_dot_product_attention(
        q,
        k_cast,
        v_cast,
        attn_mask=attn_mask,
        is_causal=False,
        enable_gqa=enable_gqa,
    )


def _committed_kv_gqa_attention(
    q: torch.Tensor,
    k_curr: torch.Tensor,
    v_curr: torch.Tensor,
    k_committed: torch.Tensor,
    v_committed: torch.Tensor,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    q_chunk_size: int = 256,
) -> torch.Tensor:
    """Exact tiled GQA attention using committed KV for ``s < t`` and live KV for ``s == t``.

    Guarantees:
      - Zero KV ``repeat_interleave`` copies (uses GQA group reshape ``[B, H_kv, G, C, D]``).
      - Strictly NaN-free even at ``t = 0`` and immediately after ``<eod>`` boundaries
        because the live self-token diagonal ``s == t`` is always finite.
      - Exact causal & optional ``<eod>`` document-boundary isolation.
    """
    bsz, num_heads, seq_len, head_dim = q.shape
    num_kv_heads = k_curr.shape[1]
    num_groups = num_heads // num_kv_heads
    scale = 1.0 / (float(head_dim) ** 0.5)
    device = q.device

    q_g = q.float().view(bsz, num_kv_heads, num_groups, seq_len, head_dim)
    kc_f = k_curr.float()
    vc_f = v_curr.float()
    kf_f = k_committed.float()
    vf_f = v_committed.float()

    out_chunks: List[torch.Tensor] = []
    chunk = max(1, int(q_chunk_size))
    for q0 in range(0, seq_len, chunk):
        q1 = min(q0 + chunk, seq_len)
        qc = q_g[:, :, :, q0:q1, :]  # [B, H_kv, G, C, D]
        k_cur_c = kc_f[:, :, q0:q1, :].unsqueeze(2)  # [B, H_kv, 1, C, D]
        v_cur_c = vc_f[:, :, q0:q1, :].unsqueeze(2)  # [B, H_kv, 1, C, D]

        # Self score on diagonal s == t: [B, H_kv, G, C, 1]
        score_self = (qc * k_cur_c).sum(dim=-1, keepdim=True) * scale

        if q1 > 1:
            # Strictly past keys live in [0 .. q1 - 1), masked to k < q_pos
            k_past = kf_f[:, :, : q1 - 1, :]  # [B, H_kv, P, D]
            v_past = vf_f[:, :, : q1 - 1, :]  # [B, H_kv, P, D]
            scores_past = torch.einsum("bhgcd,bhpd->bhgcp", qc, k_past) * scale

            q_pos = torch.arange(q0, q1, device=device).view(1, 1, 1, q1 - q0, 1)
            k_pos = torch.arange(0, q1 - 1, device=device).view(1, 1, 1, 1, q1 - 1)
            valid_past = k_pos < q_pos  # [1, 1, 1, C, P]
            if doc_ids is not None:
                same_doc = (
                    doc_ids[:, q0:q1].unsqueeze(2) == doc_ids[:, : q1 - 1].unsqueeze(1)
                ).view(bsz, 1, 1, q1 - q0, q1 - 1)
                valid_past = valid_past & same_doc

            scores_past = scores_past.masked_fill(~valid_past, float("-inf"))
            scores_all = torch.cat((scores_past, score_self), dim=-1)
            probs_all = F.softmax(scores_all, dim=-1)
            probs_past = probs_all[..., :-1]
            prob_self = probs_all[..., -1:]
            out_c = torch.einsum("bhgcp,bhpd->bhgcd", probs_past, v_past) + prob_self * v_cur_c
        else:
            # q1 == 1 => only t == 0 exists; probability 1.0 on live self token.
            out_c = v_cur_c.expand(bsz, num_kv_heads, num_groups, q1 - q0, head_dim)

        out_chunks.append(out_c)

    out_g = torch.cat(out_chunks, dim=3)
    return out_g.view(bsz, num_heads, seq_len, head_dim).to(q.dtype)


class LoopPhaseAdaRMSModulator(nn.Module):
    """Zero-Init Loop-Phase AdaRMSNorm modulator conditioned on ``(r / R, 1 / R)``.

    Parameter budget on Core0-500M (H=2,304, n_core=4):
      ``4 blocks * (2 -> 4 * 2304) = 73,728 params (0.074M < 0.1M)``.
    Strictly zero-initialized so loading an unmodified Phase-1 checkpoint produces
    bit-exact ``0.0`` diff at step 0 while delivering immediate non-zero gradients
    on step 0!
    """

    def __init__(self, hidden_size: int, num_blocks: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_blocks = int(num_blocks)
        self.block_projs = nn.ModuleList(
            [nn.Linear(2, 4 * self.hidden_size, bias=False) for _ in range(self.num_blocks)]
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for proj in self.block_projs:
            proj.weight.zero_()

    def get_block_mod(
        self, block_idx: int, loop_idx: int, num_loops: int, *, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proj = self.block_projs[block_idx]
        phase = torch.tensor(
            [float(loop_idx) / float(num_loops), 1.0 / float(num_loops)],
            device=device,
            dtype=proj.weight.dtype,
        )
        mods = proj(phase)  # [4 * H]
        dg_a, db_a, dg_m, db_m = mods.chunk(4, dim=-1)
        return dg_a, db_a, dg_m, db_m


def _apply_post_loop_rms_clamp(
    state: torch.Tensor,
    prelude_rms: torch.Tensor,
    max_ratio: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Upper-bound per-token residual RMS to ``max_ratio * max(prelude_rms, 1.0)``.

    Exact identity (``0.0`` diff) whenever ``||state||_RMS <= cap`` (e.g., R=2),
    while preventing unbounded residual norm growth across R=8..16 loops.
    """
    if max_ratio <= 0.0:
        return state
    s_f32 = state.float()
    cur_rms = torch.sqrt(s_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    cap = float(max_ratio) * prelude_rms.float().clamp(min=1.0)
    scale = torch.clamp(cap / cur_rms, max=1.0)
    return (s_f32 * scale).to(state.dtype)


# ---------------------------------------------------------------------------
# 1. Core Building Blocks (AMP-Safe RMSNorm, FP32-Pinned RoPE, Native GQA, SwiGLU)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """AMP-safe RMSNorm (never upcasts BF16 activations to FP32 under autocast)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding with inv_freq strictly pinned to FP32."""

    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        if (head_dim % 2) != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact FP32 inv_freq wavelengths even if trunk.to(dtype=bfloat16) is called!
        res = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype != torch.float32:
            device = self.inv_freq.device
            self._buffers["inv_freq"] = (
                1.0
                / (
                    self.base
                    ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
                )
            )
        return res

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).view(1, 1, seq_len, self.head_dim)
        sin = emb.sin().to(dtype).view(1, 1, seq_len, self.head_dim)
        return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with native enable_gqa & Loop-1 Shared-KV."""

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
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_groups = num_heads // num_kv_heads

        self.w_q = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.w_k = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.w_v = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.w_o = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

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
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))

        if kv_cache is not None:
            k_curr = self.w_k(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_curr = self.w_v(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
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
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
            return self.w_o(attn), (k_curr, v_curr)

        if committed_kv is not None:
            k_curr = self.w_k(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_curr = self.w_v(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k_curr = _apply_rope(self.k_norm(k_curr), cos.to(k_curr.dtype), sin.to(k_curr.dtype))
            attn = _committed_kv_gqa_attention(
                q,
                k_curr,
                v_curr,
                committed_kv[0],
                committed_kv[1],
                doc_ids=doc_ids,
            )
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
            return self.w_o(attn), (k_curr, v_curr)

        if shared_kv is not None:
            k, v = shared_kv
        else:
            k = self.w_k(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.w_v(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k = _apply_rope(self.k_norm(k), cos.to(k.dtype), sin.to(k.dtype))

        kv_out = (k, v)
        # Native GQA avoids 4x repeat_interleave KV materialization; uses O(S) FlexAttention BlockMask when active!
        attn = _gqa_attention_dispatch(
            q,
            k,
            v,
            attn_mask=attn_mask,
            enable_gqa=(self.num_groups > 1),
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.w_o(attn), kv_out


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, d_ff, bias=False)
        self.w_up = nn.Linear(hidden_size, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        d_ff: int,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(hidden_size)
        self.attn = GroupedQueryAttention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.mlp_norm = RMSNorm(hidden_size)
        self.mlp = SwiGLUMLP(hidden_size, d_ff)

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
        adarms_mod: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h_a = self.attn_norm(x)
        if adarms_mod is not None:
            dg_a, db_a, dg_m, db_m = adarms_mod
            h_a = (h_a.float() * (1.0 + dg_a.float()) + db_a.float()).to(h_a.dtype)
        if attn_mask is None and committed_kv is None and doc_ids is None and kv_cache is None:
            attn_out, kv = self.attn(h_a, cos, sin, shared_kv=shared_kv)
        else:
            attn_out, kv = self.attn(
                h_a,
                cos,
                sin,
                shared_kv=shared_kv,
                attn_mask=attn_mask,
                committed_kv=committed_kv,
                doc_ids=doc_ids,
                kv_cache=kv_cache,
            )
        x = x + attn_out
        h_m = self.mlp_norm(x)
        if adarms_mod is not None:
            dg_a, db_a, dg_m, db_m = adarms_mod
            h_m = (h_m.float() * (1.0 + dg_m.float()) + db_m.float()).to(h_m.dtype)
        x = x + self.mlp(h_m)
        return x, kv


# ---------------------------------------------------------------------------
# 2. Trunk Configuration Presets (Core0-500M, L0-Proxy-213M, Tiny Test)
# ---------------------------------------------------------------------------


@dataclass
class TrunkConfig:
    """Configuration for Core0 2+4+2 Looped Trunk.

    Note on ``l0_proxy_213m`` parameter count:
      Under the v3 64K (uint16) factorized vocabulary (down from v2's 202K vocab)
      and H=1,024 proxy width, ``l0_proxy_213m`` instantiates 123.85M physical
      parameters (vs 212.88M under the legacy 202K vocab / H=1,280 draft).
      ``core0_500m`` instantiates 467.65M physical parameters under 64K vocab
      (vs 525.35M under legacy 202K vocab).
    """

    name: str = "core0_500m"
    vocab_size: int = 65_536
    hidden_size: int = 2_304
    d_emb: int = 384
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    d_ff: int = 6_144
    n_prelude: int = 2
    n_core: int = 4
    n_coda: int = 2
    loop_gate_rank: int = 128
    engram_dim: int = 160
    tier1_engram_layer: int = 0  # 0 = pre-Prelude (legacy), 2 = post-Prelude Layer-2
    use_tier1_context_gate: bool = False
    tier1_engram_num_subheads: int = 20
    use_shared_kv: bool = True
    grad_ckpt: bool = False
    # Opt-in Phase-2 Bus ABI v1 & R=1..16 upgrades (all default False/0 -> 100% Phase-1 compat!)
    use_loop_phase_adarms: bool = False
    # Reuses existing w_inj / loop_gate_down / loop_gate_up / _loop_inject prelude anchor:
    #   "e0"        = Phase-1 default (post-Prelude + Layer-2 Engram anchor)
    #   "h_prelude" = pure post-Prelude anchor (before Layer-2 Engram, 0 extra params)
    #   "off"       = disable _loop_inject for controlled ablation
    loop_inject_anchor_mode: str = "e0"
    post_loop_rms_clamp: float = 0.0
    committed_final_kv: bool = False
    truncated_bptt_k: int = 0
    use_lifecycle_taps: bool = False
    eod_doc_masking: bool = False
    eod_attn_backend: str = "auto"  # "auto" | "flex" | "dense"
    eod_token_id: int = TOK_EOS
    lat_slot_token_id: int = TOK_LAT_SLOT
    engram_dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.tier1_engram_layer not in (0, 2):
            raise ValueError(
                f"tier1_engram_layer must be 0 or 2, got {self.tier1_engram_layer}"
            )
        if self.use_tier1_context_gate and (self.engram_dim % self.tier1_engram_num_subheads) != 0:
            raise ValueError(
                f"engram_dim ({self.engram_dim}) must be divisible by "
                f"tier1_engram_num_subheads ({self.tier1_engram_num_subheads})"
            )
        if self.loop_inject_anchor_mode not in ("e0", "h_prelude", "off"):
            raise ValueError(
                f"loop_inject_anchor_mode must be 'e0', 'h_prelude', or 'off', got {self.loop_inject_anchor_mode!r}"
            )
        if self.eod_attn_backend not in EOD_ATTN_BACKENDS:
            raise ValueError(
                f"eod_attn_backend must be one of {EOD_ATTN_BACKENDS}, got {self.eod_attn_backend!r}"
            )
        if self.post_loop_rms_clamp < 0.0:
            raise ValueError(f"post_loop_rms_clamp must be >= 0, got {self.post_loop_rms_clamp}")
        if self.truncated_bptt_k < 0:
            raise ValueError(f"truncated_bptt_k must be >= 0, got {self.truncated_bptt_k}")
        if not (0.0 <= self.engram_dropout < 1.0):
            raise ValueError(f"engram_dropout must be in [0, 1), got {self.engram_dropout}")

    def to_bus_abi(self) -> Core0BusABI:
        return Core0BusABI(
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            engram_dim=self.engram_dim,
        )

    @classmethod
    def core0_500m(cls, grad_ckpt: bool = True) -> "TrunkConfig":
        return cls(
            name="core0_500m",
            vocab_size=65_536,
            hidden_size=2_304,
            d_emb=384,
            num_heads=16,
            num_kv_heads=4,
            head_dim=128,
            d_ff=6_144,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            loop_gate_rank=128,
            engram_dim=160,
            use_shared_kv=True,
            grad_ckpt=grad_ckpt,
        )

    @classmethod
    def l0_proxy_213m(cls, grad_ckpt: bool = True) -> "TrunkConfig":
        return cls(
            name="l0_proxy_213m",
            vocab_size=65_536,
            hidden_size=1_024,
            d_emb=384,
            num_heads=8,
            num_kv_heads=2,
            head_dim=128,
            d_ff=3_072,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            loop_gate_rank=64,
            engram_dim=160,
            use_shared_kv=True,
            grad_ckpt=grad_ckpt,
        )

    @classmethod
    def tiny_test(cls, grad_ckpt: bool = False) -> "TrunkConfig":
        return cls(
            name="tiny_test",
            vocab_size=256,
            hidden_size=64,
            d_emb=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            d_ff=128,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            loop_gate_rank=16,
            engram_dim=160,
            use_shared_kv=True,
            grad_ckpt=grad_ckpt,
        )


# ---------------------------------------------------------------------------
# 3. Core0LoopedTrunk (2+4+2 Looped Trunk + Bus ABI v1 Hooks)
# ---------------------------------------------------------------------------


class Core0LoopedTrunk(nn.Module):
    """2+4+2 Looped Transformer Trunk with Core0 Bus ABI v1 sidecar sockets."""

    def __init__(self, config: TrunkConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_emb)
        self.w_in = nn.Linear(config.d_emb, h, bias=False)
        self.w_out = nn.Linear(h, config.d_emb, bias=False)

        # Tier-1 Core Engram reader (zero-init for clean Step-0 identity during
        # trunk pretraining; trained alongside Core 0 before freezing for sidecars).
        self.tier1_engram_proj = nn.Linear(config.engram_dim, h, bias=False)

        self.rope = RotaryEmbedding(config.head_dim)

        self.prelude = nn.ModuleList(
            [
                TransformerBlock(h, config.num_heads, config.num_kv_heads, config.head_dim, config.d_ff)
                for _ in range(config.n_prelude)
            ]
        )
        self.w_inj = nn.Linear(h, h, bias=False)
        self.loop_gate_down = nn.Linear(2 * h, config.loop_gate_rank, bias=False)
        self.loop_gate_up = nn.Linear(config.loop_gate_rank, h, bias=True)

        self.core = nn.ModuleList(
            [
                TransformerBlock(h, config.num_heads, config.num_kv_heads, config.head_dim, config.d_ff)
                for _ in range(config.n_core)
            ]
        )
        self.coda = nn.ModuleList(
            [
                TransformerBlock(h, config.num_heads, config.num_kv_heads, config.head_dim, config.d_ff)
                for _ in range(config.n_coda)
            ]
        )
        self.final_norm = RMSNorm(h)

        # Registered AFTER all base trunk layers so base-trunk RNG init under any
        # seed remains bit-identical whether use_tier1_context_gate is False or True!
        if config.use_tier1_context_gate:
            self.tier1_engram_norm: Optional[RMSNorm] = RMSNorm(h)
            self.tier1_engram_ctx_gate: Optional[nn.Linear] = nn.Linear(
                h, config.tier1_engram_num_subheads, bias=True
            )
        else:
            self.register_module("tier1_engram_norm", None)
            self.register_module("tier1_engram_ctx_gate", None)

        # Opt-in Phase-2 zero-init loop conditioning module (registered AFTER base
        # trunk layers & initialized to exact 0.0 -> 0.0 step-0 diff from Phase-1!).
        # Note: Prelude Anchor re-injection ALREADY exists via w_inj / loop_gate_down/up /
        # _loop_inject (no redundant duplicate projection needed!).
        if config.use_loop_phase_adarms:
            self.loop_phase_adarms: Optional[LoopPhaseAdaRMSModulator] = LoopPhaseAdaRMSModulator(
                hidden_size=h, num_blocks=config.n_core
            )
        else:
            self.register_module("loop_phase_adarms", None)

        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if self.config.tier1_engram_layer == 2 and self.config.use_tier1_context_gate:
            # Carbon P0-2: pair fresh E_pack = 0 with Orthogonal(sigma = 1/sqrt(H)) W_proj
            # (orthonormal columns in R^H have exact entry RMS = 1/sqrt(H) -> zero step-0
            # output and immediate non-zero step-0 gradients via damped RMS c=1.0!).
            nn.init.orthogonal_(self.tier1_engram_proj.weight, gain=1.0)
        else:
            self.tier1_engram_proj.weight.zero_()
        # Strictly zero-init Phase-2 additive loop module for exact step-0 continuity!
        if self.loop_phase_adarms is not None:
            self.loop_phase_adarms.reset_parameters()

    def load_phase1_state_dict(
        self, state_dict: Dict[str, torch.Tensor], *, allow_phase2_missing: bool = True
    ) -> Tuple[List[str], List[str]]:
        """Load a Phase-1 (or Phase-2) state_dict into this trunk with strict key validation.

        When ``allow_phase2_missing=True``, ONLY newly enabled Phase-2 zero-init modules
        (``loop_phase_adarms.*``) are permitted to be missing, preserving exact ``0.0``
        step-0 continuity while catching any real key mismatch!
        """
        incompatible = self.load_state_dict(state_dict, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading trunk state_dict: {unexpected[:8]}")
        if missing:
            if not allow_phase2_missing:
                raise RuntimeError(f"Missing keys loading trunk state_dict: {missing[:8]}")
            disallowed = [k for k in missing if not k.startswith("loop_phase_adarms.")]
            if disallowed:
                raise RuntimeError(
                    f"Missing non-Phase-2 keys loading trunk state_dict: {disallowed[:8]}"
                )
        return missing, unexpected

    def freeze_for_sidecar(self, *, keep_tier1_engram_trainable: bool = False) -> None:
        """Freeze trunk weights while preserving backward dgrad flow into sidecars."""
        for p in self.parameters():
            p.requires_grad = False
        if keep_tier1_engram_trainable:
            self.tier1_engram_proj.weight.requires_grad = True

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def _run_block(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        use_ckpt: bool,
        *,
        attn_mask: Optional[torch.Tensor] = None,
        committed_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        doc_ids: Optional[torch.Tensor] = None,
        adarms_mod: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Fast exact Phase-1 path when no Phase-2 kwargs are active
        no_extra = (
            attn_mask is None
            and committed_kv is None
            and doc_ids is None
            and adarms_mod is None
        )
        if no_extra:
            if use_ckpt and torch.is_grad_enabled():
                if shared_kv is None:
                    def fn(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
                        out, (k, v) = block(inp, c, s, shared_kv=None)
                        return out, k, v

                    out, k, v = grad_checkpoint(fn, x, cos, sin, use_reentrant=False)
                    return out, (k, v)
                else:
                    def fn_kv(
                        inp: torch.Tensor,
                        c: torch.Tensor,
                        s: torch.Tensor,
                        k_in: torch.Tensor,
                        v_in: torch.Tensor,
                    ):
                        out, (k, v) = block(inp, c, s, shared_kv=(k_in, v_in))
                        return out, k, v

                    out, k, v = grad_checkpoint(
                        fn_kv, x, cos, sin, shared_kv[0], shared_kv[1], use_reentrant=False
                    )
                    return out, (k, v)
            return block(x, cos, sin, shared_kv=shared_kv)

        if use_ckpt and torch.is_grad_enabled():
            def fn_p2(inp: torch.Tensor, *mod_tensors: torch.Tensor):
                mod_tuple = (
                    (mod_tensors[0], mod_tensors[1], mod_tensors[2], mod_tensors[3])
                    if len(mod_tensors) == 4
                    else None
                )
                out, (k, v) = block(
                    inp,
                    cos,
                    sin,
                    shared_kv=shared_kv,
                    attn_mask=attn_mask,
                    committed_kv=committed_kv,
                    doc_ids=doc_ids,
                    adarms_mod=mod_tuple,
                )
                return out, k, v

            if adarms_mod is not None:
                out, k, v = grad_checkpoint(
                    fn_p2, x, adarms_mod[0], adarms_mod[1], adarms_mod[2], adarms_mod[3], use_reentrant=False
                )
            else:
                out, k, v = grad_checkpoint(fn_p2, x, use_reentrant=False)
            return out, (k, v)

        return block(
            x,
            cos,
            sin,
            shared_kv=shared_kv,
            attn_mask=attn_mask,
            committed_kv=committed_kv,
            doc_ids=doc_ids,
            adarms_mod=adarms_mod,
        )

    def _loop_inject(
        self, state: torch.Tensor, e_0: torch.Tensor, inj_e0: torch.Tensor, use_ckpt: bool
    ) -> torch.Tensor:
        def fn(s: torch.Tensor, e0: torch.Tensor, ie0: torch.Tensor) -> torch.Tensor:
            gate = torch.tanh(self.loop_gate_up(F.silu(self.loop_gate_down(torch.cat([s, e0], dim=-1)))))
            return s + gate * ie0

        if use_ckpt and torch.is_grad_enabled() and (state.requires_grad or e_0.requires_grad or self.loop_gate_up.weight.requires_grad):
            return grad_checkpoint(fn, state, e_0, inj_e0, use_reentrant=False)
        return fn(state, e_0, inj_e0)

    def _run_socket(
        self,
        sidecar: DualHookMoESidecar,
        socket_name: str,
        x: torch.Tensor,
        e_pack: Optional[torch.Tensor],
        loop_idx: int,
        pinned: Optional[RoutingDecision],
        use_ckpt: bool,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        return sidecar.forward_socket(
            socket_name,
            x,
            e_pack=e_pack,
            loop_idx=loop_idx,
            pinned_routing=pinned,
        )

    def _resolve_lifecycle_socket(self, sidecar: Any, tap_name: str) -> Optional[str]:
        if sidecar.has_socket(tap_name):
            return tap_name
        legacy = LIFECYCLE_TO_LEGACY_SOCKET.get(tap_name)
        if legacy is not None and sidecar.has_socket(legacy):
            return legacy
        return None

    def _apply_lifecycle_tap(
        self,
        tap_name: str,
        h: torch.Tensor,
        *,
        sidecar: Optional[Any],
        e_pack: Optional[torch.Tensor],
        bus_mixer: Optional[Any],
        tap_rms_out: Optional[Dict[str, float]],
    ) -> torch.Tensor:
        if tap_rms_out is not None:
            tap_rms_out[tap_name] = float(
                torch.sqrt(h.detach().float().pow(2).mean(dim=-1) + 1e-6).mean().item()
            )
        if sidecar is None:
            return h
        sock = self._resolve_lifecycle_socket(sidecar, tap_name)
        if sock is None:
            return h
        if bus_mixer is not None and hasattr(sidecar, "compute_socket_delta"):
            delta, _ = sidecar.compute_socket_delta(sock, h, e_pack=e_pack, loop_idx=0)
            return bus_mixer.mix_deltas(sock, h, [delta])
        h_next, _ = sidecar.forward_socket(
            sock, h, e_pack=e_pack, loop_idx=0, pinned_routing=None
        )
        return h_next

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        *,
        num_loops: int = 2,
        sidecar: Optional[DualHookMoESidecar] = None,
        e_tier1: Optional[torch.Tensor] = None,
        e_pack: Optional[torch.Tensor] = None,
        grad_ckpt: Optional[bool] = None,
        use_committed_kv: Optional[bool] = None,
        truncated_bptt_k: Optional[int] = None,
        use_lifecycle_taps: Optional[bool] = None,
        eod_doc_masking: Optional[bool] = None,
        eod_attn_backend: Optional[str] = None,
        engram_dropout_p: Optional[float] = None,
        bus_mixer: Optional[Any] = None,
        return_diagnostics: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        """Run 2+4+2 looped forward pass and return ``(u_out [B, S, d_emb], h0 [B, S, H])``
        (or ``(u_out, h0, diagnostics)`` when ``return_diagnostics=True``).
        """
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")

        use_ckpt = self.config.grad_ckpt if grad_ckpt is None else grad_ckpt
        committed_kv_on = (
            self.config.committed_final_kv if use_committed_kv is None else bool(use_committed_kv)
        )
        bptt_k = self.config.truncated_bptt_k if truncated_bptt_k is None else int(truncated_bptt_k)
        lifecycle_on = (
            self.config.use_lifecycle_taps if use_lifecycle_taps is None else bool(use_lifecycle_taps)
        )
        eod_mask_on = (
            self.config.eod_doc_masking if eod_doc_masking is None else bool(eod_doc_masking)
        )
        eod_backend_req = (
            self.config.eod_attn_backend if eod_attn_backend is None else str(eod_attn_backend)
        )
        drop_p = (
            (self.config.engram_dropout if self.training else 0.0)
            if engram_dropout_p is None
            else float(engram_dropout_p)
        )

        bsz, seq_len = token_ids.shape
        x = self.w_in(self.embed_tokens(token_ids))
        cos, sin = self.rope(seq_len, device=x.device, dtype=x.dtype)

        doc_ids: Optional[torch.Tensor] = None
        attn_mask: Optional[Any] = None
        resolved_eod_backend: Optional[str] = None
        if eod_mask_on:
            doc_ids = build_eod_doc_ids(token_ids, eod_token_id=self.config.eod_token_id)
            attn_mask, resolved_eod_backend = build_eod_attention_mask(
                doc_ids,
                backend=eod_backend_req,
                head_dim=self.config.head_dim,
            )

        if e_tier1 is not None and self.config.tier1_engram_layer == 0:
            e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(self.tier1_engram_proj.weight.dtype)
            x = x + self.tier1_engram_proj(e_in).to(x.dtype)

        # Prelude (l = 0, 1): honor grad_ckpt whenever Prelude has trainable/grad-active inputs.
        prelude_ckpt = use_ckpt and (
            x.requires_grad or any(p.requires_grad for p in self.prelude.parameters())
        )
        h0 = x
        for p_idx, block in enumerate(self.prelude):
            x, _ = self._run_block(
                block,
                x,
                cos,
                sin,
                shared_kv=None,
                use_ckpt=prelude_ckpt,
                attn_mask=attn_mask,
            )
            if p_idx == 0:
                h0 = x

        # Pure Post-Prelude anchor state BEFORE Layer-2 Engram/Core loops
        h_prelude = x
        prelude_rms = (
            torch.sqrt(h_prelude.detach().float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            if (self.config.post_loop_rms_clamp > 0.0 or return_diagnostics)
            else None
        )

        # Post-Prelude Layer-2 Tier-1 Engram injection + optional per-head context gate + dropout
        engram_dropped_frac = 0.0
        if e_tier1 is not None and self.config.tier1_engram_layer == 2:
            e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(self.tier1_engram_proj.weight.dtype)
            if self.tier1_engram_ctx_gate is not None and self.tier1_engram_norm is not None:
                bsz_t, seq_t, _ = x.shape
                n_sub = self.config.tier1_engram_num_subheads
                sub_dim = self.config.engram_dim // n_sub
                g = torch.sigmoid(self.tier1_engram_ctx_gate(self.tier1_engram_norm(x)))
                e_in = (
                    e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
                ).view(bsz_t, seq_t, self.config.engram_dim)
            eng_delta = self.tier1_engram_proj(e_in).to(x.dtype)
            if drop_p > 0.0 and bsz > 0:
                gen_dev = generator.device if generator is not None else x.device
                keep_seq = (torch.rand((bsz, 1, 1), device=gen_dev, generator=generator) >= drop_p).to(
                    device=x.device, dtype=eng_delta.dtype
                )
                engram_dropped_frac = float(1.0 - keep_seq.float().mean().item())
                eng_delta = eng_delta * keep_seq
            x = x + eng_delta

        tap_rms: Optional[Dict[str, float]] = {} if return_diagnostics else None

        # Once-per-token Lifecycle Tap 0: Post-Prelude L2 (before Core loop r = 0 entry)
        if lifecycle_on:
            x = self._apply_lifecycle_tap(
                "tap0_post_prelude",
                x,
                sidecar=sidecar,
                e_pack=e_pack,
                bus_mixer=bus_mixer,
                tap_rms_out=tap_rms,
            )

        e_0 = x
        anchor_mode = self.config.loop_inject_anchor_mode
        anchor_src = h_prelude if anchor_mode == "h_prelude" else e_0
        inj_anchor = self.w_inj(anchor_src) if anchor_mode != "off" else None

        # Helper to run a single Core loop iteration
        def _run_core_loop_body(
            cur_state: torch.Tensor,
            r_idx: int,
            *,
            loop_use_ckpt: bool,
            shared_kv_buf: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
            committed_kv_buf: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
            pinned_routes_map: Optional[Dict[str, RoutingDecision]],
            apply_taps: bool,
        ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
            if inj_anchor is not None:
                cur_state = self._loop_inject(cur_state, anchor_src, inj_anchor, use_ckpt=loop_use_ckpt)

            loop_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            mid_core_idx = max(0, (self.config.n_core // 2) - 1)
            core_socket_names = self.config.to_bus_abi().core_hook_sockets

            for c_idx, block in enumerate(self.core):
                adarms_mod = (
                    self.loop_phase_adarms.get_block_mod(
                        c_idx, r_idx, num_loops, device=cur_state.device
                    )
                    if self.loop_phase_adarms is not None
                    else None
                )
                if committed_kv_buf is not None:
                    cur_state, kv_out = self._run_block(
                        block,
                        cur_state,
                        cos,
                        sin,
                        shared_kv=None,
                        use_ckpt=loop_use_ckpt,
                        committed_kv=committed_kv_buf[c_idx],
                        doc_ids=doc_ids,
                        adarms_mod=adarms_mod,
                    )
                else:
                    kv_in = (
                        shared_kv_buf[c_idx]
                        if (shared_kv_buf is not None and self.config.use_shared_kv and r_idx > 0)
                        else None
                    )
                    cur_state, kv_out = self._run_block(
                        block,
                        cur_state,
                        cos,
                        sin,
                        shared_kv=kv_in,
                        use_ckpt=loop_use_ckpt,
                        attn_mask=attn_mask,
                        adarms_mod=adarms_mod,
                    )
                    if shared_kv_buf is not None and r_idx == 0 and self.config.use_shared_kv:
                        shared_kv_buf[c_idx] = kv_out
                loop_kvs.append(kv_out)

                if apply_taps:
                    if lifecycle_on:
                        # Tap 1: r = 0 Mid-Core (after C_1) — exists even at R = 1!
                        if r_idx == 0 and c_idx == mid_core_idx:
                            cur_state = self._apply_lifecycle_tap(
                                "tap1_r0_mid_core",
                                cur_state,
                                sidecar=sidecar,
                                e_pack=e_pack,
                                bus_mixer=bus_mixer,
                                tap_rms_out=tap_rms,
                            )
                    elif sidecar is not None and c_idx < len(core_socket_names):
                        sock = core_socket_names[c_idx]
                        if sidecar.has_socket(sock):
                            cur_state, decision = self._run_socket(
                                sidecar,
                                sock,
                                cur_state,
                                e_pack=e_pack,
                                loop_idx=r_idx,
                                pinned=pinned_routes_map.get(sock) if pinned_routes_map is not None else None,
                                use_ckpt=loop_use_ckpt,
                            )
                            if r_idx == 0 and pinned_routes_map is not None:
                                pinned_routes_map[sock] = decision

            if self.config.post_loop_rms_clamp > 0.0 and prelude_rms is not None:
                cur_state = _apply_post_loop_rms_clamp(
                    cur_state, prelude_rms, self.config.post_loop_rms_clamp
                )
            return cur_state, loop_kvs

        # Two-Pass Parallel Picard/Teacher-Commit Committed Final-Loop KV (Carbon Audit 17)
        committed_core_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        if committed_kv_on:
            with torch.no_grad():
                p1_state = e_0.detach()
                p1_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
                for r in range(num_loops):
                    p1_state, p1_kvs = _run_core_loop_body(
                        p1_state,
                        r,
                        loop_use_ckpt=False,
                        shared_kv_buf=None,
                        committed_kv_buf=None,
                        pinned_routes_map=None,
                        apply_taps=False,
                    )
                committed_core_kv = [(k.detach(), v.detach()) for (k, v) in p1_kvs]

        shared_core_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = (
            None if committed_kv_on else [None for _ in range(self.config.n_core)]
        )
        pinned_routes: Dict[str, RoutingDecision] = {}
        per_loop_rms: List[float] = []

        # Truncated BPTT: first (num_loops - k) loops run no_grad, last k loops checkpointed backprop
        grad_start_loop = (
            max(0, num_loops - bptt_k)
            if (bptt_k > 0 and num_loops > bptt_k and torch.is_grad_enabled())
            else 0
        )

        state = e_0
        for r in range(num_loops):
            if r < grad_start_loop:
                with torch.no_grad():
                    state, _ = _run_core_loop_body(
                        state,
                        r,
                        loop_use_ckpt=False,
                        shared_kv_buf=shared_core_kv,
                        committed_kv_buf=committed_core_kv,
                        pinned_routes_map=pinned_routes,
                        apply_taps=True,
                    )
                if r == grad_start_loop - 1:
                    state = state.detach()
            else:
                state, _ = _run_core_loop_body(
                    state,
                    r,
                    loop_use_ckpt=use_ckpt,
                    shared_kv_buf=shared_core_kv,
                    committed_kv_buf=committed_core_kv,
                    pinned_routes_map=pinned_routes,
                    apply_taps=True,
                )
            if return_diagnostics:
                per_loop_rms.append(
                    float(torch.sqrt(state.detach().float().pow(2).mean(dim=-1) + 1e-6).mean().item())
                )

        # Once-per-token Lifecycle Tap 2: Final-Loop Core Exit (r = R - 1, pre-Coda D_0)
        if lifecycle_on:
            state = self._apply_lifecycle_tap(
                "tap2_final_core_exit",
                state,
                sidecar=sidecar,
                e_pack=e_pack,
                bus_mixer=bus_mixer,
                tap_rms_out=tap_rms,
            )

        # Coda (l = 6, 7), non-looped; fires late coda_final / tap3_late_coda socket after final block.
        for d_idx, block in enumerate(self.coda):
            state, _ = self._run_block(
                block,
                state,
                cos,
                sin,
                shared_kv=None,
                use_ckpt=use_ckpt,
                attn_mask=attn_mask,
            )
            if d_idx == (self.config.n_coda - 1):
                if lifecycle_on:
                    state = self._apply_lifecycle_tap(
                        "tap3_late_coda",
                        state,
                        sidecar=sidecar,
                        e_pack=e_pack,
                        bus_mixer=bus_mixer,
                        tap_rms_out=tap_rms,
                    )
                elif sidecar is not None and sidecar.has_socket("coda_final"):
                    state, _ = self._run_socket(
                        sidecar,
                        "coda_final",
                        state,
                        e_pack=e_pack,
                        loop_idx=0,
                        pinned=None,
                        use_ckpt=use_ckpt,
                    )

        u_out = self.w_out(self.final_norm(state))
        if return_diagnostics:
            p_rms_val = float(prelude_rms.mean().item()) if prelude_rms is not None else 0.0
            diag = {
                "num_loops": int(num_loops),
                "committed_final_kv": bool(committed_kv_on),
                "truncated_bptt_k": int(bptt_k),
                "grad_start_loop": int(grad_start_loop),
                "kv_layer_count": (
                    int(self.config.n_prelude + self.config.n_core + self.config.n_coda)
                    if (committed_kv_on or self.config.use_shared_kv)
                    else int(self.config.n_prelude + num_loops * self.config.n_core + self.config.n_coda)
                ),
                "prelude_rms": round(p_rms_val, 6),
                "per_loop_rms": [round(v, 6) for v in per_loop_rms],
                "rms_growth_ratio": (
                    round(per_loop_rms[-1] / max(p_rms_val, 1e-6), 6) if per_loop_rms else 1.0
                ),
                "tap_rms": tap_rms or {},
                "engram_dropped_frac": round(engram_dropped_frac, 6),
                "eod_attn_backend": resolved_eod_backend,
            }
            return u_out, h0, diag
        return u_out, h0

    @torch.no_grad()
    def forward_sequential_committed_kv(
        self,
        token_ids: torch.Tensor,
        *,
        num_loops: Union[int, Sequence[int]] = 2,
        sidecar: Optional[DualHookMoESidecar] = None,
        e_tier1: Optional[torch.Tensor] = None,
        e_pack: Optional[torch.Tensor] = None,
        use_lifecycle_taps: Optional[bool] = None,
        eod_doc_masking: Optional[bool] = None,
        bus_mixer: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Exact token-by-token autoregressive Committed Final-Loop KV inference.

        Maintains strictly ``n_prelude + n_core + n_coda = 8`` fixed KV cache layers
        forever regardless of homogeneous OR heterogeneous per-token ``R_t in [1..16]``!
        """
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        lifecycle_on = (
            self.config.use_lifecycle_taps if use_lifecycle_taps is None else bool(use_lifecycle_taps)
        )
        eod_mask_on = (
            self.config.eod_doc_masking if eod_doc_masking is None else bool(eod_doc_masking)
        )
        if isinstance(num_loops, int):
            if num_loops < 1:
                raise ValueError(f"num_loops must be >= 1, got {num_loops}")
            r_schedule = [int(num_loops)] * seq_len
        else:
            r_schedule = [int(v) for v in num_loops]
            if len(r_schedule) != seq_len or any(v < 1 for v in r_schedule):
                raise ValueError("Per-token num_loops sequence must match seq_len with all entries >= 1")

        x_emb = self.w_in(self.embed_tokens(token_ids))
        cos_all, sin_all = self.rope(seq_len, device=device, dtype=x_emb.dtype)
        doc_ids = (
            build_eod_doc_ids(token_ids, eod_token_id=self.config.eod_token_id)
            if eod_mask_on
            else None
        )

        # Strictly 2 + 4 + 2 = 8 fixed KV cache tensors (empty along seq dim initially)!
        empty_kv_shape = (bsz, self.config.num_kv_heads, 0, self.config.head_dim)
        prelude_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.empty(empty_kv_shape, device=device, dtype=x_emb.dtype),
                torch.empty(empty_kv_shape, device=device, dtype=x_emb.dtype),
            )
            for _ in range(self.config.n_prelude)
        ]
        core_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.empty(empty_kv_shape, device=device, dtype=x_emb.dtype),
                torch.empty(empty_kv_shape, device=device, dtype=x_emb.dtype),
            )
            for _ in range(self.config.n_core)
        ]
        coda_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.empty(empty_kv_shape, device=device, dtype=x_emb.dtype),
                torch.empty(empty_kv_shape, device=device, dtype=x_emb.dtype),
            )
            for _ in range(self.config.n_coda)
        ]

        u_steps: List[torch.Tensor] = []
        h0_steps: List[torch.Tensor] = []
        max_r = max(r_schedule) if r_schedule else 1
        loop_rms_sums = [0.0] * max_r
        loop_rms_cnts = [0] * max_r
        prelude_rms_sum = 0.0
        mid_core_idx = max(0, (self.config.n_core // 2) - 1)
        core_socket_names = self.config.to_bus_abi().core_hook_sockets

        for t in range(seq_len):
            x_t = x_emb[:, t : t + 1, :]
            cos_t = cos_all[:, :, t : t + 1, :]
            sin_t = sin_all[:, :, t : t + 1, :]
            e_t1_t = e_tier1[:, t : t + 1, :] if e_tier1 is not None else None
            e_pk_t = e_pack[:, t : t + 1, :] if e_pack is not None else None
            step_mask: Optional[torch.Tensor] = None
            if doc_ids is not None:
                step_mask = (doc_ids[:, : t + 1] == doc_ids[:, t : t + 1]).view(bsz, 1, 1, t + 1)

            if e_t1_t is not None and self.config.tier1_engram_layer == 0:
                e_in = e_t1_t.to(self.tier1_engram_proj.weight.dtype)
                x_t = x_t + self.tier1_engram_proj(e_in).to(x_t.dtype)

            h0_t = x_t
            for p_idx, block in enumerate(self.prelude):
                x_t, (k_new, v_new) = block(
                    x_t, cos_t, sin_t, kv_cache=prelude_kv[p_idx], attn_mask=step_mask
                )
                prelude_kv[p_idx] = (
                    torch.cat((prelude_kv[p_idx][0], k_new), dim=2),
                    torch.cat((prelude_kv[p_idx][1], v_new), dim=2),
                )
                if p_idx == 0:
                    h0_t = x_t
            h0_steps.append(h0_t)

            h_prelude_t = x_t
            p_rms_t = torch.sqrt(h_prelude_t.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            prelude_rms_sum += float(p_rms_t.mean().item())

            if e_t1_t is not None and self.config.tier1_engram_layer == 2:
                e_in = e_t1_t.to(self.tier1_engram_proj.weight.dtype)
                if self.tier1_engram_ctx_gate is not None and self.tier1_engram_norm is not None:
                    n_sub = self.config.tier1_engram_num_subheads
                    sub_dim = self.config.engram_dim // n_sub
                    g = torch.sigmoid(self.tier1_engram_ctx_gate(self.tier1_engram_norm(x_t)))
                    e_in = (
                        e_in.view(bsz, 1, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
                    ).view(bsz, 1, self.config.engram_dim)
                x_t = x_t + self.tier1_engram_proj(e_in).to(x_t.dtype)

            if lifecycle_on:
                x_t = self._apply_lifecycle_tap(
                    "tap0_post_prelude",
                    x_t,
                    sidecar=sidecar,
                    e_pack=e_pk_t,
                    bus_mixer=bus_mixer,
                    tap_rms_out=None,
                )

            e0_t = x_t
            anchor_mode = self.config.loop_inject_anchor_mode
            anchor_src_t = h_prelude_t if anchor_mode == "h_prelude" else e0_t
            inj_anchor_t = self.w_inj(anchor_src_t) if anchor_mode != "off" else None

            r_tok = r_schedule[t]
            state_t = e0_t
            final_kvs_t: List[Tuple[torch.Tensor, torch.Tensor]] = []
            pinned_t: Dict[str, RoutingDecision] = {}

            for r in range(r_tok):
                if inj_anchor_t is not None:
                    state_t = self._loop_inject(state_t, anchor_src_t, inj_anchor_t, use_ckpt=False)

                cur_kvs_t: List[Tuple[torch.Tensor, torch.Tensor]] = []
                for c_idx, block in enumerate(self.core):
                    adarms_mod = (
                        self.loop_phase_adarms.get_block_mod(c_idx, r, r_tok, device=device)
                        if self.loop_phase_adarms is not None
                        else None
                    )
                    state_t, kv_new = block(
                        state_t,
                        cos_t,
                        sin_t,
                        kv_cache=core_kv[c_idx],
                        attn_mask=step_mask,
                        adarms_mod=adarms_mod,
                    )
                    cur_kvs_t.append(kv_new)
                    if lifecycle_on:
                        if r == 0 and c_idx == mid_core_idx:
                            state_t = self._apply_lifecycle_tap(
                                "tap1_r0_mid_core",
                                state_t,
                                sidecar=sidecar,
                                e_pack=e_pk_t,
                                bus_mixer=bus_mixer,
                                tap_rms_out=None,
                            )
                    elif sidecar is not None and c_idx < len(core_socket_names):
                        sock = core_socket_names[c_idx]
                        if sidecar.has_socket(sock):
                            state_t, dec = self._run_socket(
                                sidecar,
                                sock,
                                state_t,
                                e_pack=e_pk_t,
                                loop_idx=r,
                                pinned=pinned_t.get(sock),
                                use_ckpt=False,
                            )
                            if r == 0:
                                pinned_t[sock] = dec

                if self.config.post_loop_rms_clamp > 0.0:
                    state_t = _apply_post_loop_rms_clamp(
                        state_t, p_rms_t, self.config.post_loop_rms_clamp
                    )
                loop_rms_sums[r] += float(
                    torch.sqrt(state_t.float().pow(2).mean(dim=-1) + 1e-6).mean().item()
                )
                loop_rms_cnts[r] += 1
                final_kvs_t = cur_kvs_t

            # Commit ONLY the final loop's KV into the fixed 4-layer Core KV cache!
            for c_idx in range(self.config.n_core):
                k_fin, v_fin = final_kvs_t[c_idx]
                core_kv[c_idx] = (
                    torch.cat((core_kv[c_idx][0], k_fin), dim=2),
                    torch.cat((core_kv[c_idx][1], v_fin), dim=2),
                )

            if lifecycle_on:
                state_t = self._apply_lifecycle_tap(
                    "tap2_final_core_exit",
                    state_t,
                    sidecar=sidecar,
                    e_pack=e_pk_t,
                    bus_mixer=bus_mixer,
                    tap_rms_out=None,
                )

            for d_idx, block in enumerate(self.coda):
                state_t, (k_new, v_new) = block(
                    state_t, cos_t, sin_t, kv_cache=coda_kv[d_idx], attn_mask=step_mask
                )
                coda_kv[d_idx] = (
                    torch.cat((coda_kv[d_idx][0], k_new), dim=2),
                    torch.cat((coda_kv[d_idx][1], v_new), dim=2),
                )
                if d_idx == (self.config.n_coda - 1):
                    if lifecycle_on:
                        state_t = self._apply_lifecycle_tap(
                            "tap3_late_coda",
                            state_t,
                            sidecar=sidecar,
                            e_pack=e_pk_t,
                            bus_mixer=bus_mixer,
                            tap_rms_out=None,
                        )
                    elif sidecar is not None and sidecar.has_socket("coda_final"):
                        state_t, _ = self._run_socket(
                            sidecar,
                            "coda_final",
                            state_t,
                            e_pack=e_pk_t,
                            loop_idx=0,
                            pinned=None,
                            use_ckpt=False,
                        )

            u_steps.append(self.w_out(self.final_norm(state_t)))

        u_out = torch.cat(u_steps, dim=1)
        h0_out = torch.cat(h0_steps, dim=1)
        per_loop_rms = [
            round(loop_rms_sums[r] / max(1, loop_rms_cnts[r]), 6) for r in range(max_r)
        ]
        p_rms_avg = prelude_rms_sum / max(1, seq_len)
        diag = {
            "mode": "sequential_committed_kv",
            "kv_layer_count": len(prelude_kv) + len(core_kv) + len(coda_kv),
            "cached_seq_len": int(core_kv[0][0].shape[2]),
            "prelude_rms": round(p_rms_avg, 6),
            "per_loop_rms": per_loop_rms,
            "rms_growth_ratio": (
                round(per_loop_rms[-1] / max(p_rms_avg, 1e-6), 6) if per_loop_rms else 1.0
            ),
        }
        return u_out, h0_out, diag

    def forward_logits(
        self,
        token_ids: torch.Tensor,
        *,
        num_loops: int = 2,
        sidecar: Optional[DualHookMoESidecar] = None,
        e_tier1: Optional[torch.Tensor] = None,
        e_pack: Optional[torch.Tensor] = None,
        grad_ckpt: Optional[bool] = None,
        use_committed_kv: Optional[bool] = None,
        truncated_bptt_k: Optional[int] = None,
        use_lifecycle_taps: Optional[bool] = None,
        eod_doc_masking: Optional[bool] = None,
        eod_attn_backend: Optional[str] = None,
        engram_dropout_p: Optional[float] = None,
        bus_mixer: Optional[Any] = None,
    ) -> torch.Tensor:
        u_out, _ = self.forward_hidden(
            token_ids,
            num_loops=num_loops,
            sidecar=sidecar,
            e_tier1=e_tier1,
            e_pack=e_pack,
            grad_ckpt=grad_ckpt,
            use_committed_kv=use_committed_kv,
            truncated_bptt_k=truncated_bptt_k,
            use_lifecycle_taps=use_lifecycle_taps,
            eod_doc_masking=eod_doc_masking,
            eod_attn_backend=eod_attn_backend,
            engram_dropout_p=engram_dropout_p,
            bus_mixer=bus_mixer,
        )
        return F.linear(u_out, self.embed_tokens.weight)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. True O(chunk_size * V) Chunked Factorized Cross-Entropy Loss
# ---------------------------------------------------------------------------


class _ChunkedFactorizedCELossFn(torch.autograd.Function):
    """Exact analytic chunked cross-entropy over tied ``embed_weight [V, d_emb]``.

    Saves ONLY ``(u_flat, embed_weight, t_flat, denom)`` once — ZERO ``[T, V]``
    or ``[chunk_size, V]`` logit tensors are ever retained in autograd VRAM.
    Backward recomputes one ``[chunk_size, V]`` chunk at a time in FP32 and
    frees it immediately, guaranteeing true O(chunk_size * V) peak memory.
    """

    @staticmethod
    def forward(
        ctx,
        u_flat: torch.Tensor,
        embed_weight: torch.Tensor,
        t_flat: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        n_tok = u_flat.shape[0]
        valid_total = (t_flat != ignore_index).sum()
        denom = valid_total.float().clamp(min=1.0)
        mm_dtype = torch.bfloat16 if u_flat.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.to(mm_dtype)

        loss_sum = torch.zeros((), dtype=torch.float32, device=u_flat.device)
        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                logits = F.linear(u_flat[start:end].to(mm_dtype), w_mm).float()
                loss_sum = loss_sum + F.cross_entropy(
                    logits, t_flat[start:end], ignore_index=ignore_index, reduction="sum"
                )

        ctx.save_for_backward(u_flat, embed_weight, t_flat, denom)
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        return loss_sum / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        u_flat, embed_weight, t_flat, denom = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        n_tok = u_flat.shape[0]

        need_u_grad = ctx.needs_input_grad[0]
        need_w_grad = ctx.needs_input_grad[1]
        grad_u = torch.zeros_like(u_flat) if need_u_grad else None
        grad_w_f32 = (
            torch.zeros(embed_weight.shape, dtype=torch.float32, device=embed_weight.device)
            if need_w_grad
            else None
        )

        scale = grad_output.float() / denom
        mm_dtype = torch.bfloat16 if u_flat.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.to(mm_dtype)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            u_c_mm = u_flat[start:end].to(mm_dtype)
            t_c = t_flat[start:end]
            valid = t_c != ignore_index
            logits = F.linear(u_c_mm, w_mm).float()  # [C, V] FP32 softmax stability
            probs = F.softmax(logits, dim=-1)
            safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
            # Subtract 1.0 at ground-truth target class for valid rows; zero out ignored rows.
            probs.scatter_add_(
                1,
                safe_t.unsqueeze(1),
                -valid.float().unsqueeze(1),
            )
            grad_logits_mm = (probs * (valid.float().unsqueeze(1) * scale)).to(mm_dtype)

            if need_u_grad and grad_u is not None:
                grad_u[start:end] = (grad_logits_mm @ w_mm).to(u_flat.dtype)
            if need_w_grad and grad_w_f32 is not None:
                grad_w_f32.add_((grad_logits_mm.transpose(0, 1) @ u_c_mm).float())

        grad_w = grad_w_f32.to(embed_weight.dtype) if grad_w_f32 is not None else None
        return grad_u, grad_w, None, None, None


def chunked_factorized_ce_loss(
    u_hidden: torch.Tensor,
    embed_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-safe chunked cross-entropy over factorized tied ``embed_weight [V, d_emb]``.

    Peak autograd memory is strictly bounded to ONE ``[chunk_size, V]`` buffer
    during backward (ZERO logit tensors saved in forward!), with a device-side
    denominator (no GPU-CPU sync stall).
    """
    u_flat = u_hidden.reshape(-1, u_hidden.shape[-1])
    t_flat = targets.reshape(-1).to(torch.int64)
    if u_flat.shape[0] == 0:
        return u_flat.sum() * 0.0

    return _ChunkedFactorizedCELossFn.apply(
        u_flat, embed_weight, t_flat, int(chunk_size), int(ignore_index)
    )
