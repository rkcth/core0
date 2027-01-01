# SPDX-License-Identifier: Apache-2.0
"""Phase 1A Drop-In Modules for RDNA 4 (gfx1201): Stock PyTorch OCP FP8 + Subspace-Split Muon.

Implements two cleanly isolated, composable Phase-1A building blocks for Core0-500M
and L0-Proxy training on AMD Radeon AI PRO R9700 (gfx1201):

  1. ``OCPFP8Linear`` & ``convert_trunk_to_ocp_fp8``:
     - Replaces ONLY the 4 fused trunk projections (``w_qkv``, ``w_o``, ``w_gate_up``,
       ``w_down``) inside ``FusedGroupedQueryAttention`` and ``FusedSwiGLUMLP`` across
       ``prelude``, ``core``, and ``coda`` blocks.
     - Uses native stock PyTorch ``torch._scaled_mm`` tensorwise OCP FP8 on CUDA/ROCm:
         * Forward:     ``X_e4m3 @ W_e4m3.T -> BF16`` (dynamic per-tensor amax, ±448.0)
         * Backward dX: ``dY_e5m2 @ W_e4m3  -> BF16`` (E5M2 ±57344.0 grad dynamic range)
         * Backward dW: ``dY_e4m3.T @ X_e4m3 -> FP32`` (clean FP32 weight grad accum;
           configurable ``dw_grad_dtype`` to compare E4M3 vs E5M2)
     - Preserves zero-copy Loop-1 Q-slice (``w_qkv.weight[:q_dim]``) in FP8 via
       ``OCPFP8FusedGroupedQueryAttention`` (subclass of ``FusedGroupedQueryAttention``)
       with ZERO renamed ``state_dict`` keys!
     - Strictly exempts ``embed_tokens``, ``w_in``, ``w_out`` (tied ``lm_head``),
       ``w_inj``, ``loop_gate_down``, ``loop_gate_up``, ``tier1_engram_proj``,
       ``tier1_engram_ctx_gate``, all ``RMSNorm``s, Engram tables, and biases in
       BF16/FP32.
     - Full ``torch.compile`` compatibility and deterministic CPU FP8-emulation
       fallback for CPU unit tests.

  2. ``SubspaceSplitMuon``:
     - Clean hybrid optimizer partitioning Core0 trunk parameters into:
         * Muon group: ONLY hidden 2D trunk weight matrices (``w_qkv``, ``w_o``,
           ``w_gate_up``, ``w_down`` — or unfused ``w_q/w_k/w_v/w_gate/w_up``).
           Splits ``w_qkv`` into ``(Q, K, V)`` and ``w_gate_up`` into ``(Gate, Up)``
           BEFORE 5-step Newton-Schulz (or Polar Express) orthogonalization so
           unrelated projection subspaces are NEVER mixed!
         * Batches equal-shaped subspace matrices with ``torch.bmm`` for high CU
           utilization on RDNA 4, scales each subspace update by Moonlight's
           RMS-matched ``0.2 * sqrt(max(M_s, N_s))``, with Nesterov momentum
           (default ``0.95``) and decoupled weight decay.
         * AdamW group: ``embed_tokens``, ``w_in``, ``w_out``, ``w_inj``,
           ``loop_gate_*``, ``tier1_engram_*``, all 1D RMSNorm weights, and biases
           (``beta2=0.95``, ``fused=True`` on CUDA/ROCm).
     - Full atomic ``state_dict()`` / ``load_state_dict()`` round-trip support for
       zero-loss ``SIGTERM`` resume.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    GroupedQueryAttention,
    RMSNorm,
    SwiGLUMLP,
    TransformerBlock,
    _apply_rope,
)
from core0_lab.rdna4_speedup.phase0_lossless import (
    FusedGroupedQueryAttention,
    FusedSwiGLUMLP,
)

# ---------------------------------------------------------------------------
# 1. Tensorwise OCP FP8 Quantization & Autograd Function (torch._scaled_mm)
# ---------------------------------------------------------------------------

OCP_E4M3_MAX: float = 448.0
OCP_E5M2_MAX: float = 57344.0
OCP_AMAX_CLAMP_MIN: float = 1e-12


def _fp8_max_for_dtype(dtype: torch.dtype) -> float:
    if dtype == torch.float8_e4m3fn:
        return OCP_E4M3_MAX
    if dtype == torch.float8_e5m2:
        return OCP_E5M2_MAX
    raise ValueError(f"Unsupported OCP FP8 dtype: {dtype}")


def quantize_tensorwise_fp8(
    x: torch.Tensor,
    fp8_dtype: torch.dtype,
    *,
    amax_clamp_min: float = OCP_AMAX_CLAMP_MIN,
    precomputed_amax: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-tensor OCP FP8 quantization returning ``(x_fp8, descale_f32[1])``.

    Uses ``amax = max(|x|).clamp(min=1e-12)`` and maps ``x`` into ``[-fmax, +fmax]``
    where ``fmax = 448.0`` (E4M3) or ``57344.0`` (E5M2). The returned ``scale``
    satisfies ``x ≈ x_fp8.float() * scale`` as expected by ``torch._scaled_mm``.
    """
    fmax = _fp8_max_for_dtype(fp8_dtype)
    if precomputed_amax is None:
        amax = x.detach().abs().amax().to(torch.float32).clamp(min=amax_clamp_min)
    else:
        amax = precomputed_amax.detach().to(torch.float32).clamp(min=amax_clamp_min)
    # Use 2D [1, 1] scale shape so BOTH hipBLASLt (eager/default) AND PyTorch Inductor
    # max-autotune Triton scaled_mm templates (which index scales with 2D symbols) work cleanly!
    scale = (amax / fmax).reshape(1, 1)
    inv_scale = fmax / amax
    q = (x.to(torch.float32) * inv_scale).clamp(-fmax, fmax).to(fp8_dtype)
    return q, scale


def _scaled_mm_or_cpu_emulate(
    a_fp8: torch.Tensor,
    b_fp8_colmajor: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """Invoke native hipBLASLt ``torch._scaled_mm`` on CUDA/ROCm, or exact FP8 math on CPU."""
    if a_fp8.is_cuda:
        m_dim, k_dim = a_fp8.shape
        k_b, n_dim = b_fp8_colmajor.shape
        if k_dim != k_b:
            raise ValueError(f"Inner dim mismatch: A={tuple(a_fp8.shape)} vs B={tuple(b_fp8_colmajor.shape)}")
        if (m_dim % 16) == 0 and (k_dim % 16) == 0 and (n_dim % 16) == 0:
            out = torch._scaled_mm(
                a_fp8,
                b_fp8_colmajor,
                scale_a,
                scale_b,
                out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
            )
            return out[0] if isinstance(out, tuple) else out
        # Non-multiple-of-16 fallback (e.g. tiny edge-case test shapes) using exact FP8 values.
        deq_a = a_fp8.to(torch.float32) * scale_a
        deq_b = b_fp8_colmajor.to(torch.float32) * scale_b
        return torch.mm(deq_a, deq_b).to(out_dtype)

    # Deterministic CPU FP8-emulated path (for CPU unit tests without GPU).
    deq_a = a_fp8.to(torch.float32) * scale_a
    deq_b = b_fp8_colmajor.to(torch.float32) * scale_b
    return torch.mm(deq_a, deq_b).to(out_dtype)


class _OCPFP8LinearFn(torch.autograd.Function):
    """Autograd Function for tensorwise OCP FP8 linear projection via ``torch._scaled_mm``.

    Layout contract (hipBLASLt requires A row-major [M, K], B col-major [K, N]):
      - Forward:  ``Y  = X_e4m3 [M, K] @ W_e4m3.t() [K, N] -> out_dtype``
      - Bwd dX:   ``dX = dY_e5m2 [M, N] @ (W_e4m3.t().contiguous()).t() [N, K] -> dx_dtype``
      - Bwd dW:   ``dW = dY_dw.t().contiguous() [N, M] @ (X_e4m3.t().contiguous()).t() [M, K] -> FP32``

    Saves 1-byte FP8 ``X_e4m3`` (halving saved linear activation VRAM vs BF16!) and
    ``W_e4m3`` + their 1-element FP32 scales for backward.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        dw_grad_dtype: torch.dtype,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_dtype = x.dtype
        w_dtype = weight.dtype
        k_dim = orig_shape[-1]
        n_dim = weight.shape[0]
        x_2d = x.reshape(-1, k_dim).contiguous()

        x_q, s_x = quantize_tensorwise_fp8(x_2d, torch.float8_e4m3fn)
        w_q, s_w = quantize_tensorwise_fp8(weight.contiguous(), torch.float8_e4m3fn)

        # Match AMP autocast output dtype (BF16/FP16 on CUDA/ROCm under autocast).
        if x.is_cuda and torch.is_autocast_enabled():
            fwd_out_dtype = torch.get_autocast_dtype("cuda")
        elif x.is_cuda and x_dtype in (torch.bfloat16, torch.float16):
            fwd_out_dtype = x_dtype
        else:
            fwd_out_dtype = x_dtype

        # W_q is [N, K] row-major -> W_q.t() is [K, N] col-major (stride(0) == 1).
        out_2d = _scaled_mm_or_cpu_emulate(
            x_q,
            w_q.t(),
            s_x,
            s_w,
            out_dtype=fwd_out_dtype,
            use_fast_accum=use_fast_accum,
        )

        ctx.save_for_backward(x_q, s_x, w_q, s_w)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x_dtype
        ctx.w_dtype = w_dtype
        ctx.dw_grad_dtype = dw_grad_dtype
        ctx.use_fast_accum = use_fast_accum
        return out_2d.reshape(*orig_shape[:-1], n_dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_q, s_x, w_q, s_w = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        # Compute amax of dY ONCE and reuse for both dX (E5M2) and dW (E4M3/E5M2)!
        amax_dy = dy_2d.detach().abs().amax().to(torch.float32).clamp(min=OCP_AMAX_CLAMP_MIN)

        dx = None
        if need_dx:
            dy_e5, s_dy_e5 = quantize_tensorwise_fp8(
                dy_2d, torch.float8_e5m2, precomputed_amax=amax_dy
            )
            # W_q is [N, K] row-major -> W_q.t().contiguous() is [K, N] row-major
            # -> .t() is [N, K] col-major (stride(0) == 1) as required by hipBLASLt!
            w_col = w_q.t().contiguous().t()
            # Avoid unsupported mixed E5M2xE4M3->FP32 when autocast produced BF16 dY.
            dx_mm_dtype = (
                torch.bfloat16
                if (dy_2d.is_cuda and (ctx.x_dtype == torch.bfloat16 or dy_2d.dtype == torch.bfloat16))
                else ctx.x_dtype
            )
            dx_2d = _scaled_mm_or_cpu_emulate(
                dy_e5,
                w_col,
                s_dy_e5,
                s_w,
                out_dtype=dx_mm_dtype,
                use_fast_accum=ctx.use_fast_accum,
            )
            dx = dx_2d.to(ctx.x_dtype).reshape(ctx.orig_shape)
        else:
            dy_e5 = None
            s_dy_e5 = None

        dw = None
        if need_dw:
            if ctx.dw_grad_dtype == torch.float8_e5m2 and dy_e5 is not None and s_dy_e5 is not None:
                dy_dw, s_dy_dw = dy_e5, s_dy_e5
            else:
                dy_dw, s_dy_dw = quantize_tensorwise_fp8(
                    dy_2d, ctx.dw_grad_dtype, precomputed_amax=amax_dy
                )
            # Transpose in 1-byte FP8 (half the memory traffic of BF16 transpose!):
            #   A = dy_dw.t().contiguous() : [N, M] row-major
            #   B = x_q.t().contiguous().t(): [M, K] col-major
            dy_dw_t = dy_dw.t().contiguous()
            x_col = x_q.t().contiguous().t()
            dw_f32 = _scaled_mm_or_cpu_emulate(
                dy_dw_t,
                x_col,
                s_dy_dw,
                s_x,
                out_dtype=torch.float32,
                use_fast_accum=ctx.use_fast_accum,
            )
            dw = dw_f32 if ctx.w_dtype == torch.float32 else dw_f32.to(ctx.w_dtype)

        return dx, dw, None, None


class OCPFP8Linear(nn.Module):
    """Drop-in bias-free Linear executing tensorwise OCP FP8 via ``torch._scaled_mm``.

    Keeps its master weight as ``self.weight`` (exact ``nn.Linear`` state_dict key!)
    and exposes ``forward_row_slice(x, row_end)`` so ``FusedGroupedQueryAttention``
    Loop-1 zero-copy Q-slicing (``w_qkv.weight[:q_dim]``) also executes in FP8.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dw_grad_dtype: torch.dtype = torch.float8_e4m3fn,
        use_fast_accum: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.dw_grad_dtype = dw_grad_dtype
        self.use_fast_accum = bool(use_fast_accum)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), device=device, dtype=dtype)
        )
        self.register_parameter("bias", None)
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        dw_grad_dtype: torch.dtype = torch.float8_e4m3fn,
        use_fast_accum: bool = False,
        share_param: bool = True,
    ) -> "OCPFP8Linear":
        if linear.bias is not None:
            raise ValueError("OCPFP8Linear only replaces bias-free trunk projections (bias=False)")
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.in_features = int(linear.in_features)
        mod.out_features = int(linear.out_features)
        mod.dw_grad_dtype = dw_grad_dtype
        mod.use_fast_accum = bool(use_fast_accum)
        if share_param:
            mod.weight = linear.weight
        else:
            mod.weight = nn.Parameter(
                linear.weight.detach().clone(), requires_grad=linear.weight.requires_grad
            )
        mod.register_parameter("bias", None)
        return mod

    def to_linear(self, *, share_param: bool = True) -> nn.Linear:
        if share_param:
            lin = nn.Linear(
                self.in_features,
                self.out_features,
                bias=False,
                device="meta",
                dtype=self.weight.dtype,
            )
            lin.weight = self.weight
            return lin
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=False,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            lin.weight.copy_(self.weight)
        lin.weight.requires_grad_(self.weight.requires_grad)
        return lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _OCPFP8LinearFn.apply(x, self.weight, self.dw_grad_dtype, self.use_fast_accum)

    def forward_row_slice(self, x: torch.Tensor, row_end: int) -> torch.Tensor:
        """Zero-copy contiguous row-major slice ``self.weight[:row_end]`` in OCP FP8."""
        w_slice = self.weight[:row_end]
        return _OCPFP8LinearFn.apply(x, w_slice, self.dw_grad_dtype, self.use_fast_accum)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias=False, dw_grad_dtype={self.dw_grad_dtype}, use_fast_accum={self.use_fast_accum}"
        )


class OCPFP8FusedGroupedQueryAttention(FusedGroupedQueryAttention):
    """``FusedGroupedQueryAttention`` subclass executing Loop-1 Q-slice in OCP FP8 too.

    Preserves ``isinstance(..., FusedGroupedQueryAttention) == True`` and 100%
    identical ``state_dict()`` keys (``w_qkv.weight``, ``w_o.weight``, ``q_norm.weight``,
    ``k_norm.weight``).
    """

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

        if kv_cache is not None or committed_kv is not None:
            return super().forward(
                x,
                cos,
                sin,
                shared_kv=shared_kv,
                attn_mask=attn_mask,
                committed_kv=committed_kv,
                doc_ids=doc_ids,
                kv_cache=kv_cache,
            )

        if shared_kv is not None:
            if isinstance(self.w_qkv, OCPFP8Linear):
                q_raw = self.w_qkv.forward_row_slice(x, self.q_dim)
            else:
                q_raw = F.linear(x, self.w_qkv.weight[: self.q_dim])
            q = self.q_norm(q_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2))
            q = _apply_rope(q, cos.to(q.dtype), sin.to(q.dtype))
            k, v = shared_kv
        else:
            qkv = self.w_qkv(x)
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = self.q_norm(q_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2))
            k = self.k_norm(k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2))
            v = v_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos.to(q.dtype), sin.to(q.dtype))
            k = _apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))

        kv_out = (k, v)
        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(
                q,
                k.to(q.dtype),
                v.to(q.dtype),
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=(self.num_groups > 1),
            )
        else:
            attn = F.scaled_dot_product_attention(
                q,
                k.to(q.dtype),
                v.to(q.dtype),
                is_causal=True,
                enable_gqa=(self.num_groups > 1),
            )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_dim)
        return self.w_o(attn), kv_out


def convert_trunk_to_ocp_fp8(
    model: Core0LoopedTrunk,
    *,
    inplace: bool = True,
    dw_grad_dtype: torch.dtype = torch.float8_e4m3fn,
    use_fast_accum: bool = False,
) -> Core0LoopedTrunk:
    """Replace ONLY ``w_qkv``, ``w_o``, ``w_gate_up``, ``w_down`` in fused trunk blocks with ``OCPFP8Linear``.

    Requires the trunk to be fused via ``FusedQKVGateUpAdapter.fuse_trunk`` first.
    Strictly preserves all sensitive layers (``embed_tokens``, ``w_in``, ``w_out``,
    ``w_inj``, ``loop_gate_*``, ``tier1_engram_*``, all ``RMSNorm``s) in BF16/FP32
    and preserves 100% identical ``state_dict`` parameter names.
    """
    target = model if inplace else copy.deepcopy(model)
    replaced = 0
    for block in target.modules():
        if not isinstance(block, TransformerBlock):
            continue
        if not isinstance(block.attn, FusedGroupedQueryAttention) or not isinstance(
            block.mlp, FusedSwiGLUMLP
        ):
            raise TypeError(
                "convert_trunk_to_ocp_fp8 requires fused blocks (call "
                "FusedQKVGateUpAdapter.fuse_trunk first!)"
            )

        attn = block.attn
        if isinstance(attn.w_qkv, nn.Linear):
            attn.w_qkv = OCPFP8Linear.from_linear(
                attn.w_qkv, dw_grad_dtype=dw_grad_dtype, use_fast_accum=use_fast_accum
            )
            replaced += 1
        if isinstance(attn.w_o, nn.Linear):
            attn.w_o = OCPFP8Linear.from_linear(
                attn.w_o, dw_grad_dtype=dw_grad_dtype, use_fast_accum=use_fast_accum
            )
            replaced += 1
        if not isinstance(attn, OCPFP8FusedGroupedQueryAttention):
            # Preserve exact object identity & state_dict keys while upgrading Loop-1 Q-slice to FP8.
            attn.__class__ = OCPFP8FusedGroupedQueryAttention

        mlp = block.mlp
        if isinstance(mlp.w_gate_up, nn.Linear):
            mlp.w_gate_up = OCPFP8Linear.from_linear(
                mlp.w_gate_up, dw_grad_dtype=dw_grad_dtype, use_fast_accum=use_fast_accum
            )
            replaced += 1
        if isinstance(mlp.w_down, nn.Linear):
            mlp.w_down = OCPFP8Linear.from_linear(
                mlp.w_down, dw_grad_dtype=dw_grad_dtype, use_fast_accum=use_fast_accum
            )
            replaced += 1

    if replaced == 0:
        raise RuntimeError("convert_trunk_to_ocp_fp8 replaced 0 linear layers!")
    return target


def revert_trunk_from_ocp_fp8(
    model: Core0LoopedTrunk,
    *,
    inplace: bool = True,
) -> Core0LoopedTrunk:
    """Restore plain ``nn.Linear`` + ``FusedGroupedQueryAttention`` (bit-identical weights)."""
    target = model if inplace else copy.deepcopy(model)
    for block in target.modules():
        if not isinstance(block, TransformerBlock):
            continue
        if isinstance(block.attn, FusedGroupedQueryAttention):
            if isinstance(block.attn.w_qkv, OCPFP8Linear):
                block.attn.w_qkv = block.attn.w_qkv.to_linear(share_param=True)
            if isinstance(block.attn.w_o, OCPFP8Linear):
                block.attn.w_o = block.attn.w_o.to_linear(share_param=True)
            if type(block.attn) is OCPFP8FusedGroupedQueryAttention:
                block.attn.__class__ = FusedGroupedQueryAttention
        if isinstance(block.mlp, FusedSwiGLUMLP):
            if isinstance(block.mlp.w_gate_up, OCPFP8Linear):
                block.mlp.w_gate_up = block.mlp.w_gate_up.to_linear(share_param=True)
            if isinstance(block.mlp.w_down, OCPFP8Linear):
                block.mlp.w_down = block.mlp.w_down.to_linear(share_param=True)
    return target


def verify_ocp_fp8_exemptions(trunk: Core0LoopedTrunk) -> Dict[str, Any]:
    """Audit that ONLY ``w_qkv``, ``w_o``, ``w_gate_up``, ``w_down`` use ``OCPFP8Linear``."""
    fp8_names: List[str] = []
    bf16_linear_names: List[str] = []
    allowed_suffixes = (".attn.w_qkv", ".attn.w_o", ".mlp.w_gate_up", ".mlp.w_down")
    for name, mod in trunk.named_modules():
        if isinstance(mod, OCPFP8Linear):
            if not name.endswith(allowed_suffixes):
                raise AssertionError(f"Sensitive layer illegally converted to OCPFP8Linear: {name}")
            fp8_names.append(name)
        elif isinstance(mod, nn.Linear):
            bf16_linear_names.append(name)

    expected_blocks = trunk.config.n_prelude + trunk.config.n_core + trunk.config.n_coda
    expected_fp8 = 4 * expected_blocks
    if len(fp8_names) != expected_fp8:
        raise AssertionError(
            f"Expected exactly {expected_fp8} OCPFP8Linear modules, found {len(fp8_names)}"
        )
    for sensitive in ("embed_tokens", "w_in", "w_out", "w_inj", "loop_gate_down", "loop_gate_up", "tier1_engram_proj"):
        sub = getattr(trunk, sensitive, None)
        if sub is not None and isinstance(sub, OCPFP8Linear):
            raise AssertionError(f"Sensitive module {sensitive} must stay BF16/FP32!")
    if getattr(trunk, "tier1_engram_ctx_gate", None) is not None:
        if isinstance(trunk.tier1_engram_ctx_gate, OCPFP8Linear):
            raise AssertionError("tier1_engram_ctx_gate must stay BF16/FP32!")

    return {
        "fp8_module_count": len(fp8_names),
        "bf16_exempt_linear_count": len(bf16_linear_names),
        "bf16_exempt_linears": bf16_linear_names,
    }


# ---------------------------------------------------------------------------
# 2. Newton-Schulz / Polar Express Batched Orthogonalization
# ---------------------------------------------------------------------------

# Standard Keller Jordan / Moonlight 5-step quintic Newton-Schulz coefficients.
NS5_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
)

# 5-step Polar Express polynomial schedule (Amsel et al., 2025, safety-factor damped).
POLAR_EXPRESS_5_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def orthogonalize_batch_2d(
    mats: torch.Tensor,
    *,
    ns_steps: int = 5,
    ortho_method: str = "ns5",
    eps: float = 1e-7,
    ns_dtype: Optional[torch.dtype] = None,
    already_normalized: bool = False,
) -> torch.Tensor:
    """Orthogonalize a batch of 2D matrices ``[B, M, N]`` independently via ``torch.bmm``.

    Automatically transposes tall matrices (``M > N``) so the Gram matrix ``A = X @ X^T``
    always has minimal dimension ``min(M, N) x min(M, N)``, computes Frobenius norms
    in FP32 BEFORE casting to BF16 (applying the mandatory ``1.02`` spectral safety
    factor for ``polar_express``), and runs matrix iterations in BF16 on CUDA/ROCm
    (or FP32 on CPU by default).
    """
    if mats.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, M, N], got shape {tuple(mats.shape)}")
    ns_steps_int = int(ns_steps)
    if ns_steps_int < 1:
        raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
    if ortho_method == "ns5":
        coeffs = ((3.4445, -4.7750, 2.0315),) * ns_steps_int
        safety_factor = 1.0
    elif ortho_method == "polar_express":
        if ns_steps_int != len(POLAR_EXPRESS_5_COEFFS):
            raise ValueError(
                f"polar_express requires ns_steps == {len(POLAR_EXPRESS_5_COEFFS)}, got {ns_steps}"
            )
        coeffs = POLAR_EXPRESS_5_COEFFS
        safety_factor = 1.02
    else:
        raise ValueError(f"Unknown ortho_method={ortho_method!r}; expected 'ns5' or 'polar_express'")

    compute_dtype = ns_dtype
    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if mats.is_cuda else torch.float32

    if already_normalized:
        x = mats.to(compute_dtype)
    else:
        x_f32 = mats.to(torch.float32)
        norms = (x_f32.norm(dim=(-2, -1), keepdim=True) * safety_factor).clamp(min=eps)
        x = (x_f32 / norms).to(compute_dtype)
        del x_f32

    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(-2, -1).contiguous()

    for a_i, b_i, c_i in coeffs:
        a = torch.bmm(x, x.transpose(-2, -1))
        b = b_i * a + c_i * torch.bmm(a, a)
        x = a_i * x + torch.bmm(b, x)

    if transposed:
        x = x.transpose(-2, -1)
    return x


# ---------------------------------------------------------------------------
# 3. SubspaceSplitMuon Hybrid Optimizer (Muon 2D Trunk + Fused AdamW Rest)
# ---------------------------------------------------------------------------


def _rms_matched_scale(rows: int, cols: int) -> float:
    """Moonlight / Keller Jordan RMS-matched scaling ``0.2 * sqrt(max(M, N))``."""
    return 0.2 * math.sqrt(float(max(rows, cols)))


def partition_trunk_for_muon(
    trunk: Core0LoopedTrunk,
    *,
    no_decay_embed_and_norms: bool = False,
) -> Tuple[List[Tuple[nn.Parameter, Optional[Tuple[int, ...]], str]], List[nn.Parameter], List[nn.Parameter]]:
    """Partition trainable trunk parameters into ``(muon_specs, adamw_decay, adamw_nodecay)``.

    Muon specs are ``(param, subspace_splits_or_None, name)`` covering ONLY hidden
    2D trunk projections:
      - ``w_qkv``     -> split cleanly into ``(q_dim, kv_dim, kv_dim)`` along dim=0
      - ``w_gate_up`` -> split cleanly into ``(d_ff, d_ff)`` along dim=0
      - ``w_o``, ``w_down`` (and unfused ``w_q/w_k/w_v/w_gate/w_up``) -> ``None``

    Every other trainable parameter (``embed_tokens``, ``w_in``, ``w_out``,
    ``w_inj``, ``loop_gate_*``, ``tier1_engram_*``, ``loop_phase_adarms.*``,
    ``prelude_anchor_proj.*``, all 1D ``RMSNorm``s, biases) goes strictly into
    the AdamW groups. When ``no_decay_embed_and_norms=True`` (Carbon Audit 17
    Phase-2 hygiene), ``embed_tokens``, all ``RMSNorm``/``AdaRMSNorm`` params,
    biases, and 1D params are strictly placed in ``adamw_nodecay`` (``wd = 0.0``).
    """
    muon_specs_by_id: Dict[int, Tuple[nn.Parameter, Optional[Tuple[int, ...]], str]] = {}
    ptr_to_name = {id(p): n for n, p in trunk.named_parameters()}

    for block in trunk.modules():
        if not isinstance(block, TransformerBlock):
            continue
        attn = block.attn
        if isinstance(attn, FusedGroupedQueryAttention):
            p_qkv = attn.w_qkv.weight
            if p_qkv.requires_grad:
                muon_specs_by_id[id(p_qkv)] = (
                    p_qkv,
                    (int(attn.q_dim), int(attn.kv_dim), int(attn.kv_dim)),
                    ptr_to_name[id(p_qkv)],
                )
            p_o = attn.w_o.weight
            if p_o.requires_grad:
                muon_specs_by_id[id(p_o)] = (p_o, None, ptr_to_name[id(p_o)])
        elif isinstance(attn, GroupedQueryAttention):
            for lin in (attn.w_q, attn.w_k, attn.w_v, attn.w_o):
                if lin.weight.requires_grad:
                    muon_specs_by_id[id(lin.weight)] = (lin.weight, None, ptr_to_name[id(lin.weight)])

        mlp = block.mlp
        if isinstance(mlp, FusedSwiGLUMLP):
            p_gu = mlp.w_gate_up.weight
            if p_gu.requires_grad:
                muon_specs_by_id[id(p_gu)] = (
                    p_gu,
                    (int(mlp.d_ff), int(mlp.d_ff)),
                    ptr_to_name[id(p_gu)],
                )
            p_d = mlp.w_down.weight
            if p_d.requires_grad:
                muon_specs_by_id[id(p_d)] = (p_d, None, ptr_to_name[id(p_d)])
        elif isinstance(mlp, SwiGLUMLP):
            for lin in (mlp.w_gate, mlp.w_up, mlp.w_down):
                if lin.weight.requires_grad:
                    muon_specs_by_id[id(lin.weight)] = (lin.weight, None, ptr_to_name[id(lin.weight)])

    # Preserve canonical named_parameters() traversal order for determinism.
    muon_specs: List[Tuple[nn.Parameter, Optional[Tuple[int, ...]], str]] = []
    adamw_decay: List[nn.Parameter] = []
    adamw_nodecay: List[nn.Parameter] = []
    for name, p in trunk.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        lname = name.lower()
        if pid in muon_specs_by_id:
            muon_specs.append(muon_specs_by_id[pid])
        elif no_decay_embed_and_norms and (
            p.ndim < 2
            or "embed_tokens" in lname
            or "norm" in lname
            or "adarms" in lname
            or "bias" in lname
        ):
            adamw_nodecay.append(p)
        elif p.ndim >= 2 and "norm" not in lname and "adarms" not in lname and "bias" not in lname:
            adamw_decay.append(p)
        else:
            adamw_nodecay.append(p)

    return muon_specs, adamw_decay, adamw_nodecay


class SubspaceSplitMuon(torch.optim.Optimizer):
    """Hybrid Muon (Subspace-Split 2D Trunk Matrices) + Fused AdamW (Embeddings/Head/Norms/Gates).

    Key invariants:
      - ``w_qkv`` is ALWAYS split into ``(Q, K, V)`` and ``w_gate_up`` into ``(Gate, Up)``
        before Newton-Schulz orthogonalization — NEVER jointly orthogonalized!
      - Each orthogonalized subspace ``[M_s, N_s]`` is scaled by
        ``0.2 * sqrt(max(M_s, N_s))`` (Moonlight RMS-matched scaling).
      - Uses Nesterov momentum (default ``0.95``) and decoupled weight decay.
      - Internal ``torch.optim.AdamW(fused=True)`` handles all non-Muon parameters
        (``embed_tokens``, ``w_in``, ``w_out``, ``w_inj``, ``loop_gate_*``,
        ``tier1_engram_*``, 1D RMSNorms, biases) with pinned ``beta2=0.95``.
      - Complete ``state_dict()`` / ``load_state_dict()`` serialization of BOTH Muon
        and AdamW state for exact ``SIGTERM`` stop/resume.
    """

    def __init__(
        self,
        muon_specs: Sequence[Tuple[nn.Parameter, Optional[Tuple[int, ...]], str]],
        *,
        adamw_decay_params: Sequence[nn.Parameter] = (),
        adamw_nodecay_params: Sequence[nn.Parameter] = (),
        muon_lr: float = 0.003,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_weight_decay: float = 0.1,
        ns_steps: int = 5,
        ortho_method: str = "ns5",
        ns_eps: float = 1e-7,
        ns_dtype: Optional[torch.dtype] = None,
        adamw_lr: float = 6e-4,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.1,
        use_fused_adamw: Optional[bool] = None,
    ) -> None:
        if not muon_specs:
            raise ValueError("SubspaceSplitMuon requires at least one Muon parameter")
        if muon_lr < 0.0 or adamw_lr < 0.0:
            raise ValueError("Learning rates must be non-negative")
        if not (0.0 <= muon_momentum < 1.0):
            raise ValueError(f"muon_momentum must be in [0, 1), got {muon_momentum}")

        muon_params: List[nn.Parameter] = []
        self._param_splits: Dict[int, Optional[Tuple[int, ...]]] = {}
        self._param_names: Dict[int, str] = {}
        for p, splits, name in muon_specs:
            if p.ndim != 2:
                raise ValueError(f"Muon parameter {name!r} must be 2D, got shape {tuple(p.shape)}")
            if splits is not None:
                if sum(splits) != int(p.shape[0]):
                    raise ValueError(
                        f"Subspace splits {splits} do not sum to rows {p.shape[0]} for {name!r}"
                    )
                if any(s <= 0 for s in splits):
                    raise ValueError(f"All subspace splits must be > 0, got {splits} for {name!r}")
            muon_params.append(p)
            self._param_splits[id(p)] = tuple(int(s) for s in splits) if splits is not None else None
            self._param_names[id(p)] = str(name)

        self.ns_dtype = ns_dtype
        self.base_muon_lr = float(muon_lr)
        self.base_adamw_lr = float(adamw_lr)

        defaults = dict(
            lr=float(muon_lr),
            initial_lr=float(muon_lr),
            momentum=float(muon_momentum),
            nesterov=bool(muon_nesterov),
            weight_decay=float(muon_weight_decay),
            ns_steps=int(ns_steps),
            ortho_method=str(ortho_method),
            eps=float(ns_eps),
        )
        super().__init__([{"params": muon_params}], defaults)

        # Build internal AdamW for all non-Muon parameters (embeddings, lm_head, norms, gates, biases).
        adamw_groups: List[Dict[str, Any]] = []
        decay_list = [p for p in adamw_decay_params if p.requires_grad]
        nodecay_list = [p for p in adamw_nodecay_params if p.requires_grad]
        if decay_list:
            adamw_groups.append(
                {
                    "params": decay_list,
                    "weight_decay": float(adamw_weight_decay),
                    "initial_lr": float(adamw_lr),
                }
            )
        if nodecay_list:
            adamw_groups.append(
                {
                    "params": nodecay_list,
                    "weight_decay": 0.0,
                    "initial_lr": float(adamw_lr),
                }
            )

        if adamw_groups:
            sample_dev = adamw_groups[0]["params"][0].device
            want_fused = (sample_dev.type == "cuda") if use_fused_adamw is None else bool(use_fused_adamw)
            adamw_kwargs: Dict[str, Any] = {
                "lr": float(adamw_lr),
                "betas": tuple(float(b) for b in adamw_betas),
                "eps": float(adamw_eps),
            }
            if want_fused and sample_dev.type == "cuda":
                adamw_kwargs["fused"] = True
            self._adamw: Optional[torch.optim.AdamW] = torch.optim.AdamW(adamw_groups, **adamw_kwargs)
        else:
            self._adamw = None

    @classmethod
    def from_trunk(
        cls,
        trunk: Core0LoopedTrunk,
        *,
        muon_lr: float = 0.003,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_weight_decay: float = 0.1,
        ns_steps: int = 5,
        ortho_method: str = "ns5",
        ns_eps: float = 1e-7,
        ns_dtype: Optional[torch.dtype] = None,
        adamw_lr: float = 6e-4,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.1,
        use_fused_adamw: Optional[bool] = None,
        no_decay_embed_and_norms: bool = False,
    ) -> "SubspaceSplitMuon":
        muon_specs, adamw_decay, adamw_nodecay = partition_trunk_for_muon(
            trunk, no_decay_embed_and_norms=no_decay_embed_and_norms
        )
        return cls(
            muon_specs,
            adamw_decay_params=adamw_decay,
            adamw_nodecay_params=adamw_nodecay,
            muon_lr=muon_lr,
            muon_momentum=muon_momentum,
            muon_nesterov=muon_nesterov,
            muon_weight_decay=muon_weight_decay,
            ns_steps=ns_steps,
            ortho_method=ortho_method,
            ns_eps=ns_eps,
            ns_dtype=ns_dtype,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            adamw_weight_decay=adamw_weight_decay,
            use_fused_adamw=use_fused_adamw,
        )

    def set_lr_scale(self, lr_mult: float) -> Tuple[float, float]:
        """Scale BOTH Muon and AdamW learning rates by ``lr_mult`` cleanly."""
        m_lr = self.base_muon_lr * float(lr_mult)
        a_lr = self.base_adamw_lr * float(lr_mult)
        for pg in self.param_groups:
            pg["lr"] = m_lr
        if self._adamw is not None:
            for pg in self._adamw.param_groups:
                pg["lr"] = a_lr
        return m_lr, a_lr

    def set_lrs(self, *, muon_lr: float, adamw_lr: float) -> None:
        for pg in self.param_groups:
            pg["lr"] = float(muon_lr)
        if self._adamw is not None:
            for pg in self._adamw.param_groups:
                pg["lr"] = float(adamw_lr)

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)

    def summary(self) -> Dict[str, Any]:
        muon_params = sum(p.numel() for g in self.param_groups for p in g["params"])
        muon_tensors = sum(len(g["params"]) for g in self.param_groups)
        subspace_count = 0
        for g in self.param_groups:
            for p in g["params"]:
                sp = self._param_splits.get(id(p))
                subspace_count += len(sp) if sp is not None else 1
        adamw_params = (
            sum(p.numel() for g in self._adamw.param_groups for p in g["params"])
            if self._adamw is not None
            else 0
        )
        adamw_tensors = (
            sum(len(g["params"]) for g in self._adamw.param_groups)
            if self._adamw is not None
            else 0
        )
        return {
            "muon_param_count": int(muon_params),
            "muon_tensor_count": int(muon_tensors),
            "muon_subspace_count": int(subspace_count),
            "adamw_param_count": int(adamw_params),
            "adamw_tensor_count": int(adamw_tensors),
            "base_muon_lr": self.base_muon_lr,
            "base_adamw_lr": self.base_adamw_lr,
        }

    def state_dict(self) -> Dict[str, Any]:  # type: ignore[override]
        return {
            "schema": "subspace_split_muon_v1",
            "base_muon_lr": self.base_muon_lr,
            "base_adamw_lr": self.base_adamw_lr,
            "muon": super().state_dict(),
            "adamw": self._adamw.state_dict() if self._adamw is not None else None,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:  # type: ignore[override]
        if state_dict.get("schema") != "subspace_split_muon_v1":
            raise ValueError(f"Unsupported SubspaceSplitMuon state_dict schema: {state_dict.get('schema')!r}")
        self.base_muon_lr = float(state_dict["base_muon_lr"])
        self.base_adamw_lr = float(state_dict["base_adamw_lr"])
        super().load_state_dict(state_dict["muon"])
        # Preserve FP32 momentum_buffer precision even when parameters are BF16/FP16
        # (torch.optim.Optimizer.load_state_dict casts floating state tensors to p.dtype).
        for st in self.state.values():
            buf = st.get("momentum_buffer")
            if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                st["momentum_buffer"] = buf.to(dtype=torch.float32)
        if self._adamw is not None:
            if state_dict.get("adamw") is None:
                raise ValueError("Missing adamw state in SubspaceSplitMuon checkpoint")
            self._adamw.load_state_dict(state_dict["adamw"])
        elif state_dict.get("adamw") is not None:
            raise ValueError("Checkpoint contains adamw state but this optimizer has no AdamW params")

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # 1. Subspace-Split Muon update on 2D hidden trunk projections
        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            ortho_method = str(group["ortho_method"])
            eps = float(group["eps"])

            # Collect all subspace slices grouped by (device, M_s, N_s) for batched bmm NS5!
            shape_buckets: Dict[
                Tuple[torch.device, int, int],
                List[Tuple[nn.Parameter, int, int, torch.Tensor]],
            ] = defaultdict(list)
            touched_params: List[nn.Parameter] = []

            # Pre-normalize each subspace slice in FP32 immediately and store in compact
            # compute_dtype (BF16 on GPU) so peak transient VRAM stays minimal (<0.9 GiB
            # on Core0-500M instead of ~3.5 GiB FP32 copies!).
            safety_factor = 1.02 if ortho_method == "polar_express" else 1.0
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SubspaceSplitMuon does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1

                buf: torch.Tensor = state["momentum_buffer"]
                g_f32 = grad.to(torch.float32)
                # Standard Keller Jordan momentum: buf <- momentum * buf + g; u <- g + momentum * buf
                # Avoids (1 - momentum) shrinkage before Frobenius norm clamp!
                buf.mul_(momentum).add_(g_f32)
                u_f32 = g_f32.add(buf, alpha=momentum) if nesterov else buf

                compute_dt = (
                    self.ns_dtype
                    if self.ns_dtype is not None
                    else (torch.bfloat16 if p.is_cuda else torch.float32)
                )
                touched_params.append(p)
                splits = self._param_splits.get(id(p))
                if splits is None:
                    rows, cols = int(u_f32.shape[0]), int(u_f32.shape[1])
                    norm_val = (u_f32.norm() * safety_factor).clamp(min=eps)
                    u_norm = (u_f32 / norm_val).to(compute_dt)
                    shape_buckets[(p.device, rows, cols)].append((p, 0, rows, u_norm))
                else:
                    row_off = 0
                    for s_len in splits:
                        sub_u = u_f32[row_off : row_off + s_len]
                        cols = int(sub_u.shape[1])
                        norm_val = (sub_u.norm() * safety_factor).clamp(min=eps)
                        u_norm = (sub_u / norm_val).to(compute_dt)
                        shape_buckets[(p.device, s_len, cols)].append((p, row_off, row_off + s_len, u_norm))
                        row_off += s_len
                del g_f32, u_f32

            decay_factor = 1.0 - lr * wd
            # Run batched Newton-Schulz / Polar Express per unique subspace shape and apply
            # fused decoupled weight decay + RMS-matched step (safe for both FP32 & BF16 weights!).
            for (_dev, rows, cols), entries in list(shape_buckets.items()):
                stacked = torch.stack([e[3] for e in entries], dim=0)
                orth_batch = orthogonalize_batch_2d(
                    stacked,
                    ns_steps=ns_steps,
                    ortho_method=ortho_method,
                    eps=eps,
                    ns_dtype=self.ns_dtype,
                    already_normalized=True,
                )
                rms_scale = _rms_matched_scale(rows, cols)
                eff_alpha = -lr * rms_scale
                for idx, (p, r0, r1, _sub_u) in enumerate(entries):
                    upd = orth_batch[idx]
                    if p.dtype == torch.float32:
                        if wd != 0.0 and lr != 0.0:
                            p[r0:r1].mul_(decay_factor)
                        p[r0:r1].add_(upd.to(torch.float32), alpha=eff_alpha)
                    else:
                        # Fuse decay + update in FP32 so tiny lr*wd never rounds to no-op in BF16!
                        p_slice_f32 = p[r0:r1].to(torch.float32)
                        if wd != 0.0 and lr != 0.0:
                            p_slice_f32.mul_(decay_factor)
                        p_slice_f32.add_(upd.to(torch.float32), alpha=eff_alpha)
                        p[r0:r1].copy_(p_slice_f32.to(p.dtype))
                del stacked, orth_batch
                shape_buckets.pop((_dev, rows, cols), None)

        # 2. Fused AdamW update on embeddings, lm_head, 1D norms, gates, biases
        if self._adamw is not None:
            self._adamw.step()

        return loss


__all__ = [
    "NS5_COEFFS",
    "OCP_AMAX_CLAMP_MIN",
    "OCP_E4M3_MAX",
    "OCP_E5M2_MAX",
    "OCPFP8FusedGroupedQueryAttention",
    "OCPFP8Linear",
    "POLAR_EXPRESS_5_COEFFS",
    "SubspaceSplitMuon",
    "convert_trunk_to_ocp_fp8",
    "orthogonalize_batch_2d",
    "partition_trunk_for_muon",
    "quantize_tensorwise_fp8",
    "revert_trunk_from_ocp_fp8",
    "verify_ocp_fp8_exemptions",
]
