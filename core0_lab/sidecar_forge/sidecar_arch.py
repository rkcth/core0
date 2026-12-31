# SPDX-License-Identifier: Apache-2.0
"""Core 0 Sidecar Pack-Forge Architecture, Tier-2 Cartridge Algebra & Stranger SDK Contract.

100% open-source (Apache-2.0) building blocks for independent Core0-500M sidecar
training on portable CUDA (4x RTX 3090 sm_86) and ROCm (2x R9700 gfx1201) rigs:

  1. ``SidecarPackConfig`` & Verified Presets (Core0 Bus ABI v1, H=2,304, 3 Core + 1 Coda):
       - ``228m_a28m``       : Per-language/domain specialist (228.12M total / 28.31M active
                               expert params / 29.94M active total, ~125 MB Q4 VRAM).
       - ``1_5b_a100m``      : Flagship Coding/STEM MoE sidecar (64E top-4, d_ff=896,
                               1.588B total / 99.09M active expert / 101.16M active total,
                               ~873 MB Q4 VRAM, aux-loss-free LB biases, zero-init w_down).
       - ``core1_2_2b_a350m``: Deferred additive Core 1 reasoning co-socket (32E top-5,
                               d_ff=2560, 2.267B total / 353.89M active expert / 355.69M
                               active total, dedicated additive co-socket that NEVER competes
                               in domain-pack softmax, optional scalar abstinence gate).
       - ``tiny_cpu_test``   : Fast compact preset for CPU & 4-rank gloo CI tests.
  2. ``Tier2CartridgeEngram`` (Locked Gate E4a 2x16d, 2,097,152 rows/head = 161.1 MiB INT4):
       - Dedicated shared frozen ``w_up_t2 = Orthogonal(gain=8.0)`` Layer-2 projection
         (NEVER reuses ``trunk.tier1_engram_proj``!).
       - Carbon INT8-master + SplitMix64 counter-based SR + FP32 EMA-RMSProp (default),
         optional 2-bit saturating Bloom>=3 admission, optional ``--small-corpus-mode``
         Hybrid frequency damping (k=8, shrink=0.005), and deterministic multi-rank DDP
         sparse gradient + hit-count synchronization.
       - Native Zero-Router Linear Cartridge Algebra (``merge_cartridges`` &
         ``unlearn_cartridge``) + Radiance symmetric INT4 (16 B/32d) export & round-trip.
  3. ``StrangerSDKRegularizer`` (Carbon + Ergo Multi-Sidecar Bus Contract):
       - Per-socket self-dropout (p_drop=0.20 train, bit-exact identity eval).
       - Span-correlated foreign residual & prior-token KV perturbation injector
         (p_interf=0.50, bounded RMS <= 0.30, orthogonal to h, zeroed on BOS/headers).
       - Graduated ``BusRMSClamp`` ([0.30, 0.35, 0.50, 0.65]) + <bos>/system-header mask.
       - ``calibrate_mount_profile()``: Zero-trust host-side mount calibration extracting
         U_{1,16} hub PCs on a neutral probe, whitening Socket-1 LSE scores, and calibrating
         (tau_p, sigma_p) for exact FPR = 2.0%.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from core0_lab.pack_forge.engram_multihead import (
    BloomAdmissionFilter,
    MultiHeadEngramTable,
    _MASK63,
    _splitmix64_mix,
    _stateless_uniform_01,
    _to_i64,
    _validate_fp16_scales,
    canonicalize_token_ids,
    damped_rms_norm,
    dequantize_int4_packed,
    hash_ngram_keys,
    quantize_int4_packed,
)
from core0_lab.pack_forge.rezero_moe_sidecar import (
    Core0BusABI,
    DualHookMoESidecar,
    RoutingDecision,
    SidecarConfig,
)
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk
from core0_lab.rdna4_speedup.phase0_lossless import (
    HeadParallelArmF3Engram,
    kahan_fp32_segment_reduce,
    vectorized_bos_sys_mask_tensor,
)
from core0_lab.tandem_wsd.bus_v31 import bus_rms_clamp

# Locked Gate E4a & OD-HCB constants
DEFAULT_TIER2_W_UP_SEED: int = 20260401
DEFAULT_TIER2_W_UP_GAIN: float = 8.0
DEFAULT_GRADUATED_CLAMPS: Tuple[float, float, float, float] = (0.30, 0.35, 0.50, 0.65)
CORE0_SOCKET_ORDER: Tuple[str, str, str, str] = ("core_l2", "core_l3", "core_l4", "coda_final")


# ---------------------------------------------------------------------------
# 1. Sidecar Pack Config & Verified Presets
# ---------------------------------------------------------------------------


@dataclass
class SidecarPackConfig:
    """Complete configuration for a Core0 Bus ABI v1 MoE Sidecar + Tier-2 Engram Pack."""

    name: str = "228m_a28m"
    abi: Core0BusABI = field(default_factory=Core0BusABI.core0_500m)
    num_experts: int = 16
    top_k: int = 2
    d_ff: int = 512
    # Hard Carbon P0-2 & P0-5 invariants:
    fixed_alpha: float = 1.0
    wing_dropout: float = 0.0
    loop_pinned_routing: bool = True
    use_engram_context_gate: bool = False
    engram_num_subheads: int = 20
    qat_enabled: bool = False
    qat_group_size: int = 128
    # OD-HCB multi-sidecar bus contract:
    graduated_clamp_taus: Tuple[float, float, float, float] = DEFAULT_GRADUATED_CLAMPS
    is_additive_cosocket: bool = False  # True ONLY for Core 1 reasoning co-socket
    use_scalar_abstinence_gate: bool = False  # Optional <40 KB Core 1 scalar gate
    # Locked Gate E4a Tier-2 Cartridge Engram (2x16d, 2.09M rows/head = 161.1 MiB INT4):
    enable_tier2_engram: bool = True
    tier2_num_heads: int = 2
    tier2_head_dim: int = 16
    tier2_rows_per_head: int = 2_097_152
    tier2_w_up_gain: float = DEFAULT_TIER2_W_UP_GAIN
    tier2_w_up_seed: int = DEFAULT_TIER2_W_UP_SEED
    tier2_damped_rms_c: float = 1.0
    tier2_use_bloom: bool = False
    tier2_bloom_counters: int = 1 << 25  # 33.55M 2-bit counters = 8 MiB/order
    tier2_bloom_hashes: int = 3
    tier2_bloom_threshold: int = 3
    small_corpus_mode: bool = False  # Opt-in Hybrid (k=8, shrink=0.005)
    small_corpus_freq_damp_k: float = 8.0
    small_corpus_prox_shrink: float = 0.005

    def __post_init__(self) -> None:
        if self.fixed_alpha != 1.0:
            raise ValueError(f"fixed_alpha must be 1.0 (Carbon P0-2), got {self.fixed_alpha}")
        if self.wing_dropout != 0.0:
            raise ValueError(f"wing_dropout must be 0.0 (Carbon P0-5), got {self.wing_dropout}")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(f"top_k={self.top_k} must be in [1, num_experts={self.num_experts}]")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be > 0, got {self.d_ff}")
        if len(self.graduated_clamp_taus) != len(self.abi.all_sockets):
            raise ValueError(
                f"graduated_clamp_taus length {len(self.graduated_clamp_taus)} != "
                f"num sockets {len(self.abi.all_sockets)}"
            )
        if any(t <= 0.0 for t in self.graduated_clamp_taus):
            raise ValueError(f"All graduated_clamp_taus must be > 0, got {self.graduated_clamp_taus}")
        if self.enable_tier2_engram:
            order_dim = self.tier2_num_heads * self.tier2_head_dim
            if 5 * order_dim != self.abi.engram_dim:
                raise ValueError(
                    f"Tier-2 geometry {self.tier2_num_heads}x{self.tier2_head_dim}d gives "
                    f"5*{order_dim}={5 * order_dim}d != ABI engram_dim={self.abi.engram_dim}d"
                )
            if self.tier2_head_dim % 2 != 0:
                raise ValueError(f"tier2_head_dim must be even for INT4 packing, got {self.tier2_head_dim}")
            if self.tier2_rows_per_head <= 0:
                raise ValueError(f"tier2_rows_per_head must be > 0, got {self.tier2_rows_per_head}")

    def to_sidecar_config(self) -> SidecarConfig:
        return SidecarConfig(
            abi=self.abi,
            num_experts=self.num_experts,
            top_k=self.top_k,
            d_ff=self.d_ff,
            fixed_alpha=self.fixed_alpha,
            wing_dropout=self.wing_dropout,
            loop_pinned_routing=self.loop_pinned_routing,
            use_engram_context_gate=self.use_engram_context_gate,
            engram_num_subheads=self.engram_num_subheads,
            qat_enabled=self.qat_enabled,
            qat_group_size=self.qat_group_size,
        )

    def socket_clamp_map(self) -> Dict[str, float]:
        return {
            sock: float(tau)
            for sock, tau in zip(self.abi.all_sockets, self.graduated_clamp_taus)
        }

    def expected_param_summary(self) -> Dict[str, Any]:
        """Analytically compute exact MoE sidecar parameter counts & Q4 VRAM footprint."""
        h = self.abi.hidden_size
        n_sock = len(self.abi.all_sockets)
        per_expert = 3 * h * self.d_ff
        total_expert = n_sock * self.num_experts * per_expert
        active_expert = n_sock * self.top_k * per_expert

        # Per socket non-expert: norm (H) + router (E*H) + w_up_engram (H*engram_dim)
        non_expert_per_sock = h + (self.num_experts * h) + (h * self.abi.engram_dim)
        if self.use_engram_context_gate:
            non_expert_per_sock += (h * self.engram_num_subheads) + self.engram_num_subheads
        if self.use_scalar_abstinence_gate:
            # Scalar abstinence gate: w_h (H) + w_delta (H) + bias (1)
            non_expert_per_sock += (2 * h) + 1

        non_expert_total = n_sock * non_expert_per_sock
        total_params = total_expert + non_expert_total
        active_total = active_expert + non_expert_total
        # Radiance Q4 group-128: 0.5 B/param + 2 B/128 params scale (~0.5156 B) + BF16 routers/norms (~0.55 B effective)
        est_q4_vram_mb = round((total_expert * (0.5 + 2.0 / 128.0) + non_expert_total * 2.0) / (1024**2), 2)
        est_bf16_vram_mb = round((total_params * 2.0) / (1024**2), 2)

        tier2_int4_mib = 0.0
        if self.enable_tier2_engram:
            order_dim = self.tier2_num_heads * self.tier2_head_dim
            ng_rows = 4 * self.tier2_num_heads * self.tier2_rows_per_head
            ng_bytes = ng_rows * (self.tier2_head_dim // 2 + 2)
            uni_bytes = self.abi.vocab_size * (order_dim // 2 + 2)
            tier2_int4_mib = round((ng_bytes + uni_bytes) / (1024**2), 3)

        return {
            "preset": self.name,
            "num_sockets": n_sock,
            "hidden_size": h,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "d_ff": self.d_ff,
            "total_params": total_params,
            "active_expert_params": active_expert,
            "active_total_params": active_total,
            "est_q4_vram_mb": est_q4_vram_mb,
            "est_bf16_vram_mb": est_bf16_vram_mb,
            "tier2_int4_mib": tier2_int4_mib,
            "is_additive_cosocket": self.is_additive_cosocket,
        }


def get_sidecar_preset(
    name: str,
    *,
    vocab_size: Optional[int] = None,
    tier2_rows_per_head: Optional[int] = None,
    tier2_use_bloom: Optional[bool] = None,
    small_corpus_mode: bool = False,
) -> SidecarPackConfig:
    """Return a verified ``SidecarPackConfig`` preset by canonical name."""
    norm = name.strip().lower().replace("-", "_")
    if norm in ("228m_a28m", "228m", "lang_228m"):
        abi = Core0BusABI.core0_500m()
        if vocab_size is not None:
            abi = Core0BusABI(hidden_size=abi.hidden_size, vocab_size=int(vocab_size), engram_dim=abi.engram_dim)
        cfg = SidecarPackConfig(
            name="228m_a28m",
            abi=abi,
            num_experts=16,
            top_k=2,
            d_ff=512,
            tier2_num_heads=2,
            tier2_head_dim=16,
            tier2_rows_per_head=2_097_152 if tier2_rows_per_head is None else int(tier2_rows_per_head),
            tier2_use_bloom=False if tier2_use_bloom is None else bool(tier2_use_bloom),
            small_corpus_mode=bool(small_corpus_mode),
        )
        return cfg

    if norm in ("1_5b_a100m", "1.5b_a100m", "coding_1_5b", "coding_1.5b", "flagship_1_5b"):
        abi = Core0BusABI.core0_500m()
        if vocab_size is not None:
            abi = Core0BusABI(hidden_size=abi.hidden_size, vocab_size=int(vocab_size), engram_dim=abi.engram_dim)
        cfg = SidecarPackConfig(
            name="1_5b_a100m",
            abi=abi,
            num_experts=64,
            top_k=4,
            d_ff=896,
            tier2_num_heads=2,
            tier2_head_dim=16,
            tier2_rows_per_head=2_097_152 if tier2_rows_per_head is None else int(tier2_rows_per_head),
            tier2_use_bloom=False if tier2_use_bloom is None else bool(tier2_use_bloom),
            small_corpus_mode=bool(small_corpus_mode),
        )
        return cfg

    if norm in ("core1_2_2b_a350m", "core1_2.2b_a350m", "core1"):
        abi = Core0BusABI.core0_500m()
        if vocab_size is not None:
            abi = Core0BusABI(hidden_size=abi.hidden_size, vocab_size=int(vocab_size), engram_dim=abi.engram_dim)
        cfg = SidecarPackConfig(
            name="core1_2_2b_a350m",
            abi=abi,
            num_experts=32,
            top_k=5,
            d_ff=2560,
            is_additive_cosocket=True,
            use_scalar_abstinence_gate=True,
            enable_tier2_engram=False,  # Core 1 is a reasoning MoE co-socket; domain packs own Tier-2
            small_corpus_mode=bool(small_corpus_mode),
        )
        return cfg

    if norm in ("tiny_cpu_test", "tiny"):
        v_sz = 256 if vocab_size is None else int(vocab_size)
        abi = Core0BusABI(hidden_size=64, vocab_size=v_sz, engram_dim=160)
        cfg = SidecarPackConfig(
            name="tiny_cpu_test",
            abi=abi,
            num_experts=4,
            top_k=2,
            d_ff=32,
            tier2_num_heads=2,
            tier2_head_dim=16,
            tier2_rows_per_head=256 if tier2_rows_per_head is None else int(tier2_rows_per_head),
            tier2_use_bloom=False if tier2_use_bloom is None else bool(tier2_use_bloom),
            tier2_bloom_counters=1024,
            small_corpus_mode=bool(small_corpus_mode),
        )
        return cfg

    raise ValueError(
        f"Unknown sidecar preset {name!r}; expected one of: "
        "'228m_a28m', '1_5b_a100m', 'core1_2_2b_a350m', 'tiny_cpu_test'"
    )


class ScalarAbstinenceGate(nn.Module):
    """Lightweight (<40 KB total across 4 sockets) Core 1 scalar abstinence gate.

    Computes ``g(h, delta) = sigmoid(w_h^T h_norm + w_d^T d_norm + b)`` with
    identity value pass-through (zero W_V subspace rotation!). Used ONLY on
    ``core1_2_2b_a350m`` additive reasoning co-sockets.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.w_h = nn.Parameter(torch.zeros(hidden_size))
        self.w_delta = nn.Parameter(torch.zeros(hidden_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        h_n = F.normalize(h.float(), dim=-1, eps=1e-6)
        d_n = F.normalize(delta.float(), dim=-1, eps=1e-6)
        score = (h_n * self.w_h.float()).sum(dim=-1, keepdim=True) + (
            d_n * self.w_delta.float()
        ).sum(dim=-1, keepdim=True) + self.bias.float()
        gate = torch.sigmoid(score).to(delta.dtype)
        return delta * gate


class Core0SidecarModule(nn.Module):
    """Wraps ``DualHookMoESidecar`` with preset metadata, exact param audit, and
    optional Core 1 scalar abstinence gates (preserving 100% ABI v1 compatibility).
    """

    def __init__(self, pack_config: SidecarPackConfig) -> None:
        super().__init__()
        self.pack_config = pack_config
        self.sidecar = DualHookMoESidecar(pack_config.to_sidecar_config())
        if pack_config.use_scalar_abstinence_gate:
            self.abstinence_gates: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    sock: ScalarAbstinenceGate(pack_config.abi.hidden_size)
                    for sock in pack_config.abi.all_sockets
                }
            )
        else:
            self.register_module("abstinence_gates", None)

    @property
    def sockets(self) -> nn.ModuleDict:
        return self.sidecar.sockets

    def has_socket(self, socket_name: str) -> bool:
        return self.sidecar.has_socket(socket_name)

    def compute_socket_delta(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        delta, decision = self.sidecar.compute_socket_delta(
            socket_name,
            h,
            e_pack=e_pack,
            loop_idx=loop_idx,
            pinned_routing=pinned_routing,
        )
        if self.abstinence_gates is not None:
            delta = self.abstinence_gates[socket_name](h, delta)
        return delta, decision

    def enable_qat_ste(self, group_size: int = 128) -> None:
        self.pack_config.qat_enabled = True
        self.pack_config.qat_group_size = int(group_size)
        self.sidecar.enable_qat_ste(group_size=group_size)

    def disable_qat_ste(self) -> None:
        self.pack_config.qat_enabled = False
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

    def parameter_summary(self) -> Dict[str, Any]:
        actual_total = sum(p.numel() for p in self.parameters())
        expected = self.pack_config.expected_param_summary()
        if actual_total != expected["total_params"]:
            raise AssertionError(
                f"Sidecar param count mismatch for {self.pack_config.name}: "
                f"actual={actual_total:,} != expected={expected['total_params']:,}"
            )
        return expected


# ---------------------------------------------------------------------------
# 2. Tier2CartridgeEngram (Locked 2x16d, 161.1 MiB INT4, Orthogonal gain=8.0,
#    Carbon INT8 / Optional Bloom>=3 / Hybrid Small-Corpus, Cartridge Algebra)
# ---------------------------------------------------------------------------


def make_frozen_tier2_w_up(
    hidden_size: int = 2304,
    engram_dim: int = 160,
    *,
    seed: int = DEFAULT_TIER2_W_UP_SEED,
    gain: float = DEFAULT_TIER2_W_UP_GAIN,
) -> torch.Tensor:
    """Create the shared frozen Layer-2 orthogonal projection ``w_up_t2 [H, 160]``.

    Locked Gate E4a Bus Law:
      - NEVER reuse ``trunk.tier1_engram_proj.weight`` (50x worse dev_locked collateral!).
      - ``Orthogonal(gain=8.0)`` matches Core0-500M Layer-2 norm physics (col_norm ~ 8.43)
        and places ALL Tier-2 cartridges in one exact common linear subspace for
        Zero-Router ``+`` / ``-`` Cartridge Algebra.
    """
    if hidden_size <= 0 or engram_dim <= 0:
        raise ValueError(f"Invalid dimensions hidden_size={hidden_size}, engram_dim={engram_dim}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w = torch.empty((int(hidden_size), int(engram_dim)), dtype=torch.float32)
    nn.init.orthogonal_(w, gain=float(gain), generator=gen)
    return w


def deterministic_segment_reduce_with_counts(
    row_ids: torch.Tensor,
    grads: torch.Tensor,
    *,
    use_kahan: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic zero-atomic sparse row reduction returning ``(uniq_ids, sum_grads, counts)``."""
    dev = row_ids.device
    dim = int(grads.shape[1])
    if row_ids.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=dev),
            torch.empty((0, dim), dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.int64, device=dev),
        )
    ids_i64 = row_ids.to(torch.int64)
    order = torch.argsort(ids_i64, stable=True)
    cur_ids = ids_i64[order]
    uniq_ids, counts = torch.unique_consecutive(cur_ids, return_counts=True)
    if use_kahan:
        # kahan_fp32_segment_reduce preserves sorted unique order bit-identically.
        u_k, sum_grads = kahan_fp32_segment_reduce(row_ids, grads)
        return u_k, sum_grads, counts.to(torch.int64)
    cur_vals = grads[order].to(torch.float64)
    sum_grads = torch.segment_reduce(cur_vals, "sum", lengths=counts).to(torch.float32)
    return uniq_ids, sum_grads, counts.to(torch.int64)


def ddp_sync_sparse_grads_with_counts(
    row_ids: torch.Tensor,
    grads: torch.Tensor,
    *,
    process_group: Optional[object] = None,
    average_grads: bool = True,
    use_kahan: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synchronize sparse row gradients (averaged) and hit counts (summed) across DDP ranks.

    Deadlock-free even when some ranks have 0 active rows; works on both NCCL and Gloo.
    """
    u_ids, u_grads, u_cnts = deterministic_segment_reduce_with_counts(
        row_ids, grads, use_kahan=use_kahan
    )
    if not (dist.is_available() and dist.is_initialized()):
        return u_ids, u_grads, u_cnts
    world_size = dist.get_world_size(process_group)
    if world_size <= 1:
        return u_ids, u_grads, u_cnts

    dev = u_ids.device
    dim = int(u_grads.shape[1])
    local_n = torch.tensor([u_ids.numel()], dtype=torch.int64, device=dev)
    all_n = [torch.zeros_like(local_n) for _ in range(world_size)]
    dist.all_gather(all_n, local_n, group=process_group)
    counts_int = [int(c.item()) for c in all_n]
    max_n = max(counts_int)
    if max_n == 0:
        return u_ids, u_grads, u_cnts

    pad_ids = torch.zeros(max_n, dtype=torch.int64, device=dev)
    pad_grads = torch.zeros((max_n, dim), dtype=torch.float32, device=dev)
    pad_cnts = torch.zeros(max_n, dtype=torch.int64, device=dev)
    n_loc = int(u_ids.numel())
    if n_loc > 0:
        pad_ids[:n_loc] = u_ids
        pad_grads[:n_loc] = u_grads
        pad_cnts[:n_loc] = u_cnts

    g_ids = [torch.zeros_like(pad_ids) for _ in range(world_size)]
    g_grads = [torch.zeros_like(pad_grads) for _ in range(world_size)]
    g_cnts = [torch.zeros_like(pad_cnts) for _ in range(world_size)]
    dist.all_gather(g_ids, pad_ids, group=process_group)
    dist.all_gather(g_grads, pad_grads, group=process_group)
    dist.all_gather(g_cnts, pad_cnts, group=process_group)

    cat_ids = torch.cat([g_ids[r][: counts_int[r]] for r in range(world_size) if counts_int[r] > 0], dim=0)
    cat_grads = torch.cat([g_grads[r][: counts_int[r]] for r in range(world_size) if counts_int[r] > 0], dim=0)
    cat_cnts = torch.cat([g_cnts[r][: counts_int[r]] for r in range(world_size) if counts_int[r] > 0], dim=0)

    # Reduce gradients and sum hit multiplicities identically on every rank.
    merged_ids, merged_grads, _ = deterministic_segment_reduce_with_counts(
        cat_ids, cat_grads, use_kahan=use_kahan
    )
    order = torch.argsort(cat_ids, stable=True)
    s_ids = cat_ids[order]
    s_cnts = cat_cnts[order]
    _, seg_lens = torch.unique_consecutive(s_ids, return_counts=True)
    pref = s_cnts.cumsum(dim=0)
    ends = seg_lens.cumsum(dim=0) - 1
    prev = ends - seg_lens
    prev_vals = torch.where(prev >= 0, pref[prev.clamp(min=0)], torch.zeros_like(ends))
    merged_cnts = pref[ends] - prev_vals

    if average_grads:
        merged_grads = merged_grads / float(world_size)
    return merged_ids, merged_grads, merged_cnts


@dataclass
class PackedInt4Cartridge:
    """Packed Radiance-native symmetric INT4 (16 B/32d) Tier-2 Engram Cartridge."""

    uni_packed_u8: torch.Tensor  # [vocab_size, order_dim // 2] uint8
    uni_scales_f16: torch.Tensor  # [vocab_size] float16
    ng_packed_u8: torch.Tensor  # [4 * num_heads * rows_per_head, head_dim // 2] uint8
    ng_scales_f16: torch.Tensor  # [4 * num_heads * rows_per_head] float16
    vocab_size: int
    num_heads: int
    head_dim: int
    rows_per_head: int
    w_up_seed: int = DEFAULT_TIER2_W_UP_SEED
    w_up_gain: float = DEFAULT_TIER2_W_UP_GAIN
    damped_rms_c: float = 1.0
    name: str = "tier2_cartridge"
    canon_lut_sha256: str = ""
    use_bloom: bool = False
    bloom_packed_counters: Optional[Dict[str, torch.Tensor]] = None
    bloom_hashes: int = 3
    bloom_threshold: int = 3

    @property
    def order_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def packed_bytes(self) -> int:
        return int(
            self.uni_packed_u8.numel() * self.uni_packed_u8.element_size()
            + self.uni_scales_f16.numel() * self.uni_scales_f16.element_size()
            + self.ng_packed_u8.numel() * self.ng_packed_u8.element_size()
            + self.ng_scales_f16.numel() * self.ng_scales_f16.element_size()
        )

    @property
    def packed_mib(self) -> float:
        return round(self.packed_bytes / (1024**2), 3)

    def to_fp32_deltas(self, *, chunk_rows: int = 524_288) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dequantize to FP32 ``(uni_fp32, ng_fp32)`` on CPU in memory-safe chunks."""
        uni = dequantize_int4_packed(
            self.uni_packed_u8.cpu(), self.uni_scales_f16.cpu(), dtype=torch.float32
        )
        n_ng = int(self.ng_packed_u8.shape[0])
        ng = torch.empty((n_ng, self.head_dim), dtype=torch.float32, device="cpu")
        p_cpu = self.ng_packed_u8.cpu()
        s_cpu = self.ng_scales_f16.cpu()
        for s in range(0, n_ng, chunk_rows):
            e = min(s + chunk_rows, n_ng)
            ng[s:e] = dequantize_int4_packed(p_cpu[s:e], s_cpu[s:e], dtype=torch.float32)
        return uni, ng

    def to_safetensors_dict(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
        tensors = {
            "uni_packed_u8": self.uni_packed_u8.detach().cpu().contiguous(),
            "uni_scales_f16": self.uni_scales_f16.detach().cpu().contiguous(),
            "ng_packed_u8": self.ng_packed_u8.detach().cpu().contiguous(),
            "ng_scales_f16": self.ng_scales_f16.detach().cpu().contiguous(),
        }
        if self.use_bloom and self.bloom_packed_counters:
            for ord_name, buf in self.bloom_packed_counters.items():
                tensors[f"bloom.{ord_name}.packed_counters"] = buf.detach().cpu().to(torch.uint8).contiguous()
        meta = {
            "format": "core0_tier2_cartridge_int4_v1",
            "name": str(self.name),
            "vocab_size": str(self.vocab_size),
            "num_heads": str(self.num_heads),
            "head_dim": str(self.head_dim),
            "rows_per_head": str(self.rows_per_head),
            "w_up_seed": str(self.w_up_seed),
            "w_up_gain": str(self.w_up_gain),
            "damped_rms_c": str(self.damped_rms_c),
            "packed_bytes": str(self.packed_bytes),
            "canon_lut_sha256": str(self.canon_lut_sha256),
            "use_bloom": "1" if self.use_bloom else "0",
            "bloom_hashes": str(self.bloom_hashes),
            "bloom_threshold": str(self.bloom_threshold),
        }
        return tensors, meta

    @classmethod
    def from_safetensors_dict(
        cls, tensors: Dict[str, torch.Tensor], meta: Dict[str, str]
    ) -> "PackedInt4Cartridge":
        use_bloom = meta.get("use_bloom", "0") in ("1", "true", "True")
        bloom_dict: Optional[Dict[str, torch.Tensor]] = None
        if use_bloom:
            bloom_dict = {}
            for k, v in tensors.items():
                if k.startswith("bloom.") and k.endswith(".packed_counters"):
                    ord_name = k[len("bloom.") : -len(".packed_counters")]
                    bloom_dict[ord_name] = v.to(torch.uint8).contiguous()
        return cls(
            uni_packed_u8=tensors["uni_packed_u8"].to(torch.uint8).contiguous(),
            uni_scales_f16=tensors["uni_scales_f16"].to(torch.float16).contiguous(),
            ng_packed_u8=tensors["ng_packed_u8"].to(torch.uint8).contiguous(),
            ng_scales_f16=tensors["ng_scales_f16"].to(torch.float16).contiguous(),
            vocab_size=int(meta["vocab_size"]),
            num_heads=int(meta["num_heads"]),
            head_dim=int(meta["head_dim"]),
            rows_per_head=int(meta["rows_per_head"]),
            w_up_seed=int(meta.get("w_up_seed", DEFAULT_TIER2_W_UP_SEED)),
            w_up_gain=float(meta.get("w_up_gain", DEFAULT_TIER2_W_UP_GAIN)),
            damped_rms_c=float(meta.get("damped_rms_c", 1.0)),
            name=str(meta.get("name", "tier2_cartridge")),
            canon_lut_sha256=str(meta.get("canon_lut_sha256", "")),
            use_bloom=use_bloom,
            bloom_packed_counters=bloom_dict,
            bloom_hashes=int(meta.get("bloom_hashes", 3)),
            bloom_threshold=int(meta.get("bloom_threshold", 3)),
        )


def _pack_fp32_to_int4_chunked(
    w_cpu: torch.Tensor, *, chunk_rows: int = 524_288
) -> Tuple[torch.Tensor, torch.Tensor]:
    n, d = w_cpu.shape
    packed = torch.empty((n, d // 2), dtype=torch.uint8, device="cpu")
    scales = torch.empty((n,), dtype=torch.float16, device="cpu")
    for s in range(0, n, chunk_rows):
        e = min(s + chunk_rows, n)
        p_c, s_c = quantize_int4_packed(w_cpu[s:e])
        packed[s:e] = p_c.cpu()
        scales[s:e] = s_c.cpu()
    return packed, scales


class _Tier2CartridgeLookupFn(torch.autograd.Function):
    """Fused sparse lookup for Tier2CartridgeEngram with exact INT4 STE & grad capture."""

    @staticmethod
    def forward(
        ctx,
        grad_anchor: torch.Tensor,
        flat_ids: torch.Tensor,
        flat_mask: Optional[torch.Tensor],
        table: "Tier2CartridgeEngram",
        is_unigram: bool,
        use_int4_ste: bool,
    ) -> torch.Tensor:
        if is_unigram:
            w_fp = table.uni_w_i8[flat_ids].float() * table.uni_scale[flat_ids].float().unsqueeze(-1)
        else:
            w_fp = table.ng_w_i8[flat_ids].float() * table.ng_scale[flat_ids].float().unsqueeze(-1)

        if use_int4_ste:
            max_abs = w_fp.abs().amax(dim=-1)
            s4 = _validate_fp16_scales(max_abs, divisor=7.0).float().unsqueeze(-1)
            s4_safe = torch.where(s4 > 0.0, s4, torch.ones_like(s4))
            q4 = torch.clamp(torch.round(w_fp / s4_safe), -7.0, 7.0)
            w_fp = torch.where(s4 > 0.0, q4 * s4, torch.zeros_like(w_fp))

        if flat_mask is not None:
            w_fp = w_fp * flat_mask.unsqueeze(-1).to(w_fp.dtype)

        out = w_fp + grad_anchor.to(w_fp.dtype) * 0.0
        ctx.save_for_backward(
            flat_ids,
            flat_mask if flat_mask is not None else torch.empty(0, dtype=torch.bool, device=flat_ids.device),
        )
        ctx.has_mask = flat_mask is not None
        ctx.is_unigram = is_unigram
        ctx.anchor_dtype = grad_anchor.dtype
        ctx.table = table
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat_ids, flat_mask = ctx.saved_tensors
        table: Tier2CartridgeEngram = ctx.table
        g_f32 = grad_output.float()
        if ctx.has_mask:
            active_ids = flat_ids[flat_mask]
            active_grads = g_f32[flat_mask]
        else:
            active_ids = flat_ids
            active_grads = g_f32
        if active_ids.numel() > 0:
            if ctx.is_unigram:
                table._pending_uni_ids.append(active_ids.detach())
                table._pending_uni_grads.append(active_grads.detach())
            else:
                table._pending_ng_ids.append(active_ids.detach())
                table._pending_ng_grads.append(active_grads.detach())
        return (
            torch.zeros((), dtype=ctx.anchor_dtype, device=grad_output.device),
            None,
            None,
            None,
            None,
            None,
        )


class Tier2CartridgeEngram(nn.Module):
    """Locked Gate E4a Tier-2 Swappable Engram Cartridge (default 2x16d, 2.09M rows/head = 161.1 MiB INT4).

    Key invariants:
      - Dedicated shared frozen ``w_up_t2 = Orthogonal(gain=8.0)`` Layer-2 projection
        (NEVER reuses ``trunk.tier1_engram_proj``!).
      - Carbon INT8 master + SplitMix64 counter-based SR + FP32 per-row EMA-RMSProp.
      - Optional 2-bit saturating Bloom>=3 admission filter (with DDP sync).
      - Optional ``--small-corpus-mode`` Hybrid frequency damping (k=8, shrink=0.005).
      - Native Zero-Router Linear Cartridge Algebra (``+`` / ``-``) & INT4 (16 B/32d) round-trip.
    """

    ORDER_NAMES = MultiHeadEngramTable.ORDER_NAMES
    ORDER_SALTS = MultiHeadEngramTable.ORDER_SALTS

    def __init__(
        self,
        *,
        hidden_size: int = 2304,
        vocab_size: int = 65_536,
        num_heads: int = 2,
        head_dim: int = 16,
        rows_per_head: int = 2_097_152,
        w_up_gain: float = DEFAULT_TIER2_W_UP_GAIN,
        w_up_seed: int = DEFAULT_TIER2_W_UP_SEED,
        damped_rms_c: float = 1.0,
        min_row_scale: float = 1e-5,
        init_scale: float = 0.02,
        use_bloom: bool = False,
        bloom_counters: int = 1 << 25,
        bloom_hashes: int = 3,
        bloom_threshold: int = 3,
        small_corpus_mode: bool = False,
        small_corpus_freq_damp_k: float = 8.0,
        small_corpus_prox_shrink: float = 0.005,
        canon_lut: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for INT4 packing, got {head_dim}")
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.rows_per_head = int(rows_per_head)
        self.order_dim = self.num_heads * self.head_dim
        self.total_dim = 5 * self.order_dim
        self.ngram_slots = 4 * self.num_heads
        self.ngram_total_rows = self.ngram_slots * self.rows_per_head
        self.w_up_gain = float(w_up_gain)
        self.w_up_seed = int(w_up_seed)
        self.damped_rms_c = float(damped_rms_c)
        self.min_row_scale = float(min_row_scale)
        self.use_bloom = bool(use_bloom)
        self.small_corpus_mode = bool(small_corpus_mode)
        self.small_corpus_freq_damp_k = float(small_corpus_freq_damp_k)
        self.small_corpus_prox_shrink = float(small_corpus_prox_shrink)
        self.use_int4_ste = False

        if canon_lut is None:
            canon_lut = torch.arange(self.vocab_size, dtype=torch.int64).to(torch.uint32)
        else:
            if canon_lut.shape != (self.vocab_size,):
                raise ValueError(f"canon_lut shape {tuple(canon_lut.shape)} != ({self.vocab_size},)")
            canon_lut = canon_lut.to(torch.uint32)
        self.register_buffer("canon_lut", canon_lut)
        self.register_buffer("canon_lut_i64", canon_lut.to(torch.int64), persistent=False)

        # Dedicated shared frozen Orthogonal(gain=8.0) Layer-2 projection!
        w_up = make_frozen_tier2_w_up(
            hidden_size=self.hidden_size,
            engram_dim=self.total_dim,
            seed=self.w_up_seed,
            gain=self.w_up_gain,
        )
        self.register_buffer("w_up_t2", w_up)

        seeds_2d = [
            [
                _to_i64(0x7000_0001 + o_idx * 0x0100_0033 + h * 0x0010_0007)
                for h in range(self.num_heads)
            ]
            for o_idx in range(4)
        ]
        self.register_buffer("_ng_seeds_2d", torch.tensor(seeds_2d, dtype=torch.int64), persistent=False)
        offsets_2d = (
            torch.arange(self.ngram_slots, dtype=torch.int64).view(4, self.num_heads)
            * self.rows_per_head
        )
        self.register_buffer("_ng_offsets_2d", offsets_2d, persistent=False)

        s0 = max(float(init_scale) / 64.0, self.min_row_scale)
        self.register_buffer("uni_w_i8", torch.zeros((self.vocab_size, self.order_dim), dtype=torch.int8))
        self.register_buffer("uni_scale", torch.full((self.vocab_size,), s0, dtype=torch.float32))
        self.register_buffer("uni_ema_sq", torch.zeros(self.vocab_size, dtype=torch.float32))
        self.register_buffer("uni_steps", torch.zeros(self.vocab_size, dtype=torch.int32))
        self.register_buffer("uni_hits", torch.zeros(self.vocab_size, dtype=torch.int32))

        self.register_buffer(
            "ng_w_i8", torch.zeros((self.ngram_total_rows, self.head_dim), dtype=torch.int8)
        )
        self.register_buffer("ng_scale", torch.full((self.ngram_total_rows,), s0, dtype=torch.float32))
        self.register_buffer("ng_ema_sq", torch.zeros(self.ngram_total_rows, dtype=torch.float32))
        self.register_buffer("ng_steps", torch.zeros(self.ngram_total_rows, dtype=torch.int32))
        self.register_buffer("ng_hits", torch.zeros(self.ngram_total_rows, dtype=torch.int32))
        self.register_buffer("global_step", torch.zeros((), dtype=torch.int64))

        self._uni_anchor = nn.Parameter(torch.zeros(()))
        self._ng_anchor = nn.Parameter(torch.zeros(()))

        if self.use_bloom:
            self.bloom_filters: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    name: BloomAdmissionFilter(
                        num_counters=int(bloom_counters),
                        num_hashes=int(bloom_hashes),
                        threshold=int(bloom_threshold),
                        seed_base=0x41B0_0001 + o_idx * 0x1000_1003,
                    )
                    for o_idx, name in enumerate(self.ORDER_NAMES)
                }
            )
        else:
            self.register_module("bloom_filters", None)

        self._pending_uni_ids: List[torch.Tensor] = []
        self._pending_uni_grads: List[torch.Tensor] = []
        self._pending_ng_ids: List[torch.Tensor] = []
        self._pending_ng_grads: List[torch.Tensor] = []

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact FP32/integer values of pinned buffers across dtype casts
        # (e.g. .to(dtype=torch.bfloat16)) while still allowing device movement!
        pinned_names = (
            "canon_lut",
            "canon_lut_i64",
            "w_up_t2",
            "_ng_seeds_2d",
            "_ng_offsets_2d",
            "uni_w_i8",
            "uni_scale",
            "uni_ema_sq",
            "uni_steps",
            "uni_hits",
            "ng_w_i8",
            "ng_scale",
            "ng_ema_sq",
            "ng_steps",
            "ng_hits",
            "global_step",
        )
        orig_snaps = {
            name: self._buffers[name]
            for name in pinned_names
            if self._buffers.get(name) is not None
        }
        res = super()._apply(fn, recurse=recurse)
        for name, orig_buf in orig_snaps.items():
            cur_buf = self._buffers.get(name)
            if cur_buf is not None and (cur_buf.dtype != orig_buf.dtype):
                # Re-move original unrounded tensor to the new device without dtype loss!
                self._buffers[name] = orig_buf.to(device=cur_buf.device)
        return res

    @classmethod
    def from_pack_config(
        cls,
        cfg: SidecarPackConfig,
        *,
        canon_lut: Optional[torch.Tensor] = None,
    ) -> "Tier2CartridgeEngram":
        return cls(
            hidden_size=cfg.abi.hidden_size,
            vocab_size=cfg.abi.vocab_size,
            num_heads=cfg.tier2_num_heads,
            head_dim=cfg.tier2_head_dim,
            rows_per_head=cfg.tier2_rows_per_head,
            w_up_gain=cfg.tier2_w_up_gain,
            w_up_seed=cfg.tier2_w_up_seed,
            damped_rms_c=cfg.tier2_damped_rms_c,
            use_bloom=cfg.tier2_use_bloom,
            bloom_counters=cfg.tier2_bloom_counters,
            bloom_hashes=cfg.tier2_bloom_hashes,
            bloom_threshold=cfg.tier2_bloom_threshold,
            small_corpus_mode=cfg.small_corpus_mode,
            small_corpus_freq_damp_k=cfg.small_corpus_freq_damp_k,
            small_corpus_prox_shrink=cfg.small_corpus_prox_shrink,
            canon_lut=canon_lut,
        )

    def enable_int4_ste(self) -> None:
        self.use_int4_ste = True

    def disable_int4_ste(self) -> None:
        self.use_int4_ste = False

    def verify_w_up_bus_isolation(self, trunk: Optional[Core0LoopedTrunk] = None) -> Dict[str, Any]:
        """Assert dedicated frozen Orthogonal(gain=8.0) Layer-2 projection != trunk.tier1_engram_proj."""
        if self.w_up_t2.requires_grad:
            raise AssertionError("Tier-2 w_up_t2 MUST remain frozen (requires_grad=False)!")
        gram = self.w_up_t2.float().t() @ self.w_up_t2.float()
        # Orthogonal init gives orthonormal columns when H >= total_dim, or orthonormal rows when H < total_dim
        if self.hidden_size >= self.total_dim:
            target = torch.eye(self.total_dim, device=gram.device) * (self.w_up_gain**2)
            orth_err = float((gram - target).abs().max().item())
            col_norm_mean = float(self.w_up_t2.float().norm(dim=0).mean().item())
        else:
            gram_r = self.w_up_t2.float() @ self.w_up_t2.float().t()
            target = torch.eye(self.hidden_size, device=gram_r.device) * (self.w_up_gain**2)
            orth_err = float((gram_r - target).abs().max().item())
            col_norm_mean = float(self.w_up_t2.float().norm(dim=1).mean().item())
        if orth_err > 1e-2:
            raise AssertionError(f"Tier-2 w_up_t2 orthogonality violated: max_err={orth_err:.4e}")
        if trunk is not None and hasattr(trunk, "tier1_engram_proj"):
            t1_w = trunk.tier1_engram_proj.weight
            if t1_w.data_ptr() == self.w_up_t2.data_ptr():
                raise AssertionError("Tier-2 w_up_t2 aliases trunk.tier1_engram_proj.weight!")
            if t1_w.shape == self.w_up_t2.shape and bool(
                torch.allclose(t1_w.detach().float().cpu(), self.w_up_t2.detach().float().cpu(), atol=1e-5)
            ):
                raise AssertionError("Tier-2 w_up_t2 illegally reuses trunk.tier1_engram_proj weights!")
        return {"orth_max_err": orth_err, "mean_norm": col_norm_mean, "gain": self.w_up_gain}

    def project_to_layer2(self, e_t2: torch.Tensor, target_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Project Tier-2 160d embeddings into Layer-2 residual stream via frozen ``w_up_t2``."""
        w = self.w_up_t2.to(device=e_t2.device, dtype=e_t2.dtype)
        delta = F.linear(e_t2, w)
        return delta.to(target_dtype) if target_dtype is not None else delta

    def _extract_order_keys(
        self, canon_ids: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = canon_ids.shape
        device = canon_ids.device
        v0 = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
            if valid_mask is None
            else valid_mask.to(device=device, dtype=torch.bool)
        )

        def shifted(offset: int) -> Tuple[torch.Tensor, torch.Tensor]:
            out = torch.zeros_like(canon_ids)
            valid = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
            if seq_len > offset:
                out[:, offset:] = canon_ids[:, :-offset]
                valid[:, offset:] = v0[:, :-offset] & v0[:, offset:]
            return out, valid

        t0 = canon_ids
        t1, v1 = shifted(1)
        t2, v2 = shifted(2)
        t3, v3 = shifted(3)
        v_tri = v1 & v2

        keys = torch.stack(
            [
                hash_ngram_keys((t1, t0), self.ORDER_SALTS[0]),
                hash_ngram_keys((t2, t0), self.ORDER_SALTS[1]),
                hash_ngram_keys((t3, t0), self.ORDER_SALTS[2]),
                hash_ngram_keys((t2, t1, t0), self.ORDER_SALTS[3]),
            ],
            dim=0,
        )  # [4, B, S]
        valids = torch.stack([v1, v2, v3, v_tri], dim=0)
        return keys, valids

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_bloom: Optional[bool] = None,
        record_bloom_for_ddp: bool = False,
        return_raw: bool = False,
        validate_bounds: bool = True,
    ) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")
        if update_bloom is None:
            update_bloom = self.training
        bsz, seq_len = token_ids.shape

        vm_norm = (
            valid_mask.to(device=token_ids.device, dtype=torch.bool)
            if valid_mask is not None
            else None
        )
        canon_ids = canonicalize_token_ids(
            token_ids,
            self.canon_lut_i64,
            valid_mask=vm_norm,
            validate_bounds=validate_bounds,
        )
        flat_vm = vm_norm.reshape(-1) if vm_norm is not None else None
        uni_flat = _Tier2CartridgeLookupFn.apply(
            self._uni_anchor,
            canon_ids.reshape(-1),
            flat_vm,
            self,
            True,
            self.use_int4_ste,
        )
        u_vec = uni_flat.view(bsz, seq_len, self.order_dim)

        stacked_keys, stacked_valids = self._extract_order_keys(canon_ids, valid_mask=vm_norm)
        if self.use_bloom and self.bloom_filters is not None:
            adm_list = []
            for o_idx, name in enumerate(self.ORDER_NAMES):
                bf = self.bloom_filters[name]
                if update_bloom:
                    adm = bf.observe(
                        stacked_keys[o_idx],
                        valid_mask=stacked_valids[o_idx],
                        record_for_ddp=record_bloom_for_ddp,
                    )
                else:
                    adm = bf.is_admitted(stacked_keys[o_idx]) & stacked_valids[o_idx]
                adm_list.append(adm)
            admitted = torch.stack(adm_list, dim=0)
        else:
            admitted = stacked_valids

        mixed = _splitmix64_mix(
            stacked_keys.unsqueeze(1) ^ self._ng_seeds_2d.unsqueeze(-1).unsqueeze(-1)
        )
        r_head = self.rows_per_head
        if (r_head & (r_head - 1)) == 0:
            buckets = mixed & (r_head - 1)
        else:
            buckets = (mixed & _MASK63) % r_head
        composite_ids = buckets + self._ng_offsets_2d.unsqueeze(-1).unsqueeze(-1)
        mask_4h = admitted.unsqueeze(1).expand(4, self.num_heads, bsz, seq_len)

        ng_flat = _Tier2CartridgeLookupFn.apply(
            self._ng_anchor,
            composite_ids.reshape(-1),
            mask_4h.reshape(-1),
            self,
            False,
            self.use_int4_ste,
        )
        ng_vec = (
            ng_flat.view(4, self.num_heads, bsz, seq_len, self.head_dim)
            .permute(2, 3, 0, 1, 4)
            .reshape(bsz, seq_len, 4 * self.order_dim)
        )

        e_raw = torch.cat((u_vec, ng_vec), dim=-1)  # [B, S, 160]
        if return_raw:
            return e_raw
        return damped_rms_norm(e_raw, c=self.damped_rms_c)

    def zero_sparse_grad(self) -> None:
        self._pending_uni_ids.clear()
        self._pending_uni_grads.clear()
        self._pending_ng_ids.clear()
        self._pending_ng_grads.clear()

    @torch.no_grad()
    def step_optimizer(
        self,
        *,
        lr: float = 0.08,
        beta2: float = 0.999,
        eps: float = 1e-8,
        grad_clip_norm: float = 1.0,
        weight_decay: float = 0.0,
        stochastic_rounding: bool = True,
        sync_ddp: bool = True,
        process_group: Optional[object] = None,
        use_kahan: bool = True,
    ) -> Dict[str, int]:
        """Carbon INT8 EMA-RMSProp step (with optional Hybrid small-corpus damping & DDP sync)."""
        if self.use_bloom and self.bloom_filters is not None and sync_ddp:
            for name in self.ORDER_NAMES:
                self.bloom_filters[name].sync_ddp(process_group=process_group)

        self.global_step.add_(1)
        freq_damp_k = self.small_corpus_freq_damp_k if self.small_corpus_mode else 0.0
        prox_shrink = self.small_corpus_prox_shrink if self.small_corpus_mode else 0.0

        dev = self.uni_w_i8.device
        out_counts: Dict[str, int] = {}

        for is_uni, key in ((True, "unigram"), (False, "ngram")):
            ids_list = self._pending_uni_ids if is_uni else self._pending_ng_ids
            grads_list = self._pending_uni_grads if is_uni else self._pending_ng_grads
            dim = self.order_dim if is_uni else self.head_dim

            if ids_list:
                cat_ids = torch.cat(ids_list, dim=0)
                cat_grads = torch.cat(grads_list, dim=0)
            else:
                cat_ids = torch.empty(0, dtype=torch.int64, device=dev)
                cat_grads = torch.empty((0, dim), dtype=torch.float32, device=dev)
            ids_list.clear()
            grads_list.clear()

            if sync_ddp:
                uniq_ids, grads, hit_cnts = ddp_sync_sparse_grads_with_counts(
                    cat_ids,
                    cat_grads,
                    process_group=process_group,
                    average_grads=True,
                    use_kahan=use_kahan,
                )
            else:
                uniq_ids, grads, hit_cnts = deterministic_segment_reduce_with_counts(
                    cat_ids, cat_grads, use_kahan=use_kahan
                )

            out_counts[key] = int(uniq_ids.numel())
            if uniq_ids.numel() == 0:
                continue

            g_sq_mean = grads.pow(2).mean(dim=-1)
            nz_mask = g_sq_mean > 0.0

            if grad_clip_norm > 0.0:
                row_norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                grads = grads * torch.clamp(grad_clip_norm / row_norms, max=1.0)
                g_sq_mean = grads.pow(2).mean(dim=-1)

            w_i8 = self.uni_w_i8 if is_uni else self.ng_w_i8
            r_scale = self.uni_scale if is_uni else self.ng_scale
            ema_sq = self.uni_ema_sq if is_uni else self.ng_ema_sq
            r_steps = self.uni_steps if is_uni else self.ng_steps
            r_hits = self.uni_hits if is_uni else self.ng_hits

            old_w_i8 = w_i8[uniq_ids]
            old_scale = r_scale[uniq_ids]
            w_cur = old_w_i8.float() * old_scale.unsqueeze(-1)

            ema_prev = ema_sq[uniq_ids]
            old_steps = r_steps[uniq_ids]
            old_hits = r_hits[uniq_ids]
            steps_i64 = old_steps.to(torch.int64) + 1
            hits_i64 = old_hits.to(torch.int64) + hit_cnts

            ema_new = beta2 * ema_prev + (1.0 - beta2) * g_sq_mean
            bias_corr = 1.0 - torch.pow(float(beta2), steps_i64.float().clamp(max=100_000.0))
            rms = torch.sqrt((ema_new / bias_corr.clamp(min=1e-12)).clamp(min=0.0)) + eps

            if weight_decay > 0.0:
                w_cur = w_cur * (1.0 - lr * weight_decay)

            if freq_damp_k > 0.0:
                damp = hits_i64.float() / (hits_i64.float() + freq_damp_k)
                step_vec = (lr * damp).unsqueeze(-1) * (grads / rms.unsqueeze(-1))
            else:
                step_vec = lr * (grads / rms.unsqueeze(-1))

            w_new = w_cur - step_vec
            if prox_shrink > 0.0:
                w_new = w_new / (1.0 + prox_shrink)

            max_abs = w_new.abs().amax(dim=-1)
            new_scale = torch.clamp(max_abs / 127.0, min=self.min_row_scale)
            u = w_new / new_scale.unsqueeze(-1)

            if stochastic_rounding:
                if is_uni:
                    sub_id: Union[int, torch.Tensor] = 0
                    loc_ids = uniq_ids
                else:
                    slot_ids = torch.div(uniq_ids, self.rows_per_head, rounding_mode="floor")
                    loc_ids = uniq_ids - slot_ids * self.rows_per_head
                    sub_id = slot_ids + 1
                u_floor = torch.floor(u)
                frac = u - u_floor
                rand_u = _stateless_uniform_01(self.global_step, sub_id, loc_ids, dim)
                q_f = u_floor + (rand_u < frac).to(torch.float32)
            else:
                q_f = torch.round(u)

            q_i8 = torch.clamp(q_f, -127.0, 127.0).to(torch.int8)
            new_steps = steps_i64.clamp(max=2**31 - 1).to(torch.int32)
            new_hits = hits_i64.clamp(max=2**31 - 1).to(torch.int32)

            w_i8[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q_i8, old_w_i8)
            r_scale[uniq_ids] = torch.where(nz_mask, new_scale, old_scale)
            ema_sq[uniq_ids] = torch.where(nz_mask, ema_new, ema_prev)
            r_steps[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)
            # Record every retrieved row hit unconditionally (even if grad cancelled to 0).
            r_hits[uniq_ids] = new_hits

        return out_counts

    @torch.no_grad()
    def export_fp32_deltas(self, *, chunk_rows: int = 1_048_576) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dequantize current INT8 master to CPU FP32 ``(uni_fp32, ng_fp32)``."""
        uni = (self.uni_w_i8.float() * self.uni_scale.unsqueeze(-1)).cpu()
        ng = torch.empty((self.ngram_total_rows, self.head_dim), dtype=torch.float32, device="cpu")
        for s in range(0, self.ngram_total_rows, chunk_rows):
            e = min(s + chunk_rows, self.ngram_total_rows)
            ng[s:e] = (self.ng_w_i8[s:e].float() * self.ng_scale[s:e].unsqueeze(-1)).cpu()
        return uni, ng

    @torch.no_grad()
    def load_fp32_deltas(
        self,
        uni_cpu: torch.Tensor,
        ng_cpu: torch.Tensor,
        *,
        chunk_rows: int = 1_048_576,
        reset_optimizer_state: bool = True,
    ) -> None:
        """Load FP32 deltas into the INT8 master deterministically (round-to-nearest)."""
        if uni_cpu.shape != (self.vocab_size, self.order_dim):
            raise ValueError(f"uni shape {tuple(uni_cpu.shape)} != {(self.vocab_size, self.order_dim)}")
        if ng_cpu.shape != (self.ngram_total_rows, self.head_dim):
            raise ValueError(
                f"ng shape {tuple(ng_cpu.shape)} != {(self.ngram_total_rows, self.head_dim)}"
            )
        self.zero_sparse_grad()
        if reset_optimizer_state:
            self.uni_ema_sq.zero_()
            self.uni_steps.zero_()
            self.uni_hits.zero_()
            self.ng_ema_sq.zero_()
            self.ng_steps.zero_()
            self.ng_hits.zero_()
            self.global_step.zero_()
        dev = self.uni_w_i8.device
        u_d = uni_cpu.to(device=dev, dtype=torch.float32)
        u_s = torch.clamp(u_d.abs().amax(dim=-1) / 127.0, min=self.min_row_scale)
        self.uni_scale.copy_(u_s)
        self.uni_w_i8.copy_(torch.clamp(torch.round(u_d / u_s.unsqueeze(-1)), -127.0, 127.0).to(torch.int8))

        for s in range(0, self.ngram_total_rows, chunk_rows):
            e = min(s + chunk_rows, self.ngram_total_rows)
            g_d = ng_cpu[s:e].to(device=dev, dtype=torch.float32)
            g_s = torch.clamp(g_d.abs().amax(dim=-1) / 127.0, min=self.min_row_scale)
            self.ng_scale[s:e].copy_(g_s)
            self.ng_w_i8[s:e].copy_(
                torch.clamp(torch.round(g_d / g_s.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
            )

    def canon_lut_sha256(self) -> str:
        return hashlib.sha256(
            self.canon_lut.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    @torch.no_grad()
    def export_int4_cartridge(
        self, *, name: str = "tier2_cartridge", chunk_rows: int = 524_288
    ) -> PackedInt4Cartridge:
        """Export Radiance-native symmetric INT4 (16 B/32d) packed cartridge (+ Bloom/LUT metadata)."""
        uni_fp32, ng_fp32 = self.export_fp32_deltas(chunk_rows=chunk_rows)
        uni_p, uni_s = _pack_fp32_to_int4_chunked(uni_fp32, chunk_rows=chunk_rows)
        ng_p, ng_s = _pack_fp32_to_int4_chunked(ng_fp32, chunk_rows=chunk_rows)
        bloom_dict: Optional[Dict[str, torch.Tensor]] = None
        bloom_hashes = 3
        bloom_threshold = 3
        if self.use_bloom and self.bloom_filters is not None:
            bloom_dict = {
                ord_name: self.bloom_filters[ord_name].packed_counters.detach().cpu().clone()
                for ord_name in self.ORDER_NAMES
            }
            first_bf = self.bloom_filters[self.ORDER_NAMES[0]]
            bloom_hashes = int(first_bf.num_hashes)
            bloom_threshold = int(first_bf.threshold)
        return PackedInt4Cartridge(
            uni_packed_u8=uni_p,
            uni_scales_f16=uni_s,
            ng_packed_u8=ng_p,
            ng_scales_f16=ng_s,
            vocab_size=self.vocab_size,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            rows_per_head=self.rows_per_head,
            w_up_seed=self.w_up_seed,
            w_up_gain=self.w_up_gain,
            damped_rms_c=self.damped_rms_c,
            name=name,
            canon_lut_sha256=self.canon_lut_sha256(),
            use_bloom=self.use_bloom,
            bloom_packed_counters=bloom_dict,
            bloom_hashes=bloom_hashes,
            bloom_threshold=bloom_threshold,
        )

    @torch.no_grad()
    def load_int4_cartridge(
        self, cartridge: PackedInt4Cartridge, *, chunk_rows: int = 524_288
    ) -> None:
        """Round-trip load a packed INT4 cartridge into this table (verifying exact ABI, LUT & Bloom)."""
        if (
            cartridge.vocab_size != self.vocab_size
            or cartridge.num_heads != self.num_heads
            or cartridge.head_dim != self.head_dim
            or cartridge.rows_per_head != self.rows_per_head
        ):
            raise ValueError(
                f"Cartridge geometry mismatch: got ({cartridge.vocab_size}, {cartridge.num_heads}x{cartridge.head_dim}d, "
                f"{cartridge.rows_per_head}) vs expected ({self.vocab_size}, {self.num_heads}x{self.head_dim}d, {self.rows_per_head})"
            )
        if cartridge.w_up_seed != self.w_up_seed or not math.isclose(
            cartridge.w_up_gain, self.w_up_gain, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError(
                f"Cartridge Layer-2 projection mismatch: seed/gain=({cartridge.w_up_seed}, {cartridge.w_up_gain}) "
                f"!= ({self.w_up_seed}, {self.w_up_gain})"
            )
        if not math.isclose(cartridge.damped_rms_c, self.damped_rms_c, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Cartridge damped_rms_c mismatch: {cartridge.damped_rms_c} != {self.damped_rms_c}"
            )
        if cartridge.canon_lut_sha256 and cartridge.canon_lut_sha256 != self.canon_lut_sha256():
            raise ValueError(
                f"Cartridge canon_lut_sha256 mismatch: {cartridge.canon_lut_sha256[:12]} != {self.canon_lut_sha256()[:12]}"
            )
        if bool(cartridge.use_bloom) != bool(self.use_bloom):
            raise ValueError(
                f"Cartridge use_bloom mismatch: cartridge={cartridge.use_bloom} != table={self.use_bloom}"
            )
        uni_fp32, ng_fp32 = cartridge.to_fp32_deltas(chunk_rows=chunk_rows)
        self.load_fp32_deltas(uni_fp32, ng_fp32, chunk_rows=chunk_rows)
        if self.use_bloom and self.bloom_filters is not None:
            if not cartridge.bloom_packed_counters:
                raise ValueError("Cartridge has use_bloom=True but missing bloom_packed_counters!")
            dev = self.uni_w_i8.device
            for ord_name in self.ORDER_NAMES:
                if ord_name not in cartridge.bloom_packed_counters:
                    raise ValueError(f"Cartridge missing bloom counters for order {ord_name!r}")
                self.bloom_filters[ord_name].packed_counters.copy_(
                    cartridge.bloom_packed_counters[ord_name].to(device=dev, dtype=torch.uint8)
                )


CartridgeLike = Union[Tier2CartridgeEngram, PackedInt4Cartridge, Tuple[torch.Tensor, torch.Tensor]]


def _extract_cartridge_spec_and_fp32(
    item: CartridgeLike, *, chunk_rows: int = 524_288, allow_bloom: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
    if isinstance(item, Tier2CartridgeEngram):
        if item.use_bloom and not allow_bloom:
            raise ValueError(
                "Zero-Router Linear Cartridge Algebra requires use_bloom=False (nonlinear per-pack "
                "Bloom admission masks break W_1 + W_2 linearity; export dense/unmasked deltas instead)."
            )
        uni, ng = item.export_fp32_deltas(chunk_rows=chunk_rows)
        spec = {
            "vocab_size": item.vocab_size,
            "num_heads": item.num_heads,
            "head_dim": item.head_dim,
            "rows_per_head": item.rows_per_head,
            "w_up_seed": item.w_up_seed,
            "w_up_gain": item.w_up_gain,
            "damped_rms_c": item.damped_rms_c,
            "canon_lut_sha256": item.canon_lut_sha256(),
            "use_bloom": False,
        }
        return uni, ng, spec
    if isinstance(item, PackedInt4Cartridge):
        if item.use_bloom and not allow_bloom:
            raise ValueError(
                "Zero-Router Linear Cartridge Algebra requires use_bloom=False (per-pack Bloom "
                "masks break linear cartridge addition/subtraction)."
            )
        uni, ng = item.to_fp32_deltas(chunk_rows=chunk_rows)
        spec = {
            "vocab_size": item.vocab_size,
            "num_heads": item.num_heads,
            "head_dim": item.head_dim,
            "rows_per_head": item.rows_per_head,
            "w_up_seed": item.w_up_seed,
            "w_up_gain": item.w_up_gain,
            "damped_rms_c": item.damped_rms_c,
            "canon_lut_sha256": item.canon_lut_sha256,
            "use_bloom": False,
        }
        return uni, ng, spec
    if isinstance(item, tuple) and len(item) == 2:
        uni, ng = item
        return uni.detach().float().cpu().clone(), ng.detach().float().cpu().clone(), None
    raise TypeError(f"Unsupported cartridge type: {type(item).__name__}")


def _assert_compatible_specs(ref: Optional[Dict[str, Any]], cur: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if ref is None:
        return cur
    if cur is None:
        return ref
    for k in ("vocab_size", "num_heads", "head_dim", "rows_per_head", "w_up_seed"):
        if ref[k] != cur[k]:
            raise ValueError(f"Cartridge Algebra subspace mismatch on {k}: {ref[k]} != {cur[k]}")
    if not math.isclose(float(ref["w_up_gain"]), float(cur["w_up_gain"]), rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Cartridge Algebra w_up_gain mismatch: {ref['w_up_gain']} != {cur['w_up_gain']}"
        )
    if not math.isclose(float(ref["damped_rms_c"]), float(cur["damped_rms_c"]), rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Cartridge Algebra damped_rms_c mismatch: {ref['damped_rms_c']} != {cur['damped_rms_c']}"
        )
    ref_lut = str(ref.get("canon_lut_sha256", ""))
    cur_lut = str(cur.get("canon_lut_sha256", ""))
    if ref_lut and cur_lut and ref_lut != cur_lut:
        raise ValueError(f"Cartridge Algebra canon_lut_sha256 mismatch: {ref_lut[:12]} != {cur_lut[:12]}")
    return ref


@torch.no_grad()
def merge_cartridges(
    base: Optional[CartridgeLike],
    cartridges: Sequence[CartridgeLike],
    *,
    weights: Optional[Sequence[float]] = None,
    requantize_int4: bool = False,
    name: str = "merged_cartridge",
    chunk_rows: int = 524_288,
) -> Union[PackedInt4Cartridge, Tuple[torch.Tensor, torch.Tensor]]:
    """Zero-Router Linear Cartridge Addition: ``W_merged = W_base + sum_i alpha_i * Delta_i``.

    Validated in Gate E4a (`96.2%` FP32 / `96.0%` INT4 simultaneous retention across
    disjoint unseen domains with zero router overhead and zero dev_locked collateral).
    """
    if not cartridges and base is None:
        raise ValueError("merge_cartridges requires at least base or one cartridge")
    if weights is not None and len(weights) != len(cartridges):
        raise ValueError(f"len(weights)={len(weights)} != len(cartridges)={len(cartridges)}")
    alphas = [1.0] * len(cartridges) if weights is None else [float(w) for w in weights]

    spec: Optional[Dict[str, Any]] = None
    if base is not None:
        acc_uni, acc_ng, spec = _extract_cartridge_spec_and_fp32(base, chunk_rows=chunk_rows)
    else:
        acc_uni = acc_ng = None

    for item, alpha in zip(cartridges, alphas):
        u_i, g_i, s_i = _extract_cartridge_spec_and_fp32(item, chunk_rows=chunk_rows)
        spec = _assert_compatible_specs(spec, s_i)
        if acc_uni is None:
            acc_uni = u_i * alpha
            acc_ng = g_i * alpha
        else:
            assert acc_ng is not None
            if u_i.shape != acc_uni.shape or g_i.shape != acc_ng.shape:
                raise ValueError(
                    f"Shape mismatch during merge_cartridges: {tuple(u_i.shape)}/{tuple(g_i.shape)} "
                    f"!= {tuple(acc_uni.shape)}/{tuple(acc_ng.shape)}"
                )
            acc_uni.add_(u_i, alpha=alpha)
            acc_ng.add_(g_i, alpha=alpha)

    assert acc_uni is not None and acc_ng is not None
    if requantize_int4:
        if spec is None:
            raise ValueError("requantize_int4=True requires cartridge metadata (pass Tier2CartridgeEngram or PackedInt4Cartridge)")
        uni_p, uni_s = _pack_fp32_to_int4_chunked(acc_uni, chunk_rows=chunk_rows)
        ng_p, ng_s = _pack_fp32_to_int4_chunked(acc_ng, chunk_rows=chunk_rows)
        return PackedInt4Cartridge(
            uni_packed_u8=uni_p,
            uni_scales_f16=uni_s,
            ng_packed_u8=ng_p,
            ng_scales_f16=ng_s,
            vocab_size=int(spec["vocab_size"]),
            num_heads=int(spec["num_heads"]),
            head_dim=int(spec["head_dim"]),
            rows_per_head=int(spec["rows_per_head"]),
            w_up_seed=int(spec["w_up_seed"]),
            w_up_gain=float(spec["w_up_gain"]),
            damped_rms_c=float(spec["damped_rms_c"]),
            name=name,
            canon_lut_sha256=str(spec.get("canon_lut_sha256", "")),
            use_bloom=False,
        )
    return acc_uni, acc_ng


@torch.no_grad()
def unlearn_cartridge(
    merged: CartridgeLike,
    c_remove: CartridgeLike,
    *,
    gamma: float = 1.0,
    requantize_int4: bool = False,
    name: str = "unlearned_cartridge",
    chunk_rows: int = 524_288,
) -> Union[PackedInt4Cartridge, Tuple[torch.Tensor, torch.Tensor]]:
    """Zero-Router Surgical Cartridge Unlearning: ``W_out = W_merged - gamma * Delta_remove``.

    Validated in Gate E4a (`1e-6` FP32 / `99.75%` INT4 recovery of remaining domain;
    up to `1,346.5x` composed unlearning selectivity on 2x16d).
    """
    return merge_cartridges(
        base=merged,
        cartridges=[c_remove],
        weights=[-float(gamma)],
        requantize_int4=requantize_int4,
        name=name,
        chunk_rows=chunk_rows,
    )


# ---------------------------------------------------------------------------
# 3. StrangerSDKRegularizer (Carbon + Ergo Multi-Sidecar Bus Contract)
# ---------------------------------------------------------------------------


@dataclass
class StrangerSDKConfig:
    """Locked Stranger Sidecar SDK Training & Mount Calibration Contract."""

    p_drop: float = 0.20  # Per-socket self-dropout during training (identity at eval)
    p_interf: float = 0.50  # Span-correlated foreign residual & KV perturbation prob
    max_foreign_rms: float = 0.30  # Bounded foreign perturbation RMS <= 0.30 * RMS(h)
    foreign_rank: int = 8  # Low-rank orthogonal synthetic foreign subspace
    foreign_mean_span: int = 24  # Geometric span length for span-correlated noise
    graduated_clamp_taus: Tuple[float, float, float, float] = DEFAULT_GRADUATED_CLAMPS
    enforce_bos_sys_zero_mask: bool = True
    # Zero-trust mount calibration:
    calib_hub_rank: int = 16  # U_{1,16} top-16 hub PCs projected out at Socket 1
    calib_beta0: float = 16.0  # LogSumExp inverse temperature
    calib_target_fpr: float = 0.02  # Exact FPR = 2.0% on neutral probe
    calib_max_ood_delta_rms: float = 0.50  # Reject runaway OOD packs at mount time

    def __post_init__(self) -> None:
        if not (0.0 <= self.p_drop < 1.0):
            raise ValueError(f"p_drop must be in [0, 1), got {self.p_drop}")
        if not (0.0 <= self.p_interf <= 1.0):
            raise ValueError(f"p_interf must be in [0, 1], got {self.p_interf}")
        if not (0.0 <= self.max_foreign_rms <= 1.0):
            raise ValueError(f"max_foreign_rms must be in [0, 1], got {self.max_foreign_rms}")
        if self.foreign_rank <= 0 or self.foreign_mean_span <= 0:
            raise ValueError("foreign_rank and foreign_mean_span must be > 0")
        if not (0.0 < self.calib_target_fpr < 0.5):
            raise ValueError(f"calib_target_fpr must be in (0, 0.5), got {self.calib_target_fpr}")


@dataclass
class MountCalibrationProfile:
    """Zero-trust host-side mount calibration profile (computed on neutral probe)."""

    schema_version: str
    pack_name: str
    pack_weights_sha256: str
    socket_name: str
    hub_rank: int
    beta0: float
    target_fpr: float
    calib_fpr: float
    empirical_fpr: float
    tau_p: float
    sigma_p: float
    probe_valid_tokens: int
    holdout_valid_tokens: int
    u1_hub_pcs_sha256: str
    ood_socket_rel_rms_mean: Dict[str, float]
    ood_socket_rel_rms_max: Dict[str, float]
    passed_zero_trust_gate: bool
    gate_notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StrangerSDKRegularizer(nn.Module):
    """Enforces the Carbon + Ergo Stranger Sidecar SDK Contract during training & eval.

    1. Per-socket self-dropout (``p_drop=0.20`` train, bit-exact identity eval).
    2. Span-correlated foreign residual & prior-token KV perturbation injection
       (``p_interf=0.50``, bounded ``RMS <= 0.30 * RMS(h)``, orthogonal to ``h``,
       strictly zeroed on ``<bos>`` / system-header tokens).
    3. Graduated ``BusRMSClamp`` (``[0.30, 0.35, 0.50, 0.65]``) + ``<bos>``/system
       header zero-delta mask across all 4 sockets.
    """

    def __init__(
        self,
        config: Optional[StrangerSDKConfig] = None,
        *,
        socket_names: Tuple[str, ...] = CORE0_SOCKET_ORDER,
    ) -> None:
        super().__init__()
        self.config = config or StrangerSDKConfig()
        if len(self.config.graduated_clamp_taus) != len(socket_names):
            raise ValueError(
                f"graduated_clamp_taus length {len(self.config.graduated_clamp_taus)} != {len(socket_names)}"
            )
        self.socket_names = tuple(socket_names)
        self.socket_clamp_map: Dict[str, float] = {
            s: float(t) for s, t in zip(self.socket_names, self.config.graduated_clamp_taus)
        }

    def _sample_span_mask(
        self,
        bsz: int,
        seq_len: int,
        device: torch.device,
        *,
        prob: float,
        mean_span: int,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample span-correlated binary mask ``[B, S]`` with marginal active rate ``~prob``.

        Starts contiguous spans of geometric length ``mean_span`` so perturbations
        simulate real multi-token foreign domain spans rather than i.i.d. token flicker.
        """
        if prob <= 0.0 or seq_len == 0:
            return torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        if prob >= 1.0 and mean_span >= seq_len:
            return torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        # Exact stationary boxcar occupancy:
        # For window width W, P(any start in [t-W+1..t]) = 1 - (1 - p_start)^W = prob
        # => p_start = 1 - (1 - prob)^(1/W). Sampling seq_len + W - 1 pre-padded positions
        # guarantees exact stationary occupancy == prob at EVERY token 0..seq_len-1!
        win = max(1, min(int(mean_span), seq_len))
        p_start = 1.0 - (1.0 - float(prob)) ** (1.0 / float(win))
        gen_dev = generator.device if generator is not None else device
        starts = (
            torch.rand((bsz, seq_len + win - 1), device=gen_dev, generator=generator) < p_start
        )
        active = F.max_pool1d(starts.float().unsqueeze(1), kernel_size=win, stride=1).squeeze(1) > 0.5
        return active.to(device=device)

    @torch.no_grad()
    def sample_foreign_residual_perturbation(
        self,
        h: torch.Tensor,
        *,
        bos_sys_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Synthesize a span-correlated orthogonal foreign residual delta (``RMS <= 0.30 * RMS(h)``).

        Strictly zero during ``eval()`` or when ``p_interf == 0.0``. Injected into the
        frozen trunk residual stream BEFORE trunk Core blocks so downstream attention
        K/V projections carry realistic foreign-sidecar KV trajectories!
        """
        if (not self.training) or self.config.p_interf <= 0.0 or self.config.max_foreign_rms <= 0.0:
            return torch.zeros_like(h)

        bsz, seq_len, hidden = h.shape
        dev = h.device
        gen_dev = generator.device if generator is not None else dev

        span_mask = self._sample_span_mask(
            bsz,
            seq_len,
            dev,
            prob=self.config.p_interf,
            mean_span=self.config.foreign_mean_span,
            generator=generator,
        )
        if bos_sys_mask is not None and self.config.enforce_bos_sys_zero_mask:
            span_mask = span_mask & (~bos_sys_mask.to(device=dev, dtype=torch.bool))
        if not bool(span_mask.any()):
            return torch.zeros_like(h)

        rank = min(self.config.foreign_rank, hidden)
        # Low-rank subspace basis [B, rank, H] + per-token coefficients [B, S, rank]
        basis = torch.randn((bsz, rank, hidden), device=gen_dev, generator=generator, dtype=torch.float32)
        coeffs = torch.randn((bsz, seq_len, rank), device=gen_dev, generator=generator, dtype=torch.float32)
        # Smooth coefficients slightly along time so foreign deltas stay coherent inside spans
        if seq_len >= 3:
            coeffs = F.avg_pool1d(
                coeffs.transpose(1, 2), kernel_size=3, stride=1, padding=1
            ).transpose(1, 2)
        raw = torch.bmm(coeffs, basis).to(device=dev)  # [B, S, H] FP32

        # Project strictly orthogonal to h so perturbation mimics an independent foreign pack
        h_f32 = h.detach().float()
        h_norm_sq = h_f32.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        proj = (raw * h_f32).sum(dim=-1, keepdim=True) / h_norm_sq
        orth = raw - proj * h_f32

        # Scale strictly to target relative RMS ~ Uniform(0, max_foreign_rms) vs UNBIASED RMS(h)!
        target_rel = (
            torch.rand((bsz, 1, 1), device=gen_dev, generator=generator, dtype=torch.float32).to(dev)
            * float(self.config.max_foreign_rms)
        )
        h_rms_raw = torch.sqrt(h_f32.pow(2).mean(dim=-1, keepdim=True))
        nonzero_h = h_rms_raw > 0.0
        orth_rms = torch.sqrt(orth.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        scaled = torch.where(
            nonzero_h,
            orth * (target_rel * h_rms_raw / orth_rms),
            torch.zeros_like(orth),
        )

        # Hard safety verification: strictly <= max_foreign_rms * RMS(h) even as RMS(h) -> 0
        max_cap = float(self.config.max_foreign_rms) * h_rms_raw
        s_rms = torch.sqrt(scaled.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        scaled = scaled * torch.clamp(max_cap / s_rms, max=1.0)
        scaled = scaled * span_mask.unsqueeze(-1).to(torch.float32)
        return scaled.to(h.dtype)

    def apply_socket_contract(
        self,
        socket_name: str,
        h_in: torch.Tensor,
        delta: torch.Tensor,
        *,
        bos_sys_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        disable_self_dropout: bool = False,
    ) -> Tuple[torch.Tensor, bool]:
        """Apply per-socket self-dropout (train only), graduated BusRMSClamp, and BOS/header zeroing.

        Samples the tiny ``[B, 1, 1]`` keep mask on CPU so ``dropped_any`` NEVER triggers
        a GPU->CPU sync stall!
        """
        if socket_name not in self.socket_clamp_map:
            raise KeyError(
                f"Unknown socket {socket_name!r}; expected one of {self.socket_names}"
            )
        tau = self.socket_clamp_map[socket_name]

        # 1. Graduated BusRMSClamp ([0.30, 0.35, 0.50, 0.65])
        d_out = bus_rms_clamp(h_in, delta, tau=tau)

        # 2. Per-socket stochastic-depth self-dropout (p_drop=0.20 train; bit-exact identity eval).
        # Note: Residual stochastic depth intentionally does NOT apply 1/(1-p_drop) inverted scaling
        # because sidecar deltas are additive residual updates bounded by graduated BusRMSClamp.
        # Disabled on Core0-Neg-Anchor KL steps so non-abstaining sockets cannot hide behind p_drop.
        dropped_any = False
        if self.training and (not disable_self_dropout) and self.config.p_drop > 0.0:
            bsz = h_in.shape[0]
            if generator is not None and generator.device.type == "cpu":
                keep_cpu = torch.rand((bsz, 1, 1), device="cpu", generator=generator) >= float(
                    self.config.p_drop
                )
            else:
                keep_cpu = torch.rand((bsz, 1, 1), device="cpu") >= float(self.config.p_drop)
            dropped_any = bool((~keep_cpu).any())
            d_out = d_out * keep_cpu.to(device=h_in.device, dtype=d_out.dtype, non_blocking=True)

        # 3. Exact <bos> / system-header zero-delta guard
        if bos_sys_mask is not None and self.config.enforce_bos_sys_zero_mask:
            keep_tok = (~bos_sys_mask.to(device=d_out.device, dtype=torch.bool)).unsqueeze(-1)
            d_out = torch.where(keep_tok, d_out, torch.zeros_like(d_out))

        return d_out, dropped_any


def extract_hub_principal_components(
    hidden_states: torch.Tensor,
    *,
    hub_rank: int = 16,
) -> torch.Tensor:
    """Compute top-``hub_rank`` orthonormal principal directions ``U [H, k]`` via SVD.

    Args:
        hidden_states: ``[N, H]`` float tensor of neutral probe Socket-1 activations.
        hub_rank: Number of hub PCs to extract (locked Carbon default = 16).
    """
    if hidden_states.ndim != 2:
        raise ValueError(f"Expected 2D hidden_states [N, H], got {tuple(hidden_states.shape)}")
    n_tok, hidden = hidden_states.shape
    k = min(int(hub_rank), hidden - 1, max(1, n_tok - 1))
    if k <= 0:
        return torch.zeros((hidden, 0), dtype=torch.float32)
    h_f32 = hidden_states.detach().float().cpu()
    # Centering is optional for uncentered second-moment cone E[h h^T]; using uncentered
    # SVD captures the exact anisotropic hub cone U_hub (mean direction + top 15 PCs!).
    _, _, vh = torch.linalg.svd(h_f32, full_matrices=False)
    u = vh[:k].t().contiguous()  # [H, k], orthonormal columns
    return u


def whiten_project_out_hub(x: torch.Tensor, u_hub: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project out ``u_hub [H, k]`` from last dim of ``x`` and L2-normalize."""
    x_f32 = x.float()
    if u_hub.numel() > 0:
        u = u_hub.to(device=x_f32.device, dtype=torch.float32)
        x_f32 = x_f32 - (x_f32 @ u) @ u.t()
    return F.normalize(x_f32, dim=-1, eps=eps)


def compute_sidecar_weights_sha256(
    sidecar: Union[Core0SidecarModule, DualHookMoESidecar],
    tier2_engram: Optional[Tier2CartridgeEngram] = None,
    *,
    export_dtype: Optional[torch.dtype] = None,
    tier2_cartridge: Optional[PackedInt4Cartridge] = None,
) -> str:
    """Compute a canonical SHA-256 over the EXACT exported safetensor payloads.

    When ``export_dtype`` / ``tier2_cartridge`` are provided (as in ``export_omnipack_artifact``),
    hashes the exact BF16/FP32 sidecar tensors (excluding ``mount_u1_hub_pcs``) and packed INT4
    Tier-2 cartridge tensors so any mounting host can verify ``pack_weights_sha256`` bit-for-bit!
    """
    h = hashlib.sha256()
    sd = sidecar.state_dict()
    for k in sorted(sd.keys()):
        if k == "mount_u1_hub_pcs":
            continue
        t = sd[k].detach().cpu().contiguous()
        if export_dtype is not None and t.is_floating_point() and not any(
            pin in k for pin in ("alpha", "expert_bias")
        ):
            t = t.to(export_dtype)
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    if tier2_cartridge is not None:
        t2_tensors, _ = tier2_cartridge.to_safetensors_dict()
        for k in sorted(t2_tensors.keys()):
            t = t2_tensors[k].detach().cpu().contiguous()
            h.update(f"tier2_int4.{k}".encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            h.update(str(t.dtype).encode("utf-8"))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif tier2_engram is not None:
        for k in ("uni_w_i8", "uni_scale", "ng_w_i8", "ng_scale", "w_up_t2"):
            t = getattr(tier2_engram, k).detach().cpu().contiguous()
            h.update(f"tier2.{k}".encode("utf-8"))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def calibrate_mount_profile(
    trunk: Core0LoopedTrunk,
    sidecar: Union[Core0SidecarModule, DualHookMoESidecar],
    neutral_probe_tokens: torch.Tensor,
    *,
    tier1_engram: Optional[Union[MultiHeadEngramTable, HeadParallelArmF3Engram]] = None,
    tier2_engram: Optional[Tier2CartridgeEngram] = None,
    regularizer: Optional[StrangerSDKRegularizer] = None,
    u1_hub_pcs: Optional[torch.Tensor] = None,
    num_loops: int = 2,
    pack_name: str = "unnamed_pack",
    config: Optional[StrangerSDKConfig] = None,
    export_dtype: Optional[torch.dtype] = None,
    tier2_cartridge: Optional[PackedInt4Cartridge] = None,
) -> Tuple[MountCalibrationProfile, torch.Tensor]:
    """Zero-Trust Host-Side Mount Calibration on a neutral probe (Carbon Section 4.2 + 4.3).

    Note for multi-rank runs: if ``tier1_engram`` is a ``HeadParallelArmF3Engram``,
    ALL ranks MUST call this function cooperatively with identical broadcasted probe tokens.

    Hardened against ALL P0/P1 traps:
      - Fail-CLOSED on ANY NaN/Inf in router scores, thresholds, or sidecar deltas.
      - Extracts trunk-only ``U_{1,16}`` BEFORE any Tier-2 injection (zero contamination!).
      - Folds learned ``layer1.norm.weight`` into ``w_router`` before whitening.
      - Audits OOD socket RMS along the TRUE cascaded multi-loop serving pass (with Tier-2
        and prior contracted socket deltas flowing across layers/loops!).
      - Splits whitened activations 50/50 for split-conformal ``tau_p`` vs held-out FPR.
      - Requires full ABI socket coverage and binds cryptographically to exported weights.
    """
    cfg = config or (regularizer.config if regularizer is not None else StrangerSDKConfig())
    reg = regularizer or StrangerSDKRegularizer(cfg)
    raw_sidecar = sidecar.sidecar if isinstance(sidecar, Core0SidecarModule) else sidecar
    pack_sha = compute_sidecar_weights_sha256(
        sidecar,
        tier2_engram=tier2_engram,
        export_dtype=export_dtype,
        tier2_cartridge=tier2_cartridge,
    )

    prev_trunk_mode = trunk.training
    prev_sc_mode = sidecar.training
    prev_reg_mode = reg.training
    try:
        trunk.eval()
        sidecar.eval()
        reg.eval()

        device = next(trunk.parameters()).device
        toks = neutral_probe_tokens.to(device=device, dtype=torch.int64)
        if toks.ndim == 1:
            toks = toks.unsqueeze(0)
        bos_sys_mask = vectorized_bos_sys_mask_tensor(toks).to(device=device)
        valid_mask = ~bos_sys_mask

        # 1. Run frozen Prelude + Tier-1 ONCE
        _, seq_len = toks.shape
        x = trunk.w_in(trunk.embed_tokens(toks))
        cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)

        if tier1_engram is not None and trunk.config.tier1_engram_layer == 0:
            e_t1 = tier1_engram(toks, update_bloom=False, validate_bounds=False)
            x = x + trunk.tier1_engram_proj(e_t1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)

        for block in trunk.prelude:
            x, _ = block(x, cos, sin, shared_kv=None)

        if tier1_engram is not None and trunk.config.tier1_engram_layer == 2:
            e_t1 = tier1_engram(toks, update_bloom=False, validate_bounds=False)
            e_in = e_t1.to(trunk.tier1_engram_proj.weight.dtype)
            if trunk.tier1_engram_ctx_gate is not None and trunk.tier1_engram_norm is not None:
                bsz_t, seq_t, _ = x.shape
                n_sub = trunk.config.tier1_engram_num_subheads
                sub_dim = trunk.config.engram_dim // n_sub
                g = torch.sigmoid(trunk.tier1_engram_ctx_gate(trunk.tier1_engram_norm(x)))
                e_in = (
                    e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
                ).view(bsz_t, seq_t, trunk.config.engram_dim)
            x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

        # 2. Extract trunk-only clean Socket-1 state (strictly BEFORE any Tier-2 injection!)
        core_sockets = trunk.config.to_bus_abi().core_hook_sockets
        sock1_name = core_sockets[0]
        clean_e0 = x
        clean_inj = trunk.w_inj(clean_e0)
        clean_state = trunk._loop_inject(clean_e0, clean_e0, clean_inj, use_ckpt=False)
        clean_sock1_h, _ = trunk.core[0](clean_state, cos, sin, shared_kv=None)

        h_valid = clean_sock1_h[valid_mask]  # [N_valid, H]
        n_total = int(h_valid.shape[0])
        min_req = max(32, 2 * int(cfg.calib_hub_rank))
        if n_total < min_req:
            raise ValueError(
                f"Neutral calibration probe needs >= {min_req} non-header tokens "
                f"(for hub_rank={cfg.calib_hub_rank} + 2% tail), got {n_total}"
            )

        if u1_hub_pcs is None:
            u_hub = extract_hub_principal_components(h_valid, hub_rank=cfg.calib_hub_rank)
        else:
            u_hub = u1_hub_pcs.detach().float().cpu().contiguous()
            if u_hub.ndim != 2 or u_hub.shape[0] != trunk.config.hidden_size:
                raise ValueError(
                    f"u1_hub_pcs shape {tuple(u_hub.shape)} != expected ({trunk.config.hidden_size}, k)"
                )
            if not bool(torch.isfinite(u_hub).all()):
                raise ValueError("Non-finite values in caller-supplied u1_hub_pcs")
            if u_hub.shape[1] > 0:
                orth_err = float((u_hub.t() @ u_hub - torch.eye(u_hub.shape[1])).abs().max().item())
                if orth_err > 1e-3:
                    raise ValueError(f"Caller-supplied u1_hub_pcs is not orthonormal (max_err={orth_err:.3e})")

        split_idx = n_total // 2
        h_cal = h_valid[:split_idx]
        h_hold = h_valid[split_idx:]

        gate_notes: List[str] = []
        passed = True

        # Fold learned Socket-1 RMSNorm affine scale into router keys before whitening!
        layer1 = raw_sidecar.sockets[sock1_name]
        w_router = layer1.router.weight.detach().float() * layer1.norm.weight.detach().float().unsqueeze(0)
        if not bool(torch.isfinite(w_router).all()) or not bool(torch.isfinite(h_valid).all()):
            passed = False
            gate_notes.append("FAIL: Non-finite router weights or Socket-1 probe activations detected")

        h_cal_hat = whiten_project_out_hub(h_cal, u_hub)
        h_hold_hat = whiten_project_out_hub(h_hold, u_hub)
        w_hat = whiten_project_out_hub(w_router, u_hub)

        beta0 = float(cfg.calib_beta0)
        lse_cal = (1.0 / beta0) * torch.logsumexp(beta0 * (h_cal_hat @ w_hat.t()), dim=-1)
        lse_hold = (1.0 / beta0) * torch.logsumexp(beta0 * (h_hold_hat @ w_hat.t()), dim=-1)

        if not bool(torch.isfinite(lse_cal).all()) or not bool(torch.isfinite(lse_hold).all()):
            passed = False
            gate_notes.append("FAIL: Non-finite Socket-1 LSE affinity scores")
            tau_p = float("nan")
            sigma_p = float("nan")
            calib_fpr = 1.0
            holdout_fpr = 1.0
        else:
            sorted_cal, _ = torch.sort(lse_cal)
            n_cal = int(sorted_cal.numel())
            # Split-conformal finite-sample upper quantile: E[holdout_fpr] <= target_fpr!
            q_idx = min(n_cal - 1, max(0, int(math.ceil((1.0 - cfg.calib_target_fpr) * (n_cal + 1))) - 1))
            tau_p = float(sorted_cal[q_idx].item())
            q25 = float(torch.quantile(lse_cal, 0.25).item())
            q75 = float(torch.quantile(lse_cal, 0.75).item())
            sigma_p = max(q75 - q25, 1e-4)
            calib_fpr = float((lse_cal > tau_p).float().mean().item())
            holdout_fpr = float((lse_hold > tau_p).float().mean().item())
            if not (math.isfinite(tau_p) and math.isfinite(sigma_p)):
                passed = False
                gate_notes.append("FAIL: Non-finite calibrated (tau_p, sigma_p)")
            n_hold = int(lse_hold.numel())
            se_hold = math.sqrt(cfg.calib_target_fpr * (1.0 - cfg.calib_target_fpr) / max(n_hold, 1))
            if calib_fpr > cfg.calib_target_fpr + (2.0 / max(n_cal, 1)):
                passed = False
                gate_notes.append(f"FAIL: Calibration FPR {calib_fpr:.4f} > target {cfg.calib_target_fpr:.4f}")
            if holdout_fpr > cfg.calib_target_fpr + max(3.5 * se_hold, 0.03):
                passed = False
                gate_notes.append(
                    f"FAIL: Held-out FPR {holdout_fpr:.4f} exceeded tolerance for target {cfg.calib_target_fpr:.4f}"
                )

        # 3. Cascaded closed-loop serving OOD audit (with Tier-2 + prior contracted socket deltas!)
        e_0 = clean_e0
        if tier2_engram is not None:
            prev_t2 = tier2_engram.training
            tier2_engram.eval()
            try:
                e_t2 = tier2_engram(toks, update_bloom=False, validate_bounds=False)
                t2_d = tier2_engram.project_to_layer2(e_t2, target_dtype=e_0.dtype)
                t2_d = torch.where(valid_mask.unsqueeze(-1), t2_d, torch.zeros_like(t2_d))
                e_0 = e_0 + t2_d
            finally:
                tier2_engram.train(prev_t2)

        inj_e0 = trunk.w_inj(e_0)
        shared_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * trunk.config.n_core
        pinned_routes: Dict[str, RoutingDecision] = {}
        ood_mean_acc: Dict[str, List[float]] = {}
        ood_max_acc: Dict[str, float] = {}
        audited_sockets: set[str] = set()

        def _audit_socket_step(s_name: str, h_cur: torch.Tensor, loop_i: int) -> torch.Tensor:
            nonlocal passed
            if not sidecar.has_socket(s_name):
                passed = False
                gate_notes.append(f"FAIL: Missing required ABI socket {s_name!r} during mount audit")
                return h_cur
            audited_sockets.add(s_name)
            raw_d, dec = sidecar.compute_socket_delta(
                s_name,
                h_cur,
                e_pack=None,
                loop_idx=loop_i,
                pinned_routing=pinned_routes.get(s_name),
            )
            if loop_i == 0 and s_name in core_sockets:
                pinned_routes[s_name] = dec
            if not bool(torch.isfinite(raw_d).all()):
                passed = False
                gate_notes.append(f"FAIL: Socket {s_name} (loop={loop_i}) produced non-finite raw delta")
                return h_cur
            safe_d, _ = reg.apply_socket_contract(
                s_name, h_cur, raw_d, bos_sys_mask=bos_sys_mask, disable_self_dropout=True
            )
            if not bool(torch.isfinite(safe_d).all()):
                passed = False
                gate_notes.append(f"FAIL: Socket {s_name} (loop={loop_i}) produced non-finite clamped delta")
                return h_cur
            h_rms = torch.sqrt(h_cur.float().pow(2).mean(dim=-1) + 1e-6)
            d_rms = torch.sqrt(safe_d.float().pow(2).mean(dim=-1))
            rel = (d_rms / h_rms)[valid_mask]
            if not bool(torch.isfinite(rel).all()):
                passed = False
                gate_notes.append(f"FAIL: Socket {s_name} (loop={loop_i}) relative OOD RMS is non-finite")
                return h_cur
            m_val = float(rel.mean().item())
            mx_val = float(rel.max().item())
            ood_mean_acc.setdefault(s_name, []).append(m_val)
            ood_max_acc[s_name] = max(ood_max_acc.get(s_name, 0.0), mx_val)
            if mx_val > cfg.calib_max_ood_delta_rms + 1e-4:
                passed = False
                gate_notes.append(
                    f"FAIL: Socket {s_name} (loop={loop_i}) OOD max rel RMS {mx_val:.4f} > {cfg.calib_max_ood_delta_rms:.4f}"
                )
            return h_cur + safe_d

        state = e_0
        for r in range(num_loops):
            state = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
            for c_idx, block in enumerate(trunk.core):
                kv_in = shared_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
                state, kv_out = block(state, cos, sin, shared_kv=kv_in)
                if r == 0 and trunk.config.use_shared_kv:
                    shared_kv[c_idx] = kv_out
                if c_idx < len(core_sockets):
                    state = _audit_socket_step(core_sockets[c_idx], state, r)

        for d_idx, block in enumerate(trunk.coda):
            state, _ = block(state, cos, sin, shared_kv=None)
            if d_idx == trunk.config.n_coda - 1:
                state = _audit_socket_step("coda_final", state, 0)

        for req_s in raw_sidecar.abi.all_sockets:
            if req_s not in audited_sockets:
                passed = False
                gate_notes.append(f"FAIL: Required ABI socket {req_s!r} was not audited")

        ood_mean = {k: round(sum(v) / len(v), 6) for k, v in ood_mean_acc.items()}
        ood_max = {k: round(v, 6) for k, v in ood_max_acc.items()}

        if not gate_notes and passed:
            gate_notes.append("PASS: Zero-trust mount calibration within held-out FPR & cascaded OOD RMS bounds")

        u_sha = hashlib.sha256(u_hub.numpy().tobytes()).hexdigest()
        profile = MountCalibrationProfile(
            schema_version="1.2.0",
            pack_name=pack_name,
            pack_weights_sha256=pack_sha,
            socket_name=sock1_name,
            hub_rank=int(u_hub.shape[1]),
            beta0=beta0,
            target_fpr=float(cfg.calib_target_fpr),
            calib_fpr=round(calib_fpr, 6),
            empirical_fpr=round(holdout_fpr, 6),
            tau_p=round(tau_p, 6) if math.isfinite(tau_p) else -1.0,
            sigma_p=round(sigma_p, 6) if math.isfinite(sigma_p) else -1.0,
            probe_valid_tokens=n_total,
            holdout_valid_tokens=int(h_hold.shape[0]),
            u1_hub_pcs_sha256=u_sha,
            ood_socket_rel_rms_mean=ood_mean,
            ood_socket_rel_rms_max=ood_max,
            passed_zero_trust_gate=passed,
            gate_notes=gate_notes,
        )
        return profile, u_hub
    finally:
        trunk.train(prev_trunk_mode)
        sidecar.train(prev_sc_mode)
        reg.train(prev_reg_mode)


# ---------------------------------------------------------------------------
# 4. Unified Frozen-Trunk + Tier-2 + Stranger-Regularized Sidecar Forward
# ---------------------------------------------------------------------------


def forward_frozen_trunk_with_sidecar(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    *,
    tier1_engram: Optional[Union[MultiHeadEngramTable, HeadParallelArmF3Engram]] = None,
    tier2_engram: Optional[Tier2CartridgeEngram] = None,
    sidecar: Optional[Union[Core0SidecarModule, DualHookMoESidecar]] = None,
    regularizer: Optional[StrangerSDKRegularizer] = None,
    bos_sys_mask: Optional[torch.Tensor] = None,
    num_loops: int = 2,
    grad_ckpt: bool = False,
    update_tier2_bloom: bool = False,
    record_tier2_bloom_for_ddp: bool = False,
    return_delta_l2: bool = False,
    return_base_hidden: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Run frozen Core0-500M trunk + sharded Tier-1 Engram + optional Tier-2 + Sidecar.

    Memory & Contract Guarantees:
      1. Prelude + Tier-1 Engram execute strictly under ``torch.no_grad()`` (zero Prelude
         activation memory, zero gradients into frozen trunk weights).
      2. Tier-2 Engram injects at Layer 2 strictly through its dedicated frozen
         ``Orthogonal(gain=8.0)`` ``w_up_t2`` (NEVER ``trunk.tier1_engram_proj``!).
      3. During ``regularizer.training``, span-correlated foreign residual perturbations
         (``p_interf=0.50``, ``RMS <= 0.30``) are injected BEFORE Core blocks so both
         current-socket states and downstream shared/causal KV projections expose the
         sidecar to foreign KV trajectories!
      4. Sidecar deltas pass through per-socket self-dropout (``p_drop=0.20`` train),
         graduated ``BusRMSClamp`` (``[0.30, 0.35, 0.50, 0.65]``), and ``<bos>``/header
         zeroing.
      5. ``grad_ckpt`` is activated ONLY on blocks whose inputs actually require grad
         (zero PyTorch checkpoint warnings, minimal recomputation).
    """
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {num_loops}")
    _, seq_len = token_ids.shape
    dev = token_ids.device

    if bos_sys_mask is None:
        bos_sys_mask = vectorized_bos_sys_mask_tensor(token_ids).to(device=dev)
    else:
        bos_sys_mask = bos_sys_mask.to(device=dev, dtype=torch.bool)

    # Enforce BusRMSClamp + BOS/header zero-delta contract even when regularizer is omitted!
    if sidecar is not None and regularizer is None:
        regularizer = StrangerSDKRegularizer(StrangerSDKConfig(p_drop=0.0, p_interf=0.0)).to(dev)
        regularizer.eval()
    if sidecar is not None:
        raw_sc = sidecar.sidecar if isinstance(sidecar, Core0SidecarModule) else sidecar
        if getattr(raw_sc.config, "use_engram_context_gate", False):
            raise ValueError(
                "use_engram_context_gate=True is incompatible with Layer-2 Tier2CartridgeEngram "
                "injection (sockets receive e_pack=None); disable use_engram_context_gate."
            )

    # 1. Frozen Prelude + Frozen Tier-1 Engram under no_grad()
    with torch.no_grad():
        x = trunk.w_in(trunk.embed_tokens(token_ids))
        cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)

        if tier1_engram is not None and trunk.config.tier1_engram_layer == 0:
            e_t1 = tier1_engram(token_ids, update_bloom=False, validate_bounds=False)
            e_in = e_t1 if torch.is_autocast_enabled() else e_t1.to(trunk.tier1_engram_proj.weight.dtype)
            x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

        h0 = x
        for p_idx, block in enumerate(trunk.prelude):
            x, _ = block(x, cos, sin, shared_kv=None)
            if p_idx == 0:
                h0 = x

        if tier1_engram is not None and trunk.config.tier1_engram_layer == 2:
            e_t1 = tier1_engram(token_ids, update_bloom=False, validate_bounds=False)
            e_in = e_t1 if torch.is_autocast_enabled() else e_t1.to(trunk.tier1_engram_proj.weight.dtype)
            if trunk.tier1_engram_ctx_gate is not None and trunk.tier1_engram_norm is not None:
                bsz_t, seq_t, _ = x.shape
                n_sub = trunk.config.tier1_engram_num_subheads
                sub_dim = trunk.config.engram_dim // n_sub
                g = torch.sigmoid(trunk.tier1_engram_ctx_gate(trunk.tier1_engram_norm(x)))
                e_in = (
                    e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
                ).view(bsz_t, seq_t, trunk.config.engram_dim)
            x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

        x_pre_t2 = x.detach()
        h0_det = h0.detach()
        cos_det = cos.detach()
        sin_det = sin.detach()

    # Sample foreign residual + prior-token KV noise ONCE so u_base (for Core0-Neg-Anchor KL)
    # and u_out see the EXACT same foreign perturbation (zero noise-cancellation incentive!).
    f_noise_r0: Optional[torch.Tensor] = None
    foreign_injected = False
    if regularizer is not None and regularizer.training and regularizer.config.p_interf > 0.0:
        f_noise_r0 = regularizer.sample_foreign_residual_perturbation(
            x_pre_t2, bos_sys_mask=bos_sys_mask, generator=generator
        )
        foreign_injected = True

    # Optional clean base-trunk forward for Core0-Neg-Anchor KL (reuses Prelude + Tier-1 + identical f_noise_r0!)
    u_base: Optional[torch.Tensor] = None
    if return_base_hidden:
        with torch.no_grad():
            b_e0 = x_pre_t2
            b_inj = trunk.w_inj(b_e0)
            b_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * trunk.config.n_core
            b_state = b_e0
            for r in range(num_loops):
                b_state = trunk._loop_inject(b_state, b_e0, b_inj, use_ckpt=False)
                if r == 0 and f_noise_r0 is not None:
                    b_state = b_state + f_noise_r0
                for c_idx, block in enumerate(trunk.core):
                    kv_in = b_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
                    b_state, kv_out = block(b_state, cos_det, sin_det, shared_kv=kv_in)
                    if r == 0 and trunk.config.use_shared_kv:
                        b_kv[c_idx] = kv_out
            for block in trunk.coda:
                b_state, _ = block(b_state, cos_det, sin_det, shared_kv=None)
            u_base = trunk.w_out(trunk.final_norm(b_state)).detach()

    # 2. Layer-2 Tier-2 Engram Injection via dedicated frozen Orthogonal(gain=8.0) w_up_t2
    if tier2_engram is not None:
        e_t2 = tier2_engram(
            token_ids,
            update_bloom=update_tier2_bloom,
            record_bloom_for_ddp=record_tier2_bloom_for_ddp,
            validate_bounds=False,
        )
        t2_delta = tier2_engram.project_to_layer2(e_t2, target_dtype=x_pre_t2.dtype)
        # Keep BOS/system-header positions clean for Tier-2 injection too
        if regularizer is None or regularizer.config.enforce_bos_sys_zero_mask:
            keep_tok = (~bos_sys_mask).unsqueeze(-1)
            t2_delta = torch.where(keep_tok, t2_delta, torch.zeros_like(t2_delta))
        e_0 = x_pre_t2 + t2_delta
    else:
        e_0 = x_pre_t2

    inj_e0 = trunk.w_inj(e_0)
    core_socket_names = trunk.config.to_bus_abi().core_hook_sockets
    shared_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * trunk.config.n_core
    pinned_routes: Dict[str, RoutingDecision] = {}

    delta_l2_accum = torch.zeros((), dtype=torch.float32, device=dev)
    delta_l2_count = 0
    dropped_sockets = 0
    # Disable self-dropout on Core0-Neg-Anchor KL steps so non-abstaining sockets cannot hide!
    disable_drop_step = bool(return_base_hidden)

    def _run_frozen_block(
        blk: nn.Module,
        inp: torch.Tensor,
        kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        needs_ckpt = grad_ckpt and torch.is_grad_enabled() and (
            inp.requires_grad or (kv_in is not None and (kv_in[0].requires_grad or kv_in[1].requires_grad))
        )
        return trunk._run_block(blk, inp, cos_det, sin_det, shared_kv=kv_in, use_ckpt=needs_ckpt)

    def _run_socket_checkpointed(
        sock_name: str,
        h_cur: torch.Tensor,
        loop_i: int,
        pinned: Optional[RoutingDecision],
    ) -> Tuple[torch.Tensor, Optional[RoutingDecision]]:
        assert sidecar is not None
        raw_sc = sidecar.sidecar if isinstance(sidecar, Core0SidecarModule) else sidecar
        layer = raw_sc.sockets[sock_name]
        if grad_ckpt and torch.is_grad_enabled():
            recomputing = [False]
            captured_dec: List[Optional[RoutingDecision]] = [None]

            def _fn(h_in: torch.Tensor) -> torch.Tensor:
                if recomputing[0]:
                    # Prevent double-counting expert load balance stats during backward recompute!
                    saved_load = layer.last_expert_load.clone()
                    d, _ = sidecar.compute_socket_delta(
                        sock_name, h_in, e_pack=None, loop_idx=loop_i, pinned_routing=pinned
                    )
                    layer.last_expert_load.copy_(saved_load)
                    return d
                recomputing[0] = True
                d, dec = sidecar.compute_socket_delta(
                    sock_name, h_in, e_pack=None, loop_idx=loop_i, pinned_routing=pinned
                )
                captured_dec[0] = dec
                return d

            raw_d = grad_checkpoint(_fn, h_cur, use_reentrant=False)
            return raw_d, captured_dec[0]
        return sidecar.compute_socket_delta(
            sock_name, h_cur, e_pack=None, loop_idx=loop_i, pinned_routing=pinned
        )

    state = e_0
    for r in range(num_loops):
        need_loop_ckpt = grad_ckpt and torch.is_grad_enabled() and (state.requires_grad or e_0.requires_grad)
        state = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=need_loop_ckpt)

        # Inject identical foreign residual + prior-token KV noise (zero GPU sync!)
        if r == 0 and f_noise_r0 is not None:
            state = state + f_noise_r0

        for c_idx, block in enumerate(trunk.core):
            kv_in = shared_core_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
            state, kv_out = _run_frozen_block(block, state, kv_in)
            if r == 0 and trunk.config.use_shared_kv:
                shared_core_kv[c_idx] = kv_out

            if sidecar is not None and c_idx < len(core_socket_names):
                sock = core_socket_names[c_idx]
                if sidecar.has_socket(sock):
                    raw_delta, decision = _run_socket_checkpointed(
                        sock, state, r, pinned_routes.get(sock)
                    )
                    if r == 0 and decision is not None:
                        pinned_routes[sock] = decision
                    if regularizer is not None:
                        safe_delta, dropped = regularizer.apply_socket_contract(
                            sock,
                            state,
                            raw_delta,
                            bos_sys_mask=bos_sys_mask,
                            generator=generator,
                            disable_self_dropout=disable_drop_step,
                        )
                        if dropped:
                            dropped_sockets += 1
                    else:
                        safe_delta = raw_delta
                    if return_delta_l2:
                        h_sq = state.detach().float().pow(2).mean(dim=-1).clamp(min=1e-6)
                        d_sq = safe_delta.float().pow(2).mean(dim=-1)
                        valid_f = (~bos_sys_mask).float()
                        delta_l2_accum = delta_l2_accum + (
                            (d_sq / h_sq) * valid_f
                        ).sum() / valid_f.sum().clamp(min=1.0)
                        delta_l2_count += 1
                    state = state + safe_delta

    for d_idx, block in enumerate(trunk.coda):
        state, _ = _run_frozen_block(block, state, None)
        if sidecar is not None and d_idx == (trunk.config.n_coda - 1) and sidecar.has_socket("coda_final"):
            raw_delta, _ = _run_socket_checkpointed("coda_final", state, 0, None)
            if regularizer is not None:
                safe_delta, dropped = regularizer.apply_socket_contract(
                    "coda_final",
                    state,
                    raw_delta,
                    bos_sys_mask=bos_sys_mask,
                    generator=generator,
                    disable_self_dropout=disable_drop_step,
                )
                if dropped:
                    dropped_sockets += 1
            else:
                safe_delta = raw_delta
            if return_delta_l2:
                h_sq = state.detach().float().pow(2).mean(dim=-1).clamp(min=1e-6)
                d_sq = safe_delta.float().pow(2).mean(dim=-1)
                valid_f = (~bos_sys_mask).float()
                delta_l2_accum = delta_l2_accum + (
                    (d_sq / h_sq) * valid_f
                ).sum() / valid_f.sum().clamp(min=1.0)
                delta_l2_count += 1
            state = state + safe_delta

    u_out = trunk.w_out(trunk.final_norm(state))
    return {
        "u_out": u_out,
        "h0": h0_det,
        "u_base": u_base,
        "delta_l2": delta_l2_accum / max(delta_l2_count, 1),
        "dropped_sockets": dropped_sockets,
        "foreign_injected": foreign_injected,
        "bos_sys_mask": bos_sys_mask,
    }


class _ChunkedTopKKLLossFn(torch.autograd.Function):
    """Exact analytic O(chunk_size * V) full-vocab forward KL ``D_KL(p_base || p_sidecar)``.

    Saves ONLY ``(u_s, u_b, embed_weight, v_flat, denom)`` — ZERO ``[T, V]`` or
    ``[chunk_size, V]`` logit tensors retained in autograd VRAM!
    Because both ``forward`` and ``backward`` use the full vocab softmax distribution
    ``p_base = softmax(base_logits)`` (zero extra GEMMs vs top-K), exact abstinence
    (``u_s == u_b``) yields exact ``0.0`` loss and exact ``0.0`` gradient with ZERO
    tail-mass collapse!
    """

    @staticmethod
    def forward(
        ctx,
        u_s: torch.Tensor,
        u_b: torch.Tensor,
        embed_weight: torch.Tensor,
        v_flat: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        n_tok = u_s.shape[0]
        denom = v_flat.float().sum().clamp(min=1.0)
        mm_dtype = torch.bfloat16 if u_s.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.detach().to(mm_dtype)

        kl_sum = torch.zeros((), dtype=torch.float32, device=u_s.device)
        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                vm = v_flat[start:end]
                if not bool(vm.any()):
                    continue
                base_logits = F.linear(u_b[start:end].to(mm_dtype), w_mm).float()
                log_p_base = F.log_softmax(base_logits, dim=-1)
                p_base = log_p_base.exp()

                sc_logits = F.linear(u_s[start:end].to(mm_dtype), w_mm).float()
                sc_log_probs = F.log_softmax(sc_logits, dim=-1)
                kl_tok = (p_base * (log_p_base - sc_log_probs)).sum(dim=-1)
                kl_sum = kl_sum + (kl_tok * vm.float()).sum()

        ctx.save_for_backward(u_s, u_b, embed_weight, v_flat, denom)
        ctx.chunk_size = int(chunk_size)
        return kl_sum / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        u_s, u_b, embed_weight, v_flat, denom = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        n_tok = u_s.shape[0]
        need_u_grad = ctx.needs_input_grad[0]
        grad_u = torch.zeros_like(u_s) if need_u_grad else None
        if not need_u_grad or grad_u is None:
            return None, None, None, None, None

        scale = grad_output.float() / denom
        mm_dtype = torch.bfloat16 if u_s.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.detach().to(mm_dtype)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            vm = v_flat[start:end]
            if not bool(vm.any()):
                continue
            base_logits = F.linear(u_b[start:end].to(mm_dtype), w_mm).float()
            p_base = F.softmax(base_logits, dim=-1)

            sc_logits = F.linear(u_s[start:end].to(mm_dtype), w_mm).float()
            probs = F.softmax(sc_logits, dim=-1)
            # Exact analytic gradient: d(KL)/dz = softmax(z_sc) - softmax(z_base) -> 0 at u_s == u_b!
            grad_logits_mm = ((probs - p_base) * (vm.float().unsqueeze(1) * scale)).to(mm_dtype)
            grad_u[start:end] = (grad_logits_mm @ w_mm).to(u_s.dtype)

        return grad_u, None, None, None, None


def chunked_topk_kl_abstinence_loss(
    u_sidecar: torch.Tensor,
    u_base: torch.Tensor,
    embed_weight: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    top_k: int = 64,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Memory-safe O(chunk_size * V) exact forward KL ``D_KL(p_base || p_sidecar)``.

    Exact 0.0 loss and 0.0 gradient at Step-0 abstinence (``u_sidecar == u_base``),
    never retaining ``[T, V]`` or ``[chunk_size, V]`` logit buffers in autograd VRAM.
    (``top_k`` is retained in the signature for backwards API compatibility.)
    """
    _ = top_k
    u_s = u_sidecar.reshape(-1, u_sidecar.shape[-1])
    u_b = u_base.detach().reshape(-1, u_base.shape[-1])
    if u_s.shape[0] == 0:
        return u_s.sum() * 0.0
    if valid_mask is not None:
        v_flat = valid_mask.reshape(-1).to(device=u_s.device, dtype=torch.bool)
    else:
        v_flat = torch.ones((u_s.shape[0],), dtype=torch.bool, device=u_s.device)
    return _ChunkedTopKKLLossFn.apply(
        u_s, u_b, embed_weight.detach(), v_flat, int(chunk_size)
    )
