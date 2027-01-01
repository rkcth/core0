# SPDX-License-Identifier: Apache-2.0
"""Portable CUDA (4x RTX 3090 sm_86) + ROCm (2x R9700 gfx1201) + CPU Sidecar Pack-Forge Trainer.

100% open-source (Apache-2.0) independent trainer for Core0-500M MoE Sidecars +
Locked Gate E4a 2x16d Tier-2 Cartridge Engrams:

  - Auto hardware backend detection:
      * NVIDIA CUDA (sm_86 RTX 3090): nccl, native BF16 Tensor Cores, 22.0 GiB VRAM
        ceiling on 24 GB cards, NEVER requires HSA_ENABLE_COREDUMP.
      * AMD ROCm (gfx1201 R9700): nccl, enforces HSA_ENABLE_COREDUMP=0, rejects
        expandable_segments:True, asserts num_alloc_retries == 0, 30.2 GiB ceiling.
      * CPU: gloo, FP32, zero GPU calls (for unit tests & 4-rank CI).
  - Frozen Core0-500M trunk (BF16 on GPU, requires_grad=False) + 4-way sharded
    HeadParallelArmF3Engram Tier-1 (~0.63 GiB/GPU on 4x 3090).
  - Trains ONLY the attached MoE sidecar (ZeRO-1 AdamW across world_size > 1, or
    optional SubspaceSplitMuon on 2D projections) + 2x16d Tier-2 Engram + 30%
    Core0-Neg-Anchor KL/abstinence replay + Stranger SDK regularization (p_drop=0.20,
    p_interf=0.50 foreign KV noise, graduated [0.30, 0.35, 0.50, 0.65] clamps) +
    final 10% Q4 QAT cooldown.
  - Zero-loss SIGTERM / SIGINT / --deadline-epoch / periodic 30-min atomic checkpoints
    (.tmp.<pid> + fsync + os.replace) with exact shard cursor & RNG resume.
  - Self-contained .omnipack safetensors export + zero-trust mount calibration +
    opt-in single-repo-scoped HF checkpoint upload (reads HF_TOKEN from env only).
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
import re
import shutil
import signal
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.optim import ZeroRedundancyOptimizer

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import TOK_BOS, TOK_EOS, TOK_IM_END, TOK_IM_START, TOK_SYSTEM
from core0_lab.m3_train.arm_f3_bloom import build_arm_f3_tier1_engram_from_bloom, load_canonical_lut
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    TrunkConfig,
    chunked_factorized_ce_loss,
)
from core0_lab.rdna4_speedup.phase0_lossless import (
    FusedQKVGateUpAdapter,
    HeadParallelArmF3Engram,
    vectorized_bos_sys_mask_tensor,
)
from core0_lab.rdna4_speedup.phase1_fp8_muon import orthogonalize_batch_2d
from core0_lab.tandem_wsd.bus_v31 import create_arm_f3_trunk_config
from core0_lab.tandem_wsd.wsd_trainer import (
    _restore_engram_state,
    load_atomic_checkpoint,
    save_atomic_checkpoint,
    unpack_uint32_from_load,
)

from core0_lab.sidecar_forge.sidecar_arch import (
    Core0SidecarModule,
    MountCalibrationProfile,
    PackedInt4Cartridge,
    SidecarPackConfig,
    StrangerSDKConfig,
    StrangerSDKRegularizer,
    Tier2CartridgeEngram,
    calibrate_mount_profile,
    chunked_topk_kl_abstinence_loss,
    forward_frozen_trunk_with_sidecar,
    get_sidecar_preset,
)

HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
PACK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_pack_name(name: str) -> str:
    if not isinstance(name, str) or not PACK_NAME_RE.match(name) or ".." in name:
        raise ValueError(
            f"Invalid --pack-name {name!r}: must match {PACK_NAME_RE.pattern!r} with no '..' or slashes"
        )
    return name
DEFAULT_CANON_LUT = (
    Path(__file__).resolve().parent.parent / "tokenizer_64k" / "code_safe_canonical_lut.bin"
)

# Module-level cooperative signal flags
_SIGNAL_RECEIVED: Optional[int] = None


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _SIGNAL_RECEIVED
    _SIGNAL_RECEIVED = int(signum)


# ---------------------------------------------------------------------------
# 1. Portable Hardware Backend Auto-Detection (CUDA sm_86 / ROCm gfx1201 / CPU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareBackend:
    """Auto-detected portable compute backend specification."""

    backend: str  # "cuda" | "rocm" | "cpu"
    dist_backend: str  # "nccl" | "gloo"
    device_name: str
    arch: str
    total_vram_gib: float
    vram_ceiling_gib: float
    bf16_supported: bool
    use_fused_adamw: bool
    requires_rocm_guards: bool


def _compute_vram_ceiling(total_vram_gib: float, backend: str) -> float:
    if total_vram_gib <= 0.0 or backend == "cpu":
        return 0.0
    if 20.0 <= total_vram_gib <= 26.0:
        # 24 GB RTX 3090 / 4090 / 7900 XTX class
        return 22.0
    if 30.0 <= total_vram_gib <= 34.0:
        # 32 GB R9700 / RTX 5090 class
        return 30.2
    return round(0.90 * total_vram_gib, 1)


def enforce_rocm_env_guards(*, env: Optional[Dict[str, str]] = None) -> None:
    """Validate AMD ROCm gfx1201 standing safety env vars BEFORE any HIP/CUDA init.

    NEVER called on NVIDIA CUDA or CPU. Fails explicitly if the launcher did not
    export ``HSA_ENABLE_COREDUMP=0`` or left ``expandable_segments:True`` set.
    """
    e = os.environ if env is None else env
    val = e.get("HSA_ENABLE_COREDUMP")
    if val is None or val.strip() != "0":
        raise RuntimeError(
            f"ROCm safety violation: HSA_ENABLE_COREDUMP={val!r}; launcher MUST set "
            "HSA_ENABLE_COREDUMP=0 before Python/PyTorch starts to prevent 50 GB core dumps!"
        )
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        v = e.get(key, "")
        if "expandable_segments:true" in v.lower().replace(" ", ""):
            raise RuntimeError(
                f"ROCm gfx1201 safety violation: {key}={v!r} enables expandable_segments, "
                "which triggers KFD hipFree page-unmap faults! Remove expandable_segments:True."
            )


def detect_hardware_backend(
    *,
    force_cpu: bool = False,
    local_rank: int = 0,
    probe_override: Optional[Dict[str, Any]] = None,
    env: Optional[Dict[str, str]] = None,
) -> HardwareBackend:
    """Detect NVIDIA CUDA (sm_86), AMD ROCm (gfx1201), or CPU cleanly.

    ``probe_override`` allows deterministic unit testing of all 3 backends on CPU-only
    machines without touching any GPU hardware.
    """
    if force_cpu:
        return HardwareBackend(
            backend="cpu",
            dist_backend="gloo",
            device_name="cpu",
            arch="cpu",
            total_vram_gib=0.0,
            vram_ceiling_gib=0.0,
            bf16_supported=False,
            use_fused_adamw=False,
            requires_rocm_guards=False,
        )

    if probe_override is not None:
        cuda_avail = bool(probe_override.get("cuda_available", False))
        hip_ver = probe_override.get("hip_version")
        cuda_ver = probe_override.get("cuda_version")
        dev_name = str(probe_override.get("device_name", "unknown"))
        total_gib = float(probe_override.get("total_vram_gib", 0.0))
        major = int(probe_override.get("major", 0))
        minor = int(probe_override.get("minor", 0))
        gcn_arch = str(probe_override.get("gcn_arch", "rocm"))
    else:
        hip_ver = getattr(torch.version, "hip", None)
        cuda_ver = getattr(torch.version, "cuda", None)
        # Validate ROCm env BEFORE touching HIP/CUDA device APIs (when GPU devices exist)!
        if hip_ver is not None and (os.path.exists("/dev/kfd") or os.environ.get("HIP_VISIBLE_DEVICES")):
            enforce_rocm_env_guards(env=env)
        cuda_avail = bool(torch.cuda.is_available())
        if cuda_avail:
            dev_idx = local_rank if local_rank < torch.cuda.device_count() else 0
            props = torch.cuda.get_device_properties(dev_idx)
            dev_name = str(props.name)
            total_gib = float(props.total_memory) / (1024**3)
            major = int(getattr(props, "major", 0))
            minor = int(getattr(props, "minor", 0))
            gcn_arch = str(getattr(props, "gcnArchName", "rocm"))
        else:
            dev_name, total_gib, major, minor, gcn_arch = "cpu", 0.0, 0, 0, "cpu"

    if not cuda_avail:
        return HardwareBackend(
            backend="cpu",
            dist_backend="gloo",
            device_name="cpu",
            arch="cpu",
            total_vram_gib=0.0,
            vram_ceiling_gib=0.0,
            bf16_supported=False,
            use_fused_adamw=False,
            requires_rocm_guards=False,
        )

    if hip_ver is not None:
        enforce_rocm_env_guards(env=env)
        return HardwareBackend(
            backend="rocm",
            dist_backend="nccl",
            device_name=dev_name,
            arch=gcn_arch,
            total_vram_gib=round(total_gib, 2),
            vram_ceiling_gib=_compute_vram_ceiling(total_gib, "rocm"),
            bf16_supported=True,
            use_fused_adamw=True,
            requires_rocm_guards=True,
        )

    # NVIDIA CUDA (sm_86 RTX 3090, sm_89, sm_90, etc.) — NEVER requires HSA_ENABLE_COREDUMP!
    _ = cuda_ver
    arch_str = f"sm_{major}{minor}" if major > 0 else "cuda"
    bf16_ok = major >= 8
    return HardwareBackend(
        backend="cuda",
        dist_backend="nccl",
        device_name=dev_name,
        arch=arch_str,
        total_vram_gib=round(total_gib, 2),
        vram_ceiling_gib=_compute_vram_ceiling(total_gib, "cuda"),
        bf16_supported=bf16_ok,
        use_fused_adamw=True,
        requires_rocm_guards=False,
    )


def check_gpu_memory_guard(
    hw: HardwareBackend, device: torch.device, *, context: str = ""
) -> Dict[str, Any]:
    """Check VRAM ceiling (22.0 GiB on 24 GB 3090, 30.2 GiB on 32 GB R9700) & ROCm retries."""
    if hw.backend == "cpu" or device.type != "cuda":
        return {"peak_reserved_gib": 0.0, "peak_allocated_gib": 0.0, "num_alloc_retries": 0}
    stats = torch.cuda.memory_stats(device)
    peak_res = float(torch.cuda.max_memory_reserved(device)) / (1024**3)
    peak_alloc = float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    retries = int(stats.get("num_alloc_retries", 0))
    if hw.requires_rocm_guards and retries != 0:
        raise RuntimeError(
            f"[{context}] ROCm gfx1201 guard violated: num_alloc_retries={retries} != 0!"
        )
    if hw.vram_ceiling_gib > 0.0 and peak_res > hw.vram_ceiling_gib:
        raise RuntimeError(
            f"[{context}] VRAM ceiling exceeded: peak_reserved={peak_res:.2f} GiB > "
            f"ceiling={hw.vram_ceiling_gib:.2f} GiB on {hw.device_name} ({hw.arch})!"
        )
    return {
        "peak_reserved_gib": round(peak_res, 4),
        "peak_allocated_gib": round(peak_alloc, 4),
        "num_alloc_retries": retries,
    }


# ---------------------------------------------------------------------------
# 2. Deterministic Shard & Synthetic Data Stream with Exact Per-Rank Cursor
# ---------------------------------------------------------------------------


def mask_cross_doc_eos_bos_targets(
    x: np.ndarray,
    y: np.ndarray,
    *,
    eos_id: int = TOK_EOS,
    bos_id: int = TOK_BOS,
    ignore_index: int = -100,
) -> np.ndarray:
    """Mask cross-document ``EOS -> BOS`` targets with ``-100`` (matches ``m3_train/shard_loader.py``)."""
    cross_doc = (x == int(eos_id)) & (y == int(bos_id))
    if not bool(cross_doc.any()):
        return y
    return np.where(cross_doc, int(ignore_index), y)


class SidecarTokenStream:
    """Deterministic uint16 shard reader (or synthetic smoke-test stream) with exact cursor resume.

    Reads sorted ``*.u16`` / ``*.bin`` files from ``shard_dir``, striding windows across
    DDP ranks (``rank + k * world_size``) so every rank sees disjoint tokens with exact
    cursor restoration on ``SIGTERM`` resume.
    """

    def __init__(
        self,
        name: str,
        *,
        shard_dir: Optional[Path],
        vocab_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2026,
        domain_offset: int = 0,
        allow_synthetic: bool = False,
    ) -> None:
        self.name = str(name)
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.domain_offset = int(domain_offset)
        self.allow_synthetic = bool(allow_synthetic)

        self.shard_files: List[Path] = []
        self.effective_shard_dir: Optional[Path] = None
        self.val_exclusion_warning: Optional[str] = None
        if shard_dir is not None and Path(shard_dir).is_dir():
            root = Path(shard_dir)
            scan_dir = root
            train_sub = root / "train"
            val_sub = root / "val"
            if train_sub.is_dir() and val_sub.is_dir():
                train_files = sorted(
                    p for p in train_sub.rglob("*")
                    if p.is_file() and p.suffix in (".u16", ".bin") and "offsets" not in p.name
                )
                if train_files:
                    scan_dir = train_sub
                    msg = (
                        f"[sidecar_forge] WARNING: stream={self.name!r} shard_dir={root} contains both "
                        f"train/ and val/ subdirectories; restricting recursive shard discovery strictly "
                        f"to {train_sub} so held-out val/ shards are never mixed into training "
                        f"(pass {train_sub} directly to silence this warning)."
                    )
                    self.val_exclusion_warning = msg
                    if self.rank == 0:
                        print(msg, file=sys.stderr, flush=True)
                    files = train_files
                else:
                    files = sorted(
                        p for p in root.rglob("*")
                        if p.is_file() and p.suffix in (".u16", ".bin") and "offsets" not in p.name
                    )
            else:
                files = sorted(
                    p for p in root.rglob("*")
                    if p.is_file() and p.suffix in (".u16", ".bin") and "offsets" not in p.name
                )
            self.effective_shard_dir = scan_dir
            self.shard_files = files
        if not self.shard_files and not self.allow_synthetic:
            raise FileNotFoundError(
                f"Stream {self.name!r} found 0 uint16 (.u16/.bin) shards in {shard_dir!r}! "
                "Pass valid shard dirs or explicit --smoke-test / --allow-synthetic."
            )

        self._mmap_cache: Dict[int, np.ndarray] = {}
        self._file_windows: List[int] = []
        self._total_windows: int = 0
        if self.shard_files:
            for p in self.shard_files:
                n_toks = int(p.stat().st_size // 2)  # uint16 = 2 bytes/token
                n_win = max(0, (n_toks - 1) // self.seq_len)
                self._file_windows.append(n_win)
            self._total_windows = sum(self._file_windows)
            if self._total_windows < self.world_size:
                raise ValueError(
                    f"Stream {self.name!r} has only {self._total_windows} windows of seq_len={self.seq_len} "
                    f"< world_size={self.world_size} (refusing asymmetric multi-rank crash)!"
                )
        self.file_idx: int = 0
        self.window_idx: int = self.rank
        self.global_window_cursor: int = self.rank
        self.batches_served: int = 0

    def _get_mmap(self, f_idx: int) -> np.ndarray:
        if f_idx not in self._mmap_cache:
            # Keep at most 2 memmaps open to stay light on FDs
            if len(self._mmap_cache) >= 2:
                self._mmap_cache.clear()
            self._mmap_cache[f_idx] = np.memmap(self.shard_files[f_idx], dtype=np.uint16, mode="r")
        return self._mmap_cache[f_idx]

    def _next_real_window(self) -> Tuple[np.ndarray, np.ndarray]:
        stride = self.seq_len
        w_global = self.global_window_cursor % self._total_windows
        self.global_window_cursor += self.world_size
        # Locate owning shard file deterministically
        rem = w_global
        f_idx = 0
        for idx, cnt in enumerate(self._file_windows):
            if rem < cnt:
                f_idx = idx
                break
            rem -= cnt
        self.file_idx = f_idx
        self.window_idx = rem
        arr = self._get_mmap(f_idx)
        p = rem * stride
        raw_x = np.asarray(arr[p : p + stride], dtype=np.int64)
        raw_y = np.asarray(arr[p + 1 : p + stride + 1], dtype=np.int64)
        # Mask cross-document EOS -> BOS transitions with -100 (matches m3_train/shard_loader.py)
        masked_y = mask_cross_doc_eos_bos_targets(raw_x, raw_y)
        if self.vocab_size < 65_536:
            x = raw_x % self.vocab_size
            y = np.where(masked_y == -100, -100, masked_y % self.vocab_size)
        else:
            x = raw_x
            y = masked_y
        return x, y

    def _next_synthetic_window(self, seq_num: int) -> Tuple[np.ndarray, np.ndarray]:
        # Deterministic per-(seed, domain_offset, rank, seq_num) structured token stream
        rng_seed = (
            (self.seed * 1_000_003)
            + (self.domain_offset * 100_003)
            + (self.rank * 10_007)
            + seq_num
        ) & 0x7FFF_FFFF
        rng = np.random.default_rng(rng_seed)
        low_v = min(self.vocab_size, 64)
        hi_v = max(low_v, self.vocab_size - 64)
        # Keep BOS / system special token IDs rare unless placed explicitly at pos 0
        raw = rng.integers(1, max(2, hi_v), size=(self.seq_len + 1,), dtype=np.int64)
        if self.vocab_size > TOK_BOS:
            raw[0] = TOK_BOS
        x = raw[:-1]
        y = raw[1:].copy()
        return x, y

    def next_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for _ in range(int(batch_size)):
            if self.shard_files:
                x, y = self._next_real_window()
            else:
                x, y = self._next_synthetic_window(self.batches_served * int(batch_size) + len(xs))
            xs.append(x)
            ys.append(y)
        self.batches_served += 1
        x_np = np.stack(xs, axis=0)
        y_np = np.stack(ys, axis=0)
        x_t = torch.from_numpy(np.ascontiguousarray(x_np))
        y_t = torch.from_numpy(np.ascontiguousarray(y_np))
        bos_mask = vectorized_bos_sys_mask_tensor(x_t)
        return {"token_ids": x_t, "targets": y_t, "bos_sys_mask": bos_mask}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "file_idx": int(self.file_idx),
            "window_idx": int(self.window_idx),
            "global_window_cursor": int(self.global_window_cursor),
            "batches_served": int(self.batches_served),
            "num_files": len(self.shard_files),
            "shard_names": [p.name for p in self.shard_files],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        saved_names = state.get("shard_names")
        cur_names = [p.name for p in self.shard_files]
        if saved_names is not None and list(saved_names) != cur_names:
            raise ValueError(
                f"Shard manifest mismatch resuming stream {self.name!r}: "
                f"saved {len(saved_names)} files != current {len(cur_names)} files"
            )
        self.file_idx = int(state.get("file_idx", 0))
        if self.shard_files:
            self.file_idx %= len(self.shard_files)
        self.window_idx = int(state.get("window_idx", self.rank))
        self.global_window_cursor = int(state.get("global_window_cursor", self.window_idx))
        self.batches_served = int(state.get("batches_served", 0))


# ---------------------------------------------------------------------------
# 3. Frozen Trunk + Sharded Tier-1 Engram Loader
# ---------------------------------------------------------------------------


def load_frozen_trunk_and_sharded_tier1(
    *,
    trunk_checkpoint: Optional[Path],
    pack_cfg: SidecarPackConfig,
    device: torch.device,
    hw: HardwareBackend,
    rank: int,
    world_size: int,
    fuse_trunk: bool = False,
    seed: int = 2026,
    tiny_tier1_rows: int = 128,
) -> Tuple[Core0LoopedTrunk, Optional[Union[MultiHeadEngramTable, HeadParallelArmF3Engram]], Dict[str, Any]]:
    """Load canonical unfused Core0-500M trunk (BF16 frozen) + sharded Tier-1 Engram.

    On ``world_size in (1, 2, 4)``, wraps Tier-1 Engram in ``HeadParallelArmF3Engram``
    so each GPU on a 4x RTX 3090 rig holds only 1/4 (~0.63 GiB) of Tier-1 S3-1B!
    """
    info: Dict[str, Any] = {"source": "synthetic_smoke", "world_size": world_size}
    tier1_full: Optional[MultiHeadEngramTable] = None

    if trunk_checkpoint is not None:
        ckpt_p = Path(trunk_checkpoint)
        state_path = ckpt_p / "trainer_state.pt" if ckpt_p.is_dir() else ckpt_p
        if not state_path.is_file():
            raise FileNotFoundError(f"Trunk checkpoint not found: {state_path}")

        ck = load_atomic_checkpoint(state_path, map_location="cpu")
        meta_path = state_path.parent / "metadata.json"
        meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        m3_meta = ck.get("m3_meta", {})
        tcfg_dict = m3_meta.get("trunk_config") or meta_json.get("trunk_config")
        if not isinstance(tcfg_dict, dict):
            raise ValueError(f"Trunk checkpoint {state_path} missing trunk_config metadata")
        tcfg = TrunkConfig(**tcfg_dict)
        tcfg.grad_ckpt = False
        if tcfg.hidden_size != pack_cfg.abi.hidden_size:
            raise ValueError(
                f"Trunk hidden_size={tcfg.hidden_size} != sidecar ABI hidden_size={pack_cfg.abi.hidden_size}"
            )
        if tcfg.vocab_size != pack_cfg.abi.vocab_size:
            raise ValueError(
                f"Trunk vocab_size={tcfg.vocab_size} != sidecar ABI vocab_size={pack_cfg.abi.vocab_size}"
            )
        if tcfg.engram_dim != pack_cfg.abi.engram_dim:
            raise ValueError(
                f"Trunk engram_dim={tcfg.engram_dim} != sidecar ABI engram_dim={pack_cfg.abi.engram_dim}"
            )
        trunk = Core0LoopedTrunk(tcfg)
        raw_sd = ck["trunk_state_dict"]
        if any(
            k.endswith(".attn.w_qkv.weight") or k.endswith(".mlp.w_gate_up.weight")
            for k in raw_sd
        ):
            raw_sd = FusedQKVGateUpAdapter.unfuse_state_dict(raw_sd, config=tcfg)
        trunk.load_state_dict(raw_sd)

        tier1_restored = False
        tier1_rows_val = 0
        if ck.get("tier1_engram") is not None:
            e_cfg = m3_meta.get("tier1_engram_config") or meta_json.get("tier1_engram_config") or {}
            bloom_specs = (m3_meta.get("bloom_info") or meta_json.get("bloom_info") or {}).get("bloom_specs")
            t1_state = ck["tier1_engram"]
            inferred_rows = (
                int(t1_state["ng_weight_i8"].shape[1])
                if isinstance(t1_state, dict) and "ng_weight_i8" in t1_state
                else 524_288
            )
            tier1_rows_val = int(e_cfg.get("rows_per_head", inferred_rows))
            tier1_full, _ = build_arm_f3_tier1_engram_from_bloom(
                vocab_size=int(e_cfg.get("vocab_size", tcfg.vocab_size)),
                rows_per_head=tier1_rows_val,
                canon_lut=None,
                bloom_bin_path=None,
                bloom_specs=bloom_specs,
                damped_rms_c=float(e_cfg.get("damped_rms_c", 1.0)),
            )
            _restore_engram_state(tier1_full, t1_state, torch.device("cpu"))
            tier1_restored = True

        info = {
            "source": str(state_path),
            "trunk_step": int(ck.get("global_step", meta_json.get("step", 0))),
            "trunk_tokens": int(ck.get("total_tokens", meta_json.get("total_tokens", 0))),
            "world_size": world_size,
            "tier1_restored_from_ckpt": tier1_restored,
            "tier1_rows_per_head": tier1_rows_val,
        }
        del ck
        gc.collect()
    else:
        torch.manual_seed(int(seed))
        base_name = "tiny_test" if pack_cfg.abi.hidden_size <= 128 else "core0_500m"
        tcfg = create_arm_f3_trunk_config(base_name, grad_ckpt=False)
        tcfg.vocab_size = int(pack_cfg.abi.vocab_size)
        tcfg.hidden_size = int(pack_cfg.abi.hidden_size)
        trunk = Core0LoopedTrunk(tcfg)

        canon_lut = None
        if DEFAULT_CANON_LUT.is_file() and tcfg.vocab_size == 65_536:
            canon_lut = load_canonical_lut(DEFAULT_CANON_LUT, vocab_size=tcfg.vocab_size)
        rows_t1 = tiny_tier1_rows if base_name == "tiny_test" else 65_536
        tier1_full, _ = build_arm_f3_tier1_engram_from_bloom(
            vocab_size=tcfg.vocab_size,
            rows_per_head=rows_t1,
            canon_lut=canon_lut,
            bloom_bin_path=None,
            fallback_bloom_counters=max(1024, rows_t1 * 8),
        )
        info["tier1_restored_from_ckpt"] = False
        info["tier1_rows_per_head"] = rows_t1

    if fuse_trunk:
        trunk = FusedQKVGateUpAdapter.fuse_trunk(trunk, inplace=True)

    trunk.freeze_for_sidecar(keep_tier1_engram_trainable=False)
    trunk.eval()
    if hw.bf16_supported and device.type == "cuda":
        trunk = trunk.to(device=device, dtype=torch.bfloat16)
    else:
        trunk = trunk.to(device=device)

    tier1_out: Optional[Union[MultiHeadEngramTable, HeadParallelArmF3Engram]] = None
    if tier1_full is not None:
        tier1_full.eval()
        for p in tier1_full.parameters():
            p.requires_grad = False
        if world_size in (1, 2, 4) and tier1_full.config.tier == 1 and tier1_full.config.num_heads == 4:
            # 4-way (or 2-way) whole-subtable head-parallel sharding -> ~0.63 GiB/GPU on 4x 3090!
            sharded = HeadParallelArmF3Engram.from_full_engram(
                tier1_full,
                rank=rank,
                world_size=world_size,
                create_dedicated_group=(world_size > 1),
            ).to(device)
            sharded.eval()
            for p in sharded.parameters():
                p.requires_grad = False
            tier1_out = sharded
            info["tier1_sharding"] = f"head_parallel_w{world_size}"
            del tier1_full
            gc.collect()
        else:
            tier1_out = tier1_full.to(device)
            info["tier1_sharding"] = "replicated_frozen"

    return trunk, tier1_out, info


def _chunked_int8_table_stats(
    weight_i8: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    chunk_rows: int = 262_144,
) -> Tuple[float, int]:
    """Compute exact dequantized squared Frobenius norm & non-zero row count in bounded VRAM."""
    flat_w = weight_i8.reshape(-1, weight_i8.shape[-1])
    flat_s = row_scale.reshape(-1)
    n_rows = int(flat_w.shape[0])
    sq_norm = 0.0
    nz_rows = 0
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        w_blk = flat_w[start:end]
        s_blk = flat_s[start:end].float()
        nz_mask = (w_blk != 0).any(dim=-1)
        nz_rows += int(nz_mask.sum().item())
        if bool(nz_mask.any()):
            w_sq = w_blk.float().pow(2).sum(dim=-1)
            sq_norm += float((w_sq * s_blk.pow(2)).sum().item())
    return sq_norm, nz_rows


@torch.no_grad()
def verify_tier1_engram_restored_and_active(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[Union[MultiHeadEngramTable, HeadParallelArmF3Engram]],
    *,
    trunk_info: Dict[str, Any],
    device: torch.device,
    hw: HardwareBackend,
    rank: int,
    world_size: int,
    require_tier1_engram: bool,
) -> Dict[str, Any]:
    """Verify S3-1B Tier-1 Engram weights are restored (non-zero norm / valid rows) and active on forward pass.

    Logs exact ``engram_rows_per_head``, ``table_norm``, and ``active`` status on rank 0,
    and raises a loud ``RuntimeError`` when ``require_tier1_engram=True`` and Tier-1 Engram
    is missing, zeroed, or inactive on the trunk forward pass.
    """
    restored_from_ckpt = bool(trunk_info.get("tier1_restored_from_ckpt", False))
    from_ckpt = str(trunk_info.get("source", "")) != "synthetic_smoke"

    if tier1_engram is None:
        tel = {
            "engram_rows_per_head": 0,
            "table_norm": 0.0,
            "unigram_norm": 0.0,
            "ngram_norm": 0.0,
            "nonzero_rows": 0,
            "e_t1_norm": 0.0,
            "forward_delta_norm": 0.0,
            "tier1_engram_layer": int(trunk.config.tier1_engram_layer),
            "restored_from_ckpt": restored_from_ckpt,
            "active": False,
        }
        if rank == 0:
            print(
                f"[sidecar_forge] Tier-1 Engram check: engram_rows_per_head=0 "
                f"table_norm=0.0000 active=False (missing)",
                flush=True,
            )
        if require_tier1_engram:
            raise RuntimeError(
                "Tier-1 S3-1B Engram check FAILED (--require-tier1-engram): tier1_engram is None "
                f"(source={trunk_info.get('source')!r}, restored_from_ckpt={restored_from_ckpt}). "
                "Ensure the trunk checkpoint includes 'tier1_engram' weights, or pass "
                "--allow-missing-tier1-engram explicitly if training without Tier-1 Engram."
            )
        return tel

    engram_rows_per_head = int(tier1_engram.config.rows_per_head)
    uni_sq, uni_nz = (
        _chunked_int8_table_stats(tier1_engram.unigram.weight_i8, tier1_engram.unigram.row_scale)
        if getattr(tier1_engram, "unigram", None) is not None
        else (0.0, 0)
    )
    ng_sq, ng_nz = _chunked_int8_table_stats(tier1_engram._ng_weight_i8, tier1_engram._ng_row_scale)

    is_sharded = isinstance(tier1_engram, HeadParallelArmF3Engram)
    if is_sharded and world_size > 1 and dist.is_available() and dist.is_initialized():
        stats_t = torch.tensor(
            [uni_sq, ng_sq, float(uni_nz), float(ng_nz)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        uni_sq = float(stats_t[0].item())
        ng_sq = float(stats_t[1].item())
        uni_nz = int(round(float(stats_t[2].item())))
        ng_nz = int(round(float(stats_t[3].item())))

    unigram_norm = math.sqrt(max(0.0, uni_sq))
    ngram_norm = math.sqrt(max(0.0, ng_sq))
    table_norm = math.sqrt(max(0.0, uni_sq + ng_sq))
    nonzero_rows = int(uni_nz + ng_nz)

    # Build a deterministic 16-token probe synced across all ranks (including active canonical unigram rows if present)
    vocab_size = int(trunk.config.vocab_size)
    probe_len = 16
    if rank == 0:
        base_ids = [int((i % max(1, vocab_size - 1)) + 1) for i in range(probe_len)]
        if getattr(tier1_engram, "unigram", None) is not None:
            u_nz_idx = (tier1_engram.unigram.weight_i8 != 0).any(dim=-1).nonzero(as_tuple=False).view(-1)
            if u_nz_idx.numel() > 0:
                lut_i64 = tier1_engram.canon_lut_i64
                picked: List[int] = []
                for c_id_t in u_nz_idx[:16]:
                    c_id = int(c_id_t.item())
                    if 0 <= c_id < vocab_size and int(lut_i64[c_id].item()) == c_id:
                        picked.append(c_id)
                    else:
                        matches = (lut_i64 == c_id).nonzero(as_tuple=False).view(-1)
                        if matches.numel() > 0:
                            picked.append(int(matches[0].item()))
                    if len(picked) >= 8:
                        break
                for j, tid in enumerate(picked):
                    base_ids[j] = tid
        probe_ids = torch.tensor([base_ids], dtype=torch.int64, device=device)
    else:
        probe_ids = torch.empty((1, probe_len), dtype=torch.int64, device=device)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast(probe_ids, src=0)

    use_amp = bool(hw.bf16_supported and device.type == "cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        e_t1 = tier1_engram(probe_ids, update_bloom=False, validate_bounds=False)
        e_t1_norm = float(e_t1.detach().float().norm().item())
        out_with = forward_frozen_trunk_with_sidecar(
            trunk,
            probe_ids,
            tier1_engram=tier1_engram,
            sidecar=None,
            num_loops=1,
            grad_ckpt=False,
        )
        out_without = forward_frozen_trunk_with_sidecar(
            trunk,
            probe_ids,
            tier1_engram=None,
            sidecar=None,
            num_loops=1,
            grad_ckpt=False,
        )
        forward_delta_norm = float(
            (out_with["u_out"].float() - out_without["u_out"].float()).norm().item()
        )

    active = bool(
        engram_rows_per_head > 0
        and math.isfinite(table_norm)
        and table_norm > 0.0
        and nonzero_rows > 0
        and math.isfinite(e_t1_norm)
        and e_t1_norm > 0.0
        and math.isfinite(forward_delta_norm)
        and forward_delta_norm > 0.0
    )

    tel = {
        "engram_rows_per_head": engram_rows_per_head,
        "table_norm": round(table_norm, 6),
        "unigram_norm": round(unigram_norm, 6),
        "ngram_norm": round(ngram_norm, 6),
        "nonzero_rows": nonzero_rows,
        "e_t1_norm": round(e_t1_norm, 6),
        "forward_delta_norm": round(forward_delta_norm, 6),
        "tier1_engram_layer": int(trunk.config.tier1_engram_layer),
        "restored_from_ckpt": restored_from_ckpt,
        "active": active,
    }
    if rank == 0:
        print(
            f"[sidecar_forge] Tier-1 Engram check: engram_rows_per_head={engram_rows_per_head:,} "
            f"table_norm={table_norm:.6f} (unigram={unigram_norm:.6f}, ngram={ngram_norm:.6f}) "
            f"nonzero_rows={nonzero_rows:,} forward_delta_norm={forward_delta_norm:.6f} "
            f"layer={trunk.config.tier1_engram_layer} active={active}",
            flush=True,
        )

    if require_tier1_engram:
        if from_ckpt and not restored_from_ckpt:
            raise RuntimeError(
                "Tier-1 S3-1B Engram check FAILED (--require-tier1-engram): trunk checkpoint "
                f"{trunk_info.get('source')!r} did not restore tier1_engram weights! "
                "Pass --allow-missing-tier1-engram explicitly only if intentionally training without Tier-1 Engram."
            )
        if not active:
            raise RuntimeError(
                "Tier-1 S3-1B Engram check FAILED (--require-tier1-engram): Tier-1 Engram is NOT "
                f"restored/active on forward pass! engram_rows_per_head={engram_rows_per_head}, "
                f"table_norm={table_norm:.6f}, nonzero_rows={nonzero_rows}, "
                f"e_t1_norm={e_t1_norm:.6f}, forward_delta_norm={forward_delta_norm:.6f}, "
                f"layer={trunk.config.tier1_engram_layer}. "
                "Pass --allow-missing-tier1-engram explicitly only for synthetic/no-Engram runs."
            )
    return tel


# ---------------------------------------------------------------------------
# 4. Sidecar Optimizer Builder (ZeRO-1 AdamW / Optional SubspaceSplitMuon)
# ---------------------------------------------------------------------------


class ExpertBatchedMuon(torch.optim.Optimizer):
    """Per-expert 2D batched Muon for 3D MoE expert tensors (w_gate, w_up, w_down [E, M, N])
    paired with AdamW for routers, RMSNorms, and scalar abstinence gates.

    NEVER orthogonalizes ``router.weight`` (which distorts gating logits) or dead
    ``w_up_engram``. Uses ``orthogonalize_batch_2d`` directly over dim=0 (experts)
    with RMS-matched Moonlight scaling ``0.2 * sqrt(max(M, N))`` and only ONE
    momentum buffer per expert tensor (half the optimizer state of AdamW!).
    """

    def __init__(
        self,
        expert_params_3d: Sequence[nn.Parameter],
        *,
        adamw_decay_params: Sequence[nn.Parameter] = (),
        adamw_nodecay_params: Sequence[nn.Parameter] = (),
        muon_lr: float = 2e-3,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_weight_decay: float = 0.05,
        ns_steps: int = 5,
        adamw_lr: float = 3e-4,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.05,
        use_fused_adamw: bool = False,
    ) -> None:
        exp_list = [p for p in expert_params_3d if p.requires_grad]
        if not exp_list:
            raise ValueError("ExpertBatchedMuon requires at least one 3D MoE expert parameter [E, M, N]")
        for p in exp_list:
            if p.ndim != 3:
                raise ValueError(f"Expected 3D expert tensor [E, M, N], got shape {tuple(p.shape)}")
        defaults = dict(
            lr=float(muon_lr),
            momentum=float(muon_momentum),
            nesterov=bool(muon_nesterov),
            weight_decay=float(muon_weight_decay),
            ns_steps=int(ns_steps),
        )
        super().__init__([{"params": exp_list}], defaults)

        adamw_groups: List[Dict[str, Any]] = []
        d_list = [p for p in adamw_decay_params if p.requires_grad]
        nd_list = [p for p in adamw_nodecay_params if p.requires_grad]
        if d_list:
            adamw_groups.append({"params": d_list, "weight_decay": float(adamw_weight_decay)})
        if nd_list:
            adamw_groups.append({"params": nd_list, "weight_decay": 0.0})
        if adamw_groups:
            sample_dev = adamw_groups[0]["params"][0].device
            kw: Dict[str, Any] = {
                "lr": float(adamw_lr),
                "betas": tuple(float(b) for b in adamw_betas),
                "eps": float(adamw_eps),
            }
            if use_fused_adamw and sample_dev.type == "cuda":
                kw["fused"] = True
            self._adamw: Optional[torch.optim.AdamW] = torch.optim.AdamW(adamw_groups, **kw)
        else:
            self._adamw = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g)
                buf = st["momentum_buffer"]
                buf.mul_(mom).add_(g)
                upd_in = g.add(buf, alpha=mom) if nesterov else buf
                # Orthogonalize every expert [M, N] slice independently via batched Newton-Schulz!
                orth = orthogonalize_batch_2d(upd_in, ns_steps=ns_steps, ortho_method="ns5")
                scale = 0.2 * math.sqrt(float(max(p.shape[1], p.shape[2])))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-(lr * scale))
        if self._adamw is not None:
            self._adamw.step()
        return loss

    def state_dict(self) -> Dict[str, Any]:
        return {
            "muon": super().state_dict(),
            "adamw": self._adamw.state_dict() if self._adamw is not None else None,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        super().load_state_dict(state_dict["muon"])
        if self._adamw is not None and state_dict.get("adamw") is not None:
            self._adamw.load_state_dict(state_dict["adamw"])


def build_sidecar_optimizer(
    sidecar: Core0SidecarModule,
    *,
    optimizer_kind: str = "adamw",
    lr: float = 3e-4,
    muon_lr: float = 2e-3,
    weight_decay: float = 0.05,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    world_size: int = 1,
    use_zero1: bool = True,
    use_fused_adamw: bool = False,
    process_group: Optional[object] = None,
) -> Tuple[torch.optim.Optimizer, bool]:
    """Build ZeRO-1 AdamW (default on multi-GPU) or per-expert 3D ``ExpertBatchedMuon``."""
    expert_3d_params: List[nn.Parameter] = []
    decay_params: List[nn.Parameter] = []
    nodecay_params: List[nn.Parameter] = []

    for name, p in sidecar.named_parameters():
        if not p.requires_grad:
            continue
        if optimizer_kind == "muon" and p.ndim == 3 and any(
            k in name for k in ("w_gate", "w_up", "w_down")
        ):
            expert_3d_params.append(p)
        elif p.ndim >= 2 and "norm" not in name and "bias" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    if optimizer_kind == "muon":
        if not expert_3d_params:
            raise ValueError("No 3D MoE expert parameters found for --optimizer muon!")
        opt = ExpertBatchedMuon(
            expert_3d_params,
            adamw_decay_params=decay_params,
            adamw_nodecay_params=nodecay_params,
            muon_lr=float(muon_lr),
            muon_weight_decay=float(weight_decay),
            adamw_lr=float(lr),
            adamw_betas=betas,
            adamw_eps=float(eps),
            adamw_weight_decay=float(weight_decay),
            use_fused_adamw=use_fused_adamw,
        )
        return opt, False

    param_groups: List[Dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if nodecay_params:
        param_groups.append({"params": nodecay_params, "weight_decay": 0.0})

    if use_zero1 and world_size > 1 and dist.is_available() and dist.is_initialized():
        opt = ZeroRedundancyOptimizer(
            param_groups,
            optimizer_class=torch.optim.AdamW,
            process_group=process_group,
            parameters_as_bucket_view=True,
            lr=float(lr),
            betas=betas,
            eps=float(eps),
        )
        return opt, True

    kwargs: Dict[str, Any] = {"lr": float(lr), "betas": betas, "eps": float(eps)}
    sample_dev = decay_params[0].device if decay_params else nodecay_params[0].device
    if use_fused_adamw and sample_dev.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **kwargs), False


def set_optimizer_lr_scale(
    optimizer: torch.optim.Optimizer,
    *,
    base_lr: float,
    base_muon_lr: float,
    lr_mult: float,
) -> float:
    """Apply cosine/warmup LR multiplier cleanly across AdamW, ZeRO-1, and ExpertBatchedMuon."""
    cur_lr = float(base_lr) * float(lr_mult)
    if isinstance(optimizer, ExpertBatchedMuon):
        for g in optimizer.param_groups:
            g["lr"] = float(base_muon_lr) * float(lr_mult)
        if optimizer._adamw is not None:
            for g in optimizer._adamw.param_groups:
                g["lr"] = cur_lr
        return cur_lr
    for g in optimizer.param_groups:
        g["lr"] = cur_lr
    return cur_lr


def cosine_warmup_lr_mult(
    step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.10
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max(1e-4, float(step) / float(warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_val


def sync_sidecar_gradients_ddp(
    sidecar: Core0SidecarModule,
    *,
    world_size: int,
    process_group: Optional[object] = None,
) -> bool:
    """Coalesced DDP all_reduce (AVG) over all trainable sidecar gradients + global finiteness check.

    Zero-fills any missing ``p.grad`` before reduction so per-socket self-dropout or
    unused experts can NEVER deadlock NCCL/Gloo collectives!
    Returns ``True`` if all gradients across all ranks are finite.
    """
    trainable = [p for p in sidecar.parameters() if p.requires_grad]
    if not trainable:
        return True
    dev = trainable[0].device

    local_finite = True
    for p in trainable:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        elif not bool(torch.isfinite(p.grad).all()):
            local_finite = False

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        fin_t = torch.tensor([1 if local_finite else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(fin_t, op=dist.ReduceOp.MIN, group=process_group)
        if int(fin_t.item()) == 0:
            return False

        # Coalesce gradients into flat FP32 chunks (<= 64M elems/chunk) for low-latency all_reduce
        max_chunk_elems = 64 * 1024 * 1024
        bucket: List[nn.Parameter] = []
        bucket_elems = 0

        post_ok = True

        def _flush(bkt: List[nn.Parameter]) -> None:
            nonlocal post_ok
            if not bkt:
                return
            # In-place all_reduce for single large FP32 tensors (avoids 6-8 GiB transient torch.cat!)
            if len(bkt) == 1 and bkt[0].grad.dtype == torch.float32 and bkt[0].grad.is_contiguous():
                g = bkt[0].grad
                dist.all_reduce(g, op=dist.ReduceOp.SUM, group=process_group)
                g.mul_(1.0 / float(world_size))
                if not bool(torch.isfinite(g).all()):
                    post_ok = False
                return
            flat = torch.cat([p.grad.detach().float().reshape(-1) for p in bkt], dim=0)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=process_group)
            flat.mul_(1.0 / float(world_size))
            if not bool(torch.isfinite(flat).all()):
                post_ok = False
                return
            offset = 0
            for p in bkt:
                n = p.numel()
                p.grad.copy_(flat[offset : offset + n].view_as(p).to(p.grad.dtype))
                offset += n

        for p in trainable:
            if p.numel() >= max_chunk_elems:
                _flush(bucket)
                bucket = []
                bucket_elems = 0
                _flush([p])
                continue
            if bucket and bucket_elems + p.numel() > max_chunk_elems:
                _flush(bucket)
                bucket = []
                bucket_elems = 0
            bucket.append(p)
            bucket_elems += p.numel()
        _flush(bucket)
        post_t = torch.tensor([1 if post_ok else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(post_t, op=dist.ReduceOp.MIN, group=process_group)
        return bool(int(post_t.item()) > 0)

    return local_finite


# ---------------------------------------------------------------------------
# 5. Atomic Checkpoint Save / Resume & .omnipack Safetensors Export + HF Sync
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


def _snapshot_tier2_state(tier2: Optional[Tier2CartridgeEngram]) -> Optional[Dict[str, Any]]:
    if tier2 is None:
        return None
    state: Dict[str, Any] = {
        "canon_lut": tier2.canon_lut.detach().cpu().clone(),
        "uni_w_i8": tier2.uni_w_i8.detach().cpu().clone(),
        "uni_scale": tier2.uni_scale.detach().cpu().clone(),
        "uni_ema_sq": tier2.uni_ema_sq.detach().cpu().clone(),
        "uni_steps": tier2.uni_steps.detach().cpu().clone(),
        "uni_hits": tier2.uni_hits.detach().cpu().clone(),
        "ng_w_i8": tier2.ng_w_i8.detach().cpu().clone(),
        "ng_scale": tier2.ng_scale.detach().cpu().clone(),
        "ng_ema_sq": tier2.ng_ema_sq.detach().cpu().clone(),
        "ng_steps": tier2.ng_steps.detach().cpu().clone(),
        "ng_hits": tier2.ng_hits.detach().cpu().clone(),
        "global_step": tier2.global_step.detach().cpu().clone(),
        "use_int4_ste": bool(tier2.use_int4_ste),
    }
    if tier2.use_bloom and tier2.bloom_filters is not None:
        state["bloom_filters"] = {
            k: v.packed_counters.detach().cpu().clone() for k, v in tier2.bloom_filters.items()
        }
    return state


def _restore_tier2_state(tier2: Optional[Tier2CartridgeEngram], state: Optional[Dict[str, Any]]) -> None:
    if tier2 is None or state is None:
        return
    dev = tier2.uni_w_i8.device
    if "canon_lut" in state:
        canon_lut = unpack_uint32_from_load(state["canon_lut"])
        tier2.canon_lut.copy_(canon_lut.to(device=dev, dtype=torch.uint32))
        tier2.canon_lut_i64.copy_(tier2.canon_lut.to(torch.int64))
    for k in (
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
    ):
        getattr(tier2, k).copy_(state[k].to(dev))
    tier2.use_int4_ste = bool(state.get("use_int4_ste", False))
    if tier2.use_bloom and tier2.bloom_filters is not None and "bloom_filters" in state:
        for name, buf in state["bloom_filters"].items():
            tier2.bloom_filters[name].packed_counters.copy_(buf.to(dev))


def save_sidecar_atomic_checkpoint(
    latest_dir: Path,
    *,
    sidecar: Core0SidecarModule,
    optimizer: torch.optim.Optimizer,
    optimizer_kind: str,
    is_zero1: bool,
    pack_name: str,
    tier2_engram: Optional[Tier2CartridgeEngram],
    domain_stream: SidecarTokenStream,
    neg_stream: SidecarTokenStream,
    pack_cfg: SidecarPackConfig,
    sdk_cfg: StrangerSDKConfig,
    global_step: int,
    total_tokens: int,
    qat_active: bool,
    reg_generator: torch.Generator,
    device: torch.device,
    rank: int,
    world_size: int,
    process_group: Optional[object] = None,
    telemetry: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Cooperatively consolidate ZeRO-1 + per-rank cursors/RNG (CPU + CUDA) and write atomic checkpoint."""
    sync_ddp = bool(world_size > 1 and dist.is_available() and dist.is_initialized())

    # CRITICAL ZeRO-1 invariant: ALL ranks must call consolidate_state_dict(to=0) before rank 0 reads it!
    if is_zero1 and isinstance(optimizer, ZeroRedundancyOptimizer):
        optimizer.consolidate_state_dict(to=0)

    cuda_rng_state = (
        torch.cuda.get_rng_state(device).cpu()
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    local_rank_state = {
        "domain_cursor": domain_stream.state_dict(),
        "neg_cursor": neg_stream.state_dict(),
        "reg_rng_state": reg_generator.get_state().cpu(),
        "torch_rng_state": torch.get_rng_state().cpu(),
        "cuda_rng_state": cuda_rng_state,
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if sync_ddp:
        per_rank_states: List[Optional[Dict[str, Any]]] = [None] * world_size
        dist.all_gather_object(per_rank_states, local_rank_state, group=process_group)
    else:
        per_rank_states = [local_rank_state]

    meta_out: Optional[Dict[str, Any]] = None
    if (not sync_ddp) or rank == 0:
        latest_dir.mkdir(parents=True, exist_ok=True)
        opt_sd = optimizer.state_dict()
        # Free consolidated ZeRO-1 peer shard cache immediately after snapshotting!
        if is_zero1 and isinstance(optimizer, ZeroRedundancyOptimizer):
            all_st = getattr(optimizer, "_all_states", None)
            if isinstance(all_st, list):
                all_st.clear()
        payload = {
            "schema_version": "sidecar_forge_ckpt_v1",
            "pack_name": str(pack_name),
            "optimizer_kind": str(optimizer_kind),
            "global_step": int(global_step),
            "total_tokens": int(total_tokens),
            "qat_active": bool(qat_active),
            "world_size": int(world_size),
            "pack_config": asdict(pack_cfg),
            "sdk_config": asdict(sdk_cfg),
            "sidecar_state_dict": {k: v.detach().cpu() for k, v in sidecar.state_dict().items()},
            "optimizer_state_dict": opt_sd,
            "tier2_engram_state": _snapshot_tier2_state(tier2_engram),
            "per_rank_states": per_rank_states,
            "telemetry": dict(telemetry or {}),
        }
        state_path = latest_dir / "trainer_state.pt"
        save_atomic_checkpoint(state_path, payload)
        sha = _sha256_file(state_path)
        meta_out = {
            "schema_version": "sidecar_forge_ckpt_v1",
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pack_name": str(pack_name),
            "optimizer_kind": str(optimizer_kind),
            "global_step": int(global_step),
            "total_tokens": int(total_tokens),
            "qat_active": bool(qat_active),
            "world_size": int(world_size),
            "preset": pack_cfg.name,
            "trainer_state_file": "trainer_state.pt",
            "trainer_state_bytes": int(state_path.stat().st_size),
            "trainer_state_sha256": sha,
            "telemetry": dict(telemetry or {}),
        }
        _atomic_write_json(latest_dir / "metadata.json", meta_out)

    if sync_ddp:
        dist.barrier(group=process_group)
    return meta_out


def load_sidecar_atomic_checkpoint(
    latest_dir: Path,
    *,
    sidecar: Core0SidecarModule,
    optimizer: torch.optim.Optimizer,
    optimizer_kind: str,
    pack_name: str,
    pack_cfg: SidecarPackConfig,
    tier2_engram: Optional[Tier2CartridgeEngram],
    domain_stream: SidecarTokenStream,
    neg_stream: SidecarTokenStream,
    reg_generator: torch.Generator,
    device: torch.device,
    rank: int,
    world_size: int,
) -> Dict[str, Any]:
    """Validate manifest and restore sidecar, optimizer, Tier-2 Engram, cursors, and CPU+CUDA RNG."""
    state_path = latest_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Sidecar checkpoint not found: {state_path}")
    ck = load_atomic_checkpoint(state_path, map_location="cpu")

    if ck.get("schema_version") != "sidecar_forge_ckpt_v1":
        raise ValueError(f"Unsupported checkpoint schema_version: {ck.get('schema_version')!r}")
    if ck.get("pack_name") is not None and str(ck["pack_name"]) != str(pack_name):
        raise ValueError(
            f"Checkpoint pack_name mismatch: saved={ck['pack_name']!r} != current={pack_name!r}"
        )
    if ck.get("optimizer_kind") is not None and str(ck["optimizer_kind"]) != str(optimizer_kind):
        raise ValueError(
            f"Checkpoint optimizer mismatch: saved={ck['optimizer_kind']!r} != current={optimizer_kind!r}"
        )
    saved_ws = int(ck.get("world_size", 1))
    if saved_ws != int(world_size):
        raise ValueError(
            f"Checkpoint world_size mismatch: saved={saved_ws} != current={world_size} "
            "(refusing to duplicate rank-0 cursors across new ranks!)"
        )
    saved_pcfg = ck.get("pack_config") or {}
    if saved_pcfg.get("name") and str(saved_pcfg["name"]) != str(pack_cfg.name):
        raise ValueError(
            f"Checkpoint preset mismatch: saved={saved_pcfg['name']!r} != current={pack_cfg.name!r}"
        )
    saved_abi = saved_pcfg.get("abi") or {}
    if saved_abi:
        for field_k in ("hidden_size", "vocab_size", "engram_dim"):
            if saved_abi.get(field_k) != getattr(pack_cfg.abi, field_k):
                raise ValueError(
                    f"Checkpoint ABI mismatch on {field_k}: saved={saved_abi.get(field_k)} "
                    f"!= current={getattr(pack_cfg.abi, field_k)}"
                )
    for t2_k in ("enable_tier2_engram", "tier2_rows_per_head", "tier2_use_bloom", "small_corpus_mode"):
        if t2_k in saved_pcfg and saved_pcfg[t2_k] != getattr(pack_cfg, t2_k):
            raise ValueError(
                f"Checkpoint Tier-2 config mismatch on {t2_k}: saved={saved_pcfg[t2_k]} "
                f"!= current={getattr(pack_cfg, t2_k)}"
            )

    # Pass CPU state_dict directly so PyTorch copies in-place without a 6-8.5 GiB duplicate GPU dict!
    sidecar.load_state_dict(ck["sidecar_state_dict"])
    if ck.get("optimizer_state_dict"):
        optimizer.load_state_dict(ck["optimizer_state_dict"])
    _restore_tier2_state(tier2_engram, ck.get("tier2_engram_state"))

    if bool(ck.get("qat_active", False)):
        sidecar.enable_qat_ste(group_size=sidecar.pack_config.qat_group_size)
        if tier2_engram is not None:
            tier2_engram.enable_int4_ste()

    per_rank = ck.get("per_rank_states") or []
    if rank >= len(per_rank) or per_rank[rank] is None:
        raise ValueError(f"Checkpoint missing per-rank cursor/RNG state for rank={rank}")
    r_state = per_rank[rank]
    domain_stream.load_state_dict(r_state["domain_cursor"])
    neg_stream.load_state_dict(r_state["neg_cursor"])
    if r_state.get("reg_rng_state") is not None:
        reg_generator.set_state(r_state["reg_rng_state"])
    if r_state.get("torch_rng_state") is not None:
        torch.set_rng_state(r_state["torch_rng_state"])
    if r_state.get("cuda_rng_state") is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(r_state["cuda_rng_state"], device=device)
    if r_state.get("numpy_rng_state") is not None:
        np.random.set_state(r_state["numpy_rng_state"])
    if r_state.get("python_rng_state") is not None:
        random.setstate(r_state["python_rng_state"])

    tel = ck.get("telemetry") or {}
    return {
        "global_step": int(ck["global_step"]),
        "total_tokens": int(ck["total_tokens"]),
        "total_domain_tokens": int(tel.get("total_domain_tokens", 0)),
        "total_neg_anchor_tokens": int(tel.get("total_neg_anchor_tokens", 0)),
        "qat_active": bool(ck.get("qat_active", False)),
    }


def export_omnipack_artifact(
    export_dir: Path,
    *,
    pack_name: str,
    sidecar: Core0SidecarModule,
    tier2_engram: Optional[Tier2CartridgeEngram],
    calib_profile: Optional[MountCalibrationProfile],
    u1_hub_pcs: Optional[torch.Tensor],
    trunk_info: Dict[str, Any],
    train_summary: Dict[str, Any],
    export_dtype: torch.dtype = torch.bfloat16,
    allow_uncalibrated_export: bool = False,
    preexported_cartridge: Optional[PackedInt4Cartridge] = None,
) -> Dict[str, Any]:
    """Export self-contained ``<pack_name>.omnipack/`` via fresh staging dir (zero stale files!)."""
    from safetensors.torch import save_file as st_save_file

    validate_pack_name(pack_name)
    export_root = Path(export_dir)
    export_root.mkdir(parents=True, exist_ok=True)
    if calib_profile is not None and (not calib_profile.passed_zero_trust_gate) and (not allow_uncalibrated_export):
        q_path = export_root / f"{pack_name}.quarantined_calibration.json"
        _atomic_write_json(q_path, calib_profile.to_dict())
        raise RuntimeError(
            f"Zero-trust mount calibration FAILED for {pack_name!r} ({calib_profile.gate_notes}); "
            f"refusing to export usable .omnipack (diagnostic saved to {q_path})."
        )

    pack_dir = export_root / f"{pack_name}.omnipack"
    staging_dir = export_root / f"{pack_name}.omnipack.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: Dict[str, Dict[str, Any]] = {}

    try:
        def _atomic_st_save(path: Path, tensors: Dict[str, torch.Tensor], metadata: Dict[str, str]) -> None:
            tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
            st_save_file(tensors, str(tmp), metadata=metadata)
            os.replace(tmp, path)
            files_manifest[path.name] = {
                "bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }

        # 1. Sidecar weights (safetensors)
        sc_tensors: Dict[str, torch.Tensor] = {}
        for k, v in sidecar.state_dict().items():
            t = v.detach().cpu().contiguous()
            if t.is_floating_point() and not any(pin in k for pin in ("alpha", "expert_bias")):
                t = t.to(export_dtype)
            sc_tensors[k] = t
        if u1_hub_pcs is not None and u1_hub_pcs.numel() > 0:
            sc_tensors["mount_u1_hub_pcs"] = u1_hub_pcs.detach().float().cpu().contiguous()

        param_summary = sidecar.parameter_summary()
        sc_meta = {
            "format": "core0_omnipack_sidecar_v1",
            "license": "Apache-2.0",
            "pack_name": str(pack_name),
            "preset": str(sidecar.pack_config.name),
            "abi_version": str(sidecar.pack_config.abi.abi_version),
            "is_additive_cosocket": str(sidecar.pack_config.is_additive_cosocket),
            "total_params": str(param_summary["total_params"]),
            "active_expert_params": str(param_summary["active_expert_params"]),
        }
        _atomic_st_save(staging_dir / "sidecar_weights.safetensors", sc_tensors, sc_meta)

        # 2. Tier-2 Engram Packed INT4 (16 B/32d)
        tier2_info: Optional[Dict[str, Any]] = None
        if tier2_engram is not None or preexported_cartridge is not None:
            cart = (
                preexported_cartridge
                if preexported_cartridge is not None
                else tier2_engram.export_int4_cartridge(name=f"{pack_name}_tier2")  # type: ignore[union-attr]
            )
            t2_tensors, t2_meta = cart.to_safetensors_dict()
            if tier2_engram is not None:
                t2_tensors["canon_lut"] = tier2_engram.canon_lut.detach().cpu().contiguous()
            _atomic_st_save(staging_dir / "tier2_engram_int4.safetensors", t2_tensors, t2_meta)
            tier2_info = {
                "geometry": f"{cart.num_heads}x{cart.head_dim}d",
                "rows_per_head": cart.rows_per_head,
                "packed_bytes": cart.packed_bytes,
                "packed_mib": cart.packed_mib,
                "w_up_seed": cart.w_up_seed,
                "w_up_gain": cart.w_up_gain,
                "use_bloom": cart.use_bloom,
                "canon_lut_sha256": cart.canon_lut_sha256,
            }

        # 3. Zero-trust mount calibration JSON
        if calib_profile is not None:
            cal_path = staging_dir / "mount_calibration.json"
            _atomic_write_json(cal_path, calib_profile.to_dict())
            files_manifest[cal_path.name] = {
                "bytes": int(cal_path.stat().st_size),
                "sha256": _sha256_file(cal_path),
            }

        # 4. Top-level metadata.json
        meta = {
            "schema_version": "core0_omnipack_v1",
            "license": "Apache-2.0",
            "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pack_name": str(pack_name),
            "pack_config": asdict(sidecar.pack_config),
            "param_summary": param_summary,
            "tier2_engram": tier2_info,
            "trunk_info": trunk_info,
            "train_summary": train_summary,
            "mount_calibration_passed": bool(calib_profile.passed_zero_trust_gate) if calib_profile else None,
            "files": files_manifest,
        }
        _atomic_write_json(staging_dir / "metadata.json", meta)

        # Clean replace target pack_dir (prevents stale leftover files across re-exports!)
        old_backup = export_root / f"{pack_name}.omnipack.old.{os.getpid()}"
        if pack_dir.exists():
            os.replace(pack_dir, old_backup)
        os.replace(staging_dir, pack_dir)
        if old_backup.exists():
            shutil.rmtree(old_backup, ignore_errors=True)
        return {"pack_dir": str(pack_dir), "metadata": meta}
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def upload_pack_to_hf(
    local_dir: Path,
    repo_id: str,
    *,
    path_in_repo: str = "",
    dry_run: bool = False,
    allow_uncalibrated: bool = False,
) -> Dict[str, Any]:
    """Opt-in single-repo-scoped HF pack sync (reads HF_TOKEN from env ONLY!).

    Enforces:
      - Strict ``owner/repo`` repo_id syntax.
      - Zero-trust gate check (``metadata.json["mount_calibration_passed"] is True``).
      - Manifest-only regular file upload (rejects symlinks and untracked/stale files).
      - NEVER logs or echoes HF_TOKEN.
    """
    repo_id = repo_id.strip()
    if not HF_REPO_RE.match(repo_id) or ".." in repo_id:
        raise ValueError(
            f"Invalid --hf-upload-repo {repo_id!r}; expected single-repo 'owner/repo' format."
        )
    if path_in_repo:
        if ".." in path_in_repo or path_in_repo.startswith("/") or "\\" in path_in_repo:
            raise ValueError(f"Unsafe path_in_repo rejected: {path_in_repo!r}")
    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Upload directory not found: {local_dir}")

    meta_path = local_dir / "metadata.json"
    if not meta_path.is_file() or meta_path.is_symlink():
        raise FileNotFoundError(f"Pack directory missing regular metadata.json: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not allow_uncalibrated and meta.get("mount_calibration_passed") is not True:
        raise RuntimeError(
            f"Refusing HF upload for {local_dir.name}: mount_calibration_passed="
            f"{meta.get('mount_calibration_passed')!r} (zero-trust gate failed or missing)."
        )

    manifest_files = sorted(set(list((meta.get("files") or {}).keys()) + ["metadata.json"]))
    for rel in manifest_files:
        fp = local_dir / rel
        if fp.is_symlink() or not fp.is_file():
            raise RuntimeError(f"Manifest entry {rel!r} missing or symlink in {local_dir}")

    if dry_run:
        return {
            "status": "dry_run",
            "repo_id": repo_id,
            "path_in_repo": path_in_repo or "/",
            "file_count": len(manifest_files),
            "files": manifest_files,
            "token_present": bool(os.environ.get("HF_TOKEN")),
        }

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required for --hf-upload-repo (pass via env, never CLI args!)."
        )
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo or None,
        allow_patterns=manifest_files,
        commit_message=f"Core0 Sidecar Pack-Forge sync ({local_dir.name})",
    )
    return {
        "status": "uploaded",
        "repo_id": repo_id,
        "path_in_repo": path_in_repo or "/",
        "file_count": len(manifest_files),
        "commit_oid": getattr(commit_info, "oid", None),
    }


# ---------------------------------------------------------------------------
# 6. Core Training Loop (Single-Rank & Multi-Rank CUDA/ROCm/CPU)
# ---------------------------------------------------------------------------


def step_neg_anchor_flags(step_idx: int, grad_accum: int, neg_anchor_ratio: float) -> List[bool]:
    """Deterministic per-microbatch domain (False) vs Core0-Neg-Anchor (True) schedule.

    For a 1-indexed optimizer update ``step_idx``, returns ``grad_accum`` booleans
    determining which microbatches sample from Core0-Neg-Anchor vs. the domain stream.
    Keeping ``(micro_batch_size, grad_accum_steps, neg_anchor_ratio)`` identical across
    controlled scaling runs guarantees 100% identical per-update sample composition.
    """
    neg_thresh = int(round(float(neg_anchor_ratio) * 100.0))
    base = (int(step_idx) - 1) * int(grad_accum)
    return [(((base + mb) * 37) % 100) < neg_thresh for mb in range(int(grad_accum))]


def _sync_bool_flag_max(flag: bool, device: torch.device, world_size: int, pg: Optional[object]) -> bool:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=pg)
    return bool(int(t.item()) > 0)


def run_sidecar_training(args: argparse.Namespace) -> Dict[str, Any]:
    global _SIGNAL_RECEIVED
    _SIGNAL_RECEIVED = None
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    hw = detect_hardware_backend(force_cpu=bool(args.force_cpu), local_rank=local_rank)
    if args.require_gpu and hw.backend == "cpu":
        raise RuntimeError(
            "HARD GPU GUARD FAILED: --require-gpu set but no CUDA/ROCm GPU detected!"
        )

    device = torch.device(f"cuda:{local_rank}") if hw.backend in ("cuda", "rocm") else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    dist_initialized_here = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=hw.dist_backend, rank=rank, world_size=world_size)
        dist_initialized_here = True

    try:
        validate_pack_name(args.pack_name)
        stop_at_step = int(args.stop_at_step)
        if stop_at_step < 0:
            raise ValueError(f"--stop-at-step must be >= 0, got {stop_at_step}")
        has_trunk_ckpt = bool(args.trunk_checkpoint and str(args.trunk_checkpoint).strip())
        if args.require_tier1_engram and args.allow_missing_tier1_engram:
            raise ValueError(
                "Cannot specify both --require-tier1-engram and --allow-missing-tier1-engram"
            )
        require_tier1_engram = bool(
            args.require_tier1_engram or (has_trunk_ckpt and not args.allow_missing_tier1_engram)
        )
        allow_synth = bool(args.smoke_test or args.allow_synthetic)
        if (not allow_synth) and (not has_trunk_ckpt):
            raise ValueError(
                "--trunk-checkpoint is required for production runs! "
                "Pass --smoke-test or --allow-synthetic only for synthetic bring-up tests."
            )
        if args.hf_upload_repo and allow_synth and (not args.dry_run):
            raise ValueError(
                "Refusing live --hf-upload-repo publication from a --smoke-test / --allow-synthetic run!"
            )

        # Resolve preset & overrides
        t2_rows = args.tier2_rows_per_head
        if args.smoke_test and t2_rows is None and args.preset != "tiny_cpu_test":
            t2_rows = 65_536
        pack_cfg = get_sidecar_preset(
            args.preset,
            vocab_size=args.vocab_size,
            tier2_rows_per_head=t2_rows,
            tier2_use_bloom=bool(args.tier2_bloom),
            small_corpus_mode=bool(args.small_corpus_mode),
        )
        if args.disable_tier2:
            pack_cfg.enable_tier2_engram = False
        if (
            pack_cfg.name == "core1_2_2b_a350m"
            and hw.backend in ("cuda", "rocm")
            and hw.total_vram_gib > 0.0
            and hw.total_vram_gib <= 26.0
            and not args.allow_tight_vram
        ):
            raise ValueError(
                f"Preset 'core1_2_2b_a350m' (2.27B FP32 master+grads) exceeds safe 22.0 GiB ceiling on "
                f"{hw.total_vram_gib:.1f} GiB {hw.device_name}; train Core 1 on >=32 GB GPUs (e.g. R9700/A100) "
                "or pass --allow-tight-vram explicitly."
            )

        sdk_cfg = StrangerSDKConfig(
            p_drop=float(args.p_drop),
            p_interf=float(args.p_interf),
            max_foreign_rms=float(args.max_foreign_rms),
        )

        # Deterministic per-rank seeding
        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed) + rank)
        random.seed(int(args.seed) + rank)
        reg_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 10_000 + rank)

        trunk, tier1_engram, trunk_info = load_frozen_trunk_and_sharded_tier1(
            trunk_checkpoint=Path(args.trunk_checkpoint) if args.trunk_checkpoint else None,
            pack_cfg=pack_cfg,
            device=device,
            hw=hw,
            rank=rank,
            world_size=world_size,
            fuse_trunk=bool(args.fuse_trunk and device.type == "cuda"),
            seed=int(args.seed),
            tiny_tier1_rows=128,
        )
        tier1_check = verify_tier1_engram_restored_and_active(
            trunk,
            tier1_engram,
            trunk_info=trunk_info,
            device=device,
            hw=hw,
            rank=rank,
            world_size=world_size,
            require_tier1_engram=require_tier1_engram,
        )
        trunk_info["tier1_engram_check"] = tier1_check

        # Sidecar & Tier-2 Engram (same deterministic init across all ranks!)
        torch.manual_seed(int(args.seed) + 42_001)
        sidecar = Core0SidecarModule(pack_cfg).to(device)
        param_summary = sidecar.parameter_summary()

        canon_lut = None
        if tier1_engram is not None and hasattr(tier1_engram, "canon_lut"):
            canon_lut = tier1_engram.canon_lut.detach().cpu().clone()
        elif DEFAULT_CANON_LUT.is_file() and pack_cfg.abi.vocab_size == 65_536:
            canon_lut = load_canonical_lut(DEFAULT_CANON_LUT, vocab_size=pack_cfg.abi.vocab_size)
        tier2_engram: Optional[Tier2CartridgeEngram] = None
        if pack_cfg.enable_tier2_engram:
            tier2_engram = Tier2CartridgeEngram.from_pack_config(pack_cfg, canon_lut=canon_lut).to(device)
            tier2_engram.verify_w_up_bus_isolation(trunk)

        regularizer = StrangerSDKRegularizer(sdk_cfg).to(device)
        optimizer, is_zero1 = build_sidecar_optimizer(
            sidecar,
            optimizer_kind=args.optimizer,
            lr=float(args.lr),
            muon_lr=float(args.muon_lr),
            weight_decay=float(args.weight_decay),
            world_size=world_size,
            use_zero1=bool(args.zero1),
            use_fused_adamw=hw.use_fused_adamw,
        )

        seq_len = int(args.seq_len)
        micro_bs = int(args.micro_batch_size)
        grad_accum = int(args.grad_accum_steps)
        max_steps = int(args.max_steps)

        domain_stream = SidecarTokenStream(
            args.pack_name,
            shard_dir=Path(args.domain_shard_dir) if args.domain_shard_dir else None,
            vocab_size=pack_cfg.abi.vocab_size,
            seq_len=seq_len,
            rank=rank,
            world_size=world_size,
            seed=int(args.seed) + 101,
            domain_offset=1,
            allow_synthetic=allow_synth,
        )
        neg_stream = SidecarTokenStream(
            "core0_neg_anchor",
            shard_dir=Path(args.neg_anchor_shard_dir) if args.neg_anchor_shard_dir else None,
            vocab_size=pack_cfg.abi.vocab_size,
            seq_len=seq_len,
            rank=rank,
            world_size=world_size,
            seed=int(args.seed) + 202,
            domain_offset=2,
            allow_synthetic=allow_synth,
        )

        output_dir = Path(args.output_dir)
        latest_dir = output_dir / "latest"

        global_step = 0
        total_tokens = 0
        total_domain_tokens = 0
        total_neg_anchor_tokens = 0
        qat_active = False

        if args.resume and (latest_dir / "trainer_state.pt").is_file():
            resumed = load_sidecar_atomic_checkpoint(
                latest_dir,
                sidecar=sidecar,
                optimizer=optimizer,
                optimizer_kind=args.optimizer,
                pack_name=args.pack_name,
                pack_cfg=pack_cfg,
                tier2_engram=tier2_engram,
                domain_stream=domain_stream,
                neg_stream=neg_stream,
                reg_generator=reg_gen,
                device=device,
                rank=rank,
                world_size=world_size,
            )
            global_step = resumed["global_step"]
            total_tokens = resumed["total_tokens"]
            total_domain_tokens = resumed.get("total_domain_tokens", 0)
            total_neg_anchor_tokens = resumed.get("total_neg_anchor_tokens", 0)
            qat_active = resumed["qat_active"]
            if rank == 0:
                print(
                    f"[sidecar_forge] Resumed {args.pack_name} from step={global_step}, "
                    f"tokens={total_tokens:,}, qat={qat_active}",
                    flush=True,
                )

        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[sidecar_forge] Pack={args.pack_name} preset={pack_cfg.name} "
                f"params={param_summary['total_params']:,} active={param_summary['active_total_params']:,} "
                f"backend={hw.backend}({hw.arch}) world_size={world_size} zero1={is_zero1} "
                f"micro_bs={micro_bs} grad_accum={grad_accum} seq_len={seq_len} "
                f"vram_cap={hw.vram_ceiling_gib}GiB tier2={'on' if tier2_engram else 'off'}",
                flush=True,
            )

        use_amp = bool(hw.bf16_supported and device.type == "cuda")
        use_grad_ckpt = bool(args.grad_ckpt and device.type == "cuda")
        qat_start_step = max(1, int(math.floor(max_steps * float(args.qat_start_frac))))
        save_interval_sec = float(args.save_every_minutes) * 60.0
        last_save_wall = time.monotonic()
        train_t0 = time.perf_counter()
        tokens_this_run = 0
        domain_tokens_this_run = 0
        neg_anchor_tokens_this_run = 0
        last_step_domain_tokens = 0
        last_step_neg_anchor_tokens = 0
        last_step_replay_ratio = 0.0
        metrics_jsonl_path = output_dir / "train_metrics.jsonl"
        nan_count = 0
        last_domain_loss = 0.0
        last_neg_kl = 0.0
        stop_reason = "completed"

        def _sync_stop_reasons() -> Tuple[bool, bool]:
            sig_f = _SIGNAL_RECEIVED is not None
            dl_f = bool(args.deadline_epoch > 0 and time.time() >= float(args.deadline_epoch))
            if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
                return sig_f, dl_f
            vec = torch.tensor([1 if sig_f else 0, 1 if dl_f else 0], dtype=torch.int32, device=device)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            return bool(int(vec[0].item()) > 0), bool(int(vec[1].item()) > 0)

        while global_step < max_steps:
            # Honor --stop-at-step before starting a new step (e.g. if already resumed at >= N)
            if stop_at_step > 0 and global_step >= stop_at_step:
                stop_reason = "stop_at_step"
                break

            # Check cooperative stop before starting step (distinguishing signal vs deadline across all ranks!)
            any_sig, any_dl = _sync_stop_reasons()
            if any_sig or any_dl:
                stop_reason = "signal" if any_sig else "deadline"
                break

            step_idx = global_step + 1

            # Final 10% Q4 QAT cooldown activation
            if (not qat_active) and float(args.qat_start_frac) < 1.0 and step_idx >= qat_start_step:
                sidecar.enable_qat_ste(group_size=pack_cfg.qat_group_size)
                if tier2_engram is not None:
                    tier2_engram.enable_int4_ste()
                qat_active = True
                if rank == 0:
                    print(f"[sidecar_forge] Enabled Q4 QAT/STE cooldown at step={step_idx}", flush=True)

            lr_mult = cosine_warmup_lr_mult(
                step_idx,
                total_steps=max_steps,
                warmup_steps=int(args.warmup_steps),
                min_lr_ratio=float(args.min_lr_ratio),
            )
            cur_lr = set_optimizer_lr_scale(
                optimizer,
                base_lr=float(args.lr),
                base_muon_lr=float(args.muon_lr),
                lr_mult=lr_mult,
            )
            cur_t2_lr = float(args.tier2_lr) * lr_mult

            sidecar.train()
            regularizer.train()
            if tier2_engram is not None:
                tier2_engram.train()
                tier2_engram.zero_sparse_grad()
            optimizer.zero_grad(set_to_none=True)

            dom_loss_sum = 0.0
            dom_cnt = 0
            neg_kl_sum = 0.0
            neg_cnt = 0
            step_tokens_local = 0
            step_domain_tokens_local = 0
            step_neg_anchor_tokens_local = 0

            # Deterministic 70/30 domain vs Core0-Neg-Anchor replay schedule
            mb_neg_flags = step_neg_anchor_flags(step_idx, grad_accum, float(args.neg_anchor_ratio))
            for is_neg in mb_neg_flags:
                batch = neg_stream.next_batch(micro_bs) if is_neg else domain_stream.next_batch(micro_bs)
                tok_ids = batch["token_ids"].to(device=device, dtype=torch.int64, non_blocking=True)
                targets = batch["targets"].to(device=device, dtype=torch.int64, non_blocking=True)
                bos_mask = batch["bos_sys_mask"].to(device=device, dtype=torch.bool, non_blocking=True)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = forward_frozen_trunk_with_sidecar(
                        trunk,
                        tok_ids,
                        tier1_engram=tier1_engram,
                        tier2_engram=tier2_engram,
                        sidecar=sidecar,
                        regularizer=regularizer,
                        bos_sys_mask=bos_mask,
                        num_loops=int(args.num_loops),
                        grad_ckpt=use_grad_ckpt,
                        update_tier2_bloom=(not is_neg),
                        record_tier2_bloom_for_ddp=(not is_neg and world_size > 1),
                        return_delta_l2=is_neg,
                        return_base_hidden=is_neg,
                        generator=reg_gen,
                    )
                    if is_neg:
                        assert out["u_base"] is not None
                        kl = chunked_topk_kl_abstinence_loss(
                            out["u_out"],
                            out["u_base"],
                            trunk.embed_tokens.weight,
                            valid_mask=~bos_mask,
                            top_k=64,
                            chunk_size=int(args.chunk_ce_size),
                        )
                        loss = float(args.neg_kl_weight) * kl + float(args.neg_delta_l2_weight) * out["delta_l2"]
                        neg_kl_sum += float(kl.detach().item())
                        neg_cnt += 1
                    else:
                        loss = chunked_factorized_ce_loss(
                            out["u_out"],
                            trunk.embed_tokens.weight,
                            targets,
                            chunk_size=int(args.chunk_ce_size),
                        )
                        dom_loss_sum += float(loss.detach().item())
                        dom_cnt += 1

                (loss / float(grad_accum)).backward()
                n_mb_toks = int(tok_ids.numel())
                step_tokens_local += n_mb_toks
                if is_neg:
                    step_neg_anchor_tokens_local += n_mb_toks
                else:
                    step_domain_tokens_local += n_mb_toks

            grads_ok = sync_sidecar_gradients_ddp(sidecar, world_size=world_size)
            if not grads_ok:
                nan_count += 1
                optimizer.zero_grad(set_to_none=True)
                if tier2_engram is not None:
                    tier2_engram.zero_sparse_grad()
                raise RuntimeError(
                    f"[sidecar_forge] Instant NaN/Inf gradient abort at step={step_idx} (nan_count={nan_count})!"
                )

            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in sidecar.parameters() if p.requires_grad],
                max_norm=float(args.max_grad_norm),
            )
            norm_bad = not math.isfinite(float(grad_norm))
            if _sync_bool_flag_max(norm_bad, device, world_size, None):
                nan_count += 1
                optimizer.zero_grad(set_to_none=True)
                if tier2_engram is not None:
                    tier2_engram.zero_sparse_grad()
                raise RuntimeError(
                    f"[sidecar_forge] Non-finite post-clip grad norm ({grad_norm}) at step={step_idx}!"
                )
            optimizer.step()
            # Free 5.9-8.5 GiB of p.grad immediately after step (before ZeRO-1 consolidate or calibration!)
            optimizer.zero_grad(set_to_none=True)
            sidecar.update_load_balance_biases(gamma=float(args.lb_gamma), sync_ddp=(world_size > 1))

            if tier2_engram is not None:
                tier2_engram.step_optimizer(
                    lr=cur_t2_lr,
                    beta2=0.999,
                    grad_clip_norm=1.0,
                    stochastic_rounding=True,
                    sync_ddp=(world_size > 1),
                    use_kahan=True,
                )

            mem_err_msg = ""
            try:
                mem_tel = check_gpu_memory_guard(hw, device, context=f"step={step_idx}")
            except RuntimeError as exc:
                mem_err_msg = str(exc)
                mem_tel = {"peak_reserved_gib": -1.0, "peak_allocated_gib": -1.0, "num_alloc_retries": -1}
            if _sync_bool_flag_max(bool(mem_err_msg), device, world_size, None):
                raise RuntimeError(mem_err_msg or f"[sidecar_forge] Peer rank violated GPU memory guard at step={step_idx}")
            global_step = step_idx
            step_toks_global = step_tokens_local * world_size
            step_domain_tokens_global = step_domain_tokens_local * world_size
            step_neg_anchor_tokens_global = step_neg_anchor_tokens_local * world_size
            step_replay_ratio = (
                float(step_neg_anchor_tokens_global) / float(step_toks_global)
                if step_toks_global > 0
                else 0.0
            )
            total_tokens += step_toks_global
            total_domain_tokens += step_domain_tokens_global
            total_neg_anchor_tokens += step_neg_anchor_tokens_global
            tokens_this_run += step_toks_global
            domain_tokens_this_run += step_domain_tokens_global
            neg_anchor_tokens_this_run += step_neg_anchor_tokens_global
            last_step_domain_tokens = step_domain_tokens_global
            last_step_neg_anchor_tokens = step_neg_anchor_tokens_global
            last_step_replay_ratio = step_replay_ratio
            if dom_cnt > 0:
                last_domain_loss = dom_loss_sum / dom_cnt
            if neg_cnt > 0:
                last_neg_kl = neg_kl_sum / neg_cnt

            if rank == 0:
                step_metric_rec = {
                    "step": global_step,
                    "micro_batch_size": micro_bs,
                    "grad_accum_steps": grad_accum,
                    "seq_len": seq_len,
                    "world_size": world_size,
                    "domain_tokens": step_domain_tokens_global,
                    "neg_anchor_tokens": step_neg_anchor_tokens_global,
                    "replay_ratio": round(step_replay_ratio, 6),
                    "total_tokens": total_tokens,
                    "total_domain_tokens": total_domain_tokens,
                    "total_neg_anchor_tokens": total_neg_anchor_tokens,
                    "cumulative_replay_ratio": round(
                        float(total_neg_anchor_tokens) / float(total_tokens) if total_tokens > 0 else 0.0,
                        6,
                    ),
                    "dom_loss": round(last_domain_loss, 6),
                    "neg_kl": round(last_neg_kl, 6),
                    "lr": cur_lr,
                    "qat_active": qat_active,
                }
                with open(metrics_jsonl_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(step_metric_rec, sort_keys=True) + "\n")

            if rank == 0 and (
                global_step % max(1, int(args.log_every)) == 0
                or global_step == max_steps
                or (stop_at_step > 0 and global_step >= stop_at_step)
            ):
                dt = max(1e-6, time.perf_counter() - train_t0)
                tok_s = tokens_this_run / dt
                print(
                    f"[sidecar_forge] step={global_step}/{max_steps} tok={total_tokens:,} "
                    f"domain_tokens={step_domain_tokens_global:,} neg_anchor_tokens={step_neg_anchor_tokens_global:,} "
                    f"replay_ratio={step_replay_ratio:.4f} "
                    f"dom_loss={last_domain_loss:.4f} neg_kl={last_neg_kl:.5f} lr={cur_lr:.2e} "
                    f"tok/s={tok_s:,.0f} vram={mem_tel['peak_reserved_gib']:.2f}GiB qat={qat_active}",
                    flush=True,
                )

            # Periodic checkpoint trigger (synchronized across all ranks!)
            periodic_due = save_interval_sec > 0 and (time.monotonic() - last_save_wall) >= save_interval_sec
            if _sync_bool_flag_max(periodic_due, device, world_size, None):
                save_sidecar_atomic_checkpoint(
                    latest_dir,
                    sidecar=sidecar,
                    optimizer=optimizer,
                    optimizer_kind=args.optimizer,
                    is_zero1=is_zero1,
                    pack_name=args.pack_name,
                    tier2_engram=tier2_engram,
                    domain_stream=domain_stream,
                    neg_stream=neg_stream,
                    pack_cfg=pack_cfg,
                    sdk_cfg=sdk_cfg,
                    global_step=global_step,
                    total_tokens=total_tokens,
                    qat_active=qat_active,
                    reg_generator=reg_gen,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    telemetry={
                        "last_domain_loss": last_domain_loss,
                        "last_neg_kl": last_neg_kl,
                        "domain_tokens": last_step_domain_tokens,
                        "neg_anchor_tokens": last_step_neg_anchor_tokens,
                        "replay_ratio": round(last_step_replay_ratio, 6),
                        "total_domain_tokens": total_domain_tokens,
                        "total_neg_anchor_tokens": total_neg_anchor_tokens,
                        "cumulative_replay_ratio": round(
                            float(total_neg_anchor_tokens) / float(total_tokens) if total_tokens > 0 else 0.0,
                            6,
                        ),
                        **mem_tel,
                    },
                )
                last_save_wall = time.monotonic()

            # Mid-run signal/deadline/stop-at-step check right after step completes
            any_sig_post, any_dl_post = _sync_stop_reasons()
            if any_sig_post or any_dl_post:
                stop_reason = "signal" if any_sig_post else "deadline"
                break
            if stop_at_step > 0 and global_step >= stop_at_step and global_step < max_steps:
                stop_reason = "stop_at_step"
                break

        elapsed = max(1e-6, time.perf_counter() - train_t0)
        tok_per_sec = round(tokens_this_run / elapsed, 2)
        final_mem = check_gpu_memory_guard(hw, device, context="final")

        # Always flush final atomic checkpoint on exit (zero-loss SIGTERM / deadline / completion!)
        cumulative_replay_ratio = (
            float(total_neg_anchor_tokens) / float(total_tokens) if total_tokens > 0 else 0.0
        )
        run_replay_ratio = (
            float(neg_anchor_tokens_this_run) / float(tokens_this_run) if tokens_this_run > 0 else 0.0
        )
        train_summary = {
            "pack_name": args.pack_name,
            "preset": pack_cfg.name,
            "stop_reason": stop_reason,
            "global_step": global_step,
            "max_steps": max_steps,
            "stop_at_step": stop_at_step,
            "micro_batch_size": micro_bs,
            "grad_accum_steps": grad_accum,
            "seq_len": seq_len,
            "total_tokens": total_tokens,
            "tokens_this_run": tokens_this_run,
            "domain_tokens": last_step_domain_tokens,
            "neg_anchor_tokens": last_step_neg_anchor_tokens,
            "replay_ratio": round(last_step_replay_ratio, 6),
            "total_domain_tokens": total_domain_tokens,
            "total_neg_anchor_tokens": total_neg_anchor_tokens,
            "cumulative_replay_ratio": round(cumulative_replay_ratio, 6),
            "domain_tokens_this_run": domain_tokens_this_run,
            "neg_anchor_tokens_this_run": neg_anchor_tokens_this_run,
            "run_replay_ratio": round(run_replay_ratio, 6),
            "elapsed_sec": round(elapsed, 3),
            "tok_per_sec": tok_per_sec,
            "last_domain_loss": round(last_domain_loss, 6),
            "last_neg_kl": round(last_neg_kl, 6),
            "qat_active": qat_active,
            "nan_count": nan_count,
            "backend": asdict(hw),
            "world_size": world_size,
            "zero1": is_zero1,
            "require_tier1_engram": require_tier1_engram,
            "tier1_engram": tier1_check,
            **final_mem,
        }
        save_sidecar_atomic_checkpoint(
            latest_dir,
            sidecar=sidecar,
            optimizer=optimizer,
            optimizer_kind=args.optimizer,
            is_zero1=is_zero1,
            pack_name=args.pack_name,
            tier2_engram=tier2_engram,
            domain_stream=domain_stream,
            neg_stream=neg_stream,
            pack_cfg=pack_cfg,
            sdk_cfg=sdk_cfg,
            global_step=global_step,
            total_tokens=total_tokens,
            qat_active=qat_active,
            reg_generator=reg_gen,
            device=device,
            rank=rank,
            world_size=world_size,
            telemetry=train_summary,
        )

        # Export .omnipack + Zero-Trust Mount Calibration when completed or requested.
        # Finish ALL distributed collectives (broadcast probe + cooperative calibration on EXACT
        # post-export BF16 + INT4 weights + barrier) BEFORE rank-0-only disk/HF I/O!
        export_info: Optional[Dict[str, Any]] = None
        if args.export_on_exit or stop_reason == "completed":
            optimizer.zero_grad(set_to_none=True)
            export_dtype = torch.bfloat16 if hw.bf16_supported else torch.float32

            # Materialize exact shipped weights BEFORE calibration so pack_weights_sha256 &
            # (tau_p, sigma_p) match the exported .omnipack bit-for-bit!
            sidecar.disable_qat_ste()
            if export_dtype != torch.float32:
                sidecar = sidecar.to(dtype=export_dtype)
            exported_cart: Optional[PackedInt4Cartridge] = None
            if tier2_engram is not None:
                tier2_engram.disable_int4_ste()
                exported_cart = tier2_engram.export_int4_cartridge(name=f"{args.pack_name}_tier2")
                tier2_engram.load_int4_cartridge(exported_cart)

            # Broadcast Rank-0's neutral probe so ALL ranks calibrate on identical tokens (zero hang!)
            target_probe_toks = 2048 if seq_len >= 256 else 512
            probe_bs = max(2, int(math.ceil(float(target_probe_toks) / max(seq_len, 1))))
            if rank == 0:
                probe_batch = neg_stream.next_batch(probe_bs)["token_ids"].to(device=device, dtype=torch.int64)
            else:
                probe_batch = torch.empty((probe_bs, seq_len), dtype=torch.int64, device=device)
            if world_size > 1 and dist.is_initialized():
                dist.broadcast(probe_batch, src=0)

            calib_profile, u1_pcs = calibrate_mount_profile(
                trunk,
                sidecar,
                probe_batch,
                tier1_engram=tier1_engram,
                tier2_engram=tier2_engram,
                regularizer=regularizer,
                num_loops=int(args.num_loops),
                pack_name=args.pack_name,
                config=sdk_cfg,
                export_dtype=export_dtype,
                tier2_cartridge=exported_cart,
            )
            if world_size > 1 and dist.is_initialized():
                dist.barrier()
            if rank == 0:
                export_info = export_omnipack_artifact(
                    output_dir / "export",
                    pack_name=args.pack_name,
                    sidecar=sidecar,
                    tier2_engram=tier2_engram,
                    calib_profile=calib_profile,
                    u1_hub_pcs=u1_pcs,
                    trunk_info=trunk_info,
                    train_summary=train_summary,
                    export_dtype=export_dtype,
                    allow_uncalibrated_export=bool(args.allow_uncalibrated_export),
                    preexported_cartridge=exported_cart,
                )
                if args.hf_upload_repo:
                    upload_res = upload_pack_to_hf(
                        Path(export_info["pack_dir"]),
                        args.hf_upload_repo,
                        path_in_repo=f"packs/{args.pack_name}",
                        dry_run=bool(args.dry_run),
                        allow_uncalibrated=bool(args.allow_uncalibrated_export),
                    )
                    export_info["hf_upload"] = upload_res

        result = {"train_summary": train_summary, "export": export_info}
        if rank == 0:
            _atomic_write_json(output_dir / "last_run_receipt.json", result)
        return result
    finally:
        if dist_initialized_here and dist.is_initialized():
            dist.destroy_process_group()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Core 0 Portable CUDA (4x 3090) + ROCm (2x R9700) Sidecar Pack-Forge Trainer"
    )
    p.add_argument("--preset", type=str, default="228m_a28m",
                   help="Sidecar preset: 228m_a28m | 1_5b_a100m | core1_2_2b_a350m | tiny_cpu_test")
    p.add_argument("--pack-name", type=str, default="core0_sidecar_pack",
                   help="Pack output name (e.g. coding_1_5b, lang_python_228m)")
    p.add_argument("--trunk-checkpoint", type=str, default="",
                   help="Path to canonical unfused Core0-500M checkpoint dir or trainer_state.pt")
    p.add_argument("--domain-shard-dir", type=str, default="",
                   help="Directory of uint16 (.u16/.bin) domain training shards")
    p.add_argument("--neg-anchor-shard-dir", type=str, default="",
                   help="Directory of uint16 Core0-Neg-Anchor neutral replay shards")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Output root for latest/ checkpoints, receipts, and export/<pack>.omnipack/")
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument(
        "--stop-at-step",
        type=int,
        default=0,
        help="Stop cleanly after global step N without shortening --max-steps (0 = disabled; preserves cosine LR & QAT schedule on resume)",
    )
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--chunk-ce-size", type=int, default=512)
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=2e-3)
    p.add_argument("--tier2-lr", type=float, default=0.08)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lb-gamma", type=float, default=1e-3)
    p.add_argument("--neg-anchor-ratio", type=float, default=0.30)
    p.add_argument("--neg-kl-weight", type=float, default=0.20)
    p.add_argument("--neg-delta-l2-weight", type=float, default=0.05)
    p.add_argument("--p-drop", type=float, default=0.20)
    p.add_argument("--p-interf", type=float, default=0.50)
    p.add_argument("--max-foreign-rms", type=float, default=0.30)
    p.add_argument("--qat-start-frac", type=float, default=0.90)
    p.add_argument("--tier2-rows-per-head", type=int, default=None)
    p.add_argument("--tier2-bloom", action="store_true", help="Enable optional 2-bit Bloom>=3 admission on Tier-2")
    p.add_argument("--small-corpus-mode", action="store_true",
                   help="Opt-in Hybrid Tier-2 sculpting (k=8, shrink=0.005) for <200K-token corpora")
    p.add_argument("--disable-tier2", action="store_true")
    p.add_argument("--zero1", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fuse-trunk", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--export-on-exit", action="store_true")
    p.add_argument("--save-every-minutes", type=float, default=30.0)
    p.add_argument("--deadline-epoch", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--force-cpu", action="store_true")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--hf-upload-repo", type=str, default="",
                   help="Opt-in single-repo HF upload target (owner/repo); reads HF_TOKEN from env only")
    p.add_argument("--allow-synthetic", action="store_true",
                   help="Explicitly allow synthetic trunk/data streams (disabled by default in production)")
    p.add_argument(
        "--require-tier1-engram",
        action="store_true",
        help="Require restored non-zero S3-1B Tier-1 Engram weights active on forward pass (auto-enabled when --trunk-checkpoint is set unless --allow-missing-tier1-engram is passed)",
    )
    p.add_argument(
        "--allow-missing-tier1-engram",
        action="store_true",
        help="Explicitly override auto-enabled --require-tier1-engram when using a --trunk-checkpoint without Tier-1 Engram weights",
    )
    p.add_argument("--allow-uncalibrated-export", action="store_true",
                   help="Explicitly allow exporting a pack that failed the zero-trust mount calibration gate")
    p.add_argument("--allow-tight-vram", action="store_true",
                   help="Allow running 2.27B Core 1 preset on <=24 GB GPUs despite tight FP32 headroom")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-test", action="store_true",
                   help="5-min bring-up verification (NCCL, VRAM < 20 GiB, 0 NaNs, atomic save/resume, tok/s)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.smoke_test:
        # Fast deterministic bring-up test verifying backend, VRAM, 0 NaNs, save/resume, and export!
        if args.max_steps == 1000:
            args.max_steps = 6
        if args.warmup_steps == 50:
            args.warmup_steps = 2
        if args.grad_accum_steps == 8:
            args.grad_accum_steps = 2
        args.log_every = 1
        args.export_on_exit = True
    res = run_sidecar_training(args)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(res["train_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
