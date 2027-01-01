# SPDX-License-Identifier: Apache-2.0
"""Core 0 Arm F3 Static 1-Bit Offline Cross-Document Bloom Loader & PyTorch Module.

Reads the exact binary format produced by ``core0_lab/m3_data/build_arm_f3_bloom.py``:
  - 8-byte magic ``b"C0F3BLM1"``
  - 4-byte little-endian uint32 header length
  - UTF-8 JSON header with per-order ``num_slots``, ``num_hashes``, ``seed_base``, ``bytes``
  - Raw packed 1-bit bitsets for ``("bigram", "skip_bigram_1", "skip_bigram_2", "trigram")``

Provides ``Static1BitBloomAdmissionFilter(nn.Module)``, a drop-in read-only
replacement for ``BloomAdmissionFilter`` inside ``MultiHeadEngramTable``:
  - Bit-exact SplitMix64 hashing & bit indexing matching ``arm_f3_bloom_accel.cpp``
    and ``engram_multihead.py`` on both CPU and CUDA/ROCm GPU.
  - Supports arbitrary per-order ``num_slots`` and ``num_hashes`` directly from
    ``arm_f3_crossdoc_bloom.bin``.
  - Uses 50% less VRAM/RAM than 2-bit packed counters (1 bit/slot vs 2 bits/slot).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from core0_lab.pack_forge.engram_multihead import (
    MultiHeadEngramTable,
    _MASK63,
    _splitmix64_mix,
    _to_i64,
)
from core0_lab.tandem_wsd.bus_v31 import create_arm_f3_tier1_engram

BLOOM_MAGIC = b"C0F3BLM1"
ORDER_NAMES: Tuple[str, ...] = ("bigram", "skip_bigram_1", "skip_bigram_2", "trigram")
BLOOM_SEED_BASES: Tuple[int, ...] = tuple(
    0x41B0_0001 + o_idx * 0x1000_1003 for o_idx in range(4)
)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class Static1BitBloomAdmissionFilter(nn.Module):
    """Frozen 1-bit static Bloom admission filter bit-exact with Arm F3 offline binary.

    Drop-in compatible with ``MultiHeadEngramTable.bloom_filters[order_name]``
    when ``update_bloom=False`` (and safely non-mutating even if ``observe()`` is called).
    """

    def __init__(
        self,
        num_slots: int,
        num_hashes: int,
        seed_base: int,
        bits_u8: Optional[torch.Tensor] = None,
        *,
        threshold: int = 3,
    ) -> None:
        super().__init__()
        if num_slots <= 0 or (num_slots % 8) != 0:
            raise ValueError(f"num_slots must be a positive multiple of 8, got {num_slots}")
        if num_hashes < 1:
            raise ValueError(f"num_hashes must be >= 1, got {num_hashes}")

        self.num_slots = int(num_slots)
        self.num_counters = int(num_slots)
        self.num_hashes = int(num_hashes)
        self.seed_base = int(seed_base)
        self.threshold = int(threshold)
        self._is_pow2 = (self.num_slots & (self.num_slots - 1)) == 0
        self.seeds = tuple(
            _to_i64(self.seed_base + i * 0x9E37_79B9) for i in range(self.num_hashes)
        )
        self.register_buffer(
            "_seeds_tensor",
            torch.tensor(self.seeds, dtype=torch.int64),
            persistent=False,
        )

        expected_bytes = self.num_slots // 8
        if bits_u8 is None:
            buf = torch.zeros(expected_bytes, dtype=torch.uint8)
        else:
            buf = bits_u8.to(dtype=torch.uint8).contiguous().view(-1)
            if buf.numel() != expected_bytes:
                raise ValueError(
                    f"bits_u8 length {buf.numel()} != expected {expected_bytes} "
                    f"(num_slots={self.num_slots})"
                )
        self.register_buffer("packed_bits", buf, persistent=True)

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self._seeds_tensor.dtype != torch.int64:
            # Rebuild from exact 64-bit Python ints so mantissa bits can never be lost
            self._buffers["_seeds_tensor"] = torch.tensor(
                self.seeds, dtype=torch.int64, device=self._seeds_tensor.device
            )
        if self.packed_bits.dtype != torch.uint8:
            self._buffers["packed_bits"] = self.packed_bits.to(dtype=torch.uint8)
        return res

    @torch.no_grad()
    def is_admitted(self, keys: torch.Tensor) -> torch.Tensor:
        """Vectorized 1-bit Bloom membership query matching ``c0_bloom1_query`` bit-for-bit."""
        flat = keys.reshape(-1).to(dtype=torch.int64)
        if flat.numel() == 0:
            return torch.empty(keys.shape, dtype=torch.bool, device=keys.device)

        dev = self.packed_bits.device
        flat_d = flat.to(device=dev)
        seeds_d = self._seeds_tensor.to(device=dev)
        mixed = _splitmix64_mix(flat_d.unsqueeze(0) ^ seeds_d.unsqueeze(1))
        if self._is_pow2:
            pos = mixed & (self.num_slots - 1)
        else:
            pos = (mixed & _MASK63) % self.num_slots

        byte_idx = pos >> 3
        bit_shift = (pos & 7).to(torch.uint8)
        raw_bytes = self.packed_bits[byte_idx]
        hits = ((raw_bytes >> bit_shift) & 1) == 1
        out = hits.all(dim=0).view(keys.shape)
        return out.to(device=keys.device)

    @torch.no_grad()
    def query_counts(self, keys: torch.Tensor) -> torch.Tensor:
        """Return synthetic count ``threshold`` for admitted keys and ``0`` otherwise."""
        return self.is_admitted(keys).to(torch.int32) * self.threshold

    @torch.no_grad()
    def observe(
        self,
        keys: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        record_for_ddp: bool = False,
    ) -> torch.Tensor:
        """Frozen offline Bloom: never mutates counters; returns exact static admission."""
        admitted = self.is_admitted(keys)
        if valid_mask is not None:
            admitted = admitted & valid_mask.to(device=admitted.device, dtype=torch.bool)
        return admitted

    @torch.no_grad()
    def sync_ddp(self, process_group: Optional[object] = None) -> None:
        """No-op for immutable static Bloom."""
        return None


def read_arm_f3_bloom_binary(
    path: str | Path,
) -> Tuple[Dict[str, Any], Dict[str, Static1BitBloomAdmissionFilter]]:
    """Read ``arm_f3_crossdoc_bloom.bin`` (magic ``C0F3BLM1``) into 4 static PyTorch filters."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Arm F3 Bloom binary not found: {p}")

    with open(p, "rb") as f:
        magic = f.read(8)
        if magic != BLOOM_MAGIC:
            raise ValueError(f"Invalid Arm F3 Bloom magic {magic!r} in {p} (expected {BLOOM_MAGIC!r})")
        hdr_raw = f.read(4)
        if len(hdr_raw) != 4:
            raise ValueError(f"Truncated Arm F3 Bloom header length in {p}")
        hdr_len = struct.unpack("<I", hdr_raw)[0]
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated Arm F3 Bloom JSON header in {p}")
        header = json.loads(hdr_bytes.decode("utf-8"))
        if "orders" not in header or not isinstance(header["orders"], dict):
            raise ValueError(f"Malformed Arm F3 Bloom header (missing 'orders') in {p}")

        filters: Dict[str, Static1BitBloomAdmissionFilter] = {}
        min_df = int(header.get("min_df", 3))
        for o_idx, name in enumerate(ORDER_NAMES):
            if name not in header["orders"]:
                raise ValueError(f"Arm F3 Bloom header missing order {name!r} in {p}")
            spec = header["orders"][name]
            n_bytes = int(spec["bytes"])
            num_slots = int(spec["num_slots"])
            num_hashes = int(spec["num_hashes"])
            seed_base = int(spec.get("seed_base", BLOOM_SEED_BASES[o_idx]))
            if n_bytes * 8 != num_slots:
                raise ValueError(
                    f"Order {name!r} byte count mismatch: bytes={n_bytes}, num_slots={num_slots}"
                )
            raw = f.read(n_bytes)
            if len(raw) != n_bytes:
                raise ValueError(
                    f"Truncated Arm F3 Bloom payload for {name!r}: got {len(raw)}/{n_bytes} bytes"
                )
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
            filters[name] = Static1BitBloomAdmissionFilter(
                num_slots=num_slots,
                num_hashes=num_hashes,
                seed_base=seed_base,
                bits_u8=torch.from_numpy(arr),
                threshold=min_df,
            )
    return header, filters


def write_arm_f3_bloom_binary(
    path: str | Path,
    filters: Dict[str, Static1BitBloomAdmissionFilter],
    *,
    min_df: int = 3,
    extra_header: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically & durably serialize 4 ``Static1BitBloomAdmissionFilter`` modules to ``C0F3BLM1``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    orders_spec: Dict[str, Dict[str, Any]] = {}
    cpu_buffers: Dict[str, np.ndarray] = {}
    for o_idx, name in enumerate(ORDER_NAMES):
        if name not in filters:
            raise ValueError(f"Missing order {name!r} when writing Arm F3 Bloom")
        flt = filters[name]
        bits_cpu = flt.packed_bits.detach().cpu().contiguous()
        cpu_buffers[name] = bits_cpu.numpy()
        orders_spec[name] = {
            "order_idx": o_idx,
            "seed_base": int(flt.seed_base),
            "bits_per_slot": 1,
            "num_slots": int(flt.num_slots),
            "num_hashes": int(flt.num_hashes),
            "bytes": int(bits_cpu.numel()),
        }

    # Apply extra_header FIRST so structural keys can never be clobbered!
    header: Dict[str, Any] = dict(extra_header) if extra_header else {}
    header.update(
        {
            "schema_version": "1.0.0",
            "format": "core0_arm_f3_static_1bit_bloom",
            "min_df": int(min_df),
            "bits_per_slot": 1,
            "orders": orders_spec,
        }
    )
    hdr_bytes = json.dumps(header, sort_keys=True).encode("utf-8")

    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        with open(tmp, "wb") as f:
            f.write(BLOOM_MAGIC)
            f.write(struct.pack("<I", len(hdr_bytes)))
            f.write(hdr_bytes)
            for name in ORDER_NAMES:
                f.write(cpu_buffers[name].tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        dir_fd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return dest


def load_canonical_lut(
    lut_path: Optional[str | Path],
    vocab_size: int = 65_536,
) -> torch.Tensor:
    """Load ``code_safe_canonical_lut.bin`` (uint32[vocab_size]) or identity LUT if None."""
    if lut_path is None:
        return torch.arange(vocab_size, dtype=torch.int64).to(torch.uint32)
    p = Path(lut_path)
    if not p.is_file():
        raise FileNotFoundError(f"Canonical LUT not found: {p}")
    arr = np.fromfile(p, dtype="<u4")
    if arr.size < vocab_size:
        raise ValueError(f"Canonical LUT {p} has {arr.size} entries < vocab_size {vocab_size}")
    if arr.size > vocab_size:
        arr = np.minimum(arr[:vocab_size], vocab_size - 1)
    return torch.from_numpy(arr.astype(np.int64)).to(torch.uint32)


def union_arm_f3_bloom_binaries(
    bloom_paths: Sequence[str | Path],
    *,
    out_path: Optional[str | Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Static1BitBloomAdmissionFilter]]:
    """Compute exact bitwise OR union ``Bloom_v1 | Bloom_v2 | ...`` across compatible Arm F3 Blooms.

    Enforces identical per-order ``num_slots``, ``num_hashes``, ``seed_base``, and
    ``canonical_lut_sha256`` (when present) so Phase-1 learned S3-1B rows stay 100%
    intact while unlocking Phase-2 multilingual + Bus/REPL n-grams (Carbon Audit 17 §2).
    """
    paths = [Path(p) for p in bloom_paths]
    if not paths:
        raise ValueError("union_arm_f3_bloom_binaries requires at least one Bloom path")

    base_header, filters = read_arm_f3_bloom_binary(paths[0])
    base_lut_sha = base_header.get("canonical_lut_sha256")
    min_df = int(base_header.get("min_df", 3))
    sources = [str(paths[0])]

    for extra_p in paths[1:]:
        hdr_i, flt_i = read_arm_f3_bloom_binary(extra_p)
        lut_i = hdr_i.get("canonical_lut_sha256")
        if base_lut_sha and lut_i and str(base_lut_sha).lower() != str(lut_i).lower():
            raise ValueError(
                f"Cannot union Arm F3 Blooms with mismatched canonical_lut_sha256: "
                f"{paths[0]} ({str(base_lut_sha)[:16]}...) vs {extra_p} ({str(lut_i)[:16]}...)"
            )
        if not base_lut_sha and lut_i:
            base_lut_sha = lut_i
        for name in ORDER_NAMES:
            f0 = filters[name]
            fi = flt_i[name]
            if (
                f0.num_slots != fi.num_slots
                or f0.num_hashes != fi.num_hashes
                or f0.seed_base != fi.seed_base
            ):
                raise ValueError(
                    f"Incompatible Arm F3 Bloom geometry on order {name!r} for {extra_p}: "
                    f"base=(slots={f0.num_slots}, h={f0.num_hashes}, seed={f0.seed_base}) vs "
                    f"extra=(slots={fi.num_slots}, h={fi.num_hashes}, seed={fi.seed_base})"
                )
            f0.packed_bits.bitwise_or_(fi.packed_bits)
        sources.append(str(extra_p))

    union_header: Dict[str, Any] = dict(base_header)
    union_header["union_sources"] = sources
    union_header["is_union"] = len(sources) > 1
    if base_lut_sha:
        union_header["canonical_lut_sha256"] = base_lut_sha

    if out_path is not None:
        write_arm_f3_bloom_binary(
            out_path,
            filters,
            min_df=min_df,
            extra_header={
                k: v
                for k, v in union_header.items()
                if k not in ("orders", "schema_version", "format", "min_df", "bits_per_slot")
            },
        )
    return union_header, filters


def build_arm_f3_tier1_engram_from_bloom(
    *,
    vocab_size: int = 65_536,
    rows_per_head: int = 524_288,
    canon_lut: Optional[torch.Tensor] = None,
    canon_lut_path: Optional[str | Path] = None,
    bloom_bin_path: Optional[str | Path] = None,
    bloom_union_paths: Optional[Sequence[str | Path]] = None,
    bloom_specs: Optional[Dict[str, Dict[str, int]]] = None,
    fallback_bloom_counters: int = 1 << 20,
    fallback_bloom_hashes: int = 3,
    damped_rms_c: float = 1.0,
) -> Tuple[MultiHeadEngramTable, Dict[str, Any]]:
    """Build locked Arm F3 Tier-1 Engram (`4x8d`) wired to offline cross-doc df>=3 Bloom.

    Supports loading either a single ``bloom_bin_path`` OR a ``Bloom_v1 | Bloom_v2``
    bitwise OR union via ``bloom_union_paths`` (or combining both).
    When ``bloom_bin_path`` embeds ``canonical_lut_sha256`` and ``vocab_size == 65_536``,
    verifies exact SHA-256 parity against ``canon_lut_path`` so a missing or mismatched
    LUT can never silently corrupt SplitMix64 n-gram keys.
    """
    all_bloom_paths: List[Path] = []
    if bloom_bin_path is not None:
        all_bloom_paths.append(Path(bloom_bin_path))
    if bloom_union_paths:
        for bp in bloom_union_paths:
            if bp is not None:
                p_obj = Path(bp)
                if p_obj not in all_bloom_paths:
                    all_bloom_paths.append(p_obj)

    if all_bloom_paths:
        if len(all_bloom_paths) == 1:
            header, filters = read_arm_f3_bloom_binary(all_bloom_paths[0])
            mode_label = "static_1bit_offline"
        else:
            header, filters = union_arm_f3_bloom_binaries(all_bloom_paths)
            mode_label = "static_1bit_offline_union"
        expected_lut_sha = header.get("canonical_lut_sha256")
        if expected_lut_sha and vocab_size == 65_536:
            if canon_lut_path is None:
                raise ValueError(
                    f"Arm F3 Bloom {all_bloom_paths[0]} requires canonical LUT sha256={expected_lut_sha[:16]}..., "
                    "but no --canon-lut file was provided!"
                )
            actual_lut_sha = _sha256_file(Path(canon_lut_path))
            if actual_lut_sha.lower() != str(expected_lut_sha).lower():
                raise ValueError(
                    f"Canonical LUT SHA-256 mismatch for Arm F3 Bloom {all_bloom_paths[0]}: "
                    f"expected {expected_lut_sha[:16]}..., got {actual_lut_sha[:16]}..."
                )

        table = create_arm_f3_tier1_engram(
            vocab_size=vocab_size,
            rows_per_head=rows_per_head,
            bloom_counters=4,
            bloom_hashes=1,
            bloom_threshold=3,
            canon_lut=canon_lut,
            damped_rms_c=damped_rms_c,
        )
        specs_out: Dict[str, Dict[str, int]] = {}
        for name in ORDER_NAMES:
            table.bloom_filters[name] = filters[name]
            specs_out[name] = {
                "num_slots": filters[name].num_slots,
                "num_hashes": filters[name].num_hashes,
                "seed_base": filters[name].seed_base,
                "threshold": filters[name].threshold,
            }
        info = {
            "bloom_mode": mode_label,
            "bloom_bin_path": str(all_bloom_paths[0]),
            "bloom_union_paths": [str(p) for p in all_bloom_paths],
            "bloom_specs": specs_out,
            "bloom_header_min_df": int(header.get("min_df", 3)),
            "canonical_lut_sha256": expected_lut_sha,
        }
        return table, info

    if bloom_specs is not None:
        table = create_arm_f3_tier1_engram(
            vocab_size=vocab_size,
            rows_per_head=rows_per_head,
            bloom_counters=4,
            bloom_hashes=1,
            bloom_threshold=3,
            canon_lut=canon_lut,
            damped_rms_c=damped_rms_c,
        )
        for o_idx, name in enumerate(ORDER_NAMES):
            sp = bloom_specs[name]
            table.bloom_filters[name] = Static1BitBloomAdmissionFilter(
                num_slots=int(sp["num_slots"]),
                num_hashes=int(sp["num_hashes"]),
                seed_base=int(sp.get("seed_base", BLOOM_SEED_BASES[o_idx])),
                bits_u8=None,
                threshold=int(sp.get("threshold", 3)),
            )
        info = {
            "bloom_mode": "static_1bit_from_specs",
            "bloom_bin_path": None,
            "bloom_specs": bloom_specs,
        }
        return table, info

    # Fallback: all-1s tiny 1-bit static Bloom for lightweight synthetic tests without .bin
    table = create_arm_f3_tier1_engram(
        vocab_size=vocab_size,
        rows_per_head=rows_per_head,
        bloom_counters=4,
        bloom_hashes=1,
        bloom_threshold=3,
        canon_lut=canon_lut,
        damped_rms_c=damped_rms_c,
    )
    slots = max(64, int(fallback_bloom_counters))
    if slots % 8 != 0:
        slots = ((slots + 7) // 8) * 8
    specs_fb: Dict[str, Dict[str, int]] = {}
    for o_idx, name in enumerate(ORDER_NAMES):
        ones = torch.full((slots // 8,), 0xFF, dtype=torch.uint8)
        table.bloom_filters[name] = Static1BitBloomAdmissionFilter(
            num_slots=slots,
            num_hashes=int(fallback_bloom_hashes),
            seed_base=BLOOM_SEED_BASES[o_idx],
            bits_u8=ones,
            threshold=3,
        )
        specs_fb[name] = {
            "num_slots": slots,
            "num_hashes": int(fallback_bloom_hashes),
            "seed_base": BLOOM_SEED_BASES[o_idx],
            "threshold": 3,
        }
    info = {
        "bloom_mode": "static_1bit_all_admit_fallback",
        "bloom_bin_path": None,
        "bloom_specs": specs_fb,
    }
    return table, info
