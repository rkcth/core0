# SPDX-License-Identifier: Apache-2.0
"""Portable Core0-500M-5B-PilotBase Cooled Fork & 4x RTX 3090 Exporter.

Implements Carbon Audit 17 §4 Step 6 & Deliverable 4:
  1. Optional quick ~200M-token (~1,500-step) cosine-cooled + ABI-token-reset +
     <eod>-masked fork from the 5.0B checkpoint (never mutates the source 5.0B dir!).
  2. Merges 2-rank head-parallel S3-1B Engram shards (or canonical M3 checkpoint)
     into a portable single checkpoint directory ``core0_500m_5b_frozen/`` containing:
       - ``trunk_bf16.safetensors`` (unfused BF16 Core0 Bus ABI v1 trunk weights)
       - ``s3_1b_engram.pt`` (merged canonical S3-1B Tier-1 Engram + static 1-bit Bloom)
       - ``trainer_state.pt`` + ``metadata.json`` (100% plug-and-play with
         ``train_sidecar_pack.py --trunk-checkpoint`` on 4x RTX 3090 / 4-rank gloo!)
       - ``config.json`` (full TrunkConfig, EngramConfig, ABI-pilot-v0 provenance)
       - ``manifest_sha256.json`` (exact byte sizes & SHA-256 digests of every artifact)
  3. Packages the matched 1B ``neg_anchor_1b/`` shard subset + ``dev_locked_eval/``
     bundle ready for ``huggingface.co/rkcth/Core0-500M-dev`` (dry-run local staging;
     never uploads automatically).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.m3_train.diag_5b_carbon_gates import (
    _eval_nll_on_dev_locked,
    load_core0_checkpoint_universal,
)
from core0_lab.m3_train.gate_r_loop_ab import _seed_fork_checkpoint_dir
from core0_lab.m3_train.morning_eval_m3 import DEFAULT_CKPT_ROOT, DEFAULT_SHARD_DIR, _atomic_write_json
from core0_lab.m3_train.run_core0_500m_m3 import (
    PROTECTED_ACTIVE_CONTROL_IDS,
    parse_args as m3_parse_args,
    reset_unused_abi_tokens_in_trunk_and_optimizer,
    run_m3_training,
)
from core0_lab.m3_train.shard_loader import DevLockedLoader, PRIMARY_PILLARS
from core0_lab.m3_train.snapshot_manager import save_snapshot as archive_immutable_snapshot
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk
from core0_lab.rdna4_speedup.phase0_lossless import FusedQKVGateUpAdapter
from core0_lab.tandem_wsd.wsd_trainer import _snapshot_engram_state, save_atomic_checkpoint


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _copy_or_link(src: Path, dst: Path, copy_mode: str = "copy") -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if copy_mode == "hardlink":
        os.link(src, dst)
        return "hardlink"
    if copy_mode == "auto":
        try:
            if src.stat().st_dev == dst.parent.stat().st_dev:
                os.link(src, dst)
                return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


# ---------------------------------------------------------------------------
# 1. Optional Cosine-Cooled + ABI-Reset + <eod>-Masked Fork (~200M tok)
# ---------------------------------------------------------------------------


def run_pilot_cooldown_fork(
    *,
    source_ckpt_dir: Path,
    shard_dir: Path,
    fork_dir: Path,
    preset: str = "core0_500m",
    cooldown_steps: int = 1500,
    grad_accum_steps: int = 8,
    micro_batch_size: Optional[int] = None,
    seq_len: Optional[int] = None,
    engram_rows_per_head: Optional[int] = None,
    use_muon: bool = True,
    muon_lr: float = 0.002,
    muon_weight_decay: float = 0.025,
    engram_dropout: float = 0.10,
    cosine_min_lr_ratio: float = 0.05,
    force_cpu: bool = False,
    seed: int = 2026,
) -> Tuple[Path, Dict[str, Any]]:
    """Run a non-destructive cosine-cooled + ABI-token-reset + <eod>-masked fork from 5.0B."""
    fork_dir = Path(fork_dir)
    _seed_fork_checkpoint_dir(source_ckpt_dir, fork_dir)
    _, _, src_info = load_core0_checkpoint_universal(source_ckpt_dir, device=torch.device("cpu"))
    base_step = int(src_info["step"])

    cli: List[str] = [
        "--preset", preset,
        "--shard-dir", str(shard_dir),
        "--checkpoint-dir", str(fork_dir),
        "--phase0-fast",
        "--no-compile",
        "--grad-accum-steps", str(int(grad_accum_steps)),
        "--muon-weight-decay", str(float(muon_weight_decay)),
        "--no-decay-embed-norms",
        "--reset-unused-abi-tokens",
        "--engram-dropout", str(float(engram_dropout)),
        "--eod-doc-masking",
        "--mask-lat-slot-engram",
        "--cosine-cooldown-steps", str(int(cooldown_steps)),
        "--cosine-min-lr-ratio", str(float(cosine_min_lr_ratio)),
        "--max-steps", str(base_step + int(cooldown_steps)),
        "--phase2-start-tokens", str(10**12),
        "--save-every-minutes", "0",
        "--log-every", "10",
        "--seed", str(int(seed)),
    ]
    if use_muon:
        cli.extend(["--muon", "--muon-lr", str(float(muon_lr))])
    if micro_batch_size is not None:
        cli.extend(["--micro-batch-size", str(int(micro_batch_size))])
    if seq_len is not None:
        cli.extend(["--seq-len", str(int(seq_len))])
    if engram_rows_per_head is not None:
        cli.extend(["--engram-rows-per-head", str(int(engram_rows_per_head))])
    if force_cpu:
        cli.append("--force-cpu")

    res = run_m3_training(m3_parse_args(cli))
    return fork_dir / "latest", res


# ---------------------------------------------------------------------------
# 2. Portable Single-Checkpoint Exporter (core0_500m_5b_frozen/)
# ---------------------------------------------------------------------------


def _checkpoint_primary_file(ckpt_dir: Path) -> Path:
    p = Path(ckpt_dir)
    if p.is_file():
        return p
    cand = p / "trainer_state.pt"
    if cand.is_file():
        return cand
    cand_st = p / "trunk_bf16.safetensors"
    if cand_st.is_file():
        return cand_st
    raise FileNotFoundError(f"No primary checkpoint file found in {ckpt_dir}")


def _evaluate_matched_dev_locked_receipt(
    ckpt_dir: Path,
    shard_dir: Path,
    *,
    label: str,
    device: torch.device,
    seq_len: int = 1024,
    batch_size: int = 4,
    max_tokens_per_pillar: int = 65_536,
    eod_doc_masking: bool = True,
    num_loops: int = 2,
) -> Dict[str, Any]:
    """Score a checkpoint on ``dev_locked`` using strictly locked scoring conventions."""
    trunk, tier1_engram, ck_info = load_core0_checkpoint_universal(ckpt_dir, device=device)
    dev_loader = DevLockedLoader(shard_dir, vocab_size=trunk.config.vocab_size)
    metrics = _eval_nll_on_dev_locked(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        num_loops=num_loops,
        zero_engram=False,
        use_committed_kv=False,
        eod_doc_masking=eod_doc_masking,
        use_amp_bf16=(device.type == "cuda"),
    )
    del trunk, tier1_engram
    return {
        "schema_version": "core0_matched_dev_locked_receipt_v1",
        "label": str(label),
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": ck_info,
        "scoring_convention": {
            "seq_len": int(seq_len),
            "batch_size": int(batch_size),
            "max_tokens_per_pillar": int(max_tokens_per_pillar),
            "num_loops": int(num_loops),
            "eod_doc_masking": bool(eod_doc_masking),
            "weighting": "exact_token_weighted",
        },
        "metrics": metrics,
    }


def export_portable_frozen_checkpoint(
    *,
    source_ckpt_dir: Path,
    export_dir: Path,
    raw_source_ckpt_dir: Optional[Path] = None,
    shard_dir: Optional[Path] = None,
    reset_abi_if_collapsed: bool = True,
    abi_allowlist_ids: Optional[List[int]] = None,
    tag: str = "Core0-500M-5B-PilotBase",
    abi_tag: str = "ABI-pilot-v0",
    cooldown_summary: Optional[Dict[str, Any]] = None,
    cooldown_target_tokens: int = 200_000_000,
    eval_device_str: str = "auto",
    eval_seq_len: int = 1024,
    eval_batch_size: int = 4,
    max_eval_tokens_per_pillar: int = 65_536,
    eod_doc_masking: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Export canonical unfused BF16 trunk + merged S3-1B Engram + matched receipts + provenance manifest.

    Strictly preserves the original raw 5.0B snapshot untouched (verified via pre/post SHA-256),
    emits matched ``dev_locked`` evaluation receipts for BOTH raw 5.0B and exported PilotBase
    under identical scoring conventions, and records exact cooldown tokens, reset ABI IDs,
    Bloom revision, and boundary masking contract in ``provenance_manifest.json``.
    """
    from safetensors.torch import save_file as st_save_file

    raw_ref_dir = Path(raw_source_ckpt_dir) if raw_source_ckpt_dir is not None else Path(source_ckpt_dir)
    raw_primary = _checkpoint_primary_file(raw_ref_dir)
    raw_sha_before = _sha256_file(raw_primary)
    raw_bytes_before = int(raw_primary.stat().st_size)
    _, _, raw_info = load_core0_checkpoint_universal(raw_ref_dir, device=torch.device("cpu"))

    trunk, tier1_engram, src_info = load_core0_checkpoint_universal(
        source_ckpt_dir, device=torch.device("cpu")
    )

    # Ensure unfused canonical Bus ABI v1 keys
    raw_sd = {k: v.detach().cpu() for k, v in trunk.state_dict().items()}
    if any(k.endswith(".attn.w_qkv.weight") or k.endswith(".mlp.w_gate_up.weight") for k in raw_sd):
        raw_sd = FusedQKVGateUpAdapter.unfuse_state_dict(raw_sd, config=trunk.config)
        trunk.load_phase1_state_dict(raw_sd, allow_phase2_missing=True)

    abi_receipt: Optional[Dict[str, Any]] = None
    if reset_abi_if_collapsed:
        abi_receipt = reset_unused_abi_tokens_in_trunk_and_optimizer(
            trunk,
            optimizer=None,
            seed=seed,
            allowlist_ids=abi_allowlist_ids,
        )

    # Build canonical BF16 trunk state dict (preserve RoPE/buffers/norms cleanly)
    bf16_sd: Dict[str, torch.Tensor] = {}
    for k, v in trunk.state_dict().items():
        t = v.detach().cpu().contiguous()
        if t.is_floating_point():
            t = t.to(torch.bfloat16)
        bf16_sd[k] = t

    bloom_specs: Dict[str, Dict[str, int]] = {}
    engram_snap: Optional[Dict[str, Any]] = None
    tier1_cfg_dict: Optional[Dict[str, Any]] = None
    if tier1_engram is not None:
        engram_snap = _snapshot_engram_state(tier1_engram)
        tier1_cfg_dict = asdict(tier1_engram.config)
        for o_name, flt in tier1_engram.bloom_filters.items():
            bloom_specs[o_name] = {
                "num_slots": int(getattr(flt, "num_slots", getattr(flt, "num_counters", 0))),
                "num_hashes": int(flt.num_hashes),
                "seed_base": int(getattr(flt, "seed_base", 0)),
                "threshold": int(getattr(flt, "threshold", 3)),
            }

    # Read Bloom revision metadata from source checkpoint if available
    src_meta_path = (Path(source_ckpt_dir).parent if Path(source_ckpt_dir).is_file() else Path(source_ckpt_dir)) / "metadata.json"
    src_meta = json.loads(src_meta_path.read_text(encoding="utf-8")) if src_meta_path.is_file() else {}
    src_bloom_info = src_meta.get("bloom_info") or {}

    export_dir = Path(export_dir)
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = export_dir.parent / f".{export_dir.name}.staging.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)

    try:
        # 1. trunk_bf16.safetensors
        st_path = staging / "trunk_bf16.safetensors"
        st_save_file(
            bf16_sd,
            str(st_path),
            metadata={
                "format": "core0_frozen_trunk_bf16_v1",
                "license": "Apache-2.0",
                "tag": str(tag),
                "abi_tag": str(abi_tag),
                "step": str(src_info["step"]),
                "total_tokens": str(src_info["total_tokens"]),
            },
        )

        # 2. s3_1b_engram.pt (standalone merged S3-1B snapshot)
        if engram_snap is not None:
            save_atomic_checkpoint(staging / "s3_1b_engram.pt", engram_snap)

        # 3. Portable trainer_state.pt (100% compatible with train_sidecar_pack.py & morning_eval_m3.py!)
        bloom_info_export = {
            "bloom_mode": src_bloom_info.get("bloom_mode", "static_1bit_merged_portable"),
            "bloom_bin_path": src_bloom_info.get("bloom_bin_path"),
            "bloom_union_paths": src_bloom_info.get("bloom_union_paths"),
            "canonical_lut_sha256": src_bloom_info.get("canonical_lut_sha256"),
            "bloom_specs": bloom_specs,
        }
        m3_meta = {
            "schema_version": "1.0.0",
            "tag": str(tag),
            "abi_tag": str(abi_tag),
            "phase_mode": "frozen_pilot_base",
            "trunk_config": asdict(trunk.config),
            "tier1_engram_config": tier1_cfg_dict,
            "bloom_info": bloom_info_export,
            "abi_reset_receipt": abi_receipt,
            "cooldown_summary": cooldown_summary,
        }
        portable_payload: Dict[str, Any] = {
            "schema_version": "core0_portable_frozen_v1",
            "global_step": int(src_info["step"]),
            "total_tokens": int(src_info["total_tokens"]),
            "world_size": 1,
            "trunk_state_dict": bf16_sd,
            "tier1_engram": engram_snap,
            "m3_meta": m3_meta,
        }
        state_path = staging / "trainer_state.pt"
        save_atomic_checkpoint(state_path, portable_payload)

        # 4. config.json + metadata.json
        config_doc: Dict[str, Any] = {
            "schema_version": "core0_frozen_export_v1",
            "license": "Apache-2.0",
            "tag": str(tag),
            "abi_tag": str(abi_tag),
            "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_checkpoint": src_info["source"],
            "raw_5b_source": str(raw_ref_dir),
            "step": int(src_info["step"]),
            "total_tokens": int(src_info["total_tokens"]),
            "trunk_dtype": "bfloat16",
            "tied_embed_lm_head": True,
            "trunk_params": int(trunk.parameter_count()),
            "trunk_config": asdict(trunk.config),
            "tier1_engram_config": tier1_cfg_dict,
            "bloom_info": bloom_info_export,
            "abi_reset_receipt": abi_receipt,
            "cooldown_summary": cooldown_summary,
        }
        _atomic_write_json(staging / "config.json", config_doc)

        meta_doc = {
            "schema_version": "1.0.0",
            "tag": str(tag),
            "abi_tag": str(abi_tag),
            "step": int(src_info["step"]),
            "total_tokens": int(src_info["total_tokens"]),
            "phase_mode": "frozen_pilot_base",
            "world_size": 1,
            "trunk_config": asdict(trunk.config),
            "tier1_engram_config": tier1_cfg_dict,
            "bloom_info": bloom_info_export,
            "trainer_state_file": "trainer_state.pt",
            "trainer_state_bytes": int(state_path.stat().st_size),
            "trainer_state_sha256": _sha256_file(state_path),
        }
        _atomic_write_json(staging / "metadata.json", meta_doc)

        # 5. Matched dev_locked evaluation receipts for BOTH raw 5.0B and exported PilotBase
        raw_eval_receipt: Optional[Dict[str, Any]] = None
        pilot_eval_receipt: Optional[Dict[str, Any]] = None
        eval_delta: Optional[Dict[str, Any]] = None
        if shard_dir is not None and (Path(shard_dir) / "dev_locked").is_dir():
            ev_dev = torch.device(
                "cuda"
                if (eval_device_str == "auto" and torch.cuda.is_available())
                else ("cpu" if eval_device_str == "auto" else eval_device_str)
            )
            raw_eval_receipt = _evaluate_matched_dev_locked_receipt(
                raw_ref_dir,
                Path(shard_dir),
                label="raw_5b_source",
                device=ev_dev,
                seq_len=eval_seq_len,
                batch_size=eval_batch_size,
                max_tokens_per_pillar=max_eval_tokens_per_pillar,
                eod_doc_masking=eod_doc_masking,
            )
            pilot_eval_receipt = _evaluate_matched_dev_locked_receipt(
                staging,
                Path(shard_dir),
                label=tag,
                device=ev_dev,
                seq_len=eval_seq_len,
                batch_size=eval_batch_size,
                max_tokens_per_pillar=max_eval_tokens_per_pillar,
                eod_doc_masking=eod_doc_masking,
            )
            _atomic_write_json(staging / "raw_5b_dev_locked_receipt.json", raw_eval_receipt)
            _atomic_write_json(staging / "pilot_base_dev_locked_receipt.json", pilot_eval_receipt)
            r_nll = raw_eval_receipt["metrics"]["overall_nll"]
            p_nll = pilot_eval_receipt["metrics"]["overall_nll"]
            r_ppl = raw_eval_receipt["metrics"]["overall_ppl"]
            p_ppl = pilot_eval_receipt["metrics"]["overall_ppl"]
            eval_delta = {
                "raw_5b_overall_nll": r_nll,
                "pilot_base_overall_nll": p_nll,
                "delta_overall_nll": round(float(p_nll - r_nll), 6) if (r_nll is not None and p_nll is not None) else None,
                "raw_5b_overall_ppl": r_ppl,
                "pilot_base_overall_ppl": p_ppl,
                "delta_overall_ppl": round(float(p_ppl - r_ppl), 4) if (r_ppl is not None and p_ppl is not None) else None,
            }

        # 6. Verify strict immutability of raw 5.0B source snapshot (pre == post SHA-256!)
        raw_sha_after = _sha256_file(raw_primary)
        if raw_sha_after != raw_sha_before:
            raise RuntimeError(
                f"IMMUTABILITY VIOLATION: raw 5.0B source {raw_primary} changed during export "
                f"({raw_sha_before[:16]}... -> {raw_sha_after[:16]}...)!"
            )

        cooldown_tokens_actual = max(0, int(src_info["total_tokens"]) - int(raw_info["total_tokens"]))
        provenance_doc: Dict[str, Any] = {
            "schema_version": "core0_5b_pilot_provenance_v1",
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tag": str(tag),
            "abi_tag": str(abi_tag),
            "raw_5b_snapshot": {
                "source_dir": str(raw_ref_dir),
                "primary_file": str(raw_primary),
                "step": int(raw_info["step"]),
                "total_tokens": int(raw_info["total_tokens"]),
                "bytes": raw_bytes_before,
                "sha256_before": raw_sha_before,
                "sha256_after": raw_sha_after,
                "immutable_verified": True,
            },
            "cooldown_fork": {
                "ran_cooldown": bool(cooldown_summary is not None),
                "target_cooldown_tokens": int(cooldown_target_tokens),
                "actual_cooldown_tokens": int(cooldown_tokens_actual),
                "final_step": int(src_info["step"]),
                "final_total_tokens": int(src_info["total_tokens"]),
                "summary": cooldown_summary,
            },
            "abi_token_reset": {
                "tied_embed_lm_head": True,
                "reset_abi_token_ids": (abi_receipt or {}).get("reset_token_ids", []),
                "num_reset": int((abi_receipt or {}).get("num_reset", 0)),
                "protected_active_token_ids": sorted(PROTECTED_ACTIVE_CONTROL_IDS),
                "protected_skipped_ids": (abi_receipt or {}).get("protected_skipped_ids", []),
            },
            "bloom_revision": bloom_info_export,
            "boundary_masking_contract": {
                "eod_doc_masking": bool(eod_doc_masking),
                "eod_token_id": int(trunk.config.eod_token_id),
                "engram_eod_ngram_reset": bool(eod_doc_masking),
                "lat_slot_token_id": int(trunk.config.lat_slot_token_id),
                "lat_slot_engram_hard_zero": True,
                "lat_slot_cast_centering_excluded": True,
                "tied_embed_lm_head": True,
            },
            "matched_dev_locked_comparison": eval_delta,
        }
        _atomic_write_json(staging / "provenance_manifest.json", provenance_doc)

        # 7. manifest_sha256.json covering every file in core0_500m_5b_frozen/
        files_manifest: Dict[str, Dict[str, Any]] = {}
        total_bytes = 0
        for fpath in sorted(staging.iterdir()):
            if not fpath.is_file() or fpath.name == "manifest_sha256.json":
                continue
            sz = int(fpath.stat().st_size)
            total_bytes += sz
            files_manifest[fpath.name] = {
                "bytes": sz,
                "sha256": _sha256_file(fpath),
            }
        manifest_doc = {
            "schema_version": "core0_manifest_sha256_v1",
            "tag": str(tag),
            "abi_tag": str(abi_tag),
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_bytes": total_bytes,
            "num_files": len(files_manifest),
            "files": files_manifest,
        }
        _atomic_write_json(staging / "manifest_sha256.json", manifest_doc)

        old_dir: Optional[Path] = None
        if export_dir.exists():
            old_dir = export_dir.parent / f".{export_dir.name}.old.{os.getpid()}"
            os.replace(export_dir, old_dir)
        os.replace(staging, export_dir)
        if old_dir is not None and old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)

        return {
            "export_dir": str(export_dir),
            "config": config_doc,
            "provenance": provenance_doc,
            "raw_eval_receipt": raw_eval_receipt,
            "pilot_eval_receipt": pilot_eval_receipt,
            "manifest": manifest_doc,
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# 3. Matched 1B Neg-Anchor Subset + dev_locked_eval HF Bundle Packager
# ---------------------------------------------------------------------------


def package_hf_pilot_bundle(
    *,
    shard_dir: Path,
    bundle_root: Path,
    frozen_ckpt_dir: Path,
    neg_anchor_max_tokens: int = 1_000_000_000,
    copy_mode: str = "auto",
    hf_repo_hint: str = "rkcth/Core0-500M-dev",
) -> Dict[str, Any]:
    """Package matched 1B ``neg_anchor_1b/`` + ``dev_locked_eval/`` alongside ``core0_500m_5b_frozen/``."""
    shard_dir = Path(shard_dir)
    bundle_root = Path(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)

    # 3a. Neg-Anchor 1B subset (prioritizing universal_core, then balanced pillars if needed)
    neg_dir = bundle_root / "neg_anchor_1b"
    if neg_dir.exists():
        shutil.rmtree(neg_dir)
    neg_dir.mkdir(parents=True, exist_ok=True)

    selected_shards: List[Dict[str, Any]] = []
    collected_tokens = 0
    pillar_order = ("universal_core",) + tuple(p for p in PRIMARY_PILLARS if p != "universal_core")

    for pillar in pillar_order:
        if collected_tokens >= neg_anchor_max_tokens:
            break
        p_dir = shard_dir / "train" / pillar
        if not p_dir.is_dir():
            continue
        for tok_p in sorted(p_dir.glob("shard_*.u16")):
            if collected_tokens >= neg_anchor_max_tokens:
                break
            n_tok = int(tok_p.stat().st_size // 2)
            if n_tok <= 0:
                continue
            dst_name = f"{pillar}_{tok_p.name}"
            dst_tok = neg_dir / dst_name
            used_mode = _copy_or_link(tok_p, dst_tok, copy_mode=copy_mode)
            off_p = tok_p.with_suffix(".doc_offsets.u64")
            dst_off_rel: Optional[str] = None
            if off_p.is_file():
                dst_off = neg_dir / f"{pillar}_{off_p.name}"
                _copy_or_link(off_p, dst_off, copy_mode=copy_mode)
                dst_off_rel = dst_off.name
            collected_tokens += n_tok
            selected_shards.append(
                {
                    "pillar": pillar,
                    "file": dst_tok.name,
                    "doc_offsets_file": dst_off_rel,
                    "tokens": n_tok,
                    "bytes": int(dst_tok.stat().st_size),
                    "sha256": _sha256_file(dst_tok),
                    "copy_mode": used_mode,
                }
            )

    neg_manifest = {
        "schema_version": "core0_neg_anchor_subset_v1",
        "target_max_tokens": int(neg_anchor_max_tokens),
        "actual_tokens": int(collected_tokens),
        "num_shards": len(selected_shards),
        "shards": selected_shards,
    }
    _atomic_write_json(neg_dir / "neg_anchor_manifest.json", neg_manifest)

    # 3b. dev_locked_eval/ bundle
    src_dev = shard_dir / "dev_locked"
    dst_dev = bundle_root / "dev_locked_eval"
    if dst_dev.exists():
        shutil.rmtree(dst_dev)
    dst_dev.mkdir(parents=True, exist_ok=True)
    dev_files: List[Dict[str, Any]] = []
    if src_dev.is_dir():
        for fp in sorted(src_dev.iterdir()):
            if not fp.is_file() or fp.is_symlink() or ".tmp" in fp.name:
                continue
            dst_fp = dst_dev / fp.name
            _copy_or_link(fp, dst_fp, copy_mode=copy_mode)
            dev_files.append(
                {
                    "file": fp.name,
                    "bytes": int(dst_fp.stat().st_size),
                    "sha256": _sha256_file(dst_fp),
                }
            )

    # 3c. Clean Apache-2.0 README.md (strictly open-source, zero private commercial references)
    readme_text = (
        f"# Core0-500M-5B-PilotBase (`ABI-pilot-v0`)\n\n"
        f"- **License:** `Apache-2.0`\n"
        f"- **Target HF Repo:** `https://huggingface.co/{hf_repo_hint}`\n"
        f"- **Scope:** Cosine-cooled `5.0B`-token Phase-1 snapshot with Bus ABI tokens reset and `<eod>` masking active, "
        f"strictly for `4x RTX 3090` / `2x R9700` Sidecar Pack-Forge harness & Tandem mechanics validation (`ABI-pilot-v0`).\n"
        f"- **Important:** Shippable `v1.0` community sidecars target the post-`20B` frozen `Core0 Bus ABI v1` trunk.\n\n"
        f"## Included Directories\n\n"
        f"1. `core0_500m_5b_frozen/` — Canonical unfused BF16 trunk (`trunk_bf16.safetensors`), merged `S3-1B` Tier-1 Engram "
        f"(`s3_1b_engram.pt`), portable `trainer_state.pt`, `config.json`, and `manifest_sha256.json`.\n"
        f"2. `neg_anchor_1b/` — Matched `{collected_tokens:,}`-token `Core0-Neg-Anchor` replay shard subset.\n"
        f"3. `dev_locked_eval/` — Locked 4-pillar + rare-entity + `<c>`-masked validation suite.\n"
    )
    (bundle_root / "README.md").write_text(readme_text, encoding="utf-8")

    # 3d. Top-level bundle_sha256.json
    all_entries: Dict[str, Dict[str, Any]] = {}
    for fp in sorted(bundle_root.rglob("*")):
        if not fp.is_file() or fp.name == "bundle_sha256.json":
            continue
        rel = fp.relative_to(bundle_root).as_posix()
        all_entries[rel] = {
            "bytes": int(fp.stat().st_size),
            "sha256": _sha256_file(fp),
        }
    bundle_manifest = {
        "schema_version": "core0_hf_pilot_bundle_v1",
        "hf_repo_hint": hf_repo_hint,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_ckpt_dir": str(frozen_ckpt_dir),
        "neg_anchor_tokens": int(collected_tokens),
        "dev_locked_file_count": len(dev_files),
        "total_files": len(all_entries),
        "total_bytes": int(sum(v["bytes"] for v in all_entries.values())),
        "files": all_entries,
    }
    _atomic_write_json(bundle_root / "bundle_sha256.json", bundle_manifest)
    return bundle_manifest


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Portable Core0-500M-5B-PilotBase Cooled Fork & 4x RTX 3090 Exporter."
    )
    p.add_argument("--source-ckpt", type=Path, default=DEFAULT_CKPT_ROOT / "latest")
    p.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_CKPT_ROOT / "pilot_base_5b_export")
    p.add_argument("--preset", choices=("core0_500m", "tiny_cpu_test"), default="core0_500m")
    p.add_argument("--run-cooldown-fork", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--cooldown-steps", type=int, default=1500)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--engram-rows-per-head", type=int, default=None)
    p.add_argument("--muon", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--muon-lr", type=float, default=0.002)
    p.add_argument("--muon-weight-decay", type=float, default=0.025)
    p.add_argument("--engram-dropout", type=float, default=0.10)
    p.add_argument("--reset-abi-if-collapsed", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reset-abi-allowlist", type=str, default=None)
    p.add_argument("--archive-raw-snapshot-tag", type=str, default=None, help="Optional immutable 0o444 snapshot tag archived via snapshot_manager before forking.")
    p.add_argument("--snapshots-dir", type=Path, default=DEFAULT_CKPT_ROOT / "daily_snapshots")
    p.add_argument("--eval-seq-len", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--max-eval-tokens-per-pillar", type=int, default=65_536)
    p.add_argument("--package-hf-bundle", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--neg-anchor-max-tokens", type=int, default=1_000_000_000)
    p.add_argument("--copy-mode", choices=("auto", "copy", "hardlink"), default="auto")
    p.add_argument("--hf-repo-hint", type=str, default="rkcth/Core0-500M-dev")
    p.add_argument("--force-cpu", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    raw_source = Path(args.source_ckpt)
    if args.archive_raw_snapshot_tag:
        archive_immutable_snapshot(
            ckpt_dir=raw_source,
            snapshots_dir=args.snapshots_dir,
            tag=args.archive_raw_snapshot_tag,
            copy_mode="auto",
        )

    active_source = raw_source
    cooldown_summary: Optional[Dict[str, Any]] = None
    if args.run_cooldown_fork:
        active_source, cooldown_summary = run_pilot_cooldown_fork(
            source_ckpt_dir=raw_source,
            shard_dir=args.shard_dir,
            fork_dir=out_root / "_cooldown_fork_work",
            preset=args.preset,
            cooldown_steps=args.cooldown_steps,
            grad_accum_steps=args.grad_accum_steps,
            micro_batch_size=args.micro_batch_size,
            seq_len=args.seq_len,
            engram_rows_per_head=args.engram_rows_per_head,
            use_muon=args.muon,
            muon_lr=args.muon_lr,
            muon_weight_decay=args.muon_weight_decay,
            engram_dropout=args.engram_dropout,
            force_cpu=args.force_cpu,
            seed=args.seed,
        )

    allowlist = (
        [int(x.strip()) for x in str(args.reset_abi_allowlist).split(",") if x.strip()]
        if args.reset_abi_allowlist
        else None
    )
    frozen_dir = out_root / "core0_500m_5b_frozen"
    export_res = export_portable_frozen_checkpoint(
        source_ckpt_dir=active_source,
        export_dir=frozen_dir,
        raw_source_ckpt_dir=raw_source,
        shard_dir=args.shard_dir,
        reset_abi_if_collapsed=bool(args.reset_abi_if_collapsed),
        abi_allowlist_ids=allowlist,
        cooldown_summary=cooldown_summary,
        eval_device_str="cpu" if args.force_cpu else "auto",
        eval_seq_len=args.eval_seq_len,
        eval_batch_size=args.eval_batch_size,
        max_eval_tokens_per_pillar=args.max_eval_tokens_per_pillar,
        seed=args.seed,
    )

    bundle_res: Optional[Dict[str, Any]] = None
    if args.package_hf_bundle:
        bundle_res = package_hf_pilot_bundle(
            shard_dir=args.shard_dir,
            bundle_root=out_root,
            frozen_ckpt_dir=frozen_dir,
            neg_anchor_max_tokens=args.neg_anchor_max_tokens,
            copy_mode=args.copy_mode,
            hf_repo_hint=args.hf_repo_hint,
        )

    print(
        json.dumps(
            {
                "frozen_export_dir": export_res["export_dir"],
                "num_frozen_files": export_res["manifest"]["num_files"],
                "frozen_total_bytes": export_res["manifest"]["total_bytes"],
                "abi_reset_receipt": export_res["config"]["abi_reset_receipt"],
                "bundle_neg_anchor_tokens": bundle_res["neg_anchor_tokens"] if bundle_res else None,
                "bundle_total_files": bundle_res["total_files"] if bundle_res else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
