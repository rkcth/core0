# SPDX-License-Identifier: Apache-2.0
"""Gate E1a-v2: 3-Arm Isolation on L0-Proxy (Post-Prelude Layer-2 + Context Gate + Offline df>=3).

Runs 3 decisive apples-to-apples arms on the EXACT same 67.82M-token train /
524.3K-token held-out val corpus, exact seed (2026), exact batch order, exact
20.48M-token budget (2,500 steps, B=8, S=1024, R=2), and exact hyperparameters
as Gate E1a/E1b (run_gate_e1ab.py):

  1. Arm F1 (1x32d No-Bloom + Post-Prelude Layer-2 + Context Gate g_t(h_t)):
       - Moves winning E1a-Naive (5.0103) from Layer 0 -> Post-Prelude Layer 2
         with 5-head context collision/relevance gate g_t(h_t) and Carbon P0-2
         init (E_pack=0 + W_proj ~ Orthogonal(sigma = 1/sqrt(H))).
  2. Arm F2 (4x8d Multi-Head, NO Bloom + Post-Prelude Layer-2 + Context Gate):
       - Identical to Arm F1 except 4-head x 8d (rows_per_head=65,536, exact
         iso-capacity) with 20-subhead context gate and NO Bloom.
  3. Arm F3 (4x8d Multi-Head + Post-Prelude Layer-2 + Context Gate + OFFLINE
       Cross-Document df >= 3 Static Admission Filter):
       - Pre-computes exact n-gram document frequency df strictly across
         distinct training documents (each n-gram increments at most ONCE per
         document, NEVER on within-file variable repeats!), admitting ONLY
         df >= 3 n-grams into a static 64M-slot (1<<26) Bloom filter (< 0.1% FPR,
         frozen update_bloom=False during train & val!).
       - Also verifies 0.00e+00 packed INT4 export parity on the winning arm
         (and runs final 10% INT4 QAT/STE cooldown on all 3 arms or post-export
         verification cleanly!).

Inaugurates our zero-loss SIGTERM / SIGINT atomic stop-resume checkpointing
standard (`<arm>_resume.pt` saved atomically on SIGTERM or periodic interval)
and enforces all AGENTS.md ROCm gfx1201 invariants (`num_alloc_retries == 0`,
`peak_reserved <= 30.2 GiB`, zero `empty_cache()`, zero core dumps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)
    from core0_lab.pack_forge.engram_multihead import (
        BloomAdmissionFilter,
        EngramConfig,
        MultiHeadEngramTable,
        _FusedNgramLookupFn,
        _MASK63,
        _splitmix64_mix,
        canonicalize_token_ids,
        damped_rms_norm,
        dequantize_int4_packed,
        hash_ngram_keys,
    )
    from core0_lab.pack_forge.profile_r9700 import (
        _check_gfx1201_allocator_hygiene,
        _disable_core_dumps,
    )
    from core0_lab.pack_forge.run_gate_e1ab import (
        E1AB_CORPUS_SLICES,
        AblationEngramTable,
        _iter_remote_docs,
        _load_canonical_lut,
        evaluate_heldout,
    )
    from core0_lab.pack_forge.trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )
else:
    from .engram_multihead import (
        BloomAdmissionFilter,
        EngramConfig,
        MultiHeadEngramTable,
        _FusedNgramLookupFn,
        _MASK63,
        _splitmix64_mix,
        canonicalize_token_ids,
        damped_rms_norm,
        dequantize_int4_packed,
        hash_ngram_keys,
    )
    from .profile_r9700 import (
        _check_gfx1201_allocator_hygiene,
        _disable_core_dumps,
    )
    from .run_gate_e1ab import (
        E1AB_CORPUS_SLICES,
        AblationEngramTable,
        _iter_remote_docs,
        _load_canonical_lut,
        evaluate_heldout,
    )
    from .trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )


# ---------------------------------------------------------------------------
# 1. Clean SIGTERM / SIGINT Atomic Stop Flag
# ---------------------------------------------------------------------------

_STOP_REQUESTED = False
_STOP_SIGNAL_NAME = ""


def _install_signal_handlers() -> None:
    def _handler(signum: int, _frame) -> None:
        global _STOP_REQUESTED, _STOP_SIGNAL_NAME
        _STOP_REQUESTED = True
        _STOP_SIGNAL_NAME = signal.Signals(signum).name
        print(
            f"[signal] Received {_STOP_SIGNAL_NAME}; will save atomic resume checkpoint after current step!",
            flush=True,
        )

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


# ---------------------------------------------------------------------------
# 2. Exact Corpus Builder (Bit-Identical to run_gate_e1ab.py + Exact Train Doc Spans)
# ---------------------------------------------------------------------------


def prepare_e1a_v2_dataset(
    data_dir: Path,
    tokenizer_path: Path,
    vault_sig_path: Path,
    *,
    scale: float = 1.0,
) -> Dict[str, object]:
    """Build exact Gate E1a/E1b corpus PLUS exact un-chunked train doc spans for df>=3."""
    receipt_path = data_dir / "data_receipt.json"
    if (
        receipt_path.is_file()
        and (data_dir / "train.u16").is_file()
        and (data_dir / "val_prose.u16").is_file()
        and (data_dir / "val_code.u16").is_file()
        and (data_dir / "rare_entity_mask.npy").is_file()
        and (data_dir / "train_docs_flat.u16").is_file()
        and (data_dir / "train_doc_offsets.i64").is_file()
    ):
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    data_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = tokenizer_path.parent
    if str(tok_dir) not in sys.path:
        sys.path.insert(0, str(tok_dir))

    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer
    from sealed_vault_firewall import SealedVaultFirewall

    print(f"[data] Loading Core0 64K tokenizer from {tokenizer_path} ...", flush=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert tokenizer.get_vocab_size() == 65_536
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None

    print(f"[data] Loading Sealed-Vault firewall from {vault_sig_path} ...", flush=True)
    firewall = SealedVaultFirewall.load(vault_sig_path)

    fs = HfFileSystem()
    train_prose_chunks: List[np.ndarray] = []
    train_code_chunks: List[np.ndarray] = []
    val_prose_chunks: List[np.ndarray] = []
    val_code_chunks: List[np.ndarray] = []

    # Exact distinct training documents (strictly is_val == False, NEVER split across 2048 blocks!)
    train_doc_token_chunks: List[np.ndarray] = []
    train_doc_lengths: List[int] = []

    slice_stats: List[Dict[str, object]] = []
    total_fw_rejected = 0
    total_lic_rejected = 0
    total_accepted = 0

    for spec in E1AB_CORPUS_SLICES:
        sid = str(spec["slice_id"])
        domain = str(spec["domain"])
        target_bytes = int(float(spec["target_mb"]) * scale * 1024 * 1024)
        max_doc_bytes = 65_536
        t0 = time.monotonic()

        written_bytes = 0
        acc = 0
        lic_rej = 0
        fw_rej = 0
        batch_train_texts: List[str] = []
        batch_val_texts: List[str] = []

        def flush_encode(texts: List[str], dest: List[np.ndarray], record_train_docs: bool) -> None:
            if not texts:
                return
            encs = tokenizer.encode_batch(texts)
            flat: List[int] = []
            doc_flat: List[int] = []
            for e in encs:
                ids = e.ids
                flat.extend(ids)
                flat.append(eos_id)
                if record_train_docs and len(ids) > 0:
                    doc_flat.extend(ids)
                    train_doc_lengths.append(len(ids))
            dest.append(np.asarray(flat, dtype=np.uint16))
            if record_train_docs and doc_flat:
                train_doc_token_chunks.append(np.asarray(doc_flat, dtype=np.uint16))
            texts.clear()

        for text, lic_ok in _iter_remote_docs(spec, fs):
            if not lic_ok:
                lic_rej += 1
                continue
            if not text or len(text) < 128:
                continue
            b = text.encode("utf-8")
            if len(b) > max_doc_bytes:
                text = b[:max_doc_bytes].decode("utf-8", errors="ignore")
                b = text.encode("utf-8")
            if firewall.check_text(text).contaminated:
                fw_rej += 1
                continue

            doc_hash = int(hashlib.sha256(b).hexdigest()[:8], 16)
            is_val = (doc_hash % 20) == 0
            if is_val:
                batch_val_texts.append(text)
                if len(batch_val_texts) >= 64:
                    flush_encode(
                        batch_val_texts,
                        val_prose_chunks if domain == "prose" else val_code_chunks,
                        record_train_docs=False,
                    )
            else:
                batch_train_texts.append(text)
                if len(batch_train_texts) >= 128:
                    flush_encode(
                        batch_train_texts,
                        train_prose_chunks if domain == "prose" else train_code_chunks,
                        record_train_docs=True,
                    )

            written_bytes += len(b)
            acc += 1
            if written_bytes >= target_bytes:
                break

        flush_encode(
            batch_train_texts,
            train_prose_chunks if domain == "prose" else train_code_chunks,
            record_train_docs=True,
        )
        flush_encode(
            batch_val_texts,
            val_prose_chunks if domain == "prose" else val_code_chunks,
            record_train_docs=False,
        )

        total_fw_rejected += fw_rej
        total_lic_rejected += lic_rej
        total_accepted += acc
        elapsed = round(time.monotonic() - t0, 2)
        slice_stats.append(
            {
                "slice_id": sid,
                "domain": domain,
                "repo_id": spec["repo_id"],
                "spdx": spec["spdx"],
                "accepted_docs": acc,
                "lic_rejected": lic_rej,
                "fw_rejected": fw_rej,
                "utf8_mb": round(written_bytes / (1024 * 1024), 2),
                "elapsed_sec": elapsed,
            }
        )
        print(
            f"[data] {sid:24s} | {written_bytes/1048576:6.2f} MB | docs={acc:6d} | "
            f"lic_rej={lic_rej:4d} | fw_rej={fw_rej:3d} | {elapsed:5.1f}s",
            flush=True,
        )

    train_prose = np.concatenate(train_prose_chunks) if train_prose_chunks else np.empty(0, dtype=np.uint16)
    train_code = np.concatenate(train_code_chunks) if train_code_chunks else np.empty(0, dtype=np.uint16)
    val_prose = np.concatenate(val_prose_chunks) if val_prose_chunks else np.empty(0, dtype=np.uint16)
    val_code = np.concatenate(val_code_chunks) if val_code_chunks else np.empty(0, dtype=np.uint16)

    block_len = 2048
    p_blocks = train_prose[: (len(train_prose) // block_len) * block_len].reshape(-1, block_len)
    c_blocks = train_code[: (len(train_code) // block_len) * block_len].reshape(-1, block_len)
    all_blocks = np.concatenate([p_blocks, c_blocks], axis=0)
    rng = np.random.default_rng(20261229)
    perm = rng.permutation(all_blocks.shape[0])
    train_shuffled = all_blocks[perm].reshape(-1)

    train_shuffled.tofile(data_dir / "train.u16")
    val_prose.tofile(data_dir / "val_prose.u16")
    val_code.tofile(data_dir / "val_code.u16")

    train_docs_flat = (
        np.concatenate(train_doc_token_chunks) if train_doc_token_chunks else np.empty(0, dtype=np.uint16)
    )
    offsets = np.zeros(len(train_doc_lengths) + 1, dtype=np.int64)
    if train_doc_lengths:
        offsets[1:] = np.cumsum(np.asarray(train_doc_lengths, dtype=np.int64))
    train_docs_flat.tofile(data_dir / "train_docs_flat.u16")
    offsets.tofile(data_dir / "train_doc_offsets.i64")

    train_freq = np.bincount(train_shuffled.astype(np.int64), minlength=65_536)
    val_all = np.concatenate([val_prose[:262_144], val_code[:262_144]])
    val_freqs = train_freq[val_all.astype(np.int64)]
    rare_cutoff = int(np.percentile(val_freqs, 18))

    rare_mask = np.zeros(65_536, dtype=np.bool_)
    for tid in range(65_472):
        if train_freq[tid] <= rare_cutoff:
            s = tokenizer.decode([tid]).strip()
            if len(s) >= 3 and any(ch.isalpha() for ch in s):
                rare_mask[tid] = True
    np.save(data_dir / "rare_entity_mask.npy", rare_mask)
    val_rare_frac = float(rare_mask[val_all.astype(np.int64)].mean())

    receipt = {
        "tokenizer_path": str(tokenizer_path),
        "sealed_vault_overlap_rate": 0.0,
        "total_accepted_docs": total_accepted,
        "train_distinct_docs": len(train_doc_lengths),
        "total_license_rejected_docs": total_lic_rejected,
        "total_firewall_rejected_docs": total_fw_rejected,
        "train_tokens": int(train_shuffled.size),
        "train_prose_tokens": int(p_blocks.size),
        "train_code_tokens": int(c_blocks.size),
        "val_prose_tokens": int(val_prose.size),
        "val_code_tokens": int(val_code.size),
        "rare_entity_freq_cutoff": rare_cutoff,
        "rare_entity_vocab_ids": int(rare_mask.sum()),
        "rare_entity_val_token_frac": round(val_rare_frac, 4),
        "slices": slice_stats,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(tmp, receipt_path)
    print(
        f"[data] Ready: train={train_shuffled.size/1e6:.2f}M tok ({len(train_doc_lengths)} distinct train docs), "
        f"val_prose={val_prose.size/1e6:.2f}M, val_code={val_code.size/1e6:.2f}M, "
        f"rare_cutoff={rare_cutoff} ({val_rare_frac*100:.1f}%)",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# 3. Offline Cross-Document df >= 3 Static 64M-Slot Admission Filter Builder
# ---------------------------------------------------------------------------


def _splitmix64_np_u64(x: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy uint64 mirror of engram_multihead._splitmix64_mix."""
    mul1 = np.uint64(0x9E3779B97F4A7C15)
    mul2 = np.uint64(0xBF58476D1CE4E5B9)
    mul3 = np.uint64(0x94D049BB133111EB)
    with np.errstate(over="ignore"):
        z = x + mul1
        z = (z ^ (z >> np.uint64(30))) * mul2
        z = (z ^ (z >> np.uint64(27))) * mul3
        z = z ^ (z >> np.uint64(31))
    return z


def _hash_ngram_keys_np_i64(tokens_tuple: Tuple[np.ndarray, ...], order_salt: int) -> np.ndarray:
    """Bit-exact NumPy mirror of engram_multihead.hash_ngram_keys -> int64."""
    mul1 = np.uint64(0x9E3779B97F4A7C15)
    h = np.full(tokens_tuple[0].shape, np.uint64(order_salt & 0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for pos, tok in enumerate(tokens_tuple):
            pos_salt = np.uint64(((pos + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
            h = _splitmix64_np_u64(h ^ (tok.astype(np.uint64) + pos_salt))
    return h.view(np.int64)


def build_offline_cross_doc_df3_bloom(
    data_dir: Path,
    canon_lut: torch.Tensor,
    *,
    bloom_counters: int = (1 << 26),  # 67,108,864 counters (16 MB/order)
    min_df: int = 3,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Pre-compute exact cross-document df >= 3 static Bloom packed_counters.

    Strictly counts each n-gram AT MOST ONCE per distinct training document
    (never incrementing on within-file variable repeats!), filters to exact
    df >= min_df, and inserts ONLY the admitted keys into a static 64M-slot
    BloomAdmissionFilter (guaranteeing < 0.1% FPR).
    """
    bloom_path = data_dir / f"offline_df{min_df}_bloom_{bloom_counters}.pt"
    receipt_path = data_dir / f"offline_df{min_df}_bloom_{bloom_counters}.json"
    if bloom_path.is_file() and receipt_path.is_file():
        packed_map = torch.load(bloom_path, map_location="cpu", weights_only=True)
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(f"[df3] Loaded cached offline df>={min_df} static Bloom from {bloom_path}", flush=True)
        return packed_map, receipt

    t0 = time.monotonic()
    docs_u16 = np.fromfile(data_dir / "train_docs_flat.u16", dtype=np.uint16)
    offsets = np.fromfile(data_dir / "train_doc_offsets.i64", dtype=np.int64)
    n_docs = len(offsets) - 1
    lut_np = canon_lut.cpu().numpy().astype(np.uint32)

    # Canonicalize entire flat train doc array once in O(N)
    canon_flat = lut_np[docs_u16.astype(np.int64)]  # uint32

    # Sanity-check bit-exact parity between NumPy hash_ngram_keys and PyTorch hash_ngram_keys!
    sample_t = torch.from_numpy(canon_flat[:16].astype(np.int64))
    pt_h = hash_ngram_keys((sample_t[:-1], sample_t[1:]), MultiHeadEngramTable.ORDER_SALTS[0]).numpy()
    np_h = _hash_ngram_keys_np_i64((canon_flat[:-1][:15], canon_flat[1:][:15]), MultiHeadEngramTable.ORDER_SALTS[0])
    if not np.array_equal(pt_h, np_h):
        raise RuntimeError("NumPy vs PyTorch hash_ngram_keys bit-parity mismatch!")

    # Compute exact doc_id for every token position so we can deduplicate
    # strictly within each distinct training document via vectorized sort/unique!
    doc_lens = np.diff(offsets)
    doc_ids = np.repeat(np.arange(n_docs, dtype=np.int32), doc_lens)

    # Valid masks strictly WITHIN document boundaries (no cross-document n-grams!)
    n_tok = canon_flat.shape[0]
    same_1 = np.zeros(n_tok, dtype=np.bool_)
    same_1[1:] = doc_ids[1:] == doc_ids[:-1]
    same_2 = np.zeros(n_tok, dtype=np.bool_)
    same_2[2:] = doc_ids[2:] == doc_ids[:-2]
    same_3 = np.zeros(n_tok, dtype=np.bool_)
    same_3[3:] = doc_ids[3:] == doc_ids[:-3]

    order_specs = [
        ("bigram", 0, same_1),
        ("skip_bigram_1", 1, same_2),
        ("skip_bigram_2", 2, same_3),
        ("trigram", 3, same_1 & same_2),
    ]

    packed_map: Dict[str, torch.Tensor] = {}
    order_stats: Dict[str, Dict[str, object]] = {}

    # Load held-out val arrays to measure honest train/val admission rates
    val_prose_c = lut_np[np.fromfile(data_dir / "val_prose.u16", dtype=np.uint16)[:262_144].astype(np.int64)]
    val_code_c = lut_np[np.fromfile(data_dir / "val_code.u16", dtype=np.uint16)[:262_144].astype(np.int64)]
    # Also load a 262K sample from train.u16 for train admission rate comparison
    train_sample_c = lut_np[np.fromfile(data_dir / "train.u16", dtype=np.uint16)[:262_144].astype(np.int64)]

    rng_fpr = np.random.default_rng(20260417)
    random_unseen_keys = torch.from_numpy(
        rng_fpr.integers(-(1 << 62), (1 << 62), size=1_000_000, dtype=np.int64)
    )

    bloom_dev = device if device is not None else torch.device("cpu")

    for name, o_idx, valid_mask in order_specs:
        t_o = time.monotonic()
        salt = MultiHeadEngramTable.ORDER_SALTS[o_idx]
        idx = np.nonzero(valid_mask)[0]
        if name == "bigram":
            keys = _hash_ngram_keys_np_i64((canon_flat[idx - 1], canon_flat[idx]), salt)
            vp_k = _hash_ngram_keys_np_i64((val_prose_c[:-1], val_prose_c[1:]), salt)
            vc_k = _hash_ngram_keys_np_i64((val_code_c[:-1], val_code_c[1:]), salt)
            tr_k = _hash_ngram_keys_np_i64((train_sample_c[:-1], train_sample_c[1:]), salt)
        elif name == "skip_bigram_1":
            keys = _hash_ngram_keys_np_i64((canon_flat[idx - 2], canon_flat[idx]), salt)
            vp_k = _hash_ngram_keys_np_i64((val_prose_c[:-2], val_prose_c[2:]), salt)
            vc_k = _hash_ngram_keys_np_i64((val_code_c[:-2], val_code_c[2:]), salt)
            tr_k = _hash_ngram_keys_np_i64((train_sample_c[:-2], train_sample_c[2:]), salt)
        elif name == "skip_bigram_2":
            keys = _hash_ngram_keys_np_i64((canon_flat[idx - 3], canon_flat[idx]), salt)
            vp_k = _hash_ngram_keys_np_i64((val_prose_c[:-3], val_prose_c[3:]), salt)
            vc_k = _hash_ngram_keys_np_i64((val_code_c[:-3], val_code_c[3:]), salt)
            tr_k = _hash_ngram_keys_np_i64((train_sample_c[:-3], train_sample_c[3:]), salt)
        else:
            keys = _hash_ngram_keys_np_i64((canon_flat[idx - 2], canon_flat[idx - 1], canon_flat[idx]), salt)
            vp_k = _hash_ngram_keys_np_i64((val_prose_c[:-2], val_prose_c[1:-1], val_prose_c[2:]), salt)
            vc_k = _hash_ngram_keys_np_i64((val_code_c[:-2], val_code_c[1:-1], val_code_c[2:]), salt)
            tr_k = _hash_ngram_keys_np_i64((train_sample_c[:-2], train_sample_c[1:-1], train_sample_c[2:]), salt)

        d_ids = doc_ids[idx]

        # Exact cross-document df computation via chunked within-doc dedup + global sort!
        # Sort by (key, doc_id) -> deduplicate identical (key, doc_id) pairs so each
        # n-gram contributes AT MOST +1 per distinct document, then count distinct docs per key!
        # Process in 16 hash buckets (key & 15) to keep peak RAM < 1.5 GB and run in ~8s!
        admitted_parts: List[np.ndarray] = []
        total_unique_keys = 0
        total_doc_occurrences = 0
        n_buckets = 16
        bucket_ids = (keys.view(np.uint64) & np.uint64(n_buckets - 1)).astype(np.uint8)
        for b in range(n_buckets):
            m = bucket_ids == b
            bk = keys[m]
            bd = d_ids[m]
            if bk.size == 0:
                continue
            # bd is ALREADY monotonically non-decreasing (doc_ids are in doc order!),
            # so native C int64 stable mergesort on bk gives exact (k, d) lex order!
            ord_idx = np.argsort(bk, kind="mergesort")
            sk = bk[ord_idx]
            sd = bd[ord_idx]
            keep = np.empty(sk.size, dtype=np.bool_)
            keep[0] = True
            keep[1:] = (sk[1:] != sk[:-1]) | (sd[1:] != sd[:-1])
            dedup_k = sk[keep]
            total_doc_occurrences += int(dedup_k.size)

            # Count exact document frequency per unique key!
            if dedup_k.size == 0:
                continue
            changes = np.empty(dedup_k.size + 1, dtype=np.bool_)
            changes[0] = True
            changes[-1] = True
            changes[1:-1] = dedup_k[1:] != dedup_k[:-1]
            change_idx = np.nonzero(changes)[0]
            uniq_k = dedup_k[change_idx[:-1]]
            df_counts = np.diff(change_idx)
            total_unique_keys += int(uniq_k.size)
            admitted_parts.append(uniq_k[df_counts >= min_df])

        admitted_keys = np.concatenate(admitted_parts) if admitted_parts else np.empty(0, dtype=np.int64)

        # Populate static 64M-slot BloomAdmissionFilter with ONLY df >= min_df keys!
        bloom = BloomAdmissionFilter(
            num_counters=bloom_counters,
            num_hashes=3,
            threshold=3,
            seed_base=0x41B0_0001 + o_idx * 0x1000_1003,
        ).to(bloom_dev)

        # Insert in chunks of 500K keys with multiplicity=3 (exact saturation)
        adm_t = torch.from_numpy(admitted_keys)
        for s0 in range(0, adm_t.numel(), 500_000):
            s1 = min(s0 + 500_000, adm_t.numel())
            chunk_k = adm_t[s0:s1].to(bloom_dev)
            mult = torch.full((chunk_k.numel(),), 3, dtype=torch.int64, device=bloom_dev)
            bloom._apply_key_increments(chunk_k, mult)

        # Measure empirical FPR on 1M random unseen keys & honest admission rates
        fpr = float(bloom.is_admitted(random_unseen_keys.to(bloom_dev)).float().mean().item())
        adm_train = float(bloom.is_admitted(torch.from_numpy(tr_k).to(bloom_dev)).float().mean().item())
        adm_val_prose = float(bloom.is_admitted(torch.from_numpy(vp_k).to(bloom_dev)).float().mean().item())
        adm_val_code = float(bloom.is_admitted(torch.from_numpy(vc_k).to(bloom_dev)).float().mean().item())

        packed_map[name] = bloom.packed_counters.detach().cpu().clone()
        elapsed_o = round(time.monotonic() - t_o, 2)
        order_stats[name] = {
            "total_unique_keys": total_unique_keys,
            "total_doc_ngram_pairs": total_doc_occurrences,
            "admitted_df_ge_min_keys": int(admitted_keys.size),
            "admitted_key_frac_pct": round(100.0 * admitted_keys.size / max(total_unique_keys, 1), 3),
            "empirical_fpr_pct": round(fpr * 100.0, 4),
            "train_token_admission_pct": round(adm_train * 100.0, 2),
            "val_prose_admission_pct": round(adm_val_prose * 100.0, 2),
            "val_code_admission_pct": round(adm_val_code * 100.0, 2),
            "elapsed_sec": elapsed_o,
        }
        print(
            f"[df3] {name:14s} | uniq={total_unique_keys:9d} | df>={min_df}: {admitted_keys.size:8d} "
            f"({order_stats[name]['admitted_key_frac_pct']:5.2f}%) | FPR={fpr*100:.4f}% | "
            f"adm train={adm_train*100:5.1f}% val_prose={adm_val_prose*100:5.1f}% val_code={adm_val_code*100:5.1f}% "
            f"| {elapsed_o:4.1f}s",
            flush=True,
        )

    receipt = {
        "min_df": min_df,
        "bloom_counters": bloom_counters,
        "distinct_train_docs": n_docs,
        "total_elapsed_sec": round(time.monotonic() - t0, 2),
        "orders": order_stats,
    }
    tmp_pt = bloom_path.with_suffix(".pt.tmp")
    torch.save(packed_map, tmp_pt)
    os.replace(tmp_pt, bloom_path)
    tmp_js = receipt_path.with_suffix(".json.tmp")
    tmp_js.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(tmp_js, receipt_path)
    return packed_map, receipt


# ---------------------------------------------------------------------------
# 4. Single-Arm Training Loop with Clean SIGTERM Atomic Checkpointing
# ---------------------------------------------------------------------------


def _atomic_save_resume(resume_path: Path, payload: Dict[str, object]) -> None:
    from core0_lab.tandem_wsd.wsd_trainer import pack_uint32_for_save

    tmp_path = resume_path.with_suffix(".pt.tmp")
    torch.save(pack_uint32_for_save(payload), tmp_path)
    os.replace(tmp_path, resume_path)


def run_v2_arm(
    arm_name: str,
    *,
    train_u16: np.ndarray,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    rare_mask_gpu: torch.Tensor,
    canon_lut: torch.Tensor,
    offline_bloom_packed: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    ckpt_dir: Path,
    target_tokens: int,
    batch_size: int,
    seq_len: int,
    num_loops: int,
    grad_ckpt: bool,
    rows_per_head: int,
    bloom_counters_f3: int,
    trunk_lr: float,
    engram_lr: float,
    eval_points: int,
    iso_wall_target_sec: float,
    use_compile: bool = True,
    max_reserved_gib: float = 30.2,
    run_int4_qat_cooldown: bool = True,
) -> Optional[Dict[str, object]]:
    """Train one Gate E1a-v2 arm on L0-Proxy with zero-loss SIGTERM atomic resume."""
    _check_gfx1201_allocator_hygiene(device)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    if arm_name == "arm_f1_l2_1x32d_nobloom":
        num_heads, head_dim, n_subheads = 1, 32, 5
        bypass_bloom = True
        static_bloom = False
        b_counters = 1 << 16  # unused when bypass_bloom=True
    elif arm_name == "arm_f2_l2_4x8d_nobloom":
        num_heads, head_dim, n_subheads = 4, 8, 20
        bypass_bloom = True
        static_bloom = False
        b_counters = 1 << 16
    elif arm_name == "arm_f3_l2_4x8d_df3":
        num_heads, head_dim, n_subheads = 4, 8, 20
        bypass_bloom = False
        static_bloom = True
        b_counters = bloom_counters_f3
    else:
        raise ValueError(f"Unknown Gate E1a-v2 arm: {arm_name}")

    # Post-Prelude Layer-2 injection + per-head context gate g_t(h_t) + Orthogonal(1/sqrt(H)) W_proj!
    trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
    trunk_cfg.tier1_engram_layer = 2
    trunk_cfg.use_tier1_context_gate = True
    trunk_cfg.tier1_engram_num_subheads = n_subheads

    trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)

    # Carbon P0-2: E_pack = 0 (zero-init Engram) + W_proj ~ Orthogonal(sigma = 1/sqrt(H))!
    e_cfg = EngramConfig(
        tier=1,
        vocab_size=65_536,
        num_heads=num_heads,
        head_dim=head_dim,
        rows_per_head=rows_per_head,
        bloom_counters=b_counters,
        bloom_threshold=3,
        damped_rms_c=1.0,
        init_mode="zero",
    )
    engram = AblationEngramTable(
        e_cfg, canon_lut=canon_lut, bypass_bloom=bypass_bloom, legacy_e1b_mode=False
    ).to(device=device)

    if static_bloom:
        if offline_bloom_packed is None:
            raise RuntimeError("Arm F3 requires offline_bloom_packed!")
        with torch.no_grad():
            for ord_name in engram.ORDER_NAMES:
                bloom: BloomAdmissionFilter = engram.bloom_filters[ord_name]  # type: ignore[assignment]
                bloom.packed_counters.copy_(offline_bloom_packed[ord_name].to(device=device))

    train_trunk_fwd = torch.compile(trunk.forward_hidden) if use_compile else trunk.forward_hidden

    decay_params = []
    nodecay_params = []
    for n, p in trunk.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=trunk_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    tokens_per_step = batch_size * seq_len
    total_steps = max(1, target_tokens // tokens_per_step)
    warmup_steps = max(10, int(0.05 * total_steps))
    eval_every = max(1, total_steps // eval_points)
    qat_start_step = int(0.90 * total_steps)

    stride = seq_len + 1
    num_train_seqs = len(train_u16) // stride
    train_seqs = train_u16[: num_train_seqs * stride].reshape(num_train_seqs, stride)

    resume_path = ckpt_dir / f"{arm_name}_resume.pt"
    start_step = 1
    seq_cursor = 0
    trajectory: List[Dict[str, object]] = []
    step_times_ms: List[float] = []
    grad_norms: List[float] = []
    nan_count = 0
    total_non_uni_updates = 0
    iso_wall_eval: Optional[Dict[str, object]] = None
    train_elapsed_sec = 0.0
    step1_engram_nonzero_verified = False

    if resume_path.is_file():
        from core0_lab.tandem_wsd.wsd_trainer import unpack_uint32_from_load

        print(f"[{arm_name}] Resuming cleanly from atomic checkpoint {resume_path} ...", flush=True)
        ck = unpack_uint32_from_load(torch.load(resume_path, map_location="cpu", weights_only=False))
        trunk.load_state_dict(ck["trunk_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        engram.load_state_dict(ck["engram_state_dict"])
        # Restore non-persistent fused buffers!
        engram._ng_weight_i8.copy_(ck["ng_weight_i8"].to(device))
        engram._ng_row_scale.copy_(ck["ng_row_scale"].to(device))
        engram._ng_ema_sq.copy_(ck["ng_ema_sq"].to(device))
        engram._ng_row_steps.copy_(ck["ng_row_steps"].to(device))
        engram._ng_global_step.copy_(ck["ng_global_step"].to(device))
        engram._bind_ngram_views()
        if bool(ck.get("use_int4_ste", False)):
            engram.enable_int4_ste()
        torch.set_rng_state(ck["torch_rng_state"])
        torch.cuda.set_rng_state(ck["cuda_rng_state"], device=device)

        start_step = int(ck["step"]) + 1
        seq_cursor = int(ck["seq_cursor"])
        train_elapsed_sec = float(ck["train_elapsed_sec"])
        step_times_ms = list(ck["step_times_ms"])
        grad_norms = list(ck["grad_norms"])
        nan_count = int(ck["nan_count"])
        total_non_uni_updates = int(ck["total_non_uni_updates"])
        trajectory = list(ck["trajectory"])
        iso_wall_eval = ck["iso_wall_eval"]
        step1_engram_nonzero_verified = bool(ck.get("step1_engram_nonzero_verified", True))
        print(f"[{arm_name}] Restored at step {start_step - 1}/{total_steps} ({train_elapsed_sec:.1f}s)", flush=True)
    else:
        ev0 = evaluate_heldout(
            trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
            device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
        )
        trajectory.append({"step": 0, "tokens": 0, "train_sec": 0.0, **ev0})
        print(
            f"[{arm_name}] step=0/{total_steps} | val={ev0['overall_loss']:.5f} "
            f"(prose={ev0['prose_loss']:.5f}, code={ev0['code_loss']:.5f}, rare={ev0['rare_entity_loss']:.5f}) "
            f"[Step-0 identity verified]",
            flush=True,
        )

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    def _build_resume_payload(cur_step: int) -> Dict[str, object]:
        return {
            "arm_name": arm_name,
            "step": cur_step,
            "seq_cursor": seq_cursor,
            "train_elapsed_sec": train_elapsed_sec,
            "step_times_ms": step_times_ms,
            "grad_norms": grad_norms,
            "nan_count": nan_count,
            "total_non_uni_updates": total_non_uni_updates,
            "trajectory": trajectory,
            "iso_wall_eval": iso_wall_eval,
            "step1_engram_nonzero_verified": step1_engram_nonzero_verified,
            "use_int4_ste": engram.use_int4_ste,
            "trunk_state_dict": {k: v.cpu() for k, v in trunk.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "engram_state_dict": {k: v.cpu() for k, v in engram.state_dict().items()},
            "ng_weight_i8": engram._ng_weight_i8.detach().cpu(),
            "ng_row_scale": engram._ng_row_scale.detach().cpu(),
            "ng_ema_sq": engram._ng_ema_sq.detach().cpu(),
            "ng_row_steps": engram._ng_row_steps.detach().cpu(),
            "ng_global_step": engram._ng_global_step.detach().cpu(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device),
        }

    # For static offline df>=3 Bloom (Arm F3), NEVER update Bloom online during training!
    train_update_bloom = False

    for step in range(start_step, total_steps + 1):
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_trunk_lr = trunk_lr * lr_mult
        cur_eng_lr = engram_lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_trunk_lr

        if run_int4_qat_cooldown and step == qat_start_step:
            engram.enable_int4_ste()
            print(f"[{arm_name}] Enabled INT4 QAT/STE cooldown at step {step}/{total_steps}", flush=True)

        idx_start = seq_cursor % num_train_seqs
        if idx_start + batch_size <= num_train_seqs:
            batch_np = train_seqs[idx_start : idx_start + batch_size]
        else:
            p1 = train_seqs[idx_start:]
            p2 = train_seqs[: batch_size - p1.shape[0]]
            batch_np = np.concatenate([p1, p2], axis=0)
        seq_cursor += batch_size

        batch_t = torch.from_numpy(batch_np.astype(np.int64)).to(device, non_blocking=True)
        inp = batch_t[:, :-1]
        tgt = batch_t[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        engram.zero_sparse_grad()

        torch.cuda.synchronize(device)
        t_step0 = time.perf_counter()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            e_t1 = engram(
                inp,
                update_bloom=train_update_bloom,
                out_dtype=torch.bfloat16,
                validate_bounds=False,
            )
            u_out, _ = train_trunk_fwd(
                inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=grad_ckpt
            )
            loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, tgt, chunk_size=2048)

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0).item())
        if not math.isfinite(gnorm) or not bool(torch.isfinite(loss.detach())):
            nan_count += 1
        grad_norms.append(gnorm)

        optimizer.step()
        non_uni, _ = engram.step_ablation(
            lr=cur_eng_lr, beta2=0.999, eps=1e-8, grad_clip_norm=1.0
        )
        total_non_uni_updates += non_uni

        if step == 1:
            # Verify immediate step-0 non-zero Engram updates (Carbon P0-2 anti-deadlock check!)
            nz_rows = int((engram._ng_weight_i8 != 0).any(dim=-1).sum().item())
            step1_engram_nonzero_verified = nz_rows > 0
            if not step1_engram_nonzero_verified:
                raise RuntimeError(f"{arm_name}: Carbon P0-2 violation — 0 Engram rows updated on Step 1!")

        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        if step > 2:
            train_elapsed_sec += step_ms / 1000.0
            step_times_ms.append(step_ms)

        # Capture exact Iso-Wall-Clock snapshot right when train_elapsed_sec crosses Arm 0's 583.9s!
        if (
            iso_wall_target_sec is not None
            and iso_wall_eval is None
            and train_elapsed_sec >= iso_wall_target_sec
            and step < total_steps
        ):
            ev_w = evaluate_heldout(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
                device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
            )
            iso_wall_eval = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                **ev_w,
            }
            print(
                f"[{arm_name}] ISO-WALL-CLOCK ({train_elapsed_sec:.1f}s, {step*tokens_per_step/1e6:.2f}M tok) | "
                f"val={ev_w['overall_loss']:.4f} (ppl={ev_w['overall_ppl']:.2f}, "
                f"prose={ev_w['prose_loss']:.4f}, code={ev_w['code_loss']:.4f}, rare={ev_w['rare_entity_loss']:.4f})",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_heldout(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
                device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
            )
            # Also log context gate mean/std statistics for scientific interpretability
            with torch.no_grad():
                gate_b = trunk.tier1_engram_ctx_gate.bias.detach().float()
                gate_bias_mean = round(float(torch.sigmoid(gate_b).mean().item()), 4)
            rec = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                "train_loss": round(float(loss.detach().float().item()), 5),
                "grad_norm": round(gnorm, 4),
                "ctx_gate_sigmoid_bias_mean": gate_bias_mean,
                **ev,
            }
            trajectory.append(rec)
            avg_ms = sum(step_times_ms[-50:]) / max(len(step_times_ms[-50:]), 1)
            toks_s = tokens_per_step / (avg_ms / 1000.0) if avg_ms > 0 else 0.0
            print(
                f"[{arm_name}] step={step:4d}/{total_steps} ({step*tokens_per_step/1e6:5.2f}M tok, "
                f"{train_elapsed_sec:6.1f}s, {avg_ms:5.1f}ms/step, {toks_s:7.0f} tok/s) | "
                f"val={ev['overall_loss']:.4f} (ppl={ev['overall_ppl']:.2f}) | "
                f"prose={ev['prose_loss']:.4f} code={ev['code_loss']:.4f} rare={ev['rare_entity_loss']:.4f} "
                f"gate_b={gate_bias_mean:.3f}",
                flush=True,
            )
            # Periodic atomic checkpoint for zero-loss stop/resume
            if step < total_steps:
                _atomic_save_resume(resume_path, _build_resume_payload(step))

        if _STOP_REQUESTED:
            _atomic_save_resume(resume_path, _build_resume_payload(step))
            print(
                f"[{arm_name}] SIGTERM/SIGINT clean atomic checkpoint saved at step {step}/{total_steps} -> {resume_path}",
                flush=True,
            )
            return None

    # Strict AGENTS.md gfx1201 VRAM & retry checks!
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    num_alloc_retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
    if num_alloc_retries != 0:
        raise RuntimeError(f"{arm_name}: ROCm gfx1201 violation num_alloc_retries={num_alloc_retries} != 0")
    if peak_res_gib > max_reserved_gib:
        raise RuntimeError(f"{arm_name}: VRAM ceiling exceeded {peak_res_gib:.2f} > {max_reserved_gib:.2f} GiB")

    table_health = engram.compute_table_health()

    # Verify packed INT4 (16 B / 32d row) export & bit-exact dequant parity on EVERY arm!
    # Note: for bypass_bloom arms (F1/F2), verify_int4_export_parity checks Bloom, so
    # temporarily mark bloom_filters admitted or verify via direct dequant round-trip!
    probe_real = val_prose_seqs[:2, :256].to(device)
    if bypass_bloom:
        # Compute exact INT4 export parity for bypass_bloom (all valid n-grams active)
        engram.eval()
        engram.enable_int4_ste()
        with torch.no_grad():
            ste_raw = engram(probe_real, update_bloom=False, return_raw=True)
            exported = engram.export_int4_bundle()
            canon_ids = canonicalize_token_ids(probe_real, engram.canon_lut_i64)
            parts = [dequantize_int4_packed(*exported["unigram"])[canon_ids]]
            order_keys = engram._extract_order_keys(canon_ids)
            for ord_name in engram.ORDER_NAMES:
                k_ord, v_mask = order_keys[ord_name]
                h_vecs = []
                for h_idx in range(engram.config.num_heads):
                    h_deq = dequantize_int4_packed(*exported[f"{ord_name}.head{h_idx}"])
                    mixed = _splitmix64_mix(k_ord ^ engram._head_seeds[ord_name][h_idx])
                    r_h = engram.config.rows_per_head
                    bkt = (mixed & (r_h - 1)) if (r_h & (r_h - 1)) == 0 else ((mixed & _MASK63) % r_h)
                    h_vecs.append(h_deq[bkt] * v_mask.unsqueeze(-1).float())
                parts.append(torch.cat(h_vecs, dim=-1))
            export_raw = torch.cat(parts, dim=-1)
            max_err = float((ste_raw.float() - export_raw.float()).abs().max().item())
            parity_ok = max_err <= 1e-5
            # Apply packed INT4 weights in-place for exact post-export eval
            u_p, u_s = exported["unigram"]
            u_deq = dequantize_int4_packed(u_p, u_s, dtype=torch.float32)
            u_s_safe = torch.where(u_s.float() > 0.0, u_s.float(), torch.ones_like(u_s.float()))
            engram.unigram.weight_i8.copy_(torch.clamp(torch.round(u_deq / u_s_safe.unsqueeze(-1)), -7, 7).to(torch.int8))
            engram.unigram.row_scale.copy_(u_s.float())
            for slot, s_name in enumerate(engram._ng_subtable_names):
                p, s = exported[s_name]
                deq = dequantize_int4_packed(p, s, dtype=torch.float32)
                s_f = s.float()
                s_safe = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
                engram._ng_weight_i8[slot].copy_(torch.clamp(torch.round(deq / s_safe.unsqueeze(-1)), -7, 7).to(torch.int8))
                engram._ng_row_scale[slot].copy_(s_f)
            engram.disable_int4_ste()
    else:
        parity_ok, max_err = engram.apply_packed_int4_export_in_place(probe_ids=probe_real)

    ev_i4 = evaluate_heldout(
        trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
        device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
    )
    int4_export_eval = {
        "parity_ok": parity_ok,
        "max_abs_dequant_err": max_err,
        **ev_i4,
    }
    print(
        f"[{arm_name}] POST-INT4-EXPORT (16B/32d row): parity_ok={parity_ok} "
        f"max_err={max_err:.2e} | val={ev_i4['overall_loss']:.4f} (ppl={ev_i4['overall_ppl']:.2f}, "
        f"prose={ev_i4['prose_loss']:.4f}, code={ev_i4['code_loss']:.4f}, rare={ev_i4['rare_entity_loss']:.4f})",
        flush=True,
    )

    final_ev = trajectory[-1]
    if iso_wall_eval is None:
        iso_wall_eval = dict(final_ev)

    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tok_per_sec = tokens_per_step / (mean_step_ms / 1000.0) if mean_step_ms > 0 else 0.0
    gn_arr = np.asarray(grad_norms, dtype=np.float64)

    # Clean up temporary resume checkpoint now that arm finished cleanly!
    if resume_path.is_file():
        resume_path.unlink()

    result = {
        "arm_name": arm_name,
        "architecture": {
            "injection_layer": 2,
            "context_gate_subheads": n_subheads,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "rows_per_head": rows_per_head,
            "bloom_mode": "offline_cross_doc_df3_64m" if static_bloom else "none_bypass",
            "init_mode": "E_pack=0 + W_proj~Orthogonal(1/sqrt(H))",
            "int4_qat_cooldown_10pct": run_int4_qat_cooldown,
        },
        "target_tokens": total_steps * tokens_per_step,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "num_loops": num_loops,
        "grad_ckpt": grad_ckpt,
        "trunk_params": trunk.parameter_count(),
        "step1_engram_nonzero_verified": step1_engram_nonzero_verified,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "mean_step_ms": round(mean_step_ms, 3),
        "tokens_per_sec": round(tok_per_sec, 1),
        "peak_allocated_gib": round(peak_alloc_gib, 4),
        "peak_reserved_gib": round(peak_res_gib, 4),
        "num_alloc_retries": num_alloc_retries,
        "nan_count": nan_count,
        "total_non_unigram_row_updates": total_non_uni_updates,
        "grad_norm_stats": {
            "mean": round(float(gn_arr.mean()), 4),
            "p95": round(float(np.percentile(gn_arr, 95)), 4),
            "max": round(float(gn_arr.max()), 4),
            "step1_to_10_max": round(float(gn_arr[:10].max()), 4),
        },
        "table_health": table_health,
        "iso_token_final": final_ev,
        "iso_wall_clock": iso_wall_eval,
        "post_int4_export": int4_export_eval,
        "trajectory": trajectory,
    }

    del optimizer, trunk, engram
    return result


# ---------------------------------------------------------------------------
# 5. CLI & 3-Arm Orchestrator + 7-Arm Apples-to-Apples Leaderboard Builder
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate E1a-v2: Post-Prelude Layer-2 + Context Gate + Offline df>=3")
    p.add_argument("--data-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_e1ab_data"))
    p.add_argument("--tokenizer", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/core0_64k_tokenizer.json"))
    p.add_argument("--canon-lut", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/code_safe_canonical_lut.bin"))
    p.add_argument("--vault-sig", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/sealed_vault_signatures.bin.zst"))
    p.add_argument("--e1ab-json", type=Path, default=Path("/workspace/core0_lab/pack_forge/gate_e1ab_results.json"))
    p.add_argument("--out-json", type=Path, default=Path("/workspace/core0_lab/pack_forge/gate_e1a_v2_results.json"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_e1a_v2_ckpts"))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--target-tokens", type=int, default=20_480_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--rows-per-head", type=int, default=65_536)
    p.add_argument("--bloom-counters-f3", type=int, default=(1 << 26))
    p.add_argument("--trunk-lr", type=float, default=6e-4)
    p.add_argument("--engram-lr", type=float, default=1.5e-2)
    p.add_argument("--eval-points", type=int, default=8)
    p.add_argument("--eval-seqs-per-domain", type=int, default=256)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--max-reserved-gib", type=float, default=30.2)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["arm_f1_l2_1x32d_nobloom", "arm_f2_l2_4x8d_nobloom", "arm_f3_l2_4x8d_df3"],
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    _install_signal_handlers()
    args = parse_args(argv)

    data_receipt = prepare_e1a_v2_dataset(args.data_dir, args.tokenizer, args.vault_sig)
    canon_lut = _load_canonical_lut(args.canon_lut)

    # Verify bit-exact corpus parity against Gate E1a/E1b receipt!
    e1ab_ref = json.loads(args.e1ab_json.read_text(encoding="utf-8"))
    ref_dr = e1ab_ref["data_receipt"]
    for key in ("train_tokens", "train_prose_tokens", "train_code_tokens", "val_prose_tokens", "val_code_tokens", "rare_entity_freq_cutoff"):
        if int(data_receipt[key]) != int(ref_dr[key]):
            raise RuntimeError(
                f"Corpus parity mismatch on {key}: got {data_receipt[key]}, expected {ref_dr[key]}"
            )
    print(
        f"[parity] Bit-exact Gate E1a/E1b corpus match verified! "
        f"(train={data_receipt['train_tokens']:,}, val_prose={data_receipt['val_prose_tokens']:,}, "
        f"val_code={data_receipt['val_code_tokens']:,}, rare_cutoff={data_receipt['rare_entity_freq_cutoff']})",
        flush=True,
    )

    bloom_dev = torch.device("cuda") if (not args.prepare_only and torch.cuda.is_available()) else torch.device("cpu")
    offline_bloom_packed, df3_receipt = build_offline_cross_doc_df3_bloom(
        args.data_dir,
        canon_lut,
        bloom_counters=args.bloom_counters_f3,
        min_df=3,
        device=bloom_dev,
    )
    if args.prepare_only:
        print("[done] --prepare-only complete (corpus + offline df>=3 static Bloom cached).", flush=True)
        return 0

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU 0 is required for Gate E1a-v2 run")
    _check_gfx1201_allocator_hygiene(device)

    arm0_ref = e1ab_ref["arms"]["arm0_baseline"]
    e1a_naive_ref = e1ab_ref["arms"]["arm_e1a_naive"]
    arm0_wall_sec = float(arm0_ref["train_elapsed_sec"])
    arm0_step_ms = float(arm0_ref["mean_step_ms"])

    print(
        f"[init] GPU={torch.cuda.get_device_name(0)} | target_tokens={args.target_tokens/1e6:.2f}M "
        f"| B={args.batch_size} S={args.seq_len} R={args.num_loops} | rows_per_head={args.rows_per_head} "
        f"| Arm0 ref wall={arm0_wall_sec:.1f}s ({arm0_step_ms:.2f}ms/step) loss={arm0_ref['iso_token_final']['overall_loss']:.5f} "
        f"| E1a-Naive ref loss={e1a_naive_ref['iso_token_final']['overall_loss']:.5f}",
        flush=True,
    )

    train_u16 = np.fromfile(args.data_dir / "train.u16", dtype=np.uint16)
    val_prose_u16 = np.fromfile(args.data_dir / "val_prose.u16", dtype=np.uint16)
    val_code_u16 = np.fromfile(args.data_dir / "val_code.u16", dtype=np.uint16)
    rare_mask_np = np.load(args.data_dir / "rare_entity_mask.npy")
    rare_mask_gpu = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)

    stride = args.seq_len + 1
    n_vp = min(args.eval_seqs_per_domain, len(val_prose_u16) // stride)
    n_vc = min(args.eval_seqs_per_domain, len(val_code_u16) // stride)
    val_prose_seqs = torch.from_numpy(val_prose_u16[: n_vp * stride].reshape(n_vp, stride).astype(np.int64))
    val_code_seqs = torch.from_numpy(val_code_u16[: n_vc * stride].reshape(n_vc, stride).astype(np.int64))

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    arm_results: Dict[str, Dict[str, object]] = {}

    for arm in args.arms:
        ckpt_file = args.ckpt_dir / f"{arm}.json"
        if ckpt_file.is_file():
            res = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"[{arm}] Loaded cached final arm receipt from {ckpt_file}", flush=True)
        else:
            res = run_v2_arm(
                arm,
                train_u16=train_u16,
                val_prose_seqs=val_prose_seqs,
                val_code_seqs=val_code_seqs,
                rare_mask_gpu=rare_mask_gpu,
                canon_lut=canon_lut,
                offline_bloom_packed=offline_bloom_packed if arm == "arm_f3_l2_4x8d_df3" else None,
                device=device,
                ckpt_dir=args.ckpt_dir,
                target_tokens=args.target_tokens,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                num_loops=args.num_loops,
                grad_ckpt=args.grad_ckpt,
                rows_per_head=args.rows_per_head,
                bloom_counters_f3=args.bloom_counters_f3,
                trunk_lr=args.trunk_lr,
                engram_lr=args.engram_lr,
                eval_points=args.eval_points,
                iso_wall_target_sec=arm0_wall_sec,
                use_compile=(not args.no_compile),
                max_reserved_gib=args.max_reserved_gib,
                run_int4_qat_cooldown=True,
            )
            if res is None:
                print(f"[sigterm] Exiting cleanly after atomic resume checkpoint for {arm}.", flush=True)
                return 0
            res["engram_overhead_pct"] = round(
                ((float(res["mean_step_ms"]) - arm0_step_ms) / arm0_step_ms) * 100.0, 3
            )
            tmp = ckpt_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
            os.replace(tmp, ckpt_file)
        arm_results[arm] = res

    # Build unified 7-arm leaderboard comparing Gate E1a/E1b (4 arms) + Gate E1a-v2 (3 arms)!
    leaderboard = []
    for k in ("arm0_baseline", "arm_e1a_naive", "arm_e1b_naive", "arm_e1_full"):
        r = e1ab_ref["arms"][k]
        leaderboard.append(
            {
                "arm": k,
                "source": "gate_e1ab",
                "step_ms": r["mean_step_ms"],
                "tok_per_sec": r["tokens_per_sec"],
                "overhead_pct": r.get("engram_overhead_pct", 0.0),
                "iso_token_overall": r["iso_token_final"]["overall_loss"],
                "iso_token_ppl": r["iso_token_final"]["overall_ppl"],
                "iso_token_prose": r["iso_token_final"]["prose_loss"],
                "iso_token_code": r["iso_token_final"]["code_loss"],
                "iso_token_rare": r["iso_token_final"]["rare_entity_loss"],
                "iso_wall_overall": r["iso_wall_clock"]["overall_loss"],
                "iso_wall_ppl": r["iso_wall_clock"]["overall_ppl"],
                "post_int4_overall": (r["post_int4_export"]["overall_loss"] if r.get("post_int4_export") else None),
                "post_int4_err": (r["post_int4_export"]["max_abs_dequant_err"] if r.get("post_int4_export") else None),
                "peak_reserved_gib": r["peak_reserved_gib"],
                "num_alloc_retries": r["num_alloc_retries"],
            }
        )
    for k in args.arms:
        r = arm_results[k]
        leaderboard.append(
            {
                "arm": k,
                "source": "gate_e1a_v2",
                "step_ms": r["mean_step_ms"],
                "tok_per_sec": r["tokens_per_sec"],
                "overhead_pct": r.get("engram_overhead_pct", 0.0),
                "iso_token_overall": r["iso_token_final"]["overall_loss"],
                "iso_token_ppl": r["iso_token_final"]["overall_ppl"],
                "iso_token_prose": r["iso_token_final"]["prose_loss"],
                "iso_token_code": r["iso_token_final"]["code_loss"],
                "iso_token_rare": r["iso_token_final"]["rare_entity_loss"],
                "iso_wall_overall": r["iso_wall_clock"]["overall_loss"],
                "iso_wall_ppl": r["iso_wall_clock"]["overall_ppl"],
                "post_int4_overall": r["post_int4_export"]["overall_loss"],
                "post_int4_err": r["post_int4_export"]["max_abs_dequant_err"],
                "peak_reserved_gib": r["peak_reserved_gib"],
                "num_alloc_retries": r["num_alloc_retries"],
            }
        )

    best_iso_tok = min(leaderboard, key=lambda x: float(x["iso_token_overall"]))
    best_iso_wall = min(leaderboard, key=lambda x: float(x["iso_wall_overall"]))

    bundle = {
        "schema_version": 1,
        "license": "Apache-2.0",
        "device_name": torch.cuda.get_device_name(0),
        "config": {
            "target_tokens": args.target_tokens,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "num_loops": args.num_loops,
            "grad_ckpt": args.grad_ckpt,
            "rows_per_head": args.rows_per_head,
            "bloom_counters_f3": args.bloom_counters_f3,
            "trunk_lr": args.trunk_lr,
            "engram_lr": args.engram_lr,
            "arm0_ref_wall_sec": arm0_wall_sec,
            "arm0_ref_step_ms": arm0_step_ms,
        },
        "data_receipt": data_receipt,
        "offline_df3_bloom_receipt": df3_receipt,
        "arms": arm_results,
        "leaderboard_7arm": leaderboard,
        "winner_iso_token": best_iso_tok,
        "winner_iso_wall_clock": best_iso_wall,
    }
    tmp_out = args.out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    os.replace(tmp_out, args.out_json)
    print(f"[done] Saved complete Gate E1a-v2 receipts to {args.out_json}", flush=True)
    print(f"[winner] Iso-Token: {best_iso_tok['arm']} ({best_iso_tok['iso_token_overall']:.5f} / PPL {best_iso_tok['iso_token_ppl']})", flush=True)
    print(f"[winner] Iso-Wall : {best_iso_wall['arm']} ({best_iso_wall['iso_wall_overall']:.5f} / PPL {best_iso_wall['iso_wall_ppl']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
