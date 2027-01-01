# SPDX-License-Identifier: Apache-2.0
"""100% CPU-Only Verification Suite for Core0-500M 5.0B Milestone Toolkit & Phase-2 Upgrades.

Runs strictly on CPU (CUDA/HIP/ROCR_VISIBLE_DEVICES="", HSA_ENABLE_COREDUMP=0) and verifies:
  1. Backward-compatible loading of an unmodified Phase-1 checkpoint with exact 0.0 diff at
     step 0 when zero-init Loop-Phase AdaRMSNorm (<0.1M params on Core0-500M) + existing
     Prelude Anchor reuse (`loop_inject_anchor_mode` in {"e0", "h_prelude", "off"}) +
     Post-Loop RMS Clamp are enabled (plus non-zero step-0 gradients, zero duplicate anchor).
  2. Cross-Document Isolation Test: hold Doc B constant while changing preceding Doc A
     ([Doc A1, EOS, BOS, Doc B] vs [Doc A2, EOS, BOS, Doc B]) and assert 100% invariance
     (diff == 0) on Doc B logits, Engram activations, AND all 4 n-gram lookback admission
     masks; plus hard-zero <lat_slot> masking on S3-1B Engram & text CAST user-turn centering.
  3. Two-Pass Parallel Committed Final-Loop KV + Truncated BPTT (k=4) across
     R in {1, 2, 4, 8, 16} (0 NaNs, exact 2+4+2 = 8 fixed KV layers, R=1 exact parity,
     heterogeneous per-token R_t), PLUS Two-Pass Parallel Teacher-Commit vs Exact Sequential
     Committed-KV discrepancy measurement and Future-Token Perturbation zero-causal-leak test.
  4. Single Global FP32 Energy-Conserving Bus Mixer trunk-RMS conservation +
     unit_rms_norm_no_affine sidecar tap reads + Once-Per-Token Lifecycle Taps (fires once
     per token at R=1 AND R=16!).
  5. Surgical 5.0B hygiene: AdamW wd=0.0 on embed_tokens/norms/AdaRMS/1D, hardened
     --reset-unused-abi-tokens protecting active BOS/EOS/chat IDs & count>0 IDs (tied LM head),
     Bloom_v1 | Bloom_v2 union filter, and Engram dropout.
  6. 2-rank gloo Phase-1 -> Gate 2 optimizer/per-ID ABI audit -> export_5b_pilot_base.py
     (immutable raw 5.0B SHA-256 verification + matched raw_5b & pilot_base dev_locked
     receipts + provenance_manifest.json) -> 4-rank gloo load inside train_sidecar_pack.py
     with active 4-way sharded S3-1B Tier-1 Engram verified + gate_r_loop_ab.py!
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_COREDUMP"] = "0"

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _THIS_DIR.parent
_REPO_ROOT = _CORE0_LAB_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.bus_tokens import (
    CONTROL_BLOCK_START,
    TOK_BOS,
    TOK_EOS,
    TOK_LAT_SLOT,
)
from core0_lab.m3_train.arm_f3_bloom import (
    BLOOM_SEED_BASES,
    ORDER_NAMES,
    Static1BitBloomAdmissionFilter,
    build_arm_f3_tier1_engram_from_bloom,
    union_arm_f3_bloom_binaries,
    write_arm_f3_bloom_binary,
)
from core0_lab.m3_train.diag_5b_carbon_gates import (
    load_core0_checkpoint_universal,
    merge_two_rank_engram_shards,
    run_all_4_carbon_gates,
)
from core0_lab.m3_train.export_5b_pilot_base import (
    export_portable_frozen_checkpoint,
    package_hf_pilot_bundle,
    run_pilot_cooldown_fork,
)
from core0_lab.m3_train.gate_r_loop_ab import run_gate_r_loop_ab
from core0_lab.m3_train.run_core0_500m_m3 import (
    PROTECTED_ACTIVE_CONTROL_IDS,
    reset_unused_abi_tokens_in_trunk_and_optimizer,
)
from core0_lab.pack_forge.engram_multihead import (
    EngramConfig,
    MultiHeadEngramTable,
    hash_ngram_keys,
)
from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    LoopPhaseAdaRMSModulator,
    TrunkConfig,
    chunked_factorized_ce_loss,
)
from core0_lab.rdna4_speedup.phase0_lossless import (
    FusedQKVGateUpAdapter,
    HeadParallelArmF3Engram,
)
from core0_lab.rdna4_speedup.phase1_fp8_muon import (
    SubspaceSplitMuon,
    partition_trunk_for_muon,
)
from core0_lab.tandem_wsd.bus_v31 import (
    BusV31Config,
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    GlobalEnergyConservingBusMixer,
    StaticMultiPackBusDispatcher,
    create_arm_f3_trunk_config,
    energy_conserving_bus_mix,
    unit_rms_norm_no_affine,
)
from core0_lab.tandem_wsd.wsd_trainer import build_decay_param_groups_named

TOKENIZER_PATH = _CORE0_LAB_DIR / "tokenizer_64k" / "core0_64k_tokenizer.json"
TRAINER_SCRIPT = _THIS_DIR / "run_core0_500m_m3.py"
SIDECAR_SCRIPT = _CORE0_LAB_DIR / "sidecar_forge" / "train_sidecar_pack.py"


def _make_synthetic_shard_tree(root: Path, *, vocab_size: int = 65_536) -> Path:
    """Create tiny valid uint16 M3 shards (4 pillars + dev_locked) with embedded <eod> tokens."""
    rng = np.random.default_rng(12345)
    for split_name, sub_dir in (("train", root / "train"), ("dev_locked", root / "dev_locked")):
        sub_dir.mkdir(parents=True, exist_ok=True)
    pillars = ("prose", "programming", "stem", "universal_core")
    for p_idx, pillar in enumerate(pillars):
        p_dir = root / "train" / pillar
        p_dir.mkdir(parents=True, exist_ok=True)
        # 24 intact docs of length 48 tokens each -> 1,152 tokens/pillar (plenty for 2-rank & 4-rank!)
        toks_list: List[int] = []
        offs_list: List[int] = [0]
        for d in range(24):
            body = rng.integers(10, min(vocab_size - 100, 4096), size=(46,), dtype=np.int64).tolist()
            doc = [TOK_BOS if TOK_BOS < vocab_size else 1] + body + [TOK_EOS if TOK_EOS < vocab_size else 2]
            toks_list.extend(doc)
            offs_list.append(len(toks_list))
        arr = np.asarray(toks_list, dtype=np.uint16)
        arr.tofile(p_dir / "shard_00000.u16")
        np.asarray(offs_list, dtype=np.uint64).tofile(p_dir / "shard_00000.doc_offsets.u64")

        # Matching dev_locked pillar
        val_toks: List[int] = []
        val_offs: List[int] = [0]
        for d in range(12):
            body = rng.integers(10, min(vocab_size - 100, 4096), size=(46,), dtype=np.int64).tolist()
            doc = [TOK_BOS if TOK_BOS < vocab_size else 1] + body + [TOK_EOS if TOK_EOS < vocab_size else 2]
            val_toks.extend(doc)
            val_offs.append(len(val_toks))
        np.asarray(val_toks, dtype=np.uint16).tofile(root / "dev_locked" / f"val_{pillar}.u16")
        np.asarray(val_offs, dtype=np.uint64).tofile(root / "dev_locked" / f"val_{pillar}.doc_offsets.u64")
    return root


class TestPhase2UpgradesCPU(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Backward-Compatible Phase-1 Loading (Exact 0.0 Diff at Step 0!)
    # ------------------------------------------------------------------
    def test_01_phase1_checkpoint_exact_zero_diff_on_phase2_trunk(self) -> None:
        # Verify < 0.1M param budget on Core0-500M geometry (H=2304, n_core=4)
        mod_500m = LoopPhaseAdaRMSModulator(hidden_size=2_304, num_blocks=4)
        n_adarms_500m = sum(p.numel() for p in mod_500m.parameters())
        self.assertLess(n_adarms_500m, 100_000, f"AdaRMSNorm params {n_adarms_500m} >= 0.1M!")
        self.assertEqual(n_adarms_500m, 4 * 4 * 2_304 * 2)

        torch.manual_seed(77)
        cfg_p1 = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        trunk_p1 = Core0LoopedTrunk(cfg_p1)
        trunk_p1.eval()

        cfg_p2 = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg_p2.use_loop_phase_adarms = True
        cfg_p2.loop_inject_anchor_mode = "e0"
        cfg_p2.post_loop_rms_clamp = 8.0
        trunk_p2 = Core0LoopedTrunk(cfg_p2)
        # Confirm NO redundant duplicate prelude_anchor_proj was added (reuses existing _loop_inject!)
        self.assertFalse(hasattr(trunk_p2, "prelude_anchor_proj"))
        missing, unexpected = trunk_p2.load_phase1_state_dict(
            trunk_p1.state_dict(), allow_phase2_missing=True
        )
        self.assertEqual(unexpected, [])
        self.assertTrue(all(k.startswith("loop_phase_adarms.") for k in missing))
        trunk_p2.eval()

        x = torch.randint(0, cfg_p1.vocab_size, (2, 16), dtype=torch.int64)
        e_t1 = torch.randn(2, 16, cfg_p1.engram_dim)
        with torch.no_grad():
            logits_p1 = trunk_p1.forward_logits(x, num_loops=2, e_tier1=e_t1)
            logits_p2 = trunk_p2.forward_logits(x, num_loops=2, e_tier1=e_t1)
        max_diff = float((logits_p1 - logits_p2).abs().max().item())
        self.assertEqual(max_diff, 0.0, f"Expected exact 0.0 step-0 diff, got {max_diff}")

        # Verify existing _loop_inject cleanly supports "h_prelude" and "off" modes with zero extra params
        with torch.no_grad():
            trunk_p2.config.loop_inject_anchor_mode = "h_prelude"
            logits_hpre = trunk_p2.forward_logits(x, num_loops=2, e_tier1=e_t1)
            trunk_p2.config.loop_inject_anchor_mode = "off"
            logits_off = trunk_p2.forward_logits(x, num_loops=2, e_tier1=e_t1)
            trunk_p2.config.loop_inject_anchor_mode = "e0"
        self.assertTrue(bool(torch.isfinite(logits_hpre).all().item()))
        self.assertTrue(bool(torch.isfinite(logits_off).all().item()))
        self.assertGreater(float((logits_hpre - logits_p1).abs().max().item()), 1e-5)
        self.assertGreater(float((logits_off - logits_p1).abs().max().item()), 1e-5)

        # Verify step-0 backward delivers non-zero gradients to zero-init AdaRMSNorm & existing Prelude Anchor!
        trunk_p2.train()
        u_out, _ = trunk_p2.forward_hidden(x, num_loops=2, e_tier1=e_t1)
        loss = chunked_factorized_ce_loss(u_out, trunk_p2.embed_tokens.weight, x, chunk_size=16)
        loss.backward()
        adarms_grad_norm = sum(
            float(p.grad.abs().sum().item())
            for p in trunk_p2.loop_phase_adarms.parameters()
            if p.grad is not None
        )
        winj_grad_norm = float(trunk_p2.w_inj.weight.grad.abs().sum().item())
        gate_grad_norm = float(trunk_p2.loop_gate_up.weight.grad.abs().sum().item())
        self.assertGreater(adarms_grad_norm, 0.0)
        self.assertGreater(winj_grad_norm, 0.0)
        self.assertGreater(gate_grad_norm, 0.0)

    # ------------------------------------------------------------------
    # 2. Cross-Document Isolation Test ([Doc A1, EOS, BOS, Doc B] vs
    #    [Doc A2, EOS, BOS, Doc B]) + <lat_slot> Hard-Zero Masking
    # ------------------------------------------------------------------
    def test_02_cross_doc_isolation_and_lat_slot_hard_zero(self) -> None:
        torch.manual_seed(101)
        vocab = 256
        bos_id = 249
        eod_id = 250
        lat_id = 251
        cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg.vocab_size = vocab
        cfg.eod_token_id = eod_id
        cfg.lat_slot_token_id = lat_id
        cfg.use_loop_phase_adarms = True
        trunk = Core0LoopedTrunk(cfg)
        trunk.eval()

        # Non-zero Engram table with all-admitting Bloom so any cross-doc n-gram leak is visible!
        ecfg = EngramConfig(
            tier=1,
            vocab_size=vocab,
            num_heads=4,
            head_dim=8,
            rows_per_head=128,
            bloom_counters=64,
            bloom_hashes=1,
            bloom_threshold=1,
            init_mode="small_ternary",
        )
        eng = MultiHeadEngramTable(ecfg)
        for name in eng.ORDER_NAMES:
            eng.bloom_filters[name] = Static1BitBloomAdmissionFilter(
                num_slots=64, num_hashes=1, seed_base=BLOOM_SEED_BASES[0], bits_u8=torch.full((8,), 0xFF, dtype=torch.uint8)
            )
        eng.eval()

        # Explicit Cross-Document Isolation pair:
        #   seq_a = [Doc A1 (7 toks), EOS, BOS, Doc B (7 toks)]
        #   seq_b = [Doc A2 (7 toks), EOS, BOS, Doc B (7 toks)]
        # Doc B span (including its leading BOS) starts at index 8 (positions 8..15).
        doc_a1 = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
        doc_a2 = torch.tensor([99, 98, 97, 96, 95, 94, 93], dtype=torch.int64)
        doc_b = torch.tensor([bos_id, 11, 22, 33, 44, 55, 66, 77], dtype=torch.int64)
        seq_a = torch.cat([doc_a1, torch.tensor([eod_id]), doc_b]).unsqueeze(0)
        seq_b = torch.cat([doc_a2, torch.tensor([eod_id]), doc_b]).unsqueeze(0)

        with torch.no_grad():
            # (2a) Verify Engram lookback admission masks & keys on Doc B (pos 8..15) are 100% invariant!
            seg_a = eng._build_ngram_segment_ids(seq_a, eod_token_id=eod_id)
            seg_b = eng._build_ngram_segment_ids(seq_b, eod_token_id=eod_id)
            ok_a = eng._extract_order_keys(seq_a, segment_ids=seg_a)
            ok_b = eng._extract_order_keys(seq_b, segment_ids=seg_b)
            for order_name in eng.ORDER_NAMES:
                keys_a, mask_a = ok_a[order_name]
                keys_b, mask_b = ok_b[order_name]
                adm_a = eng.bloom_filters[order_name].is_admitted(keys_a) & mask_a
                adm_b = eng.bloom_filters[order_name].is_admitted(keys_b) & mask_b
                # Lookback admission mask on Doc B must be bit-identical!
                self.assertTrue(
                    torch.equal(mask_a[:, 8:], mask_b[:, 8:]),
                    f"Order {order_name} valid_mask differed on Doc B!",
                )
                self.assertTrue(
                    torch.equal(adm_a[:, 8:], adm_b[:, 8:]),
                    f"Order {order_name} admission mask differed on Doc B!",
                )
                # At pos 8 (first token of Doc B, BOS), NO n-gram may look back into Doc A!
                self.assertFalse(bool(adm_a[0, 8].item()), f"{order_name} leaked across <eod> at Doc B pos 0!")
                # Every admitted position on Doc B must have the exact same hashed n-gram key!
                admitted_b = adm_a[:, 8:]
                self.assertTrue(
                    torch.equal(keys_a[:, 8:][admitted_b], keys_b[:, 8:][admitted_b]),
                    f"Order {order_name} hashed keys differed on admitted Doc B positions!",
                )
            # Check exact lookback offsets at Doc B positions 0, 1, 2 (indices 8, 9, 10):
            # pos 9 (idx 9): bigram valid (pos 8->9), skip_bigram_1/trigram/skip_bigram_2 FALSE
            self.assertTrue(bool(ok_a["bigram"][1][0, 9].item()))
            self.assertFalse(bool(ok_a["skip_bigram_1"][1][0, 9].item()))
            self.assertFalse(bool(ok_a["trigram"][1][0, 9].item()))
            self.assertFalse(bool(ok_a["skip_bigram_2"][1][0, 9].item()))
            # pos 10 (idx 10): bigram/skip_bigram_1/trigram valid, skip_bigram_2 FALSE
            self.assertTrue(bool(ok_a["trigram"][1][0, 10].item()))
            self.assertFalse(bool(ok_a["skip_bigram_2"][1][0, 10].item()))

            # (2b) Falsifiability: WITHOUT eod reset, Doc B Engram activations DO differ!
            ea_leak = eng(seq_a, update_bloom=False, eod_token_id=None)
            eb_leak = eng(seq_b, update_bloom=False, eod_token_id=None)
            self.assertGreater(float((ea_leak[:, 8:11] - eb_leak[:, 8:11]).abs().max().item()), 1e-4)

            # WITH eod_token_id reset: EXACT 0.0 cross-doc leak on ALL Doc B Engram activations!
            ea_clean = eng(seq_a, update_bloom=False, eod_token_id=eod_id)
            eb_clean = eng(seq_b, update_bloom=False, eod_token_id=eod_id)
            self.assertEqual(float((ea_clean[:, 8:] - eb_clean[:, 8:]).abs().max().item()), 0.0)

            # (2c) Falsifiability: WITHOUT eod_doc_masking, Doc B trunk logits DO differ!
            la_leak = trunk.forward_logits(seq_a, num_loops=2, e_tier1=ea_clean, eod_doc_masking=False)
            lb_leak = trunk.forward_logits(seq_b, num_loops=2, e_tier1=eb_clean, eod_doc_masking=False)
            self.assertGreater(float((la_leak[:, 8:] - lb_leak[:, 8:]).abs().max().item()), 1e-4)

            # WITH eod_doc_masking: EXACT 0.0 cross-doc leak on Doc B LOGITS across unfolded,
            # Two-Pass Parallel Committed-KV, AND Sequential Committed-KV!
            for mode in ("unfolded", "parallel_committed", "sequential_committed"):
                if mode == "unfolded":
                    la = trunk.forward_logits(seq_a, num_loops=2, e_tier1=ea_clean, use_committed_kv=False, eod_doc_masking=True)
                    lb = trunk.forward_logits(seq_b, num_loops=2, e_tier1=eb_clean, use_committed_kv=False, eod_doc_masking=True)
                elif mode == "parallel_committed":
                    la = trunk.forward_logits(seq_a, num_loops=2, e_tier1=ea_clean, use_committed_kv=True, eod_doc_masking=True)
                    lb = trunk.forward_logits(seq_b, num_loops=2, e_tier1=eb_clean, use_committed_kv=True, eod_doc_masking=True)
                else:
                    ua, _, _ = trunk.forward_sequential_committed_kv(seq_a, num_loops=2, e_tier1=ea_clean, eod_doc_masking=True)
                    ub, _, _ = trunk.forward_sequential_committed_kv(seq_b, num_loops=2, e_tier1=eb_clean, eod_doc_masking=True)
                    la = F.linear(ua, trunk.embed_tokens.weight)
                    lb = F.linear(ub, trunk.embed_tokens.weight)
                logit_diff = float((la[:, 8:] - lb[:, 8:]).abs().max().item())
                self.assertEqual(
                    logit_diff, 0.0,
                    f"Cross-doc logit leak detected in {mode}: max_diff={logit_diff}",
                )

            # Verify <lat_slot> hard-zero on S3-1B Engram (both on <lat_slot> itself AND bridging skip/trigrams!)
            seq_lat1 = torch.tensor([[10, 20, lat_id, lat_id, 30, 40, 50]], dtype=torch.int64)
            seq_lat2 = torch.tensor([[90, 80, lat_id, lat_id, 30, 40, 50]], dtype=torch.int64)
            e_lat1 = eng(seq_lat1, update_bloom=False, lat_slot_token_id=lat_id)
            e_lat2 = eng(seq_lat2, update_bloom=False, lat_slot_token_id=lat_id)
            self.assertEqual(float(e_lat1[:, 2:4].abs().max().item()), 0.0)
            self.assertEqual(float((e_lat1[:, 4:] - e_lat2[:, 4:]).abs().max().item()), 0.0)

            # Verify <lat_slot> hard-zero exclusion in text CAST user-turn mean-centering!
            router = CausalTurnCastRouter(hidden_size=cfg.hidden_size, num_packs=3)
            h0_clean = torch.randn(1, 20, cfg.hidden_size)
            lat_mask = torch.zeros(1, 20, dtype=torch.bool)
            lat_mask[:, :16] = True  # 80% of tokens are visual <lat_slot> carriers!
            h0_poison = h0_clean.clone()
            h0_poison[:, :16] = 1e4  # Extreme adversarial visual activation!
            turn_ids = torch.zeros(1, 20, dtype=torch.int64)
            is_user = torch.ones(1, 20, dtype=torch.bool)

            m_clean, _, _, _ = router.pool_user_turns_raw(h0_clean, turn_ids, is_user, lat_slot_mask=lat_mask)
            m_poison, _, _, _ = router.pool_user_turns_raw(h0_poison, turn_ids, is_user, lat_slot_mask=lat_mask)
            self.assertEqual(float((m_clean - m_poison).abs().max().item()), 0.0)
            w_clean, _ = router(h0_clean, turn_ids, is_user, lat_slot_mask=lat_mask)
            w_poison, _ = router(h0_poison, turn_ids, is_user, lat_slot_mask=lat_mask)
            self.assertEqual(float((w_clean - w_poison).abs().max().item()), 0.0)

    # ------------------------------------------------------------------
    # 3. Two-Pass Committed Final-Loop KV + Truncated BPTT across R in {1,2,4,8,16}
    # ------------------------------------------------------------------
    def test_03_committed_kv_and_truncated_bptt_r1_to_r16(self) -> None:
        torch.manual_seed(202)
        cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg.use_loop_phase_adarms = True
        cfg.loop_inject_anchor_mode = "e0"
        cfg.post_loop_rms_clamp = 4.0
        cfg.committed_final_kv = True
        cfg.truncated_bptt_k = 4
        cfg.use_lifecycle_taps = True
        trunk = Core0LoopedTrunk(cfg)

        x = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.int64)
        y = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.int64)
        e_t1 = torch.randn(2, 12, cfg.engram_dim)

        for r in (1, 2, 4, 8, 16):
            trunk.zero_grad(set_to_none=True)
            u_out, _, diag = trunk.forward_hidden(
                x,
                num_loops=r,
                e_tier1=e_t1,
                use_committed_kv=True,
                truncated_bptt_k=4,
                use_lifecycle_taps=True,
                return_diagnostics=True,
            )
            self.assertTrue(bool(torch.isfinite(u_out).all().item()), f"Non-finite output at R={r}")
            self.assertEqual(diag["kv_layer_count"], 8, f"Expected 8 fixed KV layers at R={r}")
            self.assertEqual(len(diag["per_loop_rms"]), r)
            expected_grad_start = max(0, r - 4)
            self.assertEqual(diag["grad_start_loop"], expected_grad_start)

            loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, y, chunk_size=12)
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()
            for name, p in trunk.named_parameters():
                if p.grad is not None:
                    self.assertTrue(
                        bool(torch.isfinite(p.grad).all().item()),
                        f"Non-finite grad on {name} at R={r}",
                    )

        # Verify exact R=1 parity across unfolded, parallel Committed-KV, and sequential Committed-KV!
        trunk.eval()
        with torch.no_grad():
            u_unf, _ = trunk.forward_hidden(x, num_loops=1, e_tier1=e_t1, use_committed_kv=False)
            u_par, _, d_par = trunk.forward_hidden(x, num_loops=1, e_tier1=e_t1, use_committed_kv=True, return_diagnostics=True)
            u_seq, _, d_seq = trunk.forward_sequential_committed_kv(x, num_loops=1, e_tier1=e_t1)
            self.assertEqual(d_par["kv_layer_count"], 8)
            self.assertEqual(d_seq["kv_layer_count"], 8)
            self.assertLess(float((u_unf - u_par).abs().max().item()), 1e-5)
            self.assertLess(float((u_unf - u_seq).abs().max().item()), 1e-5)

            # Verify heterogeneous per-token R_t in sequential Committed-KV keeps strictly 8 KV layers!
            r_het = [1, 2, 8, 1, 4, 2, 16, 1, 2, 4, 1, 8]
            u_het, _, d_het = trunk.forward_sequential_committed_kv(x, num_loops=r_het, e_tier1=e_t1)
            self.assertTrue(bool(torch.isfinite(u_het).all().item()))
            self.assertEqual(d_het["kv_layer_count"], 8)
            self.assertEqual(d_het["cached_seq_len"], 12)

    # ------------------------------------------------------------------
    # 3b. Two-Pass Parallel Teacher-Commit vs Exact Sequential Committed-KV
    #     Discrepancy Measurement + Future-Token Perturbation Zero-Leak Test
    # ------------------------------------------------------------------
    def test_03b_two_pass_vs_sequential_committed_kv_and_zero_future_leak(self) -> None:
        torch.manual_seed(209)
        cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg.use_loop_phase_adarms = True
        cfg.loop_inject_anchor_mode = "e0"
        cfg.post_loop_rms_clamp = 6.0
        cfg.committed_final_kv = True
        trunk = Core0LoopedTrunk(cfg)
        # Give AdaRMSNorm small non-zero weights so loop-phase dynamics are active across R=1..16!
        with torch.no_grad():
            for p in trunk.loop_phase_adarms.parameters():
                p.normal_(0.0, 0.05)
        trunk.eval()

        seq_len = 16
        split_pos = 8
        x_base = torch.randint(1, cfg.vocab_size - 1, (2, seq_len), dtype=torch.int64)
        # Perturbed future: IDENTICAL prefix [:, :8], COMPLETELY DIFFERENT future [:, 8:]!
        x_fut_pert = x_base.clone()
        x_fut_pert[:, split_pos:] = (x_base[:, split_pos:] + 73) % (cfg.vocab_size - 2) + 1
        self.assertTrue(torch.equal(x_base[:, :split_pos], x_fut_pert[:, :split_pos]))
        self.assertFalse(torch.equal(x_base[:, split_pos:], x_fut_pert[:, split_pos:]))

        e_base = torch.randn(2, seq_len, cfg.engram_dim)
        e_fut_pert = e_base.clone()
        e_fut_pert[:, split_pos:] = torch.randn(2, seq_len - split_pos, cfg.engram_dim) * 5.0

        targets = x_base[:, 1:]
        receipt_rows: List[str] = []

        with torch.no_grad():
            for r in (1, 2, 4, 8, 16):
                # Two-Pass Parallel Teacher-Commit
                u_par, _, d_par = trunk.forward_hidden(
                    x_base, num_loops=r, e_tier1=e_base, use_committed_kv=True, return_diagnostics=True
                )
                logits_par = F.linear(u_par, trunk.embed_tokens.weight)

                # Exact Sequential Autoregressive Committed-KV
                u_seq, _, d_seq = trunk.forward_sequential_committed_kv(
                    x_base, num_loops=r, e_tier1=e_base
                )
                logits_seq = F.linear(u_seq, trunk.embed_tokens.weight)

                self.assertEqual(d_par["kv_layer_count"], 8)
                self.assertEqual(d_seq["kv_layer_count"], 8)
                self.assertTrue(bool(torch.isfinite(logits_par).all().item()))
                self.assertTrue(bool(torch.isfinite(logits_seq).all().item()))

                max_logit_diff = float((logits_par - logits_seq).abs().max().item())
                mean_logit_diff = float((logits_par - logits_seq).abs().mean().item())
                nll_par = float(
                    F.cross_entropy(
                        logits_par[:, :-1].reshape(-1, cfg.vocab_size), targets.reshape(-1)
                    ).item()
                )
                nll_seq = float(
                    F.cross_entropy(
                        logits_seq[:, :-1].reshape(-1, cfg.vocab_size), targets.reshape(-1)
                    ).item()
                )
                nll_abs_diff = abs(nll_par - nll_seq)

                # At R=1, Two-Pass Parallel and Exact Sequential Committed-KV MUST match tightly!
                if r == 1:
                    self.assertLess(max_logit_diff, 1e-5, f"R=1 parallel vs sequential diff={max_logit_diff}")
                    self.assertLess(nll_abs_diff, 1e-5, f"R=1 NLL diff={nll_abs_diff}")

                # Future-Token Perturbation Test: ZERO causal future leak into prefix [:, :8]!
                logits_par_pert = trunk.forward_logits(
                    x_fut_pert, num_loops=r, e_tier1=e_fut_pert, use_committed_kv=True
                )
                u_seq_pert, _, _ = trunk.forward_sequential_committed_kv(
                    x_fut_pert, num_loops=r, e_tier1=e_fut_pert
                )
                logits_seq_pert = F.linear(u_seq_pert, trunk.embed_tokens.weight)

                par_future_leak = float((logits_par[:, :split_pos] - logits_par_pert[:, :split_pos]).abs().max().item())
                seq_future_leak = float((logits_seq[:, :split_pos] - logits_seq_pert[:, :split_pos]).abs().max().item())
                # Sanity falsifiability: future slice [:, 8:] MUST differ!
                self.assertGreater(
                    float((logits_par[:, split_pos:] - logits_par_pert[:, split_pos:]).abs().max().item()),
                    1e-3,
                )
                self.assertLessEqual(
                    par_future_leak, 1e-5,
                    f"CAUSAL FUTURE LEAK in Two-Pass Parallel Committed-KV at R={r}: {par_future_leak}",
                )
                self.assertLessEqual(
                    seq_future_leak, 1e-5,
                    f"CAUSAL FUTURE LEAK in Sequential Committed-KV at R={r}: {seq_future_leak}",
                )
                receipt_rows.append(
                    f"R={r:2d}: max_logit_diff={max_logit_diff:.6f} mean_logit_diff={mean_logit_diff:.6f} "
                    f"nll_par={nll_par:.6f} nll_seq={nll_seq:.6f} |dNLL|={nll_abs_diff:.6f} "
                    f"par_future_leak={par_future_leak:.2e} seq_future_leak={seq_future_leak:.2e}"
                )

        print("\n[Committed-KV Parallel vs Sequential + Zero-Future-Leak Receipt]")
        for row in receipt_rows:
            print("  " + row)

    # ------------------------------------------------------------------
    # 4. Single Global FP32 Bus Mixer RMS Conservation + Lifecycle Taps
    # ------------------------------------------------------------------
    def test_04_energy_conserving_bus_mixer_and_once_per_token_lifecycle_taps(self) -> None:
        torch.manual_seed(303)
        h_trunk = torch.randn(2, 10, 64) * 2.5
        d1 = torch.randn(2, 10, 64) * 4.0
        d2 = torch.randn(2, 10, 64) * 4.0
        d3 = torch.randn(2, 10, 64) * 4.0
        bos_mask = torch.zeros(2, 10, dtype=torch.bool)
        bos_mask[:, 0] = True

        h_mixed = energy_conserving_bus_mix(
            h_trunk, [d1, d2, d3], weights=[0.5, 0.5, 1.0], tau_max=0.65, zero_mask=bos_mask
        )
        rms_in = torch.sqrt(h_trunk.float().pow(2).mean(dim=-1) + 1e-6)
        rms_out = torch.sqrt(h_mixed.float().pow(2).mean(dim=-1) + 1e-6)
        rel_err = float(((rms_out - rms_in).abs() / rms_in).max().item())
        self.assertLess(rel_err, 1e-5, f"Trunk RMS not conserved! rel_err={rel_err}")
        # BOS position must be bit-identical to h_trunk
        self.assertEqual(float((h_mixed[:, 0] - h_trunk[:, 0]).abs().max().item()), 0.0)
        # Zero deltas must be bit-identical to h_trunk
        h_zero = energy_conserving_bus_mix(h_trunk, [torch.zeros_like(d1)], tau_max=0.65)
        self.assertEqual(float((h_zero - h_trunk).abs().max().item()), 0.0)

        # Unit-RMS tap read scale invariance
        u1 = unit_rms_norm_no_affine(h_trunk)
        u2 = unit_rms_norm_no_affine(h_trunk * 17.3)
        self.assertLess(float((u1 - u2).abs().max().item()), 1e-5)
        self.assertLess(float((u1.pow(2).mean(dim=-1).sqrt() - 1.0).abs().max().item()), 1e-5)

        # Verify Once-Per-Token Lifecycle Taps fire EXACTLY ONCE per socket at BOTH R=1 AND R=16!
        cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg.use_lifecycle_taps = True
        cfg.committed_final_kv = True
        trunk = Core0LoopedTrunk(cfg)
        abi = cfg.to_bus_abi()
        sc_cfg = SidecarConfig(abi=abi, num_experts=4, top_k=1, d_ff=32)
        bus_cfg = BusV31Config(use_unit_rms_tap_read=True, enable_turn_jitter=False)
        sc = BusV31SidecarWrapper(DualHookMoESidecar(sc_cfg), bus_cfg, name="tap_counter_sc")
        mixer = GlobalEnergyConservingBusMixer(tau_core=0.50, tau_coda=0.65)

        call_counts: Dict[str, int] = {}
        orig_compute = sc.compute_socket_delta

        def _counting_compute(socket_name, *args, **kwargs):
            call_counts[socket_name] = call_counts.get(socket_name, 0) + 1
            return orig_compute(socket_name, *args, **kwargs)

        sc.compute_socket_delta = _counting_compute  # type: ignore[method-assign]
        x = torch.randint(0, cfg.vocab_size, (1, 8), dtype=torch.int64)
        for r in (1, 16):
            call_counts.clear()
            with torch.no_grad():
                u_out, _ = trunk.forward_hidden(
                    x, num_loops=r, sidecar=sc, bus_mixer=mixer, use_lifecycle_taps=True
                )
            self.assertTrue(bool(torch.isfinite(u_out).all().item()))
            self.assertEqual(
                call_counts,
                {"core_l2": 1, "core_l3": 1, "core_l4": 1, "coda_final": 1},
                f"Expected exactly 1 call per lifecycle tap at R={r}, got {call_counts}",
            )

    # ------------------------------------------------------------------
    # 5. Surgical 5.0B Hygiene: wd=0.0, ABI Reset, Bloom_v1 | Bloom_v2 Union
    # ------------------------------------------------------------------
    def test_05_hygiene_wd_zero_abi_reset_and_bloom_union(self) -> None:
        cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg.vocab_size = 65_536
        cfg.use_loop_phase_adarms = True
        cfg.loop_inject_anchor_mode = "e0"
        trunk = Core0LoopedTrunk(cfg)

        # Verify no_decay_embed_and_norms puts embed_tokens, RMSNorms, AdaRMSNorm, 1D into wd=0.0
        _, a_decay, a_nodecay = partition_trunk_for_muon(trunk, no_decay_embed_and_norms=True)
        nodecay_ids = {id(p) for p in a_nodecay}
        decay_ids = {id(p) for p in a_decay}
        self.assertIn(id(trunk.embed_tokens.weight), nodecay_ids)
        self.assertNotIn(id(trunk.embed_tokens.weight), decay_ids)
        for p in trunk.loop_phase_adarms.parameters():
            self.assertIn(id(p), nodecay_ids)
        for name, p in trunk.named_parameters():
            if "norm" in name.lower() or p.ndim < 2:
                self.assertIn(id(p), nodecay_ids)

        groups_named = build_decay_param_groups_named(
            list(trunk.named_parameters()), weight_decay=0.025, no_decay_embed_and_norms=True
        )
        wd0_ids = {id(p) for g in groups_named if g["weight_decay"] == 0.0 for p in g["params"]}
        self.assertIn(id(trunk.embed_tokens.weight), wd0_ids)

        # Simulate Phase-1 0.108x collapse across ALL 65,472..65,535 rows (including BOS 65,472 & EOS 65,473!)
        # + observed count>0 on slot 65,480, verifying active tokens are STRICTLY PROTECTED (tied LM head)!
        opt = SubspaceSplitMuon.from_trunk(
            trunk, muon_lr=0.002, muon_weight_decay=0.025, adamw_lr=6e-4, no_decay_embed_and_norms=True
        )
        with torch.no_grad():
            base_snapshot = trunk.embed_tokens.weight[:CONTROL_BLOCK_START].clone()
            trunk.embed_tokens.weight[CONTROL_BLOCK_START:65_536].mul_(0.108)
            protected_snapshot = trunk.embed_tokens.weight[CONTROL_BLOCK_START:65_481].clone()
            # Seed fake AdamW state on embed_tokens.weight
            opt._adamw.state[trunk.embed_tokens.weight] = {
                "step": torch.tensor(100.0),
                "exp_avg": torch.ones_like(trunk.embed_tokens.weight),
                "exp_avg_sq": torch.ones_like(trunk.embed_tokens.weight),
            }
        # Even if caller explicitly passes BOS/EOS + count>0 slot 65480 in allowlist_ids, they MUST be skipped!
        rec = reset_unused_abi_tokens_in_trunk_and_optimizer(
            trunk,
            opt,
            seed=2026,
            token_counts={65_480: 42},
        )
        self.assertTrue(rec["tied_embed_lm_head"])
        # 65,472..65,479 (8 PROTECTED_ACTIVE_CONTROL_IDS) + 65,480 (count=42) MUST be skipped -> 55 reset!
        self.assertEqual(rec["num_reset"], 65_536 - 65_481)
        self.assertIn(TOK_BOS, rec["protected_skipped_ids"])
        self.assertIn(TOK_EOS, rec["protected_skipped_ids"])
        self.assertIn(65_480, rec["protected_skipped_ids"])
        self.assertNotIn(TOK_BOS, rec["reset_token_ids"])
        self.assertNotIn(TOK_EOS, rec["reset_token_ids"])
        self.assertNotIn(65_480, rec["reset_token_ids"])
        self.assertTrue(rec["zeroed_adamw_moments"])
        self.assertGreater(rec["post_median_rms_ratio"], 0.75)
        # Base vocab AND protected active rows (65,472..65,480) MUST be bit-identical!
        self.assertTrue(torch.equal(trunk.embed_tokens.weight[:CONTROL_BLOCK_START], base_snapshot))
        self.assertTrue(torch.equal(trunk.embed_tokens.weight[CONTROL_BLOCK_START:65_481], protected_snapshot))
        # Reset ABI rows (65,481..65,535) have exact 0.0 AdamW moments while protected & base rows keep 1.0!
        st = opt._adamw.state[trunk.embed_tokens.weight]
        self.assertEqual(float(st["exp_avg"][65_481:65_536].abs().max().item()), 0.0)
        self.assertEqual(float(st["exp_avg_sq"][65_481:65_536].abs().max().item()), 0.0)
        self.assertEqual(float(st["exp_avg"][:65_481].min().item()), 1.0)
        # Also verify explicit allowlist_ids STILL refuses to reset BOS/EOS unless force_allow_protected=True
        rec_allow = reset_unused_abi_tokens_in_trunk_and_optimizer(
            trunk,
            opt,
            seed=2027,
            allowlist_ids=[TOK_BOS, TOK_EOS, 65_508],
        )
        self.assertEqual(rec_allow["reset_token_ids"], [65_508])
        self.assertEqual(rec_allow["protected_skipped_ids"], [TOK_BOS, TOK_EOS])
        self.assertTrue(torch.equal(trunk.embed_tokens.weight[CONTROL_BLOCK_START:65_481], protected_snapshot))

        # Verify Bloom_v1 | Bloom_v2 bitwise OR union
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            k_a = hash_ngram_keys((torch.tensor([10]), torch.tensor([20])), MultiHeadEngramTable.ORDER_SALTS[0])
            k_b = hash_ngram_keys((torch.tensor([30]), torch.tensor([40])), MultiHeadEngramTable.ORDER_SALTS[0])
            k_c = hash_ngram_keys((torch.tensor([50]), torch.tensor([60])), MultiHeadEngramTable.ORDER_SALTS[0])

            def _make_bloom_with_key(path: Path, key_t: torch.Tensor) -> None:
                flts: Dict[str, Static1BitBloomAdmissionFilter] = {}
                for o_idx, name in enumerate(ORDER_NAMES):
                    bits = torch.zeros(128, dtype=torch.uint8)  # 1024 slots
                    flt = Static1BitBloomAdmissionFilter(
                        num_slots=1024, num_hashes=3, seed_base=BLOOM_SEED_BASES[o_idx], bits_u8=bits
                    )
                    if name == "bigram":
                        for sd in flt.seeds:
                            from core0_lab.pack_forge.engram_multihead import _splitmix64_mix
                            pos = int((_splitmix64_mix(key_t ^ sd) & 1023).item())
                            flt.packed_bits[pos >> 3] |= (1 << (pos & 7))
                    flts[name] = flt
                write_arm_f3_bloom_binary(path, flts, min_df=3)

            b1 = td / "bloom_v1.bin"
            b2 = td / "bloom_v2.bin"
            _make_bloom_with_key(b1, k_a)
            _make_bloom_with_key(b2, k_b)
            _, u_flts = union_arm_f3_bloom_binaries([b1, b2])
            self.assertTrue(bool(u_flts["bigram"].is_admitted(k_a).item()))
            self.assertTrue(bool(u_flts["bigram"].is_admitted(k_b).item()))
            self.assertFalse(bool(u_flts["bigram"].is_admitted(k_c).item()))

            tbl, binfo = build_arm_f3_tier1_engram_from_bloom(
                vocab_size=256, rows_per_head=64, bloom_bin_path=b1, bloom_union_paths=[b2]
            )
            self.assertEqual(binfo["bloom_mode"], "static_1bit_offline_union")
            self.assertTrue(bool(tbl.bloom_filters["bigram"].is_admitted(k_a).item()))
            self.assertTrue(bool(tbl.bloom_filters["bigram"].is_admitted(k_b).item()))

    # ------------------------------------------------------------------
    # 6. 2-Rank Export -> 4-Rank Gloo Load Inside train_sidecar_pack.py
    #    (With Active S3-1B Tier-1 Engram Verified!) + Diag 4-Gate + Gate R-Loop
    # ------------------------------------------------------------------
    def test_06_2rank_export_to_4rank_gloo_sidecar_and_4gate_and_rloop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            shard_dir = _make_synthetic_shard_tree(td / "shards", vocab_size=65_536)
            ckpt_2r_dir = td / "ckpt_2rank"

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["HIP_VISIBLE_DEVICES"] = ""
            env["ROCR_VISIBLE_DEVICES"] = ""
            env["HSA_ENABLE_COREDUMP"] = "0"
            env["MASTER_ADDR"] = "127.0.0.1"

            # (A) Run 2-rank gloo Phase-1 (--phase0-fast --muon) -> sharded 2-rank S3-1B Engram -> canonical save!
            cmd_2r = [
                sys.executable, "-m", "torch.distributed.run",
                "--standalone", "--nnodes=1", "--nproc_per_node=2",
                "--master_port", "29641",
                str(TRAINER_SCRIPT),
                "--preset", "tiny_cpu_test",
                "--shard-dir", str(shard_dir),
                "--checkpoint-dir", str(ckpt_2r_dir),
                "--phase0-fast",
                "--muon",
                "--no-compile",
                "--force-cpu",
                "--micro-batch-size", "2",
                "--seq-len", "32",
                "--grad-accum-steps", "2",
                "--engram-rows-per-head", "128",
                "--max-steps", "2",
                "--phase2-start-tokens", "999999999",
                "--save-every-minutes", "0",
                "--log-every", "1",
            ]
            proc_2r = subprocess.run(cmd_2r, env=env, capture_output=True, text=True, timeout=240)
            self.assertEqual(
                proc_2r.returncode, 0,
                f"2-rank Phase-1 gloo failed:\nSTDOUT:\n{proc_2r.stdout}\nSTDERR:\n{proc_2r.stderr}",
            )
            latest_2r = ckpt_2r_dir / "latest"
            self.assertTrue((latest_2r / "trainer_state.pt").is_file())

            # Also verify explicit merge_two_rank_engram_shards helper bit-identically!
            trunk_u, eng_u, _ = load_core0_checkpoint_universal(latest_2r, device=torch.device("cpu"))
            self.assertIsNotNone(eng_u)
            hp_r0 = HeadParallelArmF3Engram.from_full_engram(
                eng_u, rank=0, world_size=2, create_dedicated_group=False
            )
            hp_r1 = HeadParallelArmF3Engram.from_full_engram(
                eng_u, rank=1, world_size=2, create_dedicated_group=False
            )
            merged_eng = merge_two_rank_engram_shards(
                hp_r0.state_dict(), hp_r1.state_dict(), eng_u.config
            )
            probe_ids = torch.randint(10, 200, (1, 16), dtype=torch.int64)
            with torch.no_grad():
                e_orig = eng_u(probe_ids, update_bloom=False)
                e_merg = merged_eng(probe_ids, update_bloom=False)
            self.assertEqual(float((e_orig - e_merg).abs().max().item()), 0.0)
            # Confirm Tier-1 Engram actually learned non-zero weights during 2-rank Phase-1!
            self.assertGreater(float(e_orig.abs().max().item()), 0.0)

            # (B) Run diag_5b_carbon_gates.py (all 4 Gates!) on the 2-rank checkpoint
            diag_rep = run_all_4_carbon_gates(
                ckpt_dir=latest_2r,
                shard_dir=shard_dir,
                tokenizer_path=TOKENIZER_PATH if TOKENIZER_PATH.is_file() else None,
                device_str="cpu",
                eval_seq_len=32,
                eval_batch_size=2,
                max_tokens_per_pillar=256,
                r_values=(1, 2, 4),
                seq_probe_len=16,
                seq_probe_windows=1,
                tasting_max_new_tokens=8,
                output_json=td / "diag_4gates.json",
                output_md=td / "diag_4gates.md",
            )
            self.assertTrue((td / "diag_4gates.json").is_file())
            self.assertTrue((td / "diag_4gates.md").is_file())
            self.assertIn(
                diag_rep["gate1_engram_off"]["decision"],
                {"KEEP_5B_DROPOUT_10PCT", "KEEP_5B_DROPOUT_15_20PCT", "CAUTION_BORDERLINE", "HALT_CONSIDER_RESTART"},
            )
            self.assertEqual(diag_rep["gate2_abi_norms_fertility"]["abi_token_audit"]["num_abi_slots"], 64)
            # Greppy Catch #2: verify per-ID counts/RMS/optimizer state & actual Muon/AdamW param-group audit!
            g2 = diag_rep["gate2_abi_norms_fertility"]
            opt_audit = g2["optimizer_param_group_audit"]
            self.assertTrue(opt_audit["available"])
            self.assertTrue(opt_audit["tied_embed_lm_head"])
            self.assertEqual(opt_audit["schema"], "subspace_split_muon_v1")
            self.assertGreater(len(opt_audit["muon_groups"]), 0)
            self.assertGreater(len(opt_audit["adamw_groups"]), 0)
            self.assertTrue(opt_audit["embed_tokens_optimizer_state_found"])
            self.assertIsNotNone(opt_audit["embed_tokens_param_group_wd"])
            per_id_map = {r["token_id"]: r for r in g2["abi_token_audit"]["per_id_stats"]}
            self.assertEqual(len(per_id_map), 64)
            self.assertTrue(per_id_map[TOK_BOS]["is_protected_active_token"])
            self.assertTrue(per_id_map[TOK_EOS]["is_protected_active_token"])
            self.assertGreater(per_id_map[TOK_BOS]["dev_input_count"], 0)
            self.assertGreater(per_id_map[TOK_EOS]["dev_target_count"], 0)
            self.assertIsNotNone(per_id_map[TOK_BOS]["optimizer_state"])
            if TOKENIZER_PATH.is_file():
                self.assertEqual(
                    set(diag_rep["gate2_abi_norms_fertility"]["multilingual_fertility"]["languages"].keys()),
                    {"EN", "pt-BR", "DE", "FR", "ES"},
                )
            self.assertEqual(
                diag_rep["gate4_r_loop_anchor"]["results_by_r"]["4"]["sequential_committed_kv"]["kv_layer_count"],
                8,
            )

            # (C) Run export_5b_pilot_base.py (immutable raw 5.0B snapshot + cosine-cooled fork +
            #     matched raw_5b/pilot_base dev_locked receipts + provenance_manifest.json +
            #     core0_500m_5b_frozen/ + neg_anchor_1b/ + dev_locked_eval/)
            raw_state_sha_before = hashlib.sha256((latest_2r / "trainer_state.pt").read_bytes()).hexdigest()
            export_root = td / "pilot_export"
            cooled_ckpt, cooldown_summary = run_pilot_cooldown_fork(
                source_ckpt_dir=latest_2r,
                shard_dir=shard_dir,
                fork_dir=export_root / "_cooldown_work",
                preset="tiny_cpu_test",
                cooldown_steps=2,
                grad_accum_steps=2,
                micro_batch_size=2,
                seq_len=32,
                engram_rows_per_head=128,
                use_muon=True,
                force_cpu=True,
            )
            frozen_dir = export_root / "core0_500m_5b_frozen"
            exp_res = export_portable_frozen_checkpoint(
                source_ckpt_dir=cooled_ckpt,
                raw_source_ckpt_dir=latest_2r,
                shard_dir=shard_dir,
                export_dir=frozen_dir,
                reset_abi_if_collapsed=True,
                cooldown_summary=cooldown_summary,
                eval_device_str="cpu",
                eval_seq_len=32,
                eval_batch_size=2,
                max_eval_tokens_per_pillar=128,
            )
            raw_state_sha_after = hashlib.sha256((latest_2r / "trainer_state.pt").read_bytes()).hexdigest()
            self.assertEqual(raw_state_sha_before, raw_state_sha_after, "Raw 5.0B snapshot was mutated!")
            self.assertTrue((frozen_dir / "trunk_bf16.safetensors").is_file())
            self.assertTrue((frozen_dir / "s3_1b_engram.pt").is_file())
            self.assertTrue((frozen_dir / "trainer_state.pt").is_file())
            self.assertTrue((frozen_dir / "config.json").is_file())
            self.assertTrue((frozen_dir / "raw_5b_dev_locked_receipt.json").is_file())
            self.assertTrue((frozen_dir / "pilot_base_dev_locked_receipt.json").is_file())
            self.assertTrue((frozen_dir / "provenance_manifest.json").is_file())
            self.assertTrue((frozen_dir / "manifest_sha256.json").is_file())

            # Greppy Catch #4: verify matched dev_locked scoring conventions & provenance_manifest.json!
            raw_rec = json.loads((frozen_dir / "raw_5b_dev_locked_receipt.json").read_text(encoding="utf-8"))
            pil_rec = json.loads((frozen_dir / "pilot_base_dev_locked_receipt.json").read_text(encoding="utf-8"))
            prov = json.loads((frozen_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(raw_rec["scoring_convention"], pil_rec["scoring_convention"])
            self.assertIsNotNone(raw_rec["metrics"]["overall_nll"])
            self.assertIsNotNone(pil_rec["metrics"]["overall_nll"])
            self.assertTrue(prov["raw_5b_snapshot"]["immutable_verified"])
            self.assertEqual(prov["raw_5b_snapshot"]["sha256_before"], raw_state_sha_before)
            self.assertEqual(prov["raw_5b_snapshot"]["sha256_after"], raw_state_sha_after)
            self.assertGreater(prov["cooldown_fork"]["actual_cooldown_tokens"], 0)
            self.assertTrue(prov["boundary_masking_contract"]["eod_doc_masking"])
            self.assertTrue(prov["boundary_masking_contract"]["tied_embed_lm_head"])
            self.assertIn("bloom_mode", prov["bloom_revision"])
            self.assertIsNotNone(prov["matched_dev_locked_comparison"]["delta_overall_nll"])

            # Verify every SHA-256 digest in manifest_sha256.json!
            manifest = json.loads((frozen_dir / "manifest_sha256.json").read_text(encoding="utf-8"))
            for fname, spec in manifest["files"].items():
                actual_sha = hashlib.sha256((frozen_dir / fname).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, spec["sha256"], f"SHA-256 mismatch on {fname}")

            bundle_res = package_hf_pilot_bundle(
                shard_dir=shard_dir,
                bundle_root=export_root,
                frozen_ckpt_dir=frozen_dir,
                neg_anchor_max_tokens=4096,
                copy_mode="copy",
            )
            self.assertGreater(bundle_res["neg_anchor_tokens"], 0)
            self.assertTrue((export_root / "neg_anchor_1b" / "neg_anchor_manifest.json").is_file())
            self.assertTrue((export_root / "dev_locked_eval" / "val_prose.u16").is_file())
            self.assertTrue((export_root / "bundle_sha256.json").is_file())

            # (D) Load exported core0_500m_5b_frozen/ inside 4-rank gloo train_sidecar_pack.py
            #     with ACTIVE 4-way sharded S3-1B Tier-1 Engram verified!
            sidecar_out = td / "sidecar_4rank_out"
            cmd_4r = [
                sys.executable, "-m", "torch.distributed.run",
                "--standalone", "--nnodes=1", "--nproc_per_node=4",
                "--master_port", "29642",
                str(SIDECAR_SCRIPT),
                "--pack-name", "pilot_4rank_verify",
                "--preset", "tiny_cpu_test",
                "--vocab-size", "65536",
                "--trunk-checkpoint", str(frozen_dir),
                "--domain-shard-dir", str(shard_dir / "train" / "programming"),
                "--neg-anchor-shard-dir", str(export_root / "neg_anchor_1b"),
                "--output-dir", str(sidecar_out),
                "--force-cpu",
                "--micro-batch-size", "1",
                "--grad-accum-steps", "2",
                "--seq-len", "32",
                "--max-steps", "2",
                "--require-tier1-engram",
                "--export-on-exit",
                "--allow-uncalibrated-export",
                "--log-every", "1",
            ]
            proc_4r = subprocess.run(cmd_4r, env=env, capture_output=True, text=True, timeout=240)
            self.assertEqual(
                proc_4r.returncode, 0,
                f"4-rank gloo train_sidecar_pack.py failed:\nSTDOUT:\n{proc_4r.stdout}\nSTDERR:\n{proc_4r.stderr}",
            )
            pack_meta_path = sidecar_out / "export" / "pilot_4rank_verify.omnipack" / "metadata.json"
            self.assertTrue(pack_meta_path.is_file(), f"Missing exported .omnipack metadata: {pack_meta_path}")
            pack_meta = json.loads(pack_meta_path.read_text(encoding="utf-8"))
            self.assertEqual(pack_meta["trunk_info"]["tier1_sharding"], "head_parallel_w4")
            self.assertEqual(pack_meta["trunk_info"]["world_size"], 4)
            self.assertEqual(pack_meta["train_summary"]["world_size"], 4)
            self.assertTrue(pack_meta["train_summary"]["require_tier1_engram"])
            self.assertEqual(pack_meta["train_summary"]["nan_count"], 0)
            self.assertGreater(pack_meta["train_summary"]["total_tokens"], 0)

            # (E) End-to-end CPU verification of gate_r_loop_ab.py (Arm 0 vs Arm B across R=1..16!)
            ab_rep = run_gate_r_loop_ab(
                source_ckpt_dir=latest_2r,
                shard_dir=shard_dir,
                work_dir=td / "gate_r_loop_ab_out",
                preset="tiny_cpu_test",
                max_extra_steps=1,
                grad_accum_steps=2,
                micro_batch_size=2,
                seq_len=32,
                engram_rows_per_head=128,
                eval_seq_len=32,
                eval_batch_size=2,
                max_eval_tokens_per_pillar=128,
                eval_r_values=(1, 2, 4, 8, 12, 16),
                force_cpu=True,
            )
            self.assertTrue((td / "gate_r_loop_ab_out" / "gate_r_loop_ab_report.json").is_file())
            self.assertEqual(set(ab_rep["armB_eval"]["results_by_r"].keys()), {"1", "2", "4", "8", "12", "16"})
            self.assertIn("R1_to_R4", ab_rep["armB_eval"]["self_draft_r1_acceptance"])
            self.assertIn("R1_to_R8", ab_rep["armB_eval"]["self_draft_r1_acceptance"])
            self.assertIn("R1_to_R16", ab_rep["armB_eval"]["self_draft_r1_acceptance"])
            self.assertTrue(ab_rep["armB_frozen_sidecar_stability"]["all_finite"])
            for r_k in ("1", "2", "4", "8", "12", "16"):
                self.assertIsNotNone(ab_rep["armB_eval"]["results_by_r"][r_k]["top1_hard_nll"])
                self.assertIsNotNone(ab_rep["armB_eval"]["results_by_r"][r_k]["top5_hard_nll"])

    # ------------------------------------------------------------------
    # 7. Ampere / PyTorch 2.5.1 / Triton 3.1.0 / Flex EOD Compatibility
    # ------------------------------------------------------------------
    def test_07_ampere_compat_triton31_uint32_and_eod_flex_dispatch(self) -> None:
        import ast
        import warnings
        from collections import OrderedDict
        from unittest import mock

        from core0_lab.pack_forge.trunk_backbone import (
            EOD_FLEX_MIN_SEQ_LEN,
            _EodFlexMask,
            build_eod_attention_mask,
            build_eod_doc_ids,
            is_flex_attention_available,
            resolve_eod_attn_backend,
        )
        from core0_lab.rdna4_speedup import phase0_lossless
        from core0_lab.tandem_wsd.wsd_trainer import (
            _restore_engram_state,
            _snapshot_engram_state,
            load_atomic_checkpoint,
            pack_uint32_for_save,
            save_atomic_checkpoint,
            unpack_uint32_from_load,
        )

        # (7a) Triton 3.1.0 module-level `tl` symbol & zero-closure AST verification
        self.assertIn("triton", phase0_lossless.__dict__)
        self.assertIn("tl", phase0_lossless.__dict__)
        self.assertFalse(torch.cuda.is_initialized(), "CPU import must never initialize CUDA/ROCm!")

        src_path = Path(phase0_lossless.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        getter_nodes = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_get_triton_kahan_kernel"
        ]
        self.assertEqual(len(getter_nodes), 1, "Expected single _get_triton_kahan_kernel definition")
        local_triton_imports = [
            n for n in ast.walk(getter_nodes[0])
            if isinstance(n, (ast.Import, ast.ImportFrom))
            and any(
                (alias.name.startswith("triton") or alias.asname == "tl")
                for alias in getattr(n, "names", ())
            )
        ]
        self.assertEqual(
            local_triton_imports,
            [],
            "_get_triton_kahan_kernel must NOT locally import triton/tl (breaks Triton 3.1.0 AST resolver)!",
        )

        if phase0_lossless.triton is not None and phase0_lossless.tl is not None:
            seg_k, chunk_k = phase0_lossless._get_triton_kahan_kernel()
            for kernel in (seg_k, chunk_k):
                py_fn = getattr(kernel, "fn", kernel)
                self.assertIsNone(
                    py_fn.__closure__,
                    f"Triton kernel {py_fn.__name__} must have zero closure vars for Triton 3.1.0!",
                )
                self.assertIs(
                    py_fn.__globals__.get("tl"),
                    phase0_lossless.tl,
                    f"Triton kernel {py_fn.__name__} must bind `tl` from module globals!",
                )

        # CPU kahan_fp32_segment_reduce still runs cleanly with zero GPU touch
        r_ids = torch.tensor([3, 1, 3, 1, 3], dtype=torch.int64)
        r_vals = torch.randn(5, 8, dtype=torch.float32)
        u_ids, u_sums = phase0_lossless.kahan_fp32_segment_reduce(r_ids, r_vals)
        self.assertEqual(u_ids.tolist(), [1, 3])
        self.assertTrue(torch.allclose(u_sums[0], r_vals[1] + r_vals[3], atol=1e-6))
        self.assertTrue(torch.allclose(u_sums[1], r_vals[0] + r_vals[2] + r_vals[4], atol=1e-6))

        # (7b) PyTorch 2.5.1 uint32 serialization round-trip (ZERO raw uint32 emitted to torch.save!)
        def _find_uint32_paths(obj, prefix="root"):
            found = []
            if isinstance(obj, torch.Tensor):
                if obj.dtype == torch.uint32:
                    found.append(prefix)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    found.extend(_find_uint32_paths(v, f"{prefix}.{k}"))
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    found.extend(_find_uint32_paths(v, f"{prefix}[{i}]"))
            return found

        high_bit_u32 = torch.tensor(
            [0, 1, 65535, (1 << 31) - 1, 1 << 31, (1 << 32) - 1],
            dtype=torch.int64,
        ).to(torch.uint32)
        non_contig_u32 = high_bit_u32[::2]
        empty_u32 = torch.empty((0,), dtype=torch.uint32)
        float_keep = torch.randn(4, 4, dtype=torch.float32)

        ecfg = EngramConfig(
            tier=1, vocab_size=64, num_heads=2, head_dim=8,
            rows_per_head=32, bloom_counters=32, bloom_hashes=1, bloom_threshold=1,
        )
        eng = MultiHeadEngramTable(ecfg)
        eng_snap = _snapshot_engram_state(eng)
        self.assertEqual(eng_snap["state_dict"]["canon_lut"].dtype, torch.uint32)

        payload = {
            "od": OrderedDict([("lut", high_bit_u32), ("weights", float_keep)]),
            "nested_list": [non_contig_u32, (empty_u32, 42)],
            "tier1_engram": eng_snap,
        }

        packed = pack_uint32_for_save(payload)
        self.assertEqual(_find_uint32_paths(packed), [], "pack_uint32_for_save leaked raw torch.uint32!")
        # Zero-copy for non-uint32 tensors & caller payload not mutated
        self.assertIs(packed["od"]["weights"], float_keep)
        self.assertEqual(payload["od"]["lut"].dtype, torch.uint32)

        with tempfile.TemporaryDirectory(prefix="core0_u32_compat_") as td:
            ckpt_path = Path(td) / "trainer_state.pt"
            orig_torch_save = torch.save

            def _strict_no_uint32_save(obj, f, *args, **kwargs):
                leaks = _find_uint32_paths(obj)
                if leaks:
                    raise RuntimeError(f"Simulated PyTorch 2.5.1 failure: raw uint32 at {leaks}")
                return orig_torch_save(obj, f, *args, **kwargs)

            with mock.patch("torch.save", side_effect=_strict_no_uint32_save):
                save_atomic_checkpoint(ckpt_path, payload)

            # Raw on-disk payload must contain zero raw torch.uint32 tensors
            raw_disk = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(_find_uint32_paths(raw_disk), [])

            # Reload via load_atomic_checkpoint must restore exact uint32 dtype & all 32-bit values
            reloaded = load_atomic_checkpoint(ckpt_path, map_location="cpu")
            self.assertEqual(reloaded["od"]["lut"].dtype, torch.uint32)
            self.assertTrue(torch.equal(reloaded["od"]["lut"], high_bit_u32))
            self.assertEqual(reloaded["nested_list"][0].dtype, torch.uint32)
            self.assertTrue(torch.equal(reloaded["nested_list"][0], non_contig_u32))
            self.assertEqual(reloaded["nested_list"][1][0].dtype, torch.uint32)
            self.assertEqual(tuple(reloaded["nested_list"][1][0].shape), (0,))
            self.assertEqual(reloaded["tier1_engram"]["state_dict"]["canon_lut"].dtype, torch.uint32)
            self.assertTrue(
                torch.equal(reloaded["tier1_engram"]["state_dict"]["canon_lut"], eng.canon_lut)
            )

            # Defensive restore even if caller passed raw_disk directly to _restore_engram_state
            eng2 = MultiHeadEngramTable(ecfg)
            _restore_engram_state(eng2, raw_disk["tier1_engram"], device=torch.device("cpu"))
            self.assertEqual(eng2.canon_lut.dtype, torch.uint32)
            self.assertTrue(torch.equal(eng2.canon_lut, eng.canon_lut))

            # Backward compatibility: legacy checkpoint with raw torch.uint32 passes through untouched
            legacy = {"canon_lut": high_bit_u32.clone()}
            unpacked_legacy = unpack_uint32_from_load(legacy)
            self.assertEqual(unpacked_legacy["canon_lut"].dtype, torch.uint32)
            self.assertTrue(torch.equal(unpacked_legacy["canon_lut"], high_bit_u32))

        # (7c) eod_attn_backend dispatch & Doc-A1/A2 invariance across dense/auto/flex (+ fused trunk!)
        self.assertEqual(
            resolve_eod_attn_backend("dense", device=torch.device("cuda"), seq_len=2048, head_dim=128),
            "dense",
        )
        self.assertEqual(
            resolve_eod_attn_backend("auto", device=torch.device("cpu"), seq_len=2048, head_dim=128),
            "dense",
        )
        self.assertEqual(
            resolve_eod_attn_backend(
                "auto", device=torch.device("cuda"), seq_len=EOD_FLEX_MIN_SEQ_LEN - 1, head_dim=128
            ),
            "dense",
        )
        self.assertEqual(
            resolve_eod_attn_backend("auto", device=torch.device("cuda"), seq_len=2048, head_dim=48),
            "dense",
        )
        if is_flex_attention_available():
            self.assertEqual(
                resolve_eod_attn_backend(
                    "auto", device=torch.device("cuda"), seq_len=EOD_FLEX_MIN_SEQ_LEN, head_dim=128
                ),
                "flex",
            )
            self.assertEqual(
                resolve_eod_attn_backend("auto", device=torch.device("cuda"), seq_len=2048, head_dim=128),
                "flex",
            )
        with self.assertRaises(ValueError):
            resolve_eod_attn_backend("invalid_backend", device=torch.device("cpu"), seq_len=16)
        with self.assertRaises(ValueError):
            TrunkConfig(eod_attn_backend="invalid_backend")

        torch.manual_seed(707)
        vocab = 256
        bos_id, eod_id = 249, 250
        cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        cfg.vocab_size = vocab
        cfg.eod_token_id = eod_id
        cfg.eod_doc_masking = True
        trunk = Core0LoopedTrunk(cfg).eval()
        fused_trunk = FusedQKVGateUpAdapter.fuse_trunk(trunk, inplace=False).eval()

        doc_a1 = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
        doc_a2 = torch.tensor([99, 98, 97, 96, 95, 94, 93], dtype=torch.int64)
        doc_b = torch.tensor([bos_id, 11, 22, 33, 44, 55, 66, 77], dtype=torch.int64)
        seq_a = torch.cat([doc_a1, torch.tensor([eod_id]), doc_b]).unsqueeze(0)
        seq_b = torch.cat([doc_a2, torch.tensor([eod_id]), doc_b]).unsqueeze(0)

        with torch.no_grad():
            ua_auto, _, diag_auto = trunk.forward_hidden(
                seq_a, num_loops=2, eod_doc_masking=True, eod_attn_backend="auto", return_diagnostics=True
            )
            self.assertEqual(diag_auto["eod_attn_backend"], "dense")

            la_dense = trunk.forward_logits(seq_a, num_loops=2, eod_doc_masking=True, eod_attn_backend="dense")
            lb_dense = trunk.forward_logits(seq_b, num_loops=2, eod_doc_masking=True, eod_attn_backend="dense")
            self.assertEqual(float((la_dense[:, 8:] - lb_dense[:, 8:]).abs().max().item()), 0.0)

            if is_flex_attention_available():
                doc_ids_a = build_eod_doc_ids(seq_a, eod_token_id=eod_id)
                mask_obj, resolved_b = build_eod_attention_mask(
                    doc_ids_a, backend="flex", head_dim=cfg.head_dim
                )
                self.assertEqual(resolved_b, "flex")
                self.assertIsInstance(mask_obj, _EodFlexMask)
                # Fast path must NOT eagerly materialize dense [B, 1, S, S] mask!
                self.assertIsNone(mask_obj._dense_cache)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    ua_flex, _, diag_flex = trunk.forward_hidden(
                        seq_a, num_loops=2, eod_doc_masking=True, eod_attn_backend="flex", return_diagnostics=True
                    )
                    self.assertEqual(diag_flex["eod_attn_backend"], "flex")
                    self.assertTrue(torch.allclose(ua_flex, ua_auto, atol=1e-5))

                    for mdl_name, mdl in (("unfused", trunk), ("fused", fused_trunk)):
                        la_flex = mdl.forward_logits(
                            seq_a, num_loops=2, eod_doc_masking=True, eod_attn_backend="flex"
                        )
                        lb_flex = mdl.forward_logits(
                            seq_b, num_loops=2, eod_doc_masking=True, eod_attn_backend="flex"
                        )
                        self.assertEqual(
                            float((la_flex[:, 8:] - lb_flex[:, 8:]).abs().max().item()),
                            0.0,
                            f"Flex EOD cross-doc leak detected on {mdl_name} trunk!",
                        )
                        self.assertTrue(
                            torch.allclose(la_flex, la_dense, atol=1e-4),
                            f"Flex vs dense logit mismatch on {mdl_name} trunk!",
                        )

        # Verify graceful fallback + warning when flex backward is attempted on CPU (requires_grad=True)
        if is_flex_attention_available():
            trunk_train = Core0LoopedTrunk(cfg).train()
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                la_tr = trunk_train.forward_logits(
                    seq_a, num_loops=2, eod_doc_masking=True, eod_attn_backend="flex"
                )
                loss_tr = la_tr[:, 8:].pow(2).mean()
                loss_tr.backward()
            self.assertTrue(torch.isfinite(loss_tr))
            self.assertIsNotNone(trunk_train.embed_tokens.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
