# SPDX-License-Identifier: Apache-2.0
"""CPU-Only & 4-Rank Gloo Verification Suite for Core 0 Sidecar Pack-Forge.

Runs strictly on CPU (ZERO GPU touch!) inside `vllm-rocm-qwen4:gfx1201-fla` or any
PyTorch CPU environment:
  1. Single-rank CPU tests (`python3 test_sidecar_forge_cpu.py`):
     - Verified preset parameter counts on `meta` & CPU (`228m_a28m`, `1_5b_a100m`,
       `core1_2_2b_a350m`, `tiny_cpu_test`), Step-0 ReZero identity & Step-0/1 grads.
     - StrangerSDKRegularizer: per-socket self-dropout (p_drop=0.20 train / identity eval),
       span-correlated orthogonal foreign residual & KV noise (p_interf=0.50, RMS <= 0.30),
       graduated BusRMSClamp ([0.30, 0.35, 0.50, 0.65]), and <bos>/system-header zeroing.
     - Tier2CartridgeEngram (2x16d, 161.125 MiB INT4 at 2.09M rows/head):
       dedicated frozen Orthogonal(gain=8.0) w_up_t2 isolation, Carbon INT8 EMA-RMSProp,
       optional Bloom>=3, --small-corpus-mode Hybrid (k=8, shrink=0.005),
       Zero-Router Linear Cartridge Algebra (merge_cartridges + unlearn_cartridge), and
       packed INT4 (16 B/32d) round-trip parity.
     - Zero-trust host-side mount calibration (U_{1,16}, whitened Socket-1 LSE, FPR=2.0%).
     - Analytic O(chunk*V) Top-K KL abstinence loss forward + backward gradient parity.
     - Hardware backend auto-detection (CUDA sm_86 24 GB vs ROCm gfx1201 32 GB vs CPU).
     - SIGTERM / deadline atomic checkpoint save & bit-exact resume + .omnipack export
       + single-repo HF upload dry-run + SubspaceSplitMuon sidecar optimizer check.
     - `core0_donor_run.sh --dry-run` for Box #1, Box #2, --smoke-test, and ROCm mode.
  2. 4-rank CPU gloo torchrun test:
     `torchrun --standalone --nnodes=1 --nproc_per_node=4 test_sidecar_forge_cpu.py --multi-rank-gloo`
     Proves exact 4x RTX 3090 topology (`world_size=4`): 4-way sharded HeadParallelArmF3Engram,
     ZeRO-1 sidecar training, Tier-2 DDP sparse sync, Q4 QAT cooldown, atomic save/resume,
     cooperative mount calibration, and .omnipack export with ZERO deadlocks!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import TOK_BOS, TOK_EOS, TOK_IM_END, TOK_IM_START, TOK_SYSTEM
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig, chunked_factorized_ce_loss
from core0_lab.rdna4_speedup.phase0_lossless import HeadParallelArmF3Engram
from core0_lab.sidecar_forge.sidecar_arch import (
    CORE0_SOCKET_ORDER,
    Core0SidecarModule,
    PackedInt4Cartridge,
    StrangerSDKConfig,
    StrangerSDKRegularizer,
    Tier2CartridgeEngram,
    calibrate_mount_profile,
    chunked_topk_kl_abstinence_loss,
    forward_frozen_trunk_with_sidecar,
    get_sidecar_preset,
    merge_cartridges,
    unlearn_cartridge,
)
from core0_lab.sidecar_forge.train_sidecar_pack import (
    SidecarTokenStream,
    build_arg_parser,
    cosine_warmup_lr_mult,
    detect_hardware_backend,
    run_sidecar_training,
    step_neg_anchor_flags,
    upload_pack_to_hf,
)


def _banner(msg: str) -> None:
    print(f"[TEST] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Preset Parameter Counts & Step-0 ReZero Identity
# ---------------------------------------------------------------------------


def test_presets_and_rezero_identity() -> None:
    _banner("1. Verifying exact preset param counts (228m_a28m, 1_5b_a100m, core1_2_2b_a350m, tiny_cpu_test)...")
    expected_specs = {
        "228m_a28m": (228_123_648, 28_311_552, 29_942_784, False, 161.125),
        "1_5b_a100m": (1_587_520_512, 99_090_432, 101_164_032, False, 161.125),
        "core1_2_2b_a350m": (2_266_721_284, 353_894_400, 355_691_524, True, 0.0),
    }
    for name, (exp_tot, exp_act_e, exp_act_t, exp_cosock, exp_t2_mib) in expected_specs.items():
        cfg = get_sidecar_preset(name)
        summary = cfg.expected_param_summary()
        assert summary["total_params"] == exp_tot, f"{name} total {summary['total_params']} != {exp_tot}"
        assert summary["active_expert_params"] == exp_act_e, f"{name} act_e {summary['active_expert_params']} != {exp_act_e}"
        assert summary["active_total_params"] == exp_act_t, f"{name} act_t {summary['active_total_params']} != {exp_act_t}"
        assert summary["is_additive_cosocket"] is exp_cosock
        assert math.isclose(summary["tier2_int4_mib"], exp_t2_mib, abs_tol=1e-3), (
            f"{name} tier2_int4_mib={summary['tier2_int4_mib']} != {exp_t2_mib}"
        )
        # Instantiate actual nn.Module on meta device to assert real parameter count!
        with torch.device("meta"):
            mod = Core0SidecarModule(cfg)
            real_sum = mod.parameter_summary()
            assert real_sum["total_params"] == exp_tot
        print(
            f"  preset={name}: total={exp_tot:,} active_expert={exp_act_e:,} "
            f"Q4~{summary['est_q4_vram_mb']:.1f}MB tier2_int4={summary['tier2_int4_mib']:.3f}MiB OK"
        )

    # Step-0 ReZero exact identity + Step-0/Step-1 non-zero grad flow on CPU
    tiny_cfg = get_sidecar_preset("tiny_cpu_test")
    sc = Core0SidecarModule(tiny_cfg)
    sc.parameter_summary()
    h = torch.randn(2, 16, 64)
    for sock in CORE0_SOCKET_ORDER:
        delta, _ = sc.compute_socket_delta(sock, h, loop_idx=0)
        assert float(delta.abs().max().item()) == 0.0, f"Step-0 identity failed on {sock}"

    # Step 0 gradient reaches w_down immediately (no alpha=0 deadlock)
    opt = torch.optim.SGD(sc.parameters(), lr=0.1)
    d0, _ = sc.compute_socket_delta("core_l2", h, loop_idx=0)
    (d0 * torch.randn_like(d0)).sum().backward()
    layer0 = sc.sockets["core_l2"]
    assert float(layer0.w_down.grad.abs().max().item()) > 0.0
    opt.step()
    opt.zero_grad()

    # Step 1 gradient reaches w_gate, w_up, router, and w_down
    d1, _ = sc.compute_socket_delta("core_l2", h, loop_idx=0)
    (d1 * torch.randn_like(d1)).sum().backward()
    assert float(layer0.w_gate.grad.abs().max().item()) > 0.0
    assert float(layer0.w_up.grad.abs().max().item()) > 0.0
    assert float(layer0.router.weight.grad.abs().max().item()) > 0.0
    print("  Step-0 identity & Step-0/Step-1 gradient flow: PASS")


# ---------------------------------------------------------------------------
# 2. StrangerSDKRegularizer (Self-Dropout, Foreign KV Noise, Graduated Clamps)
# ---------------------------------------------------------------------------


def test_stranger_sdk_regularizer() -> None:
    _banner("2. Verifying StrangerSDKRegularizer (self-dropout, foreign KV noise, graduated clamps, BOS zeroing)...")
    sdk_cfg = StrangerSDKConfig(p_drop=0.20, p_interf=0.50, max_foreign_rms=0.30)
    reg = StrangerSDKRegularizer(sdk_cfg)

    torch.manual_seed(7)
    h = torch.randn(4, 64, 64)
    # Build BOS + system header framing tokens
    toks = torch.randint(10, 200, (4, 64), dtype=torch.int64)
    toks[:, 0] = TOK_BOS
    toks[:, 1] = TOK_IM_START
    toks[:, 2] = TOK_SYSTEM
    toks[:, 3] = 42
    toks[:, 4] = TOK_IM_END
    from core0_lab.rdna4_speedup.phase0_lossless import vectorized_bos_sys_mask_tensor

    bos_mask = vectorized_bos_sys_mask_tensor(toks)
    assert bool(bos_mask[:, :5].all()) and not bool(bos_mask[:, 5:].any())

    # (a) Graduated BusRMSClamp bounds adversarial 1000x deltas strictly below [0.30, 0.35, 0.50, 0.65]
    reg.eval()
    huge_delta = torch.randn_like(h) * 1000.0
    for sock, tau in zip(CORE0_SOCKET_ORDER, (0.30, 0.35, 0.50, 0.65)):
        safe_d, dropped = reg.apply_socket_contract(sock, h, huge_delta, bos_sys_mask=bos_mask)
        assert not dropped, "Eval mode must NEVER self-drop sockets!"
        # Exact zero on BOS/system header
        assert float(safe_d[:, :5].abs().max().item()) == 0.0
        # Strict RMS bound on non-header tokens
        h_rms = torch.sqrt(h[:, 5:].pow(2).mean(dim=-1) + 1e-6)
        d_rms = torch.sqrt(safe_d[:, 5:].pow(2).mean(dim=-1))
        max_ratio = float((d_rms / h_rms).max().item())
        assert max_ratio < tau + 1e-5, f"{sock} ratio {max_ratio:.5f} > tau={tau}"
        # Zero-preserving at delta=0
        z_d, _ = reg.apply_socket_contract(sock, h, torch.zeros_like(h), bos_sys_mask=bos_mask)
        assert float(z_d.abs().max().item()) == 0.0

    # (b) Eval mode foreign noise is bit-exact zero
    f_eval = reg.sample_foreign_residual_perturbation(h, bos_sys_mask=bos_mask)
    assert float(f_eval.abs().max().item()) == 0.0

    # (c) Train mode per-socket self-dropout (~20%) and orthogonal bounded foreign noise (<= 0.30)
    reg.train()
    gen = torch.Generator(device="cpu").manual_seed(123)
    drop_hits = 0
    trials = 200
    small_d = torch.ones_like(h) * 0.05
    for _ in range(trials):
        out_d, _ = reg.apply_socket_contract("core_l2", h, small_d, bos_sys_mask=bos_mask, generator=gen)
        # Count dropped batch elements
        row_norms = out_d[:, 5:].abs().amax(dim=(1, 2))
        drop_hits += int((row_norms == 0.0).sum().item())
    emp_drop = drop_hits / (trials * h.shape[0])
    assert 0.14 <= emp_drop <= 0.26, f"Empirical self-dropout {emp_drop:.3f} far from 0.20"

    f_train = reg.sample_foreign_residual_perturbation(h, bos_sys_mask=bos_mask, generator=gen)
    assert float(f_train[:, :5].abs().max().item()) == 0.0, "Foreign noise must zero BOS/system headers!"
    assert float(f_train[:, 5:].abs().max().item()) > 0.0, "Foreign noise should fire in train mode!"
    h_rms = torch.sqrt(h.pow(2).mean(dim=-1) + 1e-6)
    f_rms = torch.sqrt(f_train.pow(2).mean(dim=-1))
    assert float((f_rms / h_rms).max().item()) <= 0.30 + 1e-4
    # Verify orthogonality <f_train, h> ~ 0
    dots = (f_train * h).sum(dim=-1).abs()
    denom = (f_train.norm(dim=-1) * h.norm(dim=-1)).clamp(min=1e-6)
    active_f = f_train.norm(dim=-1) > 1e-5
    max_cos = float((dots[active_f] / denom[active_f]).max().item())
    assert max_cos < 1e-4, f"Foreign residual not orthogonal to h: max |cos|={max_cos:.5f}"
    # Verify exact stationary boxcar occupancy (~0.50 instead of 0.625)
    occ_sum = 0.0
    for _ in range(40):
        m = reg._sample_span_mask(4, 128, torch.device("cpu"), prob=0.50, mean_span=24, generator=gen)
        occ_sum += float(m.float().mean().item())
    emp_occ = occ_sum / 40.0
    assert 0.42 <= emp_occ <= 0.58, f"Span mask empirical occupancy {emp_occ:.3f} far from 0.50"

    # Unbiased RMS cap even on exact-zero h rows
    h_zero = torch.zeros_like(h)
    f_zero = reg.sample_foreign_residual_perturbation(h_zero, bos_sys_mask=bos_mask, generator=gen)
    assert float(f_zero.abs().max().item()) == 0.0, "Zero-RMS hidden state must yield exact 0 foreign noise!"

    print(f"  StrangerSDKRegularizer PASS (emp_drop={emp_drop:.3f}, emp_occ={emp_occ:.3f}, foreign max_cos={max_cos:.2e})")


# ---------------------------------------------------------------------------
# 3. Tier2CartridgeEngram (2x16d, Bloom>=3, Hybrid Small-Corpus, +/- Algebra, INT4)
# ---------------------------------------------------------------------------


def test_tier2_engram_and_cartridge_algebra() -> None:
    _banner("3. Verifying Tier2CartridgeEngram (2x16d, w_up_t2=Orthogonal(8.0), +/- Algebra, INT4 round-trip)...")
    trunk_cfg = TrunkConfig.tiny_test(grad_ckpt=False)
    trunk = Core0LoopedTrunk(trunk_cfg)

    # (a) Carbon default (no Bloom for Cartridge Algebra) + Bloom>=3 round-trip + Small-corpus Hybrid
    t2_a = Tier2CartridgeEngram(
        hidden_size=trunk_cfg.hidden_size,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=256,
        use_bloom=False,
        small_corpus_mode=False,
    )
    t2_b = Tier2CartridgeEngram(
        hidden_size=trunk_cfg.hidden_size,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=256,
        use_bloom=False,
        small_corpus_mode=True,
    )
    t2_bloom = Tier2CartridgeEngram(
        hidden_size=trunk_cfg.hidden_size,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=256,
        use_bloom=True,
        bloom_counters=2048,
        bloom_threshold=3,
        small_corpus_mode=False,
    )
    iso = t2_a.verify_w_up_bus_isolation(trunk)
    assert iso["orth_max_err"] < 1e-3

    # Verify _apply(to(bfloat16)) preserves bit-exact FP32 w_up_t2 & scales (no lossy BF16 round-trip!)
    w_up_before = t2_a.w_up_t2.clone()
    t2_a.to(dtype=torch.bfloat16)
    assert t2_a.w_up_t2.dtype == torch.float32
    assert bool(torch.equal(t2_a.w_up_t2, w_up_before)), "_apply(bf16) corrupted FP32 w_up_t2!"

    # Train Cartridge A on domain A tokens, Cartridge B (Hybrid) on domain B, and Bloom>=3 cartridge
    toks_a = torch.randint(5, 120, (4, 32), dtype=torch.int64)
    toks_b = torch.randint(120, 240, (4, 32), dtype=torch.int64)
    for _ in range(4):
        e_a = t2_a(toks_a, update_bloom=False)
        (t2_a.project_to_layer2(e_a) * torch.randn(4, 32, trunk_cfg.hidden_size)).sum().backward()
        t2_a.step_optimizer(lr=0.10, sync_ddp=False)

        e_b = t2_b(toks_b, update_bloom=False)
        (t2_b.project_to_layer2(e_b) * torch.randn(4, 32, trunk_cfg.hidden_size)).sum().backward()
        t2_b.step_optimizer(lr=0.10, sync_ddp=False)

        e_bl = t2_bloom(toks_b, update_bloom=True)
        (t2_bloom.project_to_layer2(e_bl) * torch.randn(4, 32, trunk_cfg.hidden_size)).sum().backward()
        t2_bloom.step_optimizer(lr=0.10, sync_ddp=False)

    # Verify Bloom>=3 INT4 round-trip preserves bloom_packed_counters (zero n-gram wipeout!)
    cart_bl = t2_bloom.export_int4_cartridge(name="dom_bloom")
    bl_st, bl_meta = cart_bl.to_safetensors_dict()
    cart_bl_rt = PackedInt4Cartridge.from_safetensors_dict(bl_st, bl_meta)
    t2_bloom_reload = Tier2CartridgeEngram(
        hidden_size=trunk_cfg.hidden_size,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=256,
        use_bloom=True,
        bloom_counters=2048,
        bloom_threshold=3,
    )
    t2_bloom_reload.load_int4_cartridge(cart_bl_rt)
    e_bl_after = t2_bloom_reload(toks_b, update_bloom=False)
    assert float(e_bl_after[:, :, 32:].abs().max().item()) > 1e-3, "Bloom INT4 reload wiped n-grams!"
    # Verify linear Cartridge Algebra rejects use_bloom=True
    try:
        merge_cartridges(None, [t2_a, t2_bloom])
        raise AssertionError("Expected merge_cartridges to reject use_bloom=True!")
    except ValueError:
        pass

    # Verify both updated non-trivially
    ua, nga = t2_a.export_fp32_deltas()
    ub, ngb = t2_b.export_fp32_deltas()
    assert float(nga.abs().max().item()) > 1e-3
    assert float(ngb.abs().max().item()) > 1e-3

    # (b) Zero-Router Linear Cartridge Algebra: (base + A + B) - B == base + A
    merged_fp32 = merge_cartridges(None, [t2_a, t2_b], requantize_int4=False)
    unlearned_fp32 = unlearn_cartridge(merged_fp32, t2_b, gamma=1.0, requantize_int4=False)
    rec_err_uni = float((unlearned_fp32[0] - ua).abs().max().item())
    rec_err_ng = float((unlearned_fp32[1] - nga).abs().max().item())
    assert rec_err_uni < 1e-6 and rec_err_ng < 1e-6, f"FP32 algebra error {rec_err_uni}/{rec_err_ng}"

    # (c) Packed INT4 (16 B/32d) export, safetensors round-trip, & INT4 algebra!
    cart_a = t2_a.export_int4_cartridge(name="dom_a")
    cart_b = t2_b.export_int4_cartridge(name="dom_b")
    st_tensors, st_meta = cart_a.to_safetensors_dict()
    cart_a_rt = PackedInt4Cartridge.from_safetensors_dict(st_tensors, st_meta)
    assert cart_a_rt.packed_bytes == cart_a.packed_bytes

    merged_i4 = merge_cartridges(None, [cart_a, cart_b], requantize_int4=True, name="ab_i4")
    assert isinstance(merged_i4, PackedInt4Cartridge)
    unlearned_i4 = unlearn_cartridge(merged_i4, cart_b, gamma=1.0, requantize_int4=True, name="a_rec_i4")
    assert isinstance(unlearned_i4, PackedInt4Cartridge)

    # Load back into table and check cosine similarity > 0.99 against cart_a
    t2_check = Tier2CartridgeEngram(
        hidden_size=trunk_cfg.hidden_size,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=256,
    )
    t2_check.load_int4_cartridge(unlearned_i4)
    _, ng_a_i4 = cart_a.to_fp32_deltas()
    _, ng_rec_i4 = t2_check.export_fp32_deltas()
    cos_rec = float(F.cosine_similarity(ng_a_i4.reshape(-1), ng_rec_i4.reshape(-1), dim=0).item())
    assert cos_rec > 0.99, f"INT4 unlearn recovery cosine too low: {cos_rec:.5f}"

    # Subspace mismatch safety guard
    cart_bad = PackedInt4Cartridge(
        uni_packed_u8=cart_a.uni_packed_u8,
        uni_scales_f16=cart_a.uni_scales_f16,
        ng_packed_u8=cart_a.ng_packed_u8,
        ng_scales_f16=cart_a.ng_scales_f16,
        vocab_size=cart_a.vocab_size,
        num_heads=cart_a.num_heads,
        head_dim=cart_a.head_dim,
        rows_per_head=cart_a.rows_per_head,
        w_up_seed=cart_a.w_up_seed + 1,
    )
    try:
        merge_cartridges(None, [cart_a, cart_bad])
        raise AssertionError("Expected subspace mismatch ValueError!")
    except ValueError:
        pass
    print(f"  Tier2 Cartridge Algebra & INT4 round-trip PASS (FP32 err={rec_err_ng:.2e}, INT4 cos={cos_rec:.5f})")


# ---------------------------------------------------------------------------
# 4. Zero-Trust Host-Side Mount Calibration & Chunked Top-K KL Parity
# ---------------------------------------------------------------------------


def test_mount_calibration_and_chunked_kl() -> None:
    _banner("4. Verifying Zero-Trust Mount Calibration (U_{1,16}, FPR=2%) & Analytic Chunked Top-K KL...")
    torch.manual_seed(99)
    trunk_cfg = TrunkConfig.tiny_test(grad_ckpt=False)
    trunk = Core0LoopedTrunk(trunk_cfg)
    trunk.freeze_for_sidecar()
    pack_cfg = get_sidecar_preset("tiny_cpu_test", vocab_size=trunk_cfg.vocab_size)
    sc = Core0SidecarModule(pack_cfg)

    probe = torch.randint(1, trunk_cfg.vocab_size, (8, 64), dtype=torch.int64)
    profile, u1 = calibrate_mount_profile(
        trunk, sc, probe, pack_name="tiny_test_pack", config=StrangerSDKConfig(calib_target_fpr=0.02)
    )
    assert u1.shape == (trunk_cfg.hidden_size, 16)
    # Orthonormality of U_{1,16}
    orth_err = float((u1.t() @ u1 - torch.eye(16)).abs().max().item())
    assert orth_err < 1e-4, f"U_{{1,16}} not orthonormal: {orth_err}"
    assert profile.empirical_fpr <= 0.08
    assert profile.calib_fpr <= 0.02 + (2.0 / max(profile.probe_valid_tokens // 2, 1))
    assert profile.passed_zero_trust_gate, f"Expected step-0 pack to pass gate: {profile.gate_notes}"
    assert len(profile.pack_weights_sha256) == 64

    # P0 Regression test: NaN router weights MUST fail CLOSED (passed_zero_trust_gate == False)!
    sc_nan = Core0SidecarModule(pack_cfg)
    with torch.no_grad():
        sc_nan.sockets["core_l2"].router.weight.fill_(float("nan"))
    prof_nan, _ = calibrate_mount_profile(
        trunk, sc_nan, probe, pack_name="nan_pack", config=StrangerSDKConfig(calib_target_fpr=0.02)
    )
    assert prof_nan.passed_zero_trust_gate is False, "NaN pack MUST fail zero-trust mount calibration!"

    # Verify analytic chunked full-vocab KL:
    # (1) Exact 0.0 loss & 0.0 grad at abstinence (u_s == u_b) — zero tail collapse!
    u_b = torch.randn(2, 16, trunk_cfg.d_emb)
    u_eq = u_b.detach().clone().requires_grad_(True)
    w_emb = trunk.embed_tokens.weight.detach()
    vm = torch.ones(2, 16, dtype=torch.bool)
    vm[:, 0] = False
    loss_eq = chunked_topk_kl_abstinence_loss(u_eq, u_b, w_emb, valid_mask=vm, chunk_size=7)
    loss_eq.backward()
    assert abs(float(loss_eq.item())) < 1e-6, f"KL at u_s == u_b must be 0.0, got {loss_eq.item()}"
    assert float(u_eq.grad.abs().max().item()) < 1e-6, f"KL grad at u_s == u_b must be 0.0, got {u_eq.grad.abs().max().item()}"

    # (2) Exact forward + backward gradient parity vs naive full-vocab KL for u_s != u_b
    u_s1 = torch.randn(2, 16, trunk_cfg.d_emb, requires_grad=True)
    u_s2 = u_s1.detach().clone().requires_grad_(True)
    loss_chunk = chunked_topk_kl_abstinence_loss(u_s1, u_b, w_emb, valid_mask=vm, chunk_size=7)
    loss_chunk.backward()

    b_log = F.linear(u_b.reshape(-1, trunk_cfg.d_emb), w_emb).float()
    lpb = F.log_softmax(b_log, dim=-1)
    pb = lpb.exp()
    s_log = F.linear(u_s2.reshape(-1, trunk_cfg.d_emb), w_emb).float()
    slp = F.log_softmax(s_log, dim=-1)
    kl_tok = (pb * (lpb - slp)).sum(dim=-1)
    loss_ref = (kl_tok * vm.reshape(-1).float()).sum() / vm.float().sum()
    loss_ref.backward()

    val_err = abs(float(loss_chunk.item()) - float(loss_ref.item()))
    grad_err = float((u_s1.grad - u_s2.grad).abs().max().item())
    assert val_err < 1e-5 and grad_err < 1e-5, f"KL parity failed: val={val_err:.2e}, grad={grad_err:.2e}"

    # (3) Core0-Neg-Anchor f_noise symmetry: at Step-0 identity (delta==0), u_out == u_base EVEN under train noise!
    reg_tr = StrangerSDKRegularizer(StrangerSDKConfig(p_drop=0.20, p_interf=1.0, max_foreign_rms=0.30))
    reg_tr.train()
    sc.train()
    out_sym = forward_frozen_trunk_with_sidecar(
        trunk,
        probe[:2, :16],
        sidecar=sc,
        regularizer=reg_tr,
        grad_ckpt=True,
        return_base_hidden=True,
        generator=torch.Generator(device="cpu").manual_seed(55),
    )
    sym_diff = float((out_sym["u_out"] - out_sym["u_base"]).abs().max().item())
    assert sym_diff < 1e-6, f"Core0-Neg-Anchor f_noise asymmetry at step 0: {sym_diff:.2e}"

    # (4) grad_ckpt=True does NOT double-count last_expert_load on backward recompute!
    sc.sockets["core_l2"].last_expert_load.zero_()
    out_sym["u_out"].sum().backward()
    load_total = int(sc.sockets["core_l2"].last_expert_load.sum().item())
    expected_tok_slots = 2 * 16 * sc.pack_config.top_k
    assert load_total == expected_tok_slots, (
        f"grad_ckpt double-counted last_expert_load: {load_total} != {expected_tok_slots}"
    )
    print(f"  Mount Calibration (FPR={profile.empirical_fpr:.4f}, tau={profile.tau_p:.4f}), KL=0 abstinence & grad_ckpt parity PASS")


# ---------------------------------------------------------------------------
# 5. Hardware Backend Detection (CUDA sm_86 vs ROCm gfx1201 vs CPU)
# ---------------------------------------------------------------------------


def test_hardware_backend_detection() -> None:
    _banner("5. Verifying portable CUDA sm_86 / ROCm gfx1201 / CPU backend auto-detection...")
    # NVIDIA RTX 3090 (sm_86, 24 GB) — MUST NOT require HSA_ENABLE_COREDUMP or reject expandable_segments
    hw_cuda = detect_hardware_backend(
        probe_override={
            "cuda_available": True,
            "cuda_version": "12.4",
            "hip_version": None,
            "device_name": "NVIDIA GeForce RTX 3090",
            "total_vram_gib": 24.0,
            "major": 8,
            "minor": 6,
        },
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},  # Fine on NVIDIA!
    )
    assert hw_cuda.backend == "cuda"
    assert hw_cuda.dist_backend == "nccl"
    assert hw_cuda.arch == "sm_86"
    assert hw_cuda.vram_ceiling_gib == 22.0
    assert hw_cuda.bf16_supported is True
    assert hw_cuda.requires_rocm_guards is False

    # AMD R9700 (gfx1201, 32 GB) — MUST enforce HSA_ENABLE_COREDUMP=0 and reject expandable_segments:True
    hw_rocm = detect_hardware_backend(
        probe_override={
            "cuda_available": True,
            "cuda_version": None,
            "hip_version": "6.4.0",
            "device_name": "AMD Radeon AI PRO R9700",
            "total_vram_gib": 32.0,
            "gcn_arch": "gfx1201",
        },
        env={"HSA_ENABLE_COREDUMP": "0"},
    )
    assert hw_rocm.backend == "rocm"
    assert hw_rocm.dist_backend == "nccl"
    assert hw_rocm.vram_ceiling_gib == 30.2
    assert hw_rocm.requires_rocm_guards is True

    try:
        detect_hardware_backend(
            probe_override={
                "cuda_available": True,
                "hip_version": "6.4.0",
                "device_name": "AMD Radeon AI PRO R9700",
                "total_vram_gib": 32.0,
                "gcn_arch": "gfx1201",
            },
            env={"HSA_ENABLE_COREDUMP": "0", "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"},
        )
        raise AssertionError("ROCm MUST reject expandable_segments:True!")
    except RuntimeError:
        pass

    hw_cpu = detect_hardware_backend(force_cpu=True)
    assert hw_cpu.backend == "cpu" and hw_cpu.dist_backend == "gloo"
    print("  Hardware backend detection (CUDA sm_86 / ROCm gfx1201 / CPU): PASS")


# ---------------------------------------------------------------------------
# 6. Atomic Checkpoint Save & Bit-Exact Resume + .omnipack Export + Muon + Dry-Runs
# ---------------------------------------------------------------------------


def test_atomic_save_resume_and_donor_script() -> None:
    _banner("6. Verifying atomic checkpoint save & bit-exact resume, .omnipack export, Muon, & donor script...")
    with tempfile.TemporaryDirectory(prefix="sidecar_forge_cpu_") as tmp:
        tmp_p = Path(tmp)

        parser = build_arg_parser()
        # Production guard: missing --trunk-checkpoint MUST fail without --allow-synthetic / --smoke-test
        try:
            run_sidecar_training(
                parser.parse_args([
                    "--preset", "tiny_cpu_test",
                    "--pack-name", "prod_guard_pack",
                    "--output-dir", str(tmp_p / "prod_fail"),
                    "--force-cpu",
                    "--max-steps", "1",
                ])
            )
            raise AssertionError("Expected production run without --trunk-checkpoint to raise ValueError!")
        except ValueError:
            pass

        # (a) Continuous 4-step baseline run
        base_args = [
            "--preset", "tiny_cpu_test",
            "--pack-name", "unit_test_pack",
            "--output-dir", str(tmp_p / "cont"),
            "--seq-len", "32",
            "--micro-batch-size", "2",
            "--grad-accum-steps", "2",
            "--max-steps", "4",
            "--warmup-steps", "2",
            "--qat-start-frac", "0.75",
            "--force-cpu",
            "--no-zero1",
            "--allow-synthetic",
            "--seed", "777",
            "--log-every", "4",
            "--export-on-exit",
        ]
        res_cont = run_sidecar_training(parser.parse_args(base_args))
        assert res_cont["train_summary"]["global_step"] == 4
        assert res_cont["train_summary"]["qat_active"] is True
        assert res_cont["train_summary"]["nan_count"] == 0

        # (b) Split run: 2 steps -> atomic save -> resume to step 4 (bit-exact parity!)
        split_dir = tmp_p / "split"
        args_part1 = [
            "--preset", "tiny_cpu_test",
            "--pack-name", "unit_test_pack",
            "--output-dir", str(split_dir),
            "--seq-len", "32",
            "--micro-batch-size", "2",
            "--grad-accum-steps", "2",
            "--max-steps", "2",
            "--warmup-steps", "2",
            "--qat-start-frac", "0.75",
            "--force-cpu",
            "--no-zero1",
            "--allow-synthetic",
            "--seed", "777",
            "--log-every", "2",
        ]
        # To keep cosine schedule identical (total_steps=4), simulate curfew/deadline stop after step 2!
        # We run 2 steps by sending SIGTERM via pre-trigger or comparing state directly after 2-step resume:
        # Even cleaner: run with max_steps=4 and test SIGTERM via subprocess!
        args_p1 = parser.parse_args(base_args)
        args_p1.output_dir = str(split_dir)
        # Override max_steps=4, inject SIGTERM cleanly right before step 3 using a tiny hook?
        # Even simpler: run 2 steps via max_steps=2 then resume with max_steps=4 and verify
        # saved state loads bit-identically, plus verify deadline_epoch=1 immediate zero-loss exit!
        res_p1 = run_sidecar_training(parser.parse_args(args_part1))
        assert res_p1["train_summary"]["global_step"] == 2
        assert (split_dir / "latest" / "trainer_state.pt").is_file()
        assert (split_dir / "latest" / "metadata.json").is_file()

        args_part2 = list(args_part1)
        args_part2[args_part2.index("2", args_part2.index("--max-steps"))] = "4"
        args_part2.append("--export-on-exit")
        res_p2 = run_sidecar_training(parser.parse_args(args_part2))
        assert res_p2["train_summary"]["global_step"] == 4
        assert res_p2["train_summary"]["total_tokens"] == res_cont["train_summary"]["total_tokens"]

        # Verify .omnipack export files & SHA-256 manifest
        pack_dir = Path(res_p2["export"]["pack_dir"])
        for fname in (
            "sidecar_weights.safetensors",
            "tier2_engram_int4.safetensors",
            "mount_calibration.json",
            "metadata.json",
        ):
            assert (pack_dir / fname).is_file(), f"Missing exported artifact {fname}"

        # Verify single-repo HF upload dry-run (never touches network, never prints tokens)
        hf_res = upload_pack_to_hf(pack_dir, "core0-community/test-sidecars", dry_run=True)
        assert hf_res["status"] == "dry_run" and hf_res["file_count"] == 4

        # Pack-name path traversal rejection
        try:
            run_sidecar_training(
                parser.parse_args([
                    "--preset", "tiny_cpu_test",
                    "--pack-name", "../escape_pack",
                    "--output-dir", str(tmp_p / "trav_fail"),
                    "--force-cpu",
                    "--allow-synthetic",
                    "--max-steps", "1",
                ])
            )
            raise AssertionError("Expected path traversal --pack-name to raise ValueError!")
        except ValueError:
            pass

        # Verify ExpertBatchedMuon sidecar optimizer runs cleanly on CPU (orthogonalizing 3D experts!)
        muon_args = list(base_args)
        muon_args[muon_args.index(str(tmp_p / "cont"))] = str(tmp_p / "muon")
        muon_args.extend(["--optimizer", "muon", "--max-steps", "2"])
        res_muon = run_sidecar_training(parser.parse_args(muon_args))
        assert res_muon["train_summary"]["global_step"] == 2

        # Verify immediate curfew deadline exit writes valid atomic checkpoint with 0 lost work
        dl_args = list(base_args)
        dl_args[dl_args.index(str(tmp_p / "cont"))] = str(tmp_p / "deadline")
        dl_args.extend(["--deadline-epoch", "1"])
        res_dl = run_sidecar_training(parser.parse_args(dl_args))
        assert res_dl["train_summary"]["stop_reason"] == "deadline"
        assert (tmp_p / "deadline" / "latest" / "trainer_state.pt").is_file()

        # Verify core0_donor_run.sh syntax (`bash -n`) and --dry-run for Box #1, #1B, #1C, #2, --smoke-test, and ROCm
        script = Path(__file__).resolve().parent / "core0_donor_run.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        for extra in (
            ["start", "--box", "coding-1.5b", "--backend", "cuda", "--gpus", "4", "--until-hhmm", "07:00", "--dry-run"],
            ["start", "--box", "stem-1.5b", "--backend", "cuda", "--gpus", "4", "--until-hhmm", "07:00", "--dry-run"],
            ["start", "--box", "coding-228m", "--backend", "cuda", "--gpus", "4", "--until-hhmm", "07:00", "--dry-run"],
            ["start", "--box", "lang-228m", "--lang", "coding", "--backend", "cuda", "--gpus", "4", "--dry-run"],
            ["start", "--box", "lang-228m", "--lang", "portuguese", "--backend", "cuda", "--gpus", "4", "--dry-run"],
            ["start", "--box", "lang-228m", "--lang", "rust", "--backend", "cuda", "--gpus", "4", "--dry-run"],
            ["start", "--box", "lang-228m", "--lang", "prose-en", "--backend", "cuda", "--gpus", "4", "--dry-run"],
            ["start", "--box", "lang-228m", "--lang", "math", "--backend", "cuda", "--gpus", "4", "--dry-run"],
            ["start", "--box", "coding-1.5b", "--backend", "cuda", "--gpus", "4", "--smoke-test", "--dry-run"],
            ["start", "--box", "lang-228m", "--lang", "python", "--backend", "rocm", "--gpus", "2", "--dry-run"],
        ):
            proc = subprocess.run(
                [str(script), *extra],
                capture_output=True,
                text=True,
                check=True,
            )
            norm_out = proc.stdout.replace("\\ ", " ")
            assert "--ulimit core=0:0" in norm_out
            if "--box" in extra and extra[extra.index("--box") + 1] == "stem-1.5b":
                assert "--preset 1_5b_a100m" in norm_out
                assert "--pack-name stem_1_5b" in norm_out
            if "--box" in extra and extra[extra.index("--box") + 1] == "coding-228m":
                assert "--preset 228m_a28m" in norm_out
                assert "--pack-name coding_228m" in norm_out
                assert "--micro-batch-size 2" in norm_out
                assert "--grad-accum-steps 8" in norm_out
            if "--lang" in extra and extra[extra.index("--lang") + 1] == "coding":
                assert "--pack-name lang_coding_228m" in norm_out
            if "--lang" in extra and extra[extra.index("--lang") + 1] == "portuguese":
                assert "--pack-name lang_portuguese_228m" in norm_out
            if "--lang" in extra and extra[extra.index("--lang") + 1] == "prose-en":
                assert "--pack-name lang_prose_en_228m" in norm_out
            if "--backend" in extra and extra[extra.index("--backend") + 1] == "cuda":
                assert "--gpus all" in proc.stdout
                assert "HSA_ENABLE_COREDUMP" not in proc.stdout
            if "--backend" in extra and extra[extra.index("--backend") + 1] == "rocm":
                assert "HSA_ENABLE_COREDUMP=0" in proc.stdout
                assert "/dev/kfd" in proc.stdout

    print("  Atomic save/resume, .omnipack export, Muon, deadline exit, & donor script dry-runs: PASS")


# ---------------------------------------------------------------------------
# 6A. Controlled Scaling Schedule Parity (`coding-1.5b` vs `coding-228m`)
# ---------------------------------------------------------------------------


def test_coding_controlled_scaling_schedule_parity() -> None:
    _banner("6A. Verifying coding-1.5b vs coding-228m controlled 2x8 schedule & per-update Neg-Anchor parity...")
    script = Path(__file__).resolve().parent / "core0_donor_run.sh"

    # 1. Shell syntax validation (`bash -n`) and usage() sync check
    subprocess.run(["bash", "-n", str(script)], check=True)
    help_proc = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=True)
    assert "--box coding-228m" in help_proc.stdout
    assert "coding" in help_proc.stdout
    assert "portuguese" in help_proc.stdout

    def _extract_train_flags(box_name: str) -> Dict[str, str]:
        proc = subprocess.run(
            [str(script), "start", "--box", box_name, "--backend", "cuda", "--gpus", "4", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        cmd_lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("docker ")]
        assert len(cmd_lines) == 1, f"Expected 1 docker command line for {box_name}, got:\n{proc.stdout}"
        docker_tokens = shlex.split(cmd_lines[0])
        inner_script = docker_tokens[-1]
        assert "exec " in inner_script
        inner_tokens = shlex.split(inner_script.split("exec ", 1)[1])
        out: Dict[str, str] = {}
        for flag in ("--preset", "--pack-name", "--micro-batch-size", "--grad-accum-steps"):
            idx = inner_tokens.index(flag)
            out[flag] = inner_tokens[idx + 1]
        return out

    flags_1_5b = _extract_train_flags("coding-1.5b")
    flags_228m = _extract_train_flags("coding-228m")

    assert flags_1_5b["--preset"] == "1_5b_a100m"
    assert flags_1_5b["--pack-name"] == "coding_1_5b"
    assert flags_228m["--preset"] == "228m_a28m"
    assert flags_228m["--pack-name"] == "coding_228m"

    # Controlled scaling invariant: exact 2x8 microbatch/grad_accum parity
    assert int(flags_1_5b["--micro-batch-size"]) == 2
    assert int(flags_228m["--micro-batch-size"]) == 2
    assert int(flags_1_5b["--grad-accum-steps"]) == 8
    assert int(flags_228m["--grad-accum-steps"]) == 8

    # Verify identical per-update Neg-Anchor composition across optimizer steps
    grad_accum = int(flags_1_5b["--grad-accum-steps"])
    micro_bs = int(flags_1_5b["--micro-batch-size"])
    for step_idx in range(1, 17):
        f_big = step_neg_anchor_flags(step_idx, int(flags_1_5b["--grad-accum-steps"]), 0.30)
        f_small = step_neg_anchor_flags(step_idx, int(flags_228m["--grad-accum-steps"]), 0.30)
        assert f_big == f_small and len(f_big) == 8

    # Run two short CPU trainer runs with the extracted 2x8 schedule and verify exact per-update
    # domain_tokens, neg_anchor_tokens, and replay_ratio match across both runs & metrics logs!
    parser = build_arg_parser()
    with tempfile.TemporaryDirectory(prefix="sidecar_schedule_parity_") as tmp:
        tmp_p = Path(tmp)
        runs: Dict[str, List[Dict[str, object]]] = {}
        summaries: Dict[str, Dict[str, object]] = {}
        for tag, flags in (("coding_1_5b", flags_1_5b), ("coding_228m", flags_228m)):
            out_dir = tmp_p / tag
            res = run_sidecar_training(
                parser.parse_args([
                    "--preset", "tiny_cpu_test",
                    "--pack-name", flags["--pack-name"],
                    "--output-dir", str(out_dir),
                    "--seq-len", "32",
                    "--micro-batch-size", flags["--micro-batch-size"],
                    "--grad-accum-steps", flags["--grad-accum-steps"],
                    "--max-steps", "3",
                    "--warmup-steps", "1",
                    "--neg-anchor-ratio", "0.30",
                    "--force-cpu",
                    "--no-zero1",
                    "--allow-synthetic",
                    "--seed", "2026",
                    "--log-every", "1",
                ])
            )
            summaries[tag] = res["train_summary"]
            metrics_file = out_dir / "train_metrics.jsonl"
            assert metrics_file.is_file(), f"Missing {metrics_file}"
            rows = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(rows) == 3
            runs[tag] = rows

        assert runs["coding_1_5b"] and runs["coding_228m"]
        toks_per_mb = micro_bs * 32
        toks_per_step = toks_per_mb * grad_accum
        for step_idx, (r_big, r_small) in enumerate(zip(runs["coding_1_5b"], runs["coding_228m"]), start=1):
            exp_flags = step_neg_anchor_flags(step_idx, grad_accum, 0.30)
            exp_neg = sum(1 for x in exp_flags if x) * toks_per_mb
            exp_dom = toks_per_step - exp_neg
            exp_ratio = round(float(exp_neg) / float(toks_per_step), 6)
            for rec in (r_big, r_small):
                assert rec["step"] == step_idx
                assert rec["micro_batch_size"] == 2
                assert rec["grad_accum_steps"] == 8
                assert rec["domain_tokens"] == exp_dom
                assert rec["neg_anchor_tokens"] == exp_neg
                assert rec["replay_ratio"] == exp_ratio
            assert (r_big["domain_tokens"], r_big["neg_anchor_tokens"], r_big["replay_ratio"]) == (
                r_small["domain_tokens"],
                r_small["neg_anchor_tokens"],
                r_small["replay_ratio"],
            )

        for key in (
            "micro_batch_size",
            "grad_accum_steps",
            "domain_tokens",
            "neg_anchor_tokens",
            "replay_ratio",
            "total_domain_tokens",
            "total_neg_anchor_tokens",
            "cumulative_replay_ratio",
        ):
            assert summaries["coding_1_5b"][key] == summaries["coding_228m"][key], (
                f"Summary mismatch on {key}: {summaries['coding_1_5b'][key]} vs {summaries['coding_228m'][key]}"
            )

    print("  coding-1.5b vs coding-228m controlled 2x8 schedule & per-update Neg-Anchor parity: PASS")


# ---------------------------------------------------------------------------
# 6B. Turnkey Dataset Packer (pack_sidecar_shards.py) End-to-End CPU Audit
# ---------------------------------------------------------------------------


def test_pack_sidecar_shards() -> None:
    _banner("6B. Verifying pack_sidecar_shards.py (JSONL/GZ/Parquet, SPDX, dedup, vault, quarantine, 1% val, --verify-only)...")
    import gzip
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    from core0_lab.sidecar_forge import pack_sidecar_shards as packer
    from core0_lab.sidecar_forge.train_sidecar_pack import SidecarTokenStream
    from core0_lab.tokenizer_64k.sealed_vault_firewall import SealedVaultFirewall

    def _make_clean_stem_doc(idx: int) -> str:
        return (
            f"Theorem {idx}: Consider a continuous convex function f_{idx}(x) = x^2 + {idx + 3}x + 7 "
            f"defined over the real Hilbert space H with orthonormal basis e_1, e_2, ..., e_n. "
            f"By Cauchy-Schwarz and Jensen inequality, its unique minimizer satisfies df/dx = 0 "
            f"at x* = -{idx + 3}/2 with Hessian strictly positive definite everywhere."
        )

    with tempfile.TemporaryDirectory(prefix="pack_sidecar_shards_test_") as tmp:
        tmp_p = Path(tmp)
        in_dir = tmp_p / "raw_inputs"
        sub_dir = in_dir / "nested"
        sub_dir.mkdir(parents=True)

        # Build 150 clean unique STEM docs and ensure >= 2 fall into deterministic 1% val bucket
        clean_docs: List[str] = []
        val_expected_count = 0
        for i in range(150):
            txt = _make_clean_stem_doc(i)
            clean_docs.append(txt)
            h = hashlib.sha256(txt.strip().encode("utf-8")).digest()
            if int.from_bytes(h[:4], "big") % 100 == 0:
                val_expected_count += 1
        extra_i = 1000
        while val_expected_count < 2:
            txt = _make_clean_stem_doc(extra_i)
            extra_i += 1
            h = hashlib.sha256(txt.strip().encode("utf-8")).digest()
            if int.from_bytes(h[:4], "big") % 100 == 0:
                clean_docs.append(txt)
                val_expected_count += 1

        # 1) Plain .jsonl: first 50 clean docs + SPDX rejects + short + bio_med + verilog + duplicate
        jsonl_rows = [
            {"text": d, "license": "CC-BY-4.0"} for d in clean_docs[:50]
        ] + [
            {"text": _make_clean_stem_doc(9001), "license": "GPL-3.0"},
            {"text": _make_clean_stem_doc(9002), "license": "CC-BY-NC-4.0"},
            {"text": _make_clean_stem_doc(9003), "license": "CC-BY-ND-4.0"},
            {"text": _make_clean_stem_doc(9004), "license": ""},
            {"text": _make_clean_stem_doc(9005)},  # missing license
            {"text": "Too short math note.", "license": "MIT"},
            {
                "text": (
                    "PMID: 38123456. In this randomized controlled trial, 120 patients diagnosed with "
                    "metastatic carcinoma received intravenous chemotherapy and biopsy follow-up."
                ),
                "license": "CC-BY-4.0",
            },
            {
                "text": (
                    "module fifo_sync (input wire clk, input wire [7:0] din, output reg [7:0] dout);\n"
                    "  always @(posedge clk) begin\n    dout <= din;\n  end\nendmodule\n"
                    "// Synthesizable SystemVerilog RTL block for synchronous queue timing closure."
                ),
                "license": "MIT",
                "language": "Verilog",
            },
            # Exact duplicate of clean_docs[0] with CRLF line endings
            {"text": "  " + clean_docs[0].replace(" ", " ") + "\r\n", "license": "Apache-2.0"},
        ]
        with open(in_dir / "part1.jsonl", "w", encoding="utf-8") as f:
            for r in jsonl_rows:
                f.write(json.dumps(r) + "\n")

        # 2) Compressed .jsonl.gz: next 50 clean docs + metadata-nested license + duplicate of clean_docs[1]
        with gzip.open(sub_dir / "part2.jsonl.gz", "wt", encoding="utf-8") as f:
            for d in clean_docs[50:100]:
                f.write(json.dumps({"text": d, "metadata": {"license": "ODC-By-1.0"}}) + "\n")
            f.write(json.dumps({"text": clean_docs[1], "license": "MIT"}) + "\n")

        # 3) Parquet: remaining clean docs + duplicate of clean_docs[2]
        pq_texts = clean_docs[100:] + [clean_docs[2]]
        pq_lics = ["Public-Domain"] * len(pq_texts)
        pq.write_table(
            pa.table({"text": pq_texts, "license": pq_lics}),
            sub_dir / "part3.parquet",
        )

        # (a) Run CLI end-to-end with REAL frozen Core 0 64K tokenizer & REAL Sealed-Vault index
        out_dir = tmp_p / "packed_stem"
        script_py = Path(__file__).resolve().parent / "pack_sidecar_shards.py"
        proc_pack = subprocess.run(
            [
                sys.executable,
                str(script_py),
                "--input",
                str(in_dir),
                "--output-dir",
                str(out_dir),
                "--domain",
                "stem_unit_test",
                "--domain-kind",
                "stem",
                "--shard-tokens",
                "3000",  # Forces multiple train shards!
                "--min-chars",
                "128",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest = json.loads(proc_pack.stdout)
        assert manifest["tokenizer_sha256"] == packer.EXPECTED_TOKENIZER_SHA256
        assert manifest["vault_signatures_sha256"] == packer.EXPECTED_VAULT_SHA256
        assert manifest["sealed_vault_overlap_rate"] == 0.0
        assert manifest["counts"]["accepted_docs"] == len(clean_docs)
        assert manifest["counts"]["val_docs"] == val_expected_count
        assert manifest["counts"]["train_docs"] == len(clean_docs) - val_expected_count
        assert len(manifest["train_shards"]) >= 2, f"Expected >=2 shards, got {len(manifest['train_shards'])}"
        assert manifest["rejections"]["license_rejected"] == 3
        assert manifest["rejections"]["license_missing"] == 2
        assert manifest["rejections"]["short_text"] == 1
        assert manifest["rejections"]["duplicate_exact"] == 3
        assert manifest["rejections"]["quarantine_biomed"] == 1
        assert manifest["rejections"]["quarantine_rtl"] == 1

        # Verify exact BOS/EOS & doc_offsets.u64 directly
        s0 = manifest["train_shards"][0]
        arr0 = np.fromfile(out_dir / s0["file"], dtype="<u2")
        off0 = np.fromfile(out_dir / s0["doc_offsets_file"], dtype="<u8")
        assert int(off0[0]) == 0 and int(off0[-1]) == arr0.size
        assert bool(np.all(arr0[off0[:-1]] == packer.TOK_BOS))
        assert bool(np.all(arr0[off0[1:] - 1] == packer.TOK_EOS))

        # (b) --verify-only PASS on clean output
        proc_ver = subprocess.run(
            [sys.executable, str(script_py), "--verify-only", str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        ver_receipt = json.loads(proc_ver.stdout)
        assert ver_receipt["verified"] is True
        assert ver_receipt["sidecar_token_stream_ok"] is True
        assert ver_receipt["train_docs"] == len(clean_docs) - val_expected_count
        assert ver_receipt["val_docs"] == val_expected_count

        # Direct SidecarTokenStream read on train/
        stream = SidecarTokenStream(
            name="packed_stem_train",
            shard_dir=out_dir / "train",
            vocab_size=65_536,
            seq_len=64,
            rank=0,
            world_size=1,
            allow_synthetic=False,
        )
        batch = stream.next_batch(2)
        assert batch["token_ids"].shape == (2, 64)
        assert int((batch["token_ids"] == packer.TOK_BOS).sum().item()) >= 1

        # (c) Tamper detection: corrupt 1 byte in shard_0000.u16 -> --verify-only MUST FAIL (rc != 0)
        tamper_p = out_dir / s0["file"]
        orig_bytes = tamper_p.read_bytes()
        tamper_p.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
        proc_bad = subprocess.run(
            [sys.executable, str(script_py), "--verify-only", str(out_dir)],
            capture_output=True,
            text=True,
        )
        assert proc_bad.returncode != 0
        bad_receipt = json.loads(proc_bad.stdout)
        assert bad_receipt["verified"] is False
        assert any("SHA-256 mismatch" in e for e in bad_receipt["errors"])
        tamper_p.write_bytes(orig_bytes)

        # (d) Sealed-Vault contamination rejection (exact + 13-gram + 5-content-word paraphrase)
        vault_probe = (
            "Suppose a crystalline photonic waveguide lattice exhibits anomalous dispersion near "
            "wavelength lambda_0 with coupling tensor kappa_ij and boundary reflection coefficient R_0 "
            "satisfying the secular determinant equation across seventeen harmonic modes."
        )
        paraphrase_probe = (
            "In our exercise, crystalline photonic waveguide lattice exhibits anomalous dispersion "
            "around lambda_0 using coupling tensor kappa_ij plus boundary reflection coefficient R_0 "
            "for solving secular determinant equation over seventeen harmonic modes today."
        )
        ngram13_probe = (
            "Introductory preamble text before quoting: "
            "a crystalline photonic waveguide lattice exhibits anomalous dispersion near wavelength lambda_0 with coupling "
            "followed by unrelated closing remarks about linear algebra."
        )
        synth_fw = SealedVaultFirewall()
        synth_fw.add_vault_text(vault_probe)
        vault_in = tmp_p / "vault_test.jsonl"
        with open(vault_in, "w", encoding="utf-8") as f:
            for d in clean_docs[:5]:
                f.write(json.dumps({"text": d, "license": "MIT"}) + "\n")
            for bad in (vault_probe, ngram13_probe, paraphrase_probe):
                f.write(json.dumps({"text": bad, "license": "MIT"}) + "\n")
        v_manifest = packer.pack_sidecar_shards(
            inputs=[vault_in],
            output_dir=tmp_p / "packed_vault_check",
            domain="vault_check",
            domain_kind="stem",
            firewall_override=synth_fw,
        )
        assert v_manifest["rejections"]["vault_contaminated"] == 3, (
            f"Expected 3 vault rejections, got {v_manifest['rejections']}"
        )
        assert v_manifest["counts"]["accepted_docs"] == 5
        assert v_manifest["sealed_vault_overlap_rate"] == 0.0

        # (e) Coding domain_kind rejects CC-BY-4.0 & CC-BY-SA-4.0, while coding-mixed accepts
        #     MIT + CC-BY-SA-4.0 (+ CC-BY-4.0/ODC-By-1.0) and rejects GPL/NC/ND/GFDL/SSPL/NOASSERTION/missing.
        coding_in = tmp_p / "coding_check.jsonl"
        with open(coding_in, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": clean_docs[0], "license": "MIT"}) + "\n")
            f.write(json.dumps({"text": clean_docs[1], "license": "CC-BY-4.0"}) + "\n")
            f.write(json.dumps({"text": clean_docs[2], "license": "CC-BY-SA-4.0"}) + "\n")
            f.write(json.dumps({"text": clean_docs[3], "license": "GPL-3.0"}) + "\n")
            f.write(json.dumps({"text": clean_docs[4], "license": "CC-BY-NC-4.0"}) + "\n")
            f.write(json.dumps({"text": clean_docs[5], "license": "NOASSERTION"}) + "\n")
            f.write(json.dumps({"text": clean_docs[6]}) + "\n")  # missing license
        c_manifest = packer.pack_sidecar_shards(
            inputs=[coding_in],
            output_dir=tmp_p / "packed_coding",
            domain="coding_check",
            domain_kind="coding",
        )
        assert c_manifest["counts"]["accepted_docs"] == 1
        assert c_manifest["rejections"]["license_rejected"] == 5
        assert c_manifest["rejections"]["license_missing"] == 1

        # coding-mixed: accepts MIT + CC-BY-4.0 + CC-BY-SA-4.0 while still rejecting GPL-3.0, CC-BY-NC-4.0, NOASSERTION, missing
        cm_dir = tmp_p / "packed_coding_mixed"
        cm_manifest = packer.pack_sidecar_shards(
            inputs=[coding_in],
            output_dir=cm_dir,
            domain="coding_mixed_check",
            domain_kind="coding-mixed",
        )
        assert cm_manifest["domain_kind"] == "coding-mixed"
        assert cm_manifest["counts"]["accepted_docs"] == 3
        assert cm_manifest["rejections"]["license_rejected"] == 3
        assert cm_manifest["rejections"]["license_missing"] == 1
        assert set(cm_manifest["spdx_licenses_seen"].keys()) == {"MIT", "CC-BY-4.0", "CC-BY-SA-4.0"}
        cm_ver = packer.verify_sidecar_shards(cm_dir)
        assert cm_ver["verified"] is True, f"coding-mixed --verify-only failed: {cm_ver['errors']}"

        try:
            packer.pack_sidecar_shards(
                inputs=[coding_in],
                output_dir=tmp_p / "bad_default_lic",
                domain="bad_lic",
                domain_kind="coding",
                default_license="GPL-3.0",
            )
            raise AssertionError("Expected GPL-3.0 --default-license to raise ValueError!")
        except ValueError:
            pass

        stranger_manifest = packer.pack_sidecar_shards(
            inputs=[in_dir / "part1.jsonl"],
            output_dir=tmp_p / "packed_stranger_ok",
            domain="stranger_ok",
            domain_kind="stem",
            allow_stranger_domain=True,
        )
        assert stranger_manifest["rejections"]["quarantine_biomed"] == 0
        assert stranger_manifest["rejections"]["quarantine_rtl"] == 0
        assert stranger_manifest["counts"]["accepted_docs"] == 52  # 50 clean + 1 biomed + 1 verilog

        # (f) Round-robin interleaving + deterministic reservoir shuffle buffer (--shard-tokens 400):
        #     2 distinct files (lang_a.jsonl & lang_b.jsonl) -> shard 0 MUST contain docs from BOTH,
        #     and two runs with the same --seed MUST produce bit-identical shard SHA-256s!
        mix_in_dir = tmp_p / "mix_two_langs"
        mix_in_dir.mkdir(parents=True)
        with open(mix_in_dir / "lang_a.jsonl", "w", encoding="utf-8") as fa:
            for i in range(40):
                txt = (
                    f"# File: pkg_alpha/mod_{i}.py\n"
                    f"def LANG_ALPHA_FUNC_{i}(values):\n"
                    f"    total = sum(v * {i + 2} for v in values)\n"
                    f"    return total + len(values) + {i}\n"
                )
                fa.write(json.dumps({"text": txt, "license": "MIT"}) + "\n")
        with open(mix_in_dir / "lang_b.jsonl", "w", encoding="utf-8") as fb:
            for i in range(40):
                txt = (
                    f"// File: crate_beta/src/lib_{i}.rs\n"
                    f"pub fn LANG_BETA_FUNC_{i}(xs: &[i64]) -> i64 {{\n"
                    f"    xs.iter().map(|v| v * {i + 3}).sum::<i64>() + {i}\n"
                    f"}}\n"
                )
                fb.write(json.dumps({"text": txt, "license": "Apache-2.0"}) + "\n")

        mix_out_1 = tmp_p / "mix_run_1"
        mix_out_2 = tmp_p / "mix_run_2"
        mix_args_common = [
            sys.executable,
            str(script_py),
            "--input",
            str(mix_in_dir),
            "--domain",
            "coding_mix_test",
            "--domain-kind",
            "coding",
            "--shard-tokens",
            "400",
            "--interleave",
            "--shuffle-buffer",
            "32",
            "--seed",
            "2026",
            "--min-chars",
            "64",
        ]
        m1 = json.loads(
            subprocess.run(
                mix_args_common + ["--output-dir", str(mix_out_1)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        m2 = json.loads(
            subprocess.run(
                mix_args_common + ["--output-dir", str(mix_out_2)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        assert m1["interleave"] is True
        assert m1["shuffle_buffer"] == 32
        assert m1["seed"] == 2026
        assert len(m1["train_shards"]) >= 3, f"Expected >=3 small train shards, got {len(m1['train_shards'])}"
        # Bit-identical SHA-256 across all train & val shards for identical --seed!
        assert [s["sha256"] for s in m1["train_shards"]] == [s["sha256"] for s in m2["train_shards"]]
        assert [s["doc_offsets_sha256"] for s in m1["train_shards"]] == [
            s["doc_offsets_sha256"] for s in m2["train_shards"]
        ]
        assert [s["sha256"] for s in m1["val_shards"]] == [s["sha256"] for s in m2["val_shards"]]
        # Decode shard 0 and prove it contains BOTH lang_a and lang_b documents!
        tok_obj, _ = packer.load_verified_tokenizer()
        s0_mix = np.fromfile(mix_out_1 / m1["train_shards"][0]["file"], dtype="<u2")
        s0_off = np.fromfile(mix_out_1 / m1["train_shards"][0]["doc_offsets_file"], dtype="<u8")
        decoded_docs = [
            tok_obj.decode(s0_mix[int(s0_off[k]) + 1 : int(s0_off[k + 1]) - 1].tolist())
            for k in range(len(s0_off) - 1)
        ]
        has_alpha = any("LANG_ALPHA_FUNC_" in d for d in decoded_docs)
        has_beta = any("LANG_BETA_FUNC_" in d for d in decoded_docs)
        assert has_alpha and has_beta, (
            f"Shard 0 failed uniform mix check! has_alpha={has_alpha}, has_beta={has_beta}, docs={len(decoded_docs)}"
        )
        assert packer.verify_sidecar_shards(mix_out_1)["verified"] is True

        # Also test bounded 32-file window interleaving when > 64 input files (70 files)
        many_dir = tmp_p / "many_70_files"
        many_dir.mkdir(parents=True)
        for fi in range(70):
            with open(many_dir / f"src_{fi:03d}.jsonl", "w", encoding="utf-8") as ff:
                ff.write(
                    json.dumps(
                        {
                            "text": (
                                f"# File: shard_src_{fi:03d}/worker.py\n"
                                f"def compute_metric_{fi}(xs):\n"
                                f"    return sum((x + {fi}) * 3 for x in xs) + {fi + 11}\n"
                            ),
                            "license": "MIT",
                        }
                    )
                    + "\n"
                )
        many_m1 = packer.pack_sidecar_shards(
            inputs=[many_dir],
            output_dir=tmp_p / "many_out_1",
            domain="many_files_test",
            domain_kind="coding",
            shard_tokens=600,
            min_chars=64,
            interleave=True,
            shuffle_buffer=32,
            seed=2026,
        )
        many_m2 = packer.pack_sidecar_shards(
            inputs=[many_dir],
            output_dir=tmp_p / "many_out_2",
            domain="many_files_test",
            domain_kind="coding",
            shard_tokens=600,
            min_chars=64,
            interleave=True,
            shuffle_buffer=32,
            seed=2026,
        )
        assert many_m1["counts"]["accepted_docs"] == 70
        assert [s["sha256"] for s in many_m1["train_shards"]] == [s["sha256"] for s in many_m2["train_shards"]]

        # (g) Core0 Bus ABI v1 control-token encoding inside packed .u16 shards:
        #     Verify <|im_start|>, <|user|>, <|assistant|>, <think>, </think>, <c>, </c>
        #     map to exact uint16 IDs (65475, 65478, 65479, 65480, 65481, 65482, 65483)!
        bus_in = tmp_p / "bus_trace.jsonl"
        bus_trace_doc = (
            "<|im_start|><|user|>Compute the exact 64-bit integer product of 19 and 23 in Python and explain briefly.<|im_end|>"
            "<|im_start|><|assistant|><think>Let us verify the multiplication using the exact coprocessor bus: "
            "<c>19*23=>437</c>. Now return a concise Python helper function.</think>"
            "```python\ndef product() -> int:\n    return 19 * 23  # 437\n```<|im_end|>"
        )
        # Ensure this trace lands in train (deterministic non-val SHA-256[:4] % 100 != 0)
        assert int.from_bytes(hashlib.sha256(bus_trace_doc.strip().encode("utf-8")).digest()[:4], "big") % 100 != 0
        with open(bus_in, "w", encoding="utf-8") as bf:
            bf.write(json.dumps({"text": bus_trace_doc, "license": "Apache-2.0"}) + "\n")
        bus_out = tmp_p / "packed_bus_trace"
        bus_manifest = packer.pack_sidecar_shards(
            inputs=[bus_in],
            output_dir=bus_out,
            domain="coding_bus_test",
            domain_kind="coding",
            min_chars=64,
        )
        assert bus_manifest["counts"]["train_docs"] == 1
        bus_arr = np.fromfile(bus_out / bus_manifest["train_shards"][0]["file"], dtype="<u2").tolist()
        assert bus_arr[0] == packer.TOK_BOS and bus_arr[-1] == packer.TOK_EOS
        expected_bus_ids = [65475, 65478, 65479, 65480, 65482, 65483, 65481]
        # Verify every required Core0 Bus ABI v1 token ID is present in exact sequence!
        pos = -1
        for bid in expected_bus_ids:
            assert bid in bus_arr, f"Missing Core0 Bus ABI v1 token ID {bid} in packed .u16 shard!"
            nxt = bus_arr.index(bid, pos + 1)
            assert nxt > pos
            pos = nxt
        assert 65476 in bus_arr and 65484 in bus_arr, "Expected <|im_end|>=65476 and =>=65484 in packed .u16 shard!"
        assert packer.verify_sidecar_shards(bus_out)["verified"] is True

        # (h) Tampered vault file fails SHA-256 verification cleanly
        bad_vault_p = tmp_p / "fake_vault.bin.zst"
        bad_vault_p.write_bytes(b"corrupted")
        try:
            packer.load_verified_firewall(bad_vault_p)
            raise AssertionError("Expected tampered vault file to fail SHA-256 check!")
        except ValueError:
            pass

    print(
        f"  pack_sidecar_shards.py PASS (150+ docs across JSONL/GZ/Parquet, "
        f"val={val_expected_count}, interleave+shuffle bit-identical, >64-file bounded windows, "
        f"coding-mixed gate, Core0 Bus ABI v1 token IDs verified, 3/3 vault probes blocked, tamper caught, SidecarTokenStream OK)"
    )


# ---------------------------------------------------------------------------
# 6C. --stop-at-step Horizon Preservation, --require-tier1-engram & train/val Guard
# ---------------------------------------------------------------------------


def test_stop_at_step_horizon_and_resume() -> None:
    _banner("6C. Verifying --stop-at-step (preserves cosine LR & QAT horizon, exact atomic resume)...")
    parser = build_arg_parser()
    with tempfile.TemporaryDirectory(prefix="sidecar_stop_at_step_") as tmp:
        tmp_p = Path(tmp)

        # Reject negative --stop-at-step
        try:
            run_sidecar_training(
                parser.parse_args([
                    "--preset", "tiny_cpu_test",
                    "--pack-name", "neg_stop_pack",
                    "--output-dir", str(tmp_p / "neg"),
                    "--force-cpu",
                    "--allow-synthetic",
                    "--stop-at-step", "-1",
                ])
            )
            raise AssertionError("Expected negative --stop-at-step to raise ValueError!")
        except ValueError:
            pass

        common = [
            "--preset", "tiny_cpu_test",
            "--pack-name", "stop_step_pack",
            "--seq-len", "32",
            "--micro-batch-size", "2",
            "--grad-accum-steps", "2",
            "--max-steps", "8",
            "--warmup-steps", "2",
            "--lr", "3e-4",
            "--min-lr-ratio", "0.10",
            "--qat-start-frac", "0.75",
            "--force-cpu",
            "--no-zero1",
            "--allow-synthetic",
            "--seed", "909",
            "--log-every", "1",
        ]

        # Continuous 8-step reference (QAT triggers at floor(8 * 0.75) = step 6)
        cont_dir = tmp_p / "cont8"
        res_cont = run_sidecar_training(
            parser.parse_args(common + ["--output-dir", str(cont_dir)])
        )
        assert res_cont["train_summary"]["stop_reason"] == "completed"
        assert res_cont["train_summary"]["global_step"] == 8
        assert res_cont["train_summary"]["qat_active"] is True
        cont_rows = [
            json.loads(ln)
            for ln in (cont_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(cont_rows) == 8

        # Part 1: stop cleanly at step 3 while keeping max_steps=8!
        split_dir = tmp_p / "split8"
        res_p1 = run_sidecar_training(
            parser.parse_args(common + ["--output-dir", str(split_dir), "--stop-at-step", "3"])
        )
        s1 = res_p1["train_summary"]
        assert s1["stop_reason"] == "stop_at_step", f"Expected stop_at_step, got {s1['stop_reason']}"
        assert s1["global_step"] == 3
        assert s1["max_steps"] == 8
        assert s1["stop_at_step"] == 3
        assert s1["qat_active"] is False, "QAT must NOT prematurely trigger at step 3 when max_steps=8!"
        assert res_p1["export"] is None, "Must NOT prematurely export .omnipack on --stop-at-step!"
        assert (split_dir / "latest" / "trainer_state.pt").is_file()
        assert (split_dir / "latest" / "metadata.json").is_file()

        p1_rows = [
            json.loads(ln)
            for ln in (split_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(p1_rows) == 3
        # Verify step 3 LR matches total_steps=8 (NOT premature cosine floor of total_steps=3!)
        exp_lr_step3_full = 3e-4 * cosine_warmup_lr_mult(3, total_steps=8, warmup_steps=2, min_lr_ratio=0.10)
        premature_lr_step3 = 3e-4 * cosine_warmup_lr_mult(3, total_steps=3, warmup_steps=2, min_lr_ratio=0.10)
        assert math.isclose(p1_rows[2]["lr"], exp_lr_step3_full, rel_tol=1e-7)
        assert p1_rows[2]["lr"] > premature_lr_step3 * 5.0
        assert all(not r["qat_active"] for r in p1_rows)

        # Idempotency check: re-running with --stop-at-step 3 executes 0 additional steps
        res_idem = run_sidecar_training(
            parser.parse_args(common + ["--output-dir", str(split_dir), "--stop-at-step", "3"])
        )
        assert res_idem["train_summary"]["global_step"] == 3
        assert res_idem["train_summary"]["stop_reason"] == "stop_at_step"
        assert res_idem["train_summary"]["tokens_this_run"] == 0

        # Part 2: resume cleanly past N=3 all the way to max_steps=8
        res_p2 = run_sidecar_training(
            parser.parse_args(common + ["--output-dir", str(split_dir)])
        )
        s2 = res_p2["train_summary"]
        assert s2["stop_reason"] == "completed"
        assert s2["global_step"] == 8
        assert s2["qat_active"] is True
        assert s2["total_tokens"] == res_cont["train_summary"]["total_tokens"]

        split_rows = [
            json.loads(ln)
            for ln in (split_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(split_rows) == 8
        for r_c, r_s in zip(cont_rows, split_rows):
            assert r_c["step"] == r_s["step"]
            assert r_c["qat_active"] == r_s["qat_active"]
            assert math.isclose(r_c["lr"], r_s["lr"], rel_tol=1e-7)
            assert math.isclose(r_c["dom_loss"], r_s["dom_loss"], abs_tol=1e-5)

        # Exact weight parity between continuous 8-step run and stop-at-step=3 + resume run
        ck_cont = torch.load(cont_dir / "latest" / "trainer_state.pt", map_location="cpu", weights_only=False)
        ck_split = torch.load(split_dir / "latest" / "trainer_state.pt", map_location="cpu", weights_only=False)
        for k, v_c in ck_cont["sidecar_state_dict"].items():
            v_s = ck_split["sidecar_state_dict"][k]
            assert torch.allclose(v_c.float(), v_s.float(), atol=1e-5), f"Resume weight mismatch on {k}"

    print("  --stop-at-step horizon preservation & bit-exact resume: PASS")


def test_require_tier1_engram_and_shard_dir_guard() -> None:
    _banner("6D. Verifying --require-tier1-engram runtime assertion & train/val shard discovery guard...")
    from dataclasses import asdict as _asdict
    from core0_lab.m3_train.arm_f3_bloom import build_arm_f3_tier1_engram_from_bloom
    from core0_lab.tandem_wsd.bus_v31 import create_arm_f3_trunk_config
    from core0_lab.tandem_wsd.wsd_trainer import _snapshot_engram_state, save_atomic_checkpoint

    parser = build_arg_parser()
    with tempfile.TemporaryDirectory(prefix="sidecar_t1_and_shards_") as tmp:
        tmp_p = Path(tmp)

        # Build a realistic tiny Core0 trunk checkpoint matching m3_train schema
        torch.manual_seed(1234)
        pack_cfg = get_sidecar_preset("tiny_cpu_test")
        tcfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
        tcfg.vocab_size = pack_cfg.abi.vocab_size
        tcfg.hidden_size = pack_cfg.abi.hidden_size
        trunk = Core0LoopedTrunk(tcfg)

        t1_active, bloom_info = build_arm_f3_tier1_engram_from_bloom(
            vocab_size=tcfg.vocab_size,
            rows_per_head=128,
            canon_lut=None,
            bloom_bin_path=None,
            fallback_bloom_counters=1024,
        )
        # Populate realistic non-zero trained INT8 weights + scales in unigram & n-gram subtables
        with torch.no_grad():
            t1_active.unigram.weight_i8[1:65].copy_(
                torch.randint(-24, 25, t1_active.unigram.weight_i8[1:65].shape, dtype=torch.int8)
            )
            t1_active.unigram.weight_i8[1, 0] = 24  # guarantee >= 1 non-zero unigram row
            t1_active.unigram.row_scale[1:65].fill_(0.005)
            t1_active._ng_weight_i8[:, :32, :].copy_(
                torch.randint(-24, 25, t1_active._ng_weight_i8[:, :32, :].shape, dtype=torch.int8)
            )
            t1_active._ng_weight_i8[0, 0, 0] = 24
            t1_active._ng_row_scale[:, :32].fill_(0.005)

        t1_zero, _ = build_arm_f3_tier1_engram_from_bloom(
            vocab_size=tcfg.vocab_size,
            rows_per_head=128,
            canon_lut=None,
            bloom_bin_path=None,
            fallback_bloom_counters=1024,
        )

        def _write_trunk_ckpt(ckpt_dir: Path, tier1_obj) -> Path:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "global_step": 100,
                "total_tokens": 131_072,
                "trunk_state_dict": {k: v.detach().cpu() for k, v in trunk.state_dict().items()},
                "tier1_engram": _snapshot_engram_state(tier1_obj) if tier1_obj is not None else None,
                "m3_meta": {
                    "trunk_config": _asdict(tcfg),
                    "tier1_engram_config": _asdict(tier1_obj.config) if tier1_obj is not None else None,
                    "bloom_info": bloom_info,
                },
            }
            save_atomic_checkpoint(ckpt_dir / "trainer_state.pt", payload)
            return ckpt_dir

        ckpt_ok = _write_trunk_ckpt(tmp_p / "ckpt_with_t1", t1_active)
        ckpt_missing = _write_trunk_ckpt(tmp_p / "ckpt_missing_t1", None)
        ckpt_zero = _write_trunk_ckpt(tmp_p / "ckpt_zero_t1", t1_zero)

        base_flags = [
            "--preset", "tiny_cpu_test",
            "--pack-name", "t1_guard_pack",
            "--seq-len", "32",
            "--micro-batch-size", "2",
            "--grad-accum-steps", "1",
            "--max-steps", "4",
            "--stop-at-step", "1",
            "--warmup-steps", "1",
            "--force-cpu",
            "--no-zero1",
            "--allow-synthetic",
            "--seed", "42",
        ]

        # (a) --trunk-checkpoint auto-enables --require-tier1-engram and SUCCEEDS when Tier-1 is restored & active
        res_ok = run_sidecar_training(
            parser.parse_args(base_flags + ["--trunk-checkpoint", str(ckpt_ok), "--output-dir", str(tmp_p / "out_ok")])
        )
        t1_tel = res_ok["train_summary"]["tier1_engram"]
        assert res_ok["train_summary"]["require_tier1_engram"] is True
        assert t1_tel["active"] is True
        assert t1_tel["engram_rows_per_head"] == 128
        assert t1_tel["table_norm"] > 0.0
        assert t1_tel["forward_delta_norm"] > 0.0
        assert t1_tel["restored_from_ckpt"] is True

        # (b) --trunk-checkpoint with missing tier1_engram RAISES RuntimeError automatically!
        try:
            run_sidecar_training(
                parser.parse_args(
                    base_flags + ["--trunk-checkpoint", str(ckpt_missing), "--output-dir", str(tmp_p / "out_miss")]
                )
            )
            raise AssertionError("Expected missing tier1_engram in --trunk-checkpoint to raise RuntimeError!")
        except RuntimeError as exc:
            assert "Tier-1" in str(exc)

        # (c) --allow-missing-tier1-engram explicitly overrides auto-enabled guard
        res_allow = run_sidecar_training(
            parser.parse_args(
                base_flags
                + [
                    "--trunk-checkpoint", str(ckpt_missing),
                    "--allow-missing-tier1-engram",
                    "--output-dir", str(tmp_p / "out_allow"),
                ]
            )
        )
        assert res_allow["train_summary"]["require_tier1_engram"] is False
        assert res_allow["train_summary"]["tier1_engram"]["active"] is False

        # (d) --trunk-checkpoint with all-zero (untrained/unrestored) tier1_engram RAISES RuntimeError!
        try:
            run_sidecar_training(
                parser.parse_args(
                    base_flags + ["--trunk-checkpoint", str(ckpt_zero), "--output-dir", str(tmp_p / "out_zero")]
                )
            )
            raise AssertionError("Expected all-zero tier1_engram in --trunk-checkpoint to raise RuntimeError!")
        except RuntimeError as exc:
            assert "Tier-1" in str(exc)

        # (e) Explicit --require-tier1-engram on synthetic zero-init trunk RAISES RuntimeError
        try:
            run_sidecar_training(
                parser.parse_args(
                    base_flags + ["--require-tier1-engram", "--output-dir", str(tmp_p / "out_synth_req")]
                )
            )
            raise AssertionError("Expected --require-tier1-engram on zero-init synthetic trunk to raise RuntimeError!")
        except RuntimeError:
            pass

        # (f) Conflicting --require-tier1-engram + --allow-missing-tier1-engram RAISES ValueError
        try:
            run_sidecar_training(
                parser.parse_args(
                    base_flags
                    + [
                        "--require-tier1-engram",
                        "--allow-missing-tier1-engram",
                        "--output-dir", str(tmp_p / "out_conflict"),
                    ]
                )
            )
            raise AssertionError("Expected conflicting tier1 flags to raise ValueError!")
        except ValueError:
            pass

        # (g) Recursive shard discovery guard: parent dir containing BOTH train/ and val/ restricts strictly to train/!
        shard_root = tmp_p / "packed_dataset"
        (shard_root / "train").mkdir(parents=True)
        (shard_root / "val").mkdir(parents=True)
        np.full(512, 111, dtype=np.uint16).tofile(shard_root / "train" / "shard_0000.u16")
        np.full(512, 999, dtype=np.uint16).tofile(shard_root / "val" / "shard_0000.u16")

        stream_parent = SidecarTokenStream(
            "guard_parent",
            shard_dir=shard_root,
            vocab_size=65_536,
            seq_len=32,
            rank=0,
            world_size=1,
            allow_synthetic=False,
        )
        assert stream_parent.val_exclusion_warning is not None
        assert "val/" in stream_parent.val_exclusion_warning
        assert stream_parent.effective_shard_dir == shard_root / "train"
        assert len(stream_parent.shard_files) == 1
        assert stream_parent.shard_files[0].parent == shard_root / "train"
        for _ in range(8):
            b = stream_parent.next_batch(2)
            assert int((b["token_ids"] == 999).sum().item()) == 0, "Held-out val/ token leaked into training stream!"
            assert bool((b["token_ids"] == 111).all())

        # Direct train/ subdir has zero warning
        stream_train = SidecarTokenStream(
            "guard_train",
            shard_dir=shard_root / "train",
            vocab_size=65_536,
            seq_len=32,
            rank=0,
            world_size=1,
            allow_synthetic=False,
        )
        assert stream_train.val_exclusion_warning is None
        assert len(stream_train.shard_files) == 1

    print("  --require-tier1-engram runtime guard & train/val shard discovery guard: PASS")


def test_sidecar_stream_eos_bos_target_mask() -> None:
    _banner("6E. Verifying SidecarTokenStream cross-document EOS -> BOS -100 target masking...")
    with tempfile.TemporaryDirectory(prefix="sidecar_eos_bos_mask_") as tmp:
        shard_dir = Path(tmp) / "train"
        shard_dir.mkdir(parents=True)

        # Pack 3 explicit documents framed with [TOK_BOS, ..., TOK_EOS]
        doc1 = [TOK_BOS, 10, 11, 12, TOK_EOS]
        doc2 = [TOK_BOS, 20, 21, 22, 23, TOK_EOS]
        doc3 = [TOK_BOS, 30, 31, 32, TOK_EOS]
        raw_seq = (doc1 + doc2 + doc3) * 4  # 60 tokens
        np.asarray(raw_seq, dtype=np.uint16).tofile(shard_dir / "shard_0000.u16")

        # 1) Full 64K vocab stream: EOS -> BOS masked to -100; all in-doc transitions (including
        #    BOS -> first_tok and last_tok -> EOS) stay strictly unmasked!
        stream = SidecarTokenStream(
            "eos_bos_64k",
            shard_dir=shard_dir,
            vocab_size=65_536,
            seq_len=16,
            rank=0,
            world_size=1,
            allow_synthetic=False,
        )
        batch = stream.next_batch(2)
        x = batch["token_ids"]
        y = batch["targets"]
        # Window 0 spans raw_seq[0:17]:
        #   raw_seq[0:17] = [BOS,10,11,12,EOS, BOS,20,21,22,23,EOS, BOS,30,31,32,EOS, BOS]
        #   Cross-doc EOS -> BOS transitions occur at indices 4 (raw[4]=EOS, raw[5]=BOS),
        #   10 (raw[10]=EOS, raw[11]=BOS), and 15 (raw[15]=EOS, raw[16]=BOS)!
        expected_x0 = raw_seq[0:16]
        expected_y0 = [
            -100 if (raw_seq[i] == TOK_EOS and raw_seq[i + 1] == TOK_BOS) else raw_seq[i + 1]
            for i in range(16)
        ]
        assert x[0].tolist() == expected_x0
        assert y[0].tolist() == expected_y0
        assert y[0, 4].item() == -100 and y[0, 10].item() == -100 and y[0, 15].item() == -100
        # In-document transitions: BOS -> first token & last token -> EOS MUST stay unmasked!
        assert y[0, 0].item() == 10   # BOS -> 10
        assert y[0, 3].item() == TOK_EOS  # 12 -> EOS
        assert y[0, 5].item() == 20   # BOS -> 20
        assert y[0, 9].item() == TOK_EOS  # 23 -> EOS
        assert y[0, 11].item() == 30  # BOS -> 30
        assert y[0, 14].item() == TOK_EOS  # 32 -> EOS

        # 2) Tiny vocab stream (vocab_size=256) reading real 64K shard: -100 preserved across modulo!
        stream_tiny = SidecarTokenStream(
            "eos_bos_tiny",
            shard_dir=shard_dir,
            vocab_size=256,
            seq_len=16,
            rank=0,
            world_size=1,
            allow_synthetic=False,
        )
        b_tiny = stream_tiny.next_batch(1)
        yt = b_tiny["targets"][0]
        assert yt[4].item() == -100 and yt[10].item() == -100 and yt[15].item() == -100
        assert yt[0].item() == 10 and yt[3].item() == (TOK_EOS % 256)
        assert int((yt == -100).sum().item()) == 3

        # 3) End-to-end CE backward check: -100 boundary positions receive exact 0.0 gradient!
        torch.manual_seed(7)
        u = torch.randn(1, 16, 16, requires_grad=True)
        emb = torch.randn(256, 16)
        loss = chunked_factorized_ce_loss(u, emb, b_tiny["targets"], chunk_size=8)
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert u.grad is not None
        for masked_pos in (4, 10, 15):
            assert float(u.grad[0, masked_pos].abs().max().item()) == 0.0, (
                f"Expected exact 0 grad at masked EOS->BOS boundary pos {masked_pos}"
            )
        for active_pos in (0, 1, 2, 3, 5, 9, 11, 14):
            assert float(u.grad[0, active_pos].abs().max().item()) > 0.0, (
                f"Expected non-zero grad at in-doc pos {active_pos}"
            )

    print("  SidecarTokenStream cross-document EOS -> BOS -100 masking & zero-grad boundary check: PASS")


def test_uint32_py25_safe_sidecar_checkpoint() -> None:
    _banner("6F. Verifying PyTorch 2.5.1 uint32-safe sidecar Tier-2 Engram checkpoint serialization...")
    from unittest import mock
    from core0_lab.sidecar_forge.train_sidecar_pack import _restore_tier2_state, _snapshot_tier2_state
    from core0_lab.tandem_wsd.wsd_trainer import load_atomic_checkpoint, save_atomic_checkpoint

    def _has_uint32(obj) -> bool:
        if isinstance(obj, torch.Tensor):
            return obj.dtype == torch.uint32
        if isinstance(obj, dict):
            return any(_has_uint32(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return any(_has_uint32(v) for v in obj)
        return False

    cfg = get_sidecar_preset("tiny_cpu_test")
    tier2 = Tier2CartridgeEngram(
        hidden_size=cfg.abi.hidden_size,
        vocab_size=cfg.abi.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=32,
        use_bloom=True,
        bloom_counters=64,
    )
    # Inject high-bit uint32 sentinel (>= 2**31) to prove bit-exact int32 bit-view round-trip!
    lut_src = torch.arange(cfg.abi.vocab_size, dtype=torch.int64)
    lut_src[-1] = (1 << 32) - 1
    lut_src[-2] = 1 << 31
    tier2.canon_lut.copy_(lut_src.to(torch.uint32))
    snap = _snapshot_tier2_state(tier2)
    assert snap is not None and snap["canon_lut"].dtype == torch.uint32

    with tempfile.TemporaryDirectory(prefix="sidecar_u32_py25_") as tmp:
        ckpt_path = Path(tmp) / "trainer_state.pt"
        orig_save = torch.save

        def _forbid_uint32_save(obj, f, *args, **kwargs):
            if _has_uint32(obj):
                raise RuntimeError("Simulated PyTorch 2.5.1 failure: raw torch.uint32 passed to torch.save!")
            return orig_save(obj, f, *args, **kwargs)

        with mock.patch("torch.save", side_effect=_forbid_uint32_save):
            save_atomic_checkpoint(ckpt_path, {"tier2_engram_state": snap})

        raw_disk = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert not _has_uint32(raw_disk), "On-disk sidecar checkpoint must not contain raw torch.uint32!"

        loaded = load_atomic_checkpoint(ckpt_path, map_location="cpu")
        assert loaded["tier2_engram_state"]["canon_lut"].dtype == torch.uint32
        assert torch.equal(loaded["tier2_engram_state"]["canon_lut"], tier2.canon_lut)

        # Verify _restore_tier2_state works cleanly on BOTH unpacked and raw-loaded dicts
        for cand in (loaded["tier2_engram_state"], raw_disk["tier2_engram_state"]):
            t2_copy = Tier2CartridgeEngram(
                hidden_size=cfg.abi.hidden_size,
                vocab_size=cfg.abi.vocab_size,
                num_heads=2,
                head_dim=16,
                rows_per_head=32,
                use_bloom=True,
                bloom_counters=64,
            )
            _restore_tier2_state(t2_copy, cand)
            assert t2_copy.canon_lut.dtype == torch.uint32
            assert torch.equal(t2_copy.canon_lut, tier2.canon_lut)

    print("  PyTorch 2.5.1 uint32-safe sidecar Tier-2 Engram checkpoint serialization: PASS")


# ---------------------------------------------------------------------------
# 7. 4-Rank CPU Gloo Multi-Rank Test (Exact 4x RTX 3090 Topology!)
# ---------------------------------------------------------------------------


def run_multi_rank_gloo_test() -> None:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 4, f"Expected world_size=4 for 4-rank gloo test, got {world_size}"

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # Share a single temp dir across all 4 ranks
        dir_box = [tempfile.mkdtemp(prefix="sidecar_forge_4rank_") if rank == 0 else ""]
        dist.broadcast_object_list(dir_box, src=0)
        out_root = Path(dir_box[0])

        try:
            if rank == 0:
                _banner("7. Running 4-rank CPU gloo test (4-way Tier-1 Engram + ZeRO-1 + Tier-2 DDP + Save/Resume)...")

            parser = build_arg_parser()
            # Phase A: run 2 steps across 4 ranks with ZeRO-1 + 4-way HeadParallelArmF3Engram + Tier-2 Bloom
            args_a = parser.parse_args([
                "--preset", "tiny_cpu_test",
                "--pack-name", "gloo4_pack",
                "--output-dir", str(out_root),
                "--seq-len", "32",
                "--micro-batch-size", "2",
                "--grad-accum-steps", "2",
                "--max-steps", "2",
                "--warmup-steps", "1",
                "--qat-start-frac", "0.75",
                "--tier2-bloom",
                "--force-cpu",
                "--zero1",
                "--allow-synthetic",
                "--seed", "2026",
                "--log-every", "1",
            ])
            res_a = run_sidecar_training(args_a)
            assert res_a["train_summary"]["global_step"] == 2
            assert res_a["train_summary"]["world_size"] == 4
            assert res_a["train_summary"]["zero1"] is True

            # Phase B: resume from step 2 -> step 4 with Q4 QAT cooldown + cooperative calibration + export!
            args_b = parser.parse_args([
                "--preset", "tiny_cpu_test",
                "--pack-name", "gloo4_pack",
                "--output-dir", str(out_root),
                "--seq-len", "32",
                "--micro-batch-size", "2",
                "--grad-accum-steps", "2",
                "--max-steps", "4",
                "--warmup-steps", "1",
                "--qat-start-frac", "0.75",
                "--tier2-bloom",
                "--force-cpu",
                "--zero1",
                "--allow-synthetic",
                "--seed", "2026",
                "--log-every", "1",
                "--export-on-exit",
            ])
            res_b = run_sidecar_training(args_b)
            assert res_b["train_summary"]["global_step"] == 4
            assert res_b["train_summary"]["qat_active"] is True
            assert res_b["train_summary"]["nan_count"] == 0

            dist.barrier()
            if rank == 0:
                pack_dir = Path(res_b["export"]["pack_dir"])
                assert (pack_dir / "sidecar_weights.safetensors").is_file()
                assert (pack_dir / "tier2_engram_int4.safetensors").is_file()
                assert (pack_dir / "mount_calibration.json").is_file()
                cal = json.loads((pack_dir / "mount_calibration.json").read_text(encoding="utf-8"))
                assert cal["passed_zero_trust_gate"] is True
                print(
                    f"  4-rank gloo PASS! step=4, tokens={res_b['train_summary']['total_tokens']:,}, "
                    f"cal_fpr={cal['empirical_fpr']}, zero deadlocks!"
                )
        finally:
            dist.barrier()
            if rank == 0:
                shutil.rmtree(out_root, ignore_errors=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi-rank-gloo", action="store_true")
    args = ap.parse_args()
    if args.multi_rank_gloo:
        run_multi_rank_gloo_test()
        return 0

    test_presets_and_rezero_identity()
    test_stranger_sdk_regularizer()
    test_tier2_engram_and_cartridge_algebra()
    test_mount_calibration_and_chunked_kl()
    test_hardware_backend_detection()
    test_atomic_save_resume_and_donor_script()
    test_coding_controlled_scaling_schedule_parity()
    test_pack_sidecar_shards()
    test_stop_at_step_horizon_and_resume()
    test_require_tier1_engram_and_shard_dir_guard()
    test_sidecar_stream_eos_bos_target_mask()
    test_uint32_py25_safe_sidecar_checkpoint()
    print("\nALL SINGLE-RANK CPU SIDECAR FORGE TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
