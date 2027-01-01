# SPDX-License-Identifier: Apache-2.0
"""Gate R-Loop: Empirical R = 1..16 A/B Fork Runner from 5.0B Checkpoint.

Implements the ~250M-token disposable A/B silicon proof from
``core0_lab/16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md`` (§5) and
``core0_lab/17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md``:

  - Arm 0 (Control): Fixed ``R = 2`` continuation with identical Phase-2 hygiene
    (``--muon-weight-decay 0.025``, ``--no-decay-embed-norms``, ``--reset-unused-abi-tokens``,
    ``--eod-doc-masking``, ``--engram-dropout 0.10``, ``--mask-lat-slot-engram``).
  - Arm B (Treatment): Two-Pass Parallel Committed Final-Loop KV (8 fixed KV layers) +
    Zero-Init Loop-Phase AdaRMSNorm + existing w_inj/_loop_inject anchor + Post-Loop RMS Clamp +
    Truncated BPTT (``k = 4``) across stochastic ``R in {1, 2, 4, 8, 16}`` +
    Once-Per-Token Lifecycle Taps + identical Phase-2 hygiene.

Evaluates BOTH arms across ``R in {1, 2, 4, 8, 12, 16}`` on ``dev_locked``
(``programming``, ``stem``, ``prose``, ``universal_core``, ``<c>-masked``):
  1. Overall token-weighted NLL & PPL.
  2. Top-1% and Top-5% hardest high-entropy branch-point token NLL & PPL (using a fixed
     entropy mask computed ONCE from the frozen 5.0B base checkpoint -> 0 selection bias!).
  3. ``R = 1`` self-draft speculative acceptance rate against ``R = 4, 8, 16``
     (exact greedy match + analytical Leviathan acceptance ``1 - TV(p_1, p_R)`` + E[accepted | K=4]).
  4. Frozen sidecar stability across ``R = 1..16`` (once-per-token lifecycle taps +
     unit-``RMSNorm_no_affine`` reads + Single Global FP32 Energy-Conserving Bus Mixer).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.m3_train.diag_5b_carbon_gates import load_core0_checkpoint_universal
from core0_lab.m3_train.morning_eval_m3 import (
    DEFAULT_CKPT_ROOT,
    DEFAULT_SHARD_DIR,
    _atomic_write_json,
    _safe_ppl,
)
from core0_lab.m3_train.run_core0_500m_m3 import parse_args as m3_parse_args
from core0_lab.m3_train.run_core0_500m_m3 import run_m3_training
from core0_lab.m3_train.shard_loader import DevLockedLoader
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk
from core0_lab.tandem_wsd.bus_v31 import (
    BusV31Config,
    BusV31SidecarWrapper,
    GlobalEnergyConservingBusMixer,
)


# ---------------------------------------------------------------------------
# 1. Fixed Dev-Locked Windows + Frozen-5B High-Entropy Branch-Point Masks
# ---------------------------------------------------------------------------


def collect_eval_batches(
    dev_loader: DevLockedLoader,
    *,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    max_tokens_per_pillar: int,
) -> Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Materialize deterministic ``(x, y)`` batches for pillars + ``<c>-masked``."""
    out: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for pillar in dev_loader.available_pillars():
        batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for x_cpu, y_cpu, _, _ in dev_loader.iter_pillar_windows(
            pillar,
            seq_len=seq_len,
            batch_size=batch_size,
            max_tokens=max_tokens_per_pillar,
        ):
            batches.append((x_cpu, y_cpu))
        if batches:
            out[pillar] = batches

    # <c>-masked split
    c_toks, c_mask, _ = dev_loader.load_c_masked_stream(max_tokens=max_tokens_per_pillar)
    n_c = int(c_toks.size)
    if n_c >= seq_len + 1:
        c_i64 = c_toks.astype(np.int64)
        if vocab_size < 65_536:
            c_i64 = np.where(c_i64 < vocab_size, c_i64, c_i64 % vocab_size)
        n_win = (n_c - 1) // seq_len
        c_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for w0 in range(0, n_win, batch_size):
            w1 = min(w0 + batch_size, n_win)
            xs = np.empty((w1 - w0, seq_len), dtype=np.int64)
            ys = np.empty((w1 - w0, seq_len), dtype=np.int64)
            for i, wi in enumerate(range(w0, w1)):
                s = wi * seq_len
                xs[i] = c_i64[s : s + seq_len]
                y_raw = c_i64[s + 1 : s + seq_len + 1]
                m_row = c_mask[s + 1 : s + seq_len + 1]
                ys[i] = np.where(m_row > 0, y_raw, -100)
            c_batches.append((torch.from_numpy(xs), torch.from_numpy(ys)))
        if c_batches:
            out["c_masked"] = c_batches
    return out


@torch.no_grad()
def compute_reference_entropy_masks(
    ref_trunk: Core0LoopedTrunk,
    ref_engram: Optional[MultiHeadEngramTable],
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    *,
    device: torch.device,
    chunk_ce_size: int = 512,
    use_amp_bf16: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Compute fixed Top-1% and Top-5% high-entropy branch-point token masks from frozen 5.0B base.

    Holding these token masks strictly fixed across Arm 0, Arm B, and all R values
    eliminates selection bias when evaluating reasoning branch-point gains!
    """
    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    masks_by_split: Dict[str, Dict[str, Any]] = {}

    for split_name, batches in eval_batches.items():
        per_batch_ent: List[torch.Tensor] = []
        valid_ent_parts: List[torch.Tensor] = []

        for x_cpu, y_cpu in batches:
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            e_t1 = (
                ref_engram(
                    x,
                    update_bloom=False,
                    validate_bounds=False,
                    eod_token_id=int(ref_trunk.config.eod_token_id),
                )
                if ref_engram is not None
                else None
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                u_out, _ = ref_trunk.forward_hidden(
                    x, num_loops=2, e_tier1=e_t1, grad_ckpt=False, eod_doc_masking=True
                )

            u_flat = u_out.reshape(-1, u_out.shape[-1])
            y_flat = y.reshape(-1)
            ent_flat = torch.full((u_flat.shape[0],), -1.0, dtype=torch.float32, device="cpu")
            for s0 in range(0, u_flat.shape[0], chunk_ce_size):
                s1 = min(s0 + chunk_ce_size, u_flat.shape[0])
                y_c = y_flat[s0:s1]
                valid = y_c != -100
                if not bool(valid.any().item()):
                    continue
                logits = F.linear(u_flat[s0:s1].float(), ref_trunk.embed_tokens.weight.float())
                log_p = F.log_softmax(logits, dim=-1)
                ent = -(log_p.exp() * log_p).sum(dim=-1)  # Shannon entropy H(p_t) >= 0
                ent_cpu = torch.where(valid, ent, torch.full_like(ent, -1.0)).cpu()
                ent_flat[s0:s1] = ent_cpu
                valid_ent_parts.append(ent_cpu[valid.cpu()])
            per_batch_ent.append(ent_flat.view(x_cpu.shape))

        if valid_ent_parts:
            all_v = torch.cat(valid_ent_parts, dim=0)
            q99 = float(torch.quantile(all_v, 0.99).item())
            q95 = float(torch.quantile(all_v, 0.95).item())
            top1_masks = [ent >= q99 for ent in per_batch_ent]
            top5_masks = [ent >= q95 for ent in per_batch_ent]
        else:
            q99, q95 = 0.0, 0.0
            top1_masks = [torch.zeros_like(b[0], dtype=torch.bool) for b in batches]
            top5_masks = [torch.zeros_like(b[0], dtype=torch.bool) for b in batches]

        masks_by_split[split_name] = {
            "entropy_q99": round(q99, 6),
            "entropy_q95": round(q95, 6),
            "top1_masks": top1_masks,
            "top5_masks": top5_masks,
        }
    return masks_by_split


# ---------------------------------------------------------------------------
# 2. Comprehensive R-Sweep + Self-Draft Acceptance + Frozen Sidecar Stability
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_arm_across_r(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    entropy_masks: Dict[str, Dict[str, Any]],
    *,
    device: torch.device,
    r_values: Sequence[int] = (1, 2, 4, 8, 12, 16),
    draft_targets: Sequence[int] = (4, 8, 16),
    use_committed_kv: bool = True,
    eod_doc_masking: bool = True,
    chunk_ce_size: int = 512,
    use_amp_bf16: bool = True,
) -> Dict[str, Any]:
    """Evaluate one arm across ``R in {1, 2, 4, 8, 12, 16}`` + R=1 self-draft acceptance."""
    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    eod_id = int(trunk.config.eod_token_id)

    # Pre-cache R=1 logits (on first batch per split) for exact analytical self-draft acceptance
    r1_draft_cache: Dict[str, torch.Tensor] = {}
    self_draft_stats: Dict[str, Dict[str, Any]] = {}
    results_by_r: Dict[str, Any] = {}

    # Always run R=1 first so draft logits are cached for R in draft_targets
    ordered_r = sorted({1, *(int(r) for r in r_values)})

    for r in ordered_r:
        tot_nll = 0.0
        tot_cnt = 0
        tot_top1_nll = 0.0
        tot_top1_cnt = 0
        tot_top5_nll = 0.0
        tot_top5_cnt = 0
        splits_out: Dict[str, Any] = {}
        prelude_rms_sum = 0.0
        final_rms_sum = 0.0
        diag_n = 0

        # Self-draft accumulators when r in draft_targets
        want_draft = (r in draft_targets) and bool(r1_draft_cache)
        draft_greedy_match = 0
        draft_accept_sum = 0.0
        draft_tok_cnt = 0

        for split_name, batches in eval_batches.items():
            s_nll = 0.0
            s_cnt = 0
            s_t1_nll = 0.0
            s_t1_cnt = 0
            s_t5_nll = 0.0
            s_t5_cnt = 0
            t1_list = entropy_masks[split_name]["top1_masks"]
            t5_list = entropy_masks[split_name]["top5_masks"]

            for b_idx, (x_cpu, y_cpu) in enumerate(batches):
                x = x_cpu.to(device)
                y = y_cpu.to(device)
                m1 = t1_list[b_idx].to(device)
                m5 = t5_list[b_idx].to(device)

                e_t1 = (
                    tier1_engram(
                        x,
                        update_bloom=False,
                        validate_bounds=False,
                        eod_token_id=(eod_id if eod_doc_masking else None),
                    )
                    if tier1_engram is not None
                    else None
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                    u_out, _, diag = trunk.forward_hidden(
                        x,
                        num_loops=r,
                        e_tier1=e_t1,
                        grad_ckpt=False,
                        use_committed_kv=use_committed_kv,
                        eod_doc_masking=eod_doc_masking,
                        return_diagnostics=True,
                    )
                prelude_rms_sum += float(diag["prelude_rms"])
                final_rms_sum += float(diag["per_loop_rms"][-1]) if diag["per_loop_rms"] else 0.0
                diag_n += 1

                # Cache compact draft hidden u_out on first batch of each split for R=1 self-drafting
                if r == 1 and b_idx == 0:
                    r1_draft_cache[split_name] = u_out.detach().cpu()

                u_flat = u_out.reshape(-1, u_out.shape[-1])
                y_flat = y.reshape(-1)
                m1_flat = m1.reshape(-1)
                m5_flat = m5.reshape(-1)

                u_draft_flat = (
                    r1_draft_cache[split_name].to(device).reshape(-1, u_out.shape[-1])
                    if (want_draft and b_idx == 0 and split_name in r1_draft_cache)
                    else None
                )

                for s0 in range(0, u_flat.shape[0], chunk_ce_size):
                    s1 = min(s0 + chunk_ce_size, u_flat.shape[0])
                    y_c = y_flat[s0:s1]
                    valid = y_c != -100
                    if not bool(valid.any().item()):
                        continue
                    logits = F.linear(u_flat[s0:s1].float(), trunk.embed_tokens.weight.float())
                    tl = F.cross_entropy(logits, y_c, ignore_index=-100, reduction="none")

                    s_nll += float(tl[valid].sum().item())
                    s_cnt += int(valid.sum().item())

                    v1 = valid & m1_flat[s0:s1]
                    if bool(v1.any().item()):
                        s_t1_nll += float(tl[v1].sum().item())
                        s_t1_cnt += int(v1.sum().item())

                    v5 = valid & m5_flat[s0:s1]
                    if bool(v5.any().item()):
                        s_t5_nll += float(tl[v5].sum().item())
                        s_t5_cnt += int(v5.sum().item())

                    if u_draft_flat is not None:
                        d_logits = F.linear(u_draft_flat[s0:s1].float(), trunk.embed_tokens.weight.float())
                        p_tgt = F.softmax(logits[valid], dim=-1)
                        p_drf = F.softmax(d_logits[valid], dim=-1)
                        # Exact speculative acceptance rate: sum_v min(p_draft(v), p_target(v))
                        alpha_tok = torch.minimum(p_drf, p_tgt).sum(dim=-1)
                        draft_accept_sum += float(alpha_tok.sum().item())
                        draft_greedy_match += int((logits[valid].argmax(dim=-1) == d_logits[valid].argmax(dim=-1)).sum().item())
                        draft_tok_cnt += int(valid.sum().item())

            sn = (s_nll / s_cnt) if s_cnt > 0 else None
            s1n = (s_t1_nll / s_t1_cnt) if s_t1_cnt > 0 else None
            s5n = (s_t5_nll / s_t5_cnt) if s_t5_cnt > 0 else None
            splits_out[split_name] = {
                "overall_nll": round(sn, 6) if sn is not None else None,
                "overall_ppl": _safe_ppl(sn),
                "top1_hard_nll": round(s1n, 6) if s1n is not None else None,
                "top1_hard_ppl": _safe_ppl(s1n),
                "top5_hard_nll": round(s5n, 6) if s5n is not None else None,
                "top5_hard_ppl": _safe_ppl(s5n),
                "scored_tokens": s_cnt,
            }
            if split_name != "c_masked":
                tot_nll += s_nll
                tot_cnt += s_cnt
                tot_top1_nll += s_t1_nll
                tot_top1_cnt += s_t1_cnt
                tot_top5_nll += s_t5_nll
                tot_top5_cnt += s_t5_cnt

        ov = (tot_nll / tot_cnt) if tot_cnt > 0 else None
        ov1 = (tot_top1_nll / tot_top1_cnt) if tot_top1_cnt > 0 else None
        ov5 = (tot_top5_nll / tot_top5_cnt) if tot_top5_cnt > 0 else None
        p_avg = prelude_rms_sum / max(1, diag_n)
        f_avg = final_rms_sum / max(1, diag_n)

        if r in r_values:
            results_by_r[str(r)] = {
                "num_loops": r,
                "overall_nll": round(ov, 6) if ov is not None else None,
                "overall_ppl": _safe_ppl(ov),
                "top1_hard_nll": round(ov1, 6) if ov1 is not None else None,
                "top1_hard_ppl": _safe_ppl(ov1),
                "top5_hard_nll": round(ov5, 6) if ov5 is not None else None,
                "top5_hard_ppl": _safe_ppl(ov5),
                "prelude_rms": round(p_avg, 6),
                "final_loop_rms": round(f_avg, 6),
                "rms_growth_ratio": round(f_avg / max(p_avg, 1e-6), 6),
                "splits": splits_out,
            }

        if want_draft and draft_tok_cnt > 0:
            alpha = draft_accept_sum / float(draft_tok_cnt)
            greedy_rate = float(draft_greedy_match) / float(draft_tok_cnt)
            # Expected accepted tokens for K=4 speculative draft lookahead
            k_look = 4
            exp_len = (1.0 - (alpha ** (k_look + 1))) / max(1e-6, 1.0 - alpha) if alpha < 0.9999 else float(k_look + 1)
            self_draft_stats[f"R1_to_R{r}"] = {
                "target_r": r,
                "speculative_acceptance_alpha": round(alpha, 6),
                "greedy_exact_match_rate": round(greedy_rate, 6),
                "expected_tokens_per_k4_step": round(exp_len, 4),
                "evaluated_tokens": draft_tok_cnt,
            }

    return {
        "results_by_r": results_by_r,
        "self_draft_r1_acceptance": self_draft_stats,
    }


@torch.no_grad()
def evaluate_frozen_sidecar_stability_across_r(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    sample_batch: Tuple[torch.Tensor, torch.Tensor],
    *,
    device: torch.device,
    r_values: Sequence[int] = (1, 2, 4, 8, 12, 16),
    use_committed_kv: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Verify frozen sidecar stability across R=1..16 using once-per-token lifecycle taps +
    unit-``RMSNorm_no_affine`` reads + Single Global FP32 Energy-Conserving Bus Mixer.
    """
    torch.manual_seed(int(seed) + 999)
    abi = trunk.config.to_bus_abi()
    sc_cfg = SidecarConfig(
        abi=abi,
        num_experts=4,
        top_k=1,
        d_ff=min(256, max(32, trunk.config.d_ff // 8)),
        fixed_alpha=1.0,
        wing_dropout=0.0,
    )
    bus_cfg = BusV31Config(
        enable_rms_clamp=True,
        enable_turn_jitter=False,
        use_unit_rms_tap_read=True,
    )
    sc = BusV31SidecarWrapper(DualHookMoESidecar(sc_cfg), bus_cfg, name="frozen_probe_sc").to(device)
    # Give w_down small non-zero weights to simulate a trained frozen sidecar actively writing on all 4 taps!
    for sock in sc.abi.all_sockets:
        sc.sidecar.sockets[sock].w_down.normal_(0.0, 0.01)
    sc.eval()
    mixer = GlobalEnergyConservingBusMixer(tau_core=0.50, tau_coda=0.65).to(device)

    x = sample_batch[0].to(device)
    y = sample_batch[1].to(device)
    e_t1 = (
        tier1_engram(x, update_bloom=False, validate_bounds=False)
        if tier1_engram is not None
        else None
    )

    by_r: Dict[str, Any] = {}
    all_finite = True
    max_abs_delta_nll = 0.0
    for r in r_values:
        u_base, _, diag_base = trunk.forward_hidden(
            x,
            num_loops=int(r),
            e_tier1=e_t1,
            use_committed_kv=use_committed_kv,
            use_lifecycle_taps=True,
            return_diagnostics=True,
        )
        u_sc, _, diag_sc = trunk.forward_hidden(
            x,
            num_loops=int(r),
            sidecar=sc,
            e_tier1=e_t1,
            use_committed_kv=use_committed_kv,
            use_lifecycle_taps=True,
            bus_mixer=mixer,
            return_diagnostics=True,
        )
        finite_ok = bool(torch.isfinite(u_sc).all().item())
        all_finite = all_finite and finite_ok
        valid = y.reshape(-1) != -100
        l_base = F.cross_entropy(
            F.linear(u_base.reshape(-1, u_base.shape[-1]).float(), trunk.embed_tokens.weight.float())[valid],
            y.reshape(-1)[valid],
        )
        l_sc = F.cross_entropy(
            F.linear(u_sc.reshape(-1, u_sc.shape[-1]).float(), trunk.embed_tokens.weight.float())[valid],
            y.reshape(-1)[valid],
        )
        dn = float((l_sc - l_base).item())
        max_abs_delta_nll = max(max_abs_delta_nll, abs(dn))
        by_r[str(int(r))] = {
            "finite": finite_ok,
            "base_nll": round(float(l_base.item()), 6),
            "sidecar_nll": round(float(l_sc.item()), 6),
            "delta_nll": round(dn, 6),
            "rms_growth_ratio_base": diag_base["rms_growth_ratio"],
            "rms_growth_ratio_sidecar": diag_sc["rms_growth_ratio"],
        }

    return {
        "all_finite": all_finite,
        "max_abs_delta_nll": round(max_abs_delta_nll, 6),
        "by_r": by_r,
    }


def _recommend_r_ceiling(arm_b_eval: Dict[str, Any], arm_0_eval: Dict[str, Any]) -> Dict[str, Any]:
    """Select the highest R ceiling that stays finite and beats R=2 on overall OR Top-1% hard NLL."""
    b_r = arm_b_eval["results_by_r"]
    a_r = arm_0_eval["results_by_r"]
    r2_b = b_r.get("2", {})
    r2_ov = r2_b.get("overall_nll")
    r2_t1 = r2_b.get("top1_hard_nll")

    best_r = 2
    monotonic_r: List[int] = [2]
    prev_t1 = r2_t1
    for r_cand in (4, 8, 12, 16):
        entry = b_r.get(str(r_cand))
        if not entry:
            continue
        ov = entry.get("overall_nll")
        t1 = entry.get("top1_hard_nll")
        rms_g = float(entry.get("rms_growth_ratio", 1.0))
        if ov is None or t1 is None or not math.isfinite(ov) or not math.isfinite(t1) or rms_g > 6.0:
            break
        improved = (r2_ov is not None and ov <= r2_ov) or (prev_t1 is not None and t1 < prev_t1)
        if improved:
            best_r = r_cand
            monotonic_r.append(r_cand)
            prev_t1 = min(prev_t1, t1) if prev_t1 is not None else t1

    arm0_r2_ov = a_r.get("2", {}).get("overall_nll")
    armb_best_ov = b_r.get(str(best_r), {}).get("overall_nll")
    return {
        "recommended_r_ceiling": best_r,
        "monotonic_r_values": monotonic_r,
        "arm0_r2_overall_nll": arm0_r2_ov,
        "armB_best_overall_nll": armb_best_ov,
        "armB_vs_arm0_delta_nll": (
            round(float(armb_best_ov - arm0_r2_ov), 6)
            if (arm0_r2_ov is not None and armb_best_ov is not None)
            else None
        ),
    }


# ---------------------------------------------------------------------------
# 3. Disposable A/B Fork Orchestrator
# ---------------------------------------------------------------------------


def _seed_fork_checkpoint_dir(source_ckpt_dir: Path, fork_ckpt_root: Path) -> Path:
    """Copy (never mutate!) source checkpoint into ``<fork_ckpt_root>/latest/``."""
    latest = fork_ckpt_root / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    latest.mkdir(parents=True, exist_ok=True)
    src = Path(source_ckpt_dir)
    if src.is_file():
        shutil.copy2(src, latest / "trainer_state.pt")
        meta = src.parent / "metadata.json"
        if meta.is_file():
            shutil.copy2(meta, latest / "metadata.json")
    else:
        for fname in ("trainer_state.pt", "metadata.json"):
            fp = src / fname
            if fp.is_file():
                shutil.copy2(fp, latest / fname)
    return latest


def run_gate_r_loop_ab(
    *,
    source_ckpt_dir: Path,
    shard_dir: Path,
    work_dir: Path,
    preset: str = "core0_500m",
    budget_tokens: int = 250_000_000,
    max_extra_steps: int = 0,
    grad_accum_steps: int = 16,
    micro_batch_size: Optional[int] = None,
    seq_len: Optional[int] = None,
    engram_rows_per_head: Optional[int] = None,
    eval_seq_len: int = 512,
    eval_batch_size: int = 4,
    max_eval_tokens_per_pillar: int = 32_768,
    eval_r_values: Sequence[int] = (1, 2, 4, 8, 12, 16),
    use_muon: bool = True,
    muon_lr: float = 0.002,
    muon_weight_decay: float = 0.025,
    engram_dropout: float = 0.10,
    truncated_bptt_k: int = 4,
    post_loop_rms_clamp: float = 4.0,
    loop_inject_anchor_mode: str = "e0",
    stochastic_r_values: str = "1,2,4,8,16",
    stochastic_r_probs: str = "0.15,0.35,0.20,0.15,0.15",
    force_cpu: bool = False,
    skip_training_eval_only: bool = False,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run disposable Arm 0 vs Arm B A/B fork from 5.0B checkpoint and emit full Gate R-Loop report."""
    t0 = time.monotonic()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")

    # 1. Inspect source 5.0B checkpoint step/tokens & compute frozen high-entropy branch masks
    ref_trunk, ref_eng, ref_info = load_core0_checkpoint_universal(source_ckpt_dir, device=device)
    base_step = int(ref_info["step"])
    base_tokens = int(ref_info["total_tokens"])
    dev_loader = DevLockedLoader(shard_dir, vocab_size=ref_trunk.config.vocab_size)
    eval_batches = collect_eval_batches(
        dev_loader,
        vocab_size=ref_trunk.config.vocab_size,
        seq_len=eval_seq_len,
        batch_size=eval_batch_size,
        max_tokens_per_pillar=max_eval_tokens_per_pillar,
    )
    entropy_masks = compute_reference_entropy_masks(
        ref_trunk, ref_eng, eval_batches, device=device, use_amp_bf16=(device.type == "cuda")
    )
    del ref_trunk, ref_eng

    arm0_root = work_dir / "arm0_fixed_r2"
    armb_root = work_dir / "armB_var_r_committed"

    if not skip_training_eval_only:
        _seed_fork_checkpoint_dir(source_ckpt_dir, arm0_root)
        _seed_fork_checkpoint_dir(source_ckpt_dir, armb_root)

        common_cli: List[str] = [
            "--preset", preset,
            "--shard-dir", str(shard_dir),
            "--phase0-fast",
            "--no-compile",
            "--grad-accum-steps", str(int(grad_accum_steps)),
            "--muon-weight-decay", str(float(muon_weight_decay)),
            "--no-decay-embed-norms",
            "--reset-unused-abi-tokens",
            "--engram-dropout", str(float(engram_dropout)),
            "--eod-doc-masking",
            "--mask-lat-slot-engram",
            "--phase2-start-tokens", str(10**12),
            "--save-every-minutes", "0",
            "--log-every", "5",
            "--seed", str(int(seed)),
        ]
        if use_muon:
            common_cli.extend(["--muon", "--muon-lr", str(float(muon_lr))])
        if micro_batch_size is not None:
            common_cli.extend(["--micro-batch-size", str(int(micro_batch_size))])
        if seq_len is not None:
            common_cli.extend(["--seq-len", str(int(seq_len))])
        if engram_rows_per_head is not None:
            common_cli.extend(["--engram-rows-per-head", str(int(engram_rows_per_head))])
        if max_extra_steps > 0:
            common_cli.extend(["--max-steps", str(base_step + int(max_extra_steps))])
        else:
            common_cli.extend(["--max-tokens", str(base_tokens + int(budget_tokens))])
        if force_cpu:
            common_cli.append("--force-cpu")

        # Train Arm 0: Fixed R = 2
        arm0_args = m3_parse_args(common_cli + ["--checkpoint-dir", str(arm0_root)])
        arm0_train_res = run_m3_training(arm0_args)

        # Train Arm B: Committed Final-Loop KV + AdaRMSNorm + existing _loop_inject + Truncated BPTT + R in {1,2,4,8,16}
        armb_cli = common_cli + [
            "--checkpoint-dir", str(armb_root),
            "--loop-phase-adarms",
            "--loop-inject-anchor-mode", str(loop_inject_anchor_mode),
            "--post-loop-rms-clamp", str(float(post_loop_rms_clamp)),
            "--committed-final-kv",
            "--truncated-bptt-k", str(int(truncated_bptt_k)),
            "--lifecycle-taps",
            "--stochastic-r-values", str(stochastic_r_values),
            "--stochastic-r-probs", str(stochastic_r_probs),
        ]
        armb_args = m3_parse_args(armb_cli)
        armb_train_res = run_m3_training(armb_args)
    else:
        arm0_train_res = {"skipped": True}
        armb_train_res = {"skipped": True}

    # 2. Evaluate Arm 0 vs Arm B across R in {1, 2, 4, 8, 12, 16}
    arm0_ckpt = arm0_root / "latest" if (arm0_root / "latest" / "trainer_state.pt").is_file() else source_ckpt_dir
    armb_ckpt = armb_root / "latest" if (armb_root / "latest" / "trainer_state.pt").is_file() else source_ckpt_dir

    t0_m, e0_m, _ = load_core0_checkpoint_universal(arm0_ckpt, device=device)
    arm0_eval = evaluate_arm_across_r(
        t0_m,
        e0_m,
        eval_batches,
        entropy_masks,
        device=device,
        r_values=eval_r_values,
        use_committed_kv=False,
        eod_doc_masking=True,
        use_amp_bf16=(device.type == "cuda"),
    )
    del t0_m, e0_m

    tb_m, eb_m, _ = load_core0_checkpoint_universal(armb_ckpt, device=device)
    armb_eval = evaluate_arm_across_r(
        tb_m,
        eb_m,
        eval_batches,
        entropy_masks,
        device=device,
        r_values=eval_r_values,
        use_committed_kv=True,
        eod_doc_masking=True,
        use_amp_bf16=(device.type == "cuda"),
    )

    # 3. Frozen Sidecar Stability across R = 1..16 on Arm B
    first_split = next(iter(eval_batches.keys()))
    sc_stability = evaluate_frozen_sidecar_stability_across_r(
        tb_m,
        eb_m,
        eval_batches[first_split][0],
        device=device,
        r_values=eval_r_values,
        use_committed_kv=True,
        seed=seed,
    )
    del tb_m, eb_m

    verdict = _recommend_r_ceiling(armb_eval, arm0_eval)

    report: Dict[str, Any] = {
        "schema_version": "core0_gate_r_loop_ab_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "source_checkpoint": ref_info,
        "budget_tokens": int(budget_tokens),
        "eval_r_values": [int(r) for r in eval_r_values],
        "entropy_thresholds": {
            k: {"q99": v["entropy_q99"], "q95": v["entropy_q95"]}
            for k, v in entropy_masks.items()
        },
        "arm0_train": arm0_train_res,
        "armB_train": armb_train_res,
        "arm0_eval": arm0_eval,
        "armB_eval": armb_eval,
        "armB_frozen_sidecar_stability": sc_stability,
        "verdict": verdict,
    }
    _atomic_write_json(work_dir / "gate_r_loop_ab_report.json", report)
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate R-Loop: Disposable R=1..16 A/B Fork Runner from 5.0B.")
    p.add_argument("--source-ckpt", type=Path, default=DEFAULT_CKPT_ROOT / "latest")
    p.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_CKPT_ROOT / "gate_r_loop_ab")
    p.add_argument("--preset", choices=("core0_500m", "tiny_cpu_test"), default="core0_500m")
    p.add_argument("--budget-tokens", type=int, default=250_000_000)
    p.add_argument("--max-extra-steps", type=int, default=0)
    p.add_argument("--grad-accum-steps", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--engram-rows-per-head", type=int, default=None)
    p.add_argument("--eval-seq-len", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--max-eval-tokens-per-pillar", type=int, default=32_768)
    p.add_argument("--eval-r-values", type=str, default="1,2,4,8,12,16")
    p.add_argument("--muon", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--muon-lr", type=float, default=0.002)
    p.add_argument("--muon-weight-decay", type=float, default=0.025)
    p.add_argument("--engram-dropout", type=float, default=0.10)
    p.add_argument("--truncated-bptt-k", type=int, default=4)
    p.add_argument("--post-loop-rms-clamp", type=float, default=4.0)
    p.add_argument("--loop-inject-anchor-mode", choices=("e0", "h_prelude", "off"), default="e0")
    p.add_argument("--stochastic-r-values", type=str, default="1,2,4,8,16")
    p.add_argument("--stochastic-r-probs", type=str, default="0.15,0.35,0.20,0.15,0.15")
    p.add_argument("--force-cpu", action="store_true", default=False)
    p.add_argument("--skip-training-eval-only", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    eval_r = tuple(int(x.strip()) for x in args.eval_r_values.split(",") if x.strip())
    rep = run_gate_r_loop_ab(
        source_ckpt_dir=args.source_ckpt,
        shard_dir=args.shard_dir,
        work_dir=args.work_dir,
        preset=args.preset,
        budget_tokens=args.budget_tokens,
        max_extra_steps=args.max_extra_steps,
        grad_accum_steps=args.grad_accum_steps,
        micro_batch_size=args.micro_batch_size,
        seq_len=args.seq_len,
        engram_rows_per_head=args.engram_rows_per_head,
        eval_seq_len=args.eval_seq_len,
        eval_batch_size=args.eval_batch_size,
        max_eval_tokens_per_pillar=args.max_eval_tokens_per_pillar,
        eval_r_values=eval_r,
        use_muon=args.muon,
        muon_lr=args.muon_lr,
        muon_weight_decay=args.muon_weight_decay,
        engram_dropout=args.engram_dropout,
        truncated_bptt_k=args.truncated_bptt_k,
        post_loop_rms_clamp=args.post_loop_rms_clamp,
        loop_inject_anchor_mode=args.loop_inject_anchor_mode,
        stochastic_r_values=args.stochastic_r_values,
        stochastic_r_probs=args.stochastic_r_probs,
        force_cpu=args.force_cpu,
        skip_training_eval_only=args.skip_training_eval_only,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "verdict": rep["verdict"],
                "armB_self_draft": rep["armB_eval"]["self_draft_r1_acceptance"],
                "armB_sidecar_all_finite": rep["armB_frozen_sidecar_stability"]["all_finite"],
                "report_path": str(args.work_dir / "gate_r_loop_ab_report.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
