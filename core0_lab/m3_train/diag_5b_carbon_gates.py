# SPDX-License-Identifier: Apache-2.0
"""Tomorrow-Morning 30-Min 4-Gate Diagnostic Suite for Core0-500M 5.0B Milestone.

Implements all 4 Carbon Gates from ``core0_lab/17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md``
and ``core0_lab/15_CARBON_ADVERSARIAL_3CORE_ABI_AUDIT.md``:

  - Gate 1: Engram-Off Trunk Health Ablation (``engram_out = 0`` vs normal on ``dev_locked``)
            -> exact ``delta_nats``, ``delta_ppl``, per-pillar breakdown, and automatic
            Keep-5B / Dropout recommendation.
  - Gate 2: Reserved Bus ABI Token (``65,472..65,535``) norm audit + ``RMSNorm`` gamma stats
            + ``core0_64k`` tokenizer fertility ratio on ``EN / pt-BR / DE / FR / ES``.
  - Gate 3: ``<eod>`` intra-sequence attention masking & cross-``<eod>`` Engram n-gram boundary
            audit (overall + first 3 post-``<eod>`` boundary tokens) + natural narrative prefix
            prose tasting alongside instruction canaries.
  - Gate 4: Baseline ``R in {1, 2, 3, 4, 8}`` probe (unfolded/shared KV, Two-Pass Parallel
            Committed Final-Loop KV, AND true Sequential Committed Final-Loop KV with 8 fixed
            KV layers, plus per-loop hidden RMS) saved as the ``t = 5.0B`` anchor.

Supports loading canonical merged checkpoints (``trainer_state.pt``), portable frozen exports
(``core0_500m_5b_frozen/``), OR 2-rank head-parallel Engram shard checkpoints transparently.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import fields as dc_fields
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

from core0_lab.fusion_primitives.bus_tokens import (
    CONTROL_BLOCK_START,
    ID_TO_CONTROL_TOKEN,
    LATENT_CARRIER_TOKEN_MAP,
    TOK_BOS,
    TOK_EOS,
    TOK_IM_END,
)
from core0_lab.m3_train.arm_f3_bloom import (
    ORDER_NAMES,
    Static1BitBloomAdmissionFilter,
    build_arm_f3_tier1_engram_from_bloom,
)
from core0_lab.m3_train.morning_eval_m3 import (
    DEFAULT_CKPT_ROOT,
    DEFAULT_SHARD_DIR,
    DEFAULT_TOKENIZER,
    TASTING_PROMPTS,
    _atomic_write_json,
    _generate_tokens,
    _safe_ppl,
)
from core0_lab.m3_train.run_core0_500m_m3 import PROTECTED_ACTIVE_CONTROL_IDS
from core0_lab.m3_train.shard_loader import DevLockedLoader, PRIMARY_PILLARS
from core0_lab.pack_forge.engram_multihead import EngramConfig, MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, RMSNorm, TrunkConfig
from core0_lab.rdna4_speedup.phase0_lossless import FusedQKVGateUpAdapter
from core0_lab.tandem_wsd.wsd_trainer import _restore_engram_state, load_atomic_checkpoint


# Built-in disjoint multilingual natural prose samples for Gate 2 fertility check (0% vault overlap)
MULTILINGUAL_FERTILITY_SAMPLES: Dict[str, str] = {
    "EN": (
        "The evening ferry slipped away from the timber pier as fog settled along the river bend. "
        "Inside the warm cabin, passengers folded damp maps, traded quiet recommendations for "
        "mountain trails, and watched orange harbor lanterns blur into long reflections across "
        "the dark tide. By the time the engine settled into its steady low hum, only the bell "
        "buoy near the outer breakwater marked the channel."
    ),
    "pt-BR": (
        "A balsa da noite afastou-se devagar do cais de madeira enquanto a neblina cobria a curva "
        "do rio. Dentro da cabine aquecida, os passageiros dobravam mapas úmidos, trocavam "
        "recomendações tranquilas de trilhas na serra e observavam as lanternas alaranjadas do "
        "porto se alongarem sobre a maré escura. Quando o motor encontrou seu ritmo constante, "
        "apenas o sino da boia perto do quebra-mar indicava o canal."
    ),
    "DE": (
        "Die Abendfähre löste sich langsam vom hölzernen Steg, während dichter Nebel über die "
        "Flussbiegung zog. In der warmen Kabine falteten die Fahrgäste ihre feuchten Karten "
        "zusammen, tauschten ruhige Tipps für Bergpfade aus und beobachteten, wie sich die "
        "orangefarbenen Hafenlaternen im dunklen Wasser spiegelten. Als der Motor sein "
        "gleichmäßiges Brummen fand, wies nur noch die Glockenboje am Wellenbrecher den Weg."
    ),
    "FR": (
        "Le traversier du soir quitta doucement le quai en bois tandis que le brouillard "
        "descendait sur le méandre du fleuve. Dans la cabine tiède, les passagers repliaient "
        "leurs cartes humides, échangeaient des conseils paisibles sur les sentiers de montagne "
        "et regardaient les lanternes orangées du port s'étirer sur l'eau sombre. Lorsque le "
        "moteur trouva son ronronnement régulier, seule la bouée à cloche marquait le chenal."
    ),
    "ES": (
        "El transbordador nocturno se alejó despacio del muelle de madera mientras la niebla "
        "cubría la curva del río. Dentro de la cabina templada, los pasajeros doblaban mapas "
        "húmedos, compartían recomendaciones tranquilas sobre senderos de montaña y observaban "
        "cómo los faroles anaranjados del puerto se alargaban sobre la marea oscura. Cuando el "
        "motor halló su zumbido constante, solo la boya de campana señalaba el canal."
    ),
}

# Gate 3 Natural Narrative Prefix Prompts (separates base continuation priors from SFT compliance!)
NATURAL_NARRATIVE_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "narrative_oakhaven",
        "The last commuter train pulled out of Oakhaven Station just as the October sun dipped below "
        "the ridge. Along the empty platform,",
    ),
    (
        "narrative_workshop",
        "Every Tuesday morning before the rain cleared, Clara unlocked the wooden shutters of the "
        "clockmaker's workshop and laid three brass gears beside her magnifying lamp. On the workbench,",
    ),
    (
        "narrative_code_module",
        "# Fast ring buffer with fixed capacity and O(1) push/pop operations.\n"
        "class RingBuffer:\n"
        "    def __init__(self, capacity: int):\n",
    ),
)


# ---------------------------------------------------------------------------
# 1. Universal Checkpoint Loader (Merged, Portable Frozen, or 2-Rank Shards)
# ---------------------------------------------------------------------------


def _filter_trunk_config_kwargs(raw: Dict[str, Any]) -> Dict[str, Any]:
    valid = {f.name for f in dc_fields(TrunkConfig)}
    return {k: v for k, v in raw.items() if k in valid}


def merge_two_rank_engram_shards(
    rank0_shard: Dict[str, Any],
    rank1_shard: Dict[str, Any],
    engram_cfg: EngramConfig,
) -> MultiHeadEngramTable:
    """Merge 2-rank head-parallel ``HeadParallelArmF3Engram`` shards into one canonical table.

    Layout matches ``HeadParallelArmF3Engram`` (world_size=2):
      - Rank 0 owns full unigram (32d) + n-gram heads ``0..5`` (6 heads) + blooms ``bigram, skip_bigram_1``
      - Rank 1 owns n-gram heads ``6..15`` (10 heads) + blooms ``skip_bigram_1, skip_bigram_2, trigram``
    """
    canon_lut = rank0_shard.get("canon_lut")
    if canon_lut is not None:
        canon_lut = canon_lut.detach().cpu().to(torch.uint32).clone()
    full = MultiHeadEngramTable(copy.deepcopy(engram_cfg), canon_lut=canon_lut)

    # Restore unigram from rank 0
    for attr in ("weight_i8", "row_scale", "ema_sq", "row_steps", "global_step"):
        key = f"unigram.{attr}"
        if key in rank0_shard:
            getattr(full.unigram, attr).copy_(rank0_shard[key].cpu())

    # Restore n-gram heads: rank 0 -> [0:6], rank 1 -> [6:16]
    r0_w = rank0_shard["_ng_weight_i8"].cpu()
    r1_w = rank1_shard["_ng_weight_i8"].cpu()
    n0 = int(r0_w.shape[0])
    n1 = int(r1_w.shape[0])
    if n0 + n1 != full._ng_weight_i8.shape[0]:
        raise ValueError(
            f"2-rank Engram shard head count mismatch: {n0} + {n1} != {full._ng_weight_i8.shape[0]}"
        )
    full._ng_weight_i8[:n0].copy_(r0_w)
    full._ng_weight_i8[n0 : n0 + n1].copy_(r1_w)
    full._ng_row_scale[:n0].copy_(rank0_shard["_ng_row_scale"].cpu())
    full._ng_row_scale[n0 : n0 + n1].copy_(rank1_shard["_ng_row_scale"].cpu())
    full._ng_ema_sq[:n0].copy_(rank0_shard["_ng_ema_sq"].cpu())
    full._ng_ema_sq[n0 : n0 + n1].copy_(rank1_shard["_ng_ema_sq"].cpu())
    full._ng_row_steps[:n0].copy_(rank0_shard["_ng_row_steps"].cpu())
    full._ng_row_steps[n0 : n0 + n1].copy_(rank1_shard["_ng_row_steps"].cpu())
    if "_ng_global_step" in rank0_shard:
        full._ng_global_step.copy_(rank0_shard["_ng_global_step"].cpu())

    # Restore Bloom filters (static 1-bit packed_bits OR 2-bit packed_counters)
    for o_idx, o_name in enumerate(ORDER_NAMES):
        src = rank0_shard if f"bloom_filters.{o_name}.packed_bits" in rank0_shard or f"bloom_filters.{o_name}.packed_counters" in rank0_shard else rank1_shard
        pb_key = f"bloom_filters.{o_name}.packed_bits"
        pc_key = f"bloom_filters.{o_name}.packed_counters"
        if pb_key in src:
            bits = src[pb_key].cpu().to(torch.uint8)
            spec = (rank0_shard.get("bloom_specs") or rank1_shard.get("bloom_specs") or {}).get(o_name, {})
            full.bloom_filters[o_name] = Static1BitBloomAdmissionFilter(
                num_slots=int(spec.get("num_slots", bits.numel() * 8)),
                num_hashes=int(spec.get("num_hashes", 3)),
                seed_base=int(spec.get("seed_base", 0x41B0_0001 + o_idx * 0x1000_1003)),
                bits_u8=bits,
                threshold=int(spec.get("threshold", 3)),
            )
        elif pc_key in src:
            full.bloom_filters[o_name].packed_counters.copy_(src[pc_key].cpu())

    full._bind_ngram_views()
    full.zero_sparse_grad()
    return full


def load_core0_checkpoint_universal(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[Core0LoopedTrunk, Optional[MultiHeadEngramTable], Dict[str, Any]]:
    """Load merged M3 checkpoint, portable ``core0_500m_5b_frozen/`` export, OR 2-rank shards."""
    p = Path(ckpt_path)

    # Case 1: Standard trainer_state.pt (either direct file or inside directory)
    state_file = p if p.is_file() else (p / "trainer_state.pt")
    if state_file.is_file():
        ck = load_atomic_checkpoint(state_file, map_location="cpu")
        meta_file = state_file.parent / "metadata.json"
        meta_json = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        cfg_file = state_file.parent / "config.json"
        cfg_json = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        m3_meta = ck.get("m3_meta", {})

        tcfg_dict = (
            m3_meta.get("trunk_config")
            or meta_json.get("trunk_config")
            or cfg_json.get("trunk_config")
        )
        if not isinstance(tcfg_dict, dict):
            raise ValueError(f"Checkpoint {state_file} missing trunk_config metadata")
        tcfg = TrunkConfig(**_filter_trunk_config_kwargs(tcfg_dict))
        tcfg.grad_ckpt = False
        trunk = Core0LoopedTrunk(tcfg).to(device)

        raw_sd = ck["trunk_state_dict"]
        if any(k.endswith(".attn.w_qkv.weight") or k.endswith(".mlp.w_gate_up.weight") for k in raw_sd):
            raw_sd = FusedQKVGateUpAdapter.unfuse_state_dict(raw_sd, config=tcfg)
        trunk.load_phase1_state_dict(
            {k: v.to(device) for k, v in raw_sd.items()}, allow_phase2_missing=True
        )
        trunk.eval()

        tier1: Optional[MultiHeadEngramTable] = None
        e_cfg_dict = (
            m3_meta.get("tier1_engram_config")
            or meta_json.get("tier1_engram_config")
            or cfg_json.get("tier1_engram_config")
            or {}
        )
        bloom_specs = (
            m3_meta.get("bloom_info") or meta_json.get("bloom_info") or cfg_json.get("bloom_info") or {}
        ).get("bloom_specs")

        if ck.get("tier1_engram") is not None:
            tier1, _ = build_arm_f3_tier1_engram_from_bloom(
                vocab_size=int(e_cfg_dict.get("vocab_size", tcfg.vocab_size)),
                rows_per_head=int(e_cfg_dict.get("rows_per_head", 524_288)),
                bloom_specs=bloom_specs,
                damped_rms_c=float(e_cfg_dict.get("damped_rms_c", 1.0)),
            )
            tier1 = tier1.to(device)
            _restore_engram_state(tier1, ck["tier1_engram"], device)
            tier1.eval()
        elif (state_file.parent / "engram_shard_rank0.pt").is_file() and (
            state_file.parent / "engram_shard_rank1.pt"
        ).is_file():
            r0 = load_atomic_checkpoint(state_file.parent / "engram_shard_rank0.pt", map_location="cpu")
            r1 = load_atomic_checkpoint(state_file.parent / "engram_shard_rank1.pt", map_location="cpu")
            ecfg = EngramConfig(
                tier=1,
                vocab_size=int(e_cfg_dict.get("vocab_size", tcfg.vocab_size)),
                num_heads=int(e_cfg_dict.get("num_heads", 4)),
                head_dim=int(e_cfg_dict.get("head_dim", 8)),
                rows_per_head=int(e_cfg_dict.get("rows_per_head", 524_288)),
                damped_rms_c=float(e_cfg_dict.get("damped_rms_c", 1.0)),
            )
            tier1 = merge_two_rank_engram_shards(r0, r1, ecfg).to(device)
            tier1.eval()

        info = {
            "source": str(state_file),
            "step": int(ck.get("global_step", meta_json.get("step", 0))),
            "total_tokens": int(ck.get("total_tokens", meta_json.get("total_tokens", 0))),
            "phase_mode": str(m3_meta.get("phase_mode", meta_json.get("phase_mode", "phase1"))),
            "world_size": int(ck.get("world_size", meta_json.get("world_size", 1))),
        }
        return trunk, tier1, info

    # Case 2: Portable frozen export without trainer_state.pt (trunk_bf16.safetensors + s3_1b_engram.pt + config.json)
    cfg_file = p / "config.json"
    st_file = p / "trunk_bf16.safetensors"
    if cfg_file.is_file() and st_file.is_file():
        from safetensors.torch import load_file as st_load_file

        cfg_json = json.loads(cfg_file.read_text(encoding="utf-8"))
        tcfg = TrunkConfig(**_filter_trunk_config_kwargs(cfg_json["trunk_config"]))
        tcfg.grad_ckpt = False
        trunk = Core0LoopedTrunk(tcfg).to(device)
        sd = st_load_file(str(st_file), device="cpu")
        trunk.load_phase1_state_dict({k: v.to(device) for k, v in sd.items()}, allow_phase2_missing=True)
        trunk.eval()

        tier1 = None
        eng_file = p / "s3_1b_engram.pt"
        if eng_file.is_file():
            eng_state = load_atomic_checkpoint(eng_file, map_location="cpu")
            e_cfg_dict = cfg_json.get("tier1_engram_config") or {}
            bloom_specs = (cfg_json.get("bloom_info") or {}).get("bloom_specs")
            tier1, _ = build_arm_f3_tier1_engram_from_bloom(
                vocab_size=int(e_cfg_dict.get("vocab_size", tcfg.vocab_size)),
                rows_per_head=int(e_cfg_dict.get("rows_per_head", 524_288)),
                bloom_specs=bloom_specs,
                damped_rms_c=float(e_cfg_dict.get("damped_rms_c", 1.0)),
            )
            tier1 = tier1.to(device)
            _restore_engram_state(tier1, eng_state, device)
            tier1.eval()
        info = {
            "source": str(p),
            "step": int(cfg_json.get("step", 0)),
            "total_tokens": int(cfg_json.get("total_tokens", 0)),
            "phase_mode": str(cfg_json.get("phase_mode", "frozen_export")),
            "world_size": 1,
        }
        return trunk, tier1, info

    raise FileNotFoundError(
        f"No recognizable Core0 checkpoint (trainer_state.pt or trunk_bf16.safetensors) in {ckpt_path}"
    )


# ---------------------------------------------------------------------------
# 2. Gate 1: Engram-Off Trunk Health Ablation
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_nll_on_dev_locked(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    dev_loader: DevLockedLoader,
    *,
    device: torch.device,
    seq_len: int,
    batch_size: int,
    max_tokens_per_pillar: int,
    num_loops: int = 2,
    zero_engram: bool = False,
    use_committed_kv: bool = False,
    eod_doc_masking: bool = False,
    track_post_eod_boundary: bool = False,
    use_amp_bf16: bool = True,
    chunk_ce_size: int = 512,
) -> Dict[str, Any]:
    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    eod_id = int(trunk.config.eod_token_id)

    total_nll = 0.0
    total_cnt = 0
    boundary_nll = 0.0
    boundary_cnt = 0
    eod_transitions = 0
    total_windows = 0
    pillars_out: Dict[str, Dict[str, Any]] = {}
    loop_rms_accum: List[float] = [0.0] * num_loops
    prelude_rms_sum = 0.0
    diag_batches = 0

    for pillar in dev_loader.available_pillars():
        p_nll = 0.0
        p_cnt = 0
        for x_cpu, y_cpu, _, _ in dev_loader.iter_pillar_windows(
            pillar,
            seq_len=seq_len,
            batch_size=batch_size,
            max_tokens=max_tokens_per_pillar,
        ):
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            total_windows += int(x.shape[0])

            if tier1_engram is not None:
                if zero_engram:
                    e_t1 = torch.zeros(
                        (x.shape[0], x.shape[1], trunk.config.engram_dim),
                        dtype=torch.float32,
                        device=device,
                    )
                else:
                    e_t1 = tier1_engram(
                        x,
                        update_bloom=False,
                        validate_bounds=False,
                        eod_token_id=(eod_id if eod_doc_masking else None),
                    )
            else:
                e_t1 = None

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                u_out, _, diag = trunk.forward_hidden(
                    x,
                    num_loops=num_loops,
                    e_tier1=e_t1,
                    grad_ckpt=False,
                    use_committed_kv=use_committed_kv,
                    eod_doc_masking=eod_doc_masking,
                    return_diagnostics=True,
                )

            prelude_rms_sum += float(diag["prelude_rms"])
            for r_i, v_r in enumerate(diag["per_loop_rms"]):
                loop_rms_accum[r_i] += float(v_r)
            diag_batches += 1

            # Optional post-<eod> boundary mask (positions 1, 2, 3 immediately after <eod>!)
            b_mask: Optional[torch.Tensor] = None
            if track_post_eod_boundary:
                is_eod = x == eod_id
                eod_transitions += int(is_eod.sum().item())
                b_mask = torch.zeros_like(is_eod)
                for off in (1, 2, 3):
                    if x.shape[1] > off:
                        b_mask[:, off:] = b_mask[:, off:] | is_eod[:, :-off]

            u_flat = u_out.reshape(-1, u_out.shape[-1])
            y_flat = y.reshape(-1)
            bm_flat = b_mask.reshape(-1) if b_mask is not None else None
            for s0 in range(0, u_flat.shape[0], chunk_ce_size):
                s1 = min(s0 + chunk_ce_size, u_flat.shape[0])
                y_c = y_flat[s0:s1]
                valid = y_c != -100
                if not bool(valid.any().item()):
                    continue
                logits = F.linear(u_flat[s0:s1].float(), trunk.embed_tokens.weight.float())
                tok_loss = F.cross_entropy(logits, y_c, ignore_index=-100, reduction="none")
                ln = float(tok_loss[valid].sum().item())
                cnt = int(valid.sum().item())
                p_nll += ln
                p_cnt += cnt
                total_nll += ln
                total_cnt += cnt
                if bm_flat is not None:
                    bv = valid & bm_flat[s0:s1]
                    if bool(bv.any().item()):
                        boundary_nll += float(tok_loss[bv].sum().item())
                        boundary_cnt += int(bv.sum().item())

        pn = (p_nll / p_cnt) if p_cnt > 0 else None
        pillars_out[pillar] = {
            "nll": round(pn, 6) if pn is not None else None,
            "ppl": _safe_ppl(pn),
            "scored_tokens": p_cnt,
        }

    overall_nll = (total_nll / total_cnt) if total_cnt > 0 else None
    b_nll = (boundary_nll / boundary_cnt) if boundary_cnt > 0 else None
    p_rms_avg = prelude_rms_sum / max(1, diag_batches)
    per_loop_avg = [round(v / max(1, diag_batches), 6) for v in loop_rms_accum]

    out: Dict[str, Any] = {
        "overall_nll": round(overall_nll, 6) if overall_nll is not None else None,
        "overall_ppl": _safe_ppl(overall_nll),
        "scored_tokens": total_cnt,
        "pillars": pillars_out,
        "prelude_rms": round(p_rms_avg, 6),
        "per_loop_rms": per_loop_avg,
        "rms_growth_ratio": (
            round(per_loop_avg[-1] / max(p_rms_avg, 1e-6), 6) if per_loop_avg else 1.0
        ),
    }
    if track_post_eod_boundary:
        out["post_eod_3tok_nll"] = round(b_nll, 6) if b_nll is not None else None
        out["post_eod_3tok_ppl"] = _safe_ppl(b_nll)
        out["post_eod_3tok_count"] = boundary_cnt
        out["eod_transitions_observed"] = eod_transitions
        out["windows_evaluated"] = total_windows
        out["avg_eod_per_window"] = round(eod_transitions / max(1, total_windows), 4)
    return out


def run_gate1_engram_off_ablation(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    dev_loader: DevLockedLoader,
    *,
    device: torch.device,
    seq_len: int,
    batch_size: int,
    max_tokens_per_pillar: int,
) -> Dict[str, Any]:
    """Gate 1: Engram-Off Trunk Health Ablation on ``dev_locked`` (Carbon Audit 17 §4)."""
    normal = _eval_nll_on_dev_locked(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        num_loops=2,
        zero_engram=False,
    )
    engram_off = _eval_nll_on_dev_locked(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        num_loops=2,
        zero_engram=True,
    )
    nll_on = normal["overall_nll"]
    nll_off = engram_off["overall_nll"]
    ppl_on = normal["overall_ppl"]
    ppl_off = engram_off["overall_ppl"]
    delta_nats = round(float(nll_off - nll_on), 6) if (nll_on is not None and nll_off is not None) else None
    delta_ppl = round(float(ppl_off - ppl_on), 4) if (ppl_on is not None and ppl_off is not None) else None

    if delta_nats is None:
        decision = "INSUFFICIENT_DATA"
        recommendation = "No scored dev_locked tokens."
    elif delta_nats <= 0.35:
        decision = "KEEP_5B_DROPOUT_10PCT"
        recommendation = (
            "Healthy modular division (delta_nats <= +0.35). KEEP 5.0B checkpoint and "
            "enable --engram-dropout 0.10 in Phase 2 (5B -> 20B)."
        )
    elif delta_nats <= 0.75:
        decision = "KEEP_5B_DROPOUT_15_20PCT"
        recommendation = (
            "Moderate Engram crutch (+0.35 < delta_nats <= +0.75). KEEP 5.0B checkpoint and "
            "enable --engram-dropout 0.15-0.20 for 5B -> 8B, annealing to 0.10."
        )
    elif delta_nats <= 0.85:
        decision = "CAUTION_BORDERLINE"
        recommendation = (
            "Borderline Engram reliance (+0.75 < delta_nats <= +0.85). Test 20% Engram dropout "
            "in a short 250M recovery probe before committing 5B -> 20B."
        )
    else:
        decision = "HALT_CONSIDER_RESTART"
        recommendation = (
            "SEVERE TRUNK STARVATION (delta_nats > +0.85)! Halt Phase-2 pivot and consider "
            "restarting from 0 with 15% Engram dropout + 5,000-step Engram gate warmup."
        )

    per_pillar_delta: Dict[str, Optional[float]] = {}
    for p in normal["pillars"]:
        a = normal["pillars"][p]["nll"]
        b = engram_off["pillars"][p]["nll"]
        per_pillar_delta[p] = round(float(b - a), 6) if (a is not None and b is not None) else None

    return {
        "gate": "Gate 1: Engram-Off Trunk Health Ablation",
        "normal": normal,
        "engram_off": engram_off,
        "delta_nats": delta_nats,
        "delta_ppl": delta_ppl,
        "per_pillar_delta_nats": per_pillar_delta,
        "decision": decision,
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# 3. Gate 2: Reserved Bus ABI Norms + RMSNorm Gamma Stats + Multilingual Fertility
# ---------------------------------------------------------------------------


def _inspect_optimizer_embed_and_groups(
    ckpt_path: Optional[Path],
    embed_shape: Tuple[int, int],
) -> Tuple[Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
    """Audit actual Muon/AdamW param-group weight decays & embed_tokens optimizer state from checkpoint."""
    if ckpt_path is None:
        return {"available": False}, None
    p = Path(ckpt_path)
    state_file = p if p.is_file() else (p / "trainer_state.pt")
    if not state_file.is_file():
        return {"available": False}, None
    try:
        ck = load_atomic_checkpoint(state_file, map_location="cpu")
    except Exception as exc:
        return {"available": False, "error": str(exc)}, None

    opt_sd = ck.get("trunk_optimizer_state_dict")
    if not isinstance(opt_sd, dict):
        return {"available": False, "reason": "no trunk_optimizer_state_dict"}, None

    audit: Dict[str, Any] = {
        "available": True,
        "tied_embed_lm_head": True,
        "schema": opt_sd.get("schema", "adamw"),
        "muon_groups": [],
        "adamw_groups": [],
        "embed_tokens_param_group_wd": None,
        "embed_tokens_optimizer_state_found": False,
    }

    if opt_sd.get("schema") == "subspace_split_muon_v1":
        m_sd = opt_sd.get("muon") or {}
        for idx, g in enumerate(m_sd.get("param_groups", [])):
            audit["muon_groups"].append(
                {
                    "group_idx": idx,
                    "weight_decay": float(g.get("weight_decay", 0.0)),
                    "lr": float(g.get("lr", 0.0)),
                    "num_params": len(g.get("params", [])),
                }
            )
        adamw_sd = opt_sd.get("adamw") or {}
    else:
        adamw_sd = opt_sd

    embed_state: Optional[Dict[str, torch.Tensor]] = None
    embed_pid: Optional[int] = None
    state_map = adamw_sd.get("state") or {}
    for pid, st in state_map.items():
        if isinstance(st, dict):
            ea = st.get("exp_avg")
            es = st.get("exp_avg_sq")
            if isinstance(ea, torch.Tensor) and tuple(ea.shape) == tuple(embed_shape):
                embed_pid = int(pid)
                embed_state = {
                    "exp_avg": ea.detach().float().cpu(),
                    "exp_avg_sq": es.detach().float().cpu() if isinstance(es, torch.Tensor) else torch.zeros_like(ea.float().cpu()),
                }
                audit["embed_tokens_optimizer_state_found"] = True
                break

    for idx, g in enumerate(adamw_sd.get("param_groups", [])):
        p_ids = [int(x) for x in g.get("params", [])]
        wd_val = float(g.get("weight_decay", 0.0))
        contains_embed = (embed_pid is not None and embed_pid in p_ids)
        if contains_embed:
            audit["embed_tokens_param_group_wd"] = wd_val
        audit["adamw_groups"].append(
            {
                "group_idx": idx,
                "weight_decay": wd_val,
                "lr": float(g.get("lr", 0.0)),
                "num_params": len(p_ids),
                "contains_embed_tokens": contains_embed,
            }
        )
    return audit, embed_state


@torch.no_grad()
def _count_abi_tokens_in_dev_locked(
    dev_loader: Optional[DevLockedLoader],
    *,
    abi_start: int,
    vocab_size: int,
    max_tokens_per_pillar: int = 131_072,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Count exact input and target occurrences for every ID in ``abi_start..vocab_size-1``."""
    in_counts = {tid: 0 for tid in range(abi_start, vocab_size)}
    tgt_counts = {tid: 0 for tid in range(abi_start, vocab_size)}
    if dev_loader is None or abi_start >= vocab_size:
        return in_counts, tgt_counts
    for pillar in dev_loader.available_pillars():
        for x_cpu, y_cpu, _, _ in dev_loader.iter_pillar_windows(
            pillar, seq_len=512, batch_size=4, max_tokens=max_tokens_per_pillar
        ):
            x_abi = x_cpu[(x_cpu >= abi_start) & (x_cpu < vocab_size)]
            if x_abi.numel() > 0:
                u, c = torch.unique(x_abi, return_counts=True)
                for tid_v, cnt_v in zip(u.tolist(), c.tolist()):
                    in_counts[int(tid_v)] += int(cnt_v)
            y_abi = y_cpu[(y_cpu >= abi_start) & (y_cpu < vocab_size)]
            if y_abi.numel() > 0:
                u, c = torch.unique(y_abi, return_counts=True)
                for tid_v, cnt_v in zip(u.tolist(), c.tolist()):
                    tgt_counts[int(tid_v)] += int(cnt_v)
    return in_counts, tgt_counts


@torch.no_grad()
def run_gate2_abi_norms_and_fertility(
    trunk: Core0LoopedTrunk,
    tokenizer_path: Optional[Path] = None,
    *,
    dev_loader: Optional[DevLockedLoader] = None,
    ckpt_dir: Optional[Path] = None,
    abi_start: int = CONTROL_BLOCK_START,
    collapse_ratio_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Gate 2: Per-ID Bus ABI Token Audit (Counts, RMS, Optimizer State, Param Groups) + RMSNorm + Fertility."""
    emb = trunk.embed_tokens.weight.detach().float().cpu()
    vocab_sz, d_emb = int(emb.shape[0]), int(emb.shape[1])

    opt_audit, embed_opt_state = _inspect_optimizer_embed_and_groups(ckpt_dir, (vocab_sz, d_emb))
    in_counts, tgt_counts = _count_abi_tokens_in_dev_locked(
        dev_loader, abi_start=abi_start, vocab_size=vocab_sz
    )

    # 2a. Full per-ID Reserved Bus ABI token audit (65,472..65,535) BEFORE touching any row!
    abi_audit: Dict[str, Any]
    if abi_start < vocab_sz:
        base_norms = emb[:abi_start].norm(dim=-1)
        abi_norms = emb[abi_start:vocab_sz].norm(dim=-1)
        abi_row_rms = torch.sqrt(emb[abi_start:vocab_sz].pow(2).mean(dim=-1))
        med_active = float(base_norms.median().item())
        mean_active = float(base_norms.mean().item())
        p10_active = float(torch.quantile(base_norms, 0.10).item())
        p90_active = float(torch.quantile(base_norms, 0.90).item())
        elem_rms_active = float(torch.sqrt(emb[:abi_start].pow(2).mean()).item())

        lat_inv = {v: k for k, v in LATENT_CARRIER_TOKEN_MAP.items()}
        per_id_records: List[Dict[str, Any]] = []
        collapsed_unprotected: List[Dict[str, Any]] = []
        protected_active: List[Dict[str, Any]] = []
        healthy_slots: List[Dict[str, Any]] = []

        for offset in range(vocab_sz - abi_start):
            tid = abi_start + offset
            nrm = float(abi_norms[offset].item())
            r_rms = float(abi_row_rms[offset].item())
            norm_ratio = nrm / max(med_active, 1e-8)
            rms_ratio = r_rms / max(elem_rms_active, 1e-8)
            label = ID_TO_CONTROL_TOKEN.get(tid) or lat_inv.get(tid) or f"<reserved_{tid}>"
            is_prot = tid in PROTECTED_ACTIVE_CONTROL_IDS
            ic = int(in_counts.get(tid, 0))
            tc = int(tgt_counts.get(tid, 0))

            opt_row: Optional[Dict[str, Any]] = None
            if embed_opt_state is not None:
                ea_row = embed_opt_state["exp_avg"][tid]
                es_row = embed_opt_state["exp_avg_sq"][tid]
                opt_row = {
                    "exp_avg_l2": round(float(ea_row.norm().item()), 8),
                    "exp_avg_sq_mean": round(float(es_row.mean().item()), 10),
                    "exp_avg_sq_max": round(float(es_row.max().item()), 10),
                    "is_zero_moment": bool(float(es_row.max().item()) == 0.0),
                }

            rec = {
                "token_id": tid,
                "name": label,
                "is_protected_active_token": is_prot,
                "dev_input_count": ic,
                "dev_target_count": tc,
                "norm": round(nrm, 6),
                "row_rms": round(r_rms, 6),
                "ratio_to_active_median_norm": round(norm_ratio, 6),
                "ratio_to_active_elem_rms": round(rms_ratio, 6),
                "optimizer_state": opt_row,
            }
            per_id_records.append(rec)
            if is_prot or ic > 0 or tc > 0:
                protected_active.append(rec)
            elif rms_ratio < collapse_ratio_threshold:
                collapsed_unprotected.append(rec)
            else:
                healthy_slots.append(rec)

        abi_audit = {
            "tied_embed_lm_head": True,
            "abi_range": [abi_start, vocab_sz - 1],
            "num_abi_slots": vocab_sz - abi_start,
            "active_vocab_norm_stats": {
                "median": round(med_active, 6),
                "mean": round(mean_active, 6),
                "p10": round(p10_active, 6),
                "p90": round(p90_active, 6),
                "element_rms": round(elem_rms_active, 6),
            },
            "abi_norm_min": round(float(abi_norms.min().item()), 6),
            "abi_norm_median": round(float(abi_norms.median().item()), 6),
            "abi_norm_max": round(float(abi_norms.max().item()), 6),
            "abi_min_ratio": round(float(abi_norms.min().item()) / max(med_active, 1e-8), 6),
            "collapse_threshold_ratio": collapse_ratio_threshold,
            "num_protected_active": len(protected_active),
            "num_collapsed": len(collapsed_unprotected),
            "num_healthy_unprotected": len(healthy_slots),
            "needs_abi_reset": len(collapsed_unprotected) > 0,
            "recommended_reset_allowlist": [r["token_id"] for r in collapsed_unprotected],
            "per_id_stats": per_id_records,
            "collapsed_preview": collapsed_unprotected[:16],
            "protected_preview": protected_active[:16],
        }
    else:
        abi_audit = {
            "skipped": True,
            "reason": f"vocab_size={vocab_sz} <= abi_start={abi_start}",
        }

    # 2b. RMSNorm gamma stats across entire trunk
    rmsnorm_stats: Dict[str, Dict[str, float]] = {}
    all_gammas: List[torch.Tensor] = []
    for name, mod in trunk.named_modules():
        if isinstance(mod, RMSNorm):
            w = mod.weight.detach().float().cpu()
            all_gammas.append(w)
            rmsnorm_stats[name] = {
                "min": round(float(w.min().item()), 6),
                "mean": round(float(w.mean().item()), 6),
                "median": round(float(w.median().item()), 6),
                "max": round(float(w.max().item()), 6),
                "std": round(float(w.std().item()), 6),
                "frac_lt_0_5": round(float((w < 0.5).float().mean().item()), 6),
                "frac_lt_0_1": round(float((w < 0.1).float().mean().item()), 6),
            }
    if all_gammas:
        cat_g = torch.cat(all_gammas, dim=0)
        rmsnorm_summary = {
            "num_rmsnorm_modules": len(rmsnorm_stats),
            "global_min": round(float(cat_g.min().item()), 6),
            "global_mean": round(float(cat_g.mean().item()), 6),
            "global_median": round(float(cat_g.median().item()), 6),
            "global_max": round(float(cat_g.max().item()), 6),
            "global_frac_lt_0_5": round(float((cat_g < 0.5).float().mean().item()), 6),
            "global_frac_lt_0_1": round(float((cat_g < 0.1).float().mean().item()), 6),
        }
    else:
        rmsnorm_summary = {"num_rmsnorm_modules": 0}

    # 2c. Multilingual core0_64k tokenizer fertility on EN / pt-BR / DE / FR / ES
    fertility: Dict[str, Any] = {"skipped": True}
    if tokenizer_path is not None and Path(tokenizer_path).is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))
        lang_stats: Dict[str, Dict[str, Any]] = {}
        en_bpt: Optional[float] = None
        for lang, text in MULTILINGUAL_FERTILITY_SAMPLES.items():
            n_bytes = len(text.encode("utf-8"))
            ids = tok.encode(text).ids
            n_toks = max(1, len(ids))
            bpt = float(n_bytes) / float(n_toks)
            tpb = float(n_toks) / float(max(1, n_bytes))
            if lang == "EN":
                en_bpt = bpt
            lang_stats[lang] = {
                "utf8_bytes": n_bytes,
                "tokens": n_toks,
                "bytes_per_token": round(bpt, 4),
                "tokens_per_100_bytes": round(tpb * 100.0, 3),
            }
        max_ratio = 1.0
        for lang, st in lang_stats.items():
            ratio = (en_bpt / st["bytes_per_token"]) if (en_bpt and st["bytes_per_token"] > 0) else 1.0
            st["fertility_ratio_vs_en"] = round(ratio, 4)
            if lang != "EN":
                max_ratio = max(max_ratio, ratio)

        if max_ratio > 2.2:
            fert_verdict = "KILL_MULTILINGUAL_FERTILITY_DISASTER"
        elif max_ratio > 1.6:
            fert_verdict = "WARN_MODERATE_FERTILITY_OVERHEAD"
        else:
            fert_verdict = "PASS_HEALTHY_MULTILINGUAL_FERTILITY"

        fertility = {
            "skipped": False,
            "tokenizer_path": str(tokenizer_path),
            "languages": lang_stats,
            "max_non_en_fertility_ratio": round(max_ratio, 4),
            "verdict": fert_verdict,
        }

    return {
        "gate": "Gate 2: Bus ABI Per-ID Audit + Optimizer Param-Group WD + RMSNorm Gamma + Fertility",
        "abi_token_audit": abi_audit,
        "optimizer_param_group_audit": opt_audit,
        "rmsnorm_summary": rmsnorm_summary,
        "rmsnorm_per_layer": rmsnorm_stats,
        "multilingual_fertility": fertility,
    }


# ---------------------------------------------------------------------------
# 4. Gate 3: <eod> Masking & Engram Boundary Audit + Narrative Prefix Tasting
# ---------------------------------------------------------------------------


def run_gate3_eod_audit_and_tasting(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    dev_loader: DevLockedLoader,
    *,
    tokenizer_path: Optional[Path],
    device: torch.device,
    seq_len: int,
    batch_size: int,
    max_tokens_per_pillar: int,
    tasting_max_new_tokens: int = 64,
    low_temp: float = 0.4,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Gate 3: <eod> Attention + Engram N-Gram Boundary Audit + Natural Narrative Tasting."""
    unmasked = _eval_nll_on_dev_locked(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        num_loops=2,
        eod_doc_masking=False,
        track_post_eod_boundary=True,
    )
    eod_masked = _eval_nll_on_dev_locked(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        num_loops=2,
        eod_doc_masking=True,
        track_post_eod_boundary=True,
    )
    d_overall = (
        round(float(eod_masked["overall_nll"] - unmasked["overall_nll"]), 6)
        if (eod_masked["overall_nll"] is not None and unmasked["overall_nll"] is not None)
        else None
    )
    d_boundary = (
        round(float(eod_masked["post_eod_3tok_nll"] - unmasked["post_eod_3tok_nll"]), 6)
        if (eod_masked["post_eod_3tok_nll"] is not None and unmasked["post_eod_3tok_nll"] is not None)
        else None
    )

    tasting_results: List[Dict[str, Any]] = []
    if tokenizer_path is not None and Path(tokenizer_path).is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))
        bos_prefix = [TOK_BOS] if TOK_BOS < trunk.config.vocab_size else []
        combined_prompts: List[Tuple[str, str, str]] = [
            ("natural_narrative", pid, txt) for pid, txt in NATURAL_NARRATIVE_PROMPTS
        ] + [
            ("instruction_canary", pid, txt)
            for pid, txt in TASTING_PROMPTS
            if pid in ("en_prose", "python_fn", "c_arith")
        ]
        for idx, (category, pid, prompt_text) in enumerate(combined_prompts):
            enc_ids = bos_prefix + tok.encode(prompt_text).ids
            g_ids, g_nan = _generate_tokens(
                trunk,
                tier1_engram,
                enc_ids,
                device=device,
                max_new_tokens=tasting_max_new_tokens,
                temperature=0.0,
                num_loops=2,
                use_amp_bf16=(device.type == "cuda"),
                seed=seed + idx,
            )
            t_ids, t_nan = _generate_tokens(
                trunk,
                tier1_engram,
                enc_ids,
                device=device,
                max_new_tokens=tasting_max_new_tokens,
                temperature=low_temp,
                top_p=0.9,
                num_loops=2,
                use_amp_bf16=(device.type == "cuda"),
                seed=seed + 100 + idx,
            )
            tasting_results.append(
                {
                    "category": category,
                    "prompt_id": pid,
                    "prompt": prompt_text,
                    "greedy_tokens": len(g_ids),
                    "greedy_non_finite": g_nan,
                    "greedy_text": tok.decode(g_ids, skip_special_tokens=False),
                    "low_temp": low_temp,
                    "low_temp_tokens": len(t_ids),
                    "low_temp_non_finite": t_nan,
                    "low_temp_text": tok.decode(t_ids, skip_special_tokens=False),
                }
            )

    return {
        "gate": "Gate 3: <eod> Boundary Audit + Narrative Prefix Tasting",
        "unmasked": unmasked,
        "eod_masked": eod_masked,
        "delta_overall_nll_masked_minus_unmasked": d_overall,
        "delta_post_eod_3tok_nll_masked_minus_unmasked": d_boundary,
        "tasting": tasting_results,
    }


# ---------------------------------------------------------------------------
# 5. Gate 4: Baseline R in {1, 2, 3, 4, 8} Probe (Unfolded & Committed Final-Loop KV)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_sequential_committed_probe(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    dev_loader: DevLockedLoader,
    *,
    device: torch.device,
    num_loops: int,
    seq_len: int = 128,
    max_windows: int = 4,
) -> Dict[str, Any]:
    """Run exact token-by-token autoregressive Committed Final-Loop KV (8 fixed KV layers)."""
    pillars = dev_loader.available_pillars()
    nll_sum = 0.0
    tok_cnt = 0
    kv_layers = 0
    per_loop_accum = [0.0] * num_loops
    prelude_rms_sum = 0.0
    n_runs = 0

    for pillar in pillars:
        if n_runs >= max_windows:
            break
        for x_cpu, y_cpu, _, _ in dev_loader.iter_pillar_windows(
            pillar, seq_len=seq_len, batch_size=1, max_tokens=seq_len * 2
        ):
            if n_runs >= max_windows:
                break
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            e_t1 = (
                tier1_engram(x, update_bloom=False, validate_bounds=False)
                if tier1_engram is not None
                else None
            )
            u_out, _, diag = trunk.forward_sequential_committed_kv(
                x, num_loops=num_loops, e_tier1=e_t1
            )
            kv_layers = int(diag["kv_layer_count"])
            prelude_rms_sum += float(diag["prelude_rms"])
            for r_i, v_r in enumerate(diag["per_loop_rms"]):
                per_loop_accum[r_i] += float(v_r)
            n_runs += 1

            logits = F.linear(u_out.reshape(-1, u_out.shape[-1]).float(), trunk.embed_tokens.weight.float())
            y_flat = y.reshape(-1)
            valid = y_flat != -100
            if bool(valid.any().item()):
                tl = F.cross_entropy(logits, y_flat, ignore_index=-100, reduction="none")
                nll_sum += float(tl[valid].sum().item())
                tok_cnt += int(valid.sum().item())

    nll = (nll_sum / tok_cnt) if tok_cnt > 0 else None
    p_avg = prelude_rms_sum / max(1, n_runs)
    loop_avg = [round(v / max(1, n_runs), 6) for v in per_loop_accum]
    return {
        "nll": round(nll, 6) if nll is not None else None,
        "ppl": _safe_ppl(nll),
        "scored_tokens": tok_cnt,
        "kv_layer_count": kv_layers,
        "prelude_rms": round(p_avg, 6),
        "per_loop_rms": loop_avg,
        "rms_growth_ratio": round(loop_avg[-1] / max(p_avg, 1e-6), 6) if loop_avg else 1.0,
    }


def run_gate4_r_loop_baseline_probe(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    dev_loader: DevLockedLoader,
    *,
    device: torch.device,
    r_values: Sequence[int] = (1, 2, 3, 4, 8),
    seq_len: int = 512,
    batch_size: int = 4,
    max_tokens_per_pillar: int = 32_768,
    seq_probe_len: int = 64,
    seq_probe_windows: int = 4,
) -> Dict[str, Any]:
    """Gate 4: Baseline ``R in {1, 2, 3, 4, 8}`` probe (unfolded KV + sequential & parallel Committed KV)."""
    by_r: Dict[str, Dict[str, Any]] = {}
    for r in r_values:
        unfolded = _eval_nll_on_dev_locked(
            trunk,
            tier1_engram,
            dev_loader,
            device=device,
            seq_len=seq_len,
            batch_size=batch_size,
            max_tokens_per_pillar=max_tokens_per_pillar,
            num_loops=int(r),
            use_committed_kv=False,
        )
        parallel_committed = _eval_nll_on_dev_locked(
            trunk,
            tier1_engram,
            dev_loader,
            device=device,
            seq_len=seq_len,
            batch_size=batch_size,
            max_tokens_per_pillar=max_tokens_per_pillar,
            num_loops=int(r),
            use_committed_kv=True,
        )
        seq_committed = _eval_sequential_committed_probe(
            trunk,
            tier1_engram,
            dev_loader,
            device=device,
            num_loops=int(r),
            seq_len=seq_probe_len,
            max_windows=seq_probe_windows,
        )
        by_r[str(int(r))] = {
            "num_loops": int(r),
            "unfolded_kv": unfolded,
            "parallel_committed_kv": parallel_committed,
            "sequential_committed_kv": seq_committed,
        }

    return {
        "gate": "Gate 4: Baseline R in {1, 2, 3, 4, 8} Anchor Probe",
        "r_values": [int(r) for r in r_values],
        "results_by_r": by_r,
    }


# ---------------------------------------------------------------------------
# 6. Markdown Report Renderer & CLI Entrypoint
# ---------------------------------------------------------------------------


def render_4gate_markdown(report: Dict[str, Any]) -> str:
    ck = report["checkpoint"]
    g1 = report["gate1_engram_off"]
    g2 = report["gate2_abi_norms_fertility"]
    g3 = report["gate3_eod_and_tasting"]
    g4 = report["gate4_r_loop_anchor"]

    lines: List[str] = [
        f"# Core0-500M 5.0B Milestone — Carbon 4-Gate Diagnostic Report",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_sec']:.1f}s` | **Device:** `{report['device']}`",
        f"- **Checkpoint:** `{ck['source']}` | **Step:** `{ck['step']:,}` | **Tokens:** `{ck['total_tokens']:,}` (`{ck['total_tokens']/1e9:.4f}B`)",
        "",
        "## Gate 1: Engram-Off Trunk Health Ablation",
        "",
        f"- **Verdict:** **`{g1['decision']}`** — {g1['recommendation']}",
        f"- **Normal (`S3-1B` ON):** `NLL={g1['normal']['overall_nll']}`, `PPL={g1['normal']['overall_ppl']}`",
        f"- **Ablated (`engram_out=0`):** `NLL={g1['engram_off']['overall_nll']}`, `PPL={g1['engram_off']['overall_ppl']}`",
        f"- **Delta:** `Δnats={g1['delta_nats']:+.4f}` | `ΔPPL={g1['delta_ppl']:+.2f}` | Per-pillar `Δnats`: `{g1['per_pillar_delta_nats']}`",
        "",
        "## Gate 2: Reserved Bus ABI Norms, RMSNorm γ & Multilingual Fertility",
        "",
    ]
    abi = g2["abi_token_audit"]
    if not abi.get("skipped"):
        lines.append(
            f"- **Bus ABI Tokens (`65,472..65,535`):** `collapsed={abi['num_collapsed']}/{abi['num_abi_slots']}` "
            f"(`min_ratio={abi['abi_min_ratio']:.4f}`, `active_median_norm={abi['active_vocab_norm_stats']['median']:.4f}`, "
            f"`needs_abi_reset={abi['needs_abi_reset']}`)"
        )
    rms = g2["rmsnorm_summary"]
    lines.append(
        f"- **RMSNorm γ (`{rms.get('num_rmsnorm_modules', 0)}` layers):** "
        f"`min={rms.get('global_min')}`, `mean={rms.get('global_mean')}`, `median={rms.get('global_median')}`, "
        f"`max={rms.get('global_max')}`, `frac<0.5={rms.get('global_frac_lt_0_5')}`"
    )
    fert = g2["multilingual_fertility"]
    if not fert.get("skipped"):
        lines.append(
            f"- **Tokenizer Fertility (`core0_64k`):** **`{fert['verdict']}`** (`max_non_EN_ratio={fert['max_non_en_fertility_ratio']:.3f}x`)"
        )
        lines.extend(["", "| Language | UTF-8 Bytes | Tokens | Bytes/Tok | Ratio vs EN |", "| :--- | :---: | :---: | :---: | :---: |"])
        for lang, st in fert["languages"].items():
            lines.append(
                f"| `{lang}` | `{st['utf8_bytes']}` | `{st['tokens']}` | `{st['bytes_per_token']}` | `{st['fertility_ratio_vs_en']}x` |"
            )

    lines.extend(
        [
            "",
            "## Gate 3: `<eod>` Masking & Cross-`<eod>` Engram Boundary Audit + Tasting",
            "",
            f"- **Observed `<eod>` Transitions:** `{g3['unmasked'].get('eod_transitions_observed', 0)}` "
            f"(`avg {g3['unmasked'].get('avg_eod_per_window', 0)}/window`)",
            f"- **Overall NLL:** `unmasked={g3['unmasked']['overall_nll']}` vs `eod_masked={g3['eod_masked']['overall_nll']}` "
            f"(`Δ={g3['delta_overall_nll_masked_minus_unmasked']}`)",
            f"- **First-3 Post-`<eod>` Boundary Tokens NLL:** `unmasked={g3['unmasked'].get('post_eod_3tok_nll')}` vs "
            f"`eod_masked={g3['eod_masked'].get('post_eod_3tok_nll')}` (`Δ={g3['delta_post_eod_3tok_nll_masked_minus_unmasked']}`)",
            "",
        ]
    )
    for item in g3.get("tasting", []):
        g_txt = item["greedy_text"].replace("\n", "\\n")[:180]
        t_txt = item["low_temp_text"].replace("\n", "\\n")[:180]
        lines.append(f"- **`{item['category']}/{item['prompt_id']}`:** greedy=`{g_txt}` | T={item['low_temp']}=`{t_txt}`")

    lines.extend(
        [
            "",
            "## Gate 4: Baseline `R` Anchor (`t = 5.0B`)",
            "",
            "| R | Unfolded PPL (NLL) | Parallel Committed-KV PPL (NLL) | Seq Committed-KV PPL (8 KV layers) | Final/Prelude RMS Ratio |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r_str, entry in g4["results_by_r"].items():
        u = entry["unfolded_kv"]
        pc = entry["parallel_committed_kv"]
        sc = entry["sequential_committed_kv"]
        lines.append(
            f"| `R={r_str}` | `{u['overall_ppl']}` (`{u['overall_nll']}`) | "
            f"`{pc['overall_ppl']}` (`{pc['overall_nll']}`) | "
            f"`{sc['ppl']}` (`kv={sc['kv_layer_count']}`) | `{u['rms_growth_ratio']}x` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_all_4_carbon_gates(
    *,
    ckpt_dir: Path,
    shard_dir: Path,
    tokenizer_path: Optional[Path] = DEFAULT_TOKENIZER,
    device_str: str = "auto",
    eval_seq_len: int = 1024,
    eval_batch_size: int = 4,
    max_tokens_per_pillar: int = 65_536,
    r_values: Sequence[int] = (1, 2, 3, 4, 8),
    seq_probe_len: int = 128,
    seq_probe_windows: int = 4,
    tasting_max_new_tokens: int = 64,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))

    trunk, tier1_engram, ckpt_info = load_core0_checkpoint_universal(ckpt_dir, device=device)
    dev_loader = DevLockedLoader(shard_dir, vocab_size=trunk.config.vocab_size)

    g1 = run_gate1_engram_off_ablation(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        seq_len=eval_seq_len,
        batch_size=eval_batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
    )
    g2 = run_gate2_abi_norms_and_fertility(
        trunk, tokenizer_path=tokenizer_path, dev_loader=dev_loader, ckpt_dir=ckpt_dir
    )
    g3 = run_gate3_eod_audit_and_tasting(
        trunk,
        tier1_engram,
        dev_loader,
        tokenizer_path=tokenizer_path,
        device=device,
        seq_len=eval_seq_len,
        batch_size=eval_batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        tasting_max_new_tokens=tasting_max_new_tokens,
    )
    g4 = run_gate4_r_loop_baseline_probe(
        trunk,
        tier1_engram,
        dev_loader,
        device=device,
        r_values=r_values,
        seq_len=min(eval_seq_len, 1024),
        batch_size=eval_batch_size,
        max_tokens_per_pillar=min(max_tokens_per_pillar, 32_768),
        seq_probe_len=seq_probe_len,
        seq_probe_windows=seq_probe_windows,
    )

    report: Dict[str, Any] = {
        "schema_version": "core0_5b_carbon_4gates_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "device": str(device),
        "checkpoint": ckpt_info,
        "gate1_engram_off": g1,
        "gate2_abi_norms_fertility": g2,
        "gate3_eod_and_tasting": g3,
        "gate4_r_loop_anchor": g4,
    }

    if output_json is not None:
        _atomic_write_json(Path(output_json), report)
    if output_md is not None:
        md_p = Path(output_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_text = render_4gate_markdown(report)
        tmp = md_p.with_name(f"{md_p.name}.tmp.{os.getpid()}")
        tmp.write_text(md_text, encoding="utf-8")
        os.replace(tmp, md_p)
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Core0-500M 5.0B Milestone — Carbon 4-Gate Diagnostic Suite."
    )
    p.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_ROOT / "latest")
    p.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--eval-seq-len", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--max-eval-tokens-per-pillar", type=int, default=65_536)
    p.add_argument("--r-values", type=str, default="1,2,3,4,8")
    p.add_argument("--seq-probe-len", type=int, default=128)
    p.add_argument("--seq-probe-windows", type=int, default=4)
    p.add_argument("--tasting-max-new-tokens", type=int, default=64)
    p.add_argument("--output-json", type=Path, default=DEFAULT_CKPT_ROOT / "diag_5b_carbon_gates.json")
    p.add_argument("--output-md", type=Path, default=DEFAULT_CKPT_ROOT / "diag_5b_carbon_gates.md")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    r_vals = tuple(int(x.strip()) for x in args.r_values.split(",") if x.strip())
    rep = run_all_4_carbon_gates(
        ckpt_dir=args.ckpt_dir,
        shard_dir=args.shard_dir,
        tokenizer_path=args.tokenizer,
        device_str=args.device,
        eval_seq_len=args.eval_seq_len,
        eval_batch_size=args.eval_batch_size,
        max_tokens_per_pillar=args.max_eval_tokens_per_pillar,
        r_values=r_vals,
        seq_probe_len=args.seq_probe_len,
        seq_probe_windows=args.seq_probe_windows,
        tasting_max_new_tokens=args.tasting_max_new_tokens,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(
        json.dumps(
            {
                "checkpoint": rep["checkpoint"],
                "gate1_decision": rep["gate1_engram_off"]["decision"],
                "gate1_delta_nats": rep["gate1_engram_off"]["delta_nats"],
                "gate2_abi_collapsed": rep["gate2_abi_norms_fertility"]["abi_token_audit"].get("num_collapsed"),
                "gate2_fertility_verdict": rep["gate2_abi_norms_fertility"]["multilingual_fertility"].get("verdict"),
                "gate3_delta_post_eod_3tok_nll": rep["gate3_eod_and_tasting"]["delta_post_eod_3tok_nll_masked_minus_unmasked"],
                "gate4_r_values": rep["gate4_r_loop_anchor"]["r_values"],
                "output_json": str(args.output_json),
                "output_md": str(args.output_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
