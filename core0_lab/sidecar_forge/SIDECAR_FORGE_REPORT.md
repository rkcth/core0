# Core 0 Portable Sidecar Pack-Forge & Nightly Community Donor Kit — Engineering Report

**Date:** 2026-12-31  
**License:** 100% Open-Source `Apache-2.0` (`$0` cloud spend, `0` GPU touches during CPU-only build/CI)  
**Scope:** Strictly self-contained under `core0_lab/sidecar_forge/` (zero modifications to any files outside `core0_lab/sidecar_forge/`).

---

## 1. Deliverables Summary

| File | Purpose |
|---|---|
| [__init__.py](__init__.py) | Clean public package exports for presets, architecture, Cartridge Algebra, Stranger SDK, trainer, and HF sync. |
| [sidecar_arch.py](sidecar_arch.py) | Verified `SidecarPackConfig` presets, `Core0SidecarModule` (+ `ScalarAbstinenceGate`), locked Gate E4a `2×16d` `Tier2CartridgeEngram` (`Orthogonal(gain=8.0)` + Zero-Router `+`/`−` Cartridge Algebra + INT4 `16 B/32d` round-trip), `StrangerSDKRegularizer`, `calibrate_mount_profile`, checkpointed `forward_frozen_trunk_with_sidecar`, and exact O(`chunk×V`) full-vocab abstinence KL. |
| [train_sidecar_pack.py](train_sidecar_pack.py) | Portable CUDA (`4× RTX 3090 sm_86`) + ROCm (`2× R9700 gfx1201`) + CPU (`gloo`) trainer: auto hardware detection, frozen BF16 trunk + 4-way sharded `HeadParallelArmF3Engram` Tier-1, ZeRO-1 `AdamW` & per-expert 3D `ExpertBatchedMuon`, `Core0-Neg-Anchor` 30% replay, final 10% Q4 QAT cooldown, zero-loss `SIGTERM`/`SIGINT`/`--deadline-epoch`/periodic atomic checkpoints, `.omnipack` safetensors export, opt-in single-repo `HF_TOKEN` upload, and `--smoke-test`. |
| [pack_sidecar_shards.py](pack_sidecar_shards.py) | 100% CPU-only turnkey dataset packer & cryptographic auditor (`.jsonl`/`.jsonl.gz`/`.parquet` ingestion, strict SPDX gate, exact SHA-256 dedup, frozen `0.0%` Sealed-Vault decontamination, P0-6 stranger quarantine, exact Core 0 `64K` tokenizer framing, deterministic `1%` val split, `--verify-only` audit). |
| [DATASET_SPEC.md](DATASET_SPEC.md) | Machine-actionable dataset specification & agent playbook for building verified STEM, Coding, and specialist sidecar shards. |
| [core0_donor_run.sh](core0_donor_run.sh) | Turnkey detached Docker nightly launcher (`--box coding-1.5b`, `--box stem-1.5b`, `--box lang-228m --lang <...>`, `--smoke-test`, `--until-hhmm`, `stop` via `pkill -TERM -P 1`, `status`, auto `nvidia-smi` vs `/dev/kfd` detection, `--ulimit core=0:0`, non-root UID:GID, `<85%` disk guard). |
| [Dockerfile.cuda3090](Dockerfile.cuda3090) | Lean `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (`sm_86`) container with pinned open-source dependencies (`numpy`, `pyarrow`, `zstandard`, `safetensors`, `tokenizers`, `huggingface_hub`, `datasets`). |
| [DONOR_QUICKSTART_4X3090.md](DONOR_QUICKSTART_4X3090.md) | 1-page setup guide for `4× RTX 3090` donors covering `--box coding-1.5b`, `--box stem-1.5b`, `--box lang-228m`, dataset packing, 5-minute smoke test, overnight cron/systemd scheduling, zero-loss morning curfew, and single-repo `HF_TOKEN` sync. |
| [test_sidecar_forge_cpu.py](test_sidecar_forge_cpu.py) | Comprehensive single-rank CPU (including `pack_sidecar_shards.py`) & 4-rank CPU `gloo` `torchrun` verification suite. |

---

## 2. Verified Sidecar Presets (`Core0 Bus ABI v1`, `H = 2,304`, `3 Core + 1 Coda`)

All counts were analytically computed AND verified against instantiated PyTorch `nn.Module` parameters (`torch.device("meta")` + CPU):

| Preset | MoE Shape | Total Params | Active Expert Params | Active Total Params | Est. Q4 VRAM | Tier-2 INT4 (`2×16d`, `2.09M`) | Co-Socket Role |
|---|---|---:|---:|---:|---:|---:|---|
| `228m_a28m` | `16E` top-2, `d_ff=512` | `228,123,648` (`228.1M`) | `28,311,552` (`28.3M`) | `29,942,784` (`29.9M`) | `~114.5 MB` | `161.125 MiB` | Domain / Language Pack |
| `1_5b_a100m` | `64E` top-4, `d_ff=896` | `1,587,520,512` (`1.59B`) | `99,090,432` (`99.1M`) | `101,164,032` (`101.2M`) | `~783.6 MB` | `161.125 MiB` | Flagship Coding / STEM Pack |
| `core1_2_2b_a350m` | `32E` top-5, `d_ff=2560` + scalar gate | `2,266,721,284` (`2.27B`) | `353,894,400` (`353.9M`) | `355,691,524` (`355.7M`) | `~1,117.2 MB` | Disabled (`0 MiB`) | Deferred Additive Reasoning Co-Socket (`is_additive_cosocket=True`) |
| `tiny_cpu_test` | `4E` top-2, `d_ff=32`, `H=64` | `140,544` | `49,152` | `91,392` | `<1 MB` | `256` rows/head | CPU & 4-Rank `gloo` CI |

---

## 3. Dual Clean-Context Audit & Verified P0/P1 Fixes

Both `sidecar_arch.py` and `train_sidecar_pack.py` underwent independent clean-context adversarial audits by **Amazon Ergo 1.0** (`pi --provider amazon-ergo --model global.amazon.ergo-1.0 --no-session --no-tools`) and **Gemini Carbon High** (clean-context read-only audit subagent). Every verified P0 and P1 catch was fixed and regression-tested:

### Amazon Ergo 1.0 Verified Catches Fixed
1. **[P0] NaN fail-open in `calibrate_mount_profile()`:** Added explicit finiteness checks across router weights, Socket-1 activations, LSE scores, `(tau_p, sigma_p)`, and raw/clamped socket deltas so non-finite values always fail CLOSED (`passed_zero_trust_gate=False`).
2. **[P1] `_apply()` FP32 rounding:** Snapshotted pinned FP32/integer buffers (`w_up_t2`, scales, EMA, LUT) before `super()._apply(fn)` and re-moved originals to target device without dtype rounding, preserving bit-exact FP32 under `.to(bfloat16)`.
3. **[P1] Held-out FPR, full ABI coverage, & `u1_hub_pcs` validation:** Split whitened Socket-1 scores 50/50 with split-conformal finite-sample quantile (`ceil((1-α)(n+1))-1`), validated caller `u1_hub_pcs` shape/finiteness/orthonormality, required full ABI socket coverage, and bound profiles via `pack_weights_sha256`.
4. **[P1] Exact stationary boxcar occupancy & unbiased foreign RMS cap:** Fixed `p_start = 1 - (1 - prob)^(1/W)` over `seq_len + W - 1` pre-padded starts (empirical occupancy `0.480` vs target `0.500`), and capped foreign perturbations against unbiased `RMS(h)` (exact `0` when `RMS(h) == 0`).
5. **[P1] Production synthetic-data/trunk guard, ROCm pre-init check, resume manifest validation, CUDA RNG save/restore, rank-0 barrier ordering, fresh staging `.omnipack` swap, manifest-only HF upload, and post-reduction/clipping finiteness checks.**

### Gemini Carbon High Verified Catches Fixed
1. **[P0] 24 GB RTX 3090 / 32 GB R9700 VRAM safety:** Wrapped all 7 MoE socket invocations in `grad_checkpoint(..., use_reentrant=False)` with recompute-safe `last_expert_load` snapshot/restore (zero expert-load double-counting!), called `optimizer.zero_grad(set_to_none=True)` immediately after `optimizer.step()`, cleared `ZeroRedundancyOptimizer._all_states` after consolidation, eliminated duplicate GPU dict copy in `load_sidecar_atomic_checkpoint`, and added a `<=26 GiB` VRAM guard for `core1_2_2b_a350m`.
2. **[P0] Exact full-vocab O(`chunk×V`) abstinence KL:** Replaced truncated top-K `p_base` vs full-vocab `sc_log_probs` mismatch with exact full-vocab chunked KL (`dKL/dz = softmax(z_sc) - softmax(z_base)`), eliminating tail-mass collapse and yielding exact `0.0` loss & `0.0` grad at `u_s == u_b` (dropping test `neg_kl` from `1.3877` to `0.00038`!).
3. **[P0] Symmetric `f_noise` & disabled `p_drop` on `Core0-Neg-Anchor` KL steps:** Sampled `f_noise_r0` once and injected it identically into both `u_base` and `u_out` while disabling self-dropout on neutral KL steps so Step-0 abstinence yields `max |u_out - u_base| == 0.0`.
4. **[P0] Post-export BF16 + INT4 calibration & SHA-256 parity:** Materialized exported BF16 sidecar (`qat_enabled=False`) + `PackedInt4Cartridge` (reloaded into Tier-2) BEFORE `calibrate_mount_profile`, hashing the exact exported safetensors so hosts verify `pack_weights_sha256` bit-for-bit.
5. **[P0] Tier-2 `Bloom>=3` + `canon_lut` serialization & algebra guard:** Persisted `canon_lut_sha256`, `use_bloom`, and `bloom.<order>.packed_counters` in `PackedInt4Cartridge`, restored them on load (preventing 100% n-gram wipeout), always loaded `DEFAULT_CANON_LUT` for 64K vocab, and rejected `use_bloom=True` / mismatched LUTs in `merge_cartridges` / `unlearn_cartridge`.
6. **[P0] Per-expert 3D `ExpertBatchedMuon`:** Replaced broken `ndim == 2` Muon routing (which targeted `router.weight`) with `ExpertBatchedMuon` applying `orthogonalize_batch_2d` directly across 3D `[E, M, N]` expert tensors (`w_gate`, `w_up`, `w_down`) while keeping routers/norms in `AdamW`.
7. **[P1] Multi-rank sync & zero-stall hygiene:** Broadcasted Rank-0 neutral probe across ranks for calibration, extracted trunk-only `U_{1,16}` before Tier-2 injection, folded `layer1.norm.weight` into `w_router`, audited cascaded closed-loop OOD RMS, synchronized `[sig_flag, dl_flag]` and memory-guard errors across ranks, added global virtual window striding in `SidecarTokenStream`, in-place `all_reduce` for large FP32 grads, `pack_name` path-traversal regex, Tier-2 resume config checks, and eliminated per-step GPU `.item()` sync stalls.

---

## 4. CPU-Only & 4-Rank `gloo` Verification Results

Executed inside `vllm-rocm-qwen4:gfx1201-fla` with **ZERO GPU devices mounted** (`--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 --user $(id -u):$(id -g)`):

| Verification Suite | Command | Result & Key Metrics |
|---|---|---|
| **Single-Rank CPU (`Tests 1–6`)** | `python3 core0_lab/sidecar_forge/test_sidecar_forge_cpu.py` | **PASS** — Exact `228m_a28m` / `1_5b_a100m` / `core1_2_2b_a350m` param counts; Step-0 identity & Step-0/1 grads; `emp_drop=0.205`, `emp_occ=0.480`, foreign `max_cos=5.48e-08`; Tier-2 `2×16d` FP32 algebra `err=2.98e-08`, INT4 round-trip `cos=0.99896`, Bloom INT4 preservation; Zero-trust calibration `FPR=0.0195`, NaN fail-closed; exact `KL=0` abstinence & `grad_ckpt` load-balance parity; CUDA `sm_86` / ROCm `gfx1201` / CPU detection; atomic save/resume, `.omnipack` export, `ExpertBatchedMuon`, deadline exit, path-traversal guard, and `core0_donor_run.sh --dry-run` (Box #1, Box #2, `--smoke-test`, ROCm). |
| **4-Rank CPU `gloo` (`Test 7`)** | `torchrun --standalone --nnodes=1 --nproc_per_node=4 core0_lab/sidecar_forge/test_sidecar_forge_cpu.py --multi-rank-gloo` | **PASS (`0` deadlocks)** — Exact `4× RTX 3090` topology (`world_size=4`, `zero1=True`): 4-way sharded `HeadParallelArmF3Engram`, ZeRO-1 sidecar training, Tier-2 `Bloom>=3` DDP sync, Q4 QAT cooldown, cooperative `consolidate_state_dict(to=0)` atomic save at step 2 & resume to step 4 (`2,048` tokens, `neg_kl=0.00040`), broadcasted calibration (`cal_fpr=0.015625`), and `.omnipack` export. |

---

## 5. Next Step to Publish `sidecar_forge/` to `github.com/rkcth/core0`

1. Copy `core0_lab/sidecar_forge/` (plus its read-only Core 0 core modules: `pack_forge/`, `tandem_wsd/bus_v31.py`, `rdna4_speedup/phase0_lossless.py`, `rdna4_speedup/phase1_fp8_muon.py`, `fusion_primitives/bus_tokens.py`, `m3_train/arm_f3_bloom.py`, `tokenizer_64k/code_safe_canonical_lut.bin`) onto a feature branch in `github.com/rkcth/core0`.
2. Open a non-draft Pull Request (`draft: false`) on `github.com/rkcth/core0` including `DONOR_QUICKSTART_4X3090.md` and `Dockerfile.cuda3090`, run the 5-minute `--smoke-test` on a donor `4× RTX 3090` rig, and merge to `main`.
