# RFC: 3-Core Modular Bus Architecture (`Core 0` / `Reasoning Core` / `Perception Core`), Hardened `Bus ABI v1` & `R = 1..16` Loop Plan

*Status: Open Request for Feedback (`2027-01-01`, pre-Phase-2 `5B → 20B` freeze) · License: `Apache-2.0`*
*Independent Adversarial Audits: [Gemini Carbon High](15_CARBON_ADVERSARIAL_3CORE_ABI_AUDIT.md) · [Amazon Ergo 1.0](15_ERGO_ADVERSARIAL_3CORE_ABI_AUDIT.md)*
*Related: [Sidecar Dataset Spec](sidecar_forge/DATASET_SPEC.md) · [Prose, Chat, Portuguese & Kid-Safe Conditioning Hunt](sidecar_forge/PROSE_CHAT_DATASET_HUNT.md)*

---

## 1. The Big Picture: A "Motherboard" Architecture Scaling From Phone to Multi-GPU

Instead of monolithic 30B–70B+ models that bloat VRAM and force a full retrain whenever you want a new capability, this architecture splits intelligence into **three independently swappable Cores** plus **hot-swappable Domain Sidecars**, all communicating over one frozen canonical wire standard (**`Core0 Bus ABI v1`**):

| Tier | Name | Role | Scaling / Swapping |
|---|---|---|---|
| **Tier 0** | **`Core 0`** (`~475M`, `~275 MB` Q4) | **OS Kernel, Bus Router, Tool Runner (`<c>`/`<kb>`/`<sym>`), & Fast `R=1` Self-Drafter.** Paired with `S3-1B` Tier-1 INT4 Engram (`769 MiB` RAM, `0 B` VRAM). | Always resident. Defines permanent **`Core0 Bus ABI v1`** (`core0_64k` tokenizer + `H = 2,304` canonical tap contract). |
| **Domain Packs** | **Core 0 Sidecars** (`228M` / `1.5B` MoE) | Hot-swappable domain specialists (`Coding`, `STEM`, `Prose EN/DE/FR/ES/PT-BR`, `Blender/CAD`, etc.) + `0 B` VRAM Domain Engrams. | 100% plug-and-play on frozen `Core 0`. Upgrade `v1 → v2` or `228M → 1.5B` without touching `Core 0` or other packs. |
| **Tier 1** | **`Reasoning Core`** (`S / M / L / XL`, formerly `Core 1`) | **Pure Deep Reasoning, Math, Architecture & Long-Horizon Planning.** Zero pixel/audio/video weights diluting its intelligence. | Scales `S → M → L → XL` (depth growth / sparse MoE upcycling). `S (≤2B)` attaches via additive co-socket; `M/L/XL (4B–32B)` attaches via **Pre-Softmax Logit Fusion** over shared `core0_64k` so big reasoners are never bottlenecked by `Core 0`'s 2-layer Coda. |
| **Tier 2** | **`Perception Core`** (`Lite / Pro / Ultra`, formerly `Core 2`) | **Unified Sensory & World-Model Backbone:** Vision, Video, Audio-In, 3D-Spatial Understanding, and **Computer Control (GUI screen perception)** unified together so modalities reinforce each other. | Peer on `Core0 Bus ABI v1` (Layer-2 `<lat_slot>` carriers + typed **FP32 `SpatialFeatureBuffer`** sideband for lossless sub-pixel GUI/3D coordinates). Locks **`Perception Bus ABI v1`** for its own swappable specialist/generation sidecars: **`GUI-Control`** (`~100–250M`, ~50ms), **`Gen-Speech`** (`~200–500M`), **`Gen-Image`** (`~1–4B`), **`Gen-3D`** (`~1–2B` `.glb` meshes + Blender `bpy` feedback loop), and **`Gen-Video`** (`~3–8B`, unloaded = `0 MB` VRAM). |

### 5-Tier Hardware Ladder (All Sharing One `Bus ABI v1` & Identical Sidecars)

| Hardware Tier | `Core 0` + Engram | Active Sidecars | `Reasoning Core` | `Perception Core` + Gen Packs | Resident Footprint |
|---|---|---|---|---|---|
| **1. Mobile / Phone** *(4–6 GB RAM budget)* | `Core 0` (`280 MB`) + Mobile Engram (`150–400 MB`) | 1–2× `228M` hot-swapped | *Off* (uses `Core 0` adaptive loops) | `Perception Nano/Lite` + on-demand `Gen-Speech` / `Gen-Image-Nano` | **`~1.0–1.8 GB`** |
| **2. Laptop CPU-Only** *(16 GB RAM, no GPU)* | `Core 0` (`280 MB`) + `S3-1B` Engram (`770 MB`) | `1.5B` MoE (`~300M` active → `~450 MB` read/tok!) | `Reasoning S` (wakes on hard turns) | `Perception Lite` + `Gen-Speech` | **`~2.5–4.0 GB` RAM** *(usable reading speed on DDR5/LPDDR5X!)* |
| **3. Laptop GPU** *(6–8 GB VRAM)* | `Core 0` VRAM, Engram RAM | 1–2× `1.5B` MoE | `Reasoning S / M` (`3–4B` MoE) | `Perception Lite` + `GUI-Control` + on-demand `Gen-Image` | **`~4.5–6.5 GB` VRAM** |
| **4. Mid-Grade GPU** *(12–16 GB VRAM)* | `Core 0` VRAM, Engram RAM | Stacked `1.5B` MoE (`Coding + STEM + Prose`) | `Reasoning M / L` (`8B` MoE) | `Perception Pro` + `GUI-Control` + on-demand `Gen-Image` / `Gen-3D` | **`~9–13 GB` VRAM** |
| **5. Full GPU / Multi-GPU** *(24–32 GB+ VRAM)* | `Core 0` (`R=1..16`) + full Engrams + `<kb>` | Full `1.5B–4B` specialist suite | `Reasoning L / XL` (`16–32B` MoE) | `Perception Pro / Ultra` + resident `GUI-Control`, `Gen-Image`, `Gen-3D`, `Gen-Video` | **`~18–30+ GB` VRAM** |

---

## 2. What Our Clean-Context Red-Team Audits Killed & Fixed (Before Freezing `v1.0`!)

Before committing Phase 2 (`5B → 20B`) and asking contributors to train permanent sidecars, we ran two independent, hostile clean-context audits (**Gemini Carbon High** + **Amazon Ergo 1.0**). Both reviewers independently caught **5 ABI-breaking traps** and **killed 2 naive assumptions at the whiteboard**:

### What We Killed / Replaced at the Whiteboard
1. **Killed: "Gentle Alignment Loss" for Zero-Shot Cross-Trunk Compatibility (`Core0-500M` → `Core0-1.0B`)**
   - *Why it fails:* Aligning forward tap activations only constrains Sidecar **reads**, not Sidecar **writes** (the downstream Jacobian still rotates on rare domain directions). Strict anchoring caps `Core0-1.0B` at `500M`'s errors; gentle alignment (`cos ~0.92` = `23°` rotation) shatters `30–60%` of frozen MoE `top-k` router boundaries.
   - *Replacement:* Train future larger trunks **unconstrained** for maximum intelligence, mandate **unit-`RMSNorm(h_tap)`** on all Gen-1 sidecar reads now, and migrate Gen-1 sidecars to a newer trunk via a **thin Closed-Loop Read/Write Socket Bridge (`~6–12M` params, ~20 min calibration)**.
2. **Killed: Dense 2D/3D Patch-Grid "Perceptual Engrams" & Hash-Only Flow Generation**
   - *Why it fails:* Unlike discrete text words, a `2-pixel` shift + `3%` brightness change flips `45–70%` of visual codebook tokens → 3-patch tuple hash survival drops **below `15%`**! Plus `16,384` random gathers per image across a multi-GB `mmap` file triggers 99.9% TLB misses (`20+ ms`/img on SSD). For Flow/Diffusion generation, a `4×8d` hash carries `250×` too little spatial info and collapses into blur or copy-paste seams.
   - *Replacement:*
     - Keep `Arm F3` `O(1)` INT4 RAM Engrams strictly for **1D Zipfian streams**: text (`S3-1B`), deduplicated speech codec tokens (Mimi), and bounding-box-cropped UI widget icons.
     - For **Visual Understanding AND Image / 3D / Video Generation**, use **`RDM-Lite` (Once-Per-Prompt ANN Retrieval)**: store a `4–16 GB` library of visual/3D/material reference latents + labels in System RAM / SSD (`0 B` persistent VRAM!), run **ONE batched ANN query (`~1.5 ms`)**:
       - *Understanding:* Pull top `K = 4..8` closest known visual examples + labels into `Perception Core` + `Core 0` — unlocking swappable `0 B`-VRAM Visual Knowledge Packs (UI packs, PCB/CAD packs, lab/microscopy packs) AND **1-second zero-retrain local reference learning**!
       - *Generation:* Stage `K = 4..8` dense reference latents (`< 100 KiB` VRAM, zero lookups during denoising) that a compact `500M–1.5B` Flow/DiT sidecar **spatially cross-attends** to across all denoising steps.
3. **Bidirectional Knowledge Flow (`Core 0 + Sidecars ↔ Perception Core`, Zero Duplicated Weights):**
   - *Seeing → Thinking (+ Active Zoom):* `Perception Core` acts as the eyes (streaming Layer-2 `<lat_slot>` observations + FP32 coordinates); `Core 0 + Active Domain Sidecars` (`STEM`, `Coding`, `Prose`, etc.) supply the domain expertise and can send `<zoom(x,y,w,h)>` / targeted visual queries back to `Perception Core` whenever they need a closer look.
   - *Thinking → Generating / Acting:* `Core 0 + Active Domain Sidecars` serve directly as the prompt/concept conditioning encoder for `Perception Core` + `RDM-Lite`, passing **sidecar-enriched `Bus ABI v1` states** (kept in canonical space by the global Bus Mixer) plus an explicit `<think>` visual/geometric blueprint — so every new Domain Sidecar automatically upgrades multimodal understanding, 3D/image generation, and GUI control with **zero retraining of `Perception Core`**.

---

## 3. Five Wire-Level Upgrades Locked for Phase 2 (`5B → 20B`)

These five changes are small to implement now, cost almost nothing in compute, and guarantee `Core0 Bus ABI v1` will **never** have to break post-freeze:

1. **Keep All 64 Reserved Command Tokens Alive (`65,472..65,535`):**
   - *Catch:* Any reserved token that appears `0` times over `20B` tokens gets strictly negative softmax gradients + weight decay every step, becoming a dead anti-sink that a frozen `0.65`-clamped sidecar can never activate.
   - *Fix:* Exercise **all 64 reserved slots** (including future `<ext_00>..` slots) in `0.5%–1.5%` synthetic wrapper spans during `5B → 20B`.
2. **Bake In Layer-2 `<lat_slot>` Continuous Carriers (`5%` of Phase 2):**
   - *Catch:* Layer-0 continuous injection breaks Prelude Purity (`Gate M1a`: `+0.4079` nats); bypassing `L0, L1` leaves KV holes, poisons `S3-1B` hashing, and lets `K=256` visual slots hijack `95%` of text CAST user-turn mean-centering!
   - *Fix:* Run discrete `[<lat_bos>, <lat_slot>×K, <lat_row_sep>, <lat_eos>]` through Prelude `L0, L1` (clean Prelude KV), inject RMS-matched continuous vectors at **Layer 2**, **hard-zero `S3-1B` Engram** on `<lat_slot>`, and **exclude `<lat_slot>` from text CAST user-turn mean-centering**.
3. **Adaptive Loop Depth Up to `R = 16` with Flat Memory (`Committed Final-Loop KV`):**
   - *Hypothesis:* Even if **99%** of tokens run at `R = 1–2` and only the **1% hardest branch-point tokens** loop `R = 16` (`64` effective layers!), average compute rises by only **`+7%`** (`2.14` avg loops) while potentially unlocking a huge reasoning jump!
   - *Catch:* Unfolded `R = 16` KV balloons `5.67×` (`136 KiB/tok`), per-token halting creates missing loop-KV entries, fixed-`R=2` pretraining diverges at `R ≥ 6`, and physical taps explode if fired on every loop.
   - *Fix:*
     - **Committed Final-Loop KV (`2 + 4 + 2 = 8` fixed KV layers forever!):** Every past token commits only its *final* loop's KV — **0 extra KV bytes whether `R = 1` or `R = 16`**, 100% standard FlashAttention/PagedAttention compatible!
     - **Loop-Phase `AdaRMSNorm` (`< 0.1M` params):** Inject `(r / R, 1 / R)` into Core `RMSNorm` scales so blocks know their loop progress and exit step.
     - **Once-Per-Token Lifecycle Taps (`Bus ABI v1`):** `Tap 0` (Post-Prelude `L2`), `Tap 1` (`r = 0` Mid-Core), `Tap 2` (Final-Loop `r = R-1` Core Exit), `Tap 3` (Late Coda). Every sidecar fires **once per token** regardless of `R`!
4. **Single Global FP32 Energy-Conserving Bus Mixer:**
   - *Catch:* Independent `0.50` + `0.65` clamps per writer inflate residual RMS `1.29×` per tap → `RMSNorm` shrinks `Core 0`'s Prelude/attention-sink signal to **`36%`** (`0.773^4`) across 4 taps!
   - *Fix:* Aggregate all active writers in FP32 inside **one single global `BusRMSClamp` + trunk-RMS restoration** at each tap, and read unit-`RMSNorm_no_affine(h_tap)` inside every sidecar.
5. **Unified Single-Path `INT4 (g=64)` QAT Without Multi-Sidecar Double-Compensation:**
   - *Catch:* Training sidecar QAT against a locked `INT4` trunk causes every sidecar to independently learn `-ε_trunk(x)`; stacking `N` sidecars sums `-(N-1)ε_trunk(x)` (double/triple over-correction!) and degrades BF16 trunks. Also `H = 2,304 = 256 × 9` and `D_ff = 6,144 = 2048 × 3` are not powers of 2 for full FWHT.
   - *Fix:*
     - Train **all sidecar QAT against the clean BF16 trunk**; heal `Core 0`'s own `INT4` error **once at the source** via a `< 1.5 MiB` **`Core0-INT4-SelfHeal` micro-LoRA** loaded only when `Core 0` runs in `INT4`.
     - Freeze symmetric restricted `[-7, +7]`, `g = 64`, `FP16` scales + a deterministic PRNG channel permutation **`Π_ABI`** before `64`-pt block-Hadamard (works across Apple Metal, AMD ROCm, and NVIDIA CUDA) + **FP32 master weights during the QAT tail** + `±1e-3` MoE router jitter margin.

---

## 4. Empirical Silicon Proof Before Phase 2 (`Gate R-Loop` at `5.0B` — `~3h`, `$0`)

As soon as our live `2× R9700` Phase-1 run hits **`5.0B` tokens** (currently past `3.4B` at `27.6K tok/s`, `0` retries, `0` NaNs — ETA tomorrow morning `2027-01-02`), we run a disposable `~250M`-token A/B test (`Gate R-Loop`) comparing **`Arm 0` (fixed `R = 2`)** vs **`Arm B` (Committed Final-Loop KV + Loop-Phase `AdaRMSNorm` + stochastic `R ∈ {1, 2, 4, 8, 16}` + lifecycle taps)**:

- **Key metric:** Measure **BOTH** overall `dev_locked` PPL **AND Top-1% / Top-5% hardest (high-entropy branch-point) token PPL** on Programming, STEM, and `<c>` across `R = 1, 2, 4, 8, 12, 16` — so a major win on the 1% hard reasoning tokens isn't masked by 99% easy filler words!
- Also verify **`R = 1` self-draft acceptance** against `R = 4 / 8 / 16` and **frozen sidecar stability** across `R = 1..16`.
- Whatever loop ceiling silicon proves cleanly monotonic (`R = 8`, `12`, or `16`) gets locked into Phase 2 (`5B → 20B`).

---

## 5. Questions for Collaborator Review (`@rdamico84` & Community)

1. **Variable `R = 1..16` & Sidecar Training (`4× RTX 3090`):** With **once-per-token lifecycle taps** (`Post-Prelude`, `r=0 Mid-Core`, `Final-Loop Core Exit`, `Late Coda`), training a Coding Sidecar on `4× 3090` stays the exact same cost and speed — does running occasional randomized `R ∈ {1, 2, 4, 8}` during sidecar training look clean on your `4× 3090` rig?
2. **Portuguese (`prose-pt-228m`) + Overlapping Age/Grade Kid-Safe Conditioning:** See [PROSE_CHAT_DATASET_HUNT.md](sidecar_forge/PROSE_CHAT_DATASET_HUNT.md) (§6 & §7) — we live-verified 9 ungated permissive Brazilian Portuguese (`pt-BR`) corpora plus developer-authored overlapping age-band `<|system|>` conditioning + `core0-guard-forge` kid-safe vectors (`α = 0` stays 100% uncensored; `+α` enables family/kid mode). Any `pt-BR` children's / educational / literary sources we should add?
3. **Anything else in `Bus ABI v1` (`1–5` above)** that could bite sidecar training, `4× 3090` multi-GPU throughput, or future `Reasoning Core` / `Perception Core` plug-ins?
