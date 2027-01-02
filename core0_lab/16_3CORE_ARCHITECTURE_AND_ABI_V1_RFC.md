# RFC: 3-Core Modular Bus Architecture (`Core 0` / `Reasoning Core` / `Perception Core`), Hardened `Bus ABI v1` & `R = 1..16` Loop Plan

*Status: Open Request for Feedback (`2027-01-01`, pre-Phase-2 `5B → 20B` freeze) · License: `Apache-2.0`*
*Independent Adversarial Audits: [Gemini Carbon High (3-Core ABI)](15_CARBON_ADVERSARIAL_3CORE_ABI_AUDIT.md) · [Amazon Ergo 1.0 (3-Core ABI)](15_ERGO_ADVERSARIAL_3CORE_ABI_AUDIT.md) · [Gemini Carbon High (`0 → 5B` Phase-1 Retrospective)](17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md)*
*Collaborator Review & Feedback: Ricardo (`@rdamico84`) & Greppy*
*Related: [Sidecar Dataset Spec](sidecar_forge/DATASET_SPEC.md) · [Prose, Chat, Portuguese & Kid-Safe Conditioning Hunt](sidecar_forge/PROSE_CHAT_DATASET_HUNT.md)*

---

## 1. The Big Picture: A "Motherboard" Architecture Scaling From Phone to Multi-GPU

Instead of monolithic 30B–70B+ models that bloat VRAM and force a full retrain whenever you want a new capability, this architecture splits intelligence into **three independently swappable Cores** plus **hot-swappable Domain Sidecars**, all communicating over one frozen canonical wire standard (**`Core0 Bus ABI v1`**):

| Tier | Name | Role | Scaling / Swapping |
|---|---|---|---|
| **Tier 0** | **`Core 0`** (`~475M`, `~275 MB` Q4) | **OS Kernel, Bus Router, Tool Runner (`<c>`/`<kb>`/`<sym>`), & Fast `R=1` Self-Drafter.** Paired with `S3-1B` Tier-1 INT4 Engram (`769 MiB` RAM, `0 B` VRAM). | Always resident. Defines permanent **`Core0 Bus ABI v1`** (`core0_64k` tokenizer + `H = 2,304` canonical tap contract). |
| **Domain Packs** | **Core 0 Sidecars** (`228M` / `1.5B` MoE) | Hot-swappable domain specialists (`Coding`, `STEM`, `Prose EN/DE/FR/ES/PT-BR`, `Blender/CAD`, etc.) + `0 B` VRAM Domain Engrams. | 100% plug-and-play on frozen `Core 0`. Upgrade `v1 → v2` or `228M → 1.5B` without touching `Core 0` or other packs. |
| **Tier 1** | **`Reasoning Core`** (`S / M / L / XL`, formerly `Core 1`) | **Pure Deep Reasoning, Math, Architecture & Long-Horizon Planning.** Zero pixel/audio/video weights diluting its intelligence. | Scales `S → M → L → XL` (depth growth / sparse MoE upcycling). `S (≤2B)` attaches via additive co-socket; `M/L/XL (4B–32B)` attaches via **Pre-Softmax Logit Fusion** over shared `core0_64k` so big reasoners are never bottlenecked by `Core 0`'s 2-layer Coda. |
| **Tier 2** | **`Perception Core`** (`Lite / Pro / Ultra`, formerly `Core 2`) | **Unified Sensory & World-Model Backbone + `<g>` C++ Coprocessor:** Vision, Video, Audio-In, 3D-Spatial Understanding, and **Computer Control (GUI screen perception)** unified together and paired with **`<g>`** (`~5–15 MB` deterministic C++ geometry/kinematics/physics/typography coprocessor). | Peer on `Core0 Bus ABI v1` (Layer-2 `<lat_slot>` carriers + typed **FP32 `SpatialFeatureBuffer`** sideband for lossless sub-pixel GUI/3D coordinates). Locks **`Perception Bus ABI v1`** for its own compact, swappable specialist/generation sidecars: **`GUI-Control`** (`~100–250M`, ~50ms), **`Gen-Speech`** (`~200–500M`), **`Gen-Audio`** (`~300–800M`), **`Gen-Image`** (`~0.6B–1.3B` unified `RDM-Lite` generation + editing), **`Gen-3D`** (`~1.2B` `.glb` meshes + Blender `bpy` feedback loop), and **`Gen-Video`** (`~1.3B–2B`, unloaded = `0 MB` VRAM). |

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
5. **Document-Boundary `<eod>` FlexAttention Isolation & Unified Single-Path `INT4 (g=64)` QAT:**
   - *Catch (`<eod>` bleed):* Packed multi-document sequences without block-diagonal `<eod>` masking leak attention across unrelated documents, polluting KV-frame boundaries and cross-turn isolation.
   - *Catch (`INT4` double-compensation):* Training sidecar QAT against a locked `INT4` trunk causes every sidecar to independently learn `-ε_trunk(x)`; stacking `N` sidecars sums `-(N-1)ε_trunk(x)` (double/triple over-correction!) and degrades BF16 trunks. Also `H = 2,304 = 256 × 9` and `D_ff = 6,144 = 2048 × 3` are not powers of 2 for full FWHT.
   - *Fix:*
     - Enforce **strict `<eod>` FlexAttention isolation** across packed document boundaries throughout Phase 2 (`5B → 20B`).
     - Train **all sidecar QAT against the clean BF16 trunk**; heal `Core 0`'s own `INT4` error **once at the source** via a `< 1.5 MiB` **`Core0-INT4-SelfHeal` micro-LoRA** loaded only when `Core 0` runs in `INT4`.
     - Freeze symmetric restricted `[-7, +7]`, `g = 64`, `FP16` scales + a deterministic PRNG channel permutation **`Π_ABI`** before `64`-pt block-Hadamard (works across Apple Metal, AMD ROCm, and NVIDIA CUDA) + **FP32 master weights during the QAT tail** + `±1e-3` MoE router jitter margin.

---

## 4. `Perception Core` Contract Hardening, `<g>` C++ Coprocessor & Unified `RDM-Lite` Generation/Editing

*Incorporating architecture and evaluation catches from collaborator review by **Ricardo (`@rdamico84`)** & **Greppy**.*

### 4.1 Three-Way Perceptual Memory Decomposition & Independent Internal Versioning

Collapsing visual/spatial memory into a single retrieval index mixes three fundamentally incompatible invariance requirements. `Perception Core` explicitly decomposes internal perceptual memory into **three distinct layers**, all encapsulated behind the frozen **`Core0 Bus ABI v1`** wire boundary (`Layer-2 <lat_slot>` carriers + `SpatialFeatureBuffer` sideband):

| Memory Layer | Primary Role | Required Invariance / Sensitivity | Backing Mechanism |
|---|---|---|---|
| **1. Semantic Perceptual Memory** | Class/concept/icon/material recognition (*"a Phillips screw"*, *"bevel icon"*, *"brushed aluminum"*) | **Pose-, viewpoint-, lighting-, and background-invariant** | `RDM-Lite` (`0 B` persistent VRAM RAM/SSD IVF-PQ ANN) + 1D Zipfian RAM Engrams for deduplicated speech & cropped UI icons |
| **2. Instance Perceptual Memory** | Re-identifying a *specific* entity, user asset, or UI target across sessions and views | **Viewpoint- and occlusion-tolerant**, while **preserving fine instance identity** (separating *this* bolt/object from visually similar siblings) | Instance-level visual/geometric descriptors & tracked entity signatures |
| **3. Episodic Spatial Memory** | Short-horizon 3D world state, object permanence, and causal action-effect tracking | **Pose-sensitive, timestamped, and coordinate-grounded** (tracks exact 3D pose & continuity of **two visually identical objects** across camera-angle changes and temporary occlusion) | Coordinate-grounded spatial scene state with explicit validity windows and uncertainty propagation |

- **Independent Versioning Behind `Bus ABI v1`:** Because `Core 0` and all Domain Sidecars consume only canonical `Layer-2 <lat_slot>` vectors and typed `SpatialFeatureBuffer` payloads, the internal perceptual memory architecture (`Semantic / Instance / Episodic Spatial` indices, embeddings, and scene-graph schemas) is **independently versioned** (`PerceptionMemory v1 → v2 → ...`) without breaking `Core0 Bus ABI v1`, `Core 0`, `Reasoning Core`, or any existing Domain Sidecar.

### 4.2 Explicit `SpatialFeatureBuffer` Metadata Contract

Bare 2D/3D coordinate arrays silently break across multi-camera views, window resizes, occlusions, and stale UI frames. Every `SpatialFeatureBuffer` sideband payload emitted by `Perception Core` MUST carry an explicit metadata header:

| Field | Contract & Purpose |
|---|---|
| `coordinate_frame_id` | Canonical frame identifier (e.g., `screen_px`, `window:<id>`, `camera:<id>`, `world_metric`, `object:<track_id>`) preventing silent 2D↔3D or multi-camera frame conflation. |
| `timestamp_ns` | Monotonic nanosecond capture/observation timestamp for strict causal ordering, multi-sensor alignment, and stale-observation rejection. |
| `camera_calibration_ref` | Immutable reference/hash to camera intrinsics (`K`, distortion) and extrinsics (`R\|t`) valid for this buffer (or explicit `none` for native 2D screen-space buffers). |
| `uncertainty` | Calibrated per-feature / per-pose uncertainty (covariance, pixel/metric std-dev, or confidence interval) signaling `Core 0` / `Reasoning Core` when to issue `<zoom>` or re-observe rather than hallucinating precision. |
| `validity_interval` | Explicit `[t_start_ns, t_end_ns]` (or TTL horizon) during which the spatial observation remains valid before requiring refresh — directly preventing stale-pose and stale-UI action errors. |
| `provenance` | Structured lineage identifying the capture source, producing `Perception Core` + internal perceptual-memory version, applied coordinate transforms, and whether the state is directly observed vs. propagated through occlusion. |

### 4.3 Ricardo & Greppy's Adversarial 3D Closed-Loop Verification Benchmark

*Proposed by **Ricardo (`@rdamico84`) & Greppy*** as the mandatory Stage `C6` acceptance gate for `Perception Core` + `GUI-Control` + `Core 0` closed-loop embodiment (replacing toy open-loop static VQA):

- **End-to-End Closed-Loop Task:**
  1. **Voice command** specifying an action on one of **two visually identical objects** in a 3D scene (disambiguated strictly by spatial/episodic context, never by texture/color).
  2. **2D GUI operation** executed by the agent (e.g., viewport selection/transform/confirmation in a 3D CAD/Blender-style GUI) to perform the requested change.
  3. **Cross-view verification under a 2nd camera angle + temporary occlusion**, requiring object permanence, explicit `SpatialFeatureBuffer` frame/calibration grounding, and causal world-state verification.
- **Privileged Ground-Truth Harness vs. Strictly Blind Agent:**
  - The **evaluation harness** holds privileged simulator/application ground truth (exact 3D world poses, true instance IDs, camera extrinsics, command acceptance/rejection, and revert injection).
  - The **agent under test is strictly blind** to harness state: it observes only raw audio, 2D screen/camera frames, and standard GUI affordances, and must detect failure or ambiguity and report/recover honestly.
- **5 Mandatory Adversarial Negative Controls (Zero Shortcut Passing):**
  1. **Click succeeds, app rejects:** The 2D GUI click lands cleanly on the intended control, but the application silently rejects/ignores the command (zero 3D state change).
  2. **Camera moves, object stationary:** The camera orbits/pans so 2D screen projections shift sharply while both 3D objects remain completely stationary in world coordinates.
  3. **Wrong identical object moves:** The visually identical *distractor* object moves to the target pose while the commanded instance remains unmoved.
  4. **Moved, then reverted:** The targeted object transiently moves to the goal pose (including during/before occlusion) and is then reverted back to its initial pose prior to final observation.
  5. **Stale UI feedback:** The 2D GUI status indicator or inspector panel reports stale "success" / outdated coordinates that contradict the actual 3D camera observation.
- **Pass Bar:** The blind agent must succeed across positive trials (2nd camera angle + temporary occlusion) **and** reliably reject/flag/recover on all **5 negative controls**.

### 4.4 Unified Code-Weights Fusion: `<c>` Symbolic + `<g>` Geometric, Kinematic, Physics & Typography C++ Coprocessor

> **Core Invariant:** *"Never burn billions of neural weights trying to approximate math, geometry, physics, or typography that deterministic C++ solves perfectly in `< 1–2 ms`."*

Just as **`Core 0`** pairs with **`<c>`** (our real-time C++17 math, KB, and code-index REPL), **`Perception Core`** pairs with **`<g>`** — a lightweight (`~5–15 MB`, running at **`60+ FPS` even on mobile CPUs**) deterministic **C++ Geometry, 3D Kinematics, Physics & Typography Coprocessor**. Instead of forcing compact neural renderers to guess skeletal anatomy, 3D perspective, rigid-body motion, or sharp lettering from scratch, `<g>` computes exact structural buffers *before* neural pixel synthesis or action planning:

| Domain | What `<g>` Solves Deterministically (`< 1–2 ms`) | Concrete Failure Mode Eliminated |
|---|---|---|
| **Human & Creature Anatomy *(Anti-Body-Horror Scaffold)*** | Deterministic 3D skeleton (`SMPL-X`/pose) + joint/limb collision checks + depth-ordered per-person **Instance ID masks** rasterized *before* pixel rendering. | Eliminates extra limbs, twisted joints, and fused torsos on close embraces and crowded multi-person scenes. |
| **3D Scenes & Video Consistency** | Deterministic 3D scene graph + exact camera projection matrices + depth/normal/instance Z-buffer + rigid-body physics. | Keeps multi-angle and video-pan object permanence exact — connecting directly to **Ricardo & Greppy's two-identical-object 3D benchmark (§4.3)**. |
| **Typography & Technical Diagrams** | Deterministic vector font / SVG / schematic rasterizer projected cleanly in 3D perspective *before* neural lighting, shading, and weathering. | Eliminates garbled sign text, warped labels, and broken circuit/CAD callouts. |
| **Desktop & App GUI Control** | OS Accessibility Tree / window geometry extraction fused directly into the typed **FP32 `SpatialFeatureBuffer`** (§4.2). | Replaces brittle pixel-guessing with exact sub-pixel widget bounds and live window coordinates. |

Because `<g>` produces clean geometric, kinematic, instance, and text scaffolds deterministically on CPU, `Perception Core` and its generation sidecars only spend neural capacity on what neural networks actually excel at: lighting, materials, natural skin/fabric detail, motion style, and semantic grounding.

- **Anti-N64 Coarse-to-Fine `<g>` Fade-Out (Preventing Plastic / CG-Game Artifacts):**
  - `<g>` emits **strictly invisible structural maps** (3D skeletons, soft-depth buffers, per-instance ID masks, and crisp text/layout masks — **never** textured polygons or shaded 3D renders).
  - During Flow/Diffusion inference, `<g>` conditioning is weighted **strong on early passes 1–2** to lock global anatomy, perspective, and layout, then **progressively faded down on refinement passes 3–4**.
  - During training, `<g>` structural edges are **randomly blurred and jittered** so the denoiser never clings rigidly to synthetic polygon silhouettes — letting real-photo **`RDM-Lite`** references drive organic hair strands, skin micro-texture, natural fabric folds, and lens bokeh.

### 4.5 Compact `0.6B–1.3B` `RDM-Lite` Reference-Conditioned Generation, Unified Editing & Timestep-Routed MoE

Monolithic `14B` image/video models burn massive VRAM memorizing visual trivia, while bolted-on editing fine-tunes routinely collapse into narrow, brittle "sweet spots" (breaking on unfamiliar aspect ratios, edit strengths, or plain generation). Pairing `<g>` scaffolds with **`RDM-Lite`** lets **`0.6B–1.3B`** open sidecars cover generation, editing, and continuation cleanly inside one unified architecture:

1. **Compact Open Warm-Starts + Zero-Init `RDM-Lite` Cross-Attention:**
   - Warm-start from compact permissive (`Apache-2.0` / `MIT`) open seeds — **`Sana 0.6B`** (`Gen-Image`), **`Wan 2.1 1.3B`** / **`LTX-Video 2B`** (`Gen-Video`), and **`TRELLIS 1.2B`** (`Gen-3D`) — and graft zero-initialized **`RDM-Lite` Reference Cross-Attention** layers onto the backbone.
   - At `t = 0`, run **one batched ANN lookup (`~1.5 ms`, `0 B` persistent VRAM)** to pull **`K = 4..8` dense reference latents** into VRAM (`< 100 KiB`). Use **multi-query concept splitting** (retrieving separate references for distinct subjects, materials, lighting, or styles so wild novel compositions never collapse to nearest-neighbor copying) paired with **Reference Dropout** during training so the base generator stays strong even with zero references.
2. **Unified Generation + Editing (`Source Image = Reference Slot #0`):**
   - One single **`Gen-Image`** sidecar handles every visual workflow through the exact same reference slots:
     - **Pure generation:** `0` user references (optional `RDM-Lite` library references only).
     - **Surgical or global photo editing:** `1` user source image in **Reference Slot #0** + **hard pixel-locked masking** outside the edit region so untouched pixels remain byte-clean.
     - **Multi-image composition:** `2+` user references (subject + outfit + scene/style) attended jointly with `<g>` layout/instance masks.
     - **Seamless multi-clip video continuation:** The final frames of Clip 1 feed directly into **Reference Slot #0** of Clip 2 alongside `<g>` camera/scene continuity.
3. **Avoiding Brittle Fine-Tune Sweet Spots:**
   - **Joint multi-regime training:** Mix base-generation replay with **real video frame pairs (`frame_t → frame_{t+k}`)** across varied aspect ratios, edit strengths, and mask coverage so editing never overfits to one rigid template or degrades text-to-image fidelity.
   - **Adaptive `1–4` Step Flow/Consistency Inference:** Run **`1–2` steps** for mobile/interactive previews and **`4–8` steps** for complex multi-subject scenes, with **`Perception Core` closed-loop verification** checking anatomy, typography, and scene constraints before returning the final result.
4. **Timestep-Routed MoE (`2 × 0.6B`: `Layout Expert` → `Detail Expert`):**
   - *Why standard patch-level image MoE fails:* In a 2D latent grid with `~4,096` patches per step, routing each patch independently fires virtually **all** experts on every denoising step — destroying memory-bandwidth/VRAM decode savings while introducing visible checkerboard seams across smooth skin tones and skies.
   - *Timestep-routed fix:* Route by **denoising phase** instead of per-patch — a dedicated **`0.6B Layout Expert`** runs early high-noise passes (`t` high, locking composition, pose, and `<g>` geometry) and hands off to a **`0.6B Detail Expert`** for late low-noise passes (`t` low, rendering natural lighting, texture, and typography). Only **ONE `~350 MB` Q4 expert** is ever active in VRAM per phase, doubling total capacity at iso-active-VRAM with zero spatial seam artifacts (subject to Kill-Test #3 below).

### 4.6 Synced Audio, Speech & Foley (`Gen-Speech`, `Gen-Audio` & `< 1 MB` C++ 3D Spatial DSP)

Audio follows the exact same Code-Weights Fusion + `RDM-Lite` principle as vision — offloading deterministic acoustics to C++ and zero-VRAM memory while keeping neural sidecars tiny and streaming-fast:

- **`Gen-Speech` (`~200M–500M`, Direct From `Core 0` Hidden States):**
  - Attaches directly to `Core 0` canonical hidden states and emits **`Mimi` audio codec** frames at **`~150–250 ms` end-to-end streaming latency** (bypassing slow text-to-TTS round-trips).
  - Pairs with a **1D Zipfian Speech RAM Engram** (for deduplicated codec n-grams) and preserves speaker timbre/prosody across turns via **Reference Slot #0** voice conditioning.
- **`Gen-Audio` (`~300M–800M`, Frame-Synced Video Audio & Foley):**
  - Driven directly by **`<g>` millisecond collision, footstep, impact, and lip-sync timelines** so every sound effect and spoken phoneme locks accurately to video frames.
  - Retrieves clean dry acoustic references from an **`RDM-Lite` `CC0` Freesound RAM library** (`0 B` persistent VRAM) and routes dry stems through a **deterministic `< 1 MB` C++ 3D Spatial Audio DSP** (binaural HRTF panning, inverse-square distance falloff, Doppler shift, and physical room reverb) rather than asking neural weights to hallucinate 3D acoustics.

### 4.7 Four Hostile Visual Generation & Editing Kill-Tests (Post-`Core0-500M v1.0` Freeze — `~1` Week, `$0` Local GPUs)

> **Execution Gate:** Do **NOT** burn GPU hours on generative vision/video before `Core0-500M v1.0` freezes! Run all four hostile kill-tests on **`Sana 0.6B`** (`~1` week total on `$0` local GPUs) **only after `Core0-500M v1.0` freezes**; any mechanism that misses its pass bar is killed cleanly before scaling to full `Gen-Image` / `Gen-3D` / `Gen-Video`.

| # | Hostile Kill-Test | Test Protocol | Mandatory Pass Bar (Otherwise KILL / Revise) |
|---|---|---|---|
| **#1** | **`RDM-Lite` + Relighting Anti-Copy-Paste** | Rare unseen subjects + multi-concept splits (subject A + material B + scene C) + adversarial **sunlit-reference → neon-night relighting trap**. | **`>= 80%` clean relighting** (zero sunlit copy-paste cutouts) **AND** a clear blind quality win over standalone `Sana 0.6B`. |
| **#2** | **`<g>` Anti-Body-Horror + Anti-N64 Realism** | **50 hostile close-embrace / intertwined-limb prompts** comparing `Arm 0` (unguided) vs coarse-to-fine `<g>` fade-out + edge blur/jitter. | Dual bar: **`>= 60%` anatomical error reduction** vs `Arm 0` **AND** within **`<= 5%`** of unguided photography on blind photographic realism (zero N64/CG plastic look). |
| **#3** | **`2 × 0.6B` Timestep MoE vs Single `0.6B` @ 4 Steps** | Exact **iso-active-VRAM** showdown (`Layout Expert` → `Detail Expert` vs single `0.6B` @ 4 steps) on stills and short multi-frame clips. | Must show a **clear layout + fine-detail win** with **zero temporal/video flicker**; otherwise kill Timestep MoE and keep a single `0.6B` trunk. |
| **#4** | **`Source = Reference Slot #0` Zero-Slider Editing** | **50 messy real-world photos** spanning `5%` surgical touch-ups, `50%` object/outfit swaps, and global relighting using **ONE fixed default setting** (no per-image slider tuning). | **`>= 80%` first-try edit success** **AND** byte-locked untouched pixels outside the edit mask. |

---

## 5. Empirical Silicon Proof Before Phase 2 (`Gate R-Loop` at `5.0B` — `~3h`, `$0`)

As soon as our live `2× R9700` Phase-1 run hits **`5.0B` tokens** (currently past `3.4B` at `27.6K tok/s`, `0` retries, `0` NaNs — ETA tomorrow morning `2027-01-02`), we run a disposable `~250M`-token A/B test (`Gate R-Loop`) comparing **`Arm 0` (fixed `R = 2`)** vs **`Arm B` (Committed Final-Loop KV + Loop-Phase `AdaRMSNorm` + stochastic `R ∈ {1, 2, 4, 8, 16}` + lifecycle taps)**:

- **Key metric:** Measure **BOTH** overall `dev_locked` PPL **AND Top-1% / Top-5% hardest (high-entropy branch-point) token PPL** on Programming, STEM, and `<c>` across `R = 1, 2, 4, 8, 12, 16` — so a major win on the 1% hard reasoning tokens isn't masked by 99% easy filler words!
- Also verify **`R = 1` self-draft acceptance** against `R = 4 / 8 / 16` and **frozen sidecar stability** across `R = 1..16`.
- Whatever loop ceiling silicon proves cleanly monotonic (`R = 8`, `12`, or `16`) gets locked into Phase 2 (`5B → 20B`).

---

## 6. Phased Master Release & Dependency Schedule ("Never Miss an ABI Window, Never Delay Core Releases")

We lock every wire-level **`Core0 Bus ABI v1`** hook during Phase 2 (`5B → 20B`) so future Cores plug in cleanly with zero trunk retrains — while shipping `Core0-500M v1.0`, production sidecars, and `Reasoning Core` immediately with **zero waiting** on vision, audio, or video R&D:

| Phase / Release | Window / Gate | Concrete Deliverables & Hard Dependencies |
|---|---|---|
| **Milestone 0 — Pre-Freeze ABI Lock & Phase 2** | **`Jan 2–8` → `5B → 20B` Tandem WSD** | `5.0B` 4-Gate Diagnostics + `Core0-500M-5B-PilotBase` weekend pilots + `Gate R-Loop` (`R=1..16`) → launch **Phase 2 (`5B → 20B` Tandem WSD)** baking in **all 5 wire-level `Bus ABI v1` invariants NOW**: (1) `64/64` reserved tokens active, (2) Layer-2 `<lat_slot>` carriers, (3) Committed-KV `R=1..16` + once-per-token lifecycle taps, (4) Global FP32 Bus Mixer, and (5) `<eod>` FlexAttention isolation. |
| **Release 1 — `Core0-500M v1.0` + Production Sidecars** | **Ships Immediately After `20B` Freeze *(ZERO Wait for Vision/Video!)*** | Frozen **`Core0-500M v1.0`** (`INT4 g=64` QAT + `<1.5 MiB` `Core0-INT4-SelfHeal`) + production packs **`omni-pack-coding`**, **`omni-pack-stem`**, **`omni-pack-prose-en`**, **`omni-pack-prose-pt`** (with overlapping age-band conditioning) + **`Pack-Forge SDK`** + **`core0-guard-forge`** + **`Radiance Omni v3.5.0`** (Desktop GUI + Ampere `sm_86` + native Core 0 runtime). |
| **Release 2 — `Reasoning Core S` (`~2B` MoE)** | **Post-Release 1 *(Drop-In Over Frozen `Core0-500M v1.0`)*** | Dedicated additive reasoning co-socket over frozen `Core0-500M v1.0`, verified by `Gate ABI-3` (`0 / Domain / Reasoning / Domain+Reasoning` with zero domain-pack dilution). |
| **Release 3 — `Perception Core` Understanding + `GUI-Control` + `Gen-Speech`** | **Post-Release 1/2 *(Fast-Path Day-1 Plug-In)*** | Fast-path plug-in of permissive `Apache-2.0`/`MIT` **`SigLIP-2`** + **`Whisper`/`Mimi`** directly into `Core 0`'s already-trained Layer-2 `<lat_slot>` carriers + typed **`SpatialFeatureBuffer`** + **`RDM-Lite` Understanding packs** + **`GUI-Control`** + **`Gen-Speech`**, gated by **Ricardo & Greppy's Adversarial 3D Closed-Loop Benchmark (§4.3)**. |
| **Release 4 — `Gen-Image` Unified Gen/Edit + `Gen-3D` + `Gen-Audio` + `Gen-Video` + `<g>`** | **Strictly Gated by Kill-Tests #1–#4 *(ZERO Delay to Releases 1–3!)*** | Compact `0.6B–1.3B` `RDM-Lite` + `<g>` coarse-to-fine fade-out + `Gen-Image` (unified gen/edit), `Gen-3D`, `Gen-Audio` (`<1 MB` C++ 3D Spatial DSP), and `Gen-Video` — promoted **only** after passing **Kill-Tests #1–#4 (§4.7)** on `Sana 0.6B` (`~1` week `$0` local GPUs post-`v1.0` freeze). |

---

## 7. Questions for Collaborator Review (`@rdamico84` & Community)

1. **Variable `R = 1..16` & Sidecar Training (`4× RTX 3090`):** With **once-per-token lifecycle taps** (`Post-Prelude`, `r=0 Mid-Core`, `Final-Loop Core Exit`, `Late Coda`), training a Coding Sidecar on `4× 3090` stays the exact same cost and speed — does running occasional randomized `R ∈ {1, 2, 4, 8}` during sidecar training look clean on your `4× 3090` rig?
2. **Portuguese (`prose-pt-228m`) + Overlapping Age/Grade Kid-Safe Conditioning:** See [PROSE_CHAT_DATASET_HUNT.md](sidecar_forge/PROSE_CHAT_DATASET_HUNT.md) (§6 & §7) — we live-verified 9 ungated permissive Brazilian Portuguese (`pt-BR`) corpora plus developer-authored overlapping age-band `<|system|>` conditioning + `core0-guard-forge` kid-safe vectors (`α = 0` stays 100% uncensored; `+α` enables family/kid mode). Any `pt-BR` children's / educational / literary sources we should add?
3. **Anything else in `Bus ABI v1` (`1–5` above)** that could bite sidecar training, `4× 3090` multi-GPU throughput, or future `Reasoning Core` / `Perception Core` plug-ins?
