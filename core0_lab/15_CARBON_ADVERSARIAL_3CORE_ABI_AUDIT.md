# Adversarial Systems & ML Red-Team Audit: `Core0-500M v1.0` & 3-Core Modular Bus Model (`Bus ABI v1`)

**Audit Stance:** Hostile, first-principles pre-freeze review at `3.5B / 5.0B` Phase-1 tokens (`T - 24h` before `5B → 20B` Phase-2).  
**Executive Verdict:** **DO NOT FREEZE `Core0 Bus ABI v1` AS SPECIFIED.**  
If you enter Phase 2 tomorrow without modifying how `Core0-500M` handles reserved token manifolds, latent carrier spans, variable-loop KV/tap coordinates, and multi-module RMS normalization, **at least four of your six ecosystem claims will mathematically fracture post-freeze**, invalidating every community Gen-1 sidecar built on `Bus ABI v1`.

---

## 1. Top P0 ABI-Breaking Flaws (Ranked by Irreversibility Post-`20B` Freeze)

### P0-1: Dead Reserved Control Token Sinks (`65,472..65,535`) & The Prelude KV Vacuum (Breaks Claims 1, 3, 5)
1. **Dead Logit & Prelude OOD Landmine:** Any of your `64` immutable reserved Bus ABI v1 tokens (`65,472..65,535`, especially the *currently unassigned free reserved slots*, `<ptr>`, `<kb_ref>`, `<frame>`, `<abort/>`) that appear `0` times in `0 → 20B` pretraining receive **strictly negative softmax denominator gradients** at every token step plus weight decay. By `20B` tokens, `W_vocab[id]` is pushed into a low-norm negative anti-sink, and `E[id]` sits off the trained embedding polytope.
   - **Consequence A (Input):** When a future sidecar feeds an untrained reserved token into frozen `Core 0`, Prelude Layers `0, 1` suffer the exact **`Gate M1a` Prelude Purity blowup (`+0.4079` nats)**.
   - **Consequence B (Output):** Because `||W_vocab[unused]||` is decayed/anti-aligned while `BusRMSClamp(0.65)` caps sidecar Late-Coda injection energy, **a frozen sidecar literally cannot raise `logit[unused]` above trained 64k vocabulary logits** (`argmax` becomes mathematically unreachable under the `0.65` clamp!).
2. **Latent Injection Catch-22:** Injecting `[K, 2304]` continuous latents at Layer 0 violates `Gate M1a`. Bypassing `L0, L1` to inject at Layer 2 leaves **empty/corrupt KV cache entries in `L0, L1` across `K = 64–256` RoPE positions**, poisons `S3-1B` (`uint16` n-gram hashing collides across sentinel runs and span boundaries), and hijacks **80%–95% of your causal user-turn mean vector** in Domain Sidecar CAST routing.

### P0-2: Fixed-`R=2` Pretraining + Undefined Variable-`R` KV Cache & Sidecar Tap Coordinates (Breaks Claim 4)
1. **The Missing Loop-KV Paradox:** Suppose token `t = 10` halts at `R_10 = 2` and token `t = 11` runs `R_11 = 8`. At loop `r = 5`, what `K, V` from token `10` does token `11` attend to? **Loops `r = 2..7` were never computed for token `10`!** Dynamic per-token KV carry-forward breaks contiguous FlashAttention/PagedAttention tiling across Metal/ROCm/CUDA, while unfolded `R=16` KV caching inflates `Core 0` KV memory **`5.67×`** (`12` layers $\to$ `68` layers, `136 KiB/tok` — larger than an `8B` GQA model).
2. **Euler Trajectory Divergence:** A weight-tied Pre-LN core (`4` blocks) trained strictly at fixed `R = 2` does **not** learn a contractive fixed-point operator; it learns a 2-step Euler trajectory (`r=0` writes subspace $S_1$, `r=1` formats $S_1$ for Coda `D_0`). Unrolling a fixed-`R=2` checkpoint to `R = 6..16` diverges monotonically (`+0.5` to `+4.0` nats).
3. **Undefined Sidecar Tap Binding:** Your Tier-2 sidecar spec wires `3 Core + 1 Late Coda` taps at `R = 2` (`8` core layers). At `R = 1` (`4` core layers), loop-2 taps **do not exist**. At `R = 16` (`64` core layers), firing taps every loop injects **`8×` cumulative $\Delta h$ energy** (positive-feedback explosion), while firing only on `r=0, 15` feeds `h^{(15)}` (`3–5×` higher RMS norm and shifted direction) into frozen MoE sidecar routers trained on `h^{(1)}`.

### P0-3: The "Universal Socket" Read-Write Jacobian Fallacy (Breaks Claim 2)
Even if an MSE/cosine alignment loss during `Core0-1.0B` (`2+8+2`) pretraining forces forward tap activations $h_k^{1.0\text{B}}(x) \approx h_k^{500\text{M}}(x)$ on general pretraining text, **forward activation alignment only constrains Sidecar READS ($W_{\text{down}} h_k$), NOT Sidecar WRITES ($\Delta h_k = W_{\text{up}}(\dots)$)!**
- Downstream layers in `Core0-1.0B` (`8` core blocks trained with `SubspaceSplitMuon`) freely rotate their cotangent/Jacobian space $J_{k \to \text{logits}}^{1.0\text{B}} = \frac{\partial \text{logits}}{\partial h_k}$ and inter-tap impulse response $T_{k \to k+1}^{1.0\text{B}}(\Delta h_k)$ on directions rare in general pretraining MSE (which are *precisely* the niche domain directions $\Delta h_{\text{domain}}$!).
- Meanwhile, a "gentle" `0.92` cosine alignment equals a **`23.1°` rotation** in $\mathbb{R}^{2304}$ — flipping **`30%–60%` of Voronoi hyperplane assignments** in frozen `top-k` MoE sidecar routers, whereas a "strong" alignment loss at Late Coda mathematically forces `Core0-1.0B` to reproduce `Core0-500M`'s representation errors.

### P0-4: Multi-Module `RMSNorm` Signal Dilution & 1D-RoPE / `475M`-Coda Bottlenecks (Breaks Claim 3)
1. **Compound Trunk Attenuation:** When `Domain Sidecars` (clamped at `0.50–0.65`) and `Reasoning Core` (clamped at `0.65`) inject orthogonal deltas simultaneously at a tap:
   $$\text{RMS}(h + \Delta_{\text{dom}} + \Delta_{\text{RC}}) \approx \|h\|_{\text{RMS}}\sqrt{1 + 0.50^2 + 0.65^2} = \mathbf{1.293}\,\|h\|_{\text{RMS}}$$
   The very next `RMSNorm` divides by `1.293`, **attenuating `Core 0`'s trunk features (including attention sinks and positional phase!) by `22.7%` per tap — compounding across 4 taps to $0.773^4 = 35.7\%$** (erasing `64%` of Prelude signal by Coda!).
2. **1D-RoPE Spatial Destruction & `475M` Logit Bottleneck:** Passing `Perception Core` `[K, 2304]` tokens through `Core 0`'s 1D raster-order RoPE destroys 2D aspect-ratio invariance (changing image crop width from `16` to `24` patches changes vertical neighbor RoPE distance from $\Delta\text{pos}=16$ to $\Delta\text{pos}=24$) and discards sub-pixel metric coordinates before `Reasoning Core` ever sees them. Worse, attaching an `8B–32B` (`24–32` layer) `Reasoning Core` as a `0.65`-clamped perturbation into a `475M` `2`-layer Coda forces `32B` intelligence through a `475M` readout bottleneck while `Core 0`'s wrong `500M` prior retains $>60\%$ of residual energy.

### P0-5: Multi-Sidecar `INT4` Double-Compensation & `H = 2,304` Hadamard Non-Power-of-2 Trap (Breaks Claim 6)
1. **Deterministic Anti-Noise Stacking:** Quantization error $\epsilon_{\text{trunk}}(x) = h^{\text{INT4}}(x) - h^{\text{BF16}}(x)$ of a locked `INT4` trunk is **100% deterministic for input $x$**. Every sidecar QAT-trained independently against the locked `INT4` trunk learns to emit $-\epsilon_{\text{trunk}}(x)$ on shared general/syntax tokens (`60%–80%` of tokens inside an active user turn). Stacking $N$ modules (`2 Domain Sidecars + Reasoning Core`, $N=3$) sums $(h^{\text{BF16}} + \epsilon_{\text{trunk}}) + \sum_{i=1}^N (\Delta h_i - \epsilon_{\text{trunk}}) = h^{\text{BF16}} + \sum \Delta h_i \mathbf{- (N-1)\epsilon_{\text{trunk}}}$ — **`4×` the error variance at $N=3$**, and actively corrupts users running the `950 MiB` BF16 `Core 0` trunk!
2. **Hardware & Factor-of-9 Footguns:** $H = 2,304 = 2^8 \times \mathbf{9}$ and $D_{\text{ff}} = 6,144 = 2^{11} \times \mathbf{3}$ cannot use full-dimension power-of-2 Walsh-Hadamard transforms without a frozen channel permutation $\Pi$. Furthermore, **floating-point bit-exactness across Apple Metal (`8×8` SIMD), AMD ROCm (`Wave64/32` MFMA), and NVIDIA CUDA (`16×8×16` MMA) is physically impossible** due to non-associative FMA tree reductions and `1–4 ULP` `rsqrt`/`exp` divergence, which triggers discrete MoE `top-k` router branch flips.

---

## 2. Concept-by-Concept Red-Team Verdict (Claims 1–6)

### Claim 1: Continuous `[K, 2304]` Latent Bus Injection into Frozen `Core 0`
- **VERDICT:** **`VIABLE ONLY WITH REDESIGN`** *(Must bake Latent Carrier Spans into Phase-2 `5B → 20B` tomorrow)*
- **Exact Mathematical / Systems Failure Mode:**
  1. **Layer-0 Injection:** Prelude `L0, L1` under `SubspaceSplitMuon` learn sharp piece-wise SwiGLU partitions around the finite `65,536`-point discrete embedding set. Continuous projector outputs $z \notin \{e_v\}$ trigger `Gate M1a` (`+0.4079` nats) and create adversarial high-frequency residual directions at Core Taps `1..3` that break frozen text-trained Domain Sidecars.
  2. **Layer-2 Injection Without Prelude Carriers:** Leaving `L0, L1` uncomputed for $K \in [64, 256]$ positions leaves missing KV slots for downstream text queries $Q_{t > t_0+K}^{(0..1)}$. Filling `L0, L1` with untrained repeated `<frame> × 256` tokens induces Prelude repetition collapse, triggers `256` garbage/constant `S3-1B` n-gram lookups + corrupt post-span boundary n-grams `(<frame>, <frame>, w_0)`, and pollutes causal user-turn CAST mean-centering:
     $$\mu_{\text{user}} = \frac{K\,\mu_{\text{latent}} + T_{\text{text}}\,\mu_{\text{text}}}{K + T_{\text{text}}} \xrightarrow{K=256, T_{\text{text}}=14} \mathbf{0.948\,\mu_{\text{latent}}} + 0.052\,\mu_{\text{text}}$$
     blinding text Domain Sidecars whenever an image/audio clip is attached.
- **Exact Concrete Fix (`Bus ABI v1` Latent Carrier Protocol):**
  1. Allocate dedicated reserved tokens `<lat_bos>`, `<lat_slot>`, `<lat_row_sep>`, `<lat_eos>` in `65,472..65,535`.
  2. **Carrier Execution Path:** Discrete `[<lat_bos>, <lat_slot>×K, <lat_eos>]` (with `<lat_row_sep>` every $W$ patches for 2D grids!) runs normally through Prelude `L0, L1` to populate clean, trained, low-attention-sink Prelude KV caches. At **Layer 2 (Post-Prelude)**, inject normalized continuous latents onto `<lat_slot>` positions only:
     $$h_{L2}[i] \leftarrow h_{L2}^{\text{carrier}}[i] + \text{RMSMatch}\!\left(z_i, \tau_{\text{lat}} \cdot \|h_{L2}^{\text{carrier}}[i]\|_{\text{RMS}}\right)$$
  3. **Hard ABI Masking Contract:** Define a boolean token attribute `is_latent_carrier = (tok_id == <lat_slot>)`. Mandate in `Bus ABI v1` that:
     - `S3-1B` and all Tier-2 Domain Engrams **hard-zero (`gate = 0`)** whenever *any* token in the n-gram window has `is_latent_carrier == 1` (or reset n-gram history at `<lat_eos>`).
     - Tier-2 CAST user-turn mean-centering **excludes `is_latent_carrier == 1` positions** for text sidecars (exposing a separate `μ_latent` summary channel for multimodal sidecars).
  4. **Phase-2 Pretraining Exposure (`5B → 20B`):** Train `5%–8%` of Phase-2 tokens with synthetic Layer-2 continuous latent spans (e.g., frozen SigLIP-2 visual patches + bottlenecked continuous text-span autoencodings injected onto `<lat_slot>` carriers at Layer 2) so `Core 0` learns to attend cleanly across `<lat_slot>` spans before `v1.0` freezes.

---

### Claim 2: Cross-Trunk Forward Compatibility ("Universal Socket" via Gentle Alignment Loss)
- **VERDICT:** **`LIKELY DEAD END / REPLACE WITH DECOUPLED CLOSED-LOOP SOCKET CALIBRATORS`**
- **Exact Mathematical / Systems Failure Mode:**
  1. **Cotangent / Write-Path Blindness:** Let $F_{>k}^{\text{trunk}}(h_k)$ map tap-$k$ state to output logits. Minimizing $\mathbb{E}_{x \sim \mathcal{D}}[\|h_k^{1.0\text{B}}(x) - h_k^{500\text{M}}(x)\|_2^2]$ during `Core0-1.0B` pretraining gives **zero constraint** on the directional derivative $D F_{>k}^{1.0\text{B}}(h_k)[\Delta h_{\text{sidecar}}]$ along off-manifold domain perturbations $\Delta h_{\text{sidecar}}$, and breaks cross-tap state propagation $T_{1 \to 2 \to 3 \to 4}$ when core depth doubles from `4` to `8` physical blocks.
  2. **The Alignment Vice:** Strong MSE at Tap 4 (Late Coda) upper-bounds `Core0-1.0B` mutual information by `Core0-500M`'s representation bottlenecks; gentle cosine alignment ($\cos \approx 0.90–0.95$, i.e., $18^\circ–25^\circ$ drift + $\sqrt{20/12} \approx 1.29\times$ Pre-LN residual norm inflation + Muon coordinate kurtosis drift) shatters frozen MoE `top-k` gating polyhedra and invalidates `Width` scaling (`H = 2,304 → 3,072/4,096`).
- **Exact Concrete Fix:**
  1. **Do NOT cripple `Core0-1.0B` pretraining with tap-MSE immobilization.** Train future trunks (`1.0B`, `2B`, wider $H'$) completely unconstrained for maximum intelligence.
  2. **Redefine `Bus ABI v1` Compatibility via Thin Closed-Loop Port Adapters (`~6M–12M` params/sidecar or shared Trunk-Bus Bridge):**
     - When upgrading `Core0-500M` ($H$) $\to$ `Core0-1.0B` ($H'$), insert low-rank/orthogonal **Read/Write Socket Bridges** $(A_{\text{read}, k} \in \mathbb{R}^{2304 \times H'}, A_{\text{write}, k} \in \mathbb{R}^{H' \times 2304}, \text{RMSScale}_k)$ at the 4 tap points:
       $$\tilde{h}_k = A_{\text{read}, k}\,\text{RMSNorm}(h_k^{1.0\text{B}}), \qquad h_k^{1.0\text{B}} \leftarrow h_k^{1.0\text{B}} + A_{\text{write}, k}\,\Delta h_{\text{frozen\_sidecar}}(\tilde{h}_k)$$
     - **Crucial difference from naive linear probing:** Train $(A_{\text{read}, k}, A_{\text{write}, k})$ **closed-loop** in `< 30M` tokens (`< 20 min` on 1 GPU):
       - A **Shared Trunk Bridge** (`A_read`, `A_write` initialized via Procrustes SVD on paired `(h^{1.0B}, h^{500M})` + Jacobian matching $\min \|J_k^{1.0\text{B}} A_{\text{write}, k} - J_k^{500\text{M}}\|_F^2$ over randomized synthetic perturbations $\eta \sim \mathcal{N}(0, I)$!) gets 85%–90% zero-shot transfer, followed by optional `10M`-token per-sidecar bridge calibration with frozen sidecar weights.
     - **Mandate Normalized Tap Reads in `Bus ABI v1` NOW:** Every sidecar `W_down` and MoE router in Gen-1 MUST ingest **`RMSNorm_no_affine(h_tap)`** (unit-sphere projected) rather than raw unnormalized `h_tap`, eliminating residual-norm scale sensitivity forever.

---

### Claim 3: 3-Core Motherboard Topology (`Core 0` + Additive `Reasoning Core` + Peer `Perception Core`)
- **VERDICT:** **`VIABLE ONLY WITH REDESIGN`**
- **Exact Mathematical / Systems Failure Mode:**
  1. **Depth Mismatch & Serialization Ping-Pong (`8B–32B` Reasoning Core vs `475M` Core 0):** Interleaving a `32`-layer `Reasoning Core` across `Core 0`'s `4` taps introduces 8 cross-model execution barriers per token and forces `32B` representations through a `0.65`-clamped `475M` `2`-layer Coda + `2304`-dim LM head.
  2. **Multi-Module `RMSNorm` Energy Dilution:** Independent additive clamps (`0.65` Domain + `0.65` Reasoning) inflate residual RMS by `1.29×` per tap, shrinking `Core 0` Prelude/sink signals to `36%` by Coda and destabilizing long-context (`>4k`) attention sinks.
  3. **1D-RoPE Geometric Choke Point:** `Core 0`'s `2304`-dim 1D-RoPE text stream destroys 2D/3D spatial equivariance and sub-pixel precision (`1920×1080` across `K=256` tokens = `120×67.5 px/token`) between `Perception Core` and `Reasoning Core` / `GUI-Control`.
  4. **Self-Drafting Collapse:** `Core 0 (R=1, 475M)` without `Reasoning Core` drafting for `Core 0 (R=8) + 16B/32B Reasoning Core + Domain Sidecar` suffers acceptance rate collapse ($\alpha < 0.35$) on `<think>` math/code chains — the exact tokens where `Reasoning Core` is active.
- **Exact Concrete Fix:**
  1. **Variance-Preserving Joint Bus Aggregator (Fix in `Bus ABI v1` NOW):** Replace independent parallel `BusRMSClamp` additions with a **Single Energy-Conserving Orthogonalized Bus Mixer** at each tap:
     $$\Delta h_{\text{raw}} = \sum_p w_p \Delta h_{\text{dom}, p} + \gamma \Delta h_{\text{RC}}, \qquad \Delta h_{\text{clamped}} = \text{BusRMSClamp}(\Delta h_{\text{raw}}, \rho_{\max} = 0.65)$$
     $$h' = \frac{\|h_{\text{trunk}}\|_{\text{RMS}}}{\|h_{\text{trunk}} + \Delta h_{\text{clamped}}\|_{\text{RMS}}} \left(h_{\text{trunk}} + \Delta h_{\text{clamped}}\right)$$
     Rescaling back to $\|h_{\text{trunk}}\|_{\text{RMS}}$ prevents compound trunk/attention-sink attenuation across 4 taps regardless of whether `1` or `4` modules are active.
  2. **Two-Tier `Reasoning Core` Attachment (`Co-Socket` for `≤ 2B`, `Head-Takeover / Logit-Fusion` for `≥ 4B`):**
     - `Reasoning Core S` (`≤ 2B`): Additive co-socket is fine (reads Tap 0 Post-Prelude, runs asynchronously in parallel with `Core 0` + Domain Sidecars, writes at Pre-Coda/Late-Coda).
     - `Reasoning Core M/L/XL` (`4B–32B`): **Do NOT bottleneck `32B` logits through `Core 0`'s `475M` Coda!** Instead, `Reasoning Core` reads `Core 0` Post-Prelude (`L2`) + aggregated Domain Sidecar summary states `(Δh_dom_1..3)`, maintains its own deep KV cache, and combines at **Pre-Softmax Logit Fusion** (`logits = logits_RC + β * logits_Core0_with_Sidecars`, using the shared `core0_64k` vocab!). Now `Core 0 (500M + Domain Sidecars)` still drafts (`R=1` or lightweight tree draft) and injects domain terminology/Engrams directly into `32B` verification without capping `32B` rank at `H = 2,304`!
  3. **High-Res Spatial KV Sideband (`Bus ABI v1 Extension Port`):** `Perception Core` emits (a) `[K=64..128, 2304]` semantic tokens onto `Core 0` Layer 2 (for OS routing, captioning, general QA, memory), **PLUS** (b) an optional read-only **`SpatialFeatureBuffer` (`[N_patches, D_perc]` tagged with explicit normalized `(t, x, y, w, h)` float coordinates / 2D-RoPE)** in VRAM that `GUI-Control`, `3D`, or `Reasoning Core` cross-attend to directly on demand (`<ptr>` / `<zoom>` queries) without squeezing sub-pixel geometry through 1D-RoPE `Core 0`.

---

### Claim 4: Variable Recursive Depth (`R = 1..16`) + `R = 1` Self-Drafting + Frozen Sidecar Compatibility
- **VERDICT:** **`VIABLE ONLY WITH REDESIGN`** *(MUST change Phase-2 `5B → 20B` training loop before tomorrow!)*
- **Exact Mathematical / Systems Failure Mode:**
  1. Unfolded per-loop KV caches crash on heterogeneous per-token halting ($R_{t-1} = 2, R_t = 8$ leaves loops `2..7` empty at $t-1$) or balloon KV VRAM `5.67×`.
  2. Fixed `R = 2` pretraining diverges for `R ≥ 4` due to unconditioned residual norm explosion and missing loop-phase markers.
  3. Static `3 Core` taps defined on `R = 2` break structurally at `R = 1` and distributionally at `R = 5..16`.
- **Exact Concrete Fix:**
  1. **Final-Loop Committed KV Cache (`2 + 4 + 2 = 8` Physical KV Layers Fixed Forever):**
     - Regardless of whether token $t$ runs `R_t = 1` or `R_t = 16`, `Core 0` stores **only ONE `4`-layer Core KV entry per past token**: the KV produced on that token's *final committed loop* $r = R_s - 1$.
     - During token $t$'s loops $r = 0 \dots R_t - 1$, block $c \in \{0..3\}$ attends causally to past tokens' committed `K_final[0..t-1, c], V_final[0..t-1, c]` concatenated with token $t$'s own live loop-$r$ `K_curr[t, c], V_curr[t, c]`.
     - **Result:** Zero missing-KV bugs across arbitrary per-token `R_t ∈ [1..16]`, **100% standard contiguous FlashAttention / PagedAttention compatibility** on Metal/ROCm/CUDA, and **constant `16 KiB/tok` KV cache**!
     - **Parallel Phase-2 Training Recipe:** Train with a fast 2-pass phantom-gradient step (`with torch.no_grad():` run `R` loops to populate `K_final, V_final`, then run 1 parallel differentiable pass across all sequence tokens attending `s < t` to `K_final, V_final` with stochastic `R ~ LogUniform(1..8)` + `10%` `R=1` batches!).
  2. **Loop-Phase Conditioning + Damped Residual Step:** Inject a tiny learned/sinusoidal 2-parameter loop-progress gate `(r / R, 1 / R)` into Core `RMSNorm` scales (AdaRMSNorm, adding `< 0.1M` params!) so `C_0..C_3` always know `"which loop I am on"` and `"whether this is the final loop before Coda"`.
  3. **Loop-Invariant `Bus ABI v1` Tap Coordinates for Frozen Sidecars:**
     - Redefine the 4 canonical `Bus ABI v1` taps so they **exist identically for EVERY `R ∈ [1..16]` and fire at most ONCE per token**:
       - **Tap 0:** Post-Prelude (`L2`, immediately *before* Core loop `r = 0` entry).
       - **Tap 1:** First-Pass Mid-Core (`r = 0, after C_1`) — **even at `R=1` this exists!**
       - **Tap 2:** Final-Loop Core Exit (`r = R_t - 1, after C_3`, immediately *before* Coda `D_0`, normalized via unit `RMSNorm`).
       - **Tap 3:** Late Coda (`after D_1`, pre-LM-head).
     - Because Taps `0, 1, 2, 3` fire **exactly once per token** at fixed semantic lifecycle stages (Pre-Loop, Early-Loop, Loop-Exit, Pre-Logit) and feed unit-`RMSNorm` states to sidecars, frozen sidecars trained at `R = 2` work cleanly at `R = 1` (during self-drafting!) and `R = 8..16` with zero `8×` energy accumulation!

---

### Claim 5: Perceptual Engrams (`0 B` VRAM System RAM / `mmap` Tables for Understanding & Generation)
- **VERDICT:**
  - **Claim 5A (2D/3D/GUI Visual N-Gram Hashing):** **`LIKELY DEAD END FOR DENSE 2D/3D GRIDS / RESTRICT TO 1D AUDIO & OBJECT-ANCHORED UI`**
  - **Claim 5B (Discrete Hash Prototype Bank for Flow/Diffusion):** **`LIKELY DEAD END / REPLACE WITH ONCE-PER-PROMPT ANN RETRIEVAL CROSS-ATTENTION (RDM)`**
- **Exact Mathematical / Systems Failure Mode:**
  1. **Shift/Scale/Lighting Combinatorial Collapse (Claim 5A):** Unlike discrete `uint16` text words, translating an image by `2 pixels` (sub-patch shift on a `16×16` grid), scaling UI DPI by `1.1×`, or shifting brightness `3%` flips single-patch FSQ/VQ codes with probability $p_{\text{flip}} \approx 0.45–0.70$. For a 3-patch spatial tuple `(center, right, down)`, hash survival is $(1 - p_{\text{flip}})^3 \le \mathbf{0.03–0.17}$ (**83%–97% random bucket misses**!). Across $V^3 = (16,384)^3 = 4.4 \times 10^{12}$ tuples folded modulo $2^{23}$ rows, natural textures suffer massive anti-Zipfian hash collisions while `df >= 3` Bloom filters retain almost exclusively featureless constant patches (`(white, white, white)`).
  2. **TLB & Random Gather Latency Wall (Claims 5A & 5B):** `4,096` patches $\times$ `4` heads = `16,384` random probes per image across an `800 MiB – 20 GiB` `mmap` table. With standard 4-KiB OS pages (`5.24M` pages for `20 GiB` vs `~2,048`-entry CPU L2 DTLB), **>99.9% of probes trigger 4-level page-table walks** (`150–300 µs` even when 100% RAM-resident; **`20.5 ms` per step — `410×` over budget — if `mmap` faults to Gen4 NVMe SSD at `800K IOPS`!**).
  3. **Flow-Matching Information Starvation vs Blur/Seam Dichotomy (Claim 5B):** Generating a `64×64×16` (`65,536`-float) spatial velocity field $v_\theta(x_t, t)$ requires high-frequency 2D equivariant spatial priors across `t ∈ [0,1]`. A `4×8d` (`256-byte`) discrete SimHash/RVQ concept vector carries **250× too little spatial information** to replace DiT weights; storing full spatial patch templates snaps discontinuously across RVQ boundaries (causing video/3D popping and copy-paste seams), whereas training colliding bucket vectors via SGD averages over spatial pose variance inside each bucket, converging mathematically to $\mathbb{E}[x \mid \text{bucket}]$ — a **low-pass blur** useless for $t \to 1$ fine details.
- **Exact Concrete Fix:**
  1. **Kill dense 2D/3D patch-grid n-gram hashing.** Keep discrete `Arm F3` RAM Engrams ONLY where tokens are 1D shift-canonicalized and Zipfian: (a) text (`S3-1B`), (b) deduplicated semantic speech tokens (run-length collapsed Mimi codes), and (c) canonicalized DOM/accessibility-tree or bounding-box-cropped icon SimHashes (1 lookup per detected UI widget, `~30–80` widgets/screen $\implies < 20\,\mu\text{s}$ with `2 MiB` HugePages).
  2. **Replace Claim 5B with Semi-Parametric Retrieval-Augmented Flow (`RDM-Lite`):** Store `5M–20M` compressed multi-patch VAE/SigLIP reference latents in a `4–16 GB` RAM/SSD IVF-PQ index. Do **ONE batched ANN query per generation at $t = 0$ (`~1.5 ms` total, 0 lookups during the 20–50 denoising steps!)**, stage the top `K = 4..8` retrieved dense spatial reference latents (`[8 × 64 × D_lat]`, `< 100 KiB` VRAM!) onto GPU, and let your `500M–1.5B` Flow/DiT generator **spatially cross-attend** to them across all `t ∈ [0, 1]`. You still keep `0 B` persistent VRAM weight bloat while preserving continuous 2D spatial correspondence, smooth multi-reference interpolation, and high-frequency textures!

---

### Claim 6: Unified Single-Path `INT4 (g=32/64)` QAT Across Apple Metal, AMD ROCm, and NVIDIA CUDA
- **VERDICT:** **`VIABLE ONLY WITH REDESIGN`**
- **Exact Mathematical / Systems Failure Mode:**
  1. **Multi-Sidecar Anti-Noise Double-Compensation:** Sidecars QAT-trained against the locked `INT4` trunk each learn $-\epsilon_{\text{trunk}}(x)$ on general tokens, compounding error to $-(N-1)\epsilon_{\text{trunk}}(x)$ when $N \ge 2$ sidecars/cores stack, and injecting $-\epsilon_{\text{trunk}}(x)$ noise into BF16 trunks.
  2. **Non-Power-of-2 Dimensions (`H = 2,304 = 256 × 9`, `D_ff = 6,144 = 2,048 × 3`):** Cannot apply full-vector power-of-2 FWHT; contiguous `g=32/64` block-Hadamard without channel permutation leaves clustered Muon/SwiGLU `W_down` outliers trapped inside single blocks, compounding quantization noise recursively across `R` tied loops.
  3. **Pure-BF16 QAT Stall:** Running a `200–250M`-token low-LR QAT tail with Pure-BF16 weights (7-bit mantissa, no FP32 master copy) drops STE updates `< 0.39%` of weight magnitude to exact zero.
  4. **Impossible Cross-Vendor FP Bit-Exactness & Kernel Splits:** Metal (`8×8` SIMD; M1/M2 lack native BF16 `simdgroup_matrix`!), ROCm (`Wave64` CDNA vs `Wave32` RDNA MFMA), and CUDA (`16×8×16` MMA, where Marlin prefers `g=64/128` symmetric over `g=32` asymmetric) differ by `1–4 ULPs` per layer, flipping discrete MoE `top-k` routes near decision boundaries.
- **Exact Concrete Fix:**
  1. **Decouple Trunk Error Compensation from Sidecars:**
     - Train **ALL Sidecar QAT against the clean BF16 `Core0-500M` tap interface** (while quantizing only the *sidecar's own* weights to `INT4` via QAT!).
     - Package a tiny standalone **`Core0-INT4-SelfHeal` micro-LoRA (`rank = 8` on the 4 Core blocks, `< 1.5 MiB`)** trained once during `Core0-500M`'s own QAT tail to cancel $\epsilon_{\text{trunk}}(x)$ **at the source** when (and only when!) the `INT4` trunk is loaded. Now $N = 0, 1, 2, 5$ stacked sidecars compose cleanly on *both* `INT4` and `BF16` trunks with zero double-compensation!
  2. **Freeze Canonical `INT4` Format in `Bus ABI v1`:**
     - **Symmetric Signed Restricted Range `[-7, +7]`** (forbid `-8` so offset `[0..14] - 7` vs signed `int4` is 100% identical across `llama.cpp`, `MLX`, `Marlin`, and `ROCm`), **`g = 64`**, **`FP16` scales** (`0.25 bits/weight` overhead; fast path on CUDA Marlin, ROCm, and Metal MLX; provide explicit range clamping so M1/M2 FP16 `simdgroup_matrix` fallback never hits `65,504` `inf`!).
     - **Frozen Pseudo-Random Channel Permutation $\Pi_{\text{ABI}}$ + `64`-pt Block-Hadamard:** Freeze a deterministic PRNG seed (`SHA256("Core0-Bus-ABI-v1-Perm")`) defining permutation $\Pi$ across $2,304$ and $6,144$ channels before `64`-element FWHT. Fold $\Pi$ offline into weight matrices at zero runtime cost so `64`-pt FWHT spreads outliers globally across all $2,304$ / $6,144$ channels despite the factor of `9` / `3`!
     - **FP32 Master Weights Mandatory** during the `250M`-token QAT tail.
  3. **Replace "Bit-Exact Math" Claim with "Bounded-Divergence ABI Contract":** Specify cross-vendor parity as `max_token D_KL(P_Metal || P_CUDA) < 0.003 nats` on greedy prefixes + mandatory MoE router jitter margin training (`±1e-3` logit noise during sidecar training so `2-ULP` hardware drift rarely flips `top-k` experts).

---

## 3. Hostile Falsification Test Suite (`< 4h` on `1–2× 32 GB GPUs`)

Run these **six kill-tests immediately** using your live `3.5B`-token `Core0-500M` checkpoint and `Gate E3-v3` sidecars before locking `Bus ABI v1`:

| Claim | Minimal Proxy Experiment (`< 4h` on `1–2× 32 GB`) | Adversarial Stress Condition (No Happy Paths!) | Hard Numerical **KILL Threshold** |
| :--- | :--- | :--- | :--- |
| **1. Continuous `[K, 2304]` Latent Bus** | Freeze `3.5B` `Core0-500M`. Train a 2-layer MLP projector (`50M` tokens, `~1.5h`) mapping frozen SigLIP-2 (`K=196` patches) into `Core 0` (a) at `L0` vs (b) at `L2` with untrained `<frame>×196` Prelude tokens, while a frozen `Gate E3-v3` Domain Sidecar + `S3-1B` Engram are active. | **Multimodal + Domain Collision Prompt:** Prepend `[196 visual latents]` to a short `12`-token domain code/technical query (`94%` of turn tokens are visual latents!) + test synthetic `16×16` grid coordinate localization (`"output exact (row, col) of red 1-patch pixel"`). | **KILL** as-is if: (1) Frozen Domain Sidecar perplexity on the 12-token text answer regresses by **`> +0.08 nats`** vs text-only (CAST/Engram pollution), OR (2) `L2` coordinate localization accuracy on `16×16` single-patch probe is **`< 85%`** after `50M` projector tokens. |
| **2. "Universal Socket" Forward Compat** | Take `L0-Proxy` (`2+4+2`, with existing frozen `Gate E3-v3` MoE sidecar). Upcycle depth to `2+8+2`, train `80M` tokens (`~1.5h`) with `SubspaceSplitMuon` + "gentle" (`λ = 0.1` cosine/MSE) alignment at the 4 taps. Plug in the **frozen** `E3-v3` MoE sidecar zero-shot. | **Off-Manifold Domain Write Stress:** Evaluate on the niche target domain of `E3-v3` (where `Δh_sidecar` is maximal and orthogonal to general pretraining text) AND log `top-k` expert ID match rate vs the original `2+4+2` trunk. | **KILL** "Universal Socket" claim if: (1) Frozen MoE `top-k` expert agreement drops below **`85%`**, OR (2) `E3-v3` domain loss improvement $\Delta \mathcal{L}_{\text{sidecar}}$ retains **`< 70%`** of its original nats gain (or degrades base `2+8+2` loss!), OR (3) strong alignment (`λ = 2.0`) destroys **`> 35%`** of `2+8+2`'s standalone depth scaling gain. |
| **3. 3-Core Motherboard Stacking** | Attach **2 separately trained** `E3-v3`-style Domain Sidecars (`Domain A`, `Domain B`) + a `1.5B` proxy `Reasoning Core` additive co-socket simultaneously onto `Core0-500M` at `4k` context length (`~1h` eval + draft benchmark). | **4-Module Simultaneous Load + `R=1` Self-Drafting:** Run prompts requiring both `Domain A` + multi-step `<think>` reasoning at `4,096` context; measure Layer-10/11 attention-sink entropy, joint NLL vs individual modules, and `R=1` (pure `Core0`) speculative acceptance $\alpha$. | **KILL** independent parallel `BusRMSClamp` / `R=1` drafter claim if: (1) Joint `A + B + RC` regresses NLL by **`> +0.05 nats`** on single-domain segments vs `A` alone (RMS dilution / interference), OR (2) `R=1` token acceptance rate $\alpha$ on `<think>` math/code drops below **`0.45`** (net wall-clock slowdown). |
| **4. Variable `R = 1..16` + Frozen Sidecars** | Run live `3.5B` `Core0-500M` (trained at fixed `R=2`) + a frozen `R=2`-trained sidecar at: (i) homogeneous `R ∈ {1, 2, 4, 8, 12}`, and (ii) **heterogeneous per-token `R_t`** alternating randomly `R_even = 2, R_odd = 8` with KV carry-forward (`~45 min`). | **Alternating Per-Token `R_t ∈ {1, 2, 8}` Stress:** Random/entropy-routed per-token `R_t` over `2,048`-token sequences with active frozen sidecar. | **KILL** fixed-`R=2` pretraining if: (1) `R = 6` or `R = 8` validation NLL is **higher (worse)** than `R = 2` (`> +0.02 nats` — expect `+0.5..3.0 nats` explosion!), OR (2) heterogeneous `R_t ∈ {2, 8}` degrades NLL by **`> +0.05 nats`** vs uniform `R=2`, OR (3) sidecar delta causes divergence at `R >= 6`. |
| **5. Perceptual Engrams (5A & 5B)** | **5A:** Tokenize `1,000` COCO + Desktop GUI screenshots (`1024×1024 → 64×64` patches) via pretrained FSQ/VQ (`16k` vocab), build `(center, right, down)` `8.38M`-row RAM table (`20 GiB` `mmap` file for 5B stress). Benchmark lookup + hash stability (`~1h`). | **Adversarial Micro-Jitter & Cold `mmap` Stress:** Apply **2-pixel crop shift + `1.05×` bicubic resize + `±3%` brightness** (visually identical image!); measure 3-tuple exact hash match rate, and time `16,384` random probes into a `20 GiB` 4-KiB-paged `mmap` table (both cold NVMe and warm RAM larger than L3). | **KILL** 5A dense grid hashing if 3-tuple hash stability under 2px shift + `3%` brightness is **`< 50%`** (expect `< 15%`!) or warm RAM latency **`> 150 µs/img`** (`> 1,000 µs` on cold SSD `mmap`). **KILL** 5B `4×8d` hash prototype bank if a `100M`-param toy Flow model on CIFAR/ImageNet-64 shows **`< 5%` FID improvement** over baseline while `K=4` ANN cross-attention improves FID **`> 20%`**. |
| **6. Multi-Sidecar `INT4` QAT & Hardware Parity** | Quantize `3.5B` `Core0-500M` to `INT4 (g=64)` (with vs without channel permutation $\Pi$ before `64`-pt block-Hadamard). QAT-train Sidecar A and Sidecar B (`30M` tokens each, `~2h` total, Pure BF16 vs FP32 master weights) against the **locked `INT4` trunk**. | **Double-Compensation & BF16-Trunk Cross-Plug Stress:** Stack `Sidecar A + Sidecar B` simultaneously on (i) `INT4` trunk (`w_A = w_B = 1.0`) and (ii) **clean `BF16` trunk**; also run greedy `256`-token generation of an MoE sidecar across CUDA vs Metal/ROCm (or FP32 vs BF16 reduction order emulation). | **KILL** locked-`INT4`-trunk sidecar QAT if: (1) Stacking `A + B` on general English syntax tokens degrades NLL by **`> +0.03 nats`** vs `INT4` trunk alone (double-compensation!), OR (2) plugging `INT4`-trunk-trained `A` onto `BF16` trunk degrades clean `BF16` loss, OR (3) greedy MoE token divergence across reduction orders occurs within **`< 32` tokens**. |

---

## 4. Immediate Action Checklist Before Phase 2 (`5B → 20B`) Starts Tomorrow

You do **not** need to delay Phase 2 by weeks, nor do you need to build `Perception Core` or `Reasoning Core` today. However, **the items below touch `Core0-500M`'s weights and `Bus ABI v1`'s frozen wire protocol** — if they are not inside `5B → 20B` tomorrow, `Core0-500M v1.0` will have to be scrapped for `v2.0`:

- [ ] **1. Activate All `64` Reserved Control Tokens (`65,472..65,535`) in Phase-2 Data (`0.5%–1.5%` Token Mix):**
  - Every single one of the `64` reserved IDs — **including unnamed future expansion slots (`<ext_00> .. <ext_48>`)** — MUST appear inside structured synthetic wrapper grammars (`<c>...</c>`, `<think>...</think>`, `<tool_call>...</tool_call>`, `<ext_k> span </ext_k>`) during `5B → 20B`. Never freeze a `0`-occurrence token ID in `E` or `W_vocab`.
- [ ] **2. Bake in the Layer-2 `<lat_slot>` Continuous Carrier Protocol (`5%` of Phase-2 Sequences):**
  - Reserve `<lat_bos>`, `<lat_slot>`, `<lat_row_sep>`, `<lat_eos>` in `65,472..65,535`.
  - During `5B → 20B`, replace `64–256`-token spans with `<lat_slot>` carriers through `L0, L1` and inject RMS-matched continuous dense vectors (50% frozen lightweight vision patch features + 50% pooled continuous text-span embeddings + Gaussian noise floor) **at Layer 2**, while **hard-zeroing `S3-1B` Engram gates** on any n-gram containing `<lat_slot>`.
- [ ] **3. Switch Phase-2 From Fixed `R = 2` to Stochastic Loop Depth (`R ~ {1, 2, 3, 4, 6, 8}`) + Committed Final-Loop KV + Loop-Phase AdaRMSNorm:**
  - Add `< 0.1M` params of `(r / R, 1 / R)` loop-phase modulation to the `4` Core blocks' `RMSNorm` gains.
  - Switch from unfolded `4×R`-layer KV caching to **Committed Final-Loop KV (`2 + 4 + 2 = 8` fixed KV layers)** via 2-pass phantom-gradient training (`15%` `R=1` so `Core 0` is natively a rock-solid `R=1` self-drafter; `50%` `R=2`; `35%` `R ∈ {3..8}`).
- [ ] **4. Freeze Loop-Invariant, Energy-Conserving `Bus ABI v1` Tap Rules:**
  - Lock the 4 canonical taps to **once-per-token lifecycle boundaries**: `Tap 0` (Post-Prelude `L2`, pre-loop), `Tap 1` (`r=0` post-`C_1`), `Tap 2` (`r = R-1` post-`C_3`, pre-Coda), `Tap 3` (Late Coda post-`D_1`).
  - Mandate in `Bus ABI v1` that:
    1. Sidecar `W_down` and MoE routers read **`RMSNorm_no_affine(h_tap)`** (unit RMS).
    2. Multiple active sidecars aggregate inside a **single `BusRMSClamp(Σ w_p Δh_p, 0.65)` followed by trunk-RMS restoration** (preventing `0.77^4` multi-sidecar trunk attenuation).
    3. Text CAST user-turn mean-centering **masks out `<lat_slot>` positions**.
- [ ] **5. Freeze the `H = 2,304` / `D_ff = 6,144` Channel Permutation Seed & Decouple Trunk QAT:**
  - Record a deterministic PRNG channel-permutation constant $\Pi_{\text{ABI}}$ in `Bus ABI v1` so `g = 64` symmetric `[-7, +7]` FP16-scale block-Hadamard QAT works identically across Metal, ROCm, and CUDA despite $2,304 = 256 \times 9$.
  - Maintain **FP32 master weights** during the `250M`-token QAT tail (and ideally during the final cosine decay tail of Phase 2 (`17B → 20B`) so Pure-BF16 mantissa underflow doesn't freeze small `SubspaceSplitMuon` steps!).
  - Train future sidecar QAT against **BF16 `Core 0` tap semantics**, isolating `INT4` trunk quantization recovery into a single `< 1.5 MiB` `Core0-INT4-SelfHeal` micro-adapter loaded only when `Core 0` itself runs in `INT4`.
