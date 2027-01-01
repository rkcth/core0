# Blunt recommendation: block the “universal socket” freeze

`[K, 2304]` is a **tensor shape**, not a compatible latent interface. Four MSE-aligned taps are a **coordinate constraint**, not proof that frozen routers, ReZero maps, KV caches, and clamps remain valid.

I would freeze a **narrow, versioned ABI with explicit capability profiles**, not the proposed universal 3-Core ABI. In particular:

- **Claim 1 is not lossless without latent-interface training during Phase 2.**
- **Claim 2’s “gentle alignment ⇒ 100% frozen-sidecar compatibility” is mathematically false.**
- **Claim 4’s per-token variable-R KV semantics and literal zero-VRAM self-drafting are false as stated.**
- **Claims 3, 5A, and 6 are potentially useful only after substantial redesign.**
- **Claim 5B should not be the primary generation-memory mechanism.**

---

# 1. Top P0 ABI-breaking flaws

## P0-1 — Execution, tap, and KV-cache semantics are not actually specified

A KV cache is not merely a function of token IDs. It is a function of:

\[
(\text{trunk weights},\ R\text{ schedule},\ \text{tap/injection schedule},\ \text{sidecar stack},\ \text{gates},\ \text{latent layout},\ \text{Engram state},\ \text{numeric profile})
\]

Currently ambiguous:

- Does “3 Core taps” mean physical core-block indices, loop iterations, or effective layer indices?
- At `R=8`, is a sidecar called every loop, only at loops where it ran during `R=2`, or only at normalized depths?
- Is the late-Coda tap before or after the final residual write?
- Is S3 Engram applied before or after latent replacement and before or after the first bus tap?
- Can a gate change mid-sequence without invalidating subsequent KV?
- Can a prefix cache survive adding a sidecar, changing `R`, or inserting latent slots?

**ABI-breaking consequence:** two implementations can both claim “Bus ABI v1” while producing different hidden states and silently incompatible KV caches.

**Required now:** semantic tap IDs, exact residual/Engram/latent ordering, loop-dependent tap selectors, gate semantics, and cache-validity keys. Physical layer numbers must not be the public ABI.

---

## P0-2 — Continuous latents are an untrained input distribution, including at Layer 2

The M1a result is evidence about **that particular Engram intervention at Layer 0**. It is not a general law proving that every post-Prelude continuous signal is safe.

For a frozen Prelude \(P\) and token embedding \(E\), reachable post-Prelude states are approximately:

\[
\mathcal M=\{P(E(x)):x\in\text{discrete token sequences}\}.
\]

An arbitrary future encoder output \(z\in\mathbb R^{K\times2304}\) has no reason to lie on \(\mathcal M\), or to produce useful frozen-layer Jacobians.

At Layer 2, the following are currently undefined:

- Layers 0/1 KV entries for latent positions.
- RoPE positions and text-position offsets.
- BOS/system/attention-sink behavior.
- S3 n-gram hashing across latent spans.
- Engram context-gate inputs on continuous states.
- Whether latents replace, add to, or bypass post-Prelude states.

**Required now:** either bake and train a concrete latent-slot protocol during Phase 2, or remove latent support from the v1 compatibility promise. Reserved token IDs alone are insufficient.

---

## P0-3 — `R=1..16` cannot be added as a runtime feature after freezing an `R=2` ecosystem

A looped block called at iteration 7 sees a different residual distribution from the same block at iteration 2. A sidecar trained only on the latter has no invariance guarantee.

Per-token halting additionally creates missing KV entries at higher loops. “Just mask them,” “reuse the last loop,” and “recompute everything” are three different models with different quality and cost.

**Required now:**

- If variable `R` is a v1 promise, Phase 2 must train every advertised `R`.
- Gen-1 sidecars must also be trained over the advertised `R`/tap schedule.
- Otherwise, v1 must be explicitly fixed-`R=2`; other depths are separate execution profiles.

`R=16` must not be advertised merely because the loop counter can represent 16.

---

## P0-4 — Universal growth via alignment loss is not a valid compatibility mechanism

Strict tap anchoring prevents the larger model from changing the anchored function. Loose anchoring permits drift that can break frozen sidecars. There is no theorem guaranteeing a useful middle ground.

This is especially dangerous for:

- Top-\(k\) MoE routers with low logit margins.
- ReZero maps whose input basis rotates even when RMS is preserved.
- Late-Coda taps whose physical location moves.
- KV caches, which remain incompatible across trunk versions even when final logits match.

**Required now:** versioned compatibility adapters or a preserved socket spine. An alignment loss can be a training aid, but cannot be the ABI guarantee.

---

## P0-5 — Independent residual writers have no composition or quantization contract

Two domain clamps plus a Reasoning clamp can independently satisfy their limits while their sum radically changes the residual direction. Independent sidecar QAT can also learn the same trunk-quantization correction twice.

**Required now:**

- One canonical multi-writer aggregation rule.
- A global residual-delta budget.
- Composition-randomized sidecar training.
- Quant-profile-pinned sidecar manifests.
- Common-mode trunk correction applied once, not relearned independently by every sidecar.

---

# 2. Concept-by-concept red-team verdict

## Claim 1 — Continuous `[K,2304]` latent injection

### VERDICT: **VIABLE ONLY WITH REDESIGN**

Direct Layer-0 injection contradicts the available M1a evidence. Direct Layer-2 injection remains OOD unless an adapter and the trunk were trained for that interface.

### Exact failure modes

1. **Post-Prelude states are contextual states, not generic embedding slots.**  
   A future encoder cannot assume that an arbitrary 2304-dimensional vector will be interpreted like a post-Prelude text state.

2. **Layer-2 bypass leaves KV holes.**  
   If latent positions bypass layers 0/1, text tokens in those layers cannot attend to latent content, while later layers may expect KVs that do not exist. Simply omitting KVs changes attention masks and softmax normalization.

3. **S3 Engram has no valid continuous-slot operation.**  
   Its key is:

   \[
   h_t=\operatorname{Hash}(id_{t-n+1:t}),\qquad id_i\in[0,65535].
   \]

   Hashing BF16 latent bits would make tiny numerical changes produce unrelated hashes and would couple results to backend rounding. Using one sentinel ID for every latent creates massive cross-modal n-gram collisions.

4. **RoPE is 1D sequence position, not spatial geometry.**  
   It does not prevent an encoder from putting coordinates in latent values, but it provides no native 2D/3D relative-position metric.

5. **Raw bandwidth is not usable bandwidth.**  
   `K=256` provides \(256\times2304\) BF16 values, about 1.18 MB, but says nothing about whether frozen attention/MLPs can decode that information. At `R=2`, 256 latent slots also add roughly **6 MiB of KV cache per sequence**.

### Concrete fix

Use a trained placeholder-slot protocol:

1. Reserve and actually train `<lat_begin>`, `<lat_end>`, `<lat_slot>`, and a null/masked-slot token.
2. Run placeholder embeddings through layers 0/1 so every position has a defined KV layout.
3. After Prelude, replace latent-slot states with a modality adapter output:

   \[
   h^{post}_{j}\leftarrow A_m(z_j)+\text{optional trained placeholder residual}.
   \]

4. Preserve BOS at position zero and define one global 1D position map. Text positions count latent slots.
5. At S3 Engram:
   - Bypass discrete Engram on latent slots.
   - Reset text n-grams at latent boundaries, or use a separately trained typed namespace.
   - Never hash latent float bits.
6. Train with random latent spans, including `K=0`, and auxiliary tasks that force Core0 to read information from the slots.
7. For high-precision GUI/3D data, provide a typed FP32 coordinate/tensor side channel rather than relying on BF16 residual values.

For a future modality, train its adapter against the frozen trunk and pass the falsification suite. Do not claim arbitrary unseen modalities are automatically lossless.

---

## Claim 2 — Growing trunks while preserving all frozen sidecars

### VERDICT: **LIKELY DEAD END AS STATED — REPLACE WITH VERSIONED COMPATIBILITY ADAPTERS OR A PRESERVED SOCKET SPINE**

### Exact optimization/geometry failure

Let old and new tap states be \(h_t\) and \(\tilde h_t\). Strict alignment gives:

\[
\tilde h_t=h_t,\qquad t\in\{1,\dots,4\}.
\]

If the last tap is late Coda and controls the output, the new model is constrained to reproduce the old function at that tap. Extra layers can change internal computation, but must project back to the old state. That directly limits useful depth growth.

With gentle alignment:

\[
\|\tilde h_t-h_t\|=\epsilon,
\]

a continuous frozen sidecar \(g\) changes approximately by:

\[
\|g(\tilde h_t)-g(h_t)\|
\lesssim \|J_g(\xi)\|\epsilon.
\]

Small \(\epsilon\) is insufficient when \(\|J_g\|\) is large. A top-\(k\) router is worse: it is discontinuous at expert-boundary ties, so an arbitrarily small perturbation can change the selected expert and produce a finite output jump.

Additional counterexample:

- Apply a function-preserving orthogonal basis change \(Q\) to a residual subspace and compensate downstream weights.
- Base logits can remain exactly unchanged.
- MSE to the old coordinate basis becomes large, while a frozen sidecar’s `W_down` sees a rotated input and can fail catastrophically.

Thus MSE overconstrains valid growth and still does not specify sidecar behavior under permitted drift. Cosine alignment is worse for RMS-sensitive sidecars because it ignores norm.

### KV and Coda incompatibility

Even if final logits match:

\[
\tilde K_l=\tilde W_K^l\tilde h_l,\qquad
\tilde V_l=\tilde W_V^l\tilde h_l
\]

need not equal old \(K_l,V_l\). **Cross-trunk KV reuse must always be forbidden.**

Physical Coda insertion also moves layer-indexed taps. Semantic tap descriptors are mandatory.

### Concrete replacement

Choose one:

1. **Preserved socket spine:** keep the old 500M computation as a frozen compatibility path; add new capacity through identity-initialized/zero-gated parallel branches.
2. **Explicit compatibility adapter:** for each new trunk, learn down/up maps between its native residual space and the canonical 2304-dimensional bus space.
3. **Versioned sidecar recalibration:** permit a small adapter where necessary, but do not call it zero-calibration plug-and-play.

Use function-preserving initialization and sidecar-behavior distillation, including router logits and rare-domain states. Every sidecar manifest must pin supported trunk hashes, tap maps, quant profiles, and execution profiles. Unknown combinations must refuse to attach.

---

## Claim 3 — Core0 + additive Reasoning Core + peer Perception Core

### VERDICT: **VIABLE ONLY WITH REDESIGN**

### A. Residual composition is not additive in practice

A safe aggregation rule would be:

\[
h^+=h+\operatorname{GlobalClamp}\left(\sum_i \tilde d_i+\tilde d_R+\tilde d_P\right),
\]

where every writer reads the same base snapshot \(h\), and aggregation occurs in FP32.

The proposed independent clamps do not provide this guarantee. If two domain deltas have ratio 0.65 and reasoning has 0.50, their worst-case sum has norm up to:

\[
1.80\|h\|
\]

before considering direction, leaving a residual as large as \(2.80\|h\|\) in the constructive worst case. RMSNorm does not make arbitrary directional interference harmless.

Sequential application is also different: sidecar B sees \(h+d_A\), although it was trained on \(h\). Its router and ReZero map can both be OOD.

### B. A 24–32-layer Reasoning Core has no natural four-layer mapping

A possible trained interface is:

\[
d_{R,t}=\sum_{j=1}^{4} a_{tj}W_j r_{\ell_j,t},
\]

where \(r_{\ell_j,t}\) are four normalized-depth Reasoning states and \(W_j:H_R\rightarrow2304\). The gates and projections must be causal and trained. There is no valid direct “RC layer 24 = Core0 loop 3” mapping.

For an 8–32B reasoner, additive residual writing may recover only a fraction of its capability. At equal compute, compare against:

- Logit/probability fusion.
- Core0-draft/Reasoning-verify speculation.
- Hard-token escalation to Reasoning Core.

Those are cleaner defaults if additive steering does not recover most of the reasoner’s gain.

### C. Core0 should not be the sole precision data plane

The problem is not merely 2304 dimensions. It is the frozen decoder, 1D positions, and numeric representation.

Direct BF16 scalar coordinates are particularly suspect: BF16 has only seven explicit fraction bits. Around coordinate 1024, its spacing is already 8 coordinate units. Distributed encodings can do better, but only after training.

**Fix:** keep Core0 as the control plane, but permit a typed Perception→Reasoning data plane carrying:

- FP32 GUI coordinates plus coordinate-frame IDs.
- Camera intrinsics/extrinsics.
- Depth/point maps.
- Timestamped audio/video tensors.
- Object/scene references with confidence.

The generic `[K,2304]` bus can carry summaries; it should not be the only route for sub-pixel or dense 3D data.

---

## Claim 4 — Variable `R=1..16`, per-token halting, and `R=1` self-drafting

### VERDICT: **VIABLE ONLY WITH REDESIGN**

### A. Per-token halting has no free KV semantics

Suppose token 10 halted at \(R=2\), while token 11 runs loop 6. Token 10 has no loop-6 KV.

Your options are:

1. **Mask missing KVs:** valid only if trained; attention normalization differs by token and loop.
2. **Reuse token 10’s last KV:** cheap, but it is an aliased/approximate model and must be trained.
3. **Recompute the prefix at the new higher \(R\):** coherent if done as a full-prefix recomputation, but potentially very expensive.
4. **Run every token to maximum \(R\):** coherent, but surrenders adaptive-compute savings.

The clean v1 solution is **sequence- or block-global \(R\)**, with all tokens in that execution segment sharing the same loop schedule.

### B. Frozen `R=2` sidecars are not automatically valid at `R=5..16`

The looped weights may be shared, but their input distribution changes with iteration. Residual RMS, attention entropy, and feature basis can all drift.

A sidecar must declare:

- Supported `R` values.
- Supported loop selectors.
- Whether it runs every loop or only canonical taps.
- Its gate behavior outside that envelope.

Runtime must reject or bypass unsupported combinations, not silently extrapolate.

### C. `R=1` drafting is weight-shared, not zero-VRAM

At BF16, this trunk’s K/V storage is approximately:

\[
2\times4\times128\times2=2048\text{ bytes/token/effective layer}.
\]

Therefore:

| Profile | Effective layers | KV/token | KV at 4K tokens |
|---|---:|---:|---:|
| `R=1` | 8 | 16 KiB | 64 MiB |
| `R=2` | 12 | 24 KiB | 96 MiB |
| `R=8` | 36 | 72 KiB | 288 MiB |
| `R=16` | 68 | 136 KiB | 544 MiB |

An `R=1` drafter for an `R=8` target needs its own KV trajectory. At 4K context, that is approximately **64 MiB additional KV per sequence**, before allocator overhead. It cannot generally reuse the target’s `R=8` KVs.

If the target includes Domain Sidecars and Reasoning Core but the draft omits them, acceptance falls precisely on tokens those components influence. If the draft includes the full stack, drafting savings shrink.

Standard speculative decoding can preserve target quality, but its speedup is empirical. With acceptance \(\alpha\), draft length \(k\), draft cost \(C_d\), verification cost \(C_v\), and target-only token cost \(C_t\):

\[
\mathbb E[N]=\frac{1-\alpha^{k+1}}{1-\alpha},\qquad
S=\frac{\mathbb E[N]C_t}{kC_d+C_v}.
\]

If \(S<1\), the “drafter” is a pessimization.

---

## Claim 5 — Perceptual Engrams

### Claim 5A: Understanding/GUI/audio hash tables  
### VERDICT: **VIABLE ONLY WITH REDESIGN, AND ONLY FOR COARSE/STATIC PRIORS**

Text n-gram stability does not transfer to visual codes:

- A one-pixel shift can change the patch grid and many VQ codes.
- `(center, right, down)` tuples change under translation at object boundaries, rotation, scale, and viewpoint.
- Codebook sizes create enormous sparse tuple spaces; a `df>=3` filter may discard most of the long tail.
- 3D neighborhood tuples are not SE(3)-invariant.
- GUI grounding requires exact geometry, which a lossy discrete tokenizer plus neighborhood hash may already have discarded.

For `64×64=4096` patches and four heads, there are **16,384 random gathers per image**. A `<50 µs` target means about 328 million gathers/s. Bandwidth may be feasible; random-access latency, CPU gather overhead, cache misses, gating, and host-to-GPU staging are the concern. “0 B VRAM” describes table storage only, not indices, outputs, gates, staging buffers, or synchronization.

**Fix:** use learned, augmentation-trained invariant descriptors; canonicalize pose/view where possible; use ANN retrieval with task-level validation. Treat the hash table as an L1 cache for coarse prototypes, not a universal perceptual representation.

Also reconcile the S3 sizing: if `4×8d` means four 8-wide heads, then

\[
4\cdot8\cdot8{,}388{,}608=268{,}435{,}456
\]

parameters, not 1.07B. A 1.07B table implies four times as many rows. That 4× discrepancy materially changes collision and latency estimates.

### Claim 5B: Hash-only prototype bank for Flow/Diffusion generation  
### VERDICT: **LIKELY DEAD END AS THE PRIMARY HIGH-FREQUENCY MEMORY — REPLACE WITH ANN + REFERENCE-LATENT CROSS-ATTENTION**

There is a timestep catch-22:

- If the key is a stable concept latent \(c\), retrieval cannot supply timestep-specific high-frequency residual detail.
- If the key depends on \((x_t,t)\), noise and timestep changes destabilize discrete hashes and collapse hit rates.

A single retrieved prototype tends toward one of two failure modes:

1. Context gating averages incompatible prototypes, producing blurry conditional-mean textures/geometry.
2. Nearest-prototype selection copies reference-specific details, producing paste artifacts and poor compositional diversity.

**Recommended replacement:** retrieve `K=4–8` full reference latents with coordinates, then use time-conditioned cross-attention or an equivalent token-specific retrieval reader. This is strictly more expressive than one hashed value per head/patch. A hash Engram can remain a coarse front cache.

---

## Claim 6 — Unified INT4 QAT and cross-vendor export

### VERDICT: **VIABLE ONLY WITH REDESIGN**

A single canonical quantization specification is feasible. **Bit-exact weights and dequantized values are achievable; bit-exact end-to-end tokens across Metal, ROCm, and CUDA are a much stronger and generally unnecessary promise.**

### Hidden footguns

- `q4_0` versus `q4_1` changes zero-point/min handling; conversion must be explicit.
- Scale dtype, rounding, saturation, packing order, group axis, and padding must be pinned.
- Hadamard transforms require exact normalization, block boundaries, and tail handling. `2304` and `6144` divide by 64, but 8-wide Engram rows do not: group-32/64 would couple multiple rows unless separately specified.
- Different reduction orders and accumulation types can flip near-tied greedy tokens even when logits are close.
- Routers, gates, norms, embeddings, coordinate channels, and `lm_head` may need higher precision than ordinary linear weights.
- Backend-specific activation rotations must not silently rotate the public bus basis.

### Double compensation

Let the desired common trunk correction be \(c\), with domain-specific residuals \(a\) and \(b\). Independently trained sidecars may learn:

\[
d_A\approx c+a,\qquad d_B\approx c+b.
\]

Their composition gives:

\[
d_A+d_B\approx2c+a+b,
\]

which double-counts \(c\). Clamping each output independently does not fix this.

### Concrete fix

- Lock one canonical export manifest: group size, scale format, zero-point, packing, rotation, tensor exceptions, and accumulation tolerance.
- Keep bus taps in a canonical logical basis; backend rotations remain internal or are explicitly represented in the manifest.
- Apply broad trunk-quantization correction once in the trunk/QAT.
- Train sidecars against the locked INT4 trunk with randomized sidecar-subset/composition dropout.
- Pin each sidecar to the trunk quant hash.
- Default to symmetric weight-only INT4 with FP32 accumulation; adopt asymmetric, group-32, or Hadamard variants only after measured quality/speed wins.
- Require `0/A/B/A+B` tests for every claimed composable pair.

---

# 3. Hostile falsification suite

These are **kill tests**, not happy-path demonstrations. Use disjoint synthetic/dev data. A failure kills the strong zero-shot/universal claim and forces the listed redesign. For trained proxies, use at least three seeds; if run-to-run noise exceeds the threshold, the test is inconclusive rather than a pass.

## Test 1 — Continuous latent socket

### Minimal proxy

Freeze an L0-Proxy or current 500M trunk. Train only a small encoder and Layer-2 adapter for 30–100M tokens on:

1. **Interface-isolation task:** `K` source positions encode `K` random payload symbols; continuation must reproduce/query the payload. Compare against the same payload supplied as discrete tokens.
2. **Compression/precision task:** random high-entropy payloads and random 2D/3D coordinates through `K=64/256`.
3. Compare:
   - Layer 0 injection.
   - Layer 2 with missing early KVs.
   - Layer 2 placeholder-KV protocol.
   - Discrete-token upper baseline.
4. Run with the real S3 Engram path and test bypass/reset/sentinel-hash variants.

### Adversarial stress

- Unseen random bitstrings, not natural text that permits guessing.
- Latent spans after BOS/system headers and inside 4K context.
- Random latent scales and BF16 rounding.
- Text immediately before/after latent spans to expose n-gram contamination.
- Sub-pixel coordinates uniformly sampled over a 4K GUI plane.

### KILL thresholds

- At `K=N`, latent continuation loss is **>0.02 nats worse than discrete input**, or payload exact-match is **>1% lower**: “lossless frozen socket” is dead.
- Latent-enabled text-only loss regresses **>0.01 nats**: the interface is damaging the base ABI.
- Any S3 configuration hashes float bits or produces backend-dependent latent Engram keys: reject that configuration outright.
- For the precision path, p95 GUI coordinate error **>0.25 pixel**: generic BF16 latent slots are not a sub-pixel interface; structured FP32 coordinates become mandatory.

---

## Test 2 — Universal trunk growth

### Minimal proxy

1. Train an old small trunk and freeze it.
2. Train at least:
   - One ReZero MLP sidecar.
   - One top-2 MoE sidecar with deliberately small router-margin examples.
   - One late-Coda sidecar.
3. Grow depth and train with an alignment-weight sweep from strict to loose.
4. Record:
   - Unconstrained larger-model gain.
   - Aligned larger-model gain.
   - Frozen-sidecar loss, output error, router flips, and worst-domain regression.

Also apply a function-preserving orthogonal basis change as a unit test.

### Adversarial stress

- Optimize a minimum-norm tap perturbation \(\delta\), with \(\|\delta\|/\|h\|=10^{-3}\), to maximize sidecar damage while constraining base-logit KL below \(10^{-5}\).
- Evaluate tokens in the lowest 1% of router-margin distribution.
- Test rare-domain states, not just average validation loss.

### KILL thresholds

The universal claim dies if there is **no alignment weight** satisfying both:

- At least **20% of the unconstrained growth gain** remains.
- Every frozen sidecar regresses **≤0.01 nats**, with **<1% router flips** on the low-margin stress set.

If strict alignment preserves sidecars but erases >80% of growth gain, or loose alignment breaks them, ship compatibility adapters/spine instead. Any attempt to reuse old KV caches in the new trunk is an automatic ABI failure.

---

## Test 3 — Multi-core additive topology

### Minimal proxy

Using the actual proxy sidecars where available, run:

\[
0,\quad A,\quad B,\quad A+B,\quad A+B+RC,\quad A+B+RC+P.
\]

Train A and B independently. Add a 24-layer mock Reasoning Core whose four projected states feed the four Core0 taps. Compare additive RC against logit fusion/cascade at matched RC FLOPs.

### Adversarial stress

- Force both domain gates active on mixed-domain prompts.
- Search delta signs/scales within the individual clamps for maximum constructive residual interference.
- Test BOS/system masking, long context, and several `R` values.
- Feed high-precision random GUI/3D geometry through the Core0-only path and through a direct structured side channel.

### KILL thresholds

- `A+B` is **>0.01 nats worse than the better of A or B**, or causes **>0.01 nats general-text regression**: independent plug-and-play composition is dead; global aggregation and joint/composition training are mandatory.
- Additive RC recovers **<50% of RC-alone’s reasoning gain**, or loses to logit/cascade routing at matched compute: replace the additive motherboard default.
- Core0-only perception has p95 coordinate error **>0.25 pixel** while the direct structured path passes: Core0 cannot be the sole precision data plane.

---

## Test 4 — Variable-R KV, sidecars, and self-drafting

### Minimal proxy

Implement three cache policies:

1. Missing-KV masking.
2. Last-loop KV reuse.
3. Full-prefix recomputation at the new maximum `R`.

Compare next-token distributions against a clearly defined full-recompute reference.

Then:

- Evaluate an `R=2`-trained sidecar at `R=1,4,8,16`.
- Measure `R=1 → R=8+sidecar-stack` draft acceptance, actual KV allocation, and end-to-end tokens/s.

### Adversarial stress

- Alternate `R=2` and `R=16` on every token for 2K context.
- Activate sidecars and latent spans during the schedule changes.
- Evaluate draft acceptance separately on easy prose, hard reasoning, tool syntax, and sidecar-sensitive tokens.
- Test draft lengths `k=1,4,8`.

### KILL thresholds

- Mask/reuse differs from full recomputation by **KL >10⁻⁴** or **>0.1% top-1 flips**: it is not a transparent implementation of the same model.
- The `R=2` sidecar regresses **>0.01 nats** at any advertised higher `R`: frozen sidecars cannot extrapolate; random-`R` sidecar training is mandatory.
- `R=16` is **>0.01 nats worse than `R=8`** on the target dev mixture: cap the validated range below 16 or redesign halting/training.
- Measured speedup is **<1.05×** over target-only decoding, or acceptance is below the measured break-even point: disable self-drafting for that stack.
- Any separate draft KV allocation disproves literal “zero-VRAM”; report it as **zero additional weight storage**, not zero VRAM.

---

## Test 5 — Perceptual Engrams

### 5A minimal proxy

Build the visual-code hash index on a small natural/synthetic image set. Measure key stability and task retrieval quality under known transformations. Separately benchmark 16,384 cold-cache random gathers against the actual table size with gating included.

### Adversarial stress

- One-pixel and one-patch translations.
- 90° rotations, ±10% scale, lighting/JPEG changes.
- GUI elements at sub-pixel offsets.
- 3D viewpoint changes.
- Audio temporal shifts/speaker/pitch changes for Mimi-like codes.
- Cold LLC/DRAM cache and actual host-to-device transfer.

### KILL thresholds

- Transformed-key useful hit rate falls below **25% of the unshifted hit rate**, or task loss does not beat a no-Engram baseline: raw spatial n-gram hashing is dead; use learned invariant keys.
- End-to-end p99 lookup latency exceeds **50 µs for the claimed 16,384-gather workload**: the `<50 µs` systems claim is false. Report the larger batch/frame latency rather than hiding it in prefill.

### 5B minimal proxy

Train three equally sized tiny flow generators:

1. No external memory.
2. Hash-only prototype bank.
3. Same storage budget, but ANN retrieves `K=4–8` full reference latents read by cross-attention.

### Adversarial stress

- Held-out shape/material/lighting/pose combinations.
- High-frequency checkerboards, text, thin geometry, and fine textures.
- Timesteps near 0, 0.5, and 1.
- Retrieval references with conflicting attributes to expose averaging/copying.

### KILL thresholds

- Hash-only memory improves high-frequency error by **<20% over no-memory**: it is not replacing meaningful generator capacity.
- Reference-latent cross-attention beats hash-only by **≥20% on high-frequency error or ≥10% on validation generation loss at equal memory/latency**: replace hash-only generation memory with retrieval cross-attention.
- Hash-only wins only on training/reference images but not compositional held-out combinations: classify it as memorization/copying, not compositional generation.

---

## Test 6 — INT4 portability and sidecar composition

### Minimal proxy

Create a reference exporter and independently verify:

- Packed integers, scales, zero-points, rotations, and dequantized weights.
- Layer outputs and final logits against a simple reference implementation.
- Greedy tokens on adversarial near-tie prompts.

Train sidecars A and B independently against the same locked INT4 trunk, then evaluate `0/A/B/A+B`.

### Adversarial stress

- Top-2 logit margins below `10⁻³`.
- Long accumulations and activation-outlier channels.
- Every reserved control token.
- MoE router margins near expert ties.
- Group boundaries, Hadamard tails, and 8-wide Engram rows.
- Mixed-domain prompts where both sidecars learn common trunk correction.

### KILL thresholds

- **Any packed-weight or dequantized-value mismatch** against the reference: export is broken.
- For practical portability: **>0.1% greedy-token mismatch** or **>0.01 nats** cross-backend regression fails the release gate. If “bit-exact tokens” is advertised, any mismatch falsifies that wording.
- `A+B` fails to beat the better single sidecar, or regresses general text by **>0.01 nats**: independent sidecar QAT is dead; use common-mode correction plus composition dropout.
- If the full 200–250M-token QAT tail cannot recover to within **0.01 nats** of the BF16 baseline on the complete text/variable-R/latent mixture, “one short universal QAT tail” is falsified.

A GPU-only proxy can falsify the math, but **cannot certify Apple portability**. A native Metal run is mandatory before making that claim.

---

# 4. Immediate action checklist before Phase 2

## A. Freeze a narrower ABI with capability negotiation

Define at least:

```text
BusABIVersion
TrunkWeightHash
TokenizerHash
QuantProfileHash
ExecutionProfile
RequiredCapabilities
TapDescriptor { region, physical_block, loop_selector, pre/post, dtype, layout }
LatentLayout { slot_count, position_map, modality, adapter_hash }
EngramProfile { hash_version, table_hash, boundary_policy }
SidecarManifest { supported_R, taps, quant_hash, gate_policy, delta_budget }
NumericProfile { accumulation, clamp_epsilon, reduction_tolerance }
```

Recommended initial profiles:

- `v1-text-r2`
- `v1-text-r2-int4`
- Optional `v1-text-varR` only after training/validation.
- Optional `v1-latent` only after latent training/validation.

Unknown combinations must fail closed.

## B. Specify the canonical residual-write order now

For each tap:

1. Every writer reads the same base snapshot.
2. Gates are evaluated on that snapshot.
3. Each writer produces its delta independently.
4. Deltas are aggregated in FP32 in a canonical order.
5. Apply a **global** delta clamp:

   \[
   d\leftarrow d\cdot
   \min\left(1,\frac{\rho\,\operatorname{RMS}(h)}
   {\operatorname{RMS}(d)+\epsilon}\right).
   \]

6. Perform one residual add.

Pin BOS/system masking, causal user-turn routing, Engram ordering, and latent ordering. Do not let each implementation choose its own interpretation.

## C. Make KV caches execution-stack-specific

A reusable prefix cache requires identical:

```text
trunk + tokenizer + quant profile + R/tap schedule + latent layout
+ active sidecar hashes/order + relevant gate state + Engram state
```

Any mid-sequence change to sidecars, gates, `R`, or latent layout must invalidate/recompute from the first affected position. Cross-trunk KV reuse is always forbidden.

## D. If continuous latents are a v1 requirement, train them during `5B→20B`

Implement and train the placeholder protocol now:

- Trained sentinel embeddings.
- Layers-0/1 placeholder KV path.
- Post-Prelude adapter replacement.
- Global 1D positions with BOS preserved.
- S3 bypass/reset at latent boundaries.
- Random latent spans and null/masked-slot dropout.
- Auxiliary copy/query tasks that force actual use of latent content.
- Text-only regression monitoring.

If real vision/audio training cannot be included, limit the claim to a **generic experimental interface**. Synthetic latent exposure does not prove future vision losslessness.

## E. If variable `R` is a v1 requirement, train it during Phase 2

- Prefer sequence/block-global `R`; disable per-token halting until a KV policy passes Test 4.
- Give non-zero training exposure to every advertised `R`.
- Preserve enough `R=2` traffic to prevent regression of the current baseline.
- Define loop-aware tap selectors and, if used, loop/R conditioning.
- Train Gen-1 sidecars over the same `R` distribution; Phase-2 trunk exposure alone is insufficient.
- If `R=1` drafting is required, distill/train the `R=1` base path against the high-`R` target and budget a separate draft KV cache.
- Do not advertise `R=16` unless it receives real Phase-2 exposure and passes quality/stability gates.

## F. Replace the growth promise with an implementable compatibility plan

Before freezing sidecar tap IDs:

- Make taps semantic execution events, not physical layer numbers.
- Commit to either a preserved socket spine or per-trunk compatibility adapters.
- Require function-preserving/identity initialization for grown capacity.
- Add sidecar-output and router-behavior distillation to growth training.
- Version every adapter; never silently attach a Gen-1 sidecar to an unvalidated grown trunk.

## G. Lock quantization only after the execution semantics are stable

- Select q4 format/group/rotation by measured A/B, not by cross-platform convenience.
- Keep the public bus basis independent of backend-internal rotations.
- Pin quant hashes in all sidecar manifests.
- Run the QAT tail over the complete text, control-token, variable-R, and latent mixture actually shipped.
- Apply common trunk correction once; train sidecars with composition dropout and `0/A/B/A+B` gates.
- Guarantee bit-exact export/dequantization, then set realistic cross-backend logit/token tolerances.

## H. Keep optional research out of the Core0 freeze blocker

Visual/perceptual Engrams and generation prototype banks do **not** need to be part of Core0 Bus ABI v1. Keep them as versioned Perception-side extensions. The same applies to specialist generation sidecars.

---

## Final freeze call

The three items that genuinely may need to be **baked into Phase-2 training** are:

1. **Latent-slot exposure**, if Claim 1 is to be a real v1 capability.
2. **Variable-`R` exposure and sidecar-compatible loop semantics**, if Claim 4 is to be a real v1 capability.
3. **Final tap/order/normalization conventions**, so all subsequent sidecars train against the same execution function.

Everything else should be handled by versioning, explicit compatibility adapters, and fail-closed manifests.

If there is not time to train and falsify latents or variable `R` now, **remove those promises from v1**. A narrow `Text/R2` ABI that can later gain a v2 extension is far cheaper than a “universal” v1 whose hidden-state and cache semantics invalidate every frozen sidecar.
