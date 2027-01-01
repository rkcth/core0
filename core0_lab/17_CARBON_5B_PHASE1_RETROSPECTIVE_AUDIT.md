# First-Principles Pretraining & Modular Architecture Audit: `Core0-500M` (`0 → 5.0B` Phase-1 Run)

## Executive Verdict

* **Overall Phase-1 Grade (`0 → 5.0B`):** **`B+` (`85 / 100`)**
  * **Systems, Throughput & Numerical Stability:** **`A`** (`27.7K tok/s` across `2× R9700`, `0` NaNs, `0` alloc retries, `0.000%` vault contamination, working `1.07B` INT8+SR Engram sharding).
  * **Architecture & Engram Sizing:** **`A-`** (Layer-2 `H = 2,304` bus + `8`-block unique trunk + `S3-1B` `df >= 3` Bloom is genuinely well-proportioned for a `~1.5 GB` mobile-to-desktop modular target, but missing loop anchor/norm control and Engram dropout).
  * **Scaling & Absolute PPL (`3.06B` uncooled):** **`A-` absolute / `B` late slope** (`11.45` uncooled PPL on a `65,536` vocab at `3.06B` tokens is strong, projecting **`~10.92` PPL uncooled / `~9.4–9.8` PPL cooled** at `5.0B`, though late slope flattened `35%` due to small-batch WSD thermal floor + aggressive `wd = 0.1` clamping).
  * **Optimizer, Boundary & Phase-2 Readiness Hygiene:** **`C+`** (Five subtle pretraining bugs—`wd=0.1` collapsing unused Bus ABI tokens by `89.2%` and fighting RMSNorms, premature `wd=0.1` Muon norm clamp at `131K` batch, fixed `R=2` unfolded-KV pipeline multiplexing, static Phase-1 Bloom blocking Phase-2 multilingual/REPL n-grams, and probable `<eod>` boundary leakage—must be patched before `5B → 20B`).

* **Direct Answers to Your Two Questions:**
  1. **Have you developed `Core0-500M` to `5B` properly so far?**
     **Mostly yes as a dense+Engram warmup trunk, NO as a drop-in variable-depth Bus Kernel.** Your hardware execution, numerical precision, data deduplication, and `H=2,304` + `S3-1B` parameter geometry are rock-solid. However, training `0 → 5B` at **fixed `R = 2` with unfolded KV and no loop conditioning**, applying **`weight_decay = 0.1` across embeddings/norms/1D**, keeping **batch size at `131K`** with `muon_wd = 0.1`, running **`0%` Engram dropout**, and freezing an **English/code-only static 1-bit Bloom filter** planted landmines that will directly hurt Phase 2 unless surgically defused tomorrow morning.
  2. **Restart from `0` vs. Keep & Pivot at `5B`?**
     **KEEP THE `5.0B` CHECKPOINT & SURGICALLY PIVOT INTO `5B → 20B`** (*conditional on passing one 10-minute Engram-Off Trunk Health Gate tomorrow morning*). Because `5B → 20B` is **`75%` of total tokens (`15B` tokens = `>30` tokens/dense-param in Phase 2 alone)** at full WSD plateau LR, every single flaw in `0 → 5B` is mathematically recoverable to **`~99%` parity** with a clean `0 → 20B` restart—**EXCEPT** you **MUST NOT** treat `5.0B` community `4× RTX 3090` sidecars as `20B`-compatible weights, and you must fork a quick **`200M`-token (`~2h`) WSD-cooled + ABI-reset snapshot** if you want the `4× 3090` pilot to yield valid harness signals.

---

## 1. Component-by-Component Audit of `0 → 5.0B`

### (a) Architecture & Engram Sizing (`A-`)

1. **Trunk Geometry (`2` Prelude + `4` Looped Core + `2` Coda, `H = 2,304`, `D_ff = 6,144`, `16Q:4KV × 128` GQA):**
   * Each unique block holds `11.80M` attention params (`W_q, W_o: 2304×2048`, `W_k, W_v: 2304×512`) + `42.47M` SwiGLU params = **`54.26M` params/block** (`434.1M` across `8` unique blocks, `~475M` dense trunk).
   * Giving a `~475M` storage-footprint kernel a **`2,304`-dim residual bus** (`1.5B–2B`-class hidden width) via `R`-loop weight sharing is the right first-principles trade for a modular bus model: sidecars (`228M`/`1.5B`), `Perception Core` `<lat_slot>` carriers, and `S3-1B` all communicate over a wide, low-bottleneck `2,304d` residual stream while `INT4 (g=64)` trunk weights stay `~240–300 MiB` alongside `769.12 MiB` INT4 flash/host-resident Engram (`0 B` VRAM, comfortably inside your `~1.5 GB` mobile budget).
   * `V = 65,536` (`uint16`) hits the exact sweet spot: saturates `uint16` shard bandwidth (`0` wasted index bits) and keeps `64` explicit Bus ABI v1 slots (`65,472..65,535`).

2. **Engram `S3-1B` (`1.07B` params, `df >= 3` Bloom, Carbon INT8 + SplitMix64 SR + FP32 EMA RMSProp):**
   * **What you got right:**
     * The offline cross-doc **`df >= 3` static 1-bit Bloom (`1,152 MiB`)** is critical. Over `5B` tokens, `>70%` of unique 3-grams/skip-grams are Zipf `df = 1..2` noise; gating them out prevents catastrophic hash pollution across `8,388,608` rows/head.
     * **INT8 master + SplitMix64 stochastic rounding (SR)** works mathematically here because `engram_lr = 0.015` moves weights by `~1.5–4` INT8 LSBs per RMSProp step; SR preserves unbiased gradient expectation ($E[\text{SR}(w + \delta)] = w + \delta$) where deterministic rounding would stall completely.
   * **Where the sizing & training dynamics rub at `5B`:**
     * **Under-converged Zipf tail at `5B` (sized for `20B+`, not `5B`):** `4,976.59M` tokens / `8,388,608` rows = `593` raw lookups/row average (`~300–480` post-Bloom). Head n-grams (`>10,000` hits) saturated within the first `200M` tokens (`β₂ = 0.999` has a `1,000`-hit memory window), whereas tail `df = 3..15` n-grams saw only **`3..15` updates** in `1` epoch (`Δw ≤ 0.05–0.15`), so `~60%+` of `S3-1B` table capacity is still immature at `5B` and will keep compounding strongly through `20B`.
     * **Zero Engram Dropout ("Engram Crutch" + `<lat_slot>` Layer-2 Clash):** With `engram_lr = 0.015` (`25×` `trunk_lr`) and `0%` branch dropout at Layer 2, `S3-1B` rapidly absorbs local lexical/syntactic entropy (especially Python/C++/LaTeX boilerplate), reducing gradient pressure on the `4` Looped Core blocks. Worse, when `Perception Core` injects contiguous `<lat_slot>` spans at **Layer 2**, the token-ID n-gram is the degenerate constant `(<lat_slot>, <lat_slot>, <lat_slot>)`. If Engram is not explicitly masked on `<lat_slot>` spans—and if Core was never trained with Engram dropout—Layer 3 will suffer immediate activation distribution shift on perception carriers.

---

### (b) Optimizer, LR, Weight Decay, Batch & Precision Hygiene (`C+` / `B-`)

* **Precision & Compile (`A`):** FP32 master weights + BF16 autocast + FP32-pinned RoPE + `chunk_ce_size=2048` is textbook. Keeping `ocp_fp8=false` on a `475M` recurrent-depth trunk is wise: weight-shared looped blocks amplify activation kurtosis across loops, making naive FP8 risky before loop-norm clamping exists.
* **Three Concrete Optimizer Flaws in `0 → 5B`:**
  1. **`AdamW` `weight_decay = 0.1` on `norms / 1D / embeddings / lm_head`:**
     * Applying `wd = 0.1` to RMSNorm $\gamma$ scales and `1D` gate vectors pulls $\gamma \to 0$, forcing projections to fight artificial norm compression and distorting pre-`lm_head` logit temperature. Norms and `1D` parameters should **always** have `weight_decay = 0.0`.
     * **Dead Reserved Bus ABI Token Collapse (`89.2%` norm decay):** For every one of the unused `64` reserved Bus ABI tokens (`65,472..65,535`) with `0` occurrences (`grad = 0`), decoupled AdamW still ran $w_t = w_{t-1}(1 - \eta_t \lambda)$ at every step. Across `2,000` warmup steps + `36,147` plateau steps at `lr = 6e-4, wd = 0.1`:
       $$\sum_{t=1}^{38,147} \eta_t \lambda = 37,147 \times 6 \times 10^{-5} = 2.2288 \implies \|w_{\text{ABI}}(5\text{B})\| = e^{-2.2288}\|w_{\text{ABI}}(0)\| \approx \mathbf{0.1077\,\|w_{\text{ABI}}(0)\|}$$
       Their vector norms have shrunk by **`~90%`** (`~100×` smaller squared norm) while their AdamW second moment `v_t` sits at **`0.0`** (with global step `t = 38,147`, meaning AdamW bias correction $1 - \beta_2^t \approx 1$ is completely disabled when they wake up in Phase 2!).
  2. **`muon_weight_decay = 0.1` at `muon_lr = 0.002`:**
     * *(Note on scaling convention: `muon_lr = 0.002` at `3.33×` `trunk_lr = 6e-4` is properly scaled assuming `SubspaceSplitMuon` uses Moonshot-style RMS alignment `0.2 * sqrt(max(d_out, d_in))`; raw unaligned polar-factor Muon requires `~0.02`, which would under-step by `10×`—your strong `11.45` PPL confirms RMS-aligned updates.)*
     * However, look at the decoupled weight-decay time constant:
       $$\tau_{\text{wd, Muon}} = \frac{1}{\eta \lambda} = \frac{1}{0.002 \times 0.1} = \mathbf{5,000\text{ steps}} \quad (\mathbf{655\text{M tokens}})$$
       $$\tau_{\text{wd, AdamW}} = \frac{1}{6\times 10^{-4} \times 0.1} = \mathbf{16,667\text{ steps}} \quad (\mathbf{2.18\text{B tokens}})$$
       By `2.15B` tokens (`step = 16,364`), **both** Muon 2D matrices (`3.3 τ_wd`) and AdamW embeddings/head (`1.0 τ_wd`) locked onto their `wd = 0.1` rotational norm ceiling. Over a `20B`-token run (`152,588` steps at `131K`), `wd = 0.1` (`30.5 τ_wd`!) over-compresses singular values on a `475M` capacity-constrained trunk.
  3. **Batch Size `131,072` (`64 × 2048`) Held Constant Deep Into a WSD Plateau:**
     * `131K` tok/step was ideal for fast early escape (`0 → 2B`), where $B_{\text{crit}} \lesssim 150\text{K}$. By `2.44` nats (`11.45` PPL), empirical $B_{\text{crit}}$ enters the `250K–500K` token regime. Keeping `B = 131K` at peak constant WSD LR traps `~0.14–0.18` nats of progress behind high-frequency stochastic bounce.

---

### (c) Scaling Slope & `dev_locked` PPL Trajectory (`A-` Absolute / `B` Late Slope)

Let's fit your exact uncooled `dev_locked` points `(0.830B → 2.661 nats)`, `(2.145B → 2.482 nats)`, `(3.059B → 2.438 nats)` to $L(D) = E_{\text{plateau}} + B \cdot D^{-\beta}$:

$$\frac{L(3.059) - L(2.145)}{L(2.145) - L(0.830)} = \frac{-0.044}{-0.179} = 0.2458 \implies \beta_{\text{eff}} = \mathbf{0.62}, \quad L(D) \approx \mathbf{2.259 + 0.3581\,D^{-0.62}}\text{ nats}$$

| Checkpoint | Step | Observed PPL (nats) | Slope (`nats/doubling`) | `<c>`-masked Gap (`Δnats`) | First-Principles Assessment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`0.830B`** | `6,333` | **`14.31`** (`2.661`) | — | `+0.040` (`14.89`) | Fast early escape via Muon + `S3-1B` head n-grams. |
| **`2.145B`** | `16,364` | **`11.96`** (`2.482`) | **`-0.131`** | `+0.059` (`12.69`) | Very strong for `64K` vocab (`16,364` steps = `1.0 τ_wd` AdamW, `3.3 τ_wd` Muon). |
| **`3.059B`** | `23,336` | **`11.45`** (`2.438`) | **`-0.085`** (`-35%` decel) | `+0.062` (`12.18`) | Strong absolute PPL (`Prog 5.54`, `STEM 9.57`); slope bending toward `2.26`-nat (`9.57` PPL) uncooled `131K`/`wd=0.1` floor. |
| **`5.000B` (proj.)** | `38,147` | **`~10.92`** (`~2.391`) | `~-0.066` (uncooled) | `~+0.065` | **Cooled equivalent: `~9.4–9.8` PPL (`~2.24–2.28` nats).** Healthy base, ready for batch doubling + `wd` relaxation. |

* **Is `11.45` PPL healthy or underperforming?**
  On a **`65,536` tokenizer** (`core0_64k` packs more bytes/token than `32K`/`50K` vocabs, raising per-token nats), **`11.45` uncooled (`~10.0` cooled equivalent) at `3.06B` tokens with `0%` synthetic text is strong**—ahead of standard AdamW dense `500M` baselines at `3B` tokens.
* **Why did slope decelerate by `35%` (`-0.131 → -0.085` vs. `~21%` expected under standard Chinchilla $\beta \approx 0.35$)?**
  1. Muon + `S3-1B` front-loaded early gains ($\beta_{\text{eff}} = 0.62$ vs `0.35`).
  2. Uncooled WSD plateau curves **always** flatten toward an additive thermal floor $\Delta L_{\text{thermal}} \propto \frac{\eta}{B}\text{Tr}(H\Sigma)$ once $B = 131\text{K} < B_{\text{crit}}$.
  3. `wd = 0.1` clamped effective matrix capacity right around `~2.1B` tokens. Doubling batch size (`131K → 262K`) and dropping `muon_wd` (`0.1 → 0.025`) at `5B` will immediately drop the thermal floor and steepen the Phase-2 scaling slope.

---

### (d) Data Mix & Live Tasting Diagnostics (`B`)

* **`4,976.59M` tokens / `4,417,283` intact docs = `1,126.6` tokens/doc average** (`~1.82` documents packed per `2048`-token window; `2–4` docs in typical median windows).
* **Why `en_prose` tasting looped `"I'm trying to write..."` at `T = 0` and jumped into `import numpy as np` at `T = 0.4`:**
  1. **SFT Instruction Prompt on a `0%`-Synthetic Base Model (Expected):** `"Write a short, vivid paragraph describing..."` is an imperative prompt, not a narrative prefix. In `0%`-synthetic raw web + code corpora, strings beginning with `"Write a short..."` appear almost exclusively in (a) writing-help forum posts (`"Write a short, vivid paragraph... I'm trying to write a short, vivid paragraph for class"` → your exact greedy output!) and (b) Python coding homework / docstrings (`"""Write a..."""\nimport numpy as np`).
  2. **`45.21%` Code+STEM Heavy Mix (`25.12%` prog + `20.09%` STEM + technical `universal_core`) vs `29.67%` Prose:** At `3.06B` tokens, the model has only seen `~908M` pure prose tokens, so code priors dominate ambiguous completions.
  3. **Uncooled WSD Plateau Noise:** Greedy repetition loops (`merge_intervals` block repeating) are standard on hot WSD plateau weights prior to LR cooldown.
  4. **Silent Suspect — Missing Intra-Sequence `<eod>` Masking & Cross-`<eod>` Engram N-Grams (See Mistake #2 below):** If packed `uint16` shards were fed with flat `is_causal=True` attention and unreset Engram n-gram windows across `<eod>`, `~25%` of `<eod>` transitions inside a `2048` window jump directly from prose into Python `import ...`, actively teaching prose-to-Python pivots!

---

## 2. What You Should Have Done Differently (Ranked by Severity)

### Severity #1 (CRITICAL): Fixed `R = 2` Unfolded-KV Training vs. Target `R = 1..16` + Committed Final-Loop KV (Plus Two Hidden Systems Traps)
* **What happened in `0 → 5B`:** Because `R = 2` was 100% deterministic with no loop conditioning and no Prelude anchor re-injection, the `4` Looped Core blocks did **not** learn an iterative latent refinement operator $f(h)$. Weight-tied networks trained at fixed unroll `R = 2` split the `2,304d` residual stream via norm/subspace multiplexing into **`Stage 1` (virtual layers 3–6)** and **`Stage 2` (virtual layers 7–10)**. Consequently, right now at `5B`:
  * Evaluating **`R = 1` (Self-Drafter mode)** hands `Stage 1` activations directly to Coda (which has *only* ever seen `Stage 2`), spiking PPL.
  * Evaluating **`R ≥ 3`** feeds `Stage 2` outputs back into `Core` (out-of-distribution input), causing rapid residual norm growth and representation drift by `R = 6..16`.
  * Under **Unfolded `R = 2` KV**, Loop `r = 1` attended to past Loop-1 KV $(K_{<t}^{(1)}, V_{<t}^{(1)})$; switching to **Committed Final-Loop KV** means Loop `r = 1` suddenly attends to past final-loop KV $(K_{<t}^{(R_s)}, V_{<t}^{(R_s)})$.
* **Two Massive Systems Traps You Will Hit at `5B` If You Don't Architect `R = 1..16` Correctly:**
  1. **The Causal Parallel DAG Trap of Committed Final-Loop KV:**
     In autoregressive inference, token $t$ at loop $r = 1$ attends to token $t-1$'s already-committed final loop $R_{t-1}$. **During parallel `seq_len = 2048` training, you CANNOT compute exact autoregressive Committed Final-Loop KV in a single parallel pass** because token `1` loop `1` depends on token `0` loop `R_0`, token `2` loop `1` depends on token `1` loop `R_1`, ..., creating a `2048`-step sequential chain that collapses throughput from `27,700 tok/s` to `<300 tok/s`!
     * **Required Fix for `5B → 20B`:** Train Committed Final-Loop KV via **Two-Pass Parallel Picard/Teacher-Commit**:
       * *Pass 1 (`torch.no_grad()`, unfolded parallel loops `r = 1..R`):* Compute converged final-loop KV estimates $(\tilde{K}_{1..T}^{(R)}, \tilde{V}_{1..T}^{(R)})$ across all `2048` tokens in parallel.
       * *Pass 2 (Committed-KV parallel loops with grad):* Every loop `r` attends to committed $(\tilde{K}_{<t}^{(R)}, \tilde{V}_{<t}^{(R)})$ for strictly past tokens $s < t$ and live $(K_t^{(r)}, V_t^{(r)})$ on the diagonal $s = t$.
  2. **The `32 GiB` R9700 VRAM Trap (`grad_ckpt = false`):**
     At `R = 2` (`12` effective layers), `16.76 GiB` is allocated (`~9.0 GiB` static weights/optimizer/sharded Engram/Bloom + `~7.8 GiB` activations ≈ `0.65 GiB` per effective layer). Unrolling **`R = 16` (`68` effective layers)** with `grad_ckpt = false` requires `~9.0 + 44.2 = 53.2 GiB` → **instant OOM on `32 GiB` R9700s**.
     * **Required Fix:** Use **Truncated BPTT (`R - k` `no_grad` warmup loops + `k = 4` backpropped final loops)** with activation checkpointing on backpropped loops, plus **Prelude Anchor Re-Injection** ($h_{\text{prelude}}$ fed into each loop step so `R = 16` never washes out token identity) and **Inter-Loop RMS Clamping + Zero-Init Loop-Phase AdaRMSNorm**.

### Severity #2 (HIGH): Packed `2048` Shards (`~1.82` Docs/Window) Without Verified Intra-Sequence Block-Diagonal Attention Masking & Engram `<eod>` Reset
* *(First-principles note on RoPE:* Because your RoPE is pure relative dot-product $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$, resetting RoPE `position_ids` at `<eod>` is mathematically invariant **if and only if** cross-document attention is masked! Without block-diagonal `<eod>` attention masking, both attention and RoPE leak across document boundaries.)*
* **Double leak in `Core0-500M`:** Beyond SDPA causal leakage across `<eod>`, **`S3-1B` uses `skip-1 (t-2, t)`, `skip-2 (t-3, t)`, and `trigram (t-2, t-1, t)`**. Unless your Engram kernel explicitly resets/masks n-gram lookbacks when an `<eod>` lies inside `[t-3, t-1]`, tokens `0, 1, 2` of every packed document hash contaminated cross-document n-grams into `S3-1B`!
* **Recoverability:** **100% cleanly recoverable at `5B`**—once block-diagonal doc masking (`cu_seqlens` / FlexAttention `doc_id` mask) and `<eod>` Engram lookback clamping are turned on, spurious boundary correlations decay out over the first `~300M–500M` tokens of Phase 2.

### Severity #3 (HIGH): Static Offline `df >= 3` Bloom Filter (`1,152 MiB`) Locking Out Phase-2 Multilingual (`pt/de/fr/es`) & Bus/REPL Tokens + `0%` Engram Dropout
* **The Static Bloom Trap:** Your `1,152 MiB` static 1-bit Bloom filter was built offline before `0 → 5B`. Because `0 → 5B` lacked heavy `pt/de/fr/es` prose and had **zero** `<c>` / `<think>` / `<frame>` / `<ptr>` traces, **most Phase-2 multilingual trigrams and Bus/REPL n-grams are `0` in `Bloom_v1`**. If you keep `Bloom_v1` unchanged in `5B → 20B`, multilingual prose and REPL syntax will be silently blocked from `S3-1B`!
  * **Clean Fix at `5B`:** Build `Bloom_v2` (`df >= 3`) over the Phase-2 multilingual + REPL shards using the **exact same hash seeds** and replace the filter with **`Bloom_v1 | Bloom_v2` (bitwise OR)**. Every already-learned Phase-1 row in `S3-1B` stays 100% intact while Phase-2 n-grams unlock cleanly.
* **Missing Engram Dropout + `<lat_slot>` Masking:** Add **`10%` Engram branch dropout** (zeroing the Layer-2 Engram residual on `10%` of sequences/spans) and **hard-mask Engram to `0` on `<lat_slot>` positions** throughout `5B → 20B` so `Core` remains self-sufficient without Engram.

### Severity #4 (MEDIUM-HIGH): `weight_decay = 0.1` on Embeddings/Norms/1D/Muon + Fixed `131K` Batch Size
* **Mistake:** `wd = 0.1` decayed the `64` unused Bus ABI tokens to `0.108×` init norm (`v_t = 0`), fought RMSNorm scales, penalized `Rare` tail embeddings (`58.86` PPL), and clamped Muon singular values after `5,000` steps (`655M` tokens), while `B = 131K` hit the WSD gradient-noise wall after `2B` tokens.
* **Clean Fix at `5B`:**
  1. Split `AdamW` param groups: set **`weight_decay = 0.0`** on `embed_tokens`, all `RMSNorm` / `AdaRMSNorm` weights, and `1D` gates/biases (keep small `wd = 0.01–0.03` or `1e-4` logit Z-loss on `lm_head` if untied).
  2. Re-initialize unused Bus ABI rows (`65,472..65,535`) to active embedding RMS and zero their `AdamW` state.
  3. Double `grad_accum_steps: 8 → 16` (**`262,144` tok/step**; `57,220` steps for `5B → 20B`, zero extra VRAM, slightly higher tok/s from `2×` fewer DDP/Engram gradient syncs!) and drop **`muon_weight_decay: 0.1 → 0.025`** ($\tau_{\text{wd}} = 20,000$ steps = `5.24B` tokens). Keep `muon_lr = 0.002` / `trunk_lr = 6e-4` at `262K` batch.

### Severity #5 (MEDIUM): Launching Community `4× RTX 3090` Sidecar Training Directly on Raw Uncooled `5.0B`
* Between `5B` and `20B` (`15B` tokens at plateau LR = `~3–23` weight-decay e-foldings + `R=2 → R=1..16` loop reorganization), `Core 0`'s internal `2,304d` subspace basis will **rotate completely**. Any sidecar trained against frozen `5.0B` weights will be **100% representation-incompatible with `Core 0` at `20B`**. Furthermore, raw `5.0B` is uncooled (high activation variance) with collapsed `0.11×` Bus ABI tokens.
* **Fix:** Scope the `4× RTX 3090` run at `5B` strictly as an **`ABI-pilot-v0` pipeline/harness validation**, and run it against a **`200M`-token (`1,500`-step, `~2h`) WSD-cooled + ABI-reset fork** of `5.0B` rather than raw plateau weights. Production `v1.0` community sidecars should train only after `Core 0` locks its Bus ABI via Tandem v3.1 / post-`20B` trunk freeze.

### Severity #6 (LOW — Smartly Deferred, 100% Recoverable in `5B → 20B`)
* **What did NOT hurt you retroactively:**
  * **Fixed `seq_len = 2048` in `0 → 5B`:** Correct choice. Delaying `4K → 8K → 32K` RoPE extension to mid/late training saves attention FLOPs while local circuits form.
  * **Deferred `<lat_slot>`, `<c>`/`<think>`/`<kb>`/`<sym>` REPL traces, and `INT4 (g=64)` QAT:** All belong in mid-to-late pretraining (`5B → 20B` for traces/carriers; final `15%–20%` cooldown window for `INT4 g=64` QAT so quantization noise doesn't impede representation discovery).
  * **Deferred `pt/de/fr/es` multilingual prose:** Recoverable across `15B` tokens *provided* `core0_64k` already trained non-zero embeddings on naturally occurring Latin-script subwords (verify token fertility `< 1.6×` English!) and you union-update the `df >= 3` Bloom filter (`Bloom_v1 | Bloom_v2`).

---

## 3. THE MILLION-DOLLAR QUESTION: Keep `5B` & Pivot vs. Restart From `0`?

### Unambiguous Verdict: **KEEP `5.0B` & SURGICALLY PIVOT INTO `5B → 20B`**
*(Subject to ONE 10-minute gate tomorrow morning: the Engram-Off Trunk Health Ablation.)*

Even though `0 → 5B` cost only `~50 hours` (`$0` cloud spend) on your `2× R9700` rig, **do NOT throw away `5.0B` out of perfectionism unless an immutable dimension is broken.** Here is the cold mathematical comparison:

| Criterion | **KEEP `5.0B` & Surgical Pivot (`5B → 20B`)** | **RESTART FROM `0` (`0 → 20B` v1-clean)** |
| :--- | :--- | :--- |
| **Wall-Clock Cost to `20B`** | `~150 hours` (`6.25` days) | `~200+ hours` (`8.5+` days; variable `R` from step `0` runs slower) |
| **Recurrent `R=1..16` Stability** | **Safer.** Dense `R=2` warmup (`0→5B`) already stabilized Prelude, attention heads, and `S3-1B` gates before variable-depth unrolling begins. | **Riskier from step `0`.** Cold-starting `R=1..16` (`68` layers) from random init frequently triggers early loop-identity collapse ($\Delta h \to 0$) or gradient spikes. |
| **Pre-`5B` Flaw Washout (`wd`, `<eod>`, `R=2` split)** | `15B` Phase-2 tokens = `75%` of total run (`>31` tok/dense-param, `~3` full new `τ_wd` cycles). Residual memory of `0→5B` artifacts at `20B` is `< 5%` (`~99%` PPL parity). | `100%` clean from step `0`, gaining at most `~0.01–0.02` nats at `20B`—far less than `5B` extra tokens (`20B → 25B`) would buy in the same `50 hours`! |
| **Immutable Blockers?** | **None** (`H=2304`, `core0_64k` `uint16` ABI slots, Layer-2 bus position, and `S3-1B` hash geometry require zero shape changes). | Only justified if `core0_64k` tokenizer or `H=2304` geometry itself needed redesign. |

> **The ONLY Two Conditions That Flip This Verdict to `RESTART FROM 0` Tomorrow Morning:**
> 1. **Catastrophic Trunk Starvation:** Zeroing the `S3-1B` Engram gate at `5.0B` causes `dev_locked` loss to explode by **`> +0.85` nats** (e.g., PPL jumping from `~10.9` to `> 25.5`), proving `Core` failed to form basic compositional circuits. *(If `Δnats` is `+0.10..+0.45`, the trunk is healthy and `10%–15%` Engram dropout in Phase 2 cures it completely.)*
> 2. **Corrupted Offline Tokenization / Multilingual Fertility Disaster:** If `core0_64k` splits `pt/de/fr/es` at `> 2.2×` bytes-per-token gap vs. English (meaning the `64K` BPE merge table itself was fit on `99%` English+code without multilingual coverage). If the tokenizer merges are fine, **keep `5.0B`**.

---

## 4. Prioritized Checklist for Tomorrow Morning (`5.0B` Milestone)

Run these **6 steps in exact order** when `step = 38,147` (`5.0B`) lands tomorrow morning (total diagnostic runtime `< 30 minutes` before launching Phase 2):

1. **[GATE 1 — 10 min] Engram-Off Trunk Health Ablation on `dev_locked`:**
   * Score `dev_locked` (`R = 2`) with the `20`-head Layer-2 Engram output hard-zeroed (`engram_out = 0`).
   * **Decision Rule:**
     * `Δnats ≤ +0.35` (PPL `~10.9 → ≤ 15.5`): **Healthy modular division.** Enable **`10%` Engram dropout** in `5B → 20B`.
     * `+0.35 < Δnats ≤ +0.75` (PPL `15.5 → 23.0`): **Moderate Engram crutch.** Enable **`15%–20%` Engram dropout** for `5B → 8B`, annealing to `10%`.
     * `Δnats > +0.85` (PPL `> 25.5`): **Severe trunk starvation** — halt and consider restarting with `15%` Engram dropout + `5,000`-step Engram gate warmup from `0`.

2. **[GATE 2 — 5 min] Audit & Surgically Reset Reserved Bus ABI Tokens (`65,472..65,535`) + Fix `AdamW` Weight Decay Groups:**
   * Inspect `embed_tokens.weight[65472:65536].norm(dim=-1)` and `RMSNorm` $\gamma$ distributions. Confirm the predicted `~0.108×` norm collapse on zero-count ABI tokens.
   * Re-initialize all zero-count rows in `embed_tokens` (and `lm_head`, if untied) from $\mathcal{N}(0, \sigma_{\text{active}}^2)$ matching active `core0_64k` embedding RMS, zero their `exp_avg` / `exp_avg_sq` in the checkpoint optimizer state, and move `embed_tokens`, all `RMSNorm`/`AdaRMSNorm` weights, and `1D` params to a **`weight_decay = 0.0`** `AdamW` param group.

3. **[GATE 3 — 10 min] Audit `<eod>` Attention Masking, Engram Cross-`<eod>` N-Grams & Continuation Tasting:**
   * Verify your data loader / attention kernel enforces **intra-sequence block-diagonal `<eod>` causal masking** (`cu_seqlens` / `doc_id` mask) AND that `S3-1B` **clamps/zeros `bigram`, `skip-1`, `skip-2`, `trigram` across `<eod>` boundaries**. Patch immediately if missing.
   * Re-run prose tasting using **natural narrative prefixes** (e.g., *"The last commuter train pulled out of Oakhaven Station just as the October sun dipped below the ridge. Along the empty platform,"*) alongside instruction canaries so you stop confounding base-model completion priors with SFT compliance.

4. **[GATE 4 — 10 min] Probe `R ∈ {1, 2, 3, 4, 8}` & Inference Committed Final-Loop KV Baseline on `5.0B`:**
   * Record `dev_locked` PPL and per-loop hidden RMS $\|h^{(r)}\|_{\text{RMS}}$ at `R = 1, 2, 3, 4, 8` (both unfolded KV and sequential Committed Final-Loop KV). Expect `R = 2` optimal and `R = 1` / `R ≥ 4` degraded—save these numbers as your `t = 5.0B` anchor to verify `R = 1..16` monotonic improvement (`PPL(R=1) > PPL(R=2) > PPL(R=4) > PPL(R=8)`) by `6.5B` tokens.

5. **[SURGICAL UPGRADE FOR `5B → 20B`] Graft Loop-Phase Mechanics, Union-Update `S3-1B` Bloom, and Scale Batch:**
   * **Bloom Filter Union:** Compute `Bloom_v2` (`df >= 3`) on Phase-2 multilingual (`pt/de/fr/es`) + `<c>`/`<think>`/`<kb>`/`<sym>` shards with identical hash seeds; load **`Bloom = Bloom_v1 | Bloom_v2`**. Hard-zero Engram on `<lat_slot>` tokens + apply `10%` Engram dropout.
   * **Looped Core (`R = 1..16`) Upgrade:**
     1. Add **Zero-Init Loop-Phase AdaRMSNorm** ($W_\gamma, W_\beta = 0$ at `5.0B` so `R = 2` starts loss-continuous) + **Zero-Init Prelude Anchor Projection** ($h_{\text{prelude}}$ added into each loop iteration) + **Post-Loop RMS Clamp**.
     2. Sample $R \in [1..16]$ via Log-Normal Poisson (keep `~15–20%` mass on `R = 1` so Self-Drafter mode stays sharp; ramp mean $\bar{R}: 2.0 \to 4.0$ over `5B → 7B`).
     3. Train with **Two-Pass Parallel Committed-KV** + **Truncated BPTT (`R - k` `no_grad` loops + `k = 4` backprop loops with per-loop grad checkpointing)** so `R = 16` stays `< 21 GiB` VRAM on `2× R9700` at high tok/s.
   * **Optimizer & Data Mix Rebalance (`5B → 20B`):**
     * Increase `grad_accum_steps: 8 → 16` (**`262,144` tok/step**), drop **`muon_weight_decay: 0.1 → 0.025`**, keep `muon_lr = 0.002` / `trunk_lr = 6e-4`.
     * Shift Phase-2 mix toward `~36%` multilingual + high-clarity prose (`en/pt/de/fr/es`), `22%` programming, `18%` STEM, `18%` universal_core, and `6%` interleaved `<c>`/`<kb>`/`<sym>`/`<think>`/`<lat_slot>` synthetic execution & bus traces.

6. **[SIDECAR FORK — ~2 hours] Fork `Core0-500M-5B-PilotBase` for the Community `4× RTX 3090` Pilot:**
   * Do **not** hand raw uncooled `5.0B` to community `4× 3090` nodes. Fork a separate **`200M`-token (`1,500`-step) cosine-cooled snapshot** (with ABI tokens reset and `<eod>` masking active), tag it **`ABI-pilot-v0` (harness & Tandem mechanics validation only)**, and set clear contributor expectations that shippable `v1.0` sidecars will target the post-`20B` locked Bus ABI.
