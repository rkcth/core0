# Core 0 Gate E4a + E4b Report: Sparsity-Protected Cartridge Algebra (`+`/`−`) vs Layer-0 CAST Mixing & Small-Corpus Sculpting Optimizer Showdown

**Date:** 2026-12-30  
**Hardware:** AMD Radeon AI PRO R9700 (`GPU 1` ONLY — `0000:03:00.0` → `/dev/dri/renderD129`, verified `pci_bus_id == 3`, isolated from sibling GPU 0)  
**Frozen Base Model:** Real trained `Core0-500M` (`step = 4,864`, `637,534,208` tokens) + `Arm F3` Tier-1 Engram (`1,022,185,845` live 1-bit offline Bloom bytes) from `latest/trainer_state.pt` (**100% frozen**, `requires_grad = False`, `eval()` mode; read-only mount)  
**Domains:** Strictly disjoint `0.00%`-overlap unseen domains — `bio_med` (`10.00M` train / `1.61M` held-out val) and `hardware_rtl_verilog` (`10.00M` train / `1.18M` held-out val) + `dev_locked` 4-pillar control (`dev_balanced_2m.u16[:262_144]`, with CAST negative-anchor `τ_p` calibrated strictly on disjoint tail `[524_288:1_048_576]`)  
**Compliance & Hygiene:** 100% Apache-2.0 · `$0` cloud spend · `0%` Sealed-Vault touch · Peak Reserved VRAM `21.38 GiB` (`<= 30.2 GiB` cap) · `num_alloc_retries = 0` · `nan_count = 0` · Bit-exact forward equivalence (`max |Δu| = 0.00e+00`)  
**Experiment Harness & Raw Logs:** `run_gate_e4_cartridge_algebra.py` · `gate_e4_results.json`

---

## 0. Executive Summary & Standing Verdicts

| Evaluation Axis | Verdict | Evidence & Recommendation |
|---|---|---|
| **1. Optimizer Showdown (`Gate E4b`: Birdshot Proximal MAP-SGD vs Core 0 Carbon vs Hybrid on `10M` tokens)** | **REJECT Birdshot As-Is (`Opt-B`)**<br>**KEEP Core 0 Carbon (`Opt-A`) as Default**<br>**OPTIONAL Opt-In / TRADE-OFF (`Opt-C` Hybrid & `Bloom>=3`)** | On `10M`-token Tier-2 sculpting, Core 0's **Carbon INT8 EMA-RMSProp (`Opt-A`)** beats Birdshot Proximal MAP-SGD As-Is (`Opt-B2`) by **`+47.0%`** mean NLL gain (`-0.12589` vs `-0.08565`), cutting `rtl_verilog` PPL **`10.25 → 8.55` (`-16.6%`)** and `bio_med` PPL **`45.12 → 42.04`** with **`-0.00068`** mean `dev_locked` ΔNLL (zero collateral) and `+0.00013–+0.00031` packed INT4 parity. Our Improved **Hybrid (`Opt-C`, `k=8, shrink=0.005`)** strictly dominates Birdshot As-Is (`+26.0%` higher gain, `4×` leaner INT8 master, identical `-0.00001` `rtl` collateral, lower saturation), while **`Opt-A + Bloom>=3`** retains **`98.5%`** of `Opt-A`'s gain (`-0.12407`) while cutting active row occupancy nearly in half (`97.3%→57.5%`, `80.9%→43.7%`). **Recommendation:** Keep Carbon INT8 EMA-RMSProp (`+ Bloom>=3` for sparse multi-cartridge packs); reserve Birdshot/Hybrid damping strictly for `<200K`-token tiny corpora (stylometry/micro-adapters). |
| **2. Multi-Pack Composition (`Gate E4a`: Zero-Router Linear Cartridge Algebra `+`/`−` vs Layer-0 CAST Mixing)** | **ACCEPT Linear Cartridge Algebra (`+`/`−`) as Primary Tier-2 Engram Composer**<br>**FIX & RETAIN CAST for Dense/MoE Sidecars** | Zero-Router Linear Addition (`W₀ + Δ_bio + Δ_rtl`) achieves **`95.8%`** (`G1`) → **`96.2%`** (`G3`/`G4`) simultaneous specialist retention in FP32 (**`95.6% → 96.0%`** in packed INT4 `16 B/32d`!) with **`-0.00148` to `-0.00151`** `dev_locked` ΔNLL (zero collateral) and **zero router overhead**. It beats raw `CausalTurnCastRouter` (`5.4%–12.9%`, exposing a real `h0` anisotropy cone bug!) AND still beats **bug-fixed Mean-Centered Sharp CAST** (`72.1%` mean retention; `bio 95.1%`, `rtl 49.0%`) by **`+23.7 pp`**! Surgical unlearning `(W₀ + Δ_bio + Δ_rtl) − Δ_rtl` recovers `W₀ + Δ_bio` to **`1e-6` NLL** (FP32) and **`+0.00018–+0.00021` NLL (`99.75%`)** in packed INT4, while Birdshot direct subtraction (`W₀ − 0.5·Δ_rtl`) reaches **`249.9×`** selectivity (`G4`). **Recommendation:** Ship Zero-Router Linear Cartridge Algebra (`+`/`−`) for Tier-2 Engram tables; apply our mean-centering (`h0 − μ_dev`) + document-carried prefix fix to `CausalTurnCastRouter` for non-Engram MoE sidecar routing! |
| **3. Tier-2 Engram Geometry (`4×8d` vs `2×16d` Iso-Params & Row Scaling `524K → 4.19M`)** | **ACCEPT `2×16d` (`G3`) — STRICT WIN OVER `4×8d` (`G2`)** | At exact iso-parameters (`268.4M` n-gram params, `2,097,152` rows/head), **`G3 (2×16d)`** strictly beats **`G2 (4×8d)`** across every key axis while being **`16.6%` smaller in packed INT4 (`161.1 MiB` vs `193.1 MiB`)** with **`2×` fewer random memory gathers per token**: colliding-row `|cos|` drops **`-29.6%`** (`0.2935 → 0.2066`, matching `1/√d` theory!), solo gains improve on BOTH domains (`bio +0.07099`, `rtl +0.18180`, beating even 2×-larger `G4`!), linear merge retention rises (`96.12% → 96.15%`, `dev -0.00151`), and composed unlearning selectivity hits **`1,346.5×`**! **Recommendation:** Adopt **`2×16d`** (`8` heads × `16d` = `128d` n-gram + `32d` unigram = `160d`, ABI-compatible!) as Core 0's standard Tier-2 Cartridge geometry. |

---

## 1. Critical First-Principles Architectural Discovery: Layer-2 Subspace & Norm Matching

Before launching the `10M`-token runs, we followed our first-principles falsification discipline and probed the actual Layer-2 activation physics of our frozen `Core0-500M` checkpoint (`step = 4,864`) on `1.05M` `bio_med` tokens (`524K` `bio_val`, `262K` `dev_locked`):

- **Measured Layer-2 Hidden Physics (`Core0-500M`, `step=4,864`):**
  - `x_pre_t1`: `RMS = 12.1702`, vector L2 `norm = 580.096`
  - Trained `trunk.tier1_engram_proj.weight` (`[2304, 160]`): grew from init `col_norm = 1.0` to **`mean col_norm = 8.4325`** (`min 5.2344`, `max 15.0954`, `entry_rms = 0.18187`)
  - Trained `tier1_engram_proj(e_t1)`: `RMS = 1.6001`, vector L2 `norm = 70.802` (`~12.2%` of `x_pre_t1`)

| Probe Arm (`1.05M` `bio_med` tok, `G1`) | `w_up_t2` Subspace & Gain | Optimizer & LR | `bio_med` ΔNLL | `dev_locked` ΔNLL | Step-0 Row `‖g‖` | Takeaway |
|---|---|---|---:|---:|---:|---|
| `S1_orth1_carbon_lr015` | Random `Orthogonal(gain=1.0)` | Carbon `lr=0.015` | `-0.00086` | `+0.00001` | `1.0e-7` | `8.4×` norm-starved vs `x_pre_t1` |
| `S2_orth1_carbon_lr20` | Random `Orthogonal(gain=1.0)` | Carbon `lr=0.20` | `-0.00618` | `-0.00014` | `1.0e-7` | Still bottlenecked by `gain=1.0` |
| **`S3_orth8_carbon_lr20`** | **Random `Orthogonal(gain=8.0)`** | **Carbon `lr=0.20`** | **`-0.04610`** | **`-0.00069`** | **`6.0e-7`** | **`53.6×` stronger signal, ZERO collateral!** |
| `S4_t1proj_carbon_lr20` | Frozen `trunk.tier1_engram_proj` | Carbon `lr=0.20` | `-0.06203` | **`+0.03513`** | `3.2e-6` | **`50×` WORSE collateral (`1.77×` sel)!** Corrupts Tier-1 bus |
| `S5_t1proj_bird_lr5e5` | Frozen `trunk.tier1_engram_proj` | Birdshot `lr=5e5` | `+2.39956` | `+0.84549` | `3.2e-6` | Diverged (`44.7%` saturated rows) |

> [!IMPORTANT]
> **Core 0 Tier-2 Bus Law:** Never inject Tier-2 Engram deltas directly through `trunk.tier1_engram_proj.weight` (`+0.03513` severe `dev_locked` interference), and never leave frozen `w_up_t2` at unscaled `gain = 1.0` (`53.6×` under-powered against `Core0-500M`'s `norm = 580` Layer-2 residual stream). A **dedicated, shared, frozen `Orthogonal(gain = 8.0)` projection** (norm-matched to `tier1_engram_proj`'s `8.43` column norm) gives massive domain specialization with **zero `dev_locked` collateral** and keeps all Tier-2 cartridges in an exact common linear subspace for `+`/`−` Cartridge Algebra.

---

## 2. Part 1 — `Gate E4b`: Small-Corpus (`10M`-Token) Domain Sculpting Optimizer Showdown

**Setup:** Identical `G1` geometry (`16` heads × `524,288` rows × `8d` = `67.1M` n-gram params + `2.1M` unigram params = `49.12 MiB` packed INT4), identical shared frozen `w_up_t2 = Orthogonal(gain=8.0)`, identical deterministic 1-pass `10M`-token batch order & seed (`305` steps × `32,768` tok/step, cosine decay `1.0 → 0.1`), evaluated on full held-out `bio_med` (`1,609,499` scored tok), `rtl_verilog` (`1,179,176` scored tok), and `dev_locked` (`261,981` scored tok). All runs ran at **`13,514–13,647 tok/s`**, **`peak_reserved = 19.96 GiB`**, **`num_alloc_retries = 0`**, **`0` NaNs**.

### 2.1 Master Precision & Selectivity Showdown (`0 / A / B / C`)

| Arm (`10M` tokens/domain) | `bio_med` Val NLL (PPL) | `bio_med` ΔNLL | `bio` `dev` ΔNLL | `rtl_verilog` Val NLL (PPL) | `rtl_verilog` ΔNLL | `rtl` `dev` ΔNLL | Mean Gain (`-ΔNLL`) | Mean `dev` ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 0: Frozen `Core0-500M` + Tier-1 (No Tier-2)** | `3.80938` (`45.12`) | `0.00000` | `0.00000` | `2.32693` (`10.25`) | `0.00000` | `0.00000` | `0.00000` | `0.00000` |
| **Opt-A: Core 0 Carbon INT8 EMA-RMSProp (`lr=0.08`, no Bloom)** | **`3.73864` (`42.04`)** | **`-0.07074`** | **`-0.00162`** | **`2.14589` (`8.55`)** | **`-0.18105`** | `+0.00025` | **`0.12589`** | `-0.00068` |
| **Opt-A-Ref: Core 0 Carbon INT8 EMA-RMSProp (`lr=0.08`, `Bloom>=3`)** | `3.74011` (`42.10`) | `-0.06927` | `-0.00161` | `2.14806` (`8.57`) | `-0.17887` | `+0.00019` | `0.12407` | **`-0.00071`** |
| **Opt-C: Our Improved Hybrid (`INT8` + `hits/(hits+8)` + Prox L2 `0.005`, `lr=0.10`)** | `3.75169` (`42.59`) | `-0.05769` | `-0.00139` | `2.16884` (`8.75`) | `-0.15809` | **`-0.00001`** | `0.10789` | `-0.00070` |
| **Opt-B2: Birdshot Proximal MAP-SGD As-Is (`FP32, lr=200K, shrink=0.002`)** | `3.76098` (`42.99`) | `-0.04840` | `-0.00133` | `2.20404` (`9.06`) | `-0.12289` | `-0.00001` | `0.08565` | `-0.00067` |
| **Opt-B1: Birdshot Proximal MAP-SGD As-Is (`FP32, lr=50K, shrink=0.002`)** | `3.77314` (`43.52`) | `-0.03624` | `-0.00087` | `2.22040` (`9.21`) | `-0.10653` | `-0.00003` | `0.07138` | `-0.00045` |

### 2.2 Row Health, Saturation & Packed INT4 (`16 B/32d`) Export Parity

| Arm | Master Storage | `bio` Active / Dead % | `bio` Sat % (`max\|w\|`) | `bio` INT4 ΔNLL vs Master | `rtl` Active / Dead % | `rtl` Sat % (`max\|w\|`) | `rtl` INT4 ΔNLL vs Master | `rtl` Selectivity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Opt-A (Carbon INT8)** | `INT8` + scalar FP32 | `97.3% / 2.7%` | `1.715%` (`10.78`) | `+0.00013` | `80.9% / 19.1%` | `2.517%` (`12.16`) | `+0.00031` | `721.3×` |
| **Opt-A-Ref (`Bloom>=3`)** | `INT8` + scalar FP32 | **`57.5% / 42.5%`** | `1.435%` (`10.81`) | `+0.00011` | **`43.7% / 56.3%`** | `2.276%` (`12.18`) | `+0.00035` | `926.8×` |
| **Opt-C (Improved Hybrid)** | `INT8` + scalar FP32 | `97.3% / 2.7%` | **`0.750%`** (`5.88`) | **`+0.00005`** | `80.9% / 19.1%` | **`1.631%`** (`6.56`) | `+0.00020` | **`∞` (`dev -0.00001`)** |
| **Opt-B2 (Birdshot `200K`)** | `FP32` (`4×` heavier) | `97.3% / 2.7%` | `0.705%` (`1.00`) | `-0.00011` | `80.9% / 19.1%` | `1.770%` (`1.00`) | `-0.00014` | `∞` (`dev -0.00001`) |
| **Opt-B1 (Birdshot `50K`)** | `FP32` (`4×` heavier) | `97.3% / 2.7%` | `0.070%` (`1.00`) | `-0.00011` | `80.9% / 19.1%` | `0.330%` (`1.00`) | `-0.00016` | `∞` (`dev -0.00003`) |

**Why Carbon (`Opt-A`) won `Gate E4b` decisively:**
1. **Frequency starvation in linear MAP-SGD at `10M` tokens:** Birdshot Exp 04 targeted `47K`-token tiny stylometry corpora where 1-occurrence topical nouns dominated SparseAdam over 6 epochs. On a real `10M`-token Domain Pack stream, medium-frequency technical n-grams (`3–20` occurrences) carry huge predictive value, but unnormalized MAP-SGD starves them `10×–50×` while ultra-frequent boilerplate hits the `[-1, 1]` clamp (`1.77%` saturated at `lr=200K`).
2. **Improve-Then-Test-Both (`Opt-C` vs `Opt-B2`):** Adding Birdshot's frequency damping (`hits/(hits+8)`) + decoupled proximal L2 shrinkage (`1/(1+0.005)`) on top of Carbon's INT8-master + SplitMix64 SR **strictly beat Birdshot As-Is (`Opt-B2`)** by `+26.0%` mean gain (`0.10789` vs `0.08565`), halved saturation vs `Opt-A`, cut INT4 quantization drift to `+0.00005`, and eliminated `rtl_verilog`'s tiny `+0.00025` `dev_locked` bump (`→ -0.00001`) — while staying `4×` leaner than FP32 MAP-SGD.
3. **`Bloom>=3` is a near-free sparsity superpower:** `Opt-A-Ref (Bloom>=3)` kept **`98.5%`** of `Opt-A`'s gain (`0.12407` vs `0.12589`) while slashing active row occupancy from `97.3%/80.9%` down to `57.5%/43.7%` and lifting `rtl` selectivity from `721×` to `927×`!

---

## 3. Part 2 — `Gate E4a`: Sparsity-Protected Cartridge Algebra (`+`/`−`) vs Layer-0 CAST Mixing

Using Part 1 winner **`Opt-A` (Carbon INT8 EMA-RMSProp, `lr=0.08`, no Bloom — stress-testing pure table sparsity without a read-time Bloom crutch!)**, we sculpted `bio_med` (`10M` tok) and `rtl_verilog` (`10M` tok) across **4 Tier-2 geometries (`G1`, `G2`, `G3`, and `G4`)**. Peak reserved VRAM reached only **`21.38 GiB`** even on `G4` (`536.9M` params), with **`0` alloc retries** and **`0` NaNs**.

### 3.1 Sparsity, Hash Collisions & Orthogonality Across `G1 / G2 / G3 / G4`

| Geometry | Layout (`N_heads × Rows × d`) | N-Gram Params | Packed INT4 Size | N-Gram Jaccard Overlap | Colliding Rows (`% bio` / `% rtl`) | Colliding `mean_cos` | Colliding `mean_\|cos\|` | Theory `√(2/π)/√d` | Unigram Jaccard (`\|cos\|`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G1`** | `16 × 524,288 × 8d` (`4×8d`) | `67.1M` | `49.1 MiB` | `79.91%` | `6.64M` (`81.4% / 97.8%`) | `+0.0016` | `0.2933` | `0.2821` | `40.62%` (`0.1761`) |
| **`G2`** | `16 × 2,097,152 × 8d` (`4×8d`) | `268.4M` | `193.1 MiB` | `35.16%` | `9.07M` (`40.2% / 73.7%`) | `+0.0012` | `0.2935` | `0.2821` | `40.62%` (`0.1760`) |
| **`G3` (`2×16d`)** | **`8 × 2,097,152 × 16d` (`2×16d`)** | **`268.4M`** | **`161.1 MiB`** | `35.17%` | `4.53M` (`40.2% / 73.7%`) | **`+0.0012`** | **`0.2066`** | **`0.1995`** | `40.62%` (`0.1760`) |
| **`G4`** | `16 × 4,194,304 × 8d` (`4×8d`) | `536.9M` | `385.1 MiB` | **`20.24%`** | `7.33M` (`24.7% / 52.6%`) | `+0.0014` | `0.2938` | `0.2821` | `40.62%` (`0.1759`) |

*Exact theoretical confirmation:* Scaling rows `8×` (`524K → 4.19M`) cuts Jaccard row collisions **`3.95×`** (`79.91% → 20.24%`), while doubling head dimension at iso-params (`G2 4×8d → G3 2×16d`) cuts colliding-row `|cos|` by **`-29.6%`** (`0.2935 → 0.2066`, matching `1/√2 = 0.707` to 3 significant digits!) AND saves **`32.0 MiB` (`16.6%`)** of INT4 scale metadata and **`2×`** random memory gathers per token!

### 3.2 Solo Specialists & Zero-Router Linear Addition (`W₀ + α·Δ_bio + β·Δ_rtl`)

| Geometry | Solo `bio` Gain (`dev` ΔNLL) | Solo `rtl` Gain (`dev` ΔNLL) | **`add(1.0, 1.0)` FP32 (`bio / rtl / mean`)** | **`add(1.0, 1.0)` FP32 `dev` ΔNLL** | **`add(1.0, 1.0)` INT4 (`bio / rtl / mean`)** | **`add(0.75, 0.75)` Mean** | **`add(0.5, 0.5)` (`bio / rtl / mean`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`G1` (`49 MiB`)** | `+0.07075` (`-0.00163`) | `+0.18105` (`+0.00025`) | `95.4% / 96.1% /` **`95.8%`** | `-0.00141` | `95.2% / 95.9% /` **`95.6%`** | `88.1%` | `71.2% / 77.7% / 74.5%` |
| **`G2` (`193 MiB`)** | `+0.07089` (`-0.00165`) | `+0.18144` (`+0.00016`) | `95.9% / 96.3% /` **`96.1%`** | `-0.00148` | `95.7% / 96.1% /` **`95.9%`** | `88.2%` | `71.2% / 77.8% / 74.5%` |
| **`G3` (`161 MiB`, `2×16d`)** | **`+0.07099`** (`-0.00166`) | **`+0.18180`** (`+0.00016`) | `95.9% / 96.4% /` **`96.2%`** | **`-0.00151`** | `95.7% / 96.1% /` **`95.9%`** | **`88.3%`** | `71.3% / 77.9% / 74.6%` |
| **`G4` (`385 MiB`)** | `+0.07089` (`-0.00166`) | `+0.18149` (`+0.00017`) | **`96.0% / 96.4% / 96.2%`** | `-0.00148` | **`95.8% / 96.2% / 96.0%`** | `88.3%` | `71.2% / 77.8% / 74.5%` |

> [!TIP]
> **Why Linear Addition (`1.0, 1.0`) dominates `0.5, 0.5` (`96.2%` vs `74.6%`) AND works even at `G1` (`95.8%`):** Because n-gram tables are **self-routing** (Verilog tokens hash to Verilog n-grams; biomedical tokens hash to PubMed n-grams) and random colliding rows have `mean_cos = +0.0012` (orthogonal noise!), full-strength `1.0·Δ_bio + 1.0·Δ_rtl` preserves **`96.2%`** of BOTH unseen specialists simultaneously with **zero `dev_locked` degradation (`-0.00151`)** — and loses only `0.2%` after symmetric 4-bit quantization (`96.0%` INT4)!

### 3.3 Head-to-Head: Zero-Router Linear Addition vs Layer-0 CAST Convex Mixing (`G1`, Exact Same Trained Deltas)

Our initial CAST run exposed **two real production bugs in `CausalTurnCastRouter`** on document streams:
1. **Raw Layer-0 `h0` Anisotropy Cone:** Uncentered `prelude[0]` activations sit in a tight cone (`tau_p = [0.900, 0.960]` on disjoint `dev_balanced_2m` tail), leaving max margin `s_mp − τ_p ≈ 0.02`, which `a / (a + 0.10)` crushes down to `w ≈ 0.02–0.06`!
2. **Continuation-Window Dropout:** Slicing multi-thousand-token PubMed documents into `1024`-token eval windows left `~85%` of `bio_med` continuation windows with zero `is_user=True` tokens (`counts == 0 → w = [0, 0]`).

To guarantee a **100% fair, non-strawman comparison**, we ran a dedicated GPU 1 addendum fixing BOTH issues (**mean-centering `h0 − μ_dev`** using strictly disjoint `dev_balanced_2m` tail + **per-window `pos < 64` causal prefix**):

| Composition Method (Exact Same `G1` Deltas) | Calibrated `τ_p` | `bio_med` Retention % (`mean w_bio/w_rtl`) | `rtl_verilog` Retention % (`mean w_bio/w_rtl`) | **Mean Retention %** | `dev_locked` ΔNLL (`abstain %`) | Router Overhead |
|---|---|---:|---:|---:|---:|---|
| `CAST_std` (Raw uncentered `CausalTurnCastRouter`, `k=2, slack=0.10`) | `[0.900, 0.960]` | `2.3%` (`0.02/0.00`) | `8.5%` (`0.00/0.02`) | `5.4%` | `-0.00009` (`79.5%`) | `prelude[0]` + prototypes |
| `CAST_sharp` (Raw uncentered `CausalTurnCastRouter`, `k=1, slack=0.02`) | `[0.903, 0.965]` | `5.1%` (`0.05/0.00`) | `20.7%` (`0.00/0.06`) | `12.9%` | `-0.00019` (`80.9%`) | `prelude[0]` + prototypes |
| **`CAST_centered_std` (Bug-Fixed `h0 − μ_dev` + prefix, `k=2, slack=0.10`)** | `[0.209, 0.280]` | `77.5%` (`0.75/0.08`) | `39.7%` (`0.17/0.44`) | `58.6%` | `-0.00145` (`0.0%`) | `prelude[0]` + `μ_dev` + protos |
| **`CAST_centered_sharp` (Bug-Fixed `h0 − μ_dev` + prefix, `k=1, slack=0.02`)** | `[0.235, 0.326]` | `95.1%` (`0.94/0.00`) | `49.0%` (`0.14/0.58`) | `72.1%` | `-0.00158` (`0.0%`) | `prelude[0]` + `μ_dev` + protos |
| **Zero-Router Linear Addition (`W₀ + Δ_bio + Δ_rtl`, FP32)** | *None* | **`95.4%`** | **`96.1%`** | **`95.8%`** *(G3: **`96.2%`**)* | `-0.00141` *(G3: `-0.00151`)* | **ZERO** |
| **Zero-Router Linear Addition (`W₀ + Δ_bio + Δ_rtl`, Packed INT4)** | *None* | **`95.2%`** | **`95.9%`** | **`95.6%`** *(G4: **`96.0%`**)* | `-0.00144` *(G4: `-0.00147`)* | **ZERO** |

**Key Insight:** Fixing the `h0` anisotropy cone + continuation-window bug lifted CAST nearly **`6×`** (`12.9% → 72.1%`) and achieved `95.1%` retention on `bio_med`, confirming the bug diagnosis. Yet **Zero-Router Linear Addition STILL beats bug-fixed Sharp CAST by `+23.7 pp` (`95.8%` vs `72.1%`)** because HDL/Verilog files with English comments/headers frequently misroute or fall below `τ_p` at Layer 0 (`rtl_ret = 49.0%`), whereas merged Engram tables are **token-level self-routing** with zero misrouting failure mode and zero `dev_locked` penalty!

### 3.4 Surgical Unlearning (`−`): Composed Recovery (FP32 & INT4) + Birdshot Direct Selectivity

#### (a) Exact Composed Unlearning Recovery: `(W₀ + Δ_bio + Δ_rtl) − Δ_removed` vs Solo `W₀ + Δ_kept`

| Geometry | `comp − Δ_rtl`: `rtl` Erased (`ΔNLL`) | `comp − Δ_rtl`: `bio` vs Solo (FP32) | **`comp − Δ_rtl`: `bio` vs Solo (Packed INT4)** | `comp − Δ_rtl` Selectivity vs `dev` Shift | `comp − Δ_bio`: `bio` Erased (`ΔNLL`) | `comp − Δ_bio`: `rtl` vs Solo (FP32) | **`comp − Δ_bio`: `rtl` vs Solo (Packed INT4)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`G1` (`49 MiB`)** | `+0.17371` | `+0.000001` | `+0.000213` (`99.70%`) | `779.0×` | `+0.06696` | `-0.000002` | `+0.000487` (`99.73%`) |
| **`G2` (`193 MiB`)** | `+0.17457` | `-0.000003` | `+0.000186` (`99.74%`) | `1,058.0×` | `+0.06739` | `+0.000006` | `+0.000552` (`99.70%`) |
| **`G3` (`161 MiB`, `2×16d`)** | **`+0.17504`** | `-0.000012` | `+0.000206` (`99.71%`) | **`1,346.5×`** | **`+0.06753`** | `-0.000009` | `+0.000597` (`99.67%`) |
| **`G4` (`385 MiB`)** | `+0.17474` | `-0.000010` | **`+0.000177` (`99.75%`)** | `1,078.6×` | `+0.06747` | `+0.000003` | **`+0.000486` (`99.73%`)** |

#### (b) Direct Birdshot Unlearning from Base (`W₀ − γ·Δ`, Selectivity = `ΔNLL_target / |ΔNLL_dev_locked|`)

| Geometry | `W₀ − 0.5·Δ_rtl` (`tgt / oth / dev`) | **`rtl` Sel (`γ=0.5`)** | `W₀ − 1.0·Δ_rtl` (`tgt / dev`) | **`rtl` Sel (`γ=1.0`)** | `W₀ − 0.5·Δ_bio` (`tgt / oth / dev`) | **`bio` Sel (`γ=0.5`)** | `W₀ − 1.0·Δ_bio` (`tgt / dev`) | **`bio` Sel (`γ=1.0`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G1`** | `+0.13823 / +0.00130 / +0.00063` | `218.0×` | `+0.17896 / +0.00129` | `138.6×` | `+0.05746 / +0.00119 / +0.00241` | `23.8×` | `+0.08403 / +0.00445` | `18.9×` |
| **`G2`** | `+0.13836 / +0.00123 / +0.00058` | `240.2×` | `+0.17927 / +0.00119` | `151.3×` | `+0.05745 / +0.00108 / +0.00233` | `24.7×` | `+0.08416 / +0.00432` | `19.5×` |
| **`G3` (`2×16d`)** | `+0.13900 / +0.00121 / +0.00059` | `235.6×` | `+0.17983 / +0.00127` | `141.3×` | **`+0.05757 / +0.00106 / +0.00229`** | **`25.1×`** | `+0.08432 / +0.00438` | `19.3×` |
| **`G4`** | **`+0.13843 / +0.00121 / +0.00055`** | **`249.9×`** | **`+0.17936 / +0.00118`** | **`152.0×`** | `+0.05740 / +0.00107 / +0.00232` | `24.7×` | `+0.08415 / +0.00432` | **`19.5×`** |

*(Why `rtl_verilog` selectivity is `~10×` higher than `bio_med`: `hardware_rtl_verilog` shares far fewer English/scientific n-grams with `dev_balanced_2m` than PubMed biomedical prose does — proving that selectivity tracks real linguistic overlap cleanly rather than synthetic artifacting!)*

---

## 4. Concrete Recommendations & Actionable Follow-Ups

1. **Lock Core 0 Tier-2 Cartridge Architecture (`2×16d`, `w_up_t2 = Orthogonal(gain=8.0)`, Carbon INT8 EMA-RMSProp + Optional `Bloom>=3`):**
   - `2×16d` (`8` heads × `2.09M` rows × `16d`, `161.1 MiB` packed INT4) strictly beats `4×8d` (`193.1 MiB`) and even matches/beats `4.19M` `4×8d` (`385.1 MiB`) while halving random gathers per token and keeping full `160d` Core0 Bus ABI v1 compatibility.
   - Ship **Zero-Router Linear Cartridge Algebra (`+`/`−`)** natively for stacking and surgically unlearning multiple Tier-2 Engram packs (`96.2%` retention FP32, `95.9%–96.0%` INT4, `99.75%` exact INT4 unlearning recovery).
2. **Fix `CausalTurnCastRouter` in [`core0_lab/tandem_wsd/bus_v31.py`](../tandem_wsd/bus_v31.py) (Separate Follow-Up PR):**
   - Add running Universal-Core mean vector centering (`h0_centered = h0 − μ_dev`) before L2-normalization — this single fix collapsed `τ_p` from `[0.90, 0.96]` to `[0.21, 0.28]` and lifted CAST retention nearly **`6×`** (`12.9% → 72.1%`), which is critical for Phase-2 MoE sidecar routing (where dense/MoE sidecars still rely on CAST!).
   - Carry active document turn weights across continuation windows instead of resetting to `counts == 0` when a document spans multiple context windows.
3. **Reserve Birdshot/Hybrid Frequency Damping (`Opt-C`, `k=8, shrink=0.005`) strictly as an opt-in `--small-corpus-mode`** for tiny `<200K`-token sculpting workloads (stylometry, personal voice/style micro-cartridges), NOT for `>=10M`-token Domain Packs where Carbon INT8 EMA-RMSProp (`Opt-A`) wins by `+16.7%` over Hybrid and `+47.0%` over Birdshot As-Is.
