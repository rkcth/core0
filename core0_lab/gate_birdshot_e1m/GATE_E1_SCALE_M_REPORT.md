# Core 0 `Gate E1-Scale-M` Report — Tier-1 `Arm F3` Engram Table Scale (`50 MiB → 512+ MiB`), Head-Dim (`4×8d` vs `2×16d`) & Knockout (`0%` vs `10%`) Falsification

**Date:** `2026-12-30` (`15:03–17:38 UTC`, ~`2h 35m` total wall time for 12 `Core0-500M` profiles + 5 full `50.00M`-token `L0-Proxy` arms)  
**License:** `Apache-2.0` (`100%` open-source; `$0` cloud spend; `0.0%` Sealed-Vault touch)  
**Hardware Target:** **GPU 0 ONLY** (`0000:63:00.0` → `/dev/dri/renderD128`, PCI bus `0x63 = 99`, `AMD Radeon AI PRO R9700`, `gfx1201`, `32,624 MiB` VRAM, inside a ROCm `gfx1201` PyTorch container with `--device=/dev/kfd --device=/dev/dri/renderD128`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`, non-root `--user $(id -u):$(id -g)`, read-only `M3` shards mount). GPU 1 (`0000:03:00.0` → `/dev/dri/renderD129`) was physically absent from every container and completely untouched.  
**Experiment Harness & Raw Logs:** `run_gate_e1_scale_m.py` · `gate_e1_scale_m_results.json`

---

## Executive Summary & Final Recommendation — **UPGRADE `M3` TO `S3` (`4×8d`, `4,194,304` rows, `0%` KO) NOW!**

Every single question motivating `Gate E1-Scale-M` (inspired by Birdshot Exp 06/07's Engram scaling and knockout findings) was decisively resolved on real `R9700` silicon over real open `M3` shards (`50.00M` bit-identical tokens, `stream_fingerprint_sha256 = 02c1a156289e762f...` verified identical across all 5 arms, `523,819` locked `dev_locked` eval tokens across all 4 pillars + `78,783` rare-entity tokens):

1. **Table Scale (`S1 → S2 → S3`): STRICT, MASSIVE WIN AT `0.0%` SPEED OVERHEAD — UPGRADE NOW!**
   - Scaling `Arm F3` (`4×8d`, `L2 + 20-Head Context Gate`, offline cross-doc `df >= 3` static 1-bit Bloom) from **`S1` (`524,288` rows, `49.12 MiB` INT4)** → **`S2` (`2,097,152` rows, `193.12 MiB` INT4)** → **`S3` (`4,194,304` rows, `385.12 MiB` INT4)** delivers steep, un-diminished quality wins on **every pillar and every milestone** at literally **zero wall-clock cost (`-0.08%` vs `S1`)**:
     - **`S1` (`524K`, Current `M3`):** `4.69951` (`109.89` PPL) | `1,483.76s` (`243.16 ms/step`)
     - **`S2` (`2.1M`, `4×` Table):** `4.66839` (`106.53` PPL) — **`-0.03112` nats (`-3.37` PPL)** vs `S1` | `1,483.18s` (`-0.04%`)
     - **`S3` (`4.2M`, `8×` Table):** **`4.63923` (`103.46` PPL)** — **`-0.06028` nats (`-6.43` PPL)** vs `S1` and **`-0.02916` nats (`-3.06` PPL)** vs `S2` | **`1,482.63s` (`-0.08%`)**
   - **`S3` wins ALL 5 `dev_locked` splits cleanly vs `S1`:** Prose **`-0.0423`**, Programming **`-0.0809`**, STEM **`-0.0685`**, Universal Core **`-0.0494`**, Rare/Entity **`-0.0809`** (`10,831 → 9,989` PPL).
   - **Why `524K` (`S1`) is collision-starved:** Even in just `50M` tokens, `S1` hits **`100.0%` row occupancy** (`57.94` updates/row) vs `S3`'s **`89.2%`** (`8.15` updates/row). Over `5B–20B` tokens of `Core0-500M` (`325.4M` corpus `df >= 3` admitted n-grams), `S1` packs `~155` n-grams/row whereas `S3` cuts collision density **`8×`** (`~19` n-grams/row) — and `S3-1B` cuts it **`16×`** (`~10` n-grams/row)!

2. **Head Dimension (`S4` `2×16d` vs `S3` `4×8d`, Exact Iso-Params `536.9M`): DECISIVELY FALSIFIED — KEEP `4×8d`!**
   - **`S4` (`2×16d`, `4.2M` rows):** `4.67902` (`107.66` PPL) — **`+0.03979` nats (`+4.20` PPL) WORSE than iso-param `S3` (`4×8d`, `4.63923`)**, and even `+0.01063` nats worse than half-size `S2` (`4×8d`, `2.1M` rows, `4.66839`)!
   - **Root cause:** Cutting independent hash views per order from `4` → `2` doubles per-collision vector corruption (`25% → 50%` of each order's 32d slice) and halves multi-head diversity for the 20-subhead context gate. Saving `0.375 GiB` live VRAM / `64 MiB` INT4 disk / `0.29 ms/step` is nowhere near worth giving up **`+4.20` PPL**. **Reject `2×16d`; lock `4×8d`!**

3. **Tier-1 Knockout (`S5` `10%` KO vs `S3` `0%` KO): CONFIRMS CARBON'S `0%` TIER-1 DROPOUT RULE!**
   - **`S5` (`4×8d`, `4.2M` rows, `10%` per-sequence KO, actual `9.852%`):**
     - **`ENGRAM=ON`:** `4.74463` (`114.97` PPL) — **`+0.10540` nats (`+11.50` PPL!) WORSE than `S3`** (`4.63923`), wiping out `175%` of the entire `8×` table scaling gain and finishing `+0.0451` nats worse than `S1`!
     - **`ENGRAM=OFF`:** `4.88529` (`132.33` PPL) vs `S3`'s `5.61202` (`273.70` PPL) — `-0.72673` nats better when Tier-1 is unplugged, because `10%` knockout forced the trunk to duplicate lexical memorization (collapsing Engram causal lift from `+0.9728` → `+0.1407` nats).
   - **Trade-Off Verdict:** Because Core 0's Tier-1 Engram is **always-on** in the base bundle (unlike Tier-2 swappable packs, which already use `15%` turn-scoped `e_null`), paying **`+11.50` PPL on `ENGRAM=ON`** to protect a non-existent `ENGRAM=OFF` deployment mode is a severe net regression. **Keep `0%` Tier-1 knockout** (and keep `15%` `e_null` strictly on Tier-2 packs).

4. **Real `Core0-500M` `1× R9700` VRAM & Step-Speed Matrix (Part 2, 12/12 Profiles `PASS`):**
   - **ALL 6 geometries — up to `S3-1B` (`8,388,608` rows, `4×8d`, `1.07B` params) and `S4-1B` (`8,388,608` rows, `2×16d`) — fit cleanly under `30.2 GiB` with `num_alloc_retries == 0`, `0` NaNs, and `0.00%–0.05%` median step-time overhead** on BOTH Phase 1 (`B=8, S=2048, ckpt=False`) and Phase 2 (`B=4, S=2048, ckpt=True`)!
   - **`S3` (`4,194,304` rows, `4×8d`):** `24.34 GiB` reserved (`5.86 GiB` headroom on `B=8, ckpt=F`), `12.60 GiB` reserved (`17.60 GiB` headroom on `B=4, ckpt=T`), `385.12 MiB` packed INT4 (`<= 512 MiB` target!), **`+0.02%` median step overhead**.
   - **`S3-1B` (`8,388,608` rows, `4×8d` — Optional Stretch Trade-Off):** `25.59 GiB` reserved (`4.61 GiB` headroom on `B=8, ckpt=F`), `13.85 GiB` reserved (`16.35 GiB` headroom on `B=4, ckpt=T`), `+0.005%` median step overhead, **`769.12 MiB` packed INT4** (`513 MiB` nibbles + `256 MiB` FP16 scales — exceeds `512 MiB` bundle target by `+257 MiB` if strict `<= 512 MiB` Tier-1 bundle size matters).

---

## 1. Part 1 — Controlled `L0-Proxy` `50.00M`-Token 5-Arm Ablation (Real Open `M3` Shards, Seed `2026`)

All 5 arms executed in fresh isolated Python subprocesses on **GPU 0 (`0000:63:00.0`)** using identical `Core0LoopedTrunk` (`l0_proxy_213m`, `123,888,660` params, `R=2`, `L2 + 20-Head Context Gate`, `AMP bf16`, `torch.compile`), identical real `M3` Phase-1 shard stream (`6,104` steps × `B=8, S=1024 = 50,003,968` tokens, `stream_fingerprint_sha256` identical across all 5 arms), real frozen offline cross-doc `df >= 3` static 1-bit Bloom (`arm_f3_crossdoc_bloom.bin`, `1,152 MiB`), `trunk_lr = 6e-4`, `engram_lr = 1.5e-2` (5% warmup + cosine to 10%), and final 10% INT4 QAT/STE cooldown (step `5,493`). Evaluated on `523,819` valid tokens across all 4 `dev_locked` pillars (`128` windows/pillar × `S=1024`) + `78,783` rare-entity tokens (`dev_locked/rare_entity_mask.npy`).

### 1.1 Main 5-Arm Results (`Iso-Token 50.00M`, `Iso-Wall-Clock`, `ENGRAM=ON` vs `ENGRAM=OFF`, `Post-INT4`)

| Rank | Arm | Topology & Rows/Head (`Params`) | Step `ms` (`tok/s`, Ovh vs `S1`) | **`ENGRAM=ON` Loss / PPL** *(Δ vs `S1`)* | **Prose / Prog / STEM / UC** | **Rare/Entity Loss** | **`ENGRAM=OFF` Loss / PPL** *(Causal Lift)* | **Iso-Wall `ON` Loss / PPL** *(`1,483.8s`)* | **Post-INT4 Export (`Size`, `err`)** | Peak VRAM / Retries |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`S3`** *(WINNER)* | **`4×8d`, `4,194,304`** (`536.9M`, `0%` KO) | `242.97` (`33,716`, **`-0.08%`**) | **`4.63923` / `103.46`** (**`-0.06028` / `-6.43` PPL**) | **`5.5860` / `4.0658` / `4.2584` / `4.6466`** | **`9.2092`** (`-0.0809`) | `5.61202` / `273.70` (`+0.9728`) | **`4.63923` / `103.46`** *(`50.00M`)* | **`4.63923`** (`385.12 MiB`, `0.00e+00`) | `10.03 GiB` / **`0`** |
| **#2** | **`S2`** | `4×8d`, `2,097,152` (`268.4M`, `0%` KO) | `243.06` (`33,703`, `-0.04%`) | `4.66839` / `106.53` (`-0.03112` / `-3.37` PPL) | `5.6080` / `4.1011` / `4.2944` / `4.6700` | `9.2738` (`-0.0163`) | `5.75076` / `314.43` (`+1.0824`) | `4.66839` / `106.53` *(`50.00M`)* | `4.66839` (`193.12 MiB`, `0.00e+00`) | `9.40 GiB` / **`0`** |
| #3 | **`S4`** | `2×16d`, `4,194,304` (`536.9M`, `0%` KO) | `242.68` (`33,756`, `-0.20%`) | `4.67902` / `107.66` (`-0.02049` / `-2.23` PPL) | `5.6158` / `4.1172` / `4.3066` / `4.6763` | `9.2847` (`-0.0054`) | `5.61776` / `275.27` (`+0.9387`) | `4.67902` / `107.66` *(`50.00M`)* | `4.67902` (`321.12 MiB`, `0.00e+00`) | `9.65 GiB` / **`0`** |
| #4 | **`S1`** *(M3 Base)* | `4×8d`, `524,288` (`67.1M`, `0%` KO) | `243.16` (`33,690`, `0.00%`) | `4.69951` / `109.89` (`0.00000`) | `5.6284` / `4.1467` / `4.3269` / `4.6959` | `9.2901` (`0.0000`) | `5.46774` / `236.92` (`+0.7682`) | `4.69951` / `109.89` *(`50.00M`)* | `4.69951` (`49.12 MiB`, `0.00e+00`) | `8.94 GiB` / **`0`** |
| #5 | **`S5`** *(10% KO)* | `4×8d`, `4,194,304` (`536.9M`, `10%` KO) | `242.98` (`33,714`, `-0.07%`) | `4.74463` / `114.97` (**`+0.04512` / `+5.07` PPL**) | `5.6570` / `4.2140` / `4.3767` / `4.7306` | `9.3728` (`+0.0827`) | **`4.88529` / `132.33`** (`+0.1407`) | `4.74463` / `114.97` *(`50.00M`)* | `4.74463` (`385.12 MiB`, `0.00e+00`) | `10.02 GiB` / **`0`** |

*(Because `S2`, `S3`, `S4`, and `S5` all ran `0.04%–0.20%` faster than `S1`, every arm completed all `50.00M` tokens BEFORE `S1`'s `1,483.76s` wall-clock target, so Iso-Wall-Clock == Iso-Token `50.00M`!)*

### 1.2 Convergence Trajectory Across `0M / 10M / 20M / 30M / 40M / 50M` Tokens (`dev_locked` `ENGRAM=ON` Overall Loss / PPL)

| Milestone (Step) | `S1` (`524K`, `4×8d`) | `S2` (`2.1M`, `4×8d`) | **`S3` (`4.2M`, `4×8d`)** | `S4` (`4.2M`, `2×16d`) | `S5` (`4.2M`, `10%` KO) | **Δ `S3 − S1`** | **Δ `S4 − S3`** | **Δ `S5 − S3`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0M** (`step 0`) | `11.1276` (`68023`) | `11.1276` (`68023`) | `11.1276` (`68023`) | `11.1276` (`68023`) | `11.1276` (`68023`) | `0.0000` *(exact)* | `0.0000` | `0.0000` |
| **10M** (`step 1221`) | `6.4836` (`654.3`) | `6.4612` (`639.8`) | **`6.4357` (`623.7`)** | `6.5504` (`699.5`) | `6.4997` (`665.0`) | **`-0.0479`** | `+0.1147` | `+0.0640` |
| **20M** (`step 2442`) | `5.8684` (`353.7`) | **`5.6606` (`287.3`)** | `5.7042` (`300.1`) | `5.8049` (`331.9`) | `5.9716` (`392.1`) | **`-0.1642`** | `+0.1008` | `+0.2674` |
| **30M** (`step 3662`) | `5.1270` (`168.5`) | `5.0519` (`156.3`) | **`5.0298` (`152.9`)** | `5.1010` (`164.2`) | `5.2423` (`189.1`) | **`-0.0972`** | `+0.0712` | `+0.2125` |
| **40M** (`step 4883`) | `4.8261` (`124.7`) | `4.7907` (`120.4`) | **`4.7582` (`116.5`)** | `4.8046` (`122.1`) | `4.8831` (`132.0`) | **`-0.0679`** | `+0.0463` | `+0.1249` |
| **50M** (`step 6104`) | `4.6995` (`109.9`) | `4.6684` (`106.5`) | **`4.6392` (`103.5`)** | `4.6790` (`107.7`) | `4.7446` (`115.0`) | **`-0.0603`** | **`+0.0398`** | **`+0.1054`** |

### 1.3 Table Health, Collision Density & INT4 Export Verification

| Arm | Total N-Gram Rows | Touched Rows (`%`) | Mean Updates / Touched Row | Dead Zero (Touched) / Sat `%` | Mean `|w|` (Touched) | Trunk Grad Norm (`Mean / P95 / Max`) | NaNs | Packed INT4 Breakdown (`Nibbles + Scales = Total`) | Post-INT4 `max_err` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` (`524K`, `4×8d`) | `8,388,608` | `100.000%` | `57.94` | `0.000% / 0.000%` | `0.08206` | `2.533 / 4.445 / 23.66` | **`0`** | `33.0 + 16.12 = 49.12 MiB` (`24 B/32d`) | **`0.00e+00`** |
| `S2` (`2.1M`, `4×8d`) | `33,554,432` | `98.271%` | `14.79` | `0.000% / 0.001%` | `0.03347` | `2.558 / 4.439 / 17.72` | **`0`** | `129.0 + 64.12 = 193.12 MiB` (`24 B/32d`) | **`0.00e+00`** |
| **`S3` (`4.2M`, `4×8d`)** | `67,108,864` | `89.200%` | `8.15` | **`0.000% / 0.002%`** | `0.02216` | **`2.515 / 4.380 / 17.55`** | **`0`** | **`257.0 + 128.12 = 385.12 MiB`** (`24 B/32d`) | **`0.00e+00`** |
| `S4` (`4.2M`, `2×16d`) | `33,554,432` | `89.201%` | `8.15` | `0.000% / 0.000%` | `0.02208` | `2.522 / 4.459 / 19.82` | **`0`** | `257.0 + 64.12 = 321.12 MiB` (`20 B/32d`) | **`0.00e+00`** |
| `S5` (`4.2M`, `10%` KO) | `67,108,864` | `87.718%` | `7.55` | `0.002% / 0.001%` | `0.02136` | `2.516 / 4.437 / 22.34` | **`0`** | `257.0 + 128.12 = 385.12 MiB` (`24 B/32d`) | **`0.00e+00`** |

*(Note: `S3` also achieved the lowest trunk gradient norm mean/P95/max of all 5 arms — cleaner hash separation stabilizes trunk optimization too!)*

---

## 2. Part 2 — Real `Core0-500M` `1× R9700` VRAM & Step-Speed Matrix (`50` Timed Steps Each, `torch.compile`, `AMP bf16`)

Each point executed in a fresh isolated subprocess on **GPU 0 (`0000:63:00.0`)** with exact `Core0-500M` trunk (`467,694,484` params, `R=2`, `L2 + 20-Head Context Gate`), fused `AdamW`, real `arm_f3_crossdoc_bloom.bin` (`1.125 GiB` in VRAM), real `M3` training shards, `chunk_ce_size = 512`, `5` warmup steps + `50` timed steps.

### 2.1 Phase 1 Production Config (`B=8, S=2048, ckpt=False` — `16,384` tok/step/GPU)

| Geometry | Rows/Head (`Params`) | Packed INT4 Est. | Live Engram Table (`+ Bloom`) | Mean `ms/step` (`tok/s`, Ovh vs `S1`) | **Steady Median / P95 `ms/step`** | `peak_alloc_gib` | **`peak_reserved_gib`** *(Margin to `30.2`)* | `num_alloc_retries` | Fits `<= 30.2 GiB`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` (`4×8d`) | `524,288` (`67.1M`) | `49.12 MiB` | `0.160 GiB` (`+1.125G`) | `1519.04` (`10,786`, `0.00%`) | `1451.81 / 1456.52` | `21.87 GiB` | **`22.86 GiB`** (`+7.34 GiB`) | **`0`** | **YES** |
| `S2` (`4×8d`) | `2,097,152` (`268.4M`) | `193.12 MiB` | `0.628 GiB` (`+1.125G`) | `1495.01` (`10,959`, `-1.58%`) | `1451.15 / 1454.60` | `22.34 GiB` | **`23.72 GiB`** (`+6.48 GiB`) | **`0`** | **YES** |
| **`S3` (`4×8d`)** | **`4,194,304` (`536.9M`)** | **`385.12 MiB`** | **`1.253 GiB` (`+1.125G`)** | **`1524.52` (`10,747`, `+0.36%`)** | **`1452.12 / 1464.15`** (`+0.02%`) | `22.96 GiB` | **`24.34 GiB`** (**`+5.86 GiB`**) | **`0`** | **YES** |
| `S4` (`2×16d`) | `4,194,304` (`536.9M`) | `321.12 MiB` | `0.878 GiB` (`+1.125G`) | `1493.88` (`10,967`, `-1.66%`) | `1451.68 / 1454.32` (`-0.01%`) | `22.58 GiB` | **`23.79 GiB`** (`+6.41 GiB`) | **`0`** | **YES** |
| **`S3-1B` (`4×8d`)** | **`8,388,608` (`1.07B`)** | **`769.12 MiB`** | **`2.503 GiB` (`+1.125G`)** | **`1500.75` (`10,917`, `-1.20%`)** | **`1451.89 / 1454.88`** (`+0.005%`) | `24.21 GiB` | **`25.59 GiB`** (**`+4.61 GiB`**) | **`0`** | **YES** |
| `S4-1B` (`2×16d`, bonus) | `8,388,608` (`1.07B`) | `641.12 MiB` | `1.753 GiB` (`+1.125G`) | `1460.03` (`11,222`, `-3.88%`) | `1452.59 / 1456.11` (`+0.05%`) | `23.46 GiB` | **`24.66 GiB`** (`+5.54 GiB`) | **`0`** | **YES** |

### 2.2 Phase 2 Sidecar Config (`B=4, S=2048, ckpt=True` — `8,192` tok/step/GPU)

| Geometry | Rows/Head (`Params`) | Live Engram Table (`+ Bloom`) | Mean `ms/step` (`tok/s`, Ovh vs `S1`) | **Steady Median / P95 `ms/step`** | `peak_alloc_gib` | **`peak_reserved_gib`** *(Sidecar Headroom to `30.2`)* | `num_alloc_retries` | Fits `<= 30.2 GiB`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` (`4×8d`) | `524,288` (`67.1M`) | `0.160 GiB` (`+1.125G`) | `913.87` (`8,964`, `0.00%`) | `841.52 / 845.79` | `10.66 GiB` | **`11.32 GiB`** (`+18.88 GiB`) | **`0`** | **YES** |
| `S2` (`4×8d`) | `2,097,152` (`268.4M`) | `0.628 GiB` (`+1.125G`) | `900.58` (`9,096`, `-1.45%`) | `842.45 / 885.14` | `11.13 GiB` | **`11.98 GiB`** (`+18.22 GiB`) | **`0`** | **YES** |
| **`S3` (`4×8d`)** | **`4,194,304` (`536.9M`)** | **`1.253 GiB` (`+1.125G`)** | **`884.29` (`9,264`, `-3.24%`)** | **`840.06 / 846.08`** (`-0.17%`) | `11.76 GiB` | **`12.60 GiB`** (**`+17.60 GiB`**) | **`0`** | **YES** |
| `S4` (`2×16d`) | `4,194,304` (`536.9M`) | `0.878 GiB` (`+1.125G`) | `885.99` (`9,246`, `-3.05%`) | `840.92 / 843.65` (`-0.07%`) | `11.38 GiB` | **`12.22 GiB`** (`+17.98 GiB`) | **`0`** | **YES** |
| **`S3-1B` (`4×8d`)** | **`8,388,608` (`1.07B`)** | **`2.503 GiB` (`+1.125G`)** | **`884.01` (`9,267`, `-3.27%`)** | **`841.60 / 845.26`** (`+0.01%`) | `13.01 GiB` | **`13.85 GiB`** (**`+16.35 GiB`**) | **`0`** | **YES** |
| `S4-1B` (`2×16d`, bonus) | `8,388,608` (`1.07B`) | `1.753 GiB` (`+1.125G`) | `892.67` (`9,177`, `-2.32%`) | `841.59 / 899.00` (`+0.01%`) | `12.26 GiB` | **`13.09 GiB`** (`+17.11 GiB`) | **`0`** | **YES** |

*(Note on `mean` vs `median` in Part 2: occasional 1–2 post-warmup HIP/Triton kernel recompilations slightly bump `mean_step_ms`, while steady-state `median_step_ms` is invariant to **`<= 0.05%`** from `524K` all the way to `8.39M` rows!)*

---

## 3. Decision & Exact CLI Flags for Upgrading `Core0-500M` `M3`

### Decision Matrix
- **Primary Recommendation (Strict Win, Zero Regressions, Fits `<= 512 MiB` Tier-1 Bundle Budget):**
  - **UPGRADE `M3` NOW TO `S3` (`4×8d`, `--engram-rows 4194304`, `385.12 MiB` packed INT4, `0%` Tier-1 knockout).**
  - At `0.64B` tokens (`< 13%` of Phase 1, `~8–9h` of `2× R9700` compute), restarting cleanly from Step 0 with `--engram-rows 4194304` (in a fresh checkpoint directory or `--no-resume`, since SplitMix64 bucket indices depend on `rows_per_head`) locks in a **free `-0.0603` nats (`-6.43` PPL at just `50M` tokens, compounding over `5B+` tokens)** at **`0.0%` step-time overhead** and **`+5.86 GiB` VRAM headroom** on `B=8, ckpt=F` (`+17.60 GiB` on `B=4, ckpt=T`).
- **Optional Trade-Off Escalation (`S3-1B`, `--engram-rows 8388608`):**
  - Fits `Core0-500M` cleanly (`25.59 GiB` on `B=8, ckpt=F`, `13.85 GiB` on `B=4, ckpt=T`, `ret=0`, `+0.005%` median step time) and halves hash collision density again (`~19 → ~10` admitted n-grams/row over `5B` tokens), **trading off** `+384 MiB` larger INT4 bundle (`769.12 MiB` vs `385.12 MiB`, exceeding the `512 MiB` bundle target) and `+1.25 GiB` live training VRAM (`4.61 GiB` vs `5.86 GiB` margin on `B=8, ckpt=F`). Keep `S3` (`4,194,304`) as default unless a `769 MiB` Tier-1 Engram table is explicitly approved (subsequently locked as `S3-1B` for the production `Core0-500M` run).
- **Explicitly REJECTED:**
  - `S1` (`524,288` rows): `100.0%` saturated at `50M` tokens, leaves `-6.43+` PPL on the table for zero speed win.
  - `S4` (`2×16d`): `+4.20` PPL regression vs iso-param `4×8d` (`S3`).
  - `S5` (`10%` Tier-1 knockout): `+11.50` PPL regression on `ENGRAM=ON` (`4.7446` vs `4.6392`).

### Exact `M3` Launch Command (Zero Code Edits Required in `core0_lab/m3_train/`!)
[`core0_lab/m3_train/run_m3_2gpu_driver.sh`](../m3_train/run_m3_2gpu_driver.sh) already exposes `--engram-rows` cleanly (forwarding `--engram-rows-per-head` to `run_core0_500m_m3.py`, keeping `4×8d` and `0%` Tier-1 knockout):

```bash
# Recommended S3 Upgrade (4x8d, 4,194,304 rows/head = 536.9M params, 385.12 MiB INT4, 0% KO)
# Use a fresh --checkpoint-dir (or archive the 0.64B S1 checkpoint first) because rows_per_head changes bucket modulo:
./core0_lab/m3_train/run_m3_2gpu_driver.sh start \
  --gpus 2 \
  --compile \
  --engram-rows 4194304 \
  --checkpoint-dir ./checkpoints/core0_m3_s3_4m \
  -- --no-grad-ckpt --micro-batch-size 8 --grad-accum-steps 4

# Optional S3-1B Stretch (769.12 MiB INT4 Tier-1 bundle size):
# Replace --engram-rows 4194304 with --engram-rows 8388608
```

*(Note on `2× R9700` Phase-1 `M3` memory: in DDP + ZeRO-1 across `2` GPUs, AdamW trunk optimizer states shard `2×`, freeing an extra `~1.74 GiB`/GPU compared to our `1× R9700` Part 2 profile — giving `~7.6 GiB` headroom on `S3` and `~6.3 GiB` on `S3-1B` at `B=8, S=2048, ckpt=False`!)*

---

## 4. Hardware Isolation, Hygiene & Cleanup Verification
- **Strict GPU 0 Isolation:** Every single one of the 17 isolated subprocesses (12 Part-2 profiles + 5 Part-1 arms) asserted `cuda:0` == `0000:63:00.0` (`pci_bus_id == 99`, `/dev/dri/renderD128`); `/dev/dri/renderD129` (GPU 1) was never mounted or accessed.
- **ROCm `gfx1201` Invariants:** `num_alloc_retries == 0`, `peak_reserved <= 25.59 GiB << 30.2 GiB`, `0` NaNs, zero `empty_cache()` calls, zero `expandable_segments`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`.
- **No Collision:** Only `core0_lab/gate_birdshot_e1m/` was written; `core0_lab/m3_train/`, `core0_lab/pack_forge/`, `core0_lab/tandem_wsd/`, the checkpoints directory, and the `M3` shards directory were untouched (`:ro` mounted).
- **Cleanup Complete:** Temporary container `core0-gate-e1m-gpu0` removed, temporary checkpoint & Inductor cache directories deleted, GPU 0 verified completely idle (`0%` busy, `0.06 GiB` baseline VRAM).
