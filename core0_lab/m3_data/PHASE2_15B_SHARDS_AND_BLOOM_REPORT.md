<!-- SPDX-License-Identifier: Apache-2.0 -->
# Core 0 Phase-2 (`5B → 20B`) `15.0B`-Token Open `uint16` Shard Corpus & Combined `20B` Cross-Document Bloom Filter Report

**Built At:** `2027-01-02T00:12:23Z` (Phase-2 Shards & Union Bloom) · `2027-01-02T00:36:24Z` (Combined `20B` Bloom)  
**License:** `Apache-2.0` (all pipeline code, C++17 Bloom accelerator, Bus/REPL/Carrier generators, manifests, and audits; upstream shards preserve their exact per-shard open permissive SPDX licenses — **`0` GPL/AGPL/LGPL/NC/ND/Proprietary**)  
**Hardware Policy:** **100% CPU-ONLY (`0` GPU touch)**  
**Verification Status:** **ALL CHECKS PASSED (`155/155` shards, `3,855/3,855` decoded docs with `0.000%` Sealed-Vault & Stranger leaks, `64/64` reserved IDs active, `Bloom_v1 & Bloom_union == Bloom_v1`, `Bloom_v1 & Bloom_combined_20b == Bloom_v1`, and `Bloom_union & Bloom_combined_20b == Bloom_union` bit-exact across all 4 orders)**

> **Companion Docs:** [Phase-1 `5.0B` Shards & `Bloom_v1` Report](M3_SHARDS_AND_BLOOM_REPORT.md) · [3-Core Architecture & Bus ABI v1 RFC](../16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md) · [`0 → 5B` Phase-1 Retrospective Audit](../17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md) · [Flagship `5.0B` STEM Sidecar Provenance Receipt](../sidecar_forge/STEM_5B_PROVENANCE_RECEIPT.md)

---

## 1. Executive Summary & Deliverables

1. **Full Phase-2 `15,000,016,019`-Token (`15.000B`) Open `uint16` Corpus (`<phase2_dir>/train/`):**
   - **`155` exact document-boundary-indexed shards** (`16,391,099` intact documents; every `.u16` paired with monotonic `.doc_offsets.u64` + SHA-256 `.meta.json`), strictly implementing the Phase-1 retrospective audit ([17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md](../17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md)) and locked Phase-2 `Core0 Bus ABI v1` upgrades ([16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md](../16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md)):
     - **`prose/` (`36.00%`):** **`5,400,004,930` tokens** (`55` shards, `5,732,162` docs) — **`0%` synthetic novels!**
       - **English (`64.90%`):** **`3,504,559,004` tokens** (`HuggingFaceFW/fineweb` pre-2023 `CC-MAIN-2022-05` & `2021-49`, `common-pile/cccc_filtered`, `Nelathan/standardebooks`, disjoint `project_gutenberg_filtered 0004..0014`, disjoint `pre_1929_books_filtered 0001..0005`).
       - **Multilingual (`35.10%`):** **`1,895,445,926` tokens** cleanly balanced across **`pt-BR` (`486,989,520`)**, **`fr` (`481,537,163`)**, **`de` (`464,380,462`)**, and **`es` (`462,538,781`)** from live-verified `FineWeb-2` (`pre-2023`, `lang_score >= 0.92`, `minhash_cluster_size <= 5`), `PleIAs/*-PD` (`date >= 1850`, Fraktur-free `de`, `ocr >= 90` `fr`), and `FineWiki`.
     - **`programming/` (`22.00%`):** **`3,300,000,935` tokens** (`34` shards, `3,598,012` docs) — strictly disjoint `common-pile/stackv2_edu_filtered` slices across Python, C++, C, JS, TS, Go, Java, C#, Shell, Swift, Ruby, PHP, Markdown + disjoint `stackoverflow.com` (EN + `pt.stackoverflow` + `es.stackoverflow`) debugging Q&A (`Permissive-OSS` & `CC-BY-SA`, `0` GPL/AGPL/LGPL, `0` RTL/Verilog).
     - **`stem/` (`18.00%`):** **`2,700,001,206` tokens** (`28` shards, `1,243,371` docs) — disjoint `arxiv_papers_filtered 0004..0007`, disjoint `finemath-4plus 00008..00031`, disjoint `peS2o_filtered 0010..0021` (hard `bio_med` quarantine), and `doab_filtered 0000..0004`.
     - **`universal_core/` (`18.00%`):** **`2,700,008,523` tokens** (`28` shards, `2,633,932` docs) — `FineWiki EN`, disjoint `stackexchange_filtered` general Q&A, `youtube_filtered` (`CC-BY-4.0` spoken lectures/interviews), disjoint `ubuntu_irc_filtered 0001..0002`, plus real human multi-turn chat (`OASST1`, `OASST2` `synthetic==False`, `CohereLabs/aya_dataset`, `databricks-dolly-15k` formatted in `Core0 Bus ABI v1`).
     - **`bus_traces/` (`6.00%`, optional pillar supported cleanly by [`shard_loader.py`](../m3_train/shard_loader.py)):** **`900,000,425` tokens** (`10` shards, `3,183,622` docs):
       - **All-64 Reserved Control-Token Wrapper Grammars (`180,000,181` tok, `1.20%` of `15B`):** Exercises every single ID in `65,472..65,535` over real Phase-2 payload slices.
       - **Verified Deterministic `<c>`/`<kb>`/`<sym>`/`<think>` Execution Traces (`420,000,006` tok, `2.80%` of `15B`):** 12 computational/symbolic/KB/code-navigation/branching families across EN/PT-BR/DE/FR/ES (`240/240` live `CoprocREPL` parity checks PASSED; `0` fabricated math!) + local `Apache-2.0` `unified_c_tasting_v2` traces.
       - **`<lat_bos> <lat_slot>×K <lat_row_sep> <lat_eos>` Carrier Structure Spans (`300,000,238` tok, `2.00%` of `15B`):** 1D sequence & 2D spatial grid carriers (including `<lat_null>` dropout robustness) interleaved into authentic real text so Prelude `L0/L1` learns clean carrier KV framing.
2. **Zero Duplicate Documents vs. Phase 1 (`0 → 5B`):**
   - **File-Level Disjointness:** Verified `0` overlapping `(repo_id, remote_file)` pairs between Phase 1 (`80` sources) and Phase 2 (`209` remote sources).
   - **Cryptographic Token-Sequence & 48-Token-Prefix Fingerprint Index:** Built in `33.76s` over all `66` Phase-1 shards (`4,682,613` docs → `9,261,950` unique `uint64` fingerprints, SHA-256 `627ea286f047420da184b7077bfaad2df5e6db12df2a89955c67e9411996ebd5`), catching and dropping **`233,926`** cross-corpus Phase-1 duplicate documents during Phase-2 ingestion.
3. **True Combined `20B` `df >= 3` Bloom (`arm_f3_crossdoc_bloom_combined_20b.bin`) vs. Bitwise-OR `Bloom_v1 | Bloom_v2` Union Filter:**
   - Following **Greppy's** source-verified `2+2=4` (and `1+2`/`2+1`) cross-phase boundary catch, we built **both** the independent bitwise-OR union (`arm_f3_crossdoc_bloom_v1_union_v2.bin`, `1,152.01 MiB`) **and** the true combined-corpus `df >= 3` filter (`arm_f3_crossdoc_bloom_combined_20b.bin`, `1,152.01 MiB`, `0 B` extra VRAM, drop-in `C0F3BLM1` format) over all `52` Phase-1 + `155` Phase-2 = `207` train shards (`19,976,608,477` tokens, `20,808,382` distinct documents).
   - The true combined `20B` filter rescues **`118,687,047` (`118.69M`)** globally eligible cross-phase (`1+2` / `2+1` / `2+2`) n-grams missed by independent bitwise-OR union (`13.29%` of all `892.80M` combined `20B` admitted keys), while preserving **`100.000%`** of `Bloom_v1` and `Bloom_v1 | Bloom_v2` bits across all 4 orders, maintaining textbook `~50%` bit density (`41.00%–51.60%`), and keeping empirical FPR strictly `< 1.0%` (`0.200%–0.981%`).
   - Massive held-out admission gains over `Bloom_v1` baseline: `pt-BR` trigram **`42.00% → 88.61%` (`+46.61 pp`)**, `de` trigram **`53.02% → 79.30%` (`+26.28 pp`)**, `<think>` trigram **`28.28% → 98.34%`**, `<c>` trigram **`57.67% → 99.59%`**, `<kb>/<sym>/<obs>` trigram **`0.00% → 98.97%`**, and `<lat_slot>` carriers **`0.00% → 99.15%`**.

---

## 2. Pinned Cryptographic Provenance & Artifact Fingerprints

| Artifact | Size / Scope | SHA-256 |
| :--- | :---: | :--- |
| [`core0_64k_tokenizer.json`](../tokenizer_64k/core0_64k_tokenizer.json) | `65,536` vocab (`uint16`) | `1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c` |
| [`code_safe_canonical_lut.bin`](../tokenizer_64k/code_safe_canonical_lut.bin) | `262,144 B` | `68535e258e28fb6f2824c737bddcc171e7ae8f67f0be23f8e4fe7103df02c3f8` |
| [`sealed_vault_signatures.bin.zst`](../tokenizer_64k/sealed_vault_signatures.bin.zst) | 9 Sealed-Vault suites | `b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece` |
| Phase-1 Cross-Corpus Dedup Index | `9,261,950` `u64` hashes (`74,095,600 B`) | `627ea286f047420da184b7077bfaad2df5e6db12df2a89955c67e9411996ebd5` |
| `arm_f3_crossdoc_bloom.bin` (`Bloom_v1`, Phase-1 `5B`) | `1,152.00 MiB` (`52` shards) | `1830ea7e358faf2d8a53cfa17103d1a6da3aded02764983ad3b0291fc8bed257` |
| `arm_f3_crossdoc_bloom_v1_union_v2.bin` (`Bloom_v1 \| Bloom_v2`) | `1,207,966,516 B` (`1,152.01 MiB`) | `dfdd9fc728caa2b54afd7affc21804c699559ca5881bd7e7ec9c022fe9f468f7` |
| **`arm_f3_crossdoc_bloom_combined_20b.bin` (Recommended `20B` `df>=3`)** | **`1,207,971,028 B` (`1,152.01 MiB`)** | **`eba22bdfc834534b3f3e29980d0a11536fb41b06debf03663d293f1dc9f8b46a`** |
| `dev_locked/val_prose.u16` | `25,000,294` tok (`26,807` docs) | `718bf4836e0bf29d2b74fe45716b77e732652b0badb523bb926693bb74e7eb8a` |
| `dev_locked/val_programming.u16` | `25,000,390` tok (`27,121` docs) | `6c2055179c323fd018cf14c7bc10d023b0e21e07ca878f83f337bdfa30832d60` |
| `dev_locked/val_stem.u16` | `25,006,576` tok (`11,519` docs) | `26583837e3f25d25065539c95af7293297887f81cb008feaa0dedb6794c6031c` |
| `dev_locked/val_universal_core.u16` | `25,000,853` tok (`23,692` docs) | `65b98cd41ea9fba1fa00b5be118a77e956c1fdd86411cc1b926bd210359d27ce` |
| `dev_locked/val_bus_traces.u16` | `9,500,051` tok (`35,195` docs) | `2be8f929a79724fbcefc05ad9a19012e21ab1fcfacc60c73b804b4910120df3a` |

---

## 3. Per-Pillar Token Counts, Filtering & Deduplication Ledger

| Pillar (`train/<pillar>/`) | Train Tokens | Share | Shards | Intact Docs | Val Tokens (`dev_locked/`) | Phase-1 Dups Dropped | SPDX Rejected | Sealed-Vault Rejected | `bio_med` Quarantined | `rtl_verilog` Quarantined |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`prose`** *(64.9% EN / 35.1% pt/fr/de/es)* | `5,400,004,930` | **`36.00%`** | `55` | `5,732,162` | `25,000,294` | `978` | `23` | `4,946` | `180,556` | `2,424` |
| **`programming`** *(Permissive OSS + SO Q&A)* | `3,300,000,935` | **`22.00%`** | `34` | `3,598,012` | `25,000,390` | `177,937` | `34,197` | `88,224` | `17,959` | `6,164` |
| **`stem`** *(ArXiv + FineMath + peS2o + DOAB)* | `2,700,001,206` | **`18.00%`** | `28` | `1,243,371` | `25,006,576` | `54,815` | `0` | `112,157` | `306,787` | `4,107` |
| **`universal_core`** *(FineWiki + SE + YT + IRC + Chat)* | `2,700,008,523` | **`18.00%`** | `28` | `2,633,932` | `25,000,853` | `196` | `0` | `20,519` | `27,395` | `4,413` |
| **`bus_traces`** *(Res64 + Verified REPL + Carriers)* | `900,000,425` | **`6.00%`** | `10` | `3,183,622` | `9,500,051` | `0` | `0` | `13` | `0` | `0` |
| **TOTAL PHASE 2 (`5B → 20B`)** | **`15,000,016,019`** | **`100.00%`** | **`155`** | **`16,391,099`** | **`109,508,164`** | **`233,926`** | **`34,220`** | **`225,859`** | **`532,697`** | **`17,108`** |

### Prose Language Breakdown (`train/prose/`, `5,400,004,930` Tokens — `0%` Synthetic Novels)

| Language | Packed Tokens | Share of `prose/` | Sources |
| :--- | ---: | :---: | :--- |
| **English (`en`)** | `3,504,559,004` | `64.90%` | `FineWeb` (`CC-MAIN-2022-05`, `2021-49`), `common-pile/cccc_filtered`, `Nelathan/standardebooks`, disjoint `project_gutenberg_filtered 0004..0014`, disjoint `pre_1929_books_filtered 0001..0005` |
| **Portuguese (`pt-BR`)** | `486,989,520` | `9.02%` | `FineWeb-2 (por_Latn, pre-2023)`, `PleIAs/Portuguese-PD (date>=1850)`, `FineWiki (ptwiki)` |
| **French (`fr`)** | `481,537,163` | `8.92%` | `FineWeb-2 (fra_Latn, pre-2023)`, `PleIAs/French-PD-Books (ocr>=90, date>=1850)`, `FineWiki (frwiki)` |
| **German (`de`)** | `464,380,462` | `8.60%` | `FineWeb-2 (deu_Latn, pre-2023)`, `PleIAs/German-PD (date>=1850, no Fraktur)`, `FineWiki (dewiki)` |
| **Spanish (`es`)** | `462,538,781` | `8.57%` | `FineWeb-2 (spa_Latn, pre-2023)`, `PleIAs/Spanish-PD-Books (date>=1850)`, `FineWiki (eswiki)` |
| **Multilingual Subtotal** | **`1,895,445,926`** | **`35.10%`** | Balanced `pt-BR` / `fr` / `de` / `es` (`+` dedicated held-out `dev_locked/val_probe_{pt,de,fr,es}.u16`) |

---

## 4. Bus ABI v1 Reserved Control-Token Coverage (`64 / 64` Active — ZERO Dead IDs)

The frozen tokenizer ([`core0_64k_tokenizer.json`](../tokenizer_64k/core0_64k_tokenizer.json), SHA-256 `1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c`) is **completely unmodified**. All `64` control tokens (`65,472..65,535`) were scanned across all `155` Phase-2 shards (`159,061,184` total control tokens = `1.06%` of `15B`):

- **Active Control IDs:** **`64 / 64` (`100.0%`)**
- **Minimum Count Across All 64 IDs:** **`71,031`** (`65525` `<ext_17>`)
- **Maximum Count:** **`54,565,142`** (`65509` `<lat_slot>`)

### Locked Phase-2 Semantic Assignments in `65,508 .. 65,535` (Documented in `phase2_manifest.json` & [`bus_tokens.py`](../fusion_primitives/bus_tokens.py))

| `uint16` ID | Frozen Tokenizer Name | Phase-2 Bus ABI v1 Role | Phase-2 Corpus Occurrences |
| :---: | :--- | :--- | ---: |
| `65508` | `<\|reserved_0\|>` | **`<lat_bos>`** — Continuous latent carrier block start | `837,785` |
| `65509` | `<\|reserved_1\|>` | **`<lat_slot>`** — Continuous latent carrier slot (Layer-2 injection, Engram-masked) | `54,565,142` |
| `65510` | `<\|reserved_2\|>` | **`<lat_row_sep>`** — 2D spatial/GUI grid row separator | `3,152,562` |
| `65511` | `<\|reserved_3\|>` | **`<lat_eos>`** — Continuous latent carrier block end | `837,785` |
| `65512` | `<\|reserved_4\|>` | **`<lat_null>`** — Null/masked latent carrier slot | `797,313` |
| `65513..65535` | `<\|reserved_5\|>..<\|reserved_27\|>` | **`<ext_05>..<ext_27>`** — 23 live future expansion slots | `71,031 .. 71,157` each |

Selected core Bus ABI v1 token counts (`65,472..65,507`): `<|bos|>`/`<|eos|>` `16,391,099` each, `<|pad|>` `595,954`, `<|im_start|>` `8,823,902`, `<think>` `2,345,857`, `<c>` `4,753,268`, `=>` `10,435,825`, `<kb>` `2,999,004`, `<sym>` `2,999,053`, `<obs>` `651,926`, `<frame>` `601,205`, `<ret>` `456,273`, `<abort/>` `293,787`, `<ptr>` `762,586`, `<kb_ref>` `307,406`, `<tool_call>` `307,407`, `<tool_response>` `307,407`, `<fork>` `293,850`, `<lane>` `587,617`.

---

## 5. Source-Verified 3-Way Bloom Audit: `Bloom_v1` vs `Bloom_v1 | Bloom_v2` vs True Combined `20B` `df >= 3` (`Bloom_combined_20B`)

Credit to **Greppy** for the source-verified review catching the **`2+2=4`** (and `1+2` / `2+1`) cross-phase boundary edge case: an independent bitwise-OR union `Bloom_v1(df>=3) | Bloom_v2(df>=3)` misses every n-gram that appears in 1–2 documents in Phase 1 and 1–2 documents in Phase 2 (`df_phase1 + df_phase2 >= 3`, e.g., `2+2=4`, `2+1=3`, or `1+2=3`). Following Greppy's review, we:

1. Locked exact `Bloom_v1` geometry `(num_slots, num_hashes=7, seed_base)` and [`code_safe_canonical_lut.bin`](../tokenizer_64k/code_safe_canonical_lut.bin) (SHA-256 `68535e258e28fb6f...`) in our C++17 `c0_build_order_df_bloom_fixed` / `c0_build_order_df_bloom_combined_audit` builders (eliminating dynamic slot/hash drift in [`arm_f3_bloom_accel.cpp`](arm_f3_bloom_accel.cpp)).
2. Measured true **`Bloom_v1` baseline admission** first across all 5 languages (`EN/PT-BR/DE/FR/ES`) and all 7 Bus ABI v1 control-token families prior to union.
3. Built **both** the independent bitwise-OR union **`arm_f3_crossdoc_bloom_v1_union_v2.bin`** (`1,152.01 MiB`, SHA-256 `dfdd9fc728caa2b5...`) **and** the true combined-corpus `df >= 3` filter **`arm_f3_crossdoc_bloom_combined_20b.bin`** (`1,152.01 MiB`, SHA-256 `eba22bdfc834534b...`, indexed over all `52` Phase-1 + `155` Phase-2 = `207` shards = `19,976,608,477` tokens, `20,808,382` distinct documents) to measure the exact cross-phase keys rescued!

### 5.1 Bit Saturation, Empirical FPR, Missed Cross-Phase (`2+2`/`1+2`/`2+1`) Keys & Bit-Exact Preservation Proofs

| Order (`slots`, `k=7`) | Combined `20B` Admitted (`df>=3`) | Rescued Cross-Phase Keys Missed by `V1 \| V2` (`%` of `20B`) | Ones: `V1` → `V1\|V2` → **`Comb-20B`** | 1M-Key FPR: `V1` → `V1\|V2` → **`Comb-20B`** | `(V1 & Final) == V1` | `(Union & Comb) == Union` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`bigram`** (`128 MiB`, `1024M`) | `82,185,696` | **`8,709,362`** (`10.60%`) | `21.16%` → `38.06%` → **`41.48%`** | `0.0021%` → `0.1207%` → **`0.2208%`** | **`True` (100%)** | **`True` (100%)** |
| **`skip_bigram_1`** (`256 MiB`, `2048M`) | `161,869,742` | **`18,199,073`** (`11.24%`) | `19.96%` → `37.39%` → **`41.00%`** | `0.0012%` → `0.1042%` → **`0.1999%`** | **`True` (100%)** | **`True` (100%)** |
| **`skip_bigram_2`** (`256 MiB`, `2048M`) | `203,446,070` | **`23,588,636`** (`11.60%`) | `23.97%` → `44.36%` → **`48.48%`** | `0.0044%` → `0.3369%` → **`0.6396%`** | **`True` (100%)** | **`True` (100%)** |
| **`trigram`** (`512 MiB`, `4096M`) | `445,302,751` | **`68,189,976`** (`15.31%`) | `19.95%` → `45.92%` → **`51.60%`** | `0.0011%` → `0.4314%` → **`0.9810%`** | **`True` (100%)** | **`True` (100%)** |
| **TOTAL (`1,152.01 MiB`)** | **`892,804,259`** | **`118,687,047`** (`13.29%`) | **`41.0%–51.6%`** | **`0.200%–0.981%`** | **`4 / 4 EXACT`** | **`4 / 4 EXACT`** |

### 5.2 Per-Language Held-Out Admission Rates (`Bloom_v1` Baseline → `Bloom_v1 | Bloom_v2` → `Bloom_combined_20B`)

| Language Probe (`dev_locked/`) | `bigram` (`V1 → V1\|V2 → Comb`) | `skip_bigram_1` (`V1 → V1\|V2 → Comb`) | `skip_bigram_2` (`V1 → V1\|V2 → Comb`) | `trigram` (`V1 → V1\|V2 → Comb`) | Trigram Gain (`Comb − V1` / `Comb − Union`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EN` (`val_probe_en`)** | `95.92% → 98.72% → 98.85%` | `92.36% → 97.41% → 97.69%` | `90.97% → 96.81% → 97.20%` | **`67.73% → 83.58% → 84.44%`** | `+16.71 pp` (`+0.86 pp`) |
| **`PT-BR` (`val_probe_pt`)** | `89.94% → 99.20% → 99.24%` | `83.77% → 98.19% → 98.31%` | `82.70% → 97.60% → 97.79%` | **`42.00% → 88.35% → 88.61%`** | **`+46.61 pp`** (`+0.26 pp`) |
| **`DE` (`val_probe_de`)** | `92.75% → 98.21% → 98.37%` | `86.87% → 96.15% → 96.57%` | `84.89% → 95.08% → 95.65%` | **`53.02% → 78.29% → 79.30%`** | **`+26.28 pp`** (`+1.01 pp`) |
| **`FR` (`val_probe_fr`)** | `93.89% → 98.51% → 98.63%` | `87.50% → 96.64% → 96.94%` | `84.36% → 95.40% → 95.81%` | **`60.97% → 83.44% → 84.18%`** | **`+23.21 pp`** (`+0.74 pp`) |
| **`ES` (`val_probe_es`)** | `94.58% → 98.78% → 98.87%` | `88.46% → 97.05% → 97.31%` | `85.14% → 96.00% → 96.40%` | **`62.43% → 84.14% → 84.85%`** | **`+22.42 pp`** (`+0.71 pp`) |

### 5.3 Per-Control-Token-Family Admission Rates (`Bloom_v1` Baseline → `Bloom_v1 | Bloom_v2` → `Bloom_combined_20B`)

| Control Family (`uint16` IDs) | `bigram` (`V1 → V1\|V2 → Comb`) | `skip_bigram_1` (`V1 → V1\|V2 → Comb`) | `skip_bigram_2` (`V1 → V1\|V2 → Comb`) | `trigram` (`V1 → V1\|V2 → Comb`) |
| :--- | :---: | :---: | :---: | :---: |
| **`chat_roles`** (`65475..65479`) | `93.73% → 99.98% → 99.99%` | `86.17% → 99.98% → 99.99%` | `80.90% → 99.97% → 99.97%` | `74.08% → 99.67% → 99.69%` |
| **`think`** (`65480..65481`) | `64.77% → 100.00% → 100.00%` | `82.40% → 99.75% → 99.79%` | `82.61% → 99.79% → 99.83%` | **`28.28% → 98.33% → 98.34%`** |
| **`coproc_c`** (`65482..65484`) | `84.75% → 99.96% → 99.96%` | `87.86% → 99.96% → 99.96%` | `72.53% → 99.96% → 99.97%` | **`57.67% → 99.58% → 99.59%`** |
| **`kb_sym_obs`** (`65485..65490`) | **`18.27% → 99.79% → 99.79%`** | **`0.00% → 99.62% → 99.62%`** | **`0.00% → 99.55% → 99.56%`** | **`0.00% → 98.97% → 98.97%`** |
| **`frame_tool_fork`** (`65491..65507`) | `19.99% → 99.53% → 99.56%` | `21.11% → 99.16% → 99.22%` | `25.51% → 98.77% → 98.88%` | **`6.05% → 95.64% → 95.72%`** |
| **`lat_carriers`** (`65508..65512`) | **`0.00% → 99.91% → 99.91%`** | **`0.00% → 99.80% → 99.80%`** | **`0.00% → 99.81% → 99.81%`** | **`0.00% → 99.15% → 99.15%`** |
| **`ext_reserved`** (`65513..65535`) | **`0.00% → 84.47% → 84.47%`** | **`0.00% → 82.81% → 82.84%`** | **`0.00% → 79.11% → 79.13%`** | **`0.00% → 49.14% → 49.43%`** |

### 5.4 Trade-Off Summary & Recommendation

- **`arm_f3_crossdoc_bloom_combined_20b.bin` (RECOMMENDED for Phase-2 `5B → 20B`):** Exact `df >= 3` over the full `20B` corpus (`Phase-1 ∪ Phase-2`), rescues **`118.69M`** globally eligible cross-phase (`1+2`/`2+1`/`2+2`) keys (`+0.71–1.01 pp` extra trigram recall on `EN/DE/FR/ES`), preserves **`100.000%`** of `Bloom_v1` and `Bloom_v1 | Bloom_v2` bits, stays right in the optimal `~50%` bit-density band (`41.00%–51.60%`), and keeps empirical FPR strictly `< 1.0%` (`0.200%–0.981%`) at the exact same `1,152.01 MiB` footprint (`0 B` extra VRAM).
- **`arm_f3_crossdoc_bloom_v1_union_v2.bin` (Lower-FPR Alternative):** Keeps trigram FPR strictly `< 0.5%` (`0.431%`, `45.92%` ones) while preserving `100.000%` of `Bloom_v1`, at the cost of excluding the `118.69M` cross-phase boundary keys.

---

## 6. Independent Post-Build Verification Audit & Disk Footprint

Executed the independent post-build auditor (`verify_phase2_artifacts.py`, `62.47s`, `verification_audit.json`) plus independent reload/parity checks on `arm_f3_crossdoc_bloom_combined_20b.bin`:

- **All `155/155` Shards Verified:** Exact `uint16` byte alignment, strictly monotonic `doc_offsets.u64`, `doc_offsets[-1] == n_tokens`, and exact `TOK_BOS` (`65472`) / `TOK_EOS` (`65473`) document framing.
- **Stratified Decoded-Document Audit (`3,855` full decoded documents across all `155` shards):**
  - **Sealed-Vault Overlap Leaks:** **`0 / 3,855` (`0.000%`)**
  - **P0-6 `bio_med` Quarantine Leaks:** **`0 / 3,855` (`0.000%`)**
  - **P0-6 `hardware_rtl_verilog` Quarantine Leaks:** **`0 / 3,855` (`0.000%`)**
- **Bloom Query Parity (Both `v1_union_v2` & `combined_20b`):** `cpp_vs_numpy_query_parity == True`, `phase1_subset_preserved == True`, and `union_subset_preserved == True` across all 4 orders.
- **Unit Tests:** `pytest -v core0_lab/m3_data/test_m3_pipeline.py` → **`3 passed in 2.29s`**.

### Packed Storage Footprint (Excluding Any Temporary Caches)

| Relative Path (`<phase2_dir>/`) | Size | Contents |
| :--- | ---: | :--- |
| `train/` | `29 GiB` | `155` Phase-2 `uint16` shards (`15.000B` tokens) + `.doc_offsets.u64` + `.meta.json` |
| `arm_f3_crossdoc_bloom_combined_20b.bin` | `1.125 GiB` | Recommended true combined `20B` `df >= 3` 1-bit static Bloom (`C0F3BLM1`) |
| `arm_f3_crossdoc_bloom_v1_union_v2.bin` | `1.125 GiB` | Lower-FPR bitwise-OR `Bloom_v1 \| Bloom_v2` static Bloom (`C0F3BLM1`) |
| `dev_locked/` | `227 MiB` | `109.51M` held-out validation tokens + `val_probe_{pt,de,fr,es}.u16` |
| **Total** | **`~31 GiB`** | **Zero temporary staging or HuggingFace caches retained** |

### Pipeline Components (`Apache-2.0`)

- `build_phase2_shards.py` — Phase-2 `15.0B` CPU-only resumable shard builder with C++ Phase-1 fingerprint dedup and streaming multi-member zlib gzip / columnar Parquet readers.
- `build_phase2_bus_traces.py` — All-64 reserved token grammar, verified `CoprocREPL` `<c>/<kb>/<sym>/<think>` trace, and 1D/2D `<lat_slot>` carrier generator.
- `build_phase2_bloom_union.py` — Fixed-geometry `Bloom_v2` & exact bitwise-OR `Bloom_v1 | Bloom_v2` builder.
- `build_phase2_bloom_combined_compare.py` — Greppy source-verified 3-way Bloom audit (`Bloom_v1` vs `Bloom_v1 | Bloom_v2` vs true combined-corpus `20B` `df >= 3`).
- `verify_phase2_artifacts.py` — Independent post-build shard, firewall/quarantine, reserved-token, and Bloom parity auditor.
- [`arm_f3_bloom_accel.cpp`](arm_f3_bloom_accel.cpp) — Multi-threaded C++17 Bloom & cross-document fingerprint accelerator (`c0_build_order_df_bloom_fixed`, `c0_build_order_df_bloom_combined_audit`, `c0_extract_doc_fingerprints`).
- [`bus_tokens.py`](../fusion_primitives/bus_tokens.py) & [`shard_loader.py`](../m3_train/shard_loader.py) — Phase-2 reserved carrier aliases (`65508..65512`) and backward-compatible optional `bus_traces` pillar loading (`DEFAULT_PHASE2_15B_MIXTURE`).
