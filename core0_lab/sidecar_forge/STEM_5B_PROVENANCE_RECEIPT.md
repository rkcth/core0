<!-- SPDX-License-Identifier: Apache-2.0 -->
# Core 0 Flagship `5.0B` STEM Sidecar Pack (`stem_5b`) — Public Dataset Provenance & Verification Receipt

**Built At:** `2027-01-02T01:49:14Z` (`schema_version: 1.0.0`, `domain: stem`, `domain_kind: stem`)  
**License:** `Apache-2.0` (packing pipeline, manifests, and audit receipts; all packed documents preserve strictly permissive open STEM SPDX licenses — **`0` GPL/AGPL/LGPL/GFDL/NC/ND/Proprietary**)  
**Hardware Policy:** **100% CPU-ONLY (`0` GPU touch)**  
**Verification Status:** **`pack_sidecar_shards.py --verify-only` EXIT CODE `0` (`"verified": true`, `53/53` shards, `5,001,281,231` train tokens + `50,972,866` val tokens, `sealed_vault_overlap_rate == 0.0`, `sidecar_token_stream_ok == true`)**

> **Companion Docs:** [Sidecar Dataset Specification](DATASET_SPEC.md) · [`pack_sidecar_shards.py`](pack_sidecar_shards.py) · [4× RTX 3090 Donor Quickstart](DONOR_QUICKSTART_4X3090.md) · [Phase-2 `15.0B` Shards & Combined `20B` Bloom Report](../m3_data/PHASE2_15B_SHARDS_AND_BLOOM_REPORT.md)

---

## 1. Executive Summary & Manifest Parameters

The **`stem_5b`** corpus is our verified **`5.001B`-train-token** (`5.052B` total including the deterministic `1%` validation split) open `uint16` sidecar dataset packed via [`pack_sidecar_shards.py`](pack_sidecar_shards.py) for the flagship **`1.5B-A100M` STEM Sidecar** (`--box stem-1.5b`). No binary `.u16` shards are committed to Git; this receipt records the exact pinned HuggingFace dataset revisions, file slices, SPDX license ledger, decontamination & quarantine rejection counts, cryptographic hashes, `--verify-only` audit output, and reproduction commands.

| Parameter / Metric | Exact Value |
| :--- | :--- |
| **Domain / Domain Kind** | `stem` / `stem` |
| **Tokenizer (`vocab_size = 65,536`, `uint16`)** | [`core0_64k_tokenizer.json`](../tokenizer_64k/core0_64k_tokenizer.json) · SHA-256 `1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c` |
| **Sealed-Vault Firewall Index** | [`sealed_vault_signatures.bin.zst`](../tokenizer_64k/sealed_vault_signatures.bin.zst) · SHA-256 `b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece` |
| **Document Framing IDs** | `TOK_BOS = 65472` (`<\|bos\|>`), `TOK_EOS = 65473` (`<\|eos\|>`) |
| **Mixing & Reproducibility** | `interleave: true`, `shuffle_buffer: 50000`, `seed: 2026`, `shard_tokens_limit: 100,000,000` |
| **Length & Quarantine Guards** | `min_chars: 128`, `max_chars: 500,000`, `allow_stranger_domain: false`, `sealed_vault_overlap_rate: 0.0` |
| **Train Tokens (`51` shards: `shard_0000`–`shard_0050`)** | **`5,001,281,231`** (`3,171,928` intact docs; `10,002,562,462 B` = `9.32 GiB` tokens + `25,375,832 B` offsets) |
| **Val Tokens (`2` shards: `val_0000`–`val_0001`, `1%` split)** | **`50,972,866`** (`31,744` intact docs; `101,945,732 B` = `97.22 MiB` tokens + `253,968 B` offsets) |
| **Total Packed Tokens & UTF-8 Volume** | **`5,052,254,097`** tokens (`3,203,672` accepted docs; `17,869,825,824` UTF-8 bytes = `16.64 GiB`; `3.537 B/tok`) |
| **Total Binary Footprint on Disk** | `10,130,137,994 B` (`9.43 GiB` across `53` `.u16` + `53` `.doc_offsets.u64` files) |
| **Total Pack Elapsed Time (CPU-Only)** | `39,051.235s` |

*Build note:* The initial `56`-file pass packed `4,983,777,985` train tokens (`5.035B` total) after heavy Sealed-Vault paraphrase filtering on math and StackExchange threads. A cross-deduped (`141` exact cross-file duplicates removed against all `3.44M` base hashes) `+17.5M`-token fresh STEM top-up (`10` additional staged `.parquet` files) was packed through the unmodified [`pack_sidecar_shards.py`](pack_sidecar_shards.py) and appended cleanly as `train/shard_0050.u16` + `val/val_0001.u16`, bringing packed train tokens to **`5,001,281,231`**.

---

## 2. Exact Source HuggingFace Repositories & File Slices

All raw source files were streamed from pinned HuggingFace dataset commits (selecting fresh slices beyond Phase-1 `M3` STEM shards) and normalized into `66` staged `.parquet` inputs (`56` base + `10` top-up) preserving `text`, `license`, `url`, `site`, `s2fieldsofstudy`, `extfieldsofstudy`, and `source` metadata columns so `pack_sidecar_shards.py` enforces SPDX gating, exact SHA-256 deduplication, Sealed-Vault decontamination, and P0-6 stranger quarantine at full fidelity.

| Source HuggingFace Repo | Pinned HF Revision (Commit SHA) | Exact Consumed File Slices (Base Pass) | Exact Consumed File Slices (Top-Up Pass) | Staged Files (`shard_manifest.json -> inputs`) | Staged Share (Est.) | Verified SPDX Licenses |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceTB/finemath`** | `e92b25a616738fe95dc186b64dfb19f9c8525594` | `finemath-4plus/train-00008-of-00064.parquet` .. `train-00018-of-00064.parquet` (`1,144,017` docs) + `infiwebmath-4plus/train-00000-of-00032.parquet` .. `train-00003-of-00032.parquet` (`636,011` docs) | `finemath-4plus/train-00019-of-00064.parquet` | `01_finemath_00..23.parquet` (`24`) + `01_topup_finemath_00..03.parquet` (`4`) | `~38.7%` | `ODC-By-1.0` |
| **`common-pile/arxiv_papers_filtered`** | `033cf7f53f9b348deec868c1a5a48484f3ee9e52` | `arxiv-papers-0004.json.gz`, `arxiv-papers-0005.json.gz`, `arxiv-papers-0006.json.gz` (`111,830` docs) | `arxiv-papers-0007.json.gz` | `02_arxiv_00..01.parquet` (`2`) + `02_topup_arxiv_00.parquet` (`1`) | `~32.7%` | `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0` |
| **`common-pile/stackexchange_filtered`** *(30 STEM sites only — see below)* | `c0ac7373830c688a43fc12d1988c4b19ccd884ab` | `stackexchange-dolma-{0001,0002,0004,0007,0008,0009,0041,0042}.json.gz` (`1,510,243` docs) | `stackexchange-dolma-{0000,0010}.json.gz` | `03_stackexchange_00..27.parquet` (`28`) + `03_topup_stackexchange_00..03.parquet` (`4`) | `~21.5%` | `CC-BY-SA-3.0`, `CC-BY-SA-4.0` |
| **`common-pile/peS2o`** *(non-biomed STEM fields only)* | `2caeba1585aaafa3c965410d80af85b09ed11cd9` | `v0/documents/peS2o-0004.json.gz`, `peS2o-0005.json.gz`, `peS2o-0006.json.gz` (`40,108` docs) | `v0/documents/peS2o-0007.json.gz` | `04_pes2o_00.parquet` (`1`) + `04_topup_pes2o_00.parquet` (`1`) | `~5.5%` | `CC-BY`, `CC-BY-SA`, `CC0-1.0`, `Public-Domain` |
| **`common-pile/libretexts_filtered`** | `70388bca52b4a93515e14b1d56618fd7944988fd` | `libretexts-0000.json.gz` (`100%` of repo; `40,028` docs) | *(none — repo exhausted)* | `05_libretexts_00.parquet` (`1`) | `~1.5%` | `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-3.0`, `CC-BY-SA-3.0`, `Public-Domain` *(GFDL rows rejected by packer)* |

**StackExchange STEM Site Allowlist (`30` sites):** `math.stackexchange.com`, `mathoverflow.net`, `mathematica.stackexchange.com`, `proofassistants.stackexchange.com`, `hsm.stackexchange.com`, `physics.stackexchange.com`, `astronomy.stackexchange.com`, `space.stackexchange.com`, `earthscience.stackexchange.com`, `mattermodeling.stackexchange.com`, `quantumcomputing.stackexchange.com`, `chemistry.stackexchange.com`, `stats.stackexchange.com`, `datascience.stackexchange.com`, `quant.stackexchange.com`, `or.stackexchange.com`, `cs.stackexchange.com`, `cstheory.stackexchange.com`, `ai.stackexchange.com`, `crypto.stackexchange.com`, `scicomp.stackexchange.com`, `computergraphics.stackexchange.com`, `electronics.stackexchange.com`, `engineering.stackexchange.com`, `dsp.stackexchange.com`, `robotics.stackexchange.com`, `ham.stackexchange.com`, `aviation.stackexchange.com`, `3dprinting.stackexchange.com`, `tex.stackexchange.com`.

---

## 3. Accepted SPDX License Ledger (`100%` Permissive STEM Allowlist)

Every accepted document carries a verified permissive SPDX license recorded in `shard_manifest.json -> spdx_licenses_seen` (`0` GPL/AGPL/LGPL/GFDL/NC/ND/Proprietary/missing):

| SPDX License Tag | Accepted Docs | Share of Accepted Docs |
| :--- | ---: | ---: |
| `ODC-By-1.0` | `1,613,625` | `50.37%` |
| `CC-BY-SA-3.0` | `794,697` | `24.81%` |
| `CC-BY-SA-4.0` | `653,314` | `20.39%` |
| `CC-BY-4.0` | `84,978` | `2.65%` |
| `CC-BY` | `36,264` | `1.13%` |
| `CC-BY-SA` | `16,882` | `0.53%` |
| `CC0-1.0` | `2,447` | `0.08%` |
| `CC-BY-3.0` | `769` | `0.02%` |
| `Public-Domain` | `696` | `0.02%` |
| **TOTAL ACCEPTED** | **`3,203,672`** | **`100.00%`** |

---

## 4. Screening, Decontamination & Quarantine Accounting

| Accounting Stage / Rejection Gate | Document Count | Notes |
| :--- | ---: | :--- |
| **Total Rows Screened (`total_rows_seen`)** | `3,498,469` | `0` malformed JSON lines |
| **Accepted Documents (`accepted_docs`)** | **`3,203,672`** | `3,171,928` train (`99.01%`) + `31,744` val (`0.99%`, `SHA-256(doc_utf8)[:4] % 100 == 0`) |
| Rejected — Empty / Short (`<128` chars) / Too Long (`>500K` chars) | `0` | Pre-normalized during staging (`0` / `0` / `0`) |
| Rejected — Missing License (`license_missing`) | `0` | Every row carried explicit license metadata |
| **Rejected — Non-Permissive SPDX (`license_rejected`)** | `757` | `GFDL` rows in `libretexts_filtered` strictly blocked by packer |
| **Rejected — Exact SHA-256 Duplicate (`duplicate_exact`)** | `42,561` | Exact document-hash dedup inside packer (`+141` cross-pass dups filtered prior to top-up) |
| **Rejected — Sealed-Vault Firewall (`vault_contaminated`)** | **`199,483`** | `171,882` `content5_paraphrase_match` + `27,601` `ngram13_match` (`sealed_vault_overlap_rate == 0.0`) |
| **Rejected — P0-6 Quarantine: `bio_med` (`quarantine_biomed`)** | `36,174` | Biomedical/clinical/PubMed/`q-bio`/`bio.libretexts` strictly excluded |
| **Rejected — P0-6 Quarantine: `hardware_rtl_verilog` (`quarantine_rtl`)** | `10,796` | Verilog/SystemVerilog/VHDL/RTL/FPGA strictly excluded |
| **Total Explicit Gate Rejections** | `289,771` | Remaining `5,026` screened rows halted cleanly at top-up `--target-tokens` boundary |

---

## 5. Independent `--verify-only` Audit Receipt

Executed `python3 core0_lab/sidecar_forge/pack_sidecar_shards.py --verify-only <output_dir>/stem_5b` (CPU-only, exit code **`0`**), verifying all `53` `.u16` shards and `53` `.doc_offsets.u64` files for exact SHA-256 digests, byte lengths, monotonic document offsets, `TOK_BOS`/`TOK_EOS` document boundaries, tokenizer & vault hashes, SPDX allowlist compliance, `0.0` Sealed-Vault overlap, and live `SidecarTokenStream` batch streaming:

```json
{
  "verified": true,
  "output_dir": "<output_dir>/stem_5b",
  "domain": "stem",
  "domain_kind": "stem",
  "checked_shards": 53,
  "train_shards": 51,
  "val_shards": 2,
  "train_docs": 3171928,
  "val_docs": 31744,
  "train_tokens": 5001281231,
  "val_tokens": 50972866,
  "sealed_vault_overlap_rate": 0.0,
  "sidecar_token_stream_ok": true,
  "sidecar_token_stream_seq_len": 512,
  "errors": []
}
```

---

## 6. Exact Reproduction & Training Handoff Commands

1. **Stage the pinned HuggingFace slices from Section 2** into `<raw_staging_dir>` as normalized `.parquet` files with columns `(text, license, url, site, s2fieldsofstudy, extfieldsofstudy, source)`.
2. **Pack into verified Core 0 `uint16` shards (`--domain-kind stem`):**
   ```bash
   python3 core0_lab/sidecar_forge/pack_sidecar_shards.py \
       --input <raw_staging_dir> \
       --output-dir <output_dir>/stem_5b \
       --domain stem \
       --domain-kind stem \
       --text-col text \
       --license-col license \
       --shard-tokens 100000000 \
       --shuffle-buffer 50000 \
       --seed 2026 \
       --min-chars 128 \
       --max-chars 500000 \
       --target-tokens 5000000000
   ```
3. **Run cryptographic & `SidecarTokenStream` verification (must return exit code `0` and `"verified": true`):**
   ```bash
   python3 core0_lab/sidecar_forge/pack_sidecar_shards.py \
       --verify-only <output_dir>/stem_5b
   ```
4. **Hand off to `core0_donor_run.sh` (pass the `train/` subdirectory so `val/` stays strictly held out):**
   ```bash
   ./core0_lab/sidecar_forge/core0_donor_run.sh start \
       --box stem-1.5b \
       --gpus 4 \
       --until-hhmm 07:00 \
       --trunk-checkpoint <trunk_checkpoint_dir> \
       --shard-dir <output_dir>/stem_5b/train \
       --neg-anchor-dir <neg_anchor_dir> \
       --output-dir <sidecar_output_dir>
   ```

---

## 7. Complete Cryptographic Shard SHA-256 Ledger (`51` Train + `2` Val Shards)

<details>
<summary>Expand full 53-shard SHA-256 verification table (scrubbed from <code>shard_manifest.json</code>)</summary>

| Split | File | Tokens | Docs | Token Bytes | Token `.u16` SHA-256 | Offsets `.doc_offsets.u64` SHA-256 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `train` | `train/shard_0000.u16` | `99,987,471` | `58,608` | `199,974,942` | `78fc68a1fb3b6a240664fd02c2de68c7b0750addca5126afc91550a132f148b4` | `2e3b86c82ce39f09ce3cc676281da5388b1f77bcf9b5c9453d3209c127ef6f00` |
| `train` | `train/shard_0001.u16` | `99,996,994` | `61,340` | `199,993,988` | `23aaa1ff60d6ae3b6d7a70659fc45f01fbb9dfd41809d6cb507ea8f3cecf3c63` | `711e2203c11f67b9c8a04e9d23a102c1f9854df30740ef3178b1372028773a1d` |
| `train` | `train/shard_0002.u16` | `99,999,690` | `60,947` | `199,999,380` | `6cfc66be57050b9717a9f7c2391fcc95f1cfaa279a513cfcff6f55e0c9557fa3` | `7e4cee505c54df7993f5037c1b4ddfb668f142a91e3b81a7669a04f60499a13e` |
| `train` | `train/shard_0003.u16` | `99,997,906` | `62,877` | `199,995,812` | `60d209fc148ea1fb99559cb4537123b256ff9ac512b0f29c2a4aa3b4de4c8a32` | `01cacb411d2af9ef9f2e04a8852d19741a9954a32edccce19b886450653e3d3b` |
| `train` | `train/shard_0004.u16` | `99,993,016` | `62,220` | `199,986,032` | `d018dda8490d32b6eae9a3ebfec33f50b99216d1608261a422a98b504a96a3ca` | `6f7f305a4d40f576fc9ed4d194671cb5a3bea6beaae26246b8e62bfe4d48ddca` |
| `train` | `train/shard_0005.u16` | `99,966,094` | `63,157` | `199,932,188` | `10c2b5ee7d846fd6394983a628f2247f6d3816ba9ebd6893f29e4c32389d8b3d` | `32b846dc52def0ba065aae95313c623351f4a068551ad31e88dac4b7189d9056` |
| `train` | `train/shard_0006.u16` | `99,996,840` | `62,402` | `199,993,680` | `4680a98a9c667281348e98cc003d9c39ee74ad20e7af6071a9a9a783f16657b1` | `4d6d8878accee2bdd50bc3a08c4745b8e28b779ca5471d1b78958dd607cb2915` |
| `train` | `train/shard_0007.u16` | `99,995,861` | `64,435` | `199,991,722` | `0bcac7ec0f010e1b90cb511f5cf62ef7a5f4fb38dcd76983e8ab93809d1c74ef` | `c4cc10eb80954ab6243f449cdb25b79cce62a822995458ae4fd084ce3ce844b0` |
| `train` | `train/shard_0008.u16` | `99,998,725` | `63,280` | `199,997,450` | `8e8dd26cd1f93c878765b4cc33b9437e3969f4b498b9f39fa7f4a34a7848ed9e` | `c297a56c0e185e62fcd2e71eef050bebed89235835099be7b5fd7e02c2a997c1` |
| `train` | `train/shard_0009.u16` | `99,998,891` | `62,714` | `199,997,782` | `7f67358addb410b29ea8003cae0db3b49abf1a14d42c2e32c0eb22f2c6b2e291` | `b807ca57697889abf3fa9f6594ca5655df789538b26ad2c78e7f7cdf059386c2` |
| `train` | `train/shard_0010.u16` | `99,999,285` | `64,499` | `199,998,570` | `2a0ebfbaa1f20bd95d2008c5d00d6d101d7e28e795eea0f0e30aef717aba220e` | `4a0d66b6f84ccf3b17a9f7b0ef99684fcb92395b968567aba0aa0843ac1e778b` |
| `train` | `train/shard_0011.u16` | `99,997,519` | `63,699` | `199,995,038` | `049c68f3266cb51a564616588ae2779e8ecdd12e5167217ca3f71022c3f699b1` | `c4b5df6b4d557e76abc26f58a1f59b3dc5d7d6a9974180c380956a56ca21b842` |
| `train` | `train/shard_0012.u16` | `99,999,909` | `62,429` | `199,999,818` | `097a9da778b76c79fb85e17f04416082ea4390403130465a633953d9aa5ce276` | `a6a91f523faf09dc10397b4578cbc864786b2b0cbf8d9c1f0eefeba1b08b43de` |
| `train` | `train/shard_0013.u16` | `99,997,274` | `61,366` | `199,994,548` | `0066ddd46c8d22c522b57beef12a0968cfd3813c0e09a2fdcc2a577196e444c6` | `df0e14eb56d1678f3d02bdf2048bbcabbc05441cd8cebc91b76ede01c32f40e1` |
| `train` | `train/shard_0014.u16` | `99,999,666` | `61,801` | `199,999,332` | `1ec71b3465c8fbf58a2246cbd3ed48a76f518a174021866d7b36cdaf43bf14dc` | `8ebad3d55210d817d2f5cb86ec778bd9dbfda4a04626cf805ff407559e70fb29` |
| `train` | `train/shard_0015.u16` | `99,998,794` | `60,910` | `199,997,588` | `acff551af1a129a941b25d8ae5cd0f220b540a80de089ded28eda1d19b083407` | `1135cdfe0e750b09ca6d632f182dc1bcbbc07bb83d0bafb9d0c5c912d5860a56` |
| `train` | `train/shard_0016.u16` | `99,999,220` | `60,858` | `199,998,440` | `d696409ffc8e7c633cb4ec20615b9adde83c00703207c99ed66bebfb02d04091` | `5d2c9600ae2004126859216d61506200ceb47bba25fea515e30e4fe61c488a80` |
| `train` | `train/shard_0017.u16` | `99,999,447` | `61,458` | `199,998,894` | `d958109e0ed3161e5c078e8ffdc302ffa49e36014b75f4d81e4f94aa9783157f` | `3d64968dd9ba873500f30e3785ad385f2581b56c2b89225a6e2187ee215d3d9c` |
| `train` | `train/shard_0018.u16` | `99,998,742` | `61,669` | `199,997,484` | `9969fa7ccc2252019fb43a635ea87b2e89399053d9d55232c4dbc0404ea02baf` | `58b46335a4b9509030b97a8c7de9b6042d4aff6b9ce03137feb3b8b957e9c2d9` |
| `train` | `train/shard_0019.u16` | `99,998,423` | `61,528` | `199,996,846` | `c8a9967de62c2aa802c50f106e1f71c10f2a151ea95ad7084a75c1b8ba63a119` | `d6530c87cccbdb011493cbffe94a608ba86ce13919159a46396c7060505b8312` |
| `train` | `train/shard_0020.u16` | `99,999,866` | `61,694` | `199,999,732` | `9720bf3fd88f4b4b7de5248811d6bd429c756e7c1c30d2c59f85c7b4a1329405` | `6ddb8ea0fa3009f79194d273cc2c05ae93569173cda6cb955d2db644b82f5207` |
| `train` | `train/shard_0021.u16` | `99,988,532` | `61,358` | `199,977,064` | `402a3437ffb58bdf8e106cc58158f14878320b5a9b559ea1b159acf985e4b64a` | `f288584c39b4822b64e7c812e737f93279a751c3259f6ce260b962c3347d9842` |
| `train` | `train/shard_0022.u16` | `99,986,090` | `64,488` | `199,972,180` | `878620317ff54ec83565fbebb94589bf961cfee7533933a20246646bcdb94b25` | `de72ed3d0d54d62ebd8e4a7b571bedf578345e02f29dc0e15eb539ac4942460e` |
| `train` | `train/shard_0023.u16` | `99,999,968` | `63,279` | `199,999,936` | `7caccdbd7302048b4d72120c99627355ed337c34c73fa7cf60340080c6a665fd` | `c4b11c54c30407ee6229f106ea03368b5488e4e1cd3f3aa4cae879a9e1edc93a` |
| `train` | `train/shard_0024.u16` | `99,999,843` | `63,309` | `199,999,686` | `7e40acb2358f0f1ece2211e4aec9d8bc9be4326648a2ed44c807a339a815f9f2` | `29312f67c1e670f2bb02533411bcd3ec3375d5e585f843779ce3a0cc347963d5` |
| `train` | `train/shard_0025.u16` | `99,999,419` | `61,740` | `199,998,838` | `6af23aaeaebb8f6ddae1b6834d9b0ee08f3e4a521681184cbc90e78f8477a172` | `d43e75292c30e3b0b85dadd1a6e41e7fba5ac8e2c206de338ed8989511c79321` |
| `train` | `train/shard_0026.u16` | `99,996,905` | `60,842` | `199,993,810` | `934a0ed3ac134929dfd0129035445c4239144c41a672e383da52c381addabf68` | `b33935923ee195bc5f9bcbffe5cfe52a1554817ed5299a15898136abb07bea63` |
| `train` | `train/shard_0027.u16` | `99,996,358` | `59,303` | `199,992,716` | `4ffbff22e13e20a35323b24c8e05cbc13077c58ac37ebee9508cc3284a50b1a2` | `40304050d926e9d44466b9906c33dca4459401af6462aa926bfe6d901b02fd59` |
| `train` | `train/shard_0028.u16` | `99,999,948` | `58,559` | `199,999,896` | `bb6f3a8d1da4ed6152f2606005779e98206eb764956bd42806e3adf3b6d305db` | `4a4460879519ba27b2e4a2244a2f644a018d896116b5e23e9d33992aa81fcad1` |
| `train` | `train/shard_0029.u16` | `99,991,559` | `58,450` | `199,983,118` | `177cc95a42fb4ec0cd20a1249c2b7c92cc6b29f5b0da00b513ddefc2887a2ab9` | `935c836722d50ffe13dc65061b7634196f2da5c444068fafff5a299605a1e56f` |
| `train` | `train/shard_0030.u16` | `99,989,158` | `58,741` | `199,978,316` | `c90521a8d9259fc02418bc6207b46757d83102ca85aa2c7c70b413d05994189a` | `49524bec1358b2c9b8130c643ee09e3054543844820ba43ffaba966b561f2349` |
| `train` | `train/shard_0031.u16` | `99,977,586` | `58,602` | `199,955,172` | `6fd07ac6f957a0a642a869cf36a2f219e44da048fc34f1335ea3e65e4ba0b150` | `a0a9b36971ca2a8258caa96aa6a44bca69b045a596e0c85c9813629fc3225a10` |
| `train` | `train/shard_0032.u16` | `99,999,490` | `59,134` | `199,998,980` | `4a7b76953f65c3cc5a87f60a6c8d98d7965e22d1cf8141aa02d6942fa3b3f479` | `422f782bbc2ff9c8578e3f5acce4bb3eb9e78468dbd1dbdbfa0362415062c692` |
| `train` | `train/shard_0033.u16` | `99,989,002` | `58,989` | `199,978,004` | `054f61580784fbc8954b8161c4697579674e4a6b82ece9499b19b044d7b8f3ce` | `2557a6f6b54a37d112ebfd2b62717bf70515761f45c67b7a093abe80fec9f1a7` |
| `train` | `train/shard_0034.u16` | `99,998,059` | `60,150` | `199,996,118` | `b9be97be0443f6b242e98dc7b946e1e150843bd9316474976b52096f0dd7c14c` | `93d4f39ea6805894c0278c36d410f297ba3a1421d67e9903eac3335ea8d79087` |
| `train` | `train/shard_0035.u16` | `99,998,020` | `64,108` | `199,996,040` | `adc3d0d17884002a7029d9165141a4b3f57049be41395e8828e134f30114137e` | `28449fd386ce86f28c8450d8f89bbe755d179a6ad0ed4a9934956752a6121c3a` |
| `train` | `train/shard_0036.u16` | `99,994,917` | `66,579` | `199,989,834` | `0f1ad4a93f8b2d5c8e3aa9ccce62eba651bef072019074da05e16470cc47f603` | `e2d4b441e3d79ea31c76ee9c39be4f633ed282b9498b5a93651cd0a43b9e59e0` |
| `train` | `train/shard_0037.u16` | `99,999,490` | `66,253` | `199,998,980` | `f37bdc4bcefed9992ac5834ad0a5636915b4b9ceaeb8d46b43f1d7f615b473a6` | `9efb1943749b1de5b28801a1a751d58a08d89a9b9a7687a41cf2d42b2c386dd0` |
| `train` | `train/shard_0038.u16` | `99,999,125` | `67,725` | `199,998,250` | `b73f6bf85b9e3d520adb1da59092942815d3289e6068256cb29add8b3a46ff8c` | `b5028b1919e7984a838fecd6ea10a24431e0caec5d4fdf485608c1916c09f148` |
| `train` | `train/shard_0039.u16` | `99,999,491` | `67,871` | `199,998,982` | `cf49deb033306c3118903c4e9f9fd4645b94ae42dc9610712912a15d9ef4b9ad` | `589995af36cff4d258c7cd601e7f3a76b8d2249e619801d14bde420a74b96c1a` |
| `train` | `train/shard_0040.u16` | `99,999,816` | `69,642` | `199,999,632` | `32b7cb38131324a7c7023f7b6ab8727e7187f820376bb03c891fb5fb9a8d5748` | `b9c80f4e7cc7962f8f0e3565babef487ae32b1016e831c429c7ee2d2e40ea8b6` |
| `train` | `train/shard_0041.u16` | `99,999,848` | `69,012` | `199,999,696` | `d3f87b9ec9a05d5e78ca2627bb23879bcfae5519de5a631516f8d49d0eda6827` | `9c0d65f4b78e5a6b083b4100dbdab9a0cf28c39789b7a91782a2e1ab2ff9fe16` |
| `train` | `train/shard_0042.u16` | `99,999,977` | `68,870` | `199,999,954` | `7ad8274914ab8e52e9d155447d51fc09dc955d7370eaa6fb51dd8c98e2b79729` | `6a578c0ae807f88b315537d061506425e5fdd4ae5af2a406c1da2865e5303416` |
| `train` | `train/shard_0043.u16` | `99,996,910` | `56,624` | `199,993,820` | `14e6bb8ecbc518bc5e2b366f92e17959e30671f131f76f64472ce5a576181842` | `df273714b7489c92cabc36aca1a929cdd9b8c36913930710a40ed98a8679c990` |
| `train` | `train/shard_0044.u16` | `99,998,735` | `59,135` | `199,997,470` | `e4fa6968ffae8c03fabdc78ecaa155165df5c1014ff82f6fc0bbec8d1a0c79c4` | `79c35d7cc4535f83e64df8244580f4255c8e73847a2574822fec582b549b33e6` |
| `train` | `train/shard_0045.u16` | `99,999,618` | `69,149` | `199,999,236` | `8b3e37ec401baecd30d13c9e39fdc9d0297a1d1dce507978c7b7c39d17e9c23c` | `334cf1451af270b3b09f5cd6f172aabdab9f94b3f16b570d3c1aa70d555a889c` |
| `train` | `train/shard_0046.u16` | `99,995,376` | `73,932` | `199,990,752` | `76cd1e4c35cbc07645c0c6ccb5278044c1e4cd3dbcdae63eb572a71abb6b73b7` | `edaef3bb2890d46912c1ca434593752f6c0cb8a0f1053f24b5cb796c206f0caa` |
| `train` | `train/shard_0047.u16` | `99,998,142` | `75,521` | `199,996,284` | `737911ec6bbeef2995fe8e2c0120eb57bdbf435f42ec92b64f054dec833b46f1` | `3291a8eac41082798985eb2e36c1fed2af2bdba6c74437ec73fe8974865d2b27` |
| `train` | `train/shard_0048.u16` | `99,998,633` | `74,182` | `199,997,266` | `dedd4761c5a4f56a75da170c8a7262c1b64bb39aed4e0cba37d6208824255479` | `67727bd3d0e56083791089b50093d0e4c7cb796b8c030aa0852ae4366c1a2373` |
| `train` | `train/shard_0049.u16` | `83,968,337` | `62,371` | `167,936,674` | `9919b101ff062955d3a26a4682b9e80d1400a4fec3b3e79fd3f3af213c3014a7` | `4bdfe863a4125f559ccbce07fc8004bf8bcd80437230efb6e4402b809b383684` |
| `train` | `train/shard_0050.u16` | `17,503,246` | `10,119` | `35,006,492` | `e01816664254765df550c9fea9d493c1a7e1208f8bf0259e6bdb079e25f54c31` | `ba833e329c140f6d60750bba0a5d9e664a40885ef75616bf24503a9d8a2579c9` |
| `val` | `val/val_0000.u16` | `50,801,379` | `31,649` | `101,602,758` | `e60df1d889457fb935e07573b7a7ba5d2034785cb737dbdd1ab9a53738719b15` | `ace6ddd46ed9702b54d9cc6e82b5aa22728d7b50eaee1cfb9c5da78bd4e2af09` |
| `val` | `val/val_0001.u16` | `171,487` | `95` | `342,974` | `dc49901ed35eb6c0439d504281bd90c262c4c1bcfecccb02c84f0cbb833d67a9` | `f9557e5ef292c1517c1c54a58538c07d5965f838b5d0bac185bed03682ffc1da` |

</details>
