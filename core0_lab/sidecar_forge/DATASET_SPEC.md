<!-- SPDX-License-Identifier: Apache-2.0 -->
# Core 0 Sidecar Dataset Specification & Agent Playbook (`Apache-2.0`)

This specification is written to be **directly machine-actionable for an AI coding agent** as well as clear for a human community donor. Following this spec guarantees your packed dataset passes every Core 0 provenance, decontamination, tokenization, and binary-layout check on the first run and drops straight into `core0_donor_run.sh`.

> **Important:** You do **NOT** need to collect or build `Core0-Neg-Anchor` (the 30% neutral abstinence replay corpus). We provide the official `Core0-Neg-Anchor` shard bundle directly alongside the frozen `Core0-500M` trunk checkpoint.

---

## 1. Target Dataset Budgets

| Sidecar Tier | Donor Launcher Flag | Target Packed Train Tokens | Typical Raw Download | Packed Disk Size (`uint16`) |
|---|---|---:|---:|---:|
| **Flagship `1.5B-A100M` STEM** | `--box stem-1.5b` | **`5B – 10B` tokens** | `~25 – 55 GB` | `~10 – 20 GB` (`2 B/tok`) |
| **Flagship `1.5B-A100M` Coding** | `--box coding-1.5b` | **`5B – 10B` tokens** | `~25 – 55 GB` | `~10 – 20 GB` (`2 B/tok`) |
| **Specialist `228M-A28M` Domain/Language** | `--box lang-228m --lang <domain>` | **`1B – 3B` tokens** | `~5 – 18 GB` | `~2 – 6 GB` (`2 B/tok`) |

---

## 2. Exact Binary Layout Produced by `pack_sidecar_shards.py`

```text
<output_dir>/
├── train/
│   ├── shard_0000.u16                  # Little-endian uint16 (<u2), <= 100M tokens/shard
│   ├── shard_0000.doc_offsets.u64      # Little-endian uint64 (<u8), shape [n_docs + 1]
│   ├── shard_0001.u16
│   ├── shard_0001.doc_offsets.u64
│   └── ...
├── val/
│   ├── val_0000.u16                    # Deterministic 1% split (SHA-256(doc_utf8)[:4] % 100 == 0)
│   └── val_0000.doc_offsets.u64
└── shard_manifest.json                 # Exact counts, rejections, SPDX tags, & SHA-256s
```

### Mandatory Binary & Tokenization Invariants
1. **Exact Core 0 `64K` Tokenizer:** `core0_lab/tokenizer_64k/core0_64k_tokenizer.json`  
   Pinned SHA-256: `1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c` (`vocab_size = 65,536`).
2. **Exact Document Framing:** Every accepted document `i` spans `tokens[offsets[i] : offsets[i+1]]`, starting with `TOK_BOS = 65472` (`<|bos|>`) and ending with `TOK_EOS = 65473` (`<|eos|>`). Documents are **never** split across shards.
3. **Training Path Note:** Pass **`--shard-dir <output_dir>/train`** (the `train/` subdirectory!) to `core0_donor_run.sh` so `val/val_0000.u16` remains strictly held out for evaluation.

---

## 3. Strict SPDX License Allowlists (ZERO GPL / NC / ND / Proprietary)

`pack_sidecar_shards.py` enforces these allowlists per document and aborts or rejects any non-conforming row:

### A. `--domain-kind coding` (Strict Permissive OSS Code ONLY)
- **Allowed:** `MIT`, `MIT-0`, `Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `BSD-3-Clause-Clear`, `BSD-1-Clause`, `ISC`, `Unlicense`, `CC0-1.0`, `0BSD`, `Zlib`, `BSL-1.0`, `WTFPL`.
- **Rejected:** `GPL*`, `AGPL*`, `LGPL*`, `CC-BY*` (do not mix CC-BY prose licenses into `--domain-kind coding`), `NC`, `ND`, `GFDL`, `SSPL`, `BSL-1.1`, `Elastic-2.0`, `NOASSERTION`, missing, or unknown.

### B. `--domain-kind stem` or `--domain-kind prose`
- **Allowed:** All licenses in `coding` above **PLUS** `Public-Domain`, `CC0`, `CC-BY`, `CC-BY-4.0`, `CC-BY-3.0`, `CC-BY-SA`, `CC-BY-SA-4.0`, `CC-BY-SA-3.0`, `ODC-By`, `ODC-By-1.0` (and clean Creative Commons BY / BY-SA / Public Domain URLs).
- **Rejected:** `GPL*`, `AGPL*`, `LGPL*`, `CC-BY-NC*`, `CC-BY-ND*`, `NonCommercial`, `NoDerivs`, `All Rights Reserved`, `Proprietary`, `GFDL`, `SSPL`, `BSL-1.1`, `Elastic-2.0`, `NOASSERTION`, missing, or unknown.

---

## 4. Mandatory Decontamination & Stranger-Domain Quarantine

1. **Frozen `0.0%` Sealed-Vault Decontamination Firewall:**  
   Every accepted document is screened through `core0_lab/tokenizer_64k/sealed_vault_firewall.py` against `core0_lab/tokenizer_64k/sealed_vault_signatures.bin.zst` (pinned SHA-256 `b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece`, covering BigCodeBench-Hard, LiveCodeBench, AIME 2024/2025, MBPP+, IFEval, BFCL v3, MMLU-Pro, and GSM8K via 1-way BLAKE2b exact + 13-gram + 5-content-word paraphrase hashes). `sealed_vault_overlap_rate` **must be `0.0`**.
2. **P0-6 Stranger-Domain Quarantine (Active by Default):**  
   Documents matching **`bio_med`** (PubMed/clinical/biomedical literature, `q-bio`, biomedical StackExchange/LibreTexts) or **`hardware_rtl_verilog`** (Verilog, SystemVerilog, VHDL, RTL/FPGA modules) are **automatically dropped** so Core 0's held-out stranger-domain evaluations stay 0.00% contaminated.  
   *(Only pass `--allow-stranger-domain` if you are explicitly building a standalone `bio_med` or `hardware_rtl_verilog` sidecar pack.)*

---

## 5. Recommended Permissive Datasets (HuggingFace)

> Always verify dataset cards and per-row license columns when downloading. Use `--default-license <SPDX>` **ONLY** when the entire dataset slice has a single verified uniform SPDX license.

### Recommended STEM Sources (`--domain stem --domain-kind stem`, target `5B–10B` tokens)

| HuggingFace Dataset | Subset / Filter Notes | Verified SPDX License | Suggested Mix Share |
|---|---|---|---|
| `HuggingFaceTB/finemath` | `finemath-4plus` and/or `infiwebmath-4plus` (high-scoring mathematical derivations & proofs) | `ODC-By-1.0` | `~35%` |
| `common-pile/arxiv_papers_filtered` | Physics, Math, CS, Engineering, Chemistry, Statistics (auto-filters out `q-bio` via quarantine) | Per-row (`CC-BY-4.0` / `CC-BY-SA-4.0` / `Public-Domain`) | `~30%` |
| `common-pile/stackexchange_filtered` | Math, Physics, Chemistry, CrossValidated, CS, Electrical Engineering, TeX (auto-filters out `bio_med` sites) | `CC-BY-SA-3.0` / `CC-BY-SA-4.0` | `~20%` |
| `common-pile/libretexts_filtered` | Math, Physics, Chemistry, Engineering textbooks (auto-filters `bio.libretexts.org` & `med.libretexts.org`) | Per-row (`CC-BY-4.0` / `CC-BY-SA-4.0`) | `~10%` |
| `common-pile/peS2o` | STEM non-biomed open-access papers (filter `oa_license` cleanly; quarantine drops Medicine/Biology) | Per-row `oa_license` (`CC-BY-4.0` / `CC0-1.0`) | `~5%` |

### Recommended Coding Sources (`--domain coding --domain-kind coding`, target `5B–10B` tokens)

| HuggingFace Dataset | Subset / Filter Notes | Verified SPDX License | Suggested Mix Share |
|---|---|---|---|
| `common-pile/stackv2_edu_filtered` | High-educational-score Python, Rust, C++, C, TypeScript, JavaScript, Go, Shell, SQL (filter `detected_licenses` strictly permissive; quarantine drops Verilog/VHDL) | Per-row (`MIT` / `Apache-2.0` / `BSD-*` / `ISC` / `CC0-1.0`) | `~75%` |
| `bigcode/the-stack-smol-xl` | Permissive-filtered code slices (`max_stars_repo_licenses` checked per row; exclude Verilog/VHDL) | Per-row permissive OSS | `~15%` |
| `bigcode/the-stack-v2-dedup` *(or curated permissive repos)* | Permissive-only repositories (Python/Rust/C++/TS/Go/SQL/Shell, no minified/generated blobs, no GPL/AGPL/LGPL) | Per-row permissive OSS | `~10%` |

### Quality & Boilerplate Pre-Filtering Guidelines
Before or during staging into raw `.jsonl.gz` / `.parquet` files for `pack_sidecar_shards.py`:
- Drop auto-generated lockfiles (`package-lock.json`, `Cargo.lock`, `yarn.lock`), minified JS/CSS (average line length `> 200` chars or single line `> 2,000` chars), raw CSV/base64 dumps, and boilerplate license-header-only files.
- Keep complete documents intact (whole math proofs, full problem + solution threads, complete source files with docstrings/tests).
- Normalize into clean `.jsonl`, `.jsonl.gz`, or `.parquet` files with consistent `text` and `license` columns (and optional `language`, `url`, `site`, `path`, `s2fieldsofstudy` metadata columns so quarantine metadata checks work at maximum fidelity).
- `pack_sidecar_shards.py` enforces `--min-chars 128`, `--max-chars 500000`, exact SHA-256 deduplication, strict SPDX gating, stranger quarantine, and 0.0% Sealed-Vault decontamination automatically.

---

## 6. Turnkey Agent Quickstart Workflow

### Step 1 — Clone `rkcth/core0` and Verify Environment (CPU-Only)
```bash
git clone https://github.com/rkcth/core0.git
cd core0

# Check free disk space first (keep all mounts < 85% full!)
df -h . /tmp

# Verify Python deps (either inside core0-sidecar-forge:cuda3090 or a local venv):
python3 -c "import numpy, pyarrow, zstandard, tokenizers; print('PACKER_DEPS_OK')"
```
*(If running inside Docker, `Dockerfile.cuda3090` includes `numpy`, `pyarrow`, `zstandard`, `tokenizers`, `huggingface_hub`, and `datasets`. Always pass `--ulimit core=0:0`.)*

### Step 2 — Stage Raw Permissive Sources Locally
Download/filter permissive slices into a staging folder (e.g., `/data/raw_stem/` with `text` + `license` columns in `.parquet` or `.jsonl.gz`). Stream or process slice-by-slice and delete raw downloads after packing & verifying if disk space is tight.

### Step 3 — Pack into Verified Core 0 `uint16` Shards
Example for a **STEM (`5B–10B` tokens)** dataset:
```bash
python3 core0_lab/sidecar_forge/pack_sidecar_shards.py \
    --input /data/raw_stem \
    --output-dir /data/shards/stem_5b \
    --domain stem \
    --domain-kind stem \
    --text-col text \
    --license-col license \
    --shard-tokens 100000000 \
    --min-chars 128 \
    --max-chars 500000 \
    --target-tokens 5000000000
```
*(For a uniform-license source like `HuggingFaceTB/finemath`, you may pass `--default-license ODC-By-1.0`. For a coding dataset, use `--domain coding --domain-kind coding`.)*

### Step 4 — Cryptographic & `SidecarTokenStream` Audit (`--verify-only`)
```bash
python3 core0_lab/sidecar_forge/pack_sidecar_shards.py \
    --verify-only /data/shards/stem_5b
```
The command exits **`0`** and prints `"verified": true` **only** when every SHA-256, byte length, `doc_offsets.u64` boundary, `TOK_BOS`/`TOK_EOS` marker, SPDX allowlist, `0.0` Sealed-Vault overlap flag, and `SidecarTokenStream` read check passes!

### Step 5 — Hand Off to `core0_donor_run.sh` (or Upload to a Donor HF Dataset Repo)
- **Train locally on `4× RTX 3090`:**
  ```bash
  ./core0_lab/sidecar_forge/core0_donor_run.sh start \
      --box stem-1.5b \
      --gpus 4 \
      --until-hhmm 07:00 \
      --trunk-checkpoint /data/core0_500m_latest \
      --shard-dir /data/shards/stem_5b/train \
      --neg-anchor-dir /data/shards/core0_neg_anchor \
      --output-dir /data/core0_sidecars
  ```
- **Or optionally upload finished shards (`train/`, `val/`, `shard_manifest.json`)** to a public/private HuggingFace dataset repo using a fine-grained single-repo token in `HF_TOKEN` (never hardcode or print tokens).

---

## 7. Mandatory Acceptance Checklist (5 Checks Before Declaring Done)

An AI agent (or human donor) MUST satisfy **all 5 checks** before declaring a dataset complete:

1. **`--verify-only` returns Exit Code `0` with `"verified": true`:** Full SHA-256 verification of every `.u16` & `.doc_offsets.u64`, exact `TOK_BOS` (`65472`) / `TOK_EOS` (`65473`) boundaries, exact tokenizer/vault hashes, and `sidecar_token_stream_ok: true`.
2. **Token Volume Target Met:** `counts.train_tokens` is within the requested target band (`5B–10B` tokens for flagship `1.5B` STEM/Coding; `1B–3B` tokens for specialist `228M`), with a populated deterministic `1%` validation split in `val/val_0000.u16`.
3. **100% Permissive SPDX Provenance:** Every tag in `shard_manifest.json -> spdx_licenses_seen` is strictly permissive for the chosen `domain_kind` (`0` GPL/AGPL/LGPL/NC/ND/Proprietary/missing).
4. **Zero Contamination & Clean Quarantine:** `sealed_vault_overlap_rate == 0.0` with `vault_signatures_sha256 == b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece`, and `allow_stranger_domain == false` (for standard STEM/Coding/Prose packs).
5. **Disk Hygiene Clean:** Temporary raw staging blobs deleted if unneeded, all mounts `< 85%` full, and zero `.tmp` files left in `<output_dir>`.
