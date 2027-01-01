#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Core 0 Turnkey Sidecar Dataset Packer & Auditor (100% CPU-Only).

Packs permissive open-source raw text/code datasets (`.jsonl`, `.jsonl.gz`,
`.json.gz`, `.parquet`, or directories thereof) into verified Core 0 `uint16`
training & validation shards ready for `train_sidecar_pack.py` and
`core0_donor_run.sh`.

Enforces ALL 6 Core 0 Hard Guarantees:
  1. Strict Permissive SPDX Gate (0 GPL/AGPL/LGPL/NC/ND/Proprietary/missing).
  2. Exact Document Deduplication (SHA-256 over normalized UTF-8 text).
  3. Frozen 0.0% Sealed-Vault Decontamination Firewall
     (`sealed_vault_signatures.bin.zst`, exact SHA-256 pinned).
  4. P0-6 Stranger-Domain Quarantine (`bio_med` and `hardware_rtl_verilog`
     blocked by default unless `--allow-stranger-domain` is explicitly passed).
  5. Exact Core 0 64K Tokenizer (`core0_64k_tokenizer.json`, exact SHA-256
     pinned), framing every accepted doc as `[TOK_BOS (65472), ...ids...,
     TOK_EOS (65473)]` in little-endian `uint16` (`<u2`).
  6. Deterministic Multi-File Round-Robin Interleaving (`--interleave`, default
     ON, bounded open-FD windows of 32 when > 64 files) + Deterministic
     Reservoir Shuffle Buffer (`--shuffle-buffer 50000`, `--seed 2026`) before
     sharding, Atomic Shard Writes (`fsync` + `os.replace`) + Deterministic 1%
     Validation Split (`SHA-256(doc_utf8)[:4] % 100 == 0` ->
     `val/val_0000.u16`, remaining 99% -> `train/shard_NNNN.u16`), exact
     `.doc_offsets.u64` (`<u8`), and a cryptographically hashed
     `shard_manifest.json` auditable via `--verify-only <output_dir>`.
"""

from __future__ import annotations

import os

# Enforce strict 100% CPU-only execution BEFORE any ML/tokenizer imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import gzip
import hashlib
import json
import random
import re
import resource
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _THIS_DIR.parent
_REPO_ROOT = _CORE0_LAB_DIR.parent
_TOKENIZER_DIR = _CORE0_LAB_DIR / "tokenizer_64k"

for _p in (str(_REPO_ROOT), str(_TOKENIZER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core0_lab.tokenizer_64k.sealed_vault_firewall import SealedVaultFirewall

# ---------------------------------------------------------------------------
# 1. Pinned Core 0 Constants & SHA-256 Digests
# ---------------------------------------------------------------------------

TOK_BOS = 65472
TOK_EOS = 65473
CORE0_VOCAB_SIZE = 65_536

DEFAULT_TOKENIZER_PATH = _TOKENIZER_DIR / "core0_64k_tokenizer.json"
DEFAULT_VAULT_SIG_PATH = _TOKENIZER_DIR / "sealed_vault_signatures.bin.zst"

EXPECTED_TOKENIZER_SHA256 = "1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c"
EXPECTED_VAULT_SHA256 = "b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece"

PACK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
VALID_DOMAIN_KINDS = ("stem", "coding", "coding-mixed", "prose")
MANIFEST_SCHEMA_VERSION = "1.0.0"

DEFAULT_SHUFFLE_BUFFER = 50_000
DEFAULT_SEED = 2026
INTERLEAVE_MAX_OPEN_ALL = 64
INTERLEAVE_WINDOW_SIZE = 32

# ---------------------------------------------------------------------------
# 2. Strict Permissive SPDX Gate (0 GPL/AGPL/LGPL/NC/ND/Proprietary/Unknown)
# ---------------------------------------------------------------------------

PERMISSIVE_CODE_LICENSES = frozenset(
    {
        "mit",
        "mit-0",
        "apache-2.0",
        "bsd-3-clause",
        "bsd-2-clause",
        "bsd-3-clause-clear",
        "bsd-1-clause",
        "isc",
        "unlicense",
        "cc0-1.0",
        "0bsd",
        "zlib",
        "bsl-1.0",
        "wtfpl",
    }
)

PERMISSIVE_STEM_PROSE_EXTRA_LICENSES = frozenset(
    {
        "public-domain",
        "public domain",
        "cc0",
        "cc-by",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-sa",
        "cc-by-sa-4.0",
        "cc-by-sa-3.0",
        "odc-by",
        "odc-by-1.0",
    }
)

PERMISSIVE_STEM_PROSE_LICENSES = PERMISSIVE_CODE_LICENSES | PERMISSIVE_STEM_PROSE_EXTRA_LICENSES

SAFE_CC_URL_SUBSTRINGS = (
    "creativecommons.org/licenses/by/",
    "creativecommons.org/licenses/by-sa/",
    "creativecommons.org/publicdomain/",
)

DISALLOWED_LICENSE_SUBSTRINGS = (
    "gpl",
    "agpl",
    "lgpl",
    "by-nc",
    "noncommercial",
    "non-commercial",
    "by-nd",
    "noderivs",
    "no-deriv",
    "all rights reserved",
    "proprietary",
    "cc-nc",
    "cc-nd",
    "gfdl",
    "sspl",
    "bsl-1.1",
    "elastic-2.0",
    "noassertion",
    "unknown",
)


def validate_domain_name(name: str) -> str:
    """Validate --domain using Core 0's strict PACK_NAME_RE (no traversal/slashes)."""
    if not isinstance(name, str) or not PACK_NAME_RE.match(name) or ".." in name:
        raise ValueError(
            f"Invalid --domain {name!r}: must match {PACK_NAME_RE.pattern!r} with no '..' or slashes"
        )
    return name


def _normalize_license_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, (list, tuple, set)):
        out: List[str] = []
        for item in raw:
            if item is not None:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out
    s = str(raw).strip()
    return [s] if s else []


def _is_single_spdx_allowed(lic: str, domain_kind: str) -> bool:
    low = lic.lower().strip()
    if not low:
        return False
    if any(bad in low for bad in DISALLOWED_LICENSE_SUBSTRINGS):
        return False
    if domain_kind == "coding":
        return low in PERMISSIVE_CODE_LICENSES
    # coding-mixed / stem / prose
    if low in PERMISSIVE_STEM_PROSE_LICENSES:
        return True
    if any(url_pat in low for url_pat in SAFE_CC_URL_SUBSTRINGS):
        return True
    return False


def is_spdx_allowed(raw_license: Any, domain_kind: str) -> Tuple[bool, List[str]]:
    """Return `(allowed, normalized_licenses)` for the given domain_kind."""
    if domain_kind not in VALID_DOMAIN_KINDS:
        raise ValueError(f"Unsupported domain_kind={domain_kind!r}; expected one of {VALID_DOMAIN_KINDS}")
    lics = _normalize_license_list(raw_license)
    if not lics:
        return False, []
    # Every license tag present on a document must be non-disallowed and in the allowlist.
    # For slash-delimited multi-license strings (e.g. "CC-BY-4.0/Public-Domain"), validate each part.
    expanded: List[str] = []
    for entry in lics:
        low = entry.lower()
        if any(bad in low for bad in DISALLOWED_LICENSE_SUBSTRINGS):
            return False, lics
        if "://" in low:
            expanded.append(entry)
        elif "/" in entry and not any(tok in low for tok in ("http", "creativecommons")):
            parts = [p.strip() for p in entry.split("/") if p.strip()]
            if not parts:
                return False, lics
            expanded.extend(parts)
        else:
            expanded.append(entry)
    if not expanded:
        return False, []
    ok = all(_is_single_spdx_allowed(x, domain_kind) for x in expanded)
    return ok, expanded


# ---------------------------------------------------------------------------
# 3. Strict P0-6 Stranger-Domain Quarantine (exact match to build_m3_shards.py)
# ---------------------------------------------------------------------------

STRANGER_RTL_RE = re.compile(
    r"(?:"
    r"\bendmodule\b"
    r"|\bmodule\s+[A-Za-z_]\w*\s*(?:#\s*\(|\()"
    r"|always\s*@\s*\(\s*(?:posedge|negedge|\*)"
    r"|always_ff\s*@"
    r"|\balways_comb\b"
    r"|\bwire\s*\[\s*\d+\s*:\s*\d+\s*\]"
    r"|\breg\s*\[\s*\d+\s*:\s*\d+\s*\]"
    r"|\blogic\s*\[\s*\d+\s*:\s*\d+\s*\]"
    r"|\bverilog\b"
    r"|\bsystemverilog\b"
    r"|\bvhdl\b"
    r"|\bstd_logic(?:_vector)?\b"
    r"|\bentity\s+[A-Za-z_]\w*\s+is\b"
    r"|\barchitecture\s+[A-Za-z_]\w*\s+of\b"
    r"|\biverilog\b|\bverilator\b|\bvivado\b|\bquartus\b|\bsynopsys\b"
    r"|\bfpga\b.{0,80}\brtl\b|\brtl\b.{0,80}\bfpga\b"
    r")",
    re.IGNORECASE,
)

STRANGER_BIOMED_RE = re.compile(
    r"(?:"
    r"\bPMID\s*:|\bPMC\d{5,}\b|\bclinicaltrials\.gov\b|\bpubmed\b|\bmedline\b"
    r"|randomized\s+controlled\s+trial|\bplacebo-controlled\b|\bdouble-blind\b"
    r"|\bpatients?\s+(?:were|with|undergoing|diagnosed|treated|enrolled|recruited)\b"
    r"|\bclinical\s+trial\b|\bclinical\s+study\b|\bcohort\s+study\b"
    r"|\bcarcinoma\b|\bmelanoma\b|\bleukemia\b|\blymphoma\b|\bsarcoma\b|\bmetastat(?:ic|sis)\b"
    r"|\bpathogenesis\b|\bhistopatholog|\bimmunohistochem|\bpharmacokinet|\bpharmacodynam"
    r"|\bmyocardial\s+infarction\b|\bchemotherapy\b|\bradiotherapy\b|\bimmunotherapy\b"
    r"|\bhepatocellular\b|\bcardiomyopathy\b|\bhypertension\b|\bdiabetes\s+mellitus\b"
    r"|\bcytokine\b|\binterleukin\b|\bapoptosis\b|\bribosom|\bmitochondri|\bendoplasmic\s+reticulum\b"
    r"|\btranscription\s+factor\b|\bgenomic\s+sequencing\b|\brna-seq\b|\bcrispr\b|\ballele\b|\bchromosome\b"
    r"|\bintravenous\b|\bsubcutaneous\b|\bmg/kg\b|\bdiagnosis\s+of\b|\bbiopsy\b|\bpathology\b"
    r"|\bmedical\s+school\b|\bhospitalized\b|\bclinical\s+outcomes?\b|\bepidemiolog|\bvirology\b|\bimmunology\b"
    r"|\bq-bio\b"
    r")",
    re.IGNORECASE,
)

BIOMED_META_FIELDS = frozenset(
    {
        "medicine",
        "biology",
        "biochemistry",
        "genetics",
        "neuroscience",
        "pharmacology",
        "nursing",
        "veterinary",
        "immunology",
        "microbiology",
        "dentistry",
        "public health",
        "agricultural and food sciences",
    }
)

BIOMED_SE_SITE_SUBSTRINGS = (
    "biology",
    "medicalsciences",
    "health",
    "bioinformatics",
    "biochemistry",
    "dentistry",
    "veterinary",
    "nursing",
    "fitness",
    "nutrition",
    "psychology",
    "cogsci",
)

RTL_CODE_LANGUAGES = frozenset({"verilog", "systemverilog", "vhdl", "bluespec", "chisel", "hdl"})
RTL_CODE_EXTENSIONS = frozenset({".v", ".sv", ".svh", ".vh", ".vhd", ".vhdl"})


def check_quarantine(text: str, meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Return quarantine reason ('bio_med' or 'hardware_rtl_verilog') or None if clean."""
    if meta:
        for k in ("s2fieldsofstudy", "extfieldsofstudy"):
            vals = meta.get(k)
            if isinstance(vals, list):
                for v in vals:
                    if str(v).lower().strip() in BIOMED_META_FIELDS:
                        return "bio_med"
        site = str(meta.get("site", "")).lower()
        if site and any(sub in site for sub in BIOMED_SE_SITE_SUBSTRINGS):
            return "bio_med"
        url = str(meta.get("url", "")).lower()
        if url and any(
            sub in url
            for sub in (
                "bio.libretexts.org",
                "med.libretexts.org",
                "ncbi.nlm.nih.gov",
                "pubmed",
                "q-bio",
            )
        ):
            return "bio_med"
        lang = str(meta.get("language") or meta.get("lang") or "").lower().strip()
        if lang in RTL_CODE_LANGUAGES:
            return "hardware_rtl_verilog"
        ext = str(meta.get("extension") or meta.get("ext") or "").lower().strip()
        if ext and not ext.startswith("."):
            ext = "." + ext
        if ext in RTL_CODE_EXTENSIONS:
            return "hardware_rtl_verilog"
        fpath = str(meta.get("path") or meta.get("max_stars_repo_path") or "").lower()
        if fpath and (
            any(fpath.endswith(e) for e in RTL_CODE_EXTENSIONS)
            or "/verilog/" in fpath
            or "/vhdl/" in fpath
            or "/rtl/" in fpath
        ):
            return "hardware_rtl_verilog"

    if STRANGER_RTL_RE.search(text):
        return "hardware_rtl_verilog"
    if STRANGER_BIOMED_RE.search(text):
        return "bio_med"
    return None


# ---------------------------------------------------------------------------
# 4. File Hashing, Atomic Writes, & Input Readers
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=False).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_supported_input_file(p: Path) -> bool:
    name = p.name.lower()
    if name.startswith(".") or name.endswith(".tmp"):
        return False
    return (
        name.endswith(".jsonl")
        or name.endswith(".jsonl.gz")
        or name.endswith(".json.gz")
        or name.endswith(".parquet")
    )


def discover_input_files(inputs: Sequence[str | Path]) -> List[Path]:
    """Expand files & recursive directories into a deterministically sorted file list."""
    files: List[Path] = []
    seen: Set[Path] = set()
    for raw in inputs:
        p = Path(raw).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw}")
        if p.is_file():
            if not _is_supported_input_file(p):
                raise ValueError(
                    f"Unsupported input file extension for {p}: expected .jsonl, .jsonl.gz, .json.gz, or .parquet"
                )
            if p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            found = sorted(c for c in p.rglob("*") if c.is_file() and _is_supported_input_file(c))
            for c in found:
                rc = c.resolve()
                if rc not in seen:
                    seen.add(rc)
                    files.append(rc)
        else:
            raise ValueError(f"Input path is neither a regular file nor directory: {raw}")
    if not files:
        raise FileNotFoundError(f"No .jsonl / .jsonl.gz / .json.gz / .parquet files found in {list(inputs)!r}")
    return files


_META_COLUMNS = (
    "metadata",
    "language",
    "lang",
    "extension",
    "ext",
    "path",
    "max_stars_repo_path",
    "url",
    "site",
    "s2fieldsofstudy",
    "extfieldsofstudy",
)


def _extract_row_meta(row: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    nested = row.get("metadata")
    if isinstance(nested, dict):
        meta.update(nested)
    for k in _META_COLUMNS:
        if k == "metadata":
            continue
        val = row.get(k)
        if val is not None and k not in meta:
            meta[k] = val
    return meta


def _extract_row_license(row: Dict[str, Any], license_col: str, default_license: Optional[str]) -> Any:
    val = row.get(license_col)
    if val is None or (isinstance(val, str) and not val.strip()) or (isinstance(val, list) and not val):
        nested = row.get("metadata")
        if isinstance(nested, dict):
            val = nested.get(license_col)
    if val is None or (isinstance(val, str) and not val.strip()) or (isinstance(val, list) and not val):
        return default_license
    return val


def iter_input_rows(
    file_path: Path,
    *,
    text_col: str,
    license_col: str,
    default_license: Optional[str],
    malformed_counter: List[int],
) -> Iterator[Tuple[Any, Any, Dict[str, Any]]]:
    """Stream `(raw_text, raw_license, meta)` tuples from JSONL, JSONL.GZ, or Parquet."""
    lname = file_path.name.lower()
    if lname.endswith(".parquet"):
        pf = pq.ParquetFile(file_path)
        try:
            avail = set(pf.schema.names)
            if text_col not in avail:
                raise ValueError(
                    f"Parquet file {file_path} missing --text-col {text_col!r}; available columns: {sorted(avail)}"
                )
            cols = [text_col]
            if license_col in avail and license_col not in cols:
                cols.append(license_col)
            for mc in _META_COLUMNS:
                if mc in avail and mc not in cols:
                    cols.append(mc)
            for batch in pf.iter_batches(batch_size=1024, columns=cols):
                bdict = batch.to_pydict()
                n_rows = len(bdict[text_col])
                for i in range(n_rows):
                    row = {c: bdict[c][i] for c in cols}
                    yield (
                        row.get(text_col),
                        _extract_row_license(row, license_col, default_license),
                        _extract_row_meta(row),
                    )
        finally:
            close_fn = getattr(pf, "close", None)
            if callable(close_fn):
                close_fn()
    else:
        opener = gzip.open if lname.endswith(".gz") else open
        with opener(file_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed_counter[0] += 1
                    continue
                if not isinstance(row, dict):
                    malformed_counter[0] += 1
                    continue
                yield (
                    row.get(text_col),
                    _extract_row_license(row, license_col, default_license),
                    _extract_row_meta(row),
                )


def _derive_subseed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{tag}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def iter_interleaved_rows(
    input_files: Sequence[Path],
    *,
    interleave: bool,
    seed: int,
    text_col: str,
    license_col: str,
    default_license: Optional[str],
    malformed_counter: List[int],
    max_open_all: int = INTERLEAVE_MAX_OPEN_ALL,
    window_size: int = INTERLEAVE_WINDOW_SIZE,
) -> Iterator[Tuple[Any, Any, Dict[str, Any]]]:
    """Stream rows sequentially or via bounded round-robin interleaving across files.

    When `interleave=True`:
      - If `len(input_files) <= max_open_all` (default 64): open all files
        simultaneously in deterministic sorted order and round-robin 1 row per file.
      - If `len(input_files) > max_open_all`: deterministically shuffle the file
        list with `--seed` and round-robin across bounded windows of `window_size`
        (default 32) open files so file descriptors are NEVER exhausted.
    All opened iterators are guaranteed to close cleanly on EOF, early break, or error.
    """
    if not interleave or len(input_files) <= 1:
        for fpath in input_files:
            it = iter_input_rows(
                fpath,
                text_col=text_col,
                license_col=license_col,
                default_license=default_license,
                malformed_counter=malformed_counter,
            )
            try:
                yield from it
            finally:
                it.close()
        return

    ordered_files = list(input_files)
    if len(ordered_files) <= max_open_all:
        windows = [ordered_files]
    else:
        file_rng = random.Random(_derive_subseed(seed, "core0-interleave-file-order"))
        file_rng.shuffle(ordered_files)
        w = max(1, int(window_size))
        windows = [ordered_files[i : i + w] for i in range(0, len(ordered_files), w)]

    for window in windows:
        active: deque[Iterator[Tuple[Any, Any, Dict[str, Any]]]] = deque()
        try:
            for fpath in window:
                active.append(
                    iter_input_rows(
                        fpath,
                        text_col=text_col,
                        license_col=license_col,
                        default_license=default_license,
                        malformed_counter=malformed_counter,
                    )
                )
            while active:
                it = active.popleft()
                try:
                    row = next(it)
                except StopIteration:
                    it.close()
                    continue
                active.append(it)
                yield row
        finally:
            while active:
                it = active.popleft()
                try:
                    it.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 5. Atomic uint16 Shard Stream Writer (`<u2` tokens + `<u8` doc_offsets)
# ---------------------------------------------------------------------------


class AtomicShardWriter:
    """Writes rolling little-endian uint16 shards with atomic fsync + os.replace."""

    def __init__(
        self,
        *,
        out_root: Path,
        subdir: str,
        prefix: str,
        shard_tokens: int,
        emit_empty_first: bool = False,
    ) -> None:
        self.out_root = out_root
        self.dest_dir = out_root / subdir
        self.dest_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_tokens = int(shard_tokens)
        self.emit_empty_first = bool(emit_empty_first)

        self.shard_idx = 0
        self.total_tokens = 0
        self.total_docs = 0
        self.shards: List[Dict[str, Any]] = []

        self._tok_fh = None
        self._tok_tmp: Optional[Path] = None
        self._cur_offsets: List[int] = [0]
        self._cur_tokens = 0
        self._write_buf = bytearray()
        self._flush_bytes = 8 * 1024 * 1024
        self._open_new_shard()

    def _open_new_shard(self) -> None:
        pid = os.getpid()
        self._tok_tmp = self.dest_dir / f"{self.prefix}_{self.shard_idx:04d}.u16.tmp.{pid}"
        self._tok_fh = open(self._tok_tmp, "wb")
        self._cur_offsets = [0]
        self._cur_tokens = 0
        self._write_buf.clear()

    def _flush_buf(self) -> None:
        if self._write_buf and self._tok_fh is not None:
            self._tok_fh.write(self._write_buf)
            self._write_buf.clear()

    def _close_current_shard(self, allow_empty: bool = False) -> None:
        if self._tok_fh is None:
            return
        self._flush_buf()
        self._tok_fh.flush()
        os.fsync(self._tok_fh.fileno())
        self._tok_fh.close()
        self._tok_fh = None

        tok_tmp = self._tok_tmp
        self._tok_tmp = None

        if self._cur_tokens == 0 and not allow_empty:
            if tok_tmp is not None and tok_tmp.exists():
                tok_tmp.unlink()
            return

        tok_final = self.dest_dir / f"{self.prefix}_{self.shard_idx:04d}.u16"
        assert tok_tmp is not None
        os.replace(tok_tmp, tok_final)

        off_final = self.dest_dir / f"{self.prefix}_{self.shard_idx:04d}.doc_offsets.u64"
        off_tmp = self.dest_dir / f"{self.prefix}_{self.shard_idx:04d}.doc_offsets.u64.tmp.{os.getpid()}"
        off_arr = np.asarray(self._cur_offsets, dtype="<u8")
        with open(off_tmp, "wb") as f_off:
            f_off.write(off_arr.tobytes())
            f_off.flush()
            os.fsync(f_off.fileno())
        os.replace(off_tmp, off_final)

        self.shards.append(
            {
                "shard_index": self.shard_idx,
                "file": str(tok_final.relative_to(self.out_root)),
                "doc_offsets_file": str(off_final.relative_to(self.out_root)),
                "num_tokens": int(self._cur_tokens),
                "num_docs": int(len(self._cur_offsets) - 1),
                "bytes": int(tok_final.stat().st_size),
                "sha256": sha256_file(tok_final),
                "doc_offsets_bytes": int(off_final.stat().st_size),
                "doc_offsets_sha256": sha256_file(off_final),
            }
        )
        self.shard_idx += 1

    def add_doc_tokens(self, token_ids: Sequence[int]) -> int:
        """Append one `[TOK_BOS, ...ids..., TOK_EOS]` document intact."""
        doc_len = len(token_ids)
        if doc_len < 2:
            return 0
        if self._cur_tokens > 0 and (self._cur_tokens + doc_len > self.shard_tokens):
            self._close_current_shard(allow_empty=False)
            self._open_new_shard()

        arr = np.asarray(token_ids, dtype="<u2")
        self._write_buf.extend(arr.tobytes())
        if len(self._write_buf) >= self._flush_bytes:
            self._flush_buf()

        self._cur_tokens += doc_len
        self._cur_offsets.append(self._cur_tokens)
        self.total_tokens += doc_len
        self.total_docs += 1
        return doc_len

    def finalize(self) -> List[Dict[str, Any]]:
        allow_empty = self.emit_empty_first and len(self.shards) == 0
        self._close_current_shard(allow_empty=allow_empty)
        return self.shards

    def abort(self) -> None:
        if self._tok_fh is not None:
            try:
                self._tok_fh.close()
            except Exception:
                pass
            self._tok_fh = None
        if self._tok_tmp is not None and self._tok_tmp.exists():
            try:
                self._tok_tmp.unlink()
            except Exception:
                pass
            self._tok_tmp = None


# ---------------------------------------------------------------------------
# 6. Core Packing Pipeline
# ---------------------------------------------------------------------------


def load_verified_tokenizer(tokenizer_path: Path = DEFAULT_TOKENIZER_PATH) -> Tuple[Tokenizer, str]:
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Core 0 64K tokenizer not found at {tokenizer_path}")
    actual_sha = sha256_file(tokenizer_path)
    if actual_sha != EXPECTED_TOKENIZER_SHA256:
        raise ValueError(
            f"Tokenizer SHA-256 mismatch for {tokenizer_path}: "
            f"got {actual_sha}, expected {EXPECTED_TOKENIZER_SHA256}"
        )
    tok = Tokenizer.from_file(str(tokenizer_path))
    if tok.get_vocab_size() != CORE0_VOCAB_SIZE:
        raise ValueError(f"Expected vocab_size={CORE0_VOCAB_SIZE}, got {tok.get_vocab_size()}")
    return tok, actual_sha


def load_verified_firewall(vault_sig_path: Path = DEFAULT_VAULT_SIG_PATH) -> Tuple[SealedVaultFirewall, str]:
    if not vault_sig_path.is_file():
        raise FileNotFoundError(f"Sealed-Vault signature index not found at {vault_sig_path}")
    actual_sha = sha256_file(vault_sig_path)
    if actual_sha != EXPECTED_VAULT_SHA256:
        raise ValueError(
            f"Sealed-Vault signatures SHA-256 mismatch for {vault_sig_path}: "
            f"got {actual_sha}, expected {EXPECTED_VAULT_SHA256}"
        )
    fw = SealedVaultFirewall.load(vault_sig_path)
    return fw, actual_sha


def pack_sidecar_shards(
    *,
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    domain: str,
    domain_kind: str,
    text_col: str = "text",
    license_col: str = "license",
    default_license: Optional[str] = None,
    shard_tokens: int = 100_000_000,
    min_chars: int = 128,
    max_chars: int = 500_000,
    target_tokens: Optional[int] = None,
    allow_stranger_domain: bool = False,
    interleave: bool = True,
    shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER,
    seed: int = DEFAULT_SEED,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    vault_sig_path: Path = DEFAULT_VAULT_SIG_PATH,
    firewall_override: Optional[SealedVaultFirewall] = None,
) -> Dict[str, Any]:
    """Run the full 6-guarantee Core 0 sidecar dataset packing pipeline on CPU."""
    t0 = time.monotonic()
    domain = validate_domain_name(domain)
    if domain_kind not in VALID_DOMAIN_KINDS:
        raise ValueError(f"--domain-kind must be one of {VALID_DOMAIN_KINDS}, got {domain_kind!r}")
    if shard_tokens <= 0:
        raise ValueError(f"--shard-tokens must be > 0, got {shard_tokens}")
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError(f"Invalid char bounds: min_chars={min_chars}, max_chars={max_chars}")
    if target_tokens is not None and target_tokens <= 0:
        raise ValueError(f"--target-tokens must be > 0, got {target_tokens}")
    if shuffle_buffer < 0:
        raise ValueError(f"--shuffle-buffer must be >= 0, got {shuffle_buffer}")

    if default_license is not None:
        ok_def, _ = is_spdx_allowed(default_license, domain_kind)
        if not ok_def:
            raise ValueError(
                f"--default-license {default_license!r} is NOT allowed for --domain-kind {domain_kind!r}!"
            )

    input_files = discover_input_files(inputs)
    tok, tok_sha = load_verified_tokenizer(tokenizer_path)
    if firewall_override is not None:
        fw = firewall_override
        vault_sha = EXPECTED_VAULT_SHA256
    else:
        fw, vault_sha = load_verified_firewall(vault_sig_path)

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    train_writer = AtomicShardWriter(
        out_root=out_root,
        subdir="train",
        prefix="shard",
        shard_tokens=shard_tokens,
        emit_empty_first=False,
    )
    val_writer = AtomicShardWriter(
        out_root=out_root,
        subdir="val",
        prefix="val",
        shard_tokens=shard_tokens,
        emit_empty_first=True,
    )

    seen_hashes: Set[bytes] = set()
    licenses_seen: Counter[str] = Counter()
    vault_reasons: Counter[str] = Counter()
    malformed_counter = [0]

    total_rows_seen = 0
    empty_text_rej = 0
    short_text_rej = 0
    too_long_text_rej = 0
    license_missing_rej = 0
    license_rejected = 0
    duplicate_exact_rej = 0
    vault_contaminated_rej = 0
    quarantine_biomed_rej = 0
    quarantine_rtl_rej = 0
    accepted_docs = 0
    utf8_bytes = 0

    shuffle_rng = random.Random(int(seed))
    reservoir: List[Tuple[str, bool, int, Tuple[str, ...]]] = []
    batch_items: List[Tuple[str, bool, int, Tuple[str, ...]]] = []
    reached_target = False

    def flush_encode_batch() -> bool:
        nonlocal reached_target, accepted_docs, utf8_bytes
        if not batch_items:
            return False
        texts = [it[0] for it in batch_items]
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc, (_, is_val, doc_nbytes, doc_lics) in zip(encs, batch_items):
            ids = enc.ids
            if not ids:
                continue
            max_id = max(ids)
            min_id = min(ids)
            if min_id < 0 or max_id >= CORE0_VOCAB_SIZE:
                raise ValueError(f"Token ID out of uint16 range [0, 65535]: [{min_id}, {max_id}]")
            seq = [TOK_BOS] + ids + [TOK_EOS]
            accepted_docs += 1
            utf8_bytes += doc_nbytes
            for lic_tag in doc_lics:
                licenses_seen[lic_tag] += 1
            if is_val:
                val_writer.add_doc_tokens(seq)
            else:
                train_writer.add_doc_tokens(seq)
                if target_tokens is not None and train_writer.total_tokens >= target_tokens:
                    reached_target = True
                    break
        batch_items.clear()
        return reached_target

    def emit_accepted(item: Tuple[str, bool, int, Tuple[str, ...]]) -> bool:
        if shuffle_buffer == 0:
            batch_items.append(item)
            if len(batch_items) >= 256:
                return flush_encode_batch()
            return False
        if len(reservoir) < shuffle_buffer:
            reservoir.append(item)
            return False
        evict_idx = shuffle_rng.randrange(shuffle_buffer)
        evicted = reservoir[evict_idx]
        reservoir[evict_idx] = item
        batch_items.append(evicted)
        if len(batch_items) >= 256:
            return flush_encode_batch()
        return False

    try:
        row_stream = iter_interleaved_rows(
            input_files,
            interleave=bool(interleave),
            seed=int(seed),
            text_col=text_col,
            license_col=license_col,
            default_license=default_license,
            malformed_counter=malformed_counter,
        )
        try:
            for raw_text, raw_lic, meta in row_stream:
                if reached_target:
                    break
                total_rows_seen += 1
                if not isinstance(raw_text, str):
                    empty_text_rej += 1
                    continue
                norm_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
                if not norm_text:
                    empty_text_rej += 1
                    continue
                if len(norm_text) < min_chars:
                    short_text_rej += 1
                    continue
                if len(norm_text) > max_chars:
                    too_long_text_rej += 1
                    continue

                # Guarantee 1: Strict Permissive SPDX Gate
                norm_lics = _normalize_license_list(raw_lic)
                if not norm_lics:
                    license_missing_rej += 1
                    continue
                lic_ok, expanded_lics = is_spdx_allowed(norm_lics, domain_kind)
                if not lic_ok:
                    license_rejected += 1
                    continue

                # Guarantee 2: Exact Document Deduplication (SHA-256 of normalized UTF-8)
                doc_utf8 = norm_text.encode("utf-8", errors="ignore")
                doc_digest = hashlib.sha256(doc_utf8).digest()
                if doc_digest in seen_hashes:
                    duplicate_exact_rej += 1
                    continue
                seen_hashes.add(doc_digest)

                # Guarantee 4: P0-6 Stranger-Domain Quarantine (active by default)
                if not allow_stranger_domain:
                    q_hit = check_quarantine(norm_text, meta)
                    if q_hit == "bio_med":
                        quarantine_biomed_rej += 1
                        continue
                    elif q_hit == "hardware_rtl_verilog":
                        quarantine_rtl_rej += 1
                        continue

                # Guarantee 3: Frozen 0.0% Sealed-Vault Decontamination Firewall
                fw_res = fw.check_text(norm_text)
                if fw_res.contaminated:
                    vault_contaminated_rej += 1
                    vault_reasons[fw_res.reason] += 1
                    continue

                # Guarantee 6: Deterministic 1% Validation Split (SHA-256[:4] % 100 == 0)
                split_bucket = int.from_bytes(doc_digest[:4], "big") % 100
                is_val = split_bucket == 0

                if emit_accepted((norm_text, is_val, len(doc_utf8), tuple(expanded_lics))):
                    break
        finally:
            row_stream.close()

        if not reached_target and reservoir:
            shuffle_rng.shuffle(reservoir)
            for item in reservoir:
                batch_items.append(item)
                if len(batch_items) >= 256:
                    if flush_encode_batch():
                        break
            reservoir.clear()

        if not reached_target:
            flush_encode_batch()

        if train_writer.total_docs == 0:
            raise RuntimeError(
                "0 accepted training documents after filtering! Check --text-col, --license-col / "
                "--default-license, --min-chars, or input dataset quality."
            )

        train_shards = train_writer.finalize()
        val_shards = val_writer.finalize()
    except Exception:
        train_writer.abort()
        val_writer.abort()
        raise

    elapsed = round(time.monotonic() - t0, 3)
    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domain": domain,
        "domain_kind": domain_kind,
        "allow_stranger_domain": bool(allow_stranger_domain),
        "interleave": bool(interleave),
        "shuffle_buffer": int(shuffle_buffer),
        "seed": int(seed),
        "tokenizer_sha256": tok_sha,
        "vault_signatures_sha256": vault_sha,
        "sealed_vault_overlap_rate": 0.0,
        "vocab_size": CORE0_VOCAB_SIZE,
        "bos_token_id": TOK_BOS,
        "eos_token_id": TOK_EOS,
        "shard_tokens_limit": int(shard_tokens),
        "min_chars": int(min_chars),
        "max_chars": int(max_chars),
        "target_tokens": int(target_tokens) if target_tokens is not None else None,
        "counts": {
            "total_rows_seen": total_rows_seen,
            "malformed_json_lines": malformed_counter[0],
            "accepted_docs": accepted_docs,
            "train_docs": train_writer.total_docs,
            "val_docs": val_writer.total_docs,
            "train_tokens": train_writer.total_tokens,
            "val_tokens": val_writer.total_tokens,
            "total_tokens": train_writer.total_tokens + val_writer.total_tokens,
            "utf8_bytes": utf8_bytes,
        },
        "rejections": {
            "empty_text": empty_text_rej,
            "short_text": short_text_rej,
            "too_long_text": too_long_text_rej,
            "license_missing": license_missing_rej,
            "license_rejected": license_rejected,
            "duplicate_exact": duplicate_exact_rej,
            "vault_contaminated": vault_contaminated_rej,
            "vault_reasons": dict(sorted(vault_reasons.items())),
            "quarantine_biomed": quarantine_biomed_rej,
            "quarantine_rtl": quarantine_rtl_rej,
        },
        "spdx_licenses_seen": dict(sorted(licenses_seen.items())),
        "train_shards": train_shards,
        "val_shards": val_shards,
        "inputs": [p.name for p in input_files],
        "elapsed_sec": elapsed,
    }
    atomic_write_json(out_root / "shard_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 7. --verify-only Full Cryptographic, Framing & SidecarTokenStream Audit
# ---------------------------------------------------------------------------


def _safe_resolve_under(root: Path, rel_path: str) -> Path:
    root_res = root.resolve()
    cand = (root_res / rel_path).resolve()
    try:
        cand.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"Path traversal detected in manifest entry: {rel_path!r}") from exc
    return cand


def verify_sidecar_shards(output_dir: str | Path) -> Dict[str, Any]:
    """Audit an existing packed output directory; returns pass/fail receipt."""
    out_root = Path(output_dir).resolve()
    errors: List[str] = []
    manifest_path = out_root / "shard_manifest.json"
    if not manifest_path.is_file():
        return {
            "verified": False,
            "output_dir": str(out_root),
            "errors": [f"Missing shard_manifest.json at {manifest_path}"],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "verified": False,
            "output_dir": str(out_root),
            "errors": [f"Failed to parse shard_manifest.json: {exc}"],
        }

    # 1. Domain, kind, tokenizer & vault SHA-256, and 0.0% overlap check
    try:
        validate_domain_name(str(manifest.get("domain", "")))
    except ValueError as exc:
        errors.append(str(exc))

    domain_kind = manifest.get("domain_kind")
    if domain_kind not in VALID_DOMAIN_KINDS:
        errors.append(f"Invalid domain_kind in manifest: {domain_kind!r}")

    if manifest.get("tokenizer_sha256") != EXPECTED_TOKENIZER_SHA256:
        errors.append(
            f"tokenizer_sha256 mismatch: {manifest.get('tokenizer_sha256')!r} != {EXPECTED_TOKENIZER_SHA256!r}"
        )
    if manifest.get("vault_signatures_sha256") != EXPECTED_VAULT_SHA256:
        errors.append(
            f"vault_signatures_sha256 mismatch: {manifest.get('vault_signatures_sha256')!r} != {EXPECTED_VAULT_SHA256!r}"
        )
    if float(manifest.get("sealed_vault_overlap_rate", -1.0)) != 0.0:
        errors.append(
            f"sealed_vault_overlap_rate must be 0.0, got {manifest.get('sealed_vault_overlap_rate')!r}"
        )
    if int(manifest.get("bos_token_id", -1)) != TOK_BOS or int(manifest.get("eos_token_id", -1)) != TOK_EOS:
        errors.append("Manifest bos_token_id / eos_token_id mismatch (expected 65472 / 65473)")

    # 2. Verify every recorded SPDX license passes the gate
    spdx_seen = manifest.get("spdx_licenses_seen")
    if not isinstance(spdx_seen, dict) or not spdx_seen:
        errors.append("Manifest spdx_licenses_seen is missing or empty")
    elif domain_kind in VALID_DOMAIN_KINDS:
        for lic_tag in spdx_seen:
            ok_lic, _ = is_spdx_allowed(lic_tag, domain_kind)
            if not ok_lic:
                errors.append(f"Disallowed SPDX license in manifest for {domain_kind}: {lic_tag!r}")

    # 3. Verify every train & val shard: SHA-256, byte lengths, offsets, BOS/EOS framing
    train_shards = manifest.get("train_shards") or []
    val_shards = manifest.get("val_shards") or []
    if not train_shards:
        errors.append("Manifest contains 0 train_shards")

    checked_shards = 0
    total_train_tokens = 0
    total_train_docs = 0
    total_val_tokens = 0
    total_val_docs = 0
    max_train_shard_tokens = 0

    for split_name, shard_list in (("train", train_shards), ("val", val_shards)):
        for entry in shard_list:
            checked_shards += 1
            try:
                tok_p = _safe_resolve_under(out_root, str(entry["file"]))
                off_p = _safe_resolve_under(out_root, str(entry["doc_offsets_file"]))
            except Exception as exc:
                errors.append(f"{split_name} shard path error: {exc}")
                continue

            if not tok_p.is_file():
                errors.append(f"Missing token shard file: {tok_p}")
                continue
            if not off_p.is_file():
                errors.append(f"Missing doc_offsets file: {off_p}")
                continue

            exp_toks = int(entry["num_tokens"])
            exp_docs = int(entry["num_docs"])
            exp_bytes = int(entry["bytes"])
            exp_off_bytes = int(entry["doc_offsets_bytes"])

            actual_tok_bytes = tok_p.stat().st_size
            actual_off_bytes = off_p.stat().st_size
            if actual_tok_bytes != exp_bytes or actual_tok_bytes != exp_toks * 2:
                errors.append(
                    f"{entry['file']}: byte length {actual_tok_bytes} != expected {exp_bytes} (num_tokens={exp_toks})"
                )
            if actual_off_bytes != exp_off_bytes or actual_off_bytes != (exp_docs + 1) * 8:
                errors.append(
                    f"{entry['doc_offsets_file']}: byte length {actual_off_bytes} != expected {exp_off_bytes} (num_docs={exp_docs})"
                )

            actual_tok_sha = sha256_file(tok_p)
            if actual_tok_sha != entry["sha256"]:
                errors.append(
                    f"{entry['file']}: SHA-256 mismatch ({actual_tok_sha} != {entry['sha256']})"
                )
            actual_off_sha = sha256_file(off_p)
            if actual_off_sha != entry["doc_offsets_sha256"]:
                errors.append(
                    f"{entry['doc_offsets_file']}: SHA-256 mismatch ({actual_off_sha} != {entry['doc_offsets_sha256']})"
                )

            # Validate offsets monotonicity & BOS/EOS boundaries
            offs = np.fromfile(off_p, dtype="<u8")
            if offs.size != exp_docs + 1:
                errors.append(f"{entry['doc_offsets_file']}: len(offsets)={offs.size} != {exp_docs + 1}")
                continue
            if int(offs[0]) != 0 or int(offs[-1]) != exp_toks:
                errors.append(
                    f"{entry['doc_offsets_file']}: endpoints [{offs[0]}, {offs[-1]}] != [0, {exp_toks}]"
                )
                continue
            if exp_docs > 0:
                diffs = np.diff(offs.astype(np.int64))
                if int(diffs.min()) < 2:
                    errors.append(
                        f"{entry['doc_offsets_file']}: non-increasing or <2-token doc detected (min_len={int(diffs.min())})"
                    )
                    continue
                mm = np.memmap(tok_p, dtype="<u2", mode="r")
                starts = offs[:-1].astype(np.int64)
                ends = offs[1:].astype(np.int64) - 1
                bos_bad = int(np.count_nonzero(mm[starts] != TOK_BOS))
                eos_bad = int(np.count_nonzero(mm[ends] != TOK_EOS))
                del mm
                if bos_bad > 0 or eos_bad > 0:
                    errors.append(
                        f"{entry['file']}: BOS/EOS framing failure (bos_bad={bos_bad}, eos_bad={eos_bad})"
                    )

            if split_name == "train":
                total_train_tokens += exp_toks
                total_train_docs += exp_docs
                max_train_shard_tokens = max(max_train_shard_tokens, exp_toks)
            else:
                total_val_tokens += exp_toks
                total_val_docs += exp_docs

    counts = manifest.get("counts") or {}
    if int(counts.get("train_tokens", -1)) != total_train_tokens:
        errors.append(
            f"Manifest counts.train_tokens={counts.get('train_tokens')} != summed {total_train_tokens}"
        )
    if int(counts.get("val_tokens", -1)) != total_val_tokens:
        errors.append(
            f"Manifest counts.val_tokens={counts.get('val_tokens')} != summed {total_val_tokens}"
        )
    if int(counts.get("train_docs", -1)) != total_train_docs:
        errors.append(
            f"Manifest counts.train_docs={counts.get('train_docs')} != summed {total_train_docs}"
        )
    if int(counts.get("val_docs", -1)) != total_val_docs:
        errors.append(
            f"Manifest counts.val_docs={counts.get('val_docs')} != summed {total_val_docs}"
        )

    # 4. Verify SidecarTokenStream can open train/ and serve a valid batch
    stream_ok = False
    stream_seq_len = 0
    train_dir = out_root / "train"
    if not errors and max_train_shard_tokens >= 3:
        try:
            from core0_lab.sidecar_forge.train_sidecar_pack import SidecarTokenStream

            stream_seq_len = min(512, max(2, max_train_shard_tokens - 1))
            stream = SidecarTokenStream(
                name=f"verify_{manifest['domain']}",
                shard_dir=train_dir,
                vocab_size=CORE0_VOCAB_SIZE,
                seq_len=stream_seq_len,
                rank=0,
                world_size=1,
                allow_synthetic=False,
            )
            batch = stream.next_batch(1)
            toks_t = batch["token_ids"]
            if tuple(toks_t.shape) != (1, stream_seq_len):
                errors.append(f"SidecarTokenStream batch shape {tuple(toks_t.shape)} != (1, {stream_seq_len})")
            else:
                stream_ok = True
        except Exception as exc:
            errors.append(f"SidecarTokenStream read check failed: {exc}")
    elif not errors:
        errors.append(f"Train shards too small for SidecarTokenStream ({max_train_shard_tokens} tokens)")

    return {
        "verified": len(errors) == 0,
        "output_dir": str(out_root),
        "domain": manifest.get("domain"),
        "domain_kind": domain_kind,
        "checked_shards": checked_shards,
        "train_shards": len(train_shards),
        "val_shards": len(val_shards),
        "train_docs": total_train_docs,
        "val_docs": total_val_docs,
        "train_tokens": total_train_tokens,
        "val_tokens": total_val_tokens,
        "sealed_vault_overlap_rate": manifest.get("sealed_vault_overlap_rate"),
        "sidecar_token_stream_ok": stream_ok,
        "sidecar_token_stream_seq_len": stream_seq_len,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Core 0 CPU-Only Turnkey Sidecar Dataset Packer & Cryptographic Auditor (Apache-2.0)."
    )
    p.add_argument(
        "--input",
        nargs="+",
        default=None,
        help="Input file(s) or directory(ies) containing .jsonl, .jsonl.gz, .json.gz, or .parquet files.",
    )
    p.add_argument("--output-dir", default=None, help="Output directory for train/, val/, and shard_manifest.json.")
    p.add_argument("--domain", default=None, help="Domain pack name (validated via PACK_NAME_RE, e.g. 'stem' or 'coding').")
    p.add_argument(
        "--domain-kind",
        choices=VALID_DOMAIN_KINDS,
        default=None,
        help=(
            "SPDX license policy tier: 'coding' (strict permissive OSS code only), "
            "'coding-mixed' (permissive OSS code + CC-BY/CC-BY-SA/ODC-By coding Q&A/docs), "
            "or 'stem'/'prose' (permissive OSS + CC-BY/CC-BY-SA/PD/ODC-By)."
        ),
    )
    p.add_argument("--text-col", default="text", help="Text column/field name (default: 'text').")
    p.add_argument("--license-col", default="license", help="License column/field name (default: 'license').")
    p.add_argument(
        "--default-license",
        default=None,
        help="Optional fallback SPDX license ONLY for datasets with a single verified uniform SPDX license.",
    )
    p.add_argument(
        "--shard-tokens",
        type=int,
        default=100_000_000,
        help="Max tokens per .u16 shard before rolling cleanly on a doc boundary (default: 100000000).",
    )
    p.add_argument("--min-chars", type=int, default=128, help="Minimum normalized document length in chars (default: 128).")
    p.add_argument("--max-chars", type=int, default=500_000, help="Maximum normalized document length in chars (default: 500000).")
    p.add_argument(
        "--target-tokens",
        type=int,
        default=None,
        help="Optional training token cap; stops cleanly once packed train tokens >= target.",
    )
    p.add_argument(
        "--interleave",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Deterministically round-robin interleave rows across all discovered input files "
            "(bounded to 32-file windows when >64 files). Default: --interleave (use --no-interleave to disable)."
        ),
    )
    p.add_argument(
        "--shuffle-buffer",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER,
        help=(
            f"Deterministic reservoir shuffle buffer size in accepted documents before sharding "
            f"(default: {DEFAULT_SHUFFLE_BUFFER}; 0 disables)."
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic PRNG seed for multi-file window ordering and reservoir shuffling (default: {DEFAULT_SEED}).",
    )
    p.add_argument(
        "--allow-stranger-domain",
        action="store_true",
        default=False,
        help="Disable P0-6 bio_med & hardware_rtl_verilog quarantine (ONLY when intentionally building a bio_med/RTL pack).",
    )
    p.add_argument(
        "--verify-only",
        default=None,
        help="Audit an existing packed output directory (SHA-256s, BOS/EOS offsets, SPDX, 0%% vault overlap, SidecarTokenStream) and exit 0 iff PASS.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_only:
        receipt = verify_sidecar_shards(args.verify_only)
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["verified"] else 1

    missing = [
        flag
        for flag, val in (
            ("--input", args.input),
            ("--output-dir", args.output_dir),
            ("--domain", args.domain),
            ("--domain-kind", args.domain_kind),
        )
        if not val
    ]
    if missing:
        parser.error(f"Missing required arguments when not using --verify-only: {', '.join(missing)}")

    manifest = pack_sidecar_shards(
        inputs=args.input,
        output_dir=args.output_dir,
        domain=args.domain,
        domain_kind=args.domain_kind,
        text_col=args.text_col,
        license_col=args.license_col,
        default_license=args.default_license,
        shard_tokens=args.shard_tokens,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        target_tokens=args.target_tokens,
        allow_stranger_domain=args.allow_stranger_domain,
        interleave=args.interleave,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
