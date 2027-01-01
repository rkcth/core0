# SPDX-License-Identifier: Apache-2.0
"""Carbon-Hardened Tier-1 / Tier-2 Multi-Head Engram Table Primitives.

Directly enforces every P0/P1 mathematical and systems invariant from:
  - 08_UNIFIED_ENGRAM_KB_DESIGN.md (v3)
  - 09_CARBON_HIGH_TIERED_ENGRAM_REVIEW.md (P0-2, P0-3, P0-4, P1-1)
  - Dual clean-context audits (Gemini Carbon High + Amazon Ergo 1.0)

Key invariants:
  1. Code-safe static uint32_t[65,536] canonicalizer LUT with explicit
     ``token_encoding`` support ("decoded_utf8", "sentencepiece",
     "gpt2_byte_bpe"): preserves casing on identifiers/symbols and keeps
     operators/punctuation & indentation intact; folds only safe non-code
     whitespace/formatting invariants.
  2. 4-head x 8d multi-head hashing (32d/order, 160d across unigram + 4 n-gram
     orders) + 2-bit saturating Bloom write-admission filter (count >= 3) with
     DDP cross-rank counter synchronization.
  3. INT8 symmetric master weights + FP32 per-row EMA RMSProp (beta2=0.999,
     eps=1e-8) + stateless SplitMix64 counter-based Stochastic Rounding (zero
     dead-zone at small LR, bit-exact DDP parity) + damped RMS (c = 1.0) ->
     chunked Radiance-native symmetric INT4 ([-7, +7], 16 B/32d row) QAT/STE.
  4. Zero-atomic deterministic FP64 segmented binary-tree sparse gradient
     reduction + deadlock-free DDP synchronization across ranks (including
     ranks with 0 admitted rows).
  5. Turn-scoped Tier-2 e_pack -> e_null override (with damped-RMS bounded
     e_null and DDP unused-param anchor; leaving 0%-dropout Tier-1 untouched)
     + Layer-0 CAST Top-1/2 FP32 convex mixing (sum w_i = 1) with prompt_mask
     and post-sum RMS delta clamping.
"""

from __future__ import annotations

import unicodedata
import weakref
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Code-Safe Static uint32_t[65,536] Canonicalizer LUT (Carbon P0-3 Fix)
# ---------------------------------------------------------------------------

_UNICODE_SPACE_VARIANTS = frozenset(
    {
        "\u00a0",  # NO-BREAK SPACE
        "\u2000",  # EN QUAD
        "\u2001",  # EM QUAD
        "\u2002",  # EN SPACE
        "\u2003",  # EM SPACE
        "\u2004",  # THREE-PER-EM SPACE
        "\u2005",  # FOUR-PER-EM SPACE
        "\u2006",  # SIX-PER-EM SPACE
        "\u2007",  # FIGURE SPACE
        "\u2008",  # PUNCTUATION SPACE
        "\u2009",  # THIN SPACE
        "\u200a",  # HAIR SPACE
        "\u202f",  # NARROW NO-BREAK SPACE
        "\u205f",  # MEDIUM MATHEMATICAL SPACE
        "\u3000",  # IDEOGRAPHIC SPACE
    }
)

_ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff"})


def _build_gpt2_unicode_to_byte() -> Dict[str, int]:
    """Standard GPT-2 byte-level BPE unicode-to-byte inverse table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_CHAR_TO_BYTE = _build_gpt2_unicode_to_byte()


def _decode_token_by_encoding(
    token: str,
    token_encoding: Literal["decoded_utf8", "sentencepiece", "gpt2_byte_bpe"],
) -> Tuple[bool, str]:
    """Decode a tokenizer vocabulary piece cleanly according to its encoding.

    Returns ``(decoded_ok, text)``. For partial UTF-8 byte-level BPE fragments
    that cannot decode to valid UTF-8, returns ``(False, raw_token)`` so they
    stay strictly distinct and never collide with valid text tokens.
    """
    if token_encoding == "decoded_utf8":
        return True, token
    if token_encoding == "sentencepiece":
        # SentencePiece uses '\u2581' ('▁') exclusively as space marker.
        return True, token.replace("\u2581", " ")
    if token_encoding == "gpt2_byte_bpe":
        # Decode GPT-2 byte-level BPE characters (e.g. 'Ġ' -> 0x20, 'Ċ' -> 0x0A,
        # 'ĉ' -> 0x09) back to true bytes before UTF-8 decoding.
        if not all(ch in _GPT2_CHAR_TO_BYTE for ch in token):
            return False, token
        raw_bytes = bytes(_GPT2_CHAR_TO_BYTE[ch] for ch in token)
        try:
            return True, raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return False, token
    raise ValueError(f"Unsupported token_encoding: {token_encoding!r}")


def _canonicalize_token_string(
    token: str,
    token_encoding: Literal["decoded_utf8", "sentencepiece", "gpt2_byte_bpe"] = "decoded_utf8",
) -> str:
    """Compute a code-safe canonical representation for a single vocabulary token.

    Strict invariants:
      - NEVER strips ASCII punctuation or operators (==, !=, ->, ::, **, {, }).
      - NEVER folds case on identifiers or words (Foo != foo, Self != self,
        CO != Co != co, camelCase != camelcase).
      - NEVER collapses indentation (2+ spaces, tabs, newlines stay distinct).
      - Folds ONLY safe non-code whitespace/formatting invariants:
          * Explicit encoding decoding (SentencePiece '▁', GPT-2 byte-BPE 'Ġ'/'Ċ'/'ĉ')
            without conflating GPT-2 'Ċ' (newline) with a letter or corrupting
            Maltese 'Ġ' in decoded UTF-8.
          * Single Unicode space variants (e.g. NBSP '\\u00a0', thin space '\\u2009')
            as standalone space or single word-boundary prefix on purely alphabetic
            words normalize to ASCII ' '.
          * Purely alphabetic words undergo NFC composition and strip invisible
            zero-width formatting characters (ZWSP/BOM).
    """
    if not token:
        return token

    decoded_ok, text = _decode_token_by_encoding(token, token_encoding)
    if not decoded_ok:
        # Preserve undecodable partial UTF-8 byte fragments verbatim with tag.
        return "\x00RAW:" + token

    # Preserve pure whitespace / indentation tokens verbatim (e.g. " ", "  ", "\t", "\n").
    if text.isspace() or all(ch in _UNICODE_SPACE_VARIANTS or ch.isspace() for ch in text):
        if len(text) == 1 and text in _UNICODE_SPACE_VARIANTS:
            return " "
        return text

    # Detect a single leading space (or single Unicode space variant) followed by non-space.
    has_single_lead_space = False
    payload = text
    if text[0] == " " or text[0] in _UNICODE_SPACE_VARIANTS:
        rest = text[1:]
        if rest and not (rest[0].isspace() or rest[0] in _UNICODE_SPACE_VARIANTS):
            has_single_lead_space = True
            payload = rest

    # Strip zero-width invisibles ONLY if NFC-normalizing leaves a purely alphabetic payload.
    cleaned = "".join(ch for ch in payload if ch not in _ZERO_WIDTH_CHARS)
    if cleaned:
        norm_payload = unicodedata.normalize("NFC", cleaned)
        if norm_payload and norm_payload.isalpha():
            return (" " + norm_payload) if has_single_lead_space else norm_payload

    return text


def build_code_safe_lut(
    vocab_tokens: Sequence[str],
    vocab_size: int = 65_536,
    token_encoding: Literal["decoded_utf8", "sentencepiece", "gpt2_byte_bpe"] = "decoded_utf8",
) -> torch.Tensor:
    """Build a static uint32_t[vocab_size] code-safe canonicalizer LUT.

    Args:
        vocab_tokens: Sequence of vocabulary strings indexed by token ID.
        vocab_size: Total LUT length (default 65,536 for Core0 Bus ABI v1).
        token_encoding: Tokenizer piece format ("decoded_utf8", "sentencepiece",
            or "gpt2_byte_bpe").

    Returns:
        ``torch.Tensor`` of shape ``[vocab_size]`` and dtype ``torch.uint32``.
    """
    if len(vocab_tokens) > vocab_size:
        raise ValueError(
            f"len(vocab_tokens)={len(vocab_tokens)} exceeds vocab_size={vocab_size}"
        )

    canon_to_id: Dict[str, int] = {}
    lut_list: List[int] = list(range(vocab_size))

    for tid, raw_tok in enumerate(vocab_tokens):
        canon = _canonicalize_token_string(raw_tok, token_encoding=token_encoding)
        if canon not in canon_to_id:
            canon_to_id[canon] = tid
        lut_list[tid] = canon_to_id[canon]

    return torch.tensor(lut_list, dtype=torch.int64).to(torch.uint32)


def canonicalize_token_ids(
    token_ids: torch.Tensor,
    lut: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    validate_bounds: bool = True,
) -> torch.Tensor:
    """Apply a canonicalizer LUT to integer token IDs in O(1).

    Rejects negative or out-of-range token IDs when ``validate_bounds=True``
    (if ``valid_mask`` is supplied, invalid/padded positions are masked to 0
    before indexing and only valid positions are bounds-checked).
    """
    idx = token_ids.to(dtype=torch.int64)
    vocab_size = lut.shape[0]
    if valid_mask is not None:
        if valid_mask.shape != token_ids.shape:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} != token_ids shape {tuple(token_ids.shape)}"
            )
        if validate_bounds:
            bad = valid_mask & ((idx < 0) | (idx >= vocab_size))
            if bool(bad.any()):
                raise IndexError(
                    f"Out-of-bounds token_ids in valid positions (expected [0, {vocab_size}))"
                )
        idx = torch.where(valid_mask, idx, torch.zeros_like(idx))
    elif validate_bounds:
        if idx.numel() > 0:
            min_id = int(idx.min().item())
            max_id = int(idx.max().item())
            if min_id < 0 or max_id >= vocab_size:
                raise IndexError(
                    f"token_ids out of bounds [{min_id}, {max_id}] for vocab_size={vocab_size}"
                )

    lut_i64 = lut if (lut.dtype == torch.int64 and lut.device == idx.device) else lut.to(
        device=idx.device, dtype=torch.int64
    )
    return lut_i64[idx]


# ---------------------------------------------------------------------------
# 2. Deterministic 64-Bit Vectorized Hashing & 2-Bit Saturating Bloom Filter
# ---------------------------------------------------------------------------

_MASK63 = 0x7FFF_FFFF_FFFF_FFFF
_MUL1 = -7046029254386353131  # 0x9E3779B97F4A7C15
_MUL2 = -4658895280553007687  # 0xBF58476D1CE4E5B9
_MUL3 = -7723592293110705685  # 0x94D049BB133111EB
_FP16_MAX = 65_504.0


def _to_i64(v: int) -> int:
    """Wrap an arbitrary Python int into signed 64-bit range [-2^63, 2^63 - 1]."""
    v &= 0xFFFF_FFFF_FFFF_FFFF
    return v - (1 << 64) if v >= (1 << 63) else v


def _splitmix64_mix(x: torch.Tensor) -> torch.Tensor:
    """Bijective 64-bit SplitMix64 finalizer using wrapping int64 arithmetic."""
    z = x + _MUL1
    z = (z ^ ((z >> 30) & 0x0000_0003_FFFF_FFFF)) * _MUL2
    z = (z ^ ((z >> 27) & 0x0000_001F_FFFF_FFFF)) * _MUL3
    z = z ^ ((z >> 31) & 0x0000_0001_FFFF_FFFF)
    return z


def hash_ngram_keys(
    tokens_tuple: Sequence[torch.Tensor],
    order_salt: int,
) -> torch.Tensor:
    """Hash a tuple of canonical token-ID tensors into deterministic int64 keys."""
    h = torch.full_like(tokens_tuple[0], fill_value=_to_i64(order_salt), dtype=torch.int64)
    for pos, tok in enumerate(tokens_tuple):
        pos_salt = _to_i64((pos + 1) * _MUL1)
        h = _splitmix64_mix(h ^ (tok.to(torch.int64) + pos_salt))
    return h


def hash_to_buckets(
    keys: torch.Tensor,
    seed: int,
    num_buckets: int,
) -> torch.Tensor:
    """Map int64 keys into [0, num_buckets) via independent seeded SplitMix64.

    Uses bitmasking automatically when ``num_buckets`` is a power of two.
    """
    h = _splitmix64_mix(keys ^ _to_i64(seed))
    if (num_buckets & (num_buckets - 1)) == 0:
        return h & (num_buckets - 1)
    return (h & _MASK63) % num_buckets


def _stateless_uniform_01(
    global_step: int | torch.Tensor,
    subtable_id: int | torch.Tensor,
    row_ids: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Stateless counter-based PRNG in [0, 1) keyed on (step, subtable, row, col).

    Bit-identical across CPU, CUDA/ROCm, and DDP ranks with zero mutable RNG state.
    Accepts either a Python int or a 0-D int64 tensor for ``global_step``, and
    either a Python int or a 1-D ``[U]`` int64 tensor for ``subtable_id`` so
    fused multi-subtable updates stay 100% bit-exact without host syncs.
    """
    device = row_ids.device
    cols = torch.arange(dim, dtype=torch.int64, device=device).unsqueeze(0)  # [1, D]
    if isinstance(global_step, torch.Tensor):
        step_salt = global_step.to(device=device, dtype=torch.int64) * _MUL1
    else:
        step_salt = _to_i64(int(global_step) * _MUL1)
    if isinstance(subtable_id, torch.Tensor):
        sub_salt = subtable_id.to(device=device, dtype=torch.int64).unsqueeze(1) * _MUL2
    else:
        sub_salt = _to_i64(int(subtable_id) * _MUL2)
    base = (
        row_ids.to(torch.int64).unsqueeze(1)
        ^ step_salt
        ^ sub_salt
    )
    mixed = _splitmix64_mix(base ^ (cols * _MUL3))
    # Extract 24 uniform mantissa bits -> exact float32 in [0, 1).
    u24 = ((mixed >> 39) & 0x00FF_FFFF).to(torch.float32)
    return u24 * (1.0 / float(1 << 24))


class BloomAdmissionFilter(nn.Module):
    """2-bit saturating counting Bloom filter for write admission (count >= 3).

    Storage: 4 two-bit counters packed per uint8 byte (~32 MB for 128M counters).
    Supports cross-rank DDP synchronization via ``sync_ddp()`` (exact per-step
    observed key synchronization or full-buffer counter merge) so all DDP ranks
    share identical admission masks.
    """

    def __init__(
        self,
        num_counters: int = 1 << 20,
        num_hashes: int = 3,
        threshold: int = 3,
        seed_base: int = 0x51A7_1001,
    ) -> None:
        super().__init__()
        if num_counters <= 0 or (num_counters % 4) != 0:
            raise ValueError("num_counters must be a positive multiple of 4")
        if not (1 <= threshold <= 3):
            raise ValueError("2-bit saturating counter threshold must be in [1, 3]")
        if num_hashes < 1:
            raise ValueError("num_hashes must be >= 1")

        self.num_counters = int(num_counters)
        self.num_hashes = int(num_hashes)
        self.threshold = int(threshold)
        self.seeds = tuple(
            _to_i64(seed_base + i * 0x9E37_79B9) for i in range(num_hashes)
        )
        self.register_buffer(
            "_seeds_tensor",
            torch.tensor(self.seeds, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "packed_counters",
            torch.zeros(self.num_counters // 4, dtype=torch.uint8),
        )
        # Per-step pending observed key counts for exact DDP admission sync.
        self._pending_obs_keys: List[torch.Tensor] = []

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self._seeds_tensor.dtype != torch.int64:
            self._buffers["_seeds_tensor"] = self._seeds_tensor.to(dtype=torch.int64)
        return res

    def _hash_all_seeds(self, flat_keys: torch.Tensor) -> torch.Tensor:
        """Hash flat int64 keys across all Bloom seeds in one vectorized pass -> [H, N]."""
        mixed = _splitmix64_mix(
            flat_keys.unsqueeze(0) ^ self._seeds_tensor.to(device=flat_keys.device).unsqueeze(1)
        )
        if (self.num_counters & (self.num_counters - 1)) == 0:
            return mixed & (self.num_counters - 1)
        return (mixed & _MASK63) % self.num_counters

    def _read_counters_at(self, positions: torch.Tensor) -> torch.Tensor:
        byte_idx = positions >> 2
        bit_shift = ((positions & 3) << 1).to(torch.uint8)
        raw_bytes = self.packed_counters[byte_idx]
        return ((raw_bytes >> bit_shift) & 0x03).to(torch.int32)

    @torch.no_grad()
    def query_counts(self, keys: torch.Tensor) -> torch.Tensor:
        """Return minimum 2-bit count across all Bloom hash positions (int32)."""
        flat = keys.reshape(-1)
        if flat.numel() == 0:
            return torch.empty_like(keys, dtype=torch.int32)
        pos = self._hash_all_seeds(flat)  # [H, N]
        counts = self._read_counters_at(pos)  # [H, N]
        return counts.amin(dim=0).view(keys.shape)

    @torch.no_grad()
    def is_admitted(self, keys: torch.Tensor) -> torch.Tensor:
        """Return bool mask indicating keys with saturating count >= threshold."""
        return self.query_counts(keys) >= self.threshold

    @torch.no_grad()
    def _apply_key_increments(
        self, uniq_keys: torch.Tensor, multiplicities: torch.Tensor
    ) -> None:
        """Increment 2-bit saturating counters for unique keys in one batched pass."""
        if uniq_keys.numel() == 0:
            return
        device = self.packed_counters.device
        uniq_keys = uniq_keys.to(device=device, dtype=torch.int64)
        multiplicities = multiplicities.to(device=device, dtype=torch.int64)

        # Batch all Bloom hash seeds together into ONE sort + reduce + byte-pack pass!
        pos = self._hash_all_seeds(uniq_keys).reshape(-1)
        mults = multiplicities.unsqueeze(0).expand(self.num_hashes, -1).reshape(-1)

        order = torch.argsort(pos)
        sorted_pos = pos[order]
        sorted_mult = mults[order]
        uniq_pos, counts = torch.unique_consecutive(sorted_pos, return_counts=True)

        # Exact int64 segment sum via prefix sum (zero GPU-CPU .all() sync!).
        prefix = sorted_mult.cumsum(dim=0)
        ends = counts.cumsum(dim=0) - 1
        prev_ends = ends - counts
        prev_vals = torch.where(
            prev_ends >= 0,
            prefix[prev_ends.clamp(min=0)],
            torch.zeros_like(ends),
        )
        delta = prefix[ends] - prev_vals

        cur = self._read_counters_at(uniq_pos).to(torch.int64)
        new_val = torch.clamp(cur + delta, max=3).to(torch.int32)

        # Group by byte index so disjoint 2-bit lanes within a byte never clobber.
        byte_idx = uniq_pos >> 2
        bit_shift = ((uniq_pos & 3) << 1).to(torch.int32)
        # uniq_pos is strictly ascending => byte_idx is non-decreasing.
        uniq_bytes, byte_counts = torch.unique_consecutive(byte_idx, return_counts=True)

        lane_mask = torch.tensor(0x03, dtype=torch.int32, device=device) << bit_shift
        lane_vals = new_val << bit_shift

        # Integer segment sum equals bitwise OR because lanes within a byte are disjoint.
        b_ends = byte_counts.cumsum(dim=0) - 1
        b_prev = b_ends - byte_counts

        cm_pref = lane_mask.cumsum(dim=0)
        cm_prev = torch.where(b_prev >= 0, cm_pref[b_prev.clamp(min=0)], torch.zeros_like(b_ends))
        clear_mask = cm_pref[b_ends] - cm_prev

        sb_pref = lane_vals.cumsum(dim=0)
        sb_prev = torch.where(b_prev >= 0, sb_pref[b_prev.clamp(min=0)], torch.zeros_like(b_ends))
        set_bits = sb_pref[b_ends] - sb_prev

        old_bytes = self.packed_counters[uniq_bytes].to(torch.int32)
        updated_bytes = ((old_bytes & (~clear_mask & 0xFF)) | set_bits).to(torch.uint8)
        self.packed_counters[uniq_bytes] = updated_bytes

    @torch.no_grad()
    def observe(
        self,
        keys: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        record_for_ddp: bool = False,
    ) -> torch.Tensor:
        """Deterministically increment 2-bit counters for observed keys.

        Skips counter writes for keys already saturated at count == 3 (bit-exact
        optimization since min_h(c_h) == 3 iff all hash lanes are already 3).
        When ``record_for_ddp=True``, still buffers all valid observed keys so
        ``sync_ddp()`` applies peer-rank observations identically across ranks.
        """
        flat = keys.reshape(-1)
        pre_counts = self.query_counts(keys)

        if record_for_ddp:
            active_keys = flat[valid_mask.reshape(-1)] if valid_mask is not None else flat
            if active_keys.numel() > 0:
                self._pending_obs_keys.append(active_keys.detach())

        # Any key with pre_counts == 3 already has ALL 2-bit lanes saturated at 3.
        needs_inc = pre_counts < 3
        if valid_mask is not None:
            needs_inc = needs_inc & valid_mask

        inc_keys = flat[needs_inc.reshape(-1)]
        if inc_keys.numel() > 0:
            uniq_keys, multiplicities = torch.unique(inc_keys, return_counts=True)
            self._apply_key_increments(uniq_keys, multiplicities)
            admitted = self.is_admitted(keys)
        else:
            admitted = pre_counts >= self.threshold

        if valid_mask is not None:
            admitted = admitted & valid_mask
        return admitted

    @torch.no_grad()
    def sync_ddp(self, process_group: Optional[object] = None) -> None:
        """Synchronize Bloom counters across all DDP ranks identically.

        All-gathers pending local observed keys from peer ranks and applies
        peer-rank increments locally (so rank0=2 + rank1=2 -> global=4 >= 3
        and all ranks have bit-identical ``packed_counters``!).
        """
        if not (dist.is_available() and dist.is_initialized()):
            self._pending_obs_keys.clear()
            return
        world_size = dist.get_world_size(process_group)
        if world_size <= 1:
            self._pending_obs_keys.clear()
            return

        rank = dist.get_rank(process_group)
        device = self.packed_counters.device
        if self._pending_obs_keys:
            local_keys = torch.cat(self._pending_obs_keys, dim=0).to(device=device, dtype=torch.int64)
            u_keys, u_mults = torch.unique(local_keys, return_counts=True)
        else:
            u_keys = torch.empty(0, dtype=torch.int64, device=device)
            u_mults = torch.empty(0, dtype=torch.int64, device=device)
        self._pending_obs_keys.clear()

        local_n = torch.tensor([u_keys.numel()], dtype=torch.int64, device=device)
        counts = [torch.zeros_like(local_n) for _ in range(world_size)]
        dist.all_gather(counts, local_n, group=process_group)
        max_n = int(max(int(c.item()) for c in counts))
        if max_n == 0:
            return

        pad_k = torch.zeros(max_n, dtype=torch.int64, device=device)
        pad_m = torch.zeros(max_n, dtype=torch.int64, device=device)
        n_loc = u_keys.numel()
        if n_loc > 0:
            pad_k[:n_loc] = u_keys
            pad_m[:n_loc] = u_mults

        g_k = [torch.zeros_like(pad_k) for _ in range(world_size)]
        g_m = [torch.zeros_like(pad_m) for _ in range(world_size)]
        dist.all_gather(g_k, pad_k, group=process_group)
        dist.all_gather(g_m, pad_m, group=process_group)

        # Apply ONLY peer ranks (our own rank's counts were already applied in observe()).
        peer_k: List[torch.Tensor] = []
        peer_m: List[torch.Tensor] = []
        for r in range(world_size):
            if r == rank:
                continue
            nr = int(counts[r].item())
            if nr > 0:
                peer_k.append(g_k[r][:nr])
                peer_m.append(g_m[r][:nr])

        if peer_k:
            all_peer_k = torch.cat(peer_k, dim=0)
            all_peer_m = torch.cat(peer_m, dim=0)
            order = torch.argsort(all_peer_k)
            sk = all_peer_k[order]
            sm = all_peer_m[order]
            uk, uc = torch.unique_consecutive(sk, return_counts=True)
            pref = sm.cumsum(dim=0)
            ends = uc.cumsum(dim=0) - 1
            prev = ends - uc
            prev_vals = torch.where(prev >= 0, pref[prev.clamp(min=0)], torch.zeros_like(ends))
            um = pref[ends] - prev_vals
            self._apply_key_increments(uk, um)


# ---------------------------------------------------------------------------
# 3. Damped RMS Normalization (Carbon P0-2 Fix)
# ---------------------------------------------------------------------------


def damped_rms_norm(x: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Damped RMS normalization: x / sqrt(mean(x^2) + c^2).

    With c = 1.0, the Jacobian at x = 0 is exact identity I (norm 1.0),
    eliminating standard RMSNorm(eps=1e-6)'s 1,000x Jacobian blowup at e = 0.
    For all x in R^d, operator norm ||d(DampedRMS)/dx||_2 <= 1 / c.
    """
    if c <= 0.0:
        raise ValueError(f"Damping constant c must be > 0, got {c}")
    x_f32 = x.float()
    denom = torch.sqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + (c * c))
    return (x_f32 / denom).to(x.dtype)


# ---------------------------------------------------------------------------
# 4. Radiance-Native Symmetric INT4 Packing & Dequantization Parity Helpers
# ---------------------------------------------------------------------------


def _validate_fp16_scales(max_abs: torch.Tensor, divisor: float = 7.0) -> torch.Tensor:
    """Compute FP16 scales and reject NaN/Inf/FP16 overflow explicitly."""
    if not bool(torch.isfinite(max_abs).all()):
        raise ValueError("Non-finite (NaN/Inf) weights passed to INT4 quantizer")
    scales_f32 = max_abs / divisor
    if max_abs.numel() > 0 and float(scales_f32.max().item()) > _FP16_MAX:
        raise ValueError(
            f"INT4 FP16 scale overflow: max_abs/{divisor} = {scales_f32.max().item():.2e} > {_FP16_MAX}"
        )
    return scales_f32.to(torch.float16)


def quantize_int4_packed(
    weight_fp: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Export floating-point table [N, D] (D even) to Radiance symmetric INT4.

    Quantization grid: q in [-7, +7], per-row FP16 scale s = max(|w|) / 7.
    Packing: two 4-bit unsigned-biased nibbles (q + 7 in [0, 14]) per uint8 byte.
    """
    if weight_fp.ndim != 2 or (weight_fp.shape[1] % 2) != 0:
        raise ValueError(f"Expected 2D tensor with even dim, got {tuple(weight_fp.shape)}")

    w_f32 = weight_fp.detach().float()
    if not bool(torch.isfinite(w_f32).all()):
        raise ValueError("Non-finite (NaN/Inf) weights passed to quantize_int4_packed")

    max_abs = w_f32.abs().amax(dim=-1)  # [N]
    scales_f16 = _validate_fp16_scales(max_abs, divisor=7.0)
    scales_f32 = scales_f16.float()
    scales_safe = torch.where(scales_f32 > 0.0, scales_f32, torch.ones_like(scales_f32))

    q = torch.clamp(torch.round(w_f32 / scales_safe.unsqueeze(-1)), -7.0, 7.0).to(torch.int16)
    q = torch.where(scales_f16.unsqueeze(-1) == 0, torch.zeros_like(q), q)
    u = (q + 7).to(torch.uint8)
    packed = u[:, 0::2] | (u[:, 1::2] << 4)
    return packed, scales_f16


def dequantize_int4_packed(
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Dequantize packed symmetric INT4 [N, D//2] + FP16 scales [N] -> [N, D]."""
    if packed_u8.ndim != 2 or scales_f16.ndim != 1:
        raise ValueError("Expected packed_u8 [N, D//2] and scales_f16 [N]")
    if packed_u8.shape[0] != scales_f16.shape[0]:
        raise ValueError("Row count mismatch between packed_u8 and scales_f16")

    low_u = packed_u8 & 0x0F
    high_u = (packed_u8 >> 4) & 0x0F
    if validate:
        if bool((low_u > 14).any()) or bool((high_u > 14).any()):
            raise ValueError(
                "Invalid symmetric INT4 nibble value 15 (outside biased [-7,+7] -> [0,14] range)"
            )
        if not bool(torch.isfinite(scales_f16.float()).all()):
            raise ValueError("Non-finite FP16 scale passed to dequantize_int4_packed")

    low = low_u.to(torch.int16) - 7
    high = high_u.to(torch.int16) - 7
    n, half_d = packed_u8.shape
    unpacked = torch.empty((n, half_d * 2), dtype=torch.float32, device=packed_u8.device)
    unpacked[:, 0::2] = low.float()
    unpacked[:, 1::2] = high.float()
    return (unpacked * scales_f16.float().unsqueeze(-1)).to(dtype)


# ---------------------------------------------------------------------------
# 5. Atomic-Free Deterministic FP64 Segmented Reduction & DDP Sync
# ---------------------------------------------------------------------------


def deterministic_segment_reduce(
    row_ids: torch.Tensor,
    grads: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Atomic-free deterministic sparse row gradient reduction (CPU & CUDA/ROCm).

    Uses stable sort followed by a zero-atomic, segment-local FP64 binary-tree
    reduction (O(log(max_segment_len)) vectorized passes). Guarantees:
      - Zero ``atomicAdd`` / ``index_add_`` race nondeterminism on CUDA/ROCm.
      - Compatible with ``torch.use_deterministic_algorithms(True)``.
      - Zero cross-segment catastrophic cancellation.
      - FP64 internal accumulation (eliminating FP32 associativity drift).
    """
    if row_ids.ndim != 1 or grads.ndim != 2 or row_ids.shape[0] != grads.shape[0]:
        raise ValueError(
            f"Expected row_ids [K] and grads [K, D], got {tuple(row_ids.shape)} and {tuple(grads.shape)}"
        )
    if row_ids.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=row_ids.device),
            torch.empty((0, grads.shape[1]), dtype=torch.float32, device=grads.device),
        )

    ids_i64 = row_ids.to(torch.int64)
    order = torch.argsort(ids_i64, stable=True)
    cur_ids = ids_i64[order]
    cur_vals = grads[order].to(torch.float64)

    uniq_ids, counts = torch.unique_consecutive(cur_ids, return_counts=True)
    # Zero-atomic, segment-local FP64 summation (single fused kernel, zero
    # cross-segment cancellation, deterministic on CPU & CUDA/ROCm).
    out_vals = torch.segment_reduce(cur_vals, "sum", lengths=counts)
    return uniq_ids, out_vals.to(torch.float32)


def sync_sparse_grads_multi_rank(
    rank_updates: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    average: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic multi-rank sparse gradient reduction (pure PyTorch reference)."""
    world_size = len(rank_updates)
    if world_size == 0:
        raise ValueError("rank_updates must be non-empty")

    local_ids: List[torch.Tensor] = []
    local_grads: List[torch.Tensor] = []
    dim = rank_updates[0][1].shape[1]
    device = rank_updates[0][0].device

    for ids, grads in rank_updates:
        u_ids, u_grads = deterministic_segment_reduce(ids, grads)
        if u_ids.numel() > 0:
            local_ids.append(u_ids)
            local_grads.append(u_grads)

    if not local_ids:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty((0, dim), dtype=torch.float32, device=device),
        )

    cat_ids = torch.cat(local_ids, dim=0)
    cat_grads = torch.cat(local_grads, dim=0)
    merged_ids, merged_grads = deterministic_segment_reduce(cat_ids, cat_grads)
    if average and world_size > 1:
        merged_grads = merged_grads / float(world_size)
    return merged_ids, merged_grads


def ddp_sync_sparse_grads(
    row_ids: torch.Tensor,
    grads: torch.Tensor,
    process_group: Optional[object] = None,
    average: bool = True,
    comm_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synchronize sparse row gradients across DDP ranks deterministically.

    Every rank MUST call this even if its local ``row_ids`` is empty so the
    ``all_gather`` collective sequence never deadlocks or mismatches across ranks.
    """
    orig_device = row_ids.device
    u_ids, u_grads = deterministic_segment_reduce(row_ids, grads)
    if not (dist.is_available() and dist.is_initialized()):
        return u_ids, u_grads

    world_size = dist.get_world_size(process_group)
    if world_size <= 1:
        return u_ids, u_grads

    # Allow NCCL/RCCL collective execution even if the INT8 master table lives in host RAM.
    c_dev = orig_device if comm_device is None else comm_device
    u_ids_c = u_ids.to(device=c_dev, dtype=torch.int64)
    u_grads_c = u_grads.to(device=c_dev, dtype=torch.float32)

    local_n = torch.tensor([u_ids_c.numel()], dtype=torch.int64, device=c_dev)
    counts = [torch.zeros_like(local_n) for _ in range(world_size)]
    dist.all_gather(counts, local_n, group=process_group)
    max_n = int(max(int(c.item()) for c in counts))
    if max_n == 0:
        return u_ids, u_grads

    dim = u_grads_c.shape[1]
    pad_ids = torch.zeros(max_n, dtype=torch.int64, device=c_dev)
    pad_grads = torch.zeros((max_n, dim), dtype=torch.float32, device=c_dev)
    n_rows = u_ids_c.numel()
    if n_rows > 0:
        pad_ids[:n_rows] = u_ids_c
        pad_grads[:n_rows] = u_grads_c

    gathered_ids = [torch.zeros_like(pad_ids) for _ in range(world_size)]
    gathered_grads = [torch.zeros_like(pad_grads) for _ in range(world_size)]
    dist.all_gather(gathered_ids, pad_ids, group=process_group)
    dist.all_gather(gathered_grads, pad_grads, group=process_group)

    rank_pairs = [
        (gathered_ids[r][: int(counts[r].item())], gathered_grads[r][: int(counts[r].item())])
        for r in range(world_size)
    ]
    out_ids, out_grads = sync_sparse_grads_multi_rank(rank_pairs, average=average)
    return out_ids.to(orig_device), out_grads.to(orig_device)


# ---------------------------------------------------------------------------
# 6. INT8 Master Subtable + Sparse Autograd + FP32 Per-Row EMA RMSProp + SR
# ---------------------------------------------------------------------------


class _SparseInt8TableLookupFn(torch.autograd.Function):
    """Sparse INT8-master lookup with optional INT4 QAT/STE and grad capture."""

    @staticmethod
    def forward(
        ctx,
        grad_anchor: torch.Tensor,
        indices: torch.Tensor,
        active_mask: Optional[torch.Tensor],
        subtable: "_Int8MasterSubtable",
        use_int4_ste: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if active_mask is not None and active_mask.shape != indices.shape:
            raise ValueError(
                f"active_mask shape {tuple(active_mask.shape)} != indices shape {tuple(indices.shape)}"
            )
        flat_idx = indices.reshape(-1).to(torch.int64)
        w_i8 = subtable.weight_i8[flat_idx].float()
        scales = subtable.row_scale[flat_idx].float().unsqueeze(-1)
        w_fp = w_i8 * scales

        if use_int4_ste:
            max_abs = w_fp.abs().amax(dim=-1)
            s4 = _validate_fp16_scales(max_abs, divisor=7.0).float().unsqueeze(-1)
            s4_safe = torch.where(s4 > 0.0, s4, torch.ones_like(s4))
            q4 = torch.clamp(torch.round(w_fp / s4_safe), -7.0, 7.0)
            w_fp = torch.where(s4 > 0.0, q4 * s4, torch.zeros_like(w_fp))

        if active_mask is not None:
            mask_f = active_mask.reshape(-1, 1).to(w_fp.dtype)
            w_fp = w_fp * mask_f

        out = w_fp.view(*indices.shape, subtable.dim).to(out_dtype)
        out = out + grad_anchor.to(out_dtype) * 0.0

        ctx.save_for_backward(
            flat_idx,
            active_mask.reshape(-1)
            if active_mask is not None
            else torch.empty(0, dtype=torch.bool, device=indices.device),
        )
        ctx.has_mask = active_mask is not None
        ctx.subtable = subtable
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat_idx, flat_mask = ctx.saved_tensors
        subtable: _Int8MasterSubtable = ctx.subtable
        flat_grad = grad_output.reshape(-1, subtable.dim).float()

        if ctx.has_mask:
            active_ids = flat_idx[flat_mask]
            active_grads = flat_grad[flat_mask]
        else:
            active_ids = flat_idx
            active_grads = flat_grad

        if active_ids.numel() > 0:
            subtable.accumulate_sparse_grad(active_ids, active_grads)

        return torch.zeros((), dtype=grad_output.dtype, device=grad_output.device), None, None, None, None, None


class _Int8MasterSubtable(nn.Module):
    """Single INT8-master embedding subtable with FP32 EMA RMSProp + counter SR.

    Fixes Carbon P0-1 & P0-2 and Ergo P1-5:
      - ``ema_sq`` is stored in ``torch.float32`` so ``beta2 = 0.999`` decays
        smoothly with full 24-bit mantissa precision (never stalls in BF16!).
      - INT8 master re-quantization uses **stateless SplitMix64 counter-based
        Stochastic Rounding** so small LR updates (``lr <= 5e-3`` at large
        ``max_abs``) remain unbiased with zero dead-zone and bit-exact DDP parity.
      - ``small_ternary`` init places values at ``{-64, 0, +64}`` with
        ``row_scale = init_scale / 64.0`` so 7 bits of INT8 dynamic range are active.
    """

    def __init__(
        self,
        num_rows: int,
        dim: int,
        *,
        subtable_id: int = 0,
        init_mode: str = "small_ternary",
        init_scale: float = 0.02,
        min_row_scale: float = 1e-5,
    ) -> None:
        super().__init__()
        if num_rows <= 0 or dim <= 0 or (dim % 2) != 0:
            raise ValueError(f"Invalid subtable shape ({num_rows}, {dim}); dim must be even > 0")
        self.num_rows = int(num_rows)
        self.dim = int(dim)
        self.subtable_id = int(subtable_id)
        self.min_row_scale = float(min_row_scale)

        self._grad_anchor = nn.Parameter(torch.zeros(()))

        self.register_buffer("weight_i8", torch.zeros((num_rows, dim), dtype=torch.int8))
        self.register_buffer(
            "row_scale", torch.full((num_rows,), float(init_scale), dtype=torch.float32)
        )
        # FP32 per-row EMA of mean squared gradient (eliminates BF16 beta2=0.999 non-decay!).
        self.register_buffer("ema_sq", torch.zeros(num_rows, dtype=torch.float32))
        self.register_buffer("row_steps", torch.zeros(num_rows, dtype=torch.int32))
        self.register_buffer("global_step", torch.zeros((), dtype=torch.int64))

        self._pending_ids: List[torch.Tensor] = []
        self._pending_grads: List[torch.Tensor] = []
        self._fused_parent_ref: Optional[weakref.ref] = None
        self._fused_slot: int = -1

        self.reset_parameters(init_mode=init_mode, init_scale=init_scale)

    def _apply(self, fn, recurse: bool = True):
        # Preserve integer/FP32 master & optimizer buffers across module.to(dtype=bfloat16).
        orig_dtypes = {
            "weight_i8": self.weight_i8.dtype,
            "row_scale": torch.float32,
            "ema_sq": torch.float32,
            "row_steps": self.row_steps.dtype,
            "global_step": self.global_step.dtype,
        }
        res = super()._apply(fn, recurse=recurse)
        for name, dt in orig_dtypes.items():
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype != dt:
                self._buffers[name] = buf.to(dtype=dt)
        return res

    @torch.no_grad()
    def reset_parameters(self, init_mode: str = "small_ternary", init_scale: float = 0.02) -> None:
        if init_mode == "zero":
            self.weight_i8.zero_()
            self.row_scale.fill_(max(float(init_scale) / 64.0, self.min_row_scale))
        elif init_mode == "small_ternary":
            # Full dynamic-range ternary init: {-64, 0, +64} * (init_scale / 64).
            self.weight_i8.random_(-1, 2).mul_(64)
            self.row_scale.fill_(max(float(init_scale) / 64.0, self.min_row_scale))
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")
        self.ema_sq.zero_()
        self.row_steps.zero_()
        self.global_step.zero_()
        self.zero_sparse_grad()

    def zero_sparse_grad(self) -> None:
        self._pending_ids.clear()
        self._pending_grads.clear()

    def accumulate_sparse_grad(self, row_ids: torch.Tensor, grads: torch.Tensor) -> None:
        self._pending_ids.append(row_ids.detach())
        self._pending_grads.append(grads.detach())

    def get_coalesced_sparse_grad(
        self,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        comm_device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.weight_i8.device
        id_parts: List[torch.Tensor] = list(self._pending_ids)
        grad_parts: List[torch.Tensor] = list(self._pending_grads)

        # If this subtable is part of a MultiHeadEngramTable fused backward, also
        # extract its slot slice transparently for standalone diagnostics/tests.
        if self._fused_parent_ref is not None and self._fused_slot >= 0:
            parent = self._fused_parent_ref()
            if parent is not None and parent._pending_ng_ids:
                lo = self._fused_slot * self.num_rows
                hi = lo + self.num_rows
                for f_ids, f_grads in zip(parent._pending_ng_ids, parent._pending_ng_grads):
                    m = (f_ids >= lo) & (f_ids < hi)
                    if bool(m.any()):
                        id_parts.append(f_ids[m] - lo)
                        grad_parts.append(f_grads[m])

        if id_parts:
            cat_ids = torch.cat(id_parts, dim=0)
            cat_grads = torch.cat(grad_parts, dim=0)
        else:
            cat_ids = torch.empty(0, dtype=torch.int64, device=dev)
            cat_grads = torch.empty((0, self.dim), dtype=torch.float32, device=dev)

        # NEVER early-return before sync_ddp (prevents DDP collective deadlock!).
        if sync_ddp:
            return ddp_sync_sparse_grads(
                cat_ids,
                cat_grads,
                process_group=process_group,
                comm_device=comm_device,
            )
        return deterministic_segment_reduce(cat_ids, cat_grads)

    def forward(
        self,
        indices: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        use_int4_ste: bool = False,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return _SparseInt8TableLookupFn.apply(
            self._grad_anchor,
            indices,
            active_mask,
            self,
            use_int4_ste,
            out_dtype,
        )

    @torch.no_grad()
    def step_ema_rmsprop(
        self,
        lr: float = 1e-2,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_clip_norm: Optional[float] = 1.0,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        comm_device: Optional[torch.device] = None,
        stochastic_rounding: bool = True,
    ) -> int:
        """Apply FP32 per-row EMA RMSProp (beta2=0.999) + counter-based SR INT8 update."""
        self.global_step.add_(1)

        uniq_ids, grads = self.get_coalesced_sparse_grad(
            sync_ddp=sync_ddp,
            process_group=process_group,
            comm_device=comm_device,
        )
        self.zero_sparse_grad()
        if uniq_ids.numel() == 0:
            return 0

        # Branchless zero-gradient mask (zero GPU-CPU .any()/.all() sync stalls!):
        # rows whose gradient is identically zero (e.g. step-0 zero-init W_up_engram)
        # preserve weight_i8, row_scale, ema_sq, and row_steps bit-identically.
        g_sq_mean = grads.pow(2).mean(dim=-1)
        nz_mask = g_sq_mean > 0.0

        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            row_norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            clip_coef = torch.clamp(grad_clip_norm / row_norms, max=1.0)
            grads = grads * clip_coef
            g_sq_mean = grads.pow(2).mean(dim=-1)

        old_w_i8 = self.weight_i8[uniq_ids]
        old_scale = self.row_scale[uniq_ids].float()
        w_cur = old_w_i8.float() * old_scale.unsqueeze(-1)

        ema_prev = self.ema_sq[uniq_ids].float()
        old_steps = self.row_steps[uniq_ids]
        steps_i64 = old_steps.to(torch.int64) + 1
        ema_new = beta2 * ema_prev + (1.0 - beta2) * g_sq_mean
        bias_corr = 1.0 - torch.pow(
            float(beta2),
            steps_i64.float().clamp(max=100_000.0),
        )
        rms = torch.sqrt((ema_new / bias_corr.clamp(min=1e-12)).clamp(min=0.0)) + eps

        if weight_decay > 0.0:
            w_cur = w_cur * (1.0 - lr * weight_decay)
        w_new = w_cur - lr * (grads / rms.unsqueeze(-1))

        max_abs = w_new.abs().amax(dim=-1)
        new_scale = torch.clamp(max_abs / 127.0, min=self.min_row_scale)
        u = w_new / new_scale.unsqueeze(-1)

        if stochastic_rounding:
            # Unbiased stateless counter-based stochastic rounding keyed on
            # (global_step, subtable_id, row_id, col_idx): E[SR(u)] == u,
            # zero dead-zone at arbitrary small lr, bit-exact across DDP ranks.
            u_floor = torch.floor(u)
            frac = u - u_floor
            rand_u = _stateless_uniform_01(self.global_step, self.subtable_id, uniq_ids, self.dim)
            q_f = u_floor + (rand_u < frac).to(torch.float32)
        else:
            q_f = torch.round(u)

        q_i8 = torch.clamp(q_f, -127.0, 127.0).to(torch.int8)
        new_steps = steps_i64.clamp(max=2**31 - 1).to(torch.int32)

        self.weight_i8[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q_i8, old_w_i8)
        self.row_scale[uniq_ids] = torch.where(nz_mask, new_scale.to(torch.float32), old_scale)
        self.ema_sq[uniq_ids] = torch.where(nz_mask, ema_new.to(torch.float32), ema_prev)
        self.row_steps[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)
        return int(uniq_ids.numel())

    @torch.no_grad()
    def export_int4_packed(self, chunk_rows: int = 65_536) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chunked export of INT8 master weights to Radiance symmetric INT4."""
        n = self.num_rows
        packed_out = torch.empty((n, self.dim // 2), dtype=torch.uint8, device=self.weight_i8.device)
        scales_out = torch.empty((n,), dtype=torch.float16, device=self.weight_i8.device)
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            w_fp = self.weight_i8[start:end].float() * self.row_scale[start:end].float().unsqueeze(-1)
            p_c, s_c = quantize_int4_packed(w_fp)
            packed_out[start:end] = p_c
            scales_out[start:end] = s_c
        return packed_out, scales_out


# ---------------------------------------------------------------------------
# 7. MultiHeadEngramTable (Tier-1 Core & Tier-2 Domain Pack)
# ---------------------------------------------------------------------------


@dataclass
class EngramConfig:
    """Configuration for Carbon-hardened MultiHeadEngramTable."""

    tier: int = 1
    vocab_size: int = 65_536
    num_heads: int = 4
    head_dim: int = 8
    rows_per_head: int = 4_096
    bloom_counters: int = 65_536
    bloom_hashes: int = 3
    bloom_threshold: int = 3
    damped_rms_c: float = 1.0
    init_mode: str = "small_ternary"
    ngram_init_mode: Optional[str] = None
    init_scale: float = 0.02
    use_int4_ste: bool = False
    kb_override_blend: float = 0.8

    @property
    def order_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def total_dim(self) -> int:
        return 5 * self.order_dim

    def __post_init__(self) -> None:
        if self.tier not in (1, 2):
            raise ValueError(f"tier must be 1 or 2, got {self.tier}")
        if self.damped_rms_c <= 0.0:
            raise ValueError(f"damped_rms_c must be > 0, got {self.damped_rms_c}")
        if not (0.0 <= self.kb_override_blend <= 1.0):
            raise ValueError("kb_override_blend must be in [0, 1]")


class _FusedNgramLookupFn(torch.autograd.Function):
    """Single-kernel fused forward/backward lookup across all 4*num_heads n-gram subtables."""

    @staticmethod
    def forward(
        ctx,
        grad_anchor: torch.Tensor,
        composite_ids: torch.Tensor,  # [4, H, B, S] int64 in [0, 4*H*R)
        admitted_masks: torch.Tensor,  # [4, B, S] bool
        parent: "MultiHeadEngramTable",
        use_int4_ste: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        num_orders, num_heads, bsz, seq_len = composite_ids.shape
        head_dim = parent.config.head_dim
        total_slots = num_orders * num_heads
        total_rows = total_slots * parent.config.rows_per_head

        w_all = parent._ng_weight_i8.view(total_rows, head_dim)
        s_all = parent._ng_row_scale.view(total_rows)

        ids_1d = composite_ids.reshape(-1)
        w_fp = w_all[ids_1d].float() * s_all[ids_1d].float().unsqueeze(-1)

        if use_int4_ste:
            max_abs = w_fp.abs().amax(dim=-1)
            s4 = _validate_fp16_scales(max_abs, divisor=7.0).float().unsqueeze(-1)
            s4_safe = torch.where(s4 > 0.0, s4, torch.ones_like(s4))
            q4 = torch.clamp(torch.round(w_fp / s4_safe), -7.0, 7.0)
            w_fp = torch.where(s4 > 0.0, q4 * s4, torch.zeros_like(w_fp))

        mask_4h = admitted_masks.unsqueeze(1).expand(num_orders, num_heads, bsz, seq_len)
        flat_mask = mask_4h.reshape(-1)
        w_fp = w_fp * flat_mask.unsqueeze(-1).to(w_fp.dtype)

        out = (
            w_fp.view(num_orders, num_heads, bsz, seq_len, head_dim)
            .permute(2, 3, 0, 1, 4)
            .reshape(bsz, seq_len, num_orders * num_heads * head_dim)
            .to(out_dtype)
        )
        out = out + grad_anchor.to(out_dtype) * 0.0

        ctx.save_for_backward(ids_1d, flat_mask)
        ctx.shape_info = (num_orders, num_heads, bsz, seq_len, head_dim)
        ctx.parent = parent
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ids_1d, flat_mask = ctx.saved_tensors
        num_orders, num_heads, bsz, seq_len, head_dim = ctx.shape_info
        parent: MultiHeadEngramTable = ctx.parent

        flat_grad = (
            grad_output.reshape(bsz, seq_len, num_orders, num_heads, head_dim)
            .permute(2, 3, 0, 1, 4)
            .reshape(-1, head_dim)
            .float()
        )
        active_ids = ids_1d[flat_mask]
        active_grads = flat_grad[flat_mask]
        if active_ids.numel() > 0:
            parent._pending_ng_ids.append(active_ids.detach())
            parent._pending_ng_grads.append(active_grads.detach())

        return (
            torch.zeros((), dtype=grad_output.dtype, device=grad_output.device),
            None,
            None,
            None,
            None,
            None,
        )


class MultiHeadEngramTable(nn.Module):
    """Carbon-hardened 5-order Multi-Head Engram table (160d default output)."""

    ORDER_NAMES = ("bigram", "skip_bigram_1", "skip_bigram_2", "trigram")
    ORDER_SALTS = (
        0x1A2B_3C4D_5E6F_0001,
        0x1A2B_3C4D_5E6F_0002,
        0x1A2B_3C4D_5E6F_0003,
        0x1A2B_3C4D_5E6F_0004,
    )

    def __init__(
        self,
        config: EngramConfig,
        canon_lut: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.tier = config.tier
        self.total_dim = config.total_dim
        self.use_int4_ste = config.use_int4_ste

        if canon_lut is None:
            canon_lut = torch.arange(config.vocab_size, dtype=torch.int64).to(torch.uint32)
        else:
            if canon_lut.dtype != torch.uint32 or canon_lut.shape != (config.vocab_size,):
                raise ValueError(
                    f"canon_lut must have dtype uint32 and shape ({config.vocab_size},), "
                    f"got {canon_lut.dtype} {tuple(canon_lut.shape)}"
                )
        self.register_buffer("canon_lut", canon_lut)
        # Cached int64 runtime copy avoids per-forward 512 KB allocation/conversion!
        self.register_buffer("canon_lut_i64", canon_lut.to(torch.int64), persistent=False)

        self.unigram = _Int8MasterSubtable(
            num_rows=config.vocab_size,
            dim=config.order_dim,
            subtable_id=0,
            init_mode=config.init_mode,
            init_scale=config.init_scale,
        )

        self.ngram_heads = nn.ModuleDict()
        self.bloom_filters = nn.ModuleDict()
        self._head_seeds: Dict[str, Tuple[int, ...]] = {}
        self._ng_subtables: List[_Int8MasterSubtable] = []
        self._ng_subtable_names: List[str] = []

        ng_init = config.init_mode if config.ngram_init_mode is None else config.ngram_init_mode
        sub_counter = 1
        for o_idx, name in enumerate(self.ORDER_NAMES):
            heads_list: List[_Int8MasterSubtable] = []
            for h_idx in range(config.num_heads):
                sub = _Int8MasterSubtable(
                    num_rows=config.rows_per_head,
                    dim=config.head_dim,
                    subtable_id=sub_counter,
                    init_mode=ng_init,
                    init_scale=config.init_scale,
                )
                heads_list.append(sub)
                self._ng_subtables.append(sub)
                self._ng_subtable_names.append(f"{name}.head{h_idx}")
                sub_counter += 1
            self.ngram_heads[name] = nn.ModuleList(heads_list)
            self.bloom_filters[name] = BloomAdmissionFilter(
                num_counters=config.bloom_counters,
                num_hashes=config.bloom_hashes,
                threshold=config.bloom_threshold,
                seed_base=0x41B0_0001 + o_idx * 0x1000_1003,
            )
            self._head_seeds[name] = tuple(
                _to_i64(0x7000_0001 + o_idx * 0x0100_0033 + h * 0x0010_0007)
                for h in range(config.num_heads)
            )

        # Contiguous backing buffers shared (zero-copy views) by all 4*num_heads n-gram
        # subtables, enabling single-kernel fused forward/backward/EMA-RMSProp!
        num_slots = len(self._ng_subtables)
        self.register_buffer(
            "_ng_weight_i8",
            torch.stack([s.weight_i8 for s in self._ng_subtables], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "_ng_row_scale",
            torch.stack([s.row_scale for s in self._ng_subtables], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "_ng_ema_sq",
            torch.stack([s.ema_sq for s in self._ng_subtables], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "_ng_row_steps",
            torch.stack([s.row_steps for s in self._ng_subtables], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "_ng_global_step",
            torch.zeros((), dtype=torch.int64),
            persistent=False,
        )
        seeds_2d = [list(self._head_seeds[name]) for name in self.ORDER_NAMES]
        self.register_buffer(
            "_ng_seeds_2d",
            torch.tensor(seeds_2d, dtype=torch.int64),
            persistent=False,
        )
        offsets_2d = (
            torch.arange(num_slots, dtype=torch.int64).view(len(self.ORDER_NAMES), config.num_heads)
            * config.rows_per_head
        )
        self.register_buffer("_ng_offsets_2d", offsets_2d, persistent=False)
        self._ng_grad_anchor = nn.Parameter(torch.zeros(()))

        self._pending_ng_ids: List[torch.Tensor] = []
        self._pending_ng_grads: List[torch.Tensor] = []
        self._bind_ngram_views()

        if config.tier == 2:
            self.e_null: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(config.total_dim)
            )
        else:
            self.register_parameter("e_null", None)

    def _bind_ngram_views(self) -> None:
        """Bind every n-gram subtable's buffers as zero-copy views of contiguous _ng_* tensors."""
        parent_ref = weakref.ref(self)
        for slot, sub in enumerate(self._ng_subtables):
            sub._buffers["weight_i8"] = self._ng_weight_i8[slot]
            sub._buffers["row_scale"] = self._ng_row_scale[slot]
            sub._buffers["ema_sq"] = self._ng_ema_sq[slot]
            sub._buffers["row_steps"] = self._ng_row_steps[slot]
            sub._fused_parent_ref = parent_ref
            sub._fused_slot = slot

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact integer/FP32 dtypes on backing buffers across .to(bfloat16)
        # and re-establish zero-copy views into each child _Int8MasterSubtable.
        res = super()._apply(fn, recurse=recurse)
        dtype_pins = {
            "canon_lut": torch.uint32,
            "canon_lut_i64": torch.int64,
            "_ng_weight_i8": torch.int8,
            "_ng_row_scale": torch.float32,
            "_ng_ema_sq": torch.float32,
            "_ng_row_steps": torch.int32,
            "_ng_global_step": torch.int64,
            "_ng_seeds_2d": torch.int64,
            "_ng_offsets_2d": torch.int64,
        }
        for name, dt in dtype_pins.items():
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype != dt:
                self._buffers[name] = buf.to(dtype=dt)
        self._bind_ngram_views()
        return res

    def _extract_order_keys(
        self,
        canon_ids: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor] = None,
        *,
        segment_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len = canon_ids.shape
        device = canon_ids.device
        v0 = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
            if valid_token_mask is None
            else valid_token_mask
        )

        def shifted(offset: int) -> Tuple[torch.Tensor, torch.Tensor]:
            out = torch.zeros_like(canon_ids)
            valid = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
            if seq_len > offset:
                out[:, offset:] = canon_ids[:, :-offset]
                v_pair = v0[:, :-offset] & v0[:, offset:]
                if segment_ids is not None:
                    v_pair = v_pair & (segment_ids[:, :-offset] == segment_ids[:, offset:])
                valid[:, offset:] = v_pair
            return out, valid

        t0 = canon_ids
        t1, v1 = shifted(1)
        t2, v2 = shifted(2)
        t3, v3 = shifted(3)
        v_tri = v1 & v2

        return {
            "bigram": (hash_ngram_keys((t1, t0), self.ORDER_SALTS[0]), v1),
            "skip_bigram_1": (hash_ngram_keys((t2, t0), self.ORDER_SALTS[1]), v2),
            "skip_bigram_2": (hash_ngram_keys((t3, t0), self.ORDER_SALTS[2]), v3),
            "trigram": (hash_ngram_keys((t2, t1, t0), self.ORDER_SALTS[3]), v_tri),
        }

    @staticmethod
    def _build_ngram_segment_ids(
        token_ids: torch.Tensor,
        *,
        eod_token_id: Optional[int] = None,
        lat_slot_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Build monotonic segment IDs resetting n-gram lookback after ``<eod>`` and across ``<lat_slot>``."""
        if eod_token_id is None and lat_slot_mask is None:
            return None
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        inc = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)
        if eod_token_id is not None and seq_len > 1:
            is_eod = token_ids == int(eod_token_id)
            inc[:, 1:] = inc[:, 1:] + is_eod[:, :-1].to(torch.int64)
        if lat_slot_mask is not None:
            lat_b = lat_slot_mask.to(device=device, dtype=torch.bool)
            # Increment ON <lat_slot> AND immediately AFTER <lat_slot> so NO skip-1/skip-2/trigram
            # can ever bridge across a latent carrier span!
            inc = inc + lat_b.to(torch.int64)
            if seq_len > 1:
                inc[:, 1:] = inc[:, 1:] + lat_b[:, :-1].to(torch.int64)
        return inc.cumsum(dim=1)

    def enable_int4_ste(self) -> None:
        self.use_int4_ste = True

    def disable_int4_ste(self) -> None:
        self.use_int4_ste = False

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_bloom: Optional[bool] = None,
        record_bloom_for_ddp: bool = False,
        kb_ref_active: bool | torch.Tensor = False,
        out_dtype: torch.dtype = torch.float32,
        return_raw: bool = False,
        validate_bounds: bool = True,
        eod_token_id: Optional[int] = None,
        lat_slot_token_id: Optional[int] = None,
        lat_slot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Lookup multi-head Engram embeddings and apply damped RMS (c = 1.0)."""
        if token_ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")
        if update_bloom is None:
            update_bloom = self.training

        eff_lat_mask: Optional[torch.Tensor] = None
        if lat_slot_mask is not None:
            eff_lat_mask = lat_slot_mask.to(device=token_ids.device, dtype=torch.bool)
        if lat_slot_token_id is not None:
            tok_lat = token_ids == int(lat_slot_token_id)
            eff_lat_mask = tok_lat if eff_lat_mask is None else (eff_lat_mask | tok_lat)

        eff_valid_mask = valid_mask
        if eff_lat_mask is not None:
            not_lat = ~eff_lat_mask
            eff_valid_mask = not_lat if eff_valid_mask is None else (eff_valid_mask & not_lat)

        segment_ids = self._build_ngram_segment_ids(
            token_ids, eod_token_id=eod_token_id, lat_slot_mask=eff_lat_mask
        )

        canon_ids = canonicalize_token_ids(
            token_ids,
            self.canon_lut_i64,
            valid_mask=eff_valid_mask,
            validate_bounds=validate_bounds,
        )

        # Order 0: exact-sized unigram lookup (respects padding & <lat_slot> hard-zero!).
        u_vec = self.unigram(
            canon_ids,
            active_mask=eff_valid_mask,
            use_int4_ste=self.use_int4_ste,
            out_dtype=out_dtype,
        )

        # Orders 1..4: vectorized 4-order x num_heads hashing + single fused lookup!
        order_keys = self._extract_order_keys(
            canon_ids, valid_token_mask=eff_valid_mask, segment_ids=segment_ids
        )
        keys_list: List[torch.Tensor] = []
        admitted_list: List[torch.Tensor] = []
        for name in self.ORDER_NAMES:
            keys, valid_order_mask = order_keys[name]
            bloom: BloomAdmissionFilter = self.bloom_filters[name]  # type: ignore[assignment]
            if update_bloom:
                admitted_mask = bloom.observe(
                    keys,
                    valid_mask=valid_order_mask,
                    record_for_ddp=record_bloom_for_ddp,
                )
            else:
                admitted_mask = bloom.is_admitted(keys) & valid_order_mask
            keys_list.append(keys)
            admitted_list.append(admitted_mask)

        stacked_keys = torch.stack(keys_list, dim=0)  # [4, B, S]
        stacked_admitted = torch.stack(admitted_list, dim=0)  # [4, B, S]

        # Vectorize all 4 orders x num_heads bucket hashes in ONE SplitMix64 pass!
        mixed = _splitmix64_mix(
            stacked_keys.unsqueeze(1) ^ self._ng_seeds_2d.unsqueeze(-1).unsqueeze(-1)
        )
        r_head = self.config.rows_per_head
        if (r_head & (r_head - 1)) == 0:
            buckets = mixed & (r_head - 1)
        else:
            buckets = (mixed & _MASK63) % r_head
        composite_ids = buckets + self._ng_offsets_2d.unsqueeze(-1).unsqueeze(-1)

        ng_vec = _FusedNgramLookupFn.apply(
            self._ng_grad_anchor,
            composite_ids,
            stacked_admitted,
            self,
            self.use_int4_ste,
            out_dtype,
        )

        e_raw = torch.cat((u_vec, ng_vec), dim=-1)  # [B, S, 160]
        if return_raw:
            return e_raw

        e_norm = damped_rms_norm(e_raw, c=self.config.damped_rms_c)

        # Carbon P0-4 fix: turn-scoped Tier-2 e_pack -> bounded e_null blend.
        # Tier-1 (0%-dropout floor) strictly ignores kb_ref_active!
        if self.tier == 2 and self.e_null is not None:
            blend = self.config.kb_override_blend
            # Bound e_null with damped RMS so its norm matches e_pack's bounded envelope.
            e_null_bounded = damped_rms_norm(
                self.e_null.view(1, 1, -1), c=self.config.damped_rms_c
            ).to(dtype=e_norm.dtype)
            if isinstance(kb_ref_active, torch.Tensor):
                active = kb_ref_active.to(device=e_norm.device, dtype=torch.bool)
                if active.ndim == 1:
                    active = active.view(-1, 1, 1)
                elif active.ndim == 2:
                    active = active.unsqueeze(-1)
                e_blended = (1.0 - blend) * e_norm + blend * e_null_bounded
                e_norm = torch.where(active, e_blended, e_norm)
                # Anchor e_null in autograd graph even if active is all-False (DDP safety).
                e_norm = e_norm + self.e_null.sum().to(e_norm.dtype) * 0.0
            elif kb_ref_active:
                e_norm = (1.0 - blend) * e_norm + blend * e_null_bounded
            else:
                e_norm = e_norm + self.e_null.sum().to(e_norm.dtype) * 0.0

        return e_norm

    def all_subtables(self) -> List[Tuple[str, _Int8MasterSubtable]]:
        out: List[Tuple[str, _Int8MasterSubtable]] = [("unigram", self.unigram)]
        for name, sub in zip(self._ng_subtable_names, self._ng_subtables):
            out.append((name, sub))
        return out

    def zero_sparse_grad(self) -> None:
        self._pending_ng_ids.clear()
        self._pending_ng_grads.clear()
        for _, sub in self.all_subtables():
            sub.zero_sparse_grad()

    @torch.no_grad()
    def sync_bloom_ddp(self, process_group: Optional[object] = None) -> None:
        """Synchronize all 4 n-gram Bloom admission filters across DDP ranks."""
        for name in self.ORDER_NAMES:
            bloom: BloomAdmissionFilter = self.bloom_filters[name]  # type: ignore[assignment]
            bloom.sync_ddp(process_group=process_group)

    @torch.no_grad()
    def step_ema_rmsprop(
        self,
        lr: float = 1e-2,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_clip_norm: Optional[float] = 1.0,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        comm_device: Optional[torch.device] = None,
        stochastic_rounding: bool = True,
    ) -> Dict[str, int]:
        """Update all touched INT8 master rows via fused FP32 EMA RMSProp + counter SR."""
        updated: Dict[str, int] = {}
        updated["unigram"] = self.unigram.step_ema_rmsprop(
            lr=lr,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            sync_ddp=sync_ddp,
            process_group=process_group,
            comm_device=comm_device,
            stochastic_rounding=stochastic_rounding,
        )

        # Fused single-kernel sparse update across ALL 4*num_heads n-gram subtables!
        self._ng_global_step.add_(1)
        r_head = self.config.rows_per_head
        head_dim = self.config.head_dim
        num_slots = len(self._ng_subtables)
        dev = self._ng_weight_i8.device

        id_parts: List[torch.Tensor] = list(self._pending_ng_ids)
        grad_parts: List[torch.Tensor] = list(self._pending_ng_grads)
        for slot, sub in enumerate(self._ng_subtables):
            sub.global_step.copy_(self._ng_global_step)
            if sub._pending_ids:
                offset = slot * r_head
                for pid, pgrad in zip(sub._pending_ids, sub._pending_grads):
                    id_parts.append(pid + offset)
                    grad_parts.append(pgrad)
                sub.zero_sparse_grad()
        self._pending_ng_ids.clear()
        self._pending_ng_grads.clear()

        if id_parts:
            cat_ids = torch.cat(id_parts, dim=0)
            cat_grads = torch.cat(grad_parts, dim=0)
        else:
            cat_ids = torch.empty(0, dtype=torch.int64, device=dev)
            cat_grads = torch.empty((0, head_dim), dtype=torch.float32, device=dev)

        # NEVER early-return before sync_ddp (deadlock-free even if rank has 0 rows!).
        if sync_ddp:
            uniq_ids, grads = ddp_sync_sparse_grads(
                cat_ids,
                cat_grads,
                process_group=process_group,
                comm_device=comm_device,
            )
        else:
            uniq_ids, grads = deterministic_segment_reduce(cat_ids, cat_grads)

        if uniq_ids.numel() == 0:
            for name in self._ng_subtable_names:
                updated[name] = 0
            return updated

        g_sq_mean = grads.pow(2).mean(dim=-1)
        nz_mask = g_sq_mean > 0.0

        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            row_norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            clip_coef = torch.clamp(grad_clip_norm / row_norms, max=1.0)
            grads = grads * clip_coef
            g_sq_mean = grads.pow(2).mean(dim=-1)

        total_rows = num_slots * r_head
        w_flat = self._ng_weight_i8.view(total_rows, head_dim)
        s_flat = self._ng_row_scale.view(total_rows)
        e_flat = self._ng_ema_sq.view(total_rows)
        st_flat = self._ng_row_steps.view(total_rows)

        old_w_i8 = w_flat[uniq_ids]
        old_scale = s_flat[uniq_ids].float()
        w_cur = old_w_i8.float() * old_scale.unsqueeze(-1)

        ema_prev = e_flat[uniq_ids].float()
        old_steps = st_flat[uniq_ids]
        steps_i64 = old_steps.to(torch.int64) + 1
        ema_new = beta2 * ema_prev + (1.0 - beta2) * g_sq_mean
        bias_corr = 1.0 - torch.pow(
            float(beta2),
            steps_i64.float().clamp(max=100_000.0),
        )
        rms = torch.sqrt((ema_new / bias_corr.clamp(min=1e-12)).clamp(min=0.0)) + eps

        if weight_decay > 0.0:
            w_cur = w_cur * (1.0 - lr * weight_decay)
        w_new = w_cur - lr * (grads / rms.unsqueeze(-1))

        max_abs = w_new.abs().amax(dim=-1)
        min_scale = self._ng_subtables[0].min_row_scale
        new_scale = torch.clamp(max_abs / 127.0, min=min_scale)
        u = w_new / new_scale.unsqueeze(-1)

        slot_ids = torch.div(uniq_ids, r_head, rounding_mode="floor")
        if stochastic_rounding:
            local_row_ids = uniq_ids - slot_ids * r_head
            subtable_ids = slot_ids + 1
            u_floor = torch.floor(u)
            frac = u - u_floor
            rand_u = _stateless_uniform_01(
                self._ng_global_step, subtable_ids, local_row_ids, head_dim
            )
            q_f = u_floor + (rand_u < frac).to(torch.float32)
        else:
            q_f = torch.round(u)

        q_i8 = torch.clamp(q_f, -127.0, 127.0).to(torch.int8)
        new_steps = steps_i64.clamp(max=2**31 - 1).to(torch.int32)

        w_flat[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q_i8, old_w_i8)
        s_flat[uniq_ids] = torch.where(nz_mask, new_scale.to(torch.float32), old_scale)
        e_flat[uniq_ids] = torch.where(nz_mask, ema_new.to(torch.float32), ema_prev)
        st_flat[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)

        slot_counts = torch.bincount(slot_ids, minlength=num_slots).tolist()
        for name, cnt in zip(self._ng_subtable_names, slot_counts):
            updated[name] = int(cnt)
        return updated

    @torch.no_grad()
    def export_int4_bundle(
        self, chunk_rows: int = 65_536
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Chunked export of every subtable to packed Radiance symmetric INT4."""
        return {
            name: sub.export_int4_packed(chunk_rows=chunk_rows)
            for name, sub in self.all_subtables()
        }

    @torch.no_grad()
    def verify_int4_export_parity(
        self,
        token_ids: torch.Tensor,
        atol: float = 1e-6,
    ) -> Tuple[bool, float]:
        """Verify bit-exact parity between INT4 QAT/STE forward and unpacked INT4 export."""
        prev_ste = self.use_int4_ste
        prev_modes = {m: m.training for m in self.modules()}
        try:
            self.eval()
            self.enable_int4_ste()
            ste_raw = self.forward(
                token_ids, update_bloom=False, kb_ref_active=False, return_raw=True
            )

            exported = self.export_int4_bundle()
            canon_ids = canonicalize_token_ids(token_ids, self.canon_lut_i64)
            parts: List[torch.Tensor] = []

            u_deq = dequantize_int4_packed(*exported["unigram"])
            parts.append(u_deq[canon_ids])

            order_keys = self._extract_order_keys(canon_ids)
            for name in self.ORDER_NAMES:
                keys, valid_mask = order_keys[name]
                bloom: BloomAdmissionFilter = self.bloom_filters[name]  # type: ignore[assignment]
                admitted = (bloom.is_admitted(keys) & valid_mask).unsqueeze(-1).float()
                head_vecs = []
                for h_idx in range(self.config.num_heads):
                    h_deq = dequantize_int4_packed(*exported[f"{name}.head{h_idx}"])
                    buckets = hash_to_buckets(
                        keys, self._head_seeds[name][h_idx], self.config.rows_per_head
                    )
                    head_vecs.append(h_deq[buckets] * admitted)
                parts.append(torch.cat(head_vecs, dim=-1))

            export_raw = torch.cat(parts, dim=-1)
            max_err = float((ste_raw.float() - export_raw.float()).abs().max().item())
            return (max_err <= atol), max_err
        finally:
            self.use_int4_ste = prev_ste
            for mod, mode in prev_modes.items():
                mod.train(mode)


# ---------------------------------------------------------------------------
# 8. Layer-0 CAST Top-1/2 Convex Multi-Pack Mixing & RMS Clamp (Carbon P1-1)
# ---------------------------------------------------------------------------


class Layer0CastPackRouter(nn.Module):
    """Layer-0 Prelude CAST router producing strictly convex FP32 Top-1/2 weights.

    Supports an explicit ``prompt_mask`` so teacher-forced training pools strictly
    over prompt/prefix tokens (preventing future assistant-token leakage) and
    always returns FP32 weights so BF16 rounding can never violate ``sum w_i = 1``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_packs: int,
        top_k: int = 2,
        temperature: float = 0.25,
    ) -> None:
        super().__init__()
        if top_k not in (1, 2):
            raise ValueError(f"top_k must be 1 or 2, got {top_k}")
        if num_packs < top_k:
            raise ValueError(f"num_packs ({num_packs}) must be >= top_k ({top_k})")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")

        self.hidden_size = int(hidden_size)
        self.num_packs = int(num_packs)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.prototypes = nn.Parameter(
            F.normalize(torch.randn(num_packs, hidden_size), dim=-1)
        )

    def forward(
        self,
        h0: torch.Tensor,
        *,
        prompt_mask: Optional[torch.Tensor] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-k pack indices and FP32 convex weights from Layer-0 states.

        Args:
            h0: Layer-0 hidden states ``[B, S, H]`` or pooled summary ``[B, H]``.
            prompt_mask: Optional ``[B, S]`` bool/float mask restricting pooling
                to prompt tokens (prevents future assistant-token leakage!).
            top_k: Override ``self.top_k`` (1 or 2).

        Returns:
            ``(pack_indices [B, k], convex_weights_f32 [B, k])`` with ``sum(w) == 1``.
        """
        k = self.top_k if top_k is None else top_k
        if k not in (1, 2) or k > self.num_packs:
            raise ValueError(f"Invalid top_k={k} for num_packs={self.num_packs}")

        if h0.ndim == 3:
            h0_f32 = h0.float()
            if prompt_mask is not None:
                if prompt_mask.shape != h0.shape[:2]:
                    raise ValueError(
                        f"prompt_mask shape {tuple(prompt_mask.shape)} != {tuple(h0.shape[:2])}"
                    )
                m = prompt_mask.to(device=h0.device, dtype=torch.float32).unsqueeze(-1)
                denom = m.sum(dim=1).clamp(min=1.0)
                pooled = (h0_f32 * m).sum(dim=1) / denom
            else:
                pooled = h0_f32.mean(dim=1)
        elif h0.ndim == 2:
            pooled = h0.float()
        else:
            raise ValueError(f"Expected 2D or 3D h0, got {h0.ndim}D")

        q = F.normalize(pooled, dim=-1, eps=1e-6)
        p = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
        sims = q @ p.transpose(0, 1)  # [B, N]

        top_vals, top_idx = torch.topk(sims, k=k, dim=-1)
        if k == 1:
            weights = torch.ones_like(top_vals, dtype=torch.float32)
        else:
            weights = F.softmax(top_vals / self.temperature, dim=-1).to(torch.float32)
        return top_idx, weights


def mix_pack_deltas(
    h_base: torch.Tensor,
    pack_deltas: Sequence[torch.Tensor],
    weights: torch.Tensor,
    max_rms_ratio: float = 0.5,
    eps: float = 1e-6,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Convexly mix multi-pack deltas (sum w_i = 1) in FP32 with post-sum RMS clamp.

    Args:
        h_base: Base trunk hidden state ``[B, S, H]``.
        pack_deltas: Sequence of ``K`` delta tensors each of shape ``[B, S, H]``.
        weights: Convex weights ``[B, K]`` or ``[K]`` (normalized in FP32).
        max_rms_ratio: Maximum allowed ratio ``RMS(delta) / RMS(h_base)``.
        validate: If True, runs explicit host-side convexity assertions (set
            ``validate=False`` inside GPU hot paths to avoid host-sync stalls).
    """
    if not pack_deltas:
        raise ValueError("pack_deltas must be non-empty")
    if max_rms_ratio <= 0.0:
        raise ValueError("max_rms_ratio must be > 0")

    k = len(pack_deltas)
    w_orig_dtype = weights.dtype
    w = weights.to(device=h_base.device, dtype=torch.float32)
    if w.ndim == 1:
        if w.shape[0] != k:
            raise ValueError(f"Expected {k} weights, got {w.shape[0]}")
        w = w.view(1, k).expand(h_base.shape[0], k)
    elif w.ndim == 2:
        if w.shape != (h_base.shape[0], k):
            raise ValueError(f"Expected weights [{h_base.shape[0]}, {k}], got {tuple(w.shape)}")
    else:
        raise ValueError(f"Expected 1D or 2D weights, got {w.ndim}D")

    if validate:
        if bool((w < -1e-6).any()):
            raise ValueError("Convex mixing weights must be non-negative")
        # Dtype-aware tolerance if caller passed pre-rounded BF16/FP16 weights.
        tol = 2e-2 if w_orig_dtype in (torch.bfloat16, torch.float16) else 1e-4
        weight_sums = w.sum(dim=-1)
        if not bool(torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=tol)):
            raise ValueError(
                f"Convex mixing weights must sum to 1.0 (tol={tol}), got "
                f"min={weight_sums.min().item():.6f}, max={weight_sums.max().item():.6f}"
            )

    # Renormalize cleanly in FP32 so BF16 input rounding never perturbs the convex sum.
    w = w.clamp(min=0.0)
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    stacked = torch.stack([d.float() for d in pack_deltas], dim=1)  # [B, K, S, H]
    mixed = (stacked * w.view(h_base.shape[0], k, 1, 1)).sum(dim=1)  # [B, S, H]

    base_rms = torch.sqrt(h_base.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    delta_rms = torch.sqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    cap = max_rms_ratio * base_rms
    scale = torch.clamp(cap / delta_rms, max=1.0)
    return (mixed * scale).to(h_base.dtype)
