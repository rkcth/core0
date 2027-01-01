# SPDX-License-Identifier: Apache-2.0
"""Canonical Core0 Bus ABI v1 64K (uint16) control token IDs.

Matches the frozen `core0_lab/tokenizer_64k/core0_64k_tokenizer.json` layout
(65,472 base ByteLevel BPE tokens + 64 immutable control tokens 65,472..65,535).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

VOCAB_SIZE: int = 65_536
BASE_VOCAB_SIZE: int = 65_472
CONTROL_BLOCK_START: int = 65_472

# Chat / Sequence control tokens (special=True)
TOK_BOS: int = 65_472
TOK_EOS: int = 65_473
TOK_PAD: int = 65_474
TOK_IM_START: int = 65_475
TOK_IM_END: int = 65_476
TOK_SYSTEM: int = 65_477
TOK_USER: int = 65_478
TOK_ASSISTANT: int = 65_479

# Reasoning & Coprocessor Bus tokens (special=False)
TOK_THINK_OPEN: int = 65_480
TOK_THINK_CLOSE: int = 65_481
TOK_C_OPEN: int = 65_482
TOK_C_CLOSE: int = 65_483
TOK_ARROW: int = 65_484  # =>
TOK_KB_OPEN: int = 65_485
TOK_KB_CLOSE: int = 65_486
TOK_SYM_OPEN: int = 65_487
TOK_SYM_CLOSE: int = 65_488
TOK_OBS_OPEN: int = 65_489
TOK_OBS_CLOSE: int = 65_490
TOK_FRAME_OPEN: int = 65_491
TOK_FRAME_CLOSE: int = 65_492
TOK_RET_OPEN: int = 65_493
TOK_RET_CLOSE: int = 65_494
TOK_ABORT: int = 65_495
TOK_PTR_OPEN: int = 65_496
TOK_PTR_CLOSE: int = 65_497
TOK_KB_REF_OPEN: int = 65_498
TOK_KB_REF_CLOSE: int = 65_499
TOK_TOOL_CALL_OPEN: int = 65_500
TOK_TOOL_CALL_CLOSE: int = 65_501
TOK_TOOL_RESP_OPEN: int = 65_502
TOK_TOOL_RESP_CLOSE: int = 65_503

# Phase-2 forward-compatible slots (special=False)
TOK_FORK_OPEN: int = 65_504
TOK_FORK_CLOSE: int = 65_505
TOK_LANE_OPEN: int = 65_506
TOK_LANE_CLOSE: int = 65_507

# Reserved expansion slots (special=True): 65_508 .. 65_535
TOK_RESERVED_START: int = 65_508
TOK_RESERVED_END: int = 65_535

# Phase-2 Bus ABI v1 semantic assignments within 65_508..65_535 (tokenizer JSON frozen!)
TOK_LAT_BOS: int = 65_508      # <|reserved_0|> -> <lat_bos>
TOK_LAT_SLOT: int = 65_509     # <|reserved_1|> -> <lat_slot>
TOK_LAT_ROW_SEP: int = 65_510  # <|reserved_2|> -> <lat_row_sep>
TOK_LAT_EOS: int = 65_511      # <|reserved_3|> -> <lat_eos>
TOK_LAT_NULL: int = 65_512     # <|reserved_4|> -> <lat_null>
TOK_EXT_START: int = 65_513    # <|reserved_5|> .. <|reserved_27|> -> <ext_05> .. <ext_27>
TOK_EXT_END: int = 65_535

PHASE2_RESERVED_ALIAS_MAP: Dict[str, int] = {
    "<lat_bos>": TOK_LAT_BOS,
    "<lat_slot>": TOK_LAT_SLOT,
    "<lat_row_sep>": TOK_LAT_ROW_SEP,
    "<lat_eos>": TOK_LAT_EOS,
    "<lat_null>": TOK_LAT_NULL,
    **{f"<ext_{k:02d}>": TOK_RESERVED_START + k for k in range(5, 28)},
}

# Phase-2 Bus ABI v1 Latent Carrier Protocol slots (within 65_508..65_535; Carbon Audit 15 Claim 1)
TOK_LAT_BOS: int = 65_508
TOK_LAT_SLOT: int = 65_509
TOK_LAT_ROW_SEP: int = 65_510
TOK_LAT_EOS: int = 65_511

LATENT_CARRIER_TOKEN_MAP: Dict[str, int] = {
    "<lat_bos>": TOK_LAT_BOS,
    "<lat_slot>": TOK_LAT_SLOT,
    "<lat_row_sep>": TOK_LAT_ROW_SEP,
    "<lat_eos>": TOK_LAT_EOS,
}

CONTROL_TOKEN_MAP: Dict[str, int] = {
    "<|bos|>": TOK_BOS,
    "<|eos|>": TOK_EOS,
    "<|pad|>": TOK_PAD,
    "<|im_start|>": TOK_IM_START,
    "<|im_end|>": TOK_IM_END,
    "<|system|>": TOK_SYSTEM,
    "<|user|>": TOK_USER,
    "<|assistant|>": TOK_ASSISTANT,
    "<think>": TOK_THINK_OPEN,
    "</think>": TOK_THINK_CLOSE,
    "<c>": TOK_C_OPEN,
    "</c>": TOK_C_CLOSE,
    "=>": TOK_ARROW,
    "<kb>": TOK_KB_OPEN,
    "</kb>": TOK_KB_CLOSE,
    "<sym>": TOK_SYM_OPEN,
    "</sym>": TOK_SYM_CLOSE,
    "<obs>": TOK_OBS_OPEN,
    "</obs>": TOK_OBS_CLOSE,
    "<frame>": TOK_FRAME_OPEN,
    "</frame>": TOK_FRAME_CLOSE,
    "<ret>": TOK_RET_OPEN,
    "</ret>": TOK_RET_CLOSE,
    "<abort/>": TOK_ABORT,
    "<ptr>": TOK_PTR_OPEN,
    "</ptr>": TOK_PTR_CLOSE,
    "<kb_ref>": TOK_KB_REF_OPEN,
    "</kb_ref>": TOK_KB_REF_CLOSE,
    "<tool_call>": TOK_TOOL_CALL_OPEN,
    "</tool_call>": TOK_TOOL_CALL_CLOSE,
    "<tool_response>": TOK_TOOL_RESP_OPEN,
    "</tool_response>": TOK_TOOL_RESP_CLOSE,
    "<fork>": TOK_FORK_OPEN,
    "</fork>": TOK_FORK_CLOSE,
    "<lane>": TOK_LANE_OPEN,
    "</lane>": TOK_LANE_CLOSE,
}

ID_TO_CONTROL_TOKEN: Dict[int, str] = {v: k for k, v in CONTROL_TOKEN_MAP.items()}

DEFAULT_TOKENIZER_PATH: Path = (
    Path(__file__).resolve().parent.parent / "tokenizer_64k" / "core0_64k_tokenizer.json"
)


@dataclass(frozen=True)
class BusABIInfo:
    vocab_size: int = VOCAB_SIZE
    base_vocab_size: int = BASE_VOCAB_SIZE
    control_block_start: int = CONTROL_BLOCK_START
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH
