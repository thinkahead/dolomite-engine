# **************************************************
# Exact Training-Matched Compact-4k LUT Tokenizer
# **************************************************

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizer


DEFAULT_SOURCE_TOKENIZER = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/tokenizers/granite-4.0-tiktoken"
DEFAULT_COMPACT_VOCAB_JSON = Path(__file__).resolve().parents[2] / "tokenizers/compact4k/compact4k_vocab.json"


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    """Exact inverse of GPT-2 / Tiktoken ByteLevel BPE unicode mapping."""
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


def _extract_token_raw_bytes(src_tok) -> tuple[list[bytes], set[int]]:
    """Build exact token_id -> raw UTF-8 bytes table for any ByteLevel BPE / Tiktoken HF tokenizer."""
    vocab_size = max(len(src_tok), getattr(src_tok, "vocab_size", 0))
    special_ids = set(getattr(src_tok, "all_special_ids", []) or [])
    if src_tok.eos_token_id is not None:
        special_ids.add(int(src_tok.eos_token_id))
    if src_tok.bos_token_id is not None:
        special_ids.add(int(src_tok.bos_token_id))
    if src_tok.pad_token_id is not None:
        special_ids.add(int(src_tok.pad_token_id))

    u2b = _gpt2_unicode_to_bytes()
    id_to_tok = {v: k for k, v in src_tok.get_vocab().items()}

    is_byte_level = "Ġ" in u2b and any("Ġ" in tok_s for tok_s in list(id_to_tok.values())[:2000])

    raw_table: list[bytes] = [b""] * vocab_size
    for tid in range(vocab_size):
        if tid in special_ids:
            raw_table[tid] = b""
            continue
        tok_s = id_to_tok.get(tid)
        if tok_s is None:
            raw_table[tid] = b""
            continue
        if is_byte_level and all(ch in u2b for ch in tok_s):
            raw_table[tid] = bytes(u2b[ch] for ch in tok_s)
        elif len(tok_s) == 6 and tok_s.startswith("<0x") and tok_s.endswith(">"):
            try:
                raw_table[tid] = bytes([int(tok_s[3:5], 16)])
            except ValueError:
                raw_table[tid] = tok_s.encode("utf-8", errors="ignore")
        else:
            raw_table[tid] = tok_s.encode("utf-8", errors="ignore")
    return raw_table, special_ids


def _build_retokenize_lut(
    source_tokenizer_name: str,
    target_mode: str,
    compact_vocab_json: str | None = None,
    target_tokenizer_name: str | None = None,
) -> tuple[list[list[int]], int, float]:
    """Build fast O(1) LUT mapping source BPE token ID -> target token ID list.

    Returns (lut, target_eod_id, estimated_expansion_ratio).
    """
    src_tok = AutoTokenizer.from_pretrained(source_tokenizer_name)
    raw_table, special_ids = _extract_token_raw_bytes(src_tok)

    if target_mode == "bytes":
        eod_id = 0
        lut: list[list[int]] = []
        for tid, raw_b in enumerate(raw_table):
            if tid in special_ids:
                lut.append([eod_id])
            else:
                lut.append(list(raw_b))
        return lut, eod_id, 5.2

    if target_mode == "compact4k":
        assert compact_vocab_json is not None, "compact_vocab_json required for target_mode='compact4k'"
        vocab_path = Path(compact_vocab_json)
        if not vocab_path.exists():
            repo_vocab = Path(__file__).resolve().parents[2] / compact_vocab_json
            if repo_vocab.exists():
                vocab_path = repo_vocab
        meta = json.loads(vocab_path.read_text())
        eod_id = int(meta["eod_token_id"])
        cid_to_bytes = {int(k): base64.b64decode(v) for k, v in meta["id_to_bytes_b64"].items()}
        byte_to_cid = {v: k for k, v in cid_to_bytes.items()}
        max_len = max(len(k) for k in byte_to_cid)

        lut = []
        for tid, raw_b in enumerate(raw_table):
            if tid in special_ids:
                lut.append([eod_id])
                continue
            if not raw_b:
                lut.append([])
                continue
            direct = byte_to_cid.get(raw_b)
            if direct is not None:
                lut.append([direct])
                continue
            pieces: list[int] = []
            i, n = 0, len(raw_b)
            while i < n:
                matched = False
                for L in range(min(max_len, n - i), 1, -1):
                    sub_cid = byte_to_cid.get(raw_b[i : i + L])
                    if sub_cid is not None:
                        pieces.append(sub_cid)
                        i += L
                        matched = True
                        break
                if not matched:
                    pieces.append(raw_b[i])
                    i += 1
            lut.append(pieces)
        return lut, eod_id, 1.8

    if target_mode == "hf_tokenizer":
        assert target_tokenizer_name is not None, "target_tokenizer_name required for target_mode='hf_tokenizer'"
        tgt_tok = AutoTokenizer.from_pretrained(target_tokenizer_name)
        eod_id = int(tgt_tok.eos_token_id)
        return [], eod_id, 1.25

    raise ValueError(f"Unsupported target_mode: {target_mode} (choose 'bytes', 'compact4k', or 'hf_tokenizer')")


def resolve_source_tokenizer(source_tokenizer: str | None = None) -> str:
    if source_tokenizer and Path(source_tokenizer).exists():
        return source_tokenizer
    env_src = os.environ.get("LT_SOURCE_TOKENIZER")
    if env_src and Path(env_src).exists():
        return env_src
    if Path(DEFAULT_SOURCE_TOKENIZER).exists():
        return DEFAULT_SOURCE_TOKENIZER
    raise FileNotFoundError(
        f"Could not find granite-4.0-tiktoken source tokenizer at {DEFAULT_SOURCE_TOKENIZER}; "
        "pass source_tokenizer_name=... or set LT_SOURCE_TOKENIZER env var."
    )


class ExactLUTCompact4kTokenizer(PreTrainedTokenizer):
    """HuggingFace PreTrainedTokenizer reproducing RetokenizedMegatronDataset(compact4k) 100%."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        source_tokenizer_name: str | None = None,
        compact_vocab_json: str | Path | None = None,
        **kwargs,
    ) -> None:
        self._source_tokenizer_name = resolve_source_tokenizer(source_tokenizer_name)
        self._compact_vocab_json = Path(compact_vocab_json or DEFAULT_COMPACT_VOCAB_JSON)
        meta = json.loads(self._compact_vocab_json.read_text())
        self._eod_id = int(meta["eod_token_id"])
        self._vocab_size = int(meta["vocab_size"])
        self._cid_to_bytes: dict[int, bytes] = {
            int(k): base64.b64decode(v) for k, v in meta["id_to_bytes_b64"].items()
        }

        self._id_to_tok: dict[int, str] = {cid: f"<c4k_{cid:04d}>" for cid in range(self._eod_id)}
        self._id_to_tok[self._eod_id] = "<|endoftext|>"
        self._tok_to_id: dict[str, int] = {t: i for i, t in self._id_to_tok.items()}

        self._src_tok = AutoTokenizer.from_pretrained(self._source_tokenizer_name)
        self._lut, lut_eod, _ = _build_retokenize_lut(
            source_tokenizer_name=self._source_tokenizer_name,
            target_mode="compact4k",
            compact_vocab_json=str(self._compact_vocab_json),
        )
        assert lut_eod == self._eod_id

        kwargs.setdefault("bos_token", "<|endoftext|>")
        kwargs.setdefault("eos_token", "<|endoftext|>")
        kwargs.setdefault("pad_token", "<|endoftext|>")
        kwargs.setdefault("unk_token", "<|endoftext|>")
        kwargs.setdefault("model_max_length", 1_000_000)
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok_to_id)

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        src_ids = self._src_tok.encode(text, add_special_tokens=False)
        lut = self._lut
        lut_len = len(lut)
        id_to_tok = self._id_to_tok
        out: list[str] = []
        for tid in src_ids:
            if 0 <= tid < lut_len:
                for cid in lut[tid]:
                    out.append(id_to_tok[cid])
        return out

    def _convert_token_to_id(self, token: str) -> int:
        return self._tok_to_id.get(token, self._eod_id)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_tok.get(int(index), "<|endoftext|>")

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        chunks: list[bytes] = []
        for t in tokens:
            cid = self._tok_to_id.get(t, self._eod_id)
            if cid == self._eod_id:
                chunks.append(b"<|endoftext|>")
            else:
                chunks.append(self._cid_to_bytes[cid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        out = Path(save_directory) / (
            f"{filename_prefix}-compact4k_vocab.json" if filename_prefix else "compact4k_vocab.json"
        )
        out.write_text(self._compact_vocab_json.read_text())
        return (str(out),)


def is_compact4k_checkpoint(ckpt_path: str | Path) -> bool:
    p = Path(ckpt_path) / "config.json"
    if not p.exists():
        return False
    try:
        cfg = json.loads(p.read_text())
    except Exception:
        return False
    return cfg.get("model_type") in ("learned_tokenizer", "unforgetful") and int(cfg.get("vocab_size", 0)) == 4096


def load_eval_tokenizer(ckpt_path: str | Path, source_tokenizer: str | None = None, **kwargs):
    """Load exact training-matched tokenizer for compact4k checkpoints, else standard AutoTokenizer."""
    if is_compact4k_checkpoint(ckpt_path):
        tok = ExactLUTCompact4kTokenizer(source_tokenizer_name=source_tokenizer)
        if "padding_side" in kwargs:
            tok.padding_side = kwargs["padding_side"]
        return tok
    return AutoTokenizer.from_pretrained(ckpt_path, **kwargs)
