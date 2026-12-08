# **************************************************
# Copyright (c) 2026, Mayank Mishra
# **************************************************

from pathlib import Path

from transformers import AutoTokenizer

from .compact4k import ExactLUTCompact4kTokenizer, is_compact4k_checkpoint, load_eval_tokenizer, resolve_source_tokenizer


_CUSTOM_TOKENIZER_CLASS_MAP = {
    "ExactLUTCompact4kTokenizer": ExactLUTCompact4kTokenizer,
}
TOKENIZER_TYPE = AutoTokenizer | ExactLUTCompact4kTokenizer


def get_tokenizer(tokenizer_class_name: str, tokenizer_name: str, **tokenizer_class_args: dict) -> TOKENIZER_TYPE:
    if tokenizer_class_name == AutoTokenizer.__name__:
        resolved = tokenizer_name
        if resolved is not None and not Path(resolved).exists():
            repo_tok = Path(__file__).resolve().parents[2] / resolved
            if repo_tok.exists():
                resolved = str(repo_tok)
        tokenizer = AutoTokenizer.from_pretrained(resolved)
    else:
        tokenizer = _CUSTOM_TOKENIZER_CLASS_MAP[tokenizer_class_name](**tokenizer_class_args)

    return tokenizer
