#!/usr/bin/env python3
"""
Generate engram_meta.bin (HV41ENG2 v2) matching DeepSeek-V4.1-Flash-1214 inference/engram.py
using only `tokenizers` and `numpy` (no PyTorch or SymPy required).
"""

import argparse
import json
import os
import struct
import sys

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set) -> int:
    candidate = start + 1
    while not is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tok: Tokenizer, vocab_size: int) -> tuple[list[int], int]:
    sentinel = "\ue000"
    norm = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = tok.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(token_id)
        else:
            normalized = norm.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate HV41ENG2 engram_meta.bin for DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--model-dir", required=True, help="Directory with config.json and tokenizer.json")
    parser.add_argument("--out", required=True, help="Output engram_meta.bin path")
    args = parser.parse_args()

    cfg_path = os.path.join(args.model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = raw.get("text_config", raw)

    tok_path = os.path.join(args.model_dir, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    vocab_size = int(cfg.get("vocab_size", tok.get_vocab_size()))
    tok_vocab_size = tok.get_vocab_size()
    if tok_vocab_size != vocab_size:
        print(
            f"[gen_engram_meta] Note: tokenizer vocab={tok_vocab_size}, config vocab={vocab_size}; using tokenizer size",
            flush=True,
        )
    eff_vocab = tok_vocab_size

    expected_comp = int(cfg["engram_compressed_vocab_size"])
    layer_ids = [int(x) for x in cfg["engram_layer_ids"]]
    max_ngram_size = int(cfg["engram_max_ngram_size"])
    engram_vocab_size = int(cfg["engram_vocab_size"])
    n_heads = int(cfg["engram_n_heads"])
    pad_token_id = int(cfg.get("engram_pad_token_id", cfg.get("engram_pad_id", 2)))

    token_map, comp_vocab_size = build_compressed_token_map(tok, eff_vocab)
    if comp_vocab_size != expected_comp:
        print(
            f"[gen_engram_meta] ERROR: compressed_vocab_size={comp_vocab_size} != expected {expected_comp}",
            file=sys.stderr,
        )
        return 1

    pad_comp_id = token_map[pad_token_id]

    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // comp_vocab_size) // 2)
    multipliers = []
    for layer_id in layer_ids:
        rng = np.random.default_rng(10007 * layer_id)
        vals = rng.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        multipliers.append((vals * 2 + 1).astype(np.int64))

    primes_all = []
    offsets_all = []
    seen: set[int] = set()
    for _ in layer_ids:
        flat_p = []
        for _ng in range(max_ngram_size - 1):
            cur = engram_vocab_size - 1
            for _h in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                flat_p.append(cur)
        offs = np.cumsum([0, *flat_p[:-1]], dtype=np.int64)
        primes_all.append(np.array(flat_p, dtype=np.int64))
        offsets_all.append(offs)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"HV41ENG2")
        f.write(
            struct.pack(
                "<IIIIIII",
                2,  # version
                eff_vocab,
                comp_vocab_size,
                pad_comp_id,
                len(layer_ids),
                max_ngram_size,
                n_heads,
            )
        )
        f.write(np.array(token_map, dtype=np.int32).tobytes())
        for row in multipliers:
            f.write(row.astype(np.int64).tobytes())
        for row in primes_all:
            f.write(row.astype(np.int64).tobytes())
        for row in offsets_all:
            f.write(row.astype(np.int64).tobytes())

    n_cols = (max_ngram_size - 1) * n_heads
    print(
        f"[gen_engram_meta] Wrote {args.out}: vocab={eff_vocab}, compressed={comp_vocab_size}, "
        f"pad_comp={pad_comp_id}, layers={layer_ids}, n_cols={n_cols}, "
        f"bytes={os.path.getsize(args.out)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
