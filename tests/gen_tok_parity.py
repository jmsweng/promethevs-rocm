#!/usr/bin/env python3
"""Generate a real HuggingFace ByteLevel-BPE tokenizer.json and parity test cases."""

import os
import sys
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <outdir>", file=sys.stderr)
        return 1

    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    corpus = [
        "Hello, world! It's a test: don't, we're, I've, I'm, you'll, he'd.",
        "def foo(x: int) -> int:\n    return x * x + 42  # comment",
        "a + b = 123.45e-6; std::vector<int32_t> v = {1, 2, 3};",
        "   multiple   spaces\n\n  next line\t\ttab   ",
        "你好世界！Hello 🚀🌟 DeepSeek-V4 Flash inference engine.",
        "The quick brown fox jumps over the lazy dog.",
    ]

    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer=trainer)

    special_tokens = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "</think>",
        "<｜DSML｜>",
    ]
    tok.add_special_tokens(special_tokens)

    tok_path = os.path.join(outdir, "tokenizer.json")
    tok.save(tok_path)

    test_cases = [
        "",
        "Hello, world!",
        "It's a test: don't, we're, I've, I'm, you'll, he'd.",
        "   multiple   spaces\n\n  next line\t\ttab   ",
        "def foo(x: int) -> int:\n    return x * x + 42  # a + b = 123.45e-6",
        "你好世界！Hello 🚀🌟 DeepSeek-V4",
        "<｜begin▁of▁sentence｜><｜User｜>Solve x^2=4<｜Assistant｜><think>hmm</think><｜DSML｜>done<｜end▁of▁sentence｜>",
        "mix <｜User｜>  tabs\t\tand\n\nspaces 🚀 你好 <｜Assistant｜>",
    ]

    cases_path = os.path.join(outdir, "cases.txt")
    with open(cases_path, "w", encoding="utf-8") as f:
        for text in test_cases:
            enc = tok.encode(text, add_special_tokens=False)
            dec = tok.decode(enc.ids, skip_special_tokens=False)
            hex_in = text.encode("utf-8").hex()
            ids_str = ",".join(str(i) for i in enc.ids)
            hex_dec = dec.encode("utf-8").hex()
            f.write(f"{hex_in}\t{ids_str}\t{hex_dec}\n")

    print(f"Wrote {tok_path} and {cases_path} ({len(test_cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
