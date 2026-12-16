"""What quantization buys and what it costs: size, speed and quality for each format.

    python scripts/quant_eval.py models/smollm2-135m.tw models/smollm2-135m-q8.tw \\
        models/smollm2-135m-q4e8.tw models/smollm2-135m-q4.tw

The first model is the float32 reference. For each model:
- file size;
- perplexity on the WikiText-2 test split (python/get_wikitext.py), first --tokens tokens,
  in windows of 512: how well it predicts real text, lower is better;
- speed: `tokenwise bench`, median of --reps runs;
- greedy agreement with float32 on chat prompts: how many generated tokens are identical
  before the first difference (a strict test: one flipped near-tie changes the rest).

Writes evals/quantization.md.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / ("tokenwise.exe" if os.name == "nt" else "tokenwise")
WIKI = ROOT / "evals" / "data" / "wikitext2-test.txt"

PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about the sea.",
    "Explain what a KV cache is in two sentences.",
    "Translate 'good morning' into Spanish and French.",
    "Give me three tips for learning to code.",
    "What causes rain?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Write a Python function that reverses a string.",
]


def tw(*args: str) -> str:
    return subprocess.run([str(EXE), *args], check=True, capture_output=True, text=True).stdout


def perplexity(model: Path, tokens: int) -> tuple[float, int]:
    out = tw("perplexity", str(model), "--file", str(WIKI), "--max-tokens", str(tokens))
    kv = dict(re.findall(r"(\w+)=(\S+)", out))
    return float(kv["perplexity"]), int(kv["tokens"])


def speed(model: Path, reps: int) -> tuple[float, float, float]:
    """Median prompt and generation speed with all threads, and generation on one thread."""
    pre, dec, one = [], [], []
    for _ in range(reps):
        kv = dict(re.findall(r"(\w+)=(\S+)", tw("bench", str(model), "--prompt-len", "64", "--steps", "32")))
        pre.append(float(kv["prefill_tok_s"]))
        dec.append(float(kv["decode_tok_s"]))
        kv = dict(re.findall(r"(\w+)=(\S+)", tw("bench", str(model), "--prompt-len", "8", "--steps", "32",
                                                 "--threads", "1")))
        one.append(float(kv["decode_tok_s"]))
    return statistics.median(pre), statistics.median(dec), statistics.median(one)


def greedy(model: Path, ids: list[int], steps: int) -> list[int]:
    line = tw("generate", str(model), "--tokens", ",".join(map(str, ids)), "--steps", str(steps)).strip()
    return [int(x) for x in line.splitlines()[0].split(",") if x] if line else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--repo", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    args = ap.parse_args()
    if not WIKI.exists():
        raise SystemExit("run python/get_wikitext.py first")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.repo)
    prompts = []
    for p in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        prompts.append([int(i) for i in ids])

    rows, ref = [], None
    for model in args.models:
        fmt = re.search(r"weights\s+(.+)", tw("info", str(model))).group(1).strip()
        size = model.stat().st_size / 1e6
        ppl, scored = perplexity(model, args.tokens)
        pre, dec, one = speed(model, args.reps)
        outs = [greedy(model, ids, args.steps) for ids in prompts]
        if ref is None:
            ref = outs
        same = total = 0
        for a, b in zip(outs, ref):
            k = 0
            while k < min(len(a), len(b)) and a[k] == b[k]:
                k += 1
            same += k
            total += len(b)
        rows.append({"model": model.name, "fmt": fmt, "size": size, "ppl": ppl, "pre": pre,
                     "dec": dec, "one": one, "same": same, "total": total})
        print(f"{model.name:26} {fmt:30} {size:6.0f} MB  ppl {ppl:7.3f}  prompt {pre:6.1f}  "
              f"gen {dec:5.1f} tok/s (1 thread {one:4.1f})  greedy {same}/{total}")

    base = rows[0]
    lines = [
        "# Quantization: SmolLM2-135M-Instruct", "",
        f"Perplexity on the first {scored:,} tokens of WikiText-2 (test, raw), in windows of 512 tokens. "
        f"Speed is the median of {args.reps} runs of `tokenwise bench` (64-token prompt, 32 generated "
        "tokens, 8 threads, i7-1165G7 laptop). \"Same as float32\" counts generated tokens identical "
        f"to the float32 model's, up to the first difference, over {len(PROMPTS)} chat prompts of up to "
        f"{args.steps} tokens. Generated by `scripts/quant_eval.py`.", "",
        "| weights | file | perplexity | prompt tok/s | generation tok/s | generation, 1 thread | same as float32 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = (r["ppl"] / base["ppl"] - 1) * 100
        lines.append(
            f"| {r['fmt']} | {r['size']:.0f} MB ({r['size'] / base['size'] * 100:.0f}%) "
            f"| {r['ppl']:.2f}{'' if r is base else f' ({d:+.1f}%)'} "
            f"| {r['pre']:.1f} | {r['dec']:.1f} ({r['dec'] / base['dec']:.2f}x) "
            f"| {r['one']:.1f} ({r['one'] / base['one']:.2f}x) | {r['same']}/{r['total']} |")
    out = ROOT / "evals" / "quantization.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
