"""A NumPy reference of the Llama architecture, and the .tw model file writer.

The C++ engine is checked against this file: same weights in, same logits out. It follows
the Hugging Face Llama conventions (rotate-half RoPE, grouped-query attention, SwiGLU), so
real models exported from Hugging Face run in both without reordering weights.

    python python/reference.py fixture tests/fixtures      # tiny random model + expected
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

MAGIC, VERSION = b"TKWS", 1
DTYPES = {"f32": 0, "u8": 1, "q8_0": 2, "q4_0": 3}
QK = 32  # values per quantization block
BLOCK_BYTES = {"q8_0": 4 + QK, "q4_0": 4 + QK // 2}  # a float32 scale, then the values


# ---------------------------------------------------------------- quantization
#
# Q8_0: each block of 32 weights stores scale d = max|w| / 127 and 32 int8 values, w ~ q * d.
# Q4_0: each block stores d = m / -8, where m is the value of largest magnitude (sign kept),
#       and 32 4-bit values q in 0..15, w ~ (q - 8) * d. Byte j holds element j in its low
#       nibble and element j + 16 in its high nibble (the llama.cpp layout).


class Quantized:
    """A weight matrix in a block format: the raw bytes, its kind and logical shape."""

    def __init__(self, kind: str, shape: tuple[int, int], data: bytes):
        self.kind, self.shape, self.data = kind, shape, data


def quantize(w: np.ndarray, kind: str) -> Quantized:
    rows, cols = w.shape
    if cols % QK:
        raise ValueError(f"{kind} needs rows that are a multiple of {QK} long, got {cols}")
    b = w.astype(np.float32).reshape(rows, cols // QK, QK)
    if kind == "q8_0":
        d = np.abs(b).max(-1) / 127.0
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        q = np.clip(np.round(b * inv[..., None]), -127, 127).astype(np.int8)
        out = np.concatenate([d.astype(np.float32)[..., None].view(np.uint8), q.view(np.uint8)], -1)
    elif kind == "q4_0":
        idx = np.abs(b).argmax(-1)
        m = np.take_along_axis(b, idx[..., None], -1)[..., 0]
        d = m / -8.0
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        q = np.clip(np.floor(b * inv[..., None] + 8.5), 0, 15).astype(np.uint8)
        packed = q[..., :QK // 2] | (q[..., QK // 2:] << 4)
        out = np.concatenate([d.astype(np.float32)[..., None].view(np.uint8), packed], -1)
    else:
        raise ValueError(kind)
    return Quantized(kind, (rows, cols), np.ascontiguousarray(out).tobytes())


def dequantize(qt: Quantized) -> np.ndarray:
    rows, cols = qt.shape
    raw = np.frombuffer(qt.data, dtype=np.uint8).reshape(rows, cols // QK, BLOCK_BYTES[qt.kind])
    d = raw[..., :4].copy().view(np.float32)  # [rows, blocks, 1]
    if qt.kind == "q8_0":
        q = raw[..., 4:].view(np.int8).astype(np.float32)
    else:
        packed = raw[..., 4:]
        q = np.concatenate([packed & 15, packed >> 4], -1).astype(np.float32) - 8
    return (q * d).reshape(rows, cols).astype(np.float32)


MATRICES = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")


def quantize_weights(cfg: "Config", w: dict, kind: str, embed: str | None = None) -> dict:
    """Quantize the layers' matrices to `kind`, and the embeddings (the output too, when
    they are tied) to `embed` (default: the same kind; "f32" keeps them)."""
    embed = embed or kind
    out = dict(w)
    for name, a in w.items():
        if name.split(".")[-1] in MATRICES:
            out[name] = quantize(a, kind)
    for name in ("tok_embeddings", "output"):
        if name in w and embed != "f32":
            out[name] = quantize(w[name], embed)
    return out


def dense(w: dict) -> dict:
    """The float32 weights a quantized model really computes with."""
    return {k: dequantize(v) if isinstance(v, Quantized) else v for k, v in w.items()}


@dataclass
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    max_seq_len: int
    tied_embeddings: int = 0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


# ---------------------------------------------------------------- the model


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, positions, theta):
    """x: [seq, heads, head_dim]. Hugging Face's rotate-half convention."""
    hd = x.shape[-1]
    half = hd // 2
    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    ang = positions[:, None].astype(np.float64) * inv[None, :]  # [seq, half]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


def quantize_activations(x: np.ndarray) -> np.ndarray:
    """What the engine multiplies a quantized weight matrix with: the activations rounded to
    int8 in blocks of 32, each block with scale max|x| / 127 (float32 arithmetic and
    round-half-to-even, as in the C++ code)."""
    shape = x.shape
    b = x.astype(np.float32).reshape(*shape[:-1], shape[-1] // QK, QK)
    d = (np.abs(b).max(-1) / np.float32(127)).astype(np.float32)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0).astype(np.float32)
    q = np.clip(np.round(b * inv[..., None]), -127, 127)
    return (q * d[..., None]).astype(np.float32).reshape(shape)


def forward(cfg: Config, w: dict, tokens: list[int], quantized: frozenset = frozenset()) -> np.ndarray:
    """Logits for every position of `tokens`, with causal attention: [seq, vocab].

    `quantized` names the weight matrices stored in a block format: their inputs are
    rounded to int8 first, as the engine's integer kernels do."""
    def mm(x, name):
        return (quantize_activations(x) if name in quantized else x) @ w[name].T

    n = len(tokens)
    hd, nh, nkv = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    x = w["tok_embeddings"][tokens].astype(np.float32)
    pos = np.arange(n)
    mask = np.triu(np.full((n, n), -np.inf, dtype=np.float32), k=1)
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        h = rmsnorm(x, w[p + "attn_norm"], cfg.norm_eps)
        q = mm(h, p + "wq").reshape(n, nh, hd)
        k = mm(h, p + "wk").reshape(n, nkv, hd)
        v = mm(h, p + "wv").reshape(n, nkv, hd)
        q, k = rope(q, pos, cfg.rope_theta), rope(k, pos, cfg.rope_theta)
        rep = nh // nkv
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        att = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        out = np.einsum("hqk,khd->qhd", att, v).reshape(n, nh * hd)
        x = x + mm(out, p + "wo")
        h = rmsnorm(x, w[p + "ffn_norm"], cfg.norm_eps)
        x = x + mm(silu(mm(h, p + "w_gate")) * mm(h, p + "w_up"), p + "w_down")
    x = rmsnorm(x, w["norm"], cfg.norm_eps)
    return mm(x, "tok_embeddings" if cfg.tied_embeddings else "output").astype(np.float32)


def greedy(cfg: Config, w: dict, prompt: list[int], steps: int,
           quantized: frozenset = frozenset()) -> list[int]:
    tokens = list(prompt)
    for _ in range(steps):
        tokens.append(int(np.argmax(forward(cfg, w, tokens, quantized)[-1])))
    return tokens[len(prompt):]


def tensor_names(cfg: Config) -> list[str]:
    names = ["tok_embeddings"]
    for i in range(cfg.n_layers):
        names += [f"layers.{i}.{n}" for n in ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm",
                                              "w_gate", "w_up", "w_down")]
    names.append("norm")
    if not cfg.tied_embeddings:
        names.append("output")
    return names


def random_weights(cfg: Config, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    hd = cfg.head_dim
    shapes = {"tok_embeddings": (cfg.vocab_size, cfg.dim), "norm": (cfg.dim,),
              "output": (cfg.vocab_size, cfg.dim)}
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        shapes.update({p + "attn_norm": (cfg.dim,), p + "ffn_norm": (cfg.dim,),
                       p + "wq": (cfg.n_heads * hd, cfg.dim),
                       p + "wk": (cfg.n_kv_heads * hd, cfg.dim),
                       p + "wv": (cfg.n_kv_heads * hd, cfg.dim),
                       p + "wo": (cfg.dim, cfg.n_heads * hd),
                       p + "w_gate": (cfg.hidden_dim, cfg.dim),
                       p + "w_up": (cfg.hidden_dim, cfg.dim),
                       p + "w_down": (cfg.dim, cfg.hidden_dim)})
    w = {}
    for name in tensor_names(cfg):
        shape = shapes[name]
        if len(shape) == 1:  # norms: near 1, so they matter but don't blow up
            w[name] = (1.0 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        else:
            w[name] = (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)
    return w


# ---------------------------------------------------------------- the .tw file


def write_model(path: Path, cfg: Config, w: dict, extra: dict | None = None) -> None:
    """Header, config, a table of named tensors, then 64-byte-aligned data.

    `extra` holds byte blobs stored alongside the weights, such as the tokenizer.
    """
    names = tensor_names(cfg)
    c = cfg
    head = MAGIC + struct.pack("<I", VERSION)
    head += struct.pack("<8I2f", c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads,
                        c.vocab_size, c.max_seq_len, c.tied_embeddings, c.rope_theta,
                        c.norm_eps)
    head += struct.pack("<I", len(names) + len(extra or {}))
    entries = []  # (name, dtype, shape, bytes)
    for name in names:
        a = w[name]
        if isinstance(a, Quantized):
            entries.append((name, DTYPES[a.kind], a.shape, a.data))
        else:
            a = np.ascontiguousarray(a, dtype=np.float32)
            entries.append((name, DTYPES["f32"], a.shape, a.tobytes()))
    for name, blob in (extra or {}).items():
        entries.append((name, DTYPES["u8"], (len(blob),), bytes(blob)))
    table_size = sum(2 + len(n.encode()) + 2 + 4 * len(shape) + 16 for n, _, shape, _ in entries)
    offset = len(head) + table_size
    table, blobs = b"", []
    for name, dtype, shape, data in entries:
        offset = (offset + 63) // 64 * 64
        nb = name.encode()
        table += struct.pack("<H", len(nb)) + nb + struct.pack("<BB", dtype, len(shape))
        table += struct.pack(f"<{len(shape)}I", *shape) + struct.pack("<QQ", offset, len(data))
        blobs.append((offset, data))
        offset += len(data)
    with open(path, "wb") as f:
        f.write(head + table)
        for off, blob in blobs:
            f.write(b"\0" * (off - f.tell()))
            f.write(blob)


def write_expected(path: Path, tokens: list[int], logits: np.ndarray,
                   generated: list[int]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<III", len(tokens), logits.shape[1], len(generated)))
        f.write(struct.pack(f"<{len(tokens)}I", *tokens))
        f.write(logits.astype(np.float32).tobytes())
        f.write(struct.pack(f"<{len(generated)}I", *generated))


FIXTURES = {
    # a model in miniature with every feature: grouped-query attention, untied output
    "tiny": Config(dim=64, hidden_dim=172, n_layers=2, n_heads=8, n_kv_heads=2,
                   vocab_size=256, max_seq_len=160),
    # tied embeddings, plain multi-head attention, a different RoPE base
    "tied": Config(dim=48, hidden_dim=128, n_layers=3, n_heads=4, n_kv_heads=4,
                   vocab_size=128, max_seq_len=32, tied_embeddings=1, rope_theta=500000.0,
                   norm_eps=1e-6),
}


# quantized test models: (base fixture, layer format, embedding format, shape changes so
# every row is a whole number of 32-value blocks)
QUANT_FIXTURES = {"tiny_q8": ("tiny", "q8_0", None, {"hidden_dim": 160}),
                  "tiny_q4": ("tiny", "q4_0", None, {"hidden_dim": 160}),
                  "tied_q4": ("tied", "q4_0", "q8_0", {"dim": 64})}


def make_fixtures(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    seeds = {name: seed for seed, name in enumerate(FIXTURES, start=7)}
    for name, (base, kind, embed, shape) in QUANT_FIXTURES.items():
        cfg = replace(FIXTURES[base], **shape)
        qw = quantize_weights(cfg, random_weights(cfg, seeds[base]), kind, embed)
        w = dense(qw)  # expected outputs come from the values the quantized file holds
        qn = frozenset(k for k, v in qw.items() if isinstance(v, Quantized))
        tokens = [int(t) for t in np.random.default_rng(seeds[base]).integers(0, cfg.vocab_size, 12)]
        write_model(out / f"{name}.tw", cfg, qw)
        write_expected(out / f"{name}.expected.bin", tokens, forward(cfg, w, tokens, qn),
                       greedy(cfg, w, tokens[:4], 10, qn))
        print(f"{name}: {base} with {kind} layers, {embed or kind} embeddings")
    for seed, (name, cfg) in enumerate(FIXTURES.items(), start=7):
        w = random_weights(cfg, seed)
        tokens = [int(t) for t in np.random.default_rng(seed).integers(0, cfg.vocab_size, 12)]
        logits = forward(cfg, w, tokens)
        generated = greedy(cfg, w, tokens[:4], 10)
        write_model(out / f"{name}.tw", cfg, w)
        write_expected(out / f"{name}.expected.bin", tokens, logits, generated)
        print(f"{name}: {asdict(cfg)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fx = sub.add_parser("fixture", help="write tiny random models and their expected outputs")
    fx.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.cmd == "fixture":
        make_fixtures(args.out)


if __name__ == "__main__":
    main()
