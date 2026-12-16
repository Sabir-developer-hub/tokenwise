"""A NumPy reference of the Llama architecture, and the .tw model file writer.

The C++ engine is checked against this file: same weights in, same logits out. It follows
the Hugging Face Llama conventions (rotate-half RoPE, grouped-query attention, SwiGLU), so
real models exported from Hugging Face run in both without reordering weights.

    python python/reference.py fixture tests/fixtures      # tiny random model + expected
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MAGIC, VERSION = b"TKWS", 1
DTYPES = {"f32": 0, "u8": 1}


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


def forward(cfg: Config, w: dict, tokens: list[int]) -> np.ndarray:
    """Logits for every position of `tokens`, with causal attention: [seq, vocab]."""
    n = len(tokens)
    hd, nh, nkv = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    x = w["tok_embeddings"][tokens].astype(np.float32)
    pos = np.arange(n)
    mask = np.triu(np.full((n, n), -np.inf, dtype=np.float32), k=1)
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        h = rmsnorm(x, w[p + "attn_norm"], cfg.norm_eps)
        q = (h @ w[p + "wq"].T).reshape(n, nh, hd)
        k = (h @ w[p + "wk"].T).reshape(n, nkv, hd)
        v = (h @ w[p + "wv"].T).reshape(n, nkv, hd)
        q, k = rope(q, pos, cfg.rope_theta), rope(k, pos, cfg.rope_theta)
        rep = nh // nkv
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        att = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        out = np.einsum("hqk,khd->qhd", att, v).reshape(n, nh * hd)
        x = x + out @ w[p + "wo"].T
        h = rmsnorm(x, w[p + "ffn_norm"], cfg.norm_eps)
        x = x + (silu(h @ w[p + "w_gate"].T) * (h @ w[p + "w_up"].T)) @ w[p + "w_down"].T
    x = rmsnorm(x, w["norm"], cfg.norm_eps)
    out = w["tok_embeddings"] if cfg.tied_embeddings else w["output"]
    return (x @ out.T).astype(np.float32)


def greedy(cfg: Config, w: dict, prompt: list[int], steps: int) -> list[int]:
    tokens = list(prompt)
    for _ in range(steps):
        tokens.append(int(np.argmax(forward(cfg, w, tokens)[-1])))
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
    entries = [(name, np.ascontiguousarray(w[name], dtype=np.float32)) for name in names]
    for name, blob in (extra or {}).items():
        entries.append((name, np.frombuffer(bytes(blob), dtype=np.uint8)))
    table_size = sum(2 + len(n.encode()) + 2 + 4 * a.ndim + 16 for n, a in entries)
    offset = len(head) + table_size
    table, blobs = b"", []
    for name, a in entries:
        offset = (offset + 63) // 64 * 64
        nb = name.encode()
        dtype = DTYPES["u8"] if a.dtype == np.uint8 else DTYPES["f32"]
        table += struct.pack("<H", len(nb)) + nb + struct.pack("<BB", dtype, a.ndim)
        table += struct.pack(f"<{a.ndim}I", *a.shape) + struct.pack("<QQ", offset, a.nbytes)
        blobs.append((offset, a.tobytes()))
        offset += a.nbytes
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


def make_fixtures(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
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
