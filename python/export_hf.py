"""Export a Hugging Face Llama-family model to a .tw file: weights and tokenizer.

    python python/export_hf.py export HuggingFaceTB/SmolLM2-135M-Instruct models/smollm2-135m.tw
    python python/export_hf.py export HuggingFaceTB/SmolLM2-135M-Instruct models/smollm2-q4.tw --quant q4_0 --embed q8_0
    python python/export_hf.py tokenizer-fixture tests/fixtures   # real tokenizer, tiny weights

Reads safetensors directly (bf16, f16 or f32), so exporting needs numpy and
huggingface_hub, not torch. Models whose architecture tokenwise does not run yet (biases
in attention, RoPE scaling, a head size that is not dim / heads) are refused with the
reason, rather than exported and run wrong.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from reference import Config, Quantized, quantize_weights, random_weights, write_model  # noqa: E402

DEFAULT_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"


class Unsupported(Exception):
    pass


def download(repo: str, revision: str | None, weights: bool) -> Path:
    from huggingface_hub import snapshot_download

    patterns = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    if weights:
        patterns += ["*.safetensors", "*.safetensors.index.json"]
    return Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))


# ---------------------------------------------------------------- weights

SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """All tensors of one safetensors file, as float32."""
    data = path.read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        if dtype not in SAFETENSORS_DTYPES:
            raise Unsupported(f"{name}: dtype {dtype}")
        a, b = info["data_offsets"]
        arr = np.frombuffer(data, dtype=SAFETENSORS_DTYPES[dtype], count=(b - a) //
                            np.dtype(SAFETENSORS_DTYPES[dtype]).itemsize, offset=base + a)
        if dtype == "BF16":  # bfloat16 is the top half of a float32
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        out[name] = arr.astype(np.float32).reshape(info["shape"])
    return out


def config_from_hf(c: dict) -> Config:
    if c.get("model_type") not in ("llama", "mistral") and "LlamaForCausalLM" not in c.get("architectures", []):
        raise Unsupported(f"architecture {c.get('architectures')} (only Llama-style models)")
    if c.get("attention_bias") or c.get("mlp_bias"):
        raise Unsupported("bias terms in attention or MLP")
    if c.get("rope_scaling"):
        raise Unsupported(f"RoPE scaling {c['rope_scaling']}")
    if c.get("hidden_act", "silu") != "silu":
        raise Unsupported(f"activation {c['hidden_act']}")
    dim, heads = c["hidden_size"], c["num_attention_heads"]
    if c.get("head_dim") not in (None, dim // heads):
        raise Unsupported("head_dim different from hidden_size / heads")
    return Config(dim=dim, hidden_dim=c["intermediate_size"], n_layers=c["num_hidden_layers"],
                  n_heads=heads, n_kv_heads=c.get("num_key_value_heads", heads),
                  vocab_size=c["vocab_size"], max_seq_len=c["max_position_embeddings"],
                  tied_embeddings=int(bool(c.get("tie_word_embeddings", False))),
                  rope_theta=float(c.get("rope_theta", 10000.0)),
                  norm_eps=float(c.get("rms_norm_eps", 1e-5)))


HF_NAMES = {"input_layernorm": "attn_norm", "self_attn.q_proj": "wq", "self_attn.k_proj": "wk",
            "self_attn.v_proj": "wv", "self_attn.o_proj": "wo",
            "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "w_gate",
            "mlp.up_proj": "w_up", "mlp.down_proj": "w_down"}


def weights_from_hf(cfg: Config, hf: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    w = {"tok_embeddings": hf["model.embed_tokens.weight"], "norm": hf["model.norm.weight"]}
    if not cfg.tied_embeddings:
        w["output"] = hf["lm_head.weight"]
    for i in range(cfg.n_layers):
        for hf_name, name in HF_NAMES.items():
            w[f"layers.{i}.{name}"] = hf[f"model.layers.{i}.{hf_name}.weight"]
    return w


# ---------------------------------------------------------------- tokenizer


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's map from bytes to printable characters, used in byte-level vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def token_id(tok: dict, s: str) -> int | None:
    for a in tok.get("added_tokens", []):
        if a["content"] == s:
            return a["id"]
    return tok["model"]["vocab"].get(s)


def tokenizer_blob(tok: dict, tok_cfg: dict, hf_cfg: dict) -> bytes:
    model = tok["model"]
    if model.get("type") != "BPE" or model.get("byte_fallback") or model.get("ignore_merges") \
            or model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        raise Unsupported("tokenizer is not plain byte-level BPE")
    if tok.get("normalizer") is not None:
        raise Unsupported(f"tokenizer normalizer {tok['normalizer']['type']}")
    pre = tok["pre_tokenizer"]
    steps = pre["pretokenizers"] if pre and pre["type"] == "Sequence" else [pre]
    kinds = [s["type"] for s in steps]
    split_digits = False
    if kinds == ["Digits", "ByteLevel"] and steps[0]["individual_digits"]:
        split_digits = True
    elif kinds != ["ByteLevel"]:
        raise Unsupported(f"pre-tokenizer {kinds}")
    if steps[-1].get("add_prefix_space") or not steps[-1].get("use_regex", True):
        raise Unsupported("ByteLevel options other than the GPT-2 defaults")
    for a in tok.get("added_tokens", []):
        if a.get("lstrip") or a.get("rstrip") or a.get("single_word") or a.get("normalized"):
            raise Unsupported(f"added token {a['content']!r} with matching options")

    decode = {c: b for b, c in bytes_to_unicode().items()}
    n = max([*model["vocab"].values(), *(a["id"] for a in tok.get("added_tokens", []))]) + 1
    n = max(n, hf_cfg.get("vocab_size", 0))
    vocab: list[bytes] = [b""] * n
    special = [0] * n
    for s, i in model["vocab"].items():
        vocab[i] = bytes(decode[ch] for ch in s)
    for a in tok.get("added_tokens", []):
        vocab[a["id"]] = a["content"].encode()
        special[a["id"]] = 1

    out = bytearray(b"TOK1")
    out += struct.pack("<I", n)
    for i in range(n):
        out += struct.pack("<BH", special[i], len(vocab[i])) + vocab[i]
    merges = model["merges"]
    out += struct.pack("<I", len(merges))
    v = model["vocab"]
    for m in merges:
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        out += struct.pack("<III", v[a], v[b], v[a + b])
    out += struct.pack("<I", int(split_digits))

    # a token to put first, if the tokenizer's post-processor adds one
    bos = -1
    post = tok.get("post_processor")
    if post and post.get("type") == "TemplateProcessing":
        first = post["single"][0]
        if "SpecialToken" in first:
            bos = token_id(tok, first["SpecialToken"]["id"])
    stops = set()
    eos = hf_cfg.get("eos_token_id")
    stops.update(eos if isinstance(eos, list) else [eos] if eos is not None else [])
    eos_tok = tok_cfg.get("eos_token")
    if isinstance(eos_tok, dict):
        eos_tok = eos_tok.get("content")
    for s in (eos_tok, "<|endoftext|>", "<|im_end|>"):
        if s and token_id(tok, s) is not None:
            stops.add(token_id(tok, s))
    out += struct.pack("<iI", bos, len(stops)) + struct.pack(f"<{len(stops)}i", *sorted(stops))

    template = tok_cfg.get("chat_template") or ""
    chat_kind = 1 if "<|im_start|>" in template else 0
    m = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>", template, re.S)
    system = m.group(1).encode() if (chat_kind and m) else b""
    out += struct.pack("<BI", chat_kind, len(system)) + system
    return bytes(out)


# ---------------------------------------------------------------- commands


def export(repo: str, out: Path, revision: str | None, quant: str = "f32",
           embed: str | None = None) -> None:
    src = download(repo, revision, weights=True)
    hf_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg = config_from_hf(hf_cfg)
    tok = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
    blob = tokenizer_blob(tok, tok_cfg, hf_cfg)
    hf = {}
    for f in sorted(src.glob("*.safetensors")):
        hf.update(read_safetensors(f))
    w = weights_from_hf(cfg, hf)
    params = sum(a.size for a in w.values())
    if quant != "f32":
        w = quantize_weights(cfg, w, quant, embed)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_model(out, cfg, w, extra={"tokenizer": blob})
    kinds = sorted({v.kind if isinstance(v, Quantized) else "f32" for v in w.values()})
    print(f"{repo} -> {out}: {params / 1e6:.1f}M parameters ({', '.join(kinds)}), "
          f"{out.stat().st_size / 1e6:.0f} MB")


def corpus(seed: int = 11) -> list[str]:
    """Hand-picked hard cases plus random mixtures of scripts, digits and whitespace."""
    fixed = [
        "Hello, world!", "I'm here; you're there. We'll see, they've gone, she'd go, it's",
        "I'M LOUD 'S 'T", "  two spaces", "trailing space ", "tabs\tand\nnewlines\n\n\nend",
        "\n", " ", "   ", "", "123456789", "3.14159 and 1,000,000 and -42", "x=1+2*3",
        "def f(x):\n    return x ** 2  # square\n", "naïve café résumé", "Straße",
        "Ünïcödé", "مرحبا بالعالم", "اردو زبان میں ایک جملہ", "你好，世界！", "日本語のテキスト",
        "한국어 문장", "Привет, мир", "emoji 😀👍🏽 and 👨‍👩‍👧 family", "١٢٣ ٤٥٦", "Ⅻ ½ ²",
        "non\u00a0breaking\u3000space", "zero\u200bwidth", "<|im_start|>user\nhi<|im_end|>",
        "a<|endoftext|>b", "<|im_end|><|im_end|>", "<not special>", "<|im_start", "'''",
        "https://example.com/path?q=1&r=2", "C:\\Users\\name\\file.txt", "e-mail@host.org",
        "    indented\n\tmixed \t whitespace  \n  ", "Mr.Smith—em dash…ellipsis", "a" * 50,
        "ab" * 40, "\r\nwindows\r\n", "!!!???...", "'s's's", "it''s", "x'll'd've",
    ]
    rng = np.random.default_rng(seed)
    pools = ["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789",
             " ", "  \t\n", ".,;:!?'\"()[]{}<>-_=+*/\\|@#$%^&~`", "éèàüöñçßøåÉ",
             "اردوعربی", "中文字符漢字", "😀🎉🚀👍🏽", "\u00a0\u2003\u3000", "'s 're 'll "]
    out = list(fixed)
    for _ in range(300):
        s = ""
        for _ in range(rng.integers(1, 12)):
            pool = pools[rng.integers(len(pools))]
            if pool == "'s 're 'll ":
                s += pool.split()[rng.integers(3)]
                continue
            s += "".join(pool[rng.integers(len(pool))] for _ in range(rng.integers(1, 8)))
        out.append(s)
    return out


CHATS = [
    [{"role": "user", "content": "What is 2+2?"}],
    [{"role": "system", "content": "You answer in one word."},
     {"role": "user", "content": "Capital of France?"}],
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
     {"role": "user", "content": "Tell me a joke about cats 🐱"}],
]


def tokenizer_fixture(out: Path, repo: str, revision: str | None) -> None:
    """A tiny random model carrying the real tokenizer, plus what Hugging Face makes of a
    test corpus, so the C++ tokenizer is checked in CI without downloading the weights."""
    import jinja2
    from tokenizers import Tokenizer as HFTokenizer

    src = download(repo, revision, weights=False)
    hf_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    tok = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
    hf_tok = HFTokenizer.from_file(str(src / "tokenizer.json"))
    blob = tokenizer_blob(tok, tok_cfg, hf_cfg)
    cfg = Config(dim=16, hidden_dim=32, n_layers=1, n_heads=2, n_kv_heads=1,
                 vocab_size=hf_cfg["vocab_size"], max_seq_len=256, tied_embeddings=1)
    out.mkdir(parents=True, exist_ok=True)
    write_model(out / "smol_tok.tw", cfg, random_weights(cfg, 3), extra={"tokenizer": blob})

    texts = corpus()
    template = jinja2.Environment().from_string(tok_cfg["chat_template"])
    data = bytearray(b"TWTX") + struct.pack("<I", len(texts))
    for t in texts:
        b = t.encode()
        ids = hf_tok.encode(t, add_special_tokens=False).ids
        data += struct.pack("<I", len(b)) + b + struct.pack(f"<I{len(ids)}I", len(ids), *ids)
    data += struct.pack("<I", len(CHATS))
    for chat in CHATS:
        rendered = template.render(messages=chat, add_generation_prompt=True)
        ids = hf_tok.encode(rendered, add_special_tokens=False).ids
        data += struct.pack("<I", len(chat))
        for m in chat:
            for s in (m["role"], m["content"]):
                b = s.encode()
                data += struct.pack("<I", len(b)) + b
        data += struct.pack(f"<I{len(ids)}I", len(ids), *ids)
    (out / "smol_tok.expected.bin").write_bytes(bytes(data))
    print(f"smol_tok: {len(texts)} texts, {len(CHATS)} chats, vocab {cfg.vocab_size}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="download a model and write a .tw file")
    ex.add_argument("repo")
    ex.add_argument("out", type=Path)
    ex.add_argument("--revision")
    ex.add_argument("--quant", choices=["f32", "q8_0", "q4_0"], default="f32",
                    help="format of the layers' weight matrices")
    ex.add_argument("--embed", choices=["f32", "q8_0", "q4_0"],
                    help="format of the embeddings (default: same as --quant)")
    fx = sub.add_parser("tokenizer-fixture", help="real tokenizer + tiny weights for tests")
    fx.add_argument("out", type=Path)
    fx.add_argument("--repo", default=DEFAULT_REPO)
    fx.add_argument("--revision")
    args = ap.parse_args()
    try:
        if args.cmd == "export":
            export(args.repo, args.out, args.revision, args.quant, args.embed)
        else:
            tokenizer_fixture(args.out, args.repo, args.revision)
    except Unsupported as e:
        sys.exit(f"tokenwise can't run this model yet: {e}")


if __name__ == "__main__":
    main()
