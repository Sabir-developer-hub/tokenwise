# tokenwise

[![CI](https://github.com/Sabir-developer-hub/tokenwise/actions/workflows/ci.yml/badge.svg)](https://github.com/Sabir-developer-hub/tokenwise/actions/workflows/ci.yml)

An LLM inference engine in C++, from scratch: no ML libraries, just the model file, the math and the tokens. It runs Llama-architecture models from Hugging Face on the CPU, and every step is checked against a reference implementation.

```
$ tokenwise generate models/smollm2-135m.tw --chat --prompt "What is the capital of France? Answer in one sentence."
The capital of France is Paris.
```

**Status:** milestone 2 of 6 (see the [roadmap](#roadmap)). It runs [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) with its own tokenizer and chat format. It is still slow (plain single-threaded loops); speed is the next milestone.

## Why

Most people who use LLMs never see what happens between the prompt and the next token. Writing the engine yourself shows where the time and memory go: the matrix-vector products that dominate decoding, the KV cache that turns generation from quadratic into linear, and the precision you can trade for speed. Those are the things that matter when serving models cheaply.

## How it is checked

Three layers, each against an independent implementation:

1. **The math**, against a NumPy reference on small random models (below).
2. **The tokenizer**, against Hugging Face `tokenizers`.
3. **The whole model**, against the original in Hugging Face `transformers` ([results](#against-hugging-face-transformers)).

### The math

`python/reference.py` is a short NumPy implementation of the same architecture, following Hugging Face's Llama conventions: rotate-half RoPE, grouped-query attention and SwiGLU. It writes small models with random weights, plus the logits it expects at every position and the tokens greedy decoding should pick. The C++ engine must reproduce them:

```
forward pass against the NumPy reference
  tiny: 12 positions, max |logit difference| = 2.38e-06
  tied: 12 positions, max |logit difference| = 2.03e-06
2043 checks, 0 failed
```

### The tokenizer

`tokenwise` has its own byte-level BPE in C++ (`src/tokenizer.cpp`), with no regex library: a hand-written scanner for the GPT-2 split pattern, plus Unicode letter, number and whitespace tables generated from the Unicode database. The test corpus has 346 texts: hand-picked hard cases (contractions, runs of whitespace, digits, code, Urdu, Arabic, Chinese, emoji families joined by zero-width joiners, text that looks like control tokens) and 300 random mixtures of all of these.

```
tokenizer against Hugging Face
  346 of 346 texts tokenized exactly like Hugging Face (8005 tokens); 346 round-trip
  3 of 3 chat prompts match the model's chat template
```

Chat prompts are compared with the model's own Jinja chat template, rendered and tokenized by Hugging Face. Message text never becomes a control token: a user who types `<|im_end|>` gets the characters, not the token. CI runs these tests on every push, using only the 2 MB tokenizer files rather than the weights.

### Engine coverage

The two test models cover grouped-query attention (8 query heads sharing 2 key/value heads), plain multi-head attention, tied and separate output embeddings, and two RoPE bases. CI builds and runs the tests with GCC and Clang on Linux and MSVC on Windows.

### Against Hugging Face transformers

`python/check_hf.py` runs the original SmolLM2-135M-Instruct in `transformers` (float32) and tokenwise on the same prompts: four chat prompts and two plain-text prompts. It compares the logits at every prompt position and the greedy continuation, up to 32 tokens.

| | result |
|---|---|
| top token agrees | 169 of 169 positions |
| greedy generation identical | 163 of 163 tokens |
| largest logit difference | 2.3e-4 (float rounding over 30 layers) |

Full table and the generated text: [`evals/hf_check.md`](evals/hf_check.md).

## What's inside

| file | what it does |
|---|---|
| `src/model.*` | Loads the `.tw` file: header, model shape, a table of named tensors, 64-byte-aligned data. Checks every shape before use. |
| `src/ops.*` | RMSNorm, rotary embeddings, softmax, SwiGLU, matrix-vector product |
| `src/transformer.*` | One decoding step, with a KV cache, so each new token attends to the cached keys and values instead of recomputing them |
| `src/tokenizer.*` | Byte-level BPE: special tokens, digit splitting, the GPT-2 pattern, merges by rank; chat prompts; streaming decode that never splits a UTF-8 character |
| `src/sampler.*` | Greedy, or temperature plus nucleus (top-p) sampling with a seeded generator, so runs repeat exactly |
| `src/main.cpp` | `info`, `generate`, `chat`, `tokenize`, and `logits` (for comparisons) |
| `python/reference.py` | The NumPy reference and the `.tw` writer |
| `python/export_hf.py` | Hugging Face model to `.tw`: reads safetensors directly (bf16 too), converts the tokenizer, refuses architectures it can't run yet |
| `python/check_hf.py` | Compares logits and greedy output with `transformers` |

## Build and run

```bash
# Linux / macOS
cmake -S . -B build -G Ninja && cmake --build build
# Windows (Visual Studio Build Tools)
build.bat

pip install -r python/requirements.txt
python python/reference.py fixture tests/fixtures          # tiny random models
python python/export_hf.py tokenizer-fixture tests/fixtures # SmolLM2's tokenizer + expected ids
ctest --test-dir build --output-on-failure

# a real model (downloads 270 MB, writes a 540 MB float32 file)
python python/export_hf.py export HuggingFaceTB/SmolLM2-135M-Instruct models/smollm2-135m.tw
./build/tokenwise chat models/smollm2-135m.tw
./build/tokenwise generate models/smollm2-135m.tw --prompt "The three primary colors are" --steps 40
./build/tokenwise generate models/smollm2-135m.tw --chat --prompt "Write a haiku about the sea." --temp 0.7 --top-p 0.9
```

In `chat`, the KV cache keeps the conversation, so each turn only processes the new message. The exporter takes other Llama-family models too. It refuses the ones tokenwise can't run yet (biases in attention, RoPE scaling, a different head size, other tokenizer types) and says why.

## Roadmap

- [x] **M1 Core engine**: model file and loader, Llama forward pass (RMSNorm, RoPE, grouped-query attention, KV cache, SwiGLU), sampling, checked against a NumPy reference
- [x] **M2 Real model**: export a Hugging Face model (SmolLM2), its byte-level BPE tokenizer in C++, chat; tokens and logits match the original
- [ ] **M3 Speed**: threads, AVX2/AVX-512 matrix-vector kernels, memory-mapped weights; tokens per second before and after
- [ ] **M4 Quantization**: 8-bit and 4-bit weights; speed and memory against the quality lost (perplexity)
- [ ] **M5 Serving**: an OpenAI-compatible HTTP server with streaming, so [routewise](https://github.com/Sabir-developer-hub/routewise) can route to it
- [ ] **M6 Benchmarks**: comparison with a reference runtime, and a write-up

MIT licensed.
