# tokenwise

[![CI](https://github.com/Sabir-developer-hub/tokenwise/actions/workflows/ci.yml/badge.svg)](https://github.com/Sabir-developer-hub/tokenwise/actions/workflows/ci.yml)

An LLM inference engine in C++, from scratch: no ML libraries, just the model file, the math and the tokens. It runs Llama-architecture models on the CPU, and every step is checked against a reference implementation.

**Status:** milestone 1 of 6 (see the [roadmap](#roadmap)).

## Why

Most people who use LLMs never see what happens between the prompt and the next token. Writing the engine yourself shows where the time and memory go: the matrix-vector products that dominate decoding, the KV cache that turns generation from quadratic into linear, and the precision you can trade for speed. Those are the things that matter when serving models cheaply.

## How it is checked

`python/reference.py` is a short NumPy implementation of the same architecture, following Hugging Face's Llama conventions: rotate-half RoPE, grouped-query attention and SwiGLU. It writes small models with random weights, plus the logits it expects at every position and the tokens greedy decoding should pick. The C++ engine must reproduce them:

```
forward pass against the NumPy reference
  tiny: 12 positions, max |logit difference| = 2.38e-06
  tied: 12 positions, max |logit difference| = 2.03e-06
2043 checks, 0 failed
```

The two test models cover grouped-query attention (8 query heads sharing 2 key/value heads), plain multi-head attention, tied and separate output embeddings, and two RoPE bases. CI builds and runs the tests with GCC and Clang on Linux and MSVC on Windows.

## What's inside

| file | what it does |
|---|---|
| `src/model.*` | Loads the `.tw` file: header, model shape, a table of named tensors, 64-byte-aligned data. Checks every shape before use. |
| `src/ops.*` | RMSNorm, rotary embeddings, softmax, SwiGLU, matrix-vector product |
| `src/transformer.*` | One decoding step, with a KV cache, so each new token attends to the cached keys and values instead of recomputing them |
| `src/sampler.*` | Greedy, or temperature plus nucleus (top-p) sampling with a seeded generator, so runs repeat exactly |
| `src/main.cpp` | `tokenwise info` and `tokenwise generate` |
| `python/reference.py` | The NumPy reference and the `.tw` writer |

## Build and run

```bash
# Linux / macOS
cmake -S . -B build -G Ninja && cmake --build build
# Windows (Visual Studio Build Tools)
build.bat

pip install numpy
python python/reference.py fixture tests/fixtures     # tiny test models
ctest --test-dir build --output-on-failure

./build/tokenwise info tests/fixtures/tiny.tw
./build/tokenwise generate tests/fixtures/tiny.tw --tokens 5,17,99,3 --steps 10 --temp 0.9 --top-p 0.9
```

Until the tokenizer lands in milestone 2, prompts and outputs are token ids.

## Roadmap

- [x] **M1 Core engine**: model file and loader, Llama forward pass (RMSNorm, RoPE, grouped-query attention, KV cache, SwiGLU), sampling, checked against a NumPy reference
- [ ] **M2 Real model**: export a Hugging Face model (SmolLM2), its byte-level BPE tokenizer in C++, chat; tokens and logits match the original
- [ ] **M3 Speed**: threads, AVX2/AVX-512 matrix-vector kernels, memory-mapped weights; tokens per second before and after
- [ ] **M4 Quantization**: 8-bit and 4-bit weights; speed and memory against the quality lost (perplexity)
- [ ] **M5 Serving**: an OpenAI-compatible HTTP server with streaming, so [routewise](https://github.com/Sabir-developer-hub/routewise) can route to it
- [ ] **M6 Benchmarks**: comparison with a reference runtime, and a write-up

MIT licensed.
