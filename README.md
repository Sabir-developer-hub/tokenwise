# tokenwise

[![CI](https://github.com/Sabir-developer-hub/tokenwise/actions/workflows/ci.yml/badge.svg)](https://github.com/Sabir-developer-hub/tokenwise/actions/workflows/ci.yml)

An LLM inference engine in C++, from scratch: no ML libraries, just the model file, the math and the tokens. It runs Llama-architecture models from Hugging Face on the CPU, and every step is checked against a reference implementation.

```
$ tokenwise generate models/smollm2-135m.tw --chat --prompt "What is the capital of France? Answer in one sentence."
The capital of France is Paris.
```

**Status:** milestone 5 of 6 (see the [roadmap](#roadmap)). It runs [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) with its own tokenizer and chat format, and matches Hugging Face token for token. On a 15 W laptop CPU it is **9.8x faster at generating and 40x faster at reading prompts** than the first working version. 8-bit weights make the model **3.5x smaller at +0.6% perplexity**. It serves an **OpenAI-compatible API** that the official `openai` client and [routewise](https://github.com/Sabir-developer-hub/routewise) talk to unchanged.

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

## Speed

Generating a token reads every weight once, so it is limited by memory bandwidth. Reading a prompt can reuse each weight for many tokens, so it is limited by arithmetic. They respond to different optimisations, so they are measured separately ([`BENCHMARKS.md`](BENCHMARKS.md), median of 3 runs, i7-1165G7 laptop):

| configuration (each row adds one change) | prompt tok/s | generation tok/s |
|---|---|---|
| milestone 2: plain loops, 1 thread | 2.3 | 2.2 |
| portable C++ kernel with 8 independent sums | 6.7 | 6.9 |
| + AVX2/FMA kernel | 10.3 | 10.6 |
| + batched prompt with 2x4 register tiles | 51.9 | 10.6 |
| + 4 threads | 76.6 | 18.5 |
| + 8 threads | **93.5 (40x)** | **21.5 (9.8x)** |

- **SIMD kernels** (`src/kernels*.cpp`): AVX2 + FMA dot products with four accumulators, compiled in their own file and chosen at startup only if the CPU and OS support them. Otherwise a portable kernel runs, which the compiler can vectorise. `TOKENWISE_KERNEL=scalar` forces it. Both kernels pass the reference tests.
- **Batched prompts** (`Transformer::forward_batch`): a prompt goes through each layer 64 positions at a time. A 2-row x 4-token tile kernel keeps 8 sums in registers, so each loaded value is used several times. This is the 5x jump in prompt speed with no change in generation speed.
- **Threads** (`src/threads.*`): a fixed pool splits each matrix's rows across cores, and attention's (position, head) pairs across them too. Workers spin briefly before sleeping, because a token makes about 240 parallel calls. Each row is always computed the same way by one thread, so results are **bit-identical at any thread count**, which the tests check.
- **Memory-mapped weights**: opening the 540 MB model takes about 1 ms instead of 1.2 s. The OS pages weights in on first use and shares them between processes.

Batched and token-by-token processing agree to within 2e-6, and after all of this the engine still matches Hugging Face on every token (169/169, 163/163). The CPU ran at about 1.7 GHz under load (power-limited), so absolute speeds are modest. The ratios are what this table is for.

## Quantization

Weights can be stored in 8 or 4 bits (`--quant q8_0|q4_0` when exporting), in blocks of 32 values with one scale each. Activations are rounded to int8 at the same moment, so each block's dot product is an exact integer sum. With AVX2 that is 32 multiply-adds in three instructions (`maddubs`, `madd`, convert). The NumPy reference applies the same rounding, so the quantized test models are checked to within 2e-6 too. Results ([`evals/quantization.md`](evals/quantization.md); perplexity on 8,176 WikiText-2 test tokens, lower is better):

| weights | file | perplexity | generation tok/s, 8 threads | 1 thread | same tokens as float32 |
|---|---|---|---|---|---|
| float32 | 539 MB | 27.56 | 20.8 | 10.3 | 384/384 |
| q8_0 | 153 MB (28%) | 27.73 (+0.6%) | **28.7 (1.38x)** | 11.9 | 272/384 |
| q4_0 layers, q8_0 embeddings | 99 MB (18%) | 34.54 (+25%) | 24.0 (1.16x) | 9.8 | 38/384 |
| q4_0 | 85 MB (16%) | 39.35 (+43%) | 26.0 (1.25x) | 9.2 | 31/384 |

What this shows:

- **8-bit is nearly free**: 3.5x smaller and 1.4x faster for a 0.6% rise in perplexity. Its greedy output follows float32 for 272 of 384 tokens. That is a strict test: the first near-tie that flips changes everything after it.
- **4-bit is too lossy for a model this small** (+25 to +43%). Keeping the embeddings, which double as the output layer, at 8 bits recovers about 40% of that loss for 14 MB.
- **Speed depends on what limits the CPU.** With 8 threads, memory traffic matters and smaller weights help. On one thread this 1.7 GHz core is limited by arithmetic, and the formats are about even, because 4-bit values cost extra work to unpack. Larger models, which stream more weights per token, are where quantization buys the most speed.
- **Two first attempts that didn't work, measured and replaced.** Expanding quantized weights to float before multiplying made 8-bit and 4-bit *slower* than float32: 4x the arithmetic for each weight. Integer dot products fixed generation speed, but rounding the activations on one thread, with a rounding call the compiler did not inline, then halved prompt speed. Vectorising that rounding (`_mm256_round_ps`, bit-identical to the portable version, which the tests check) and splitting it across threads fixed it.

## Serving

`tokenwise serve` runs an OpenAI-compatible HTTP API. The server is written from scratch too: its own HTTP/1.1 on plain sockets and its own JSON parser, with no libraries.

```
$ tokenwise serve models/smollm2-135m-q8.tw --name smollm2-135m
tokenwise: serving smollm2-135m (135M parameters, q8_0, context 4096, 8 threads)
listening on http://127.0.0.1:8080/v1
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
for chunk in client.chat.completions.create(model="smollm2-135m", stream=True,
        messages=[{"role": "user", "content": "What is the capital of France?"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

- **Endpoints:** `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`. Responses can stream as server-sent events, and the usage report can be requested with `stream_options`.
- **Parameters:** `temperature`, `top_p`, `seed`, `max_tokens` / `max_completion_tokens` and `stop` (up to 4 strings) work as in OpenAI's API. A stop string never reaches the client, even when it is split across tokens. Options it does not implement (`tools`, `n` > 1, `logprobs`, penalties, JSON mode) are refused with a 400 that says so, rather than silently ignored.
- **The KV cache is kept between requests.** A chat client resends the whole conversation each turn, so only the new part has to be processed. In a two-turn chat with SmolLM2, the second request took 49 of its 64 prompt tokens from the cache. The count is reported as `usage.prompt_tokens_details.cached_tokens`, as OpenAI does.
- **One request runs at a time; a few may queue (`--max-queue`, default 8).** Past that the server answers `503` with `Retry-After` at once, instead of letting clients time out. A client that hangs up mid-stream stops generation. Setting `TOKENWISE_API_KEY` makes `/v1` require that key. The server binds to `127.0.0.1` by default and sends no CORS headers, so web pages cannot call it.

**With routewise.** [`examples/routewise.toml`](examples/routewise.toml) puts the local model behind routewise, with a cloud model (here routewise's offline stand-in) as the fallback. Tested on this laptop:

| situation | answered by | attempts |
|---|---|---|
| a normal request, streamed or not | tokenwise | 1 |
| 3 requests at once, with tokenwise allowing 1 running + 1 waiting | tokenwise, tokenwise, fallback | 1, 1, 2 |
| tokenwise stopped | fallback | 2 |

**How it is tested.** `tests/test_server.cpp` covers the JSON parser, request validation, stop strings and the engine. It checks that greedy output equals a plain generation loop, that answers from the cache match a fresh engine, and that streaming, cancelling and the limits work. `scripts/test_http.py` starts the real server and checks it over HTTP: response shapes, the stream format, keep-alive, malformed requests, API keys, a client that hangs up, and the official `openai` client when it is installed. Both run in CI.

## What's inside

| file | what it does |
|---|---|
| `src/model.*` | Memory-maps the `.tw` file: header, model shape, a table of named tensors, 64-byte-aligned data. Checks every shape before use. |
| `src/ops.*` | RMSNorm, rotary embeddings, softmax, SwiGLU, threaded matrix products |
| `src/kernels*.cpp` | AVX2/FMA and portable kernels, picked at runtime: float32 dot products and 2x4 tiles, int8 x Q8_0/Q4_0 integer dot products and tiles, activation rounding |
| `src/threads.*` | Thread pool with deterministic splits |
| `src/transformer.*` | Batched forward pass with a KV cache, so each new token attends to the cached keys and values instead of recomputing them |
| `src/tokenizer.*` | Byte-level BPE: special tokens, digit splitting, the GPT-2 pattern, merges by rank; chat prompts; streaming decode that never splits a UTF-8 character |
| `src/sampler.*` | Greedy, or temperature plus nucleus (top-p) sampling with a seeded generator, so runs repeat exactly |
| `src/json.*` | Strict JSON parser and serializer (depth limit, surrogate pairs, invalid UTF-8 replaced on output) |
| `src/http.*` | HTTP/1.1 server on Winsock or POSIX sockets: keep-alive, chunked streaming, size limits, timeouts |
| `src/server.*` | The OpenAI API: request validation, the engine with its cross-request KV cache, stop strings, queueing |
| `src/main.cpp` | `info`, `generate`, `chat`, `serve`, `tokenize`, `bench`, `perplexity`, and `logits` (for comparisons) |
| `python/reference.py` | The NumPy reference and the `.tw` writer |
| `python/export_hf.py` | Hugging Face model to `.tw`: reads safetensors directly (bf16 too), converts the tokenizer, refuses architectures it can't run yet |
| `python/check_hf.py` | Compares logits and greedy output with `transformers` |
| `scripts/bench.py` | The speed table above |
| `scripts/quant_eval.py`, `python/get_wikitext.py` | The quantization table: size, perplexity, speed, agreement |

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
./build/tokenwise bench models/smollm2-135m.tw --threads 8

# 8-bit weights (153 MB), and perplexity on WikiText-2
python python/export_hf.py export HuggingFaceTB/SmolLM2-135M-Instruct models/smollm2-135m-q8.tw --quant q8_0
python python/get_wikitext.py
./build/tokenwise perplexity models/smollm2-135m-q8.tw --file evals/data/wikitext2-test.txt --max-tokens 8192

# the OpenAI-compatible server (--host, --port, --name, --max-queue, --ctx)
./build/tokenwise serve models/smollm2-135m-q8.tw --name smollm2-135m
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "smollm2-135m", "messages": [{"role": "user", "content": "Hi!"}]}'
```

In `chat`, the KV cache keeps the conversation, so each turn only processes the new message. The exporter takes other Llama-family models too. It refuses the ones tokenwise can't run yet (biases in attention, RoPE scaling, a different head size, other tokenizer types) and says why.

## Roadmap

- [x] **M1 Core engine**: model file and loader, Llama forward pass (RMSNorm, RoPE, grouped-query attention, KV cache, SwiGLU), sampling, checked against a NumPy reference
- [x] **M2 Real model**: export a Hugging Face model (SmolLM2), its byte-level BPE tokenizer in C++, chat; tokens and logits match the original
- [x] **M3 Speed**: threads, AVX2/FMA kernels, batched prompts, memory-mapped weights; tokens per second before and after
- [x] **M4 Quantization**: 8-bit and 4-bit weights with integer kernels; size, speed and agreement against the quality lost (perplexity)
- [x] **M5 Serving**: an OpenAI-compatible HTTP server with streaming and a cross-request KV cache; [routewise](https://github.com/Sabir-developer-hub/routewise) routes to it and falls back when it is busy or down
- [ ] **M6 Benchmarks**: comparison with a reference runtime, and a write-up

MIT licensed.
