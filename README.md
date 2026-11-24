# Normandy

An LLM inference engine in Rust: GGUF models, CUDA kernels compiled at runtime (NVRTC + driver API, loaded with
`dlopen`), an AVX2 CPU path, and an OpenAI / llama-server compatible HTTP server. No crates, no PyTorch, no CUDA
toolkit at build time.

First target: **Rocky 1.5 Max** (Qwen3.5 27B architecture `qwen35`: Gated DeltaNet + gated attention, MTP head,
IQ1–IQ4 / K-quants, Qwen3-VL vision projector).

## Build

```sh
cargo build --release          # std only
scripts/dist.sh                # binary + libnvrtc into dist/
```

At runtime the CUDA backend needs `libcuda.so.1` (driver) and `libnvrtc.so.12` + `libnvrtc-builtins.so.12.*`
(next to the binary, in `runtime/cuda/` or on `LD_LIBRARY_PATH`). Kernels are compiled once per GPU architecture and
cached in `~/.cache/normandy` (`NORMANDY_CACHE`).

## Use

```sh
normandy serve -m model.gguf [--mmproj mmproj.gguf] [-c CTX] [--port 8080] [--alias NAME] [--cpu] [--no-spec]
normandy check model.gguf      # can Normandy run this model? (exit code 0)
normandy run model.gguf "prompt" [max_tokens] [--gpu] [--think]
```

Endpoints: `GET /health /props /v1/models`, `POST /v1/chat/completions` (streaming, tools, `reasoning_content`,
images as data URLs, `chat_template_kwargs.enable_thinking` / `reasoning_effort`), `/v1/completions`, `/completion`,
`/apply-template`, `/tokenize`, `/detokenize`.

## What is in it

- GGUF reader (mmap), all used quant types bit-exact against ggml, tokenizer identical to llama.cpp.
- GPU: weights split over all GPUs by memory bandwidth; int8 tensor-core GEMM for prompts, multi-row dp4a matvecs
  for 1–4 tokens, split-K flash decoding, tensor-core flash attention for prompts, q8 (default) or f16 KV cache;
  the context shrinks (and layers move) automatically to fit the VRAM.
- MTP speculative decoding: chains of up to 3 drafts from the model's own MTP head, verified in one pass, exact
  (a draft is only accepted when it equals the model's own sample).
- Prompt cache: recurrent-state checkpoints at the start of the last turn and at the end of the prompt; a host-RAM
  cache keeps conversations that other requests pushed out of the GPU (`NORMANDY_CACHE_RAM_MB`, default 8192).
- Vision: Qwen3-VL ViT on the GPU (BF16 tensor-core GEMMs, tensor-core attention, 2D RoPE), PNG/JPEG decoding,
  Pillow-compatible resizing, interleaved M-RoPE positions for image tokens.
- Chat: the Qwen3.5 template re-implemented, XML tool calls parsed into OpenAI `tool_calls`.

## Numbers (RTX 3060 12 GB + RTX 3060 Ti 8 GB, Rocky 1.5 Max, q8 KV cache)

| | llama.cpp (Prism) | Normandy |
|---|---|---|
| generation, ctx 163840, short prompt | 21.7 tok/s | 38.4 tok/s |
| generation, ctx 163840, 4.6k prompt | 26.8 tok/s | 43.6 tok/s |
| generation, ctx 163840, 34k prompt | 23.0 tok/s | 31.4 tok/s |
| prompt 4.6k tokens, ctx 163840 | 429 tok/s | 494 tok/s |
| prompt 34k tokens, ctx 163840 | 382 tok/s | 369 tok/s |
| generation, ctx 16384, short / 4.6k prompt | 36.7 / 44.6 tok/s | 42.3 / 48.8 tok/s |
| prompt 4.6k tokens, ctx 16384 | 571 tok/s | 508 tok/s |
| image 640x488 (320-token prompt) | 1463 ms | 1002 ms |

Both with MTP speculative decoding, greedy, same requests. Open work: prompt GEMM throughput, long-context
prompt attention, decoding of models without an MTP head, CPU speed.

## Environment switches

`NORMANDY_KV=f16`, `NORMANDY_DRAFT` (max drafts, 3), `NORMANDY_PMIN` (draft confidence, 0.65),
`NORMANDY_DRAFT_VOCAB` (draft LM-head rows, 98304; 0 = all), `NORMANDY_IMAGE_MAX_TOKENS` (4096),
`NORMANDY_SPLIT` (force the layer split), `NORMANDY_PROFILE=1` (+ `NORMANDY_GPU_PROFILE=1` per kernel),
`NORMANDY_THREADS`, `NORMANDY_NO_SPEC`, `NORMANDY_FASTMATH=1` (fast-math kernels: ~2% faster prompts, less precise).
