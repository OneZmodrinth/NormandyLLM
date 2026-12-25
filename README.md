# **NORMANDY**

### An open-source, AI-built LLM inference engine, written to be fast.

Normandy runs GGUF language models on NVIDIA GPUs and x86 CPUs. It is written in Rust with **zero crates** (std only),
compiles its CUDA kernels **at runtime** (NVRTC + the driver API, loaded with `dlopen`, so no CUDA toolkit is needed to
build it), and serves an **OpenAI / llama-server compatible HTTP API**. The code base was originally written by Claude Opus
and further extended by Gemini 4 Neon, directed and tested on real hardware by the repository owner; other models may extend
it in the future.

On its first target model it decodes **1.3–1.8x faster than llama.cpp** on the same machine (numbers below).

---

## Highlights

- **No dependencies.** `cargo build --release` needs nothing but a Rust toolchain. At runtime the GPU path needs the
  NVIDIA driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so.12`), which `scripts/dist.sh` ships next to the binary.
- **Bit-exact formats.** GGUF reader (mmap, split files, several copies on several disks), every quant type it uses
  verified bit-exact against ggml, tokenizers identical to llama.cpp (checked on large corpora).
- **Fast GPU kernels.** Multi-row dp4a matvecs for 1–4 tokens, int8 tensor-core GEMM for prompts, split-K flash
  decoding, tensor-core flash attention for prompts, q8 or f16 KV cache, weights split over several GPUs by memory
  bandwidth, a keep-alive kernel that stops the driver from down-clocking between layers.
- **Speculative decoding** with the model's own MTP head: chains of up to 3 drafts verified in one pass, exact (a draft
  is only kept when it equals what the model would have sampled).
- **Mixture of experts beyond VRAM.** Experts that do not fit on the GPUs run on the CPU (AVX2) from host memory; for
  models far larger than RAM a tiered **expert store** (RAM LRU over `O_DIRECT` reads, every disk copy of a shard used
  in parallel, router-based prefetch one layer ahead, routing profiles for pruning) streams them from NVMe.
- **Long context.** Recurrent-state checkpoints (including post-`</think>` decode checkpoints) and a host-RAM prompt
  cache (with LRU image caching and Qwen4 MTP state persistence). Qwen4's sparse attention (QSA: each token reads its
  top 512 blocks of 4 cells, chosen by an indexer) with a KV cache that continues in host memory beyond what fits on the
  GPUs, so a 1M-token context works on consumer cards.
- **Vision.** Qwen3-VL / Qwen4 ViT on the GPU (BF16 tensor-core GEMMs, tensor-core attention, 2D RoPE), PNG/JPEG decoding,
  Pillow-compatible resizing.
- **Chat formats** re-implemented in Rust (Qwen3.5, Qwen4 with its effort levels, DeepSeek-V4.1 with DSML tool calls); tool calls come back as OpenAI
  `tool_calls`, thinking as `reasoning_content`.
- **Runtime LoRA** adapters from GGUF (`--lora` / `NORMANDY_LORA`), e.g. an abliteration edit applied in f32 on top of
  a low-bit quant instead of being rounded away.

## Models

| Architecture | Status | Notes |
|---|---|---|
| `qwen35` (Qwen3.5 dense architecture; tested with Qwen3.8 27B) | **production** | Gated DeltaNet + gated attention, MTP, IQ1–IQ4 / K-quants, vision |
| `qwen35moe` (tested with Qwen3.6 35B-A3B) | **production** | GPU routing + sorted expert matvecs, CPU experts in host RAM |
| `qwen4exp` (Qwen4 35B-A3B) | **production** | hybrid DeltaNet + QSA sparse attention, low-rank hyper-connections, hashed per-layer n-gram embeddings; validated layer by layer against llama.cpp b13000; MTP drafts from the separate `mtp-*.gguf`, vision, 1M context |
| `deepseek41` (DeepSeek-V4.1 Flash, 284B MoE) | untested, likely not working | CPU reference written op by op against the llama.cpp branch; GPU path for dense / attention / indexer; experts from the NVMe expert store – never run end to end on a complete model |

`normandy check model.gguf` tells whether a file can run (exit code 0).

## Numbers

RTX 3060 12 GB + RTX 3060 Ti 8 GB, Qwen3.8 27B (`qwen35`), q8 KV cache, MTP speculative decoding in both, greedy,
identical requests:

| | llama.cpp | Normandy |
|---|---|---|
| generation, ctx 163840, short prompt | 21.7 tok/s | **38.4 tok/s** |
| generation, ctx 163840, 4.6k prompt | 26.8 tok/s | **43.6 tok/s** |
| generation, ctx 163840, 34k prompt | 23.0 tok/s | **31.4 tok/s** |
| prompt 4.6k tokens, ctx 163840 | 429 tok/s | **494 tok/s** |
| prompt 34k tokens, ctx 163840 | **382 tok/s** | 369 tok/s |
| generation, ctx 16384, short / 4.6k prompt | 36.7 / 44.6 tok/s | **42.3 / 48.8 tok/s** |
| prompt 4.6k tokens, ctx 16384 | **571 tok/s** | 508 tok/s |
| image 640x488 (320-token prompt) | 1463 ms | **1002 ms** |

Qwen4 35B-A3B (`qwen4exp`, Q4_K_M) on the same two cards, **1M-token context** configured, vision + MTP, 25 of 40 expert
layers on the GPUs (the rest on the CPU), KV cache beyond the first ~57k tokens in host memory:

| | Normandy |
|---|---|
| generation, short prompts | **56–58 tok/s** |
| prompt 35k tokens / generation after it | **221 tok/s** / **58 tok/s** |
| prompt 142k tokens / generation after it | **198 tok/s** (12 min) / **37 tok/s** |

## Build

```sh
cargo build --release          # std only, no crates
scripts/dist.sh                # binary + libnvrtc into dist/
```

Kernels are compiled once per GPU architecture and cached in `~/.cache/normandy` (`NORMANDY_CACHE`). Without a GPU
(or with `--cpu`) everything runs on the AVX2 CPU path.

## Use

```sh
normandy serve -m model.gguf [--mmproj mmproj.gguf] [-c CTX] [--port 8080] [--alias NAME]
               [--cpu] [--devices 0,1] [--experts-ram] [--no-spec]
normandy run   model.gguf "prompt" [max_tokens] [--gpu] [--think]
normandy check model.gguf                  # supported? (exit code)
normandy info  model.gguf                  # metadata and tensors
normandy tokenize model.gguf in.txt out.bin
normandy ds41  model.gguf "prompt" [n] [--gpu] [--lora adapter.gguf]   # DeepSeek-V4.1 reference / GPU path
```

### HTTP API

`GET /health /props /v1/models` · `POST /v1/chat/completions` (streaming, tools, `reasoning_content`, images as data
URLs, `chat_template_kwargs.enable_thinking`, `reasoning_effort`) · `/v1/completions` · `/completion` ·
`/apply-template` · `/tokenize` · `/detokenize`. Any OpenAI client works against it.

## How it is built

```
src/
  main.rs             CLI: serve, run, check, benchmarks and verification commands
  server.rs           HTTP/1.1 server (std::net), OpenAI + llama-server endpoints, SSE streaming
  engine.rs           request scheduling, prompt cache, sampling, speculative decoding loop
  chat.rs             chat templates and tool-call parsing (Qwen3.5, Qwen4, DeepSeek-V4.1 / DSML)
  tokenizer.rs        BPE tokenizer with the llama.cpp pre-tokenizers it needs
  gguf.rs             GGUF reader: mmap, split files, replicas on several disks
  quant/              block formats, dequantization, lookup tables
  linalg.rs           reference (exact f32) matmul used for verification
  cpu.rs              AVX2 integer matvecs, Q8 activations
  pool.rs             persistent worker thread pool
  cuda/               driver + NVRTC FFI, device memory, kernels.cu (all GPU kernels)
  dio.rs              O_DIRECT reads + disk benchmark
  experts.rs          tiered MoE expert store (RAM LRU, multi-disk readers, prefetch, routing profiles)
  image.rs            PNG / JPEG decoding, resizing
  models/
    qwen35.rs         Qwen3.5 CPU model
    qwen35_gpu.rs     Qwen3.5 (dense + MoE) GPU model, MTP drafts, multi-GPU split
    qwen4.rs          Qwen4 CPU reference
    qwen4_gpu.rs      Qwen4 on the GPU engine: hyper-connections, QSA, PLE, hybrid KV cache, MTP
    vision.rs         Qwen3-VL vision encoder
    deepseek41.rs     DeepSeek-V4.1 CPU reference
    deepseek41_gpu.rs DeepSeek-V4.1 GPU model
tools/                table generator, llama.cpp reference helpers
```

### Correctness first

Every model is first written as a plain CPU reference and compared **op by op** with a reference implementation
(llama.cpp's `eval-callback`) before anything is optimized. `NORMANDY_DUMP=<pos>` prints every intermediate vector of
one position, `NORMANDY_F32_ACT=1` switches the CPU path to exact f32 activations to measure the 8-bit activation noise
floor, and `verify` / `verify-gpu` / `gputest` compare every kernel with exact dequantization.

## Environment

| Variable | Effect |
|---|---|
| `NORMANDY_KV=f16` | f16 instead of q8 KV cache |
| `NORMANDY_DRAFT`, `NORMANDY_PMIN`, `NORMANDY_DRAFT_VOCAB`, `NORMANDY_NO_SPEC` | speculative decoding: drafts (3), confidence (0.65), draft LM-head rows (98304), off |
| `NORMANDY_DEVICES=0,1`, `NORMANDY_SPLIT` | GPUs to use, forced layer split |
| `NORMANDY_MOE_CPU`, `NORMANDY_MOE_MIN_CTX` | experts in host RAM, minimum context kept when placing experts |
| `NORMANDY_EXPERT_STORE`, `NORMANDY_EXPERT_RAM_GB`, `NORMANDY_DATA_DIRS`, `NORMANDY_DISK_READERS` | NVMe expert store: on/off, RAM tier, extra shard copies, reader threads per disk |
| `NORMANDY_LORA`, `NORMANDY_LORA_SCALE` | LoRA adapter GGUF and its scale |
| `NORMANDY_CTX` | context to allocate (DeepSeek path, default 1M) |
| `NORMANDY_MTP`, `NORMANDY_NO_MTP` | Qwen4: MTP GGUF to use (default: `mtp-*.gguf` next to the model), none |
| `NORMANDY_HC_Q6K=1` | Qwen4: hyper-connection weights requantized to Q6_K (faster prompts, slightly less exact) |
| `NORMANDY_Q4_KV_VRAM` | Qwen4: at most this many KV cache rows on the GPUs (the rest in host memory) |
| `NORMANDY_Q4_STAGE` | Qwen4 prompts with KV rows in host memory: host cells fetched once per token group into a device buffer of this many rows (16384; 0 = read host memory directly) – results are bit-identical |
| `NORMANDY_Q4_SEG` | Qwen4: rows per host-memory KV segment (65536) |
| `NORMANDY_Q4_POOL_F16=1`, `NORMANDY_Q4_POOL_I8=1` | Qwen4 indexer keys: keep f16 above 128k context / force int8 (int8 vs f16 on text: perplexity equal, top-1 98 %, KL 0.005) |
| `NORMANDY_MOE_OLD=1` | the previous CPU path for MoE experts in host memory (the default one decodes ~20 % faster, identical output) |
| `NORMANDY_CACHE`, `NORMANDY_CACHE_RAM_MB` | kernel cache dir, host-RAM prompt cache (8192 MB) |
| `NORMANDY_PROMPT_CACHE_DIR`, `NORMANDY_PROMPT_CACHE_MB` | prompt cache across restarts: `POST /cache/save` writes the current conversation + the RAM cache (Rocky: up to 2048 MB) to a file there, the next start with the same model and settings loads it (and deletes the file) – a 5.7k-token conversation continues in 4.5 s instead of 42 s |
| `NORMANDY_IMAGE_MAX_TOKENS` | image token budget (4096) |
| `NORMANDY_THREADS` | CPU threads |
| `NORMANDY_PROFILE=1`, `NORMANDY_GPU_PROFILE=1`, `NORMANDY_TIMING=1` | timing per stage / per kernel |
| `NORMANDY_DUMP=<pos>`, `NORMANDY_F32_ACT=1` | reference comparison (see above) |
| `NORMANDY_FASTMATH=1` | fast-math kernels (~2% faster prompts, less precise) |

## Status

In daily use behind a self-hosted assistant stack on two consumer GPUs. Open work: prompt GEMM throughput, long-context prompt attention, faster decoding for models without an MTP head, MoE expert pruning
and requantization for models far larger than RAM.

## License

[MIT](LICENSE): use it, change it, fork it, ship it – keep the copyright notice.
