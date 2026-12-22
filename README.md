# LLM Inference Optimization: FP16 vs AWQ (4-bit) on Qwen2.5 with vLLM
 
Benchmarking the effect of 4-bit AWQ quantization on LLM inference speed, memory, scalability and output quality, using vLLM on a free NVIDIA Tesla T4 GPU.
 
**Author:** <your name> | **Loom walkthrough:** <link> | **Full report (PDF):** <link>
 
---
 
## TL;DR
 
| Question | Answer |
|---|---|
| Is AWQ faster? | Yes. About **2x decode speed** at low concurrency (134 vs 68 tok/s at batch 1). The gap narrows to **1.32x** at batch 64. |
| Does it save memory? | Yes. Weight memory drops **63%** (2.97 to 1.09 GiB), and the freed memory becomes **57% more KV cache** (3.17 to 4.98 GiB). |
| Can it deploy bigger models? | Yes. **Qwen2.5-7B fails to load in FP16 on a 15 GB T4 but runs with AWQ** (497 tok/s at batch 20). |
| What does it cost in cost per token? | AWQ lowers cost per token by about **25% to 50%** depending on load. |
| What is the quality price? | Perplexity rises **8.9%** (10.63 to 11.58). This is a measurable loss, not a negligible one. |
| Where does AWQ not help? | Prefill. Time-to-first-token was about 10% *worse* (102 ms vs 112 ms). |
 
---
 
## Table of contents
 
1. [Goal](#goal)
2. [Setup](#setup)
3. [Experiments overview](#experiments-overview)
4. [Results](#results)
   - [Exp 1: Baseline speed](#exp-1-baseline-speed)
   - [Exp 2: Concurrency sweep](#exp-2-concurrency-sweep)
   - [Exp 3: TTFT vs decode speed](#exp-3-ttft-vs-decode-speed)
   - [Exp 4: GPU memory usage](#exp-4-gpu-memory-usage)
   - [Exp 5: Scaling to 7B](#exp-5-scaling-to-7b)
   - [Exp 6: Quality (perplexity)](#exp-6-quality-perplexity)
   - [Exp 7: Cost analysis](#exp-7-cost-analysis)
5. [Trade-off scorecard](#trade-off-scorecard)
6. [When to use which](#when-to-use-which)
7. [Why the results look like this](#why-the-results-look-like-this)
8. [Limitations](#limitations)
9. [Future work](#future-work)
10. [Repository structure](#repository-structure)
11. [How to reproduce](#how-to-reproduce)
 
---
 
## Goal
 
Find out whether 4-bit AWQ quantization makes LLM inference faster and lighter on a free, memory-limited GPU, and what it costs in output quality. The original FP16 model is compared with its AWQ version on:
 
- latency and throughput under increasing concurrency
- prefill (time to first token) vs decode speed
- GPU memory, including KV cache
- whether a larger 7B model can be deployed on the same GPU
- output quality (perplexity)
- the resulting cost per token
 
## Setup
 
| Item | Value |
|---|---|
| Main model | `Qwen/Qwen2.5-1.5B-Instruct` (FP16) vs `Qwen/Qwen2.5-1.5B-Instruct-AWQ` |
| Scale-up model | `Qwen/Qwen2.5-7B-Instruct` (FP16) vs `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| GPU | NVIDIA Tesla T4 (15 GB VRAM) |
| Platform | Google Colab / Kaggle (T4) |
| Framework | vLLM 0.35.0, PyTorch 2.14.0+cu130 |
| Max model length | 2048 tokens |
| Prompt | `"Explain machine learning in simple words."` (a longer, ~400-token variant for the TTFT test) |
| Method | FP16 and AWQ run in separate sessions (runtime restarted in between) with identical settings |
 
> Verify versions with `pip show vllm torch` before publishing, so the table matches your environment.
 
## Experiments overview
 
| # | Experiment | Question | Settings | Metrics |
|---|---|---|---|---|
| 1 | Baseline speed | Is AWQ faster on one request and a small batch? | 1 prompt (100 tokens) and 20 prompts (50 tokens), temp 0.7 | Time, tok/s |
| 2 | Concurrency sweep | How does the benefit change with load? | Batch 1, 4, 8, 16, 32, 64; 100 tokens; `ignore_eos`; median of 3 runs | Throughput, batch latency, speedup |
| 3 | TTFT vs decode | Does quantization help prefill or decode? | ~400-token prompt, temp 0, prefix caching off, median of 7 runs | TTFT (ms), decode tok/s |
| 4 | GPU memory | How much memory does AWQ save? | `gpu_memory_utilization` 0.5, batch 20 | Weights, peak memory, KV cache |
| 5 | Scaling to 7B | Does a bigger model fit on a T4? | `gpu_memory_utilization` 0.9, 100 tokens | Load success, memory, tok/s |
| 6 | Quality | What is lost by quantizing? | WikiText-2 test, 100 chunks x 1,024 tokens (102,300 tokens) | Perplexity |
| 7 | Cost analysis | What does the speedup mean in cost? | Derived from Exp. 2 | Tokens per GPU-hour, cost per token |
 
> Experiments 1 and 4 were early runs with different settings (`max_tokens`, `gpu_memory_utilization`), so they are reported separately and are not mixed with the Exp. 2 sweep, which is the main source for speed numbers.
 
---
 
## Results
 
### Exp 1: Baseline speed
 
| Test | Metric | FP16 | AWQ | Gain |
|---|---|---|---|---|
| Single prompt | Time | 1.58 s | 0.90 s | 1.76x faster |
| Single prompt | Output speed | 64.25 tok/s | 115.85 tok/s | 1.80x |
| 20 prompts | Time | 1.12 s | 0.69 s | 1.62x faster |
| 20 prompts | Output speed | 937.07 tok/s | 1541.67 tok/s | 1.65x |
 
**Learned:** AWQ was faster on both a single request and a small batch, which justified the more careful sweep in Exp 2.
 
### Exp 2: Concurrency sweep
 
Batch sizes 1 to 64, 100 output tokens per request, `ignore_eos=True` so every request generates the same number of tokens, median of 3 runs.
 
| Batch | FP16 (tok/s) | AWQ (tok/s) | AWQ speedup |
|---|---|---|---|
| 1 | 67.6 | 134.2 | 1.99x |
| 4 | 264.1 | 544.1 | 2.06x |
| 8 | 507.3 | 1026.5 | 2.02x |
| 16 | 950.2 | 1747.7 | 1.84x |
| 32 | 1471.3 | 2481.8 | 1.69x |
| 64 | 2437.1 | 3226.0 | 1.32x |
 
![Concurrency sweep](results/concurrency_sweep.png)
 
**Learned:**
- AWQ had higher throughput and lower batch latency at every batch size.
- The advantage peaked at about 2x for small and medium batches and fell to 1.32x at batch 64.
- At low concurrency, decoding is memory-bandwidth bound, so 4-bit weights mean less data read per token. At high concurrency, one weight read is shared across many requests, the GPU becomes compute-bound, and the memory advantage shrinks.
 
### Exp 3: TTFT vs decode speed
 
Prefill (processing the whole prompt) and decode (generating tokens one at a time) behave differently. TTFT is estimated by timing a 1-token generation, and decode speed is `99 / (T_100 - T_1)`.
 
| Metric | FP16 | AWQ | Result |
|---|---|---|---|
| TTFT | 101.8 ms | 111.6 ms | AWQ about 9.6% slower |
| Decode throughput | 67.4 tok/s | 134.4 tok/s | AWQ 1.99x faster |
| Total time for 100 tokens | 1.570 s | 0.848 s | AWQ 1.85x faster |
 
**Learned:**
- Prefill is compute-bound, so 4-bit weights do not speed it up. Dequantizing on the fly adds a small overhead, which explains the slightly higher TTFT.
- Decode is memory-bound, so AWQ nearly doubles it.
- AWQ gains most on long outputs. For very long prompts with short outputs, the gain would be small.
- Caveat: the 1-token TTFT is an estimate, and prefix caching was disabled so the prompt was not served from cache.
 
### Exp 4: GPU memory usage
 
`gpu_memory_utilization=0.5`, batch of 20 prompts, 100 output tokens.
 
| Metric | FP16 | AWQ | Change |
|---|---|---|---|
| vLLM model loading memory | 2.97 GiB | 1.09 GiB | 63.3% less |
| PyTorch allocated after load | 3250.9 MB | 1332.2 MB | 59% less |
| Peak PyTorch memory | 3268.4 MB | 1350.2 MB | 58.7% less |
| KV cache allocated | 3.17 GiB | 4.98 GiB | 57% more |
| `nvidia-smi` after load | 7061 MB | 7049 MB | about the same |
| `nvidia-smi` after inference | 7081 MB | 7061 MB | about the same |
| Batch of 20 time | 2.09 s | 1.30 s | 37.8% less |
 
**Learned:**
- AWQ cuts weight memory by about 63%.
- `nvidia-smi` looks identical because vLLM reserves a fixed share of the GPU up front. The weight savings are not returned to the GPU. They become extra KV cache.
- The real benefit is a larger KV cache, meaning more concurrent requests or longer contexts on the same GPU. When benchmarking vLLM, judge memory from the "model loading" and "KV cache" lines in the logs, not from `nvidia-smi`.
 
### Exp 5: Scaling to 7B
 
**Qwen2.5-7B-Instruct-AWQ (loaded and ran):**
 
| Metric | Result |
|---|---|
| Model loading memory | 5.28 GiB |
| Loading time | 112.44 s |
| GPU memory after loading | 12,379 MB |
| Peak activation memory | 1.09 GiB |
| CUDA graph memory | 0.47 GiB |
| KV cache | 5.91 GiB |
| Single request | 2.54 s (39.77 tok/s) |
| 20-request batch | 4.07 s (496.84 tok/s) |
 
**Qwen2.5-7B-Instruct FP16 (failed to load):** initialization failed on the 15 GB T4.
 
```
<paste the exact out-of-memory error message here>
```
 
Memory math: about 7.6 billion parameters x 2 bytes is roughly 15 GB of weights alone, which equals the T4's entire VRAM before activations or KV cache.
 
**Learned:**
- Quantization decides which models can be deployed on a given GPU, which is a bigger win than any speedup.
- AWQ turned an impossible deployment into a working one, with 5.9 GiB left for KV cache.
- The trade-off: the 7B model decodes at about 40 tok/s for a single request and takes almost two minutes to load.
 
### Exp 6: Quality (perplexity)
 
WikiText-2 test split, 100 chunks of 1,024 tokens (102,300 tokens), same text for both models. Lower is better.
 
| Metric | FP16 | AWQ |
|---|---|---|
| Perplexity | 10.634 | 11.580 |
| Tokens evaluated | 102,300 | 102,300 |
| Increase | | **+8.90%** |
 
**Learned:**
- 4-bit quantization has a measurable quality cost of about 9% higher perplexity. It should not be called negligible.
- Smaller models generally lose more from quantization than 7B+ models.
- Perplexity on raw Wikipedia text is only a proxy for an instruct model. A task benchmark (for example ARC-Easy) would show the effect on real accuracy.
 
### Exp 7: Cost analysis
 
Derived from the Exp 2 sweep.
 
- Tokens per GPU-hour = tokens/sec x 3600
- Cost per token reduction = 1 - (FP16 tok/s / AWQ tok/s)
 
| Batch | FP16 tokens/GPU-hr | AWQ tokens/GPU-hr | Cost per token reduction |
|---|---|---|---|
| 1 | 0.24 M | 0.48 M | 49.6% |
| 8 | 1.83 M | 3.70 M | 50.6% |
| 32 | 5.30 M | 8.93 M | 40.7% |
| 64 | 8.77 M | 11.61 M | 24.5% |
 
Multiply by your GPU's hourly price to get dollars per million tokens.
 
**Learned:** the savings are biggest at low to medium concurrency (about 50%) and shrink as the GPU saturates (about 25% at batch 64). Production cost depends on the load you actually run at.
 
---
 
## Trade-off scorecard
 
| Dimension | FP16 | AWQ | Verdict |
|---|---|---|---|
| Decode speed (batch 1) | 67.4 tok/s | 134.4 tok/s | AWQ about 2x |
| Throughput at batch 64 | 2437 tok/s | 3226 tok/s | AWQ 1.32x |
| TTFT | 101.8 ms | 111.6 ms | FP16 about 9% better |
| Weight memory | 2.97 GiB | 1.09 GiB | AWQ 63% less |
| KV cache room | 3.17 GiB | 4.98 GiB | AWQ 57% more |
| Perplexity | 10.634 | 11.580 | FP16 8.9% better |
| 7B on one T4 | Fails | Runs | AWQ |
 
## When to use which
 
**Use AWQ when:**
- outputs are long (decode-dominated workloads)
- concurrency is low to medium
- GPU memory is limited or the model would not otherwise fit
- cost per token matters more than the last few percent of quality
 
**Use FP16 when:**
- output quality is critical
- prompts are very long and outputs short (prefill-dominated)
- the GPU has plenty of memory and the model fits comfortably
 
## Why the results look like this
 
- **Decode is memory-bandwidth bound.** Every new token requires reading all model weights from GPU memory. 4-bit weights mean roughly 4x less data to read, so decode speeds up.
- **Prefill is compute-bound.** The whole prompt is processed in parallel, so memory traffic is not the bottleneck, and the dequantization overhead slightly hurts.
- **Large batches shift towards compute-bound.** Each weight read is reused across many requests, so the advantage of smaller weights shrinks as batch size grows (2.06x at batch 4 down to 1.32x at batch 64).
- **vLLM pre-allocates memory.** The weight savings show up as extra KV cache, not lower `nvidia-smi` usage.
 
## Limitations
 
- Single T4 GPU, single model family (Qwen2.5).
- A single short prompt for most benchmarks.
- Offline batch inference, not an online server with real request arrivals.
- Perplexity is the only quality metric; no downstream task accuracy.
- Each batch size was repeated only 3 times; Colab and Kaggle numbers can vary between sessions. Numbers from different platforms are not mixed in one table.
 
## Future work
 
- Task accuracy (ARC-Easy / HellaSwag) for FP16 vs AWQ
- AWQ vs GPTQ comparison
- Online serving test with real request arrival patterns
- Multiple prompt lengths, and 3B / 7B throughput sweeps
- Prefix caching and speculative decoding
 
## Repository structure
 
```
.
├── README.md
├── report/
│   └── report.pdf
├── notebooks/
│   ├── 01_baseline_speed.ipynb
│   ├── 02_concurrency_sweep.ipynb
│   ├── 03_ttft_vs_decode.ipynb
│   ├── 04_gpu_memory.ipynb
│   ├── 05_scaling_7b.ipynb
│   └── 06_perplexity.ipynb
└── results/
    ├── sweep_fp16.json
    ├── sweep_awq.json
    ├── ttft_fp16.json
    ├── ttft_awq.json
    ├── ppl_fp16.json
    ├── ppl_awq.json
    └── concurrency_sweep.png
```
 
Rename the notebooks and files to match what you actually have.
 
## How to reproduce
 
1. Open a notebook on Google Colab or Kaggle and select a **T4 GPU**. On Kaggle, choose T4 (not P100, which cannot run AWQ kernels in vLLM) and enable Internet.
2. Install dependencies:
   ```bash
   pip install vllm datasets transformers matplotlib
   ```
3. Run the FP16 cell of a notebook and save the results JSON.
4. **Restart the runtime** so GPU memory is fully released.
5. Run the AWQ cell of the same notebook with the same settings.
6. Run the comparison and plotting cell to generate the tables and charts.
 
Settings used across experiments:
 
```python
SamplingParams(temperature=0.7, max_tokens=100, ignore_eos=True)   # sweep
LLM(model=..., max_model_len=2048, gpu_memory_utilization=0.9)     # AWQ adds quantization="awq"
```
 
For the TTFT test, use `temperature=0`, `enable_prefix_caching=False` and a ~400-token prompt. On a single-GPU setup in Kaggle, set `CUDA_VISIBLE_DEVICES=0` and `VLLM_ENABLE_V1_MULTIPROCESSING=0` before importing vLLM.
 
## Acknowledgements
 
Models by the Qwen team, inference by [vLLM](https://github.com/vllm-project/vllm), quantization method: [AWQ](https://arxiv.org/abs/2306.00978).
