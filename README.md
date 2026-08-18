# llm-inference-perf-lab

Hands-on experiments in LLM inference performance: benchmarking, GPU profiling,
KV cache behavior, quantization, custom kernels, and multi-GPU scaling.

Every experiment follows the same loop: baseline → measure → profile →
hypothesize → change one thing → re-measure. Raw results, plots, and profiling
traces are committed alongside the code so everything here is reproducible.

Write-ups for each investigation are published at [mlsystems.dev](https://mlsystems.dev).

## Layout

| Directory | What happens here |
| --- | --- |
| `01_inference_baseline/` | Benchmark harness: TTFT, TPOT, throughput across input/output length, concurrency, batch size — HF transformers vs vLLM |
| `02_gpu_profiling/` | Profiling investigations: nvidia-smi, PyTorch Profiler, Nsight Systems |
| `03_kv_cache/` | KV cache memory calculator + context length × concurrency experiments |
| `04_vllm/` | vLLM internals: request tracing, continuous batching, paged attention |
| `05_quantization/` | BF16 vs FP8 vs INT4, eager vs torch.compile |
| `06_triton/` | Custom Triton kernels benchmarked against eager and torch.compile |
| `07_multi_gpu/` | Tensor-parallel scaling: why N GPUs isn't N× faster |
| `benchmarks/` | Shared benchmark tooling |
| `results/` | Raw measurements (JSON/CSV) with environment metadata |
| `profiles/` | Nsight / profiler traces |

## Lab setup

Experiments run on rented GPUs (RunPod/Lambda), treated as disposable: a fresh
pod becomes experiment-ready via `setup.sh`, results get committed, the pod gets
destroyed. Every result file embeds the GPU model, driver, CUDA and library
versions, and the commit hash that produced it.

```sh
./setup.sh   # on a fresh GPU pod: pinned env, model downloads, sanity checks
```

Models are deliberately small (Qwen3 0.6B–8B, Llama 3.2 1B–3B, Llama 3.1 8B) —
every phenomenon worth studying shows up at this scale, and OOMing on purpose is
cheap.
