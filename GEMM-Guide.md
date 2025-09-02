# GEMM Guide

How to choose and use GEMM variants.

## Choosing a Variant
- High precision: f32f32f32of32 → [aocl_gemm_f32f32f32of32](https://amd-aocl.github.io/aocl-dlp/api/gemm/#fn-aocl-gemm-f32f32f32of32)
- Balanced: bf16bf16f32of32 → [aocl_gemm_bf16bf16f32of32](https://amd-aocl.github.io/aocl-dlp/api/gemm/#fn-aocl-gemm-bf16bf16f32of32)
- Quantized: u8/s8 variants → [GEMM API Reference](https://amd-aocl.github.io/aocl-dlp/api/gemm/)

## Basic Call Pattern
```c
aocl_gemm_f32f32f32of32('R','N','N', m,n,k, 1.0f, a,lda,'N', b,ldb,'N', 0.0f, c,ldc, NULL);
```

## Reordering for Reuse
- Buffer size and reorder APIs: see links in [API Lifecycle](API-Lifecycle).

## Batch GEMM
- Batch f32: [aocl_batch_gemm_f32f32f32of32](https://amd-aocl.github.io/aocl-dlp/api/gemm/#fn-aocl-batch-gemm-f32f32f32of32)

## Fusing Post-Ops
- Configure `dlp_metadata_t` for bias/activation/etc.: [dlp_metadata_t](https://amd-aocl.github.io/aocl-dlp/api/post_ops/index.html#_CPPv414dlp_metadata_t)

