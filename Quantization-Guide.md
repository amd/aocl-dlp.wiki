# Quantization Guide

Symmetric quantization flows with integer GEMM.

## Integer GEMM Variants
- See: [GEMM API Reference](https://amd-aocl.github.io/aocl-dlp/api/gemm/)

## Symmetric Quant APIs
- s8s8s32→f32 (sym): anchor on GEMM page
- s8s8s32→bf16 (sym): anchor on GEMM page

## Tips
- Calibrate scales and zero-points
- Validate accuracy vs. float baselines

